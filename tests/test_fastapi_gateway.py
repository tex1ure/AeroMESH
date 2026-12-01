"""Integration tests for the FastAPI gateway (app.py).

These exercise the gateway in-process against a *mocked* backend client so they
do not depend on a coordinator actually listening on 127.0.0.1:8080.
"""

import asyncio
import json
import os
import re

import pytest
from fastapi.testclient import TestClient

import app as gateway_app


def _extract_operator_token(html: str) -> str:
    match = re.search(
        r"window\.AEROMESH_OPERATOR_TOKEN\s*=\s*(['\"])([^'\"]+)\1",
        html,
    )
    assert match is not None, "SPA HTML did not bootstrap window.AEROMESH_OPERATOR_TOKEN"
    return match.group(2)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
@pytest.fixture
def client():
    """An authenticated operator-UI test client for the gateway.

    Bootstraps `X-AeroMesh-Operator-Token` from `GET /` just like `static/index.html`.
    """
    tc = TestClient(gateway_app.app, base_url="http://testclient")
    root_resp = tc.get("/")
    assert root_resp.status_code == 200
    tc.headers["X-AeroMesh-Operator-Token"] = _extract_operator_token(root_resp.text)
    return tc


@pytest.fixture
def anon_client():
    """A loopback test client on 127.0.0.1:7860 without an operator token."""
    return TestClient(gateway_app.app, base_url="http://127.0.0.1:7860")


@pytest.fixture
def remote_client():
    """A client whose source address is *not* loopback."""
    return TestClient(gateway_app.app, base_url="http://192.0.2.10")


class MockResponse:
    def __init__(self, status_code=200, payload=None, headers=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.headers = headers or {"content-type": "application/json"}
        self.text = text
        self.closed = False

    def json(self):
        return self._payload

    async def aread(self):
        return json.dumps(self._payload).encode("utf-8")

    async def aclose(self):
        self.closed = True

    async def aiter_raw(self):
        yield json.dumps(self._payload).encode("utf-8")

    async def aiter_text(self):
        yield json.dumps(self._payload)


class MockBackendClient:
    """Minimal stand-in for httpx.AsyncClient covering the calls app.py makes."""

    def __init__(self, get_response=None, post_response=None):
        self._get = get_response or MockResponse(200, {"status": "ok"})
        self._post = post_response or MockResponse(200, {"status": "ok"})
        self.sent_headers = []

    async def get(self, url, headers=None, timeout=None):
        self.sent_headers.append(headers)
        return self._get

    async def post(self, url, json=None, headers=None, timeout=None):
        self.sent_headers.append(headers)
        return self._post

    def build_request(self, **kwargs):
        return kwargs

    async def send(self, request, stream=False):
        return self._get

    def stream(self, *args, **kwargs):
        raise AssertionError("stream() is not used by these tests")


def _patch_backend(monkeypatch, **kwargs):
    mock = MockBackendClient(**kwargs)
    monkeypatch.setattr(gateway_app, "get_backend_client", lambda: mock)
    return mock


# ---------------------------------------------------------------------------
# Liveness / readiness
# ---------------------------------------------------------------------------
def test_gateway_health(client):
    """Gateway liveness returns 200 with the configured backend URL."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["gateway"] == "ok"
    assert "backend_url" in data


def test_gateway_ready_backend_offline(client):
    """Readiness reports 503 when the coordinator is unreachable."""
    response = client.get("/ready")
    assert response.status_code == 503
    data = response.json()
    assert data["gateway"] == "ok"
    assert data["backend"] == "unreachable"
    assert "backend_url" in data


def test_gateway_ready_backend_online(client, monkeypatch):
    """Readiness reports 200 when the coordinator answers."""
    _patch_backend(monkeypatch)
    response = client.get("/ready")
    assert response.status_code == 200
    data = response.json()
    assert data["gateway"] == "ok"
    assert data["backend"] == "ok"


# ---------------------------------------------------------------------------
# SPA hosting
# ---------------------------------------------------------------------------
def test_serve_spa_root(client):
    """GET / serves the dashboard HTML."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    # Assert on markup that only the real file contains, so a missing
    # index.html (which returns an error stub) cannot pass this test.
    assert 'id="chat-viewport"' in response.text
    assert "<script" in response.text


def test_static_assets_are_served(client):
    """The stylesheet mounts under /static."""
    response = client.get("/static/css/liquid_glass.css")
    assert response.status_code == 200
    assert "text/css" in response.headers.get("content-type", "")


# ---------------------------------------------------------------------------
# Graceful offline fallbacks
# ---------------------------------------------------------------------------
def test_models_fallback_when_backend_offline(client):
    """Offline /v1/models falls back to a local scan with the documented schema."""
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert data.get("object") == "list"
    assert isinstance(data["data"], list)

    for entry in data["data"]:
        # Shape promised by API_REFERENCE.md.
        assert set(entry) >= {"id", "object", "created", "owned_by", "is_active"}
        assert entry["object"] == "model"
        # Absolute local paths must not be disclosed.
        assert os.sep not in entry["id"]
        # Internal partition files must never be offered as loadable models.
        assert "_stage1.gguf" not in entry["id"]
        assert "_stage2.gguf" not in entry["id"]


def test_cluster_status_fallback_when_backend_offline(client):
    """Offline /api/cluster/status returns a structured payload, never a 5xx."""
    response = client.get("/api/cluster/status")
    assert response.status_code == 200
    data = response.json()
    assert data.get("state") == "offline"
    assert data.get("connected") is False
    assert "coordinator_endpoint" in data


def test_slice_file_detection():
    """Both partition naming schemes are recognised as internal."""
    is_slice = gateway_app._is_slice_file
    assert is_slice("DS_stage1.gguf")
    assert is_slice("DS_stage2.gguf")
    assert is_slice("DS_stage1_of_3.gguf")
    assert is_slice("DS_stage2_of_3.gguf")
    assert not is_slice("DS.gguf")
    assert not is_slice("qwen2.5-0.5b-instruct.gguf")
    # A model that merely mentions "stage" is not a slice.
    assert not is_slice("stagehand-model.gguf")


# ---------------------------------------------------------------------------
# Chat abort
# ---------------------------------------------------------------------------
def test_chat_abort_endpoint(client):
    """Abort reports the outcome and the upstream status."""
    response = client.post("/api/chat/abort")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "aborted"
    assert "backend_status" in data


# ---------------------------------------------------------------------------
# Header handling
# ---------------------------------------------------------------------------
def test_hop_by_hop_header_filtering():
    """Hop-by-hop headers are dropped; end-to-end headers survive."""
    headers = {
        "Connection": "keep-alive",
        "Upgrade": "websocket",
        "Content-Length": "1234",
        "X-Custom-Header": "AeroMesh-Cluster",
        "Content-Type": "application/json",
    }
    filtered = dict(gateway_app.filter_headers(headers))
    assert "Connection" not in filtered
    assert "connection" not in filtered
    assert "Upgrade" not in filtered
    assert "Content-Length" not in filtered
    assert filtered["X-Custom-Header"] == "AeroMesh-Cluster"
    assert filtered["Content-Type"] == "application/json"


def test_filter_headers_preserves_duplicates():
    """Repeated response headers must not collapse (e.g. multiple Set-Cookie)."""
    class MultiHeaders:
        def items(self):
            return [("Set-Cookie", "a=1"), ("Set-Cookie", "b=2"), ("Content-Type", "text/plain")]

    filtered = gateway_app.filter_headers(MultiHeaders())
    cookies = [v for k, v in filtered if k == "Set-Cookie"]
    assert cookies == ["a=1", "b=2"]


# ---------------------------------------------------------------------------
# Security: gateway access control
# ---------------------------------------------------------------------------
def _make_request(client_host, headers=None, body=b""):
    """Builds a bare Starlette Request with a chosen client address.

    `TestClient` always reports the host as `testclient`, so a transport-level
    test cannot exercise the non-loopback branch. Calling the dependency
    directly with a synthetic scope is the reliable way to cover it.

    A `receive` channel is provided so `await request.body()` works too, which
    lets the same helper drive `proxy_request`.
    """
    from starlette.requests import Request

    raw_headers = [
        (k.lower().encode("latin-1"), str(v).encode("latin-1"))
        for k, v in (headers.items() if hasattr(headers, "items") else (headers or []))
    ]
    if body and not any(k == b"content-length" for k, _ in raw_headers):
        raw_headers.append((b"content-length", str(len(body)).encode("latin-1")))

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/cluster/status",
        "headers": raw_headers,
        "query_string": b"",
        "client": (client_host, 51234),
        "server": ("127.0.0.1", 7860),
        "scheme": "http",
    }

    messages = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive():
        if messages:
            return messages.pop(0)
        return {"type": "http.disconnect"}

    return Request(scope, receive)


@pytest.mark.parametrize("configured_key", ["", "s3cret"])
def test_non_loopback_refused_without_gateway_key(monkeypatch, configured_key):
    """A non-loopback client is refused when no gateway key is configured.

    Regression test for the guard that previously returned True unconditionally,
    which left the loopback check dead and the API open to the whole network.
    """
    monkeypatch.setattr(gateway_app, "GATEWAY_API_KEY", configured_key)
    with pytest.raises(gateway_app.HTTPException) as exc:
        asyncio.run(gateway_app.verify_gateway_access(_make_request("192.0.2.10")))
    assert exc.value.status_code == 401
    assert exc.value.detail["error"]["code"] == "invalid_api_key"


def test_non_loopback_allowed_with_valid_gateway_key(monkeypatch):
    """A non-loopback client presenting the configured key is allowed."""
    monkeypatch.setattr(gateway_app, "GATEWAY_API_KEY", "s3cret")

    ok = asyncio.run(
        gateway_app.verify_gateway_access(
            _make_request("192.0.2.10", {"Authorization": "Bearer s3cret"})
        )
    )
    assert ok is True

    with pytest.raises(gateway_app.HTTPException):
        asyncio.run(
            gateway_app.verify_gateway_access(
                _make_request("192.0.2.10", {"Authorization": "Bearer wrong"})
            )
        )


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "testclient"])
def test_loopback_allowed_without_gateway_key(monkeypatch, host):
    """Loopback clients never need the gateway key."""
    monkeypatch.setattr(gateway_app, "GATEWAY_API_KEY", "")
    assert asyncio.run(gateway_app.verify_gateway_access(_make_request(host))) is True


def test_caller_authorization_is_replaced_not_duplicated(monkeypatch):
    """A caller-supplied Authorization must never reach the coordinator.

    Regression test: the gateway previously merged headers by name, so the
    caller's Authorization survived alongside the injected one, and the
    coordinator (which reads the first) honoured the caller's value.
    """
    # get_auth_headers() reads the environment on each call.
    monkeypatch.setenv("AEROMESH_API_KEY", "real-key")

    headers = gateway_app.build_upstream_headers({
        "Authorization": "Bearer attacker-supplied",
        "authorization": "Bearer also-attacker",
        "Content-Type": "application/json",
    })

    authorization_values = [v for k, v in headers if k.lower() == "authorization"]
    assert authorization_values == ["Bearer real-key"], (
        f"expected exactly the injected key, got {authorization_values}"
    )
    # Ordinary headers still pass through.
    assert ("Content-Type", "application/json") in headers


def test_proxy_request_uses_injected_key(monkeypatch):
    """End-to-end through proxy_request: only the gateway's key goes upstream."""
    captured = {}

    class CapturingClient(MockBackendClient):
        def build_request(self, **kwargs):
            captured["headers"] = kwargs.get("headers")
            return kwargs

        async def send(self, request, stream=False):
            return MockResponse(200, {"ok": True})

    monkeypatch.setattr(gateway_app, "get_backend_client", lambda: CapturingClient())
    monkeypatch.setenv("AEROMESH_API_KEY", "real-key")

    request = _make_request("127.0.0.1", {"Authorization": "Bearer attacker"})
    asyncio.run(gateway_app.proxy_request(request, "/v1/models"))

    assert "headers" in captured
    values = [v for k, v in captured["headers"] if k.lower() == "authorization"]
    assert values == ["Bearer real-key"]


# ---------------------------------------------------------------------------
# Request validation / limits
# ---------------------------------------------------------------------------
def test_oversized_body_is_rejected(client, monkeypatch):
    """Bodies over the configured cap are refused with 413, not buffered."""
    monkeypatch.setattr(gateway_app, "MAX_REQUEST_BYTES", 64)
    response = client.post("/api/chat/stream", json={"messages": [{"role": "user", "content": "x" * 500}]})
    assert response.status_code == 413
    assert response.json()["detail"]["error"]["code"] == "payload_too_large"


def test_invalid_json_returns_400(client):
    """A malformed JSON body yields the documented 400 envelope."""
    response = client.post(
        "/api/chat/stream",
        content=b"{not json",
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 400
    assert response.json()["detail"]["error"]["code"] == "invalid_json"


def test_model_switch_requires_model_field(client):
    """Model switch validates its payload instead of proxying anything."""
    response = client.post("/api/model/switch", json={})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "missing_required_field"


def test_unreachable_backend_returns_502(client):
    """An unmapped proxy route returns a structured 502 when the backend is down."""
    response = client.get("/api/nonexistent-route")
    assert response.status_code == 502
    assert response.json()["error"] == "backend_unreachable"


def test_backend_error_detail_is_not_leaked(client, monkeypatch):
    """Upstream exception text must not be echoed to the client."""
    class ExplodingClient(MockBackendClient):
        def build_request(self, **kwargs):
            raise RuntimeError("secret internal path C:\\Users\\someone\\models")

    monkeypatch.setattr(gateway_app, "get_backend_client", lambda: ExplodingClient())
    response = client.get("/api/some-route")
    assert response.status_code == 502
    body = json.dumps(response.json())
    assert "secret internal path" not in body


# ---------------------------------------------------------------------------
# Front-end asset contracts
# ---------------------------------------------------------------------------
def test_multichat_concurrency_assets():
    """The dashboard still ships the multi-chat concurrency UI."""
    root = os.path.join(os.path.dirname(__file__), "..")
    app_js_path = os.path.join(root, "static", "js", "app.js")
    css_path = os.path.join(root, "static", "css", "liquid_glass.css")

    with open(app_js_path, "r", encoding="utf-8") as f:
        js_content = f.read()
    assert "MAX_CONCURRENT_CHATS = 2" in js_content
    assert "activeStreams" in js_content
    assert "showConcurrencyWarning" in js_content
    assert "chat-running-badge" in js_content

    with open(css_path, "r", encoding="utf-8") as f:
        css_content = f.read()
    assert ".chat-running-badge" in css_content
    assert ".concurrency-toast" in css_content


def test_no_unsanitized_markdown_sink():
    """Regression guard: rendered markdown must pass through the sanitizer.

    A raw `innerHTML = marked.parse(...)` is an XSS sink for model output.
    """
    root = os.path.join(os.path.dirname(__file__), "..")
    with open(os.path.join(root, "static", "js", "app.js"), "r", encoding="utf-8") as f:
        js = f.read()

    assert "DOMPurify" in js, "app.js must sanitize rendered markdown"
    assert "innerHTML = marked.parse(" not in js, "unsanitized marked.parse into innerHTML"


# ---------------------------------------------------------------------------
# Security Lead #1: Local origin, host, & operator-token enforcement
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "bad_headers",
    [
        {"Origin": "https://evil.com"},
        {"Origin": "http://127.0.0.1:9999"},
        {"Origin": "null"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Referer": "https://evil.com/attack.html"},
        {"Host": "evil.com:7860"},
        {"Host": "127.0.0.1:9999"},
    ],
)
@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/api/node/stop"),
        ("POST", "/api/node/start"),
        ("POST", "/api/server/config"),
        ("POST", "/api/server/api-key/rotate"),
        ("POST", "/api/cluster/pair/start"),
        ("POST", "/api/model/switch"),
        ("POST", "/api/models/delete"),
        ("GET", "/api/server/config"),
    ],
)
def test_untrusted_origin_and_host_rejected_even_with_operator_token(
    anon_client, bad_headers, method, path
):
    """Cross-origin / DNS-rebinding requests fail 403 before handlers execute."""
    headers = {"X-AeroMesh-Operator-Token": gateway_app.OPERATOR_TOKEN}
    headers.update(bad_headers)
    response = anon_client.request(method, path, headers=headers)
    assert response.status_code == 403
    body = response.json()
    code = body.get("detail", body)["error"]["code"]
    assert code in ("untrusted_origin", "untrusted_host")


def test_tokenless_loopback_management_and_state_changing_routes_rejected(anon_client):
    """Loopback requests without X-AeroMesh-Operator-Token cannot invoke mutations/management."""
    for method, path in [
        ("POST", "/api/node/stop"),
        ("POST", "/api/model/switch"),
        ("GET", "/api/server/config"),
        ("GET", "/api/cluster/pair/status"),
    ]:
        response = anon_client.request(
            method,
            path,
            headers={"Origin": "http://127.0.0.1:7860"},
        )
        assert response.status_code == 401, f"Expected 401 for {method} {path}"
        assert response.json()["detail"]["error"]["code"] == "missing_operator_token"


def test_operator_ui_bootstrap_and_authorized_flow(anon_client, monkeypatch):
    """SPA served on GET / bootstraps operator token, sets framing headers, and authorizes UI actions."""
    mock = MockBackendClient(
        get_response=MockResponse(200, {"data": []}),
        post_response=MockResponse(200, {"status": "switched"}),
    )
    monkeypatch.setattr(gateway_app, "get_backend_client", lambda: mock)
    monkeypatch.setattr(gateway_app.node_manager, "stop", lambda: None)

    root = anon_client.get(
        "/",
        headers={
            "Sec-Fetch-Site": "cross-site",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Dest": "document",
        },
    )
    assert root.status_code == 200
    assert root.headers.get("x-frame-options") == "DENY"
    assert "frame-ancestors 'none'" in root.headers.get("content-security-policy", "")
    assert "no-store" in root.headers.get("cache-control", "")

    op_token = _extract_operator_token(root.text)
    ui_headers = {
        "Origin": "http://127.0.0.1:7860",
        "X-AeroMesh-Operator-Token": op_token,
    }

    assert anon_client.get("/api/node/state", headers=ui_headers).status_code == 200
    assert anon_client.get("/api/server/config", headers=ui_headers).status_code == 200
    stop_resp = anon_client.post("/api/node/stop", headers=ui_headers)
    assert stop_resp.status_code == 200
    assert stop_resp.json()["status"] == "stopped"

    switch_resp = anon_client.post(
        "/api/model/switch",
        headers=ui_headers,
        json={"model": "test.gguf"},
    )
    assert switch_resp.status_code == 200


def test_headless_openai_api_client_preserved_while_browser_csrf_blocked(anon_client, monkeypatch):
    """Headless SDK callers using AEROMESH_API_KEY on /v1/* still work; browser evil origin gets 403."""
    mock = MockBackendClient(
        get_response=MockResponse(200, {"id": "cmpl-test"}),
        post_response=MockResponse(200, {"id": "cmpl-test"}),
    )
    monkeypatch.setattr(gateway_app, "get_backend_client", lambda: mock)
    monkeypatch.setenv("AEROMESH_API_KEY", "sk-headless-test-secret")
    monkeypatch.setattr(gateway_app, "AEROMESH_API_KEY", "sk-headless-test-secret")

    # Headless client (no Origin / Sec-Fetch-*) works on OpenAI /v1/*.
    ok = anon_client.post(
        "/v1/chat/completions",
        headers={"Authorization": "Bearer sk-headless-test-secret"},
        json={"model": "default", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert ok.status_code == 200

    # Browser cross-origin request on /v1/* with Bearer key is still blocked with 403.
    blocked_origin = anon_client.post(
        "/v1/chat/completions",
        headers={
            "Origin": "https://evil.com",
            "Authorization": "Bearer sk-headless-test-secret",
        },
        json={"model": "default", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert blocked_origin.status_code == 403

    # OpenAI API key does NOT grant access to local node management routes.
    blocked_mgmt = anon_client.post(
        "/api/node/stop",
        headers={"Authorization": "Bearer sk-headless-test-secret"},
    )
    assert blocked_mgmt.status_code == 401


def test_operator_token_header_is_stripped_before_upstream_proxy(monkeypatch):
    """X-AeroMesh-Operator-Token must never leak to upstream coordinator/worker requests."""
    monkeypatch.setenv("AEROMESH_API_KEY", "real-key")
    headers = gateway_app.build_upstream_headers({
        "X-AeroMesh-Operator-Token": "top-secret-operator-token",
        "Authorization": "Bearer attacker",
        "Content-Type": "application/json",
    })
    lowered_keys = [k.lower() for k, _ in headers]
    assert "x-aeromesh-operator-token" not in lowered_keys
    assert [v for k, v in headers if k.lower() == "authorization"] == ["Bearer real-key"]
