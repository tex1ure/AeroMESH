"""Integration tests for the FastAPI gateway (app.py).

These exercise the gateway in-process against a *mocked* backend client so they
do not depend on a coordinator actually listening on 127.0.0.1:8080.
"""

import asyncio
import json
import os
import re
import threading
import time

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
def test_models_fallback_when_backend_offline(client, monkeypatch, tmp_path):
    """Offline /v1/models falls back to a local scan with the documented schema."""
    _patch_backend(monkeypatch, get_response=MockResponse(503))
    monkeypatch.setattr(gateway_app, "get_models_dirs", lambda: [str(tmp_path)])
    (tmp_path / "installed.gguf").touch()
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert data.get("object") == "list"
    assert isinstance(data["data"], list)
    assert [entry["id"] for entry in data["data"]] == ["installed.gguf"]

    for entry in data["data"]:
        # Shape promised by API_REFERENCE.md.
        assert set(entry) >= {"id", "object", "created", "owned_by", "is_active"}
        assert entry["object"] == "model"
        assert entry["is_active"] is False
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
def _make_request(client_host, headers=None, body=b"", *, receive=None):
    """Builds a bare Starlette Request with a chosen client address.

    `TestClient` always reports the host as `testclient`, so a transport-level
    test cannot exercise the non-loopback branch. Calling the dependency
    directly with a synthetic scope is the reliable way to cover it.

    A `receive` channel is provided so `await request.body()` works too, which
    lets the same helper drive `proxy_request`. Tests may pass their own
    `receive` callback to control chunking and count deliveries.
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

    if receive is None:
        messages = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            if messages:
                return messages.pop(0)
            return {"type": "http.disconnect"}

    return Request(scope, receive)


def _chunked_receive(chunks, calls=None):
    """Builds an ASGI receive callback that delivers `chunks` in order.

    Appends one entry to `calls` per delivery so tests can prove the reader
    stops at the chunk that crosses the limit instead of draining the stream.
    """
    messages = [
        {"type": "http.request", "body": chunk, "more_body": True}
        for chunk in chunks
    ]
    messages.append({"type": "http.request", "body": b"", "more_body": False})

    async def receive():
        if calls is not None:
            calls.append(1)
        if messages:
            return messages.pop(0)
        return {"type": "http.disconnect"}

    return receive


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


def test_read_body_limited_rejects_declared_oversize_before_receive(monkeypatch):
    """A declared Content-Length over the cap is refused without reading."""
    monkeypatch.setattr(gateway_app, "MAX_REQUEST_BYTES", 8)
    calls = []
    request = _make_request(
        "127.0.0.1",
        {"Content-Length": "9"},
        receive=_chunked_receive([b"x" * 9], calls),
    )

    with pytest.raises(gateway_app.HTTPException) as exc:
        asyncio.run(gateway_app.read_body_limited(request))

    assert exc.value.status_code == 413
    error = exc.value.detail["error"]
    assert error["code"] == "payload_too_large"
    assert error["type"] == "invalid_request_error"
    assert error["param"] is None
    assert error["message"] == "Request body exceeds 8 bytes"
    assert calls == []


def test_read_body_limited_stops_at_first_overflow(monkeypatch):
    """A headerless stream is refused on the chunk that crosses the cap."""
    monkeypatch.setattr(gateway_app, "MAX_REQUEST_BYTES", 8)
    calls = []
    request = _make_request(
        "127.0.0.1",
        receive=_chunked_receive([b"abc", b"def", b"ghi", b"jkl"], calls),
    )

    with pytest.raises(gateway_app.HTTPException) as exc:
        asyncio.run(gateway_app.read_body_limited(request))

    assert exc.value.status_code == 413
    assert exc.value.detail["error"]["code"] == "payload_too_large"
    # The third chunk crosses the cap; the fourth is never requested.
    assert len(calls) == 3


def test_read_body_limited_accepts_exact_limit_and_empty(monkeypatch):
    """A body exactly at the cap survives chunking; an empty body is empty."""
    monkeypatch.setattr(gateway_app, "MAX_REQUEST_BYTES", 8)
    request = _make_request(
        "127.0.0.1",
        receive=_chunked_receive([b"abc", b"de", b"fgh"]),
    )
    assert asyncio.run(gateway_app.read_body_limited(request)) == b"abcdefgh"

    empty = _make_request("127.0.0.1")
    assert asyncio.run(gateway_app.read_body_limited(empty)) == b""


def test_read_body_limited_disconnect_propagates(monkeypatch):
    """A disconnect before completion propagates even when bytes fit the cap."""
    from starlette.requests import ClientDisconnect

    monkeypatch.setattr(gateway_app, "MAX_REQUEST_BYTES", 8)

    async def receive():
        return {"type": "http.disconnect"}

    request = _make_request("127.0.0.1", receive=receive)

    with pytest.raises(ClientDisconnect):
        asyncio.run(gateway_app.read_body_limited(request))


class TrackingBackend(MockBackendClient):
    """Records upstream request construction and sending for proxy tests."""

    def __init__(self):
        super().__init__()
        self.built = []
        self.sent = []

    def build_request(self, **kwargs):
        self.built.append(kwargs)
        return kwargs

    async def send(self, request, stream=False):
        self.sent.append(request)
        return self._get


def test_proxy_request_body_limit_blocks_upstream(monkeypatch):
    """The proxy raises 413 before any upstream request is built or sent."""
    monkeypatch.setattr(gateway_app, "MAX_REQUEST_BYTES", 8)
    backend = TrackingBackend()
    monkeypatch.setattr(gateway_app, "get_backend_client", lambda: backend)
    request = _make_request(
        "127.0.0.1",
        receive=_chunked_receive([b"abc", b"def", b"ghi"]),
    )

    with pytest.raises(gateway_app.HTTPException) as exc:
        asyncio.run(gateway_app.proxy_request(request, "/api/test"))

    assert exc.value.status_code == 413
    assert exc.value.detail["error"]["code"] == "payload_too_large"
    assert backend.built == []
    assert backend.sent == []


def test_proxy_request_body_at_limit_is_forwarded(monkeypatch):
    """A body exactly at the cap reaches the backend in order."""
    monkeypatch.setattr(gateway_app, "MAX_REQUEST_BYTES", 8)
    backend = TrackingBackend()
    monkeypatch.setattr(gateway_app, "get_backend_client", lambda: backend)
    request = _make_request(
        "127.0.0.1",
        receive=_chunked_receive([b"abc", b"de", b"fgh"]),
    )

    response = asyncio.run(gateway_app.proxy_request(request, "/api/test"))

    assert response.status_code == 200
    assert len(backend.sent) == 1
    assert backend.sent[0]["content"] == b"abcdefgh"


def test_read_json_body_within_limit(monkeypatch):
    """JSON bodies are parsed after the bounded read, empty or chunked."""
    monkeypatch.setattr(gateway_app, "MAX_REQUEST_BYTES", 8)

    empty = _make_request("127.0.0.1")
    assert asyncio.run(gateway_app._read_json_body(empty)) == {}

    request = _make_request(
        "127.0.0.1",
        receive=_chunked_receive([b'{"a":', b"1}"]),
    )
    assert asyncio.run(gateway_app._read_json_body(request)) == {"a": 1}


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


# ---------------------------------------------------------------------------
# Security Lead #4: Coordinated key rotation & live revocation lifecycle
# (pairing/rotation-managed-worker-stale-secret)
# ---------------------------------------------------------------------------
def test_pairing_rotation_managed_worker_stale_secret(client, monkeypatch, tmp_path):
    """End-to-end lifecycle for pairing/rotation-managed-worker-stale-secret:
    pre-rotation key_v1 succeeds -> rotate coordinates managed worker + sync daemon ->
    existing key_v1 session is revoked -> new key_v1 attempts rejected -> key_v2 succeeds ->
    worker respawn picks up key_v2 instead of startup env snapshot.
    """
    import http.server
    import socket
    import threading
    from peer_model_sync import fetch_peer_manifest

    env_file = tmp_path / ".env"
    peers_file = tmp_path / "paired_peers.json"
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)
    peers_file.write_text("[]", encoding="utf-8")

    initial_secret = "key_v1_initial_cluster_secret"
    monkeypatch.setenv("AEROMESH_WORKER_SECRET", initial_secret)
    monkeypatch.setattr(gateway_app, "get_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(gateway_app, "load_paired_peers", lambda: json.loads(peers_file.read_text(encoding="utf-8")))
    monkeypatch.setattr(gateway_app, "get_models_dirs", lambda: [str(models_dir)])
    monkeypatch.setattr(gateway_app, "get_primary_models_dir", lambda: str(models_dir))

    # Simulate an active key_v1 session socket held open with the managed worker.
    s_peer, s_worker = socket.socketpair()
    sup_token = "supervisor-only-token-xyz"
    worker_state = {
        "secret": initial_secret,
        "epoch": 1,
        "open_sockets": [s_worker],
        "bad_auth_attempts": 0,
    }

    class WorkerControlHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            if self.path != "/internal/rotate-cluster-key":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            tok = self.headers.get("X-AeroMesh-Supervisor-Token", "")
            if tok != sup_token:
                worker_state["bad_auth_attempts"] += 1
                self.send_response(401)
                self.send_header("Content-Length", "33")
                self.end_headers()
                self.wfile.write(b'{"ok":false,"error":"unauthorized"}')
                return
            body = json.loads(raw_body.decode("utf-8"))
            worker_state["secret"] = body["new_secret"]
            worker_state["epoch"] += 1
            revoked = len(worker_state["open_sockets"])
            for sock in list(worker_state["open_sockets"]):
                try:
                    sock.close()
                except OSError:
                    pass
            worker_state["open_sockets"].clear()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps({"ok": True, "epoch": worker_state["epoch"], "revoked_sessions": revoked}).encode("utf-8")
            )

    ctrl_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), WorkerControlHandler)
    ctrl_thread = threading.Thread(target=ctrl_srv.serve_forever, daemon=True)
    ctrl_thread.start()
    ctrl_url = f"http://127.0.0.1:{ctrl_srv.server_address[1]}/internal/rotate-cluster-key"

    class FakeProc:
        pid = 424242
        def poll(self):
            return None
        def kill(self):
            pass
        def wait(self, timeout=None):
            return 0

    nm = gateway_app.NodeRuntimeManager()
    nm.process = FakeProc()
    nm.role = "worker"
    nm.worker_id = "local-worker-0"
    nm.control_url = ctrl_url
    nm.supervisor_token = sup_token
    nm.last_launch_args = None
    monkeypatch.setattr(gateway_app, "node_manager", nm)

    sync_loop = asyncio.new_event_loop()
    sync_thread = threading.Thread(target=sync_loop.run_forever, daemon=True)
    sync_thread.start()
    sync_port = asyncio.run_coroutine_threadsafe(
        gateway_app.peer_sync_server.start("127.0.0.1", 0), sync_loop
    ).result(timeout=5)
    try:
        # Baseline: key_v1 authenticates cleanly pre-rotation, and control endpoint rejects key_v1.
        m_pre = asyncio.run_coroutine_threadsafe(
            fetch_peer_manifest("127.0.0.1", sync_port, initial_secret), sync_loop
        ).result(timeout=5)
        assert m_pre["node_name"]
        import urllib.request
        import urllib.error
        bad_req = urllib.request.Request(
            ctrl_url,
            data=json.dumps({"new_secret": "hijack"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-AeroMesh-Supervisor-Token": initial_secret},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(bad_req, timeout=2)
        assert exc.value.code == 401
        assert worker_state["secret"] == initial_secret

        # Trigger coordinated rotation
        rot_resp = client.post("/api/cluster/pair/rotate")
        assert rot_resp.status_code == 200
        rot_data = rot_resp.json()
        assert rot_data["status"] == "completed"
        assert rot_data["managed_workers"][0]["method"] == "live_reload"
        assert rot_data["managed_workers"][0]["verified"] is True
        assert rot_data["managed_workers"][0]["revoked_sessions"] == 1

        # Existing open key_v1 socket was closed by the managed worker during rotation
        assert s_peer.recv(16) == b""

        # Rotated key persisted to .env and live process env, mismatching key_v1
        new_secret = os.environ["AEROMESH_WORKER_SECRET"]
        assert new_secret != initial_secret
        assert worker_state["secret"] == new_secret
        assert f"AEROMESH_WORKER_SECRET={new_secret}" in env_file.read_text(encoding="utf-8")

        # Worker spawn env dynamically reads latest rotated secret (never stale startup snapshot)
        respawn_env = nm.build_spawn_env(4096, 999, None, "next-sup-token")
        assert respawn_env["AEROMESH_WORKER_SECRET"] == new_secret

        # Old key_v1 is rejected by peer_sync_server while new key_v2 succeeds
        with pytest.raises(PermissionError):
            asyncio.run_coroutine_threadsafe(
                fetch_peer_manifest("127.0.0.1", sync_port, initial_secret), sync_loop
            ).result(timeout=5)
        m_post = asyncio.run_coroutine_threadsafe(
            fetch_peer_manifest("127.0.0.1", sync_port, new_secret), sync_loop
        ).result(timeout=5)
        assert m_post["node_name"]

        # When unmanaged remote peers are saved, status must explicitly report partial_manual_action_required
        peers_file.write_text(json.dumps([{"id": "remote-peer-99", "node_name": "Remote-Laptop"}]), encoding="utf-8")
        rot2 = client.post("/api/cluster/pair/rotate")
        assert rot2.status_code == 200
        d2 = rot2.json()
        assert d2["status"] == "partial_manual_action_required"
        assert "remote-peer-99" in d2["unmanaged_peers_requiring_rejoin"]
    finally:
        s_peer.close()
        ctrl_srv.shutdown()
        ctrl_srv.server_close()
        try:
            asyncio.run_coroutine_threadsafe(gateway_app.peer_sync_server.stop(), sync_loop).result(timeout=5)
        finally:
            sync_loop.call_soon_threadsafe(sync_loop.stop)
            sync_thread.join(timeout=2)


def test_rotation_fail_closed_fallback_respawns_or_fails_on_unresponsive_worker(client, monkeypatch, tmp_path):
    """If managed worker refuses live control ack, gateway terminates & respawns with new key,
    or returns HTTP 500 failed if termination itself fails (never 200 OK with stale worker)."""
    env_file = tmp_path / ".env"
    monkeypatch.setattr(gateway_app, "get_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(gateway_app, "load_paired_peers", lambda: [])

    class HangingProc:
        pid = 919191
        def __init__(self, allow_kill):
            self.allow_kill = allow_kill
            self.killed = False
        def poll(self):
            return 0 if (self.allow_kill and self.killed) else None
        def kill(self):
            self.killed = True
        def wait(self, timeout=None):
            return 0

    # Case 1: Control endpoint unreachable, process terminates cleanly and respawns with rotated secret
    nm = gateway_app.NodeRuntimeManager()
    proc1 = HangingProc(allow_kill=True)
    nm.process = proc1
    nm.role = "worker"
    nm.control_url = "http://127.0.0.1:1/internal/rotate-cluster-key"
    nm.supervisor_token = "tok"
    nm.last_launch_args = {"role": "worker", "model": "mock.gguf", "peers": ""}
    respawned_with = {}

    def fake_respawn(**kwargs):
        respawned_with["secret"] = os.environ["AEROMESH_WORKER_SECRET"]
        respawned_with["kwargs"] = kwargs
        return {"status": "ok"}

    monkeypatch.setattr(nm, "start", fake_respawn)
    monkeypatch.setattr(gateway_app, "node_manager", nm)

    r1 = client.post("/api/cluster/pair/rotate")
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "completed"
    assert d1["managed_workers"][0]["method"] == "respawned"
    assert d1["managed_workers"][0]["verified"] is True
    assert proc1.killed is True
    assert respawned_with["secret"] == os.environ["AEROMESH_WORKER_SECRET"]

    # Case 2: Control fails AND process refuses to die -> fail closed HTTP 500
    nm2 = gateway_app.NodeRuntimeManager()
    nm2.process = HangingProc(allow_kill=False)
    nm2.role = "worker"
    nm2.control_url = "http://127.0.0.1:1/internal/rotate-cluster-key"
    nm2.supervisor_token = "tok"
    monkeypatch.setattr(gateway_app, "node_manager", nm2)

    r2 = client.post("/api/cluster/pair/rotate")
    assert r2.status_code == 500
    d2 = r2.json()
    assert d2["status"] == "failed"
    assert d2["managed_workers"][0]["method"] == "failed_revocation"
    assert d2["managed_workers"][0]["verified"] is False


def test_cluster_pair_v2_end_to_end_freshness_and_single_use(monkeypatch, tmp_path):
    """SPAKE2 v2 pairs host<->joiner, uses fresh ephemeral pB per connection, and closes on 1st use."""
    import asyncio
    import json as _json
    import socket

    monkeypatch.setenv("AEROMESH_WORKER_SECRET", "c" * 64)
    monkeypatch.setattr(gateway_app, "get_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(gateway_app, "get_tailscale_ip", lambda: "Not Connected")
    monkeypatch.setattr(gateway_app, "get_local_wifi_ip", lambda: "127.0.0.1")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]

    async def _run():
        mgr = gateway_app.ClusterPairingManager()
        st = await mgr.start(bind_host="127.0.0.1", preferred_port=free_port)
        try:
            assert st["protocol_version"] == 2
            assert st["transport_scope"] == "loopback"
            sess = st["session"]
            assert sess["active"] is True
            assert 1 <= sess["expires_in"] <= 180
            port = sess["port"]
            pin = sess["pin"]

            # Probe ephemeral pB freshness across two connections with the same active PIN
            pbs = []
            for _ in range(2):
                rd, wr = await asyncio.open_connection("127.0.0.1", port)
                line = await rd.readline()
                init_obj = _json.loads(line.decode("utf-8"))
                assert init_obj["protocol"] == "aeromesh-pair-v2"
                assert init_obj["version"] == 2
                pbs.append(init_obj["pB"])
                wr.close()
                await wr.wait_closed()
            assert pbs[0] != pbs[1], "Ephemeral SPAKE2 pB must differ across sockets"

            # Complete valid join
            res = await gateway_app._join_pairing_host(host_raw=f"127.0.0.1:{port}", pin_raw=pin)
            assert res["status"] == "paired"
            assert res["protocol_version"] == 2
            await asyncio.sleep(0.05)

            # Single-use consumption: host session closed automatically; second join must fail
            assert mgr.is_active() is False
            try:
                await gateway_app._join_pairing_host(host_raw=f"127.0.0.1:{port}", pin_raw=pin)
                assert False, "Second pairing attempt should fail after single-use close"
            except (RuntimeError, ValueError, PermissionError):
                pass
        finally:
            await mgr.stop()

    asyncio.run(_run())


def test_cluster_pair_v2_rejects_v1_downgrade_both_directions(monkeypatch, tmp_path):
    """Host rejects v1 hello with unsupported_pairing_protocol; joiner rejects v1 host banner."""
    import asyncio
    import json as _json
    import socket

    monkeypatch.setenv("AEROMESH_WORKER_SECRET", "d" * 64)
    monkeypatch.setattr(gateway_app, "get_data_dir", lambda: str(tmp_path))

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]

    async def _run():
        # 1. Legacy v1 client -> v2 host
        mgr = gateway_app.ClusterPairingManager()
        st = await mgr.start(bind_host="127.0.0.1", preferred_port=free_port)
        port = st["session"]["port"]
        try:
            rd, wr = await asyncio.open_connection("127.0.0.1", port)
            init_line = await rd.readline()
            assert _json.loads(init_line)["version"] == 2
            wr.write((_json.dumps({"op": "hello", "protocol": "aeromesh-pair-v1"}) + "\n").encode())
            await wr.drain()
            err = _json.loads((await rd.readline()).decode("utf-8"))
            assert err["ok"] is False
            assert err["error"] == "unsupported_pairing_protocol"
            wr.close()
            await wr.wait_closed()
        finally:
            await mgr.stop()

        # 2. Fake v1 host banner -> v2 joiner
        async def fake_v1_host(rd, wr):
            wr.write((_json.dumps({"ok": True, "protocol": "aeromesh-pair-v1", "version": 1}) + "\n").encode())
            await wr.drain()
            wr.close()
            await wr.wait_closed()

        srv = await asyncio.start_server(fake_v1_host, "127.0.0.1", 0)
        srv_port = srv.sockets[0].getsockname()[1]
        try:
            try:
                await gateway_app._join_pairing_host(host_raw=f"127.0.0.1:{srv_port}", pin_raw="482915")
                assert False, "Joiner must reject legacy v1 host"
            except ValueError as exc:
                assert "unsupported_pairing_protocol" in str(exc)
        finally:
            srv.close()
            await srv.wait_closed()

    asyncio.run(_run())


def test_cluster_pair_v2_concurrent_bruteforce_lockout(monkeypatch, tmp_path):
    """Concurrent wrong-PIN sockets cannot bypass PAIR_MAX_FAILED_ATTEMPTS and trigger pin_exhausted."""
    import asyncio
    import json as _json
    import socket
    import pairing_pake as pp

    monkeypatch.setenv("AEROMESH_WORKER_SECRET", "e" * 64)
    monkeypatch.setattr(gateway_app, "get_data_dir", lambda: str(tmp_path))

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]

    async def _run():
        mgr = gateway_app.ClusterPairingManager()
        st = await mgr.start(bind_host="127.0.0.1", preferred_port=free_port)
        port = st["session"]["port"]
        true_pin = st["session"]["pin"]
        wrong_pin = "999999" if true_pin != "999999" else "000000"

        async def bad_attempt(idx: int):
            try:
                rd, wr = await asyncio.open_connection("127.0.0.1", port)
            except OSError:
                return "closed"
            try:
                raw = await rd.readline()
                if not raw:
                    return "closed"
                init = _json.loads(raw.decode("utf-8"))
                if not init.get("ok"):
                    return init.get("error", "closed")
                js = pp.Spake2JoinerSession(f"attacker-{idx}", wrong_pin)
                pa, cj = js.start(init["host_id"], init["session_id"], bytes.fromhex(init["pB"]))
                wr.write(
                    (_json.dumps({
                        "op": "PAIR_AUTH",
                        "protocol": "aeromesh-pair-v2",
                        "version": 2,
                        "session_id": init["session_id"],
                        "joiner_id": f"attacker-{idx}",
                        "pA": pa.hex(),
                        "confirm_joiner": cj.hex(),
                    }) + "\n").encode("utf-8")
                )
                await wr.drain()
                resp = _json.loads((await rd.readline()).decode("utf-8"))
                assert resp["ok"] is False
                return resp.get("error", "")
            finally:
                wr.close()
                await wr.wait_closed()

        try:
            outcomes = await asyncio.gather(*(bad_attempt(i) for i in range(10)))
            assert mgr.failed_attempts <= gateway_app.PAIR_MAX_FAILED_ATTEMPTS
            assert mgr.pin_exhausted is True
            assert mgr.is_active() is False
            assert "pin_exhausted" in outcomes
            # Even valid PIN must fail after lockout
            try:
                await gateway_app._join_pairing_host(host_raw=f"127.0.0.1:{port}", pin_raw=true_pin)
                assert False, "Valid PIN must not succeed after pin_exhausted lockout"
            except (RuntimeError, PermissionError, ValueError):
                pass
        finally:
            await mgr.stop()

    asyncio.run(_run())


def test_cluster_pair_overlay_only_bind_policy(client, monkeypatch):
    """AEROMESH_PAIRING_BIND_OVERLAY_ONLY=1 fails closed without Tailscale and reports tailscale scope when active."""
    monkeypatch.setenv("AEROMESH_PAIRING_BIND_OVERLAY_ONLY", "1")
    monkeypatch.setattr(gateway_app, "get_tailscale_ip", lambda: "Not Connected")
    r_fail = client.post("/api/cluster/pair/start")
    assert r_fail.status_code == 500
    assert "AEROMESH_PAIRING_BIND_OVERLAY_ONLY" in r_fail.json()["detail"]

    bind, scope = gateway_app._resolve_pair_bind_host("0.0.0.0", ts_ip="100.64.12.34")
    assert bind == "100.64.12.34"
    assert scope == "tailscale"


def test_cluster_models_check_v2_errors_overlay_policy_and_staging_exclusion(client, monkeypatch, tmp_path):
    """
    Gateway /api/cluster/models/check surfaces v2 protocol/auth/integrity errors cleanly,
    staging `.aeromesh-sync-*.part` files are excluded from listings, and
    AEROMESH_SYNC_BIND_OVERLAY_ONLY fails closed without Tailscale.
    """
    import peer_model_sync as pms

    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)
    # Create one staging part file (must NEVER appear in local_llm_models or model manifest)
    (models_dir / ".aeromesh-sync-deadbeef.part").write_bytes(b"GGUF" + b"\x00" * 100)
    good_model = models_dir / "Real-Q4_K_M.gguf"
    good_model.write_bytes(b"GGUF" + (b"\x03\x00\x00\x00") + b"\x01\x00" * 8 + b"\x22" * 64)

    monkeypatch.setenv("AEROMESH_WORKER_SECRET", "f" * 64)
    monkeypatch.setattr(gateway_app, "get_models_dirs", lambda: [str(models_dir)])
    monkeypatch.setattr(gateway_app, "get_primary_models_dir", lambda: str(models_dir))

    # Staging files must be hidden from gateway local model lists
    assert gateway_app._local_llm_models() == ["Real-Q4_K_M.gguf"]

    async def fake_fetch_manifest(host, port, secret, timeout=3.5):
        if host == "10.0.0.1":
            raise pms.SyncProtocolError("Peer running v1")
        if host == "10.0.0.2":
            raise pms.SyncIntegrityError("AEAD InvalidTag")
        raise pms.SyncAuthError("Key mismatch")

    monkeypatch.setattr(gateway_app, "fetch_peer_manifest", fake_fetch_manifest)
    r = client.post("/api/cluster/models/check", json={"peers": ["10.0.0.1", "10.0.0.2", "10.0.0.3"]})
    assert r.status_code == 200
    data = r.json()
    assert data["sync_protocol_version"] == 2
    by_host = {p["host"]: p for p in data["peers"]}
    assert by_host["10.0.0.1"]["error_code"] == "unsupported_sync_protocol"
    assert by_host["10.0.0.2"]["error_code"] == "sync_integrity_failed"
    assert by_host["10.0.0.3"]["error_code"] == "sync_auth_failed"

    # Overlay-only sync bind fails closed when Tailscale absent, succeeds when active
    monkeypatch.setenv("AEROMESH_SYNC_BIND_OVERLAY_ONLY", "1")
    try:
        pms.resolve_sync_bind_host("0.0.0.0", ts_ip="Not Connected")
        assert False, "Expected overlay-only bind to fail closed without Tailscale"
    except RuntimeError as exc:
        assert "AEROMESH_SYNC_BIND_OVERLAY_ONLY" in str(exc)

    bind, scope = pms.resolve_sync_bind_host("0.0.0.0", ts_ip="100.64.22.10")
    assert bind == "100.64.22.10"
    assert scope == "tailscale"


def test_node_start_paired_peer_provenance_and_overlay_policy(client, monkeypatch, tmp_path):
    """
    Gateway /api/node/start and _validate_peers_csv bind non-loopback hops to
    paired_peers.json identities (<peer_id>@<ip:port>), reject unpaired or
    mismatched targets, propagate AEROMESH_PEER_ID into child env, and enforce
    AEROMESH_PIPELINE_OVERLAY_ONLY.
    """
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / "TestModel-Q4_K_M.gguf"
    model_path.write_bytes(b"GGUF" + b"\x00" * 64)

    monkeypatch.setattr(gateway_app, "get_models_dirs", lambda: [str(models_dir)])
    monkeypatch.setattr(
        gateway_app,
        "load_paired_peers",
        lambda: [
            {"id": "p1", "peer_id": "worker-ts-01", "worker_endpoint": "100.64.55.12:50052"},
            {"id": "p2", "peer_id": "worker-lan-02", "worker_endpoint": "192.168.1.44:50052"},
        ],
    )
    monkeypatch.delenv("AEROMESH_PIPELINE_OVERLAY_ONLY", raising=False)

    # Unpaired IP must fail closed with unpaired_peer_address
    r_unpaired = client.post(
        "/api/node/start",
        json={"role": "coordinator", "model": "TestModel-Q4_K_M.gguf", "peers": "192.168.1.99:50052"},
    )
    assert r_unpaired.status_code == 400
    assert "unpaired_peer_address" in r_unpaired.text

    # Paired IP with wrong explicit peer_id must fail closed with unpaired_peer_mismatch
    r_mismatch = client.post(
        "/api/node/start",
        json={
            "role": "coordinator",
            "model": "TestModel-Q4_K_M.gguf",
            "peers": "rogue-peer@100.64.55.12:50052",
        },
    )
    assert r_mismatch.status_code == 400
    assert "unpaired_peer_mismatch" in r_mismatch.text

    # Valid paired Tailscale + loopback hops run through real NodeRuntimeManager.start()
    import io
    captured = {}
    nm = gateway_app.NodeRuntimeManager()

    class FakeProc:
        pid = 42424

        def __init__(self, cmd, **kwargs):
            captured["cmd"] = cmd
            captured["env"] = kwargs.get("env", {})
            self.stdout = io.StringIO("")
            self._stopped = False

        def poll(self):
            return 0 if self._stopped else None

        def terminate(self):
            self._stopped = True

        def kill(self):
            self._stopped = True

        def wait(self, timeout=None):
            self._stopped = True
            return 0

    monkeypatch.setattr(gateway_app.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(gateway_app, "get_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(gateway_app, "node_manager", nm)

    try:
        r_ok = client.post(
            "/api/node/start",
            json={
                "role": "coordinator",
                "model": "TestModel-Q4_K_M.gguf",
                "peers": "100.64.55.12:50052,127.0.0.1:50062",
            },
        )
        assert r_ok.status_code == 200
        local_id = gateway_app._local_peer_id()
        expected_peers = f"worker-ts-01@100.64.55.12:50052,{local_id}@127.0.0.1:50062"
        assert "--peers" in captured["cmd"]
        assert captured["cmd"][captured["cmd"].index("--peers") + 1] == expected_peers
        assert captured["env"]["AEROMESH_PEER_ID"] == local_id

        # Overlay-only policy must reject both LAN paired peers and loopback hops
        monkeypatch.setenv("AEROMESH_PIPELINE_OVERLAY_ONLY", "1")
        r_lan_blocked = client.post(
            "/api/node/start",
            json={"role": "coordinator", "model": "TestModel-Q4_K_M.gguf", "peers": "192.168.1.44:50052"},
        )
        assert r_lan_blocked.status_code == 400
        assert "overlay_policy_violation" in r_lan_blocked.text

        r_loopback_blocked = client.post(
            "/api/node/start",
            json={"role": "coordinator", "model": "TestModel-Q4_K_M.gguf", "peers": "127.0.0.1:50052"},
        )
        assert r_loopback_blocked.status_code == 400
        assert "overlay_policy_violation" in r_loopback_blocked.text

        # Tailscale overlay paired peer remains allowed under overlay-only mode
        r_ts_ok = client.post(
            "/api/node/start",
            json={"role": "coordinator", "model": "TestModel-Q4_K_M.gguf", "peers": "100.64.55.12:50052"},
        )
        assert r_ts_ok.status_code == 200
        assert captured["cmd"][captured["cmd"].index("--peers") + 1] == "worker-ts-01@100.64.55.12:50052"
    finally:
        nm.stop()


def test_pairing_release_invite_identity_same_pin_exact_deadline_and_wake(monkeypatch):
    """Per-invite cleanup only touches its own invite (even with identical PIN), treats exact deadline as expired, and wakes pending writers."""
    import asyncio

    now_val = [1000.0]
    mgr = gateway_app.ClusterPairingManager(clock=lambda: now_val[0], peer_upsert=lambda p: None)

    inv1 = gateway_app._PairInviteSession(
        pin="482915",
        port=50053,
        bind_host="127.0.0.1",
        transport_scope="loopback",
        deadline=1180.0,
        captured_secret="s" * 64,
        captured_key_epoch=1,
    )
    inv2 = gateway_app._PairInviteSession(
        pin="482915",
        port=50054,
        bind_host="127.0.0.1",
        transport_scope="loopback",
        deadline=1200.0,
        captured_secret="s" * 64,
        captured_key_epoch=1,
    )

    class _FakeWriter:
        def __init__(self):
            self.closed = False
            self.writes = []

        def is_closing(self):
            return self.closed

        def write(self, data):
            self.writes.append(data)

        async def drain(self):
            return None

        def close(self):
            self.closed = True

        async def wait_closed(self):
            return None

    async def _run():
        ev1 = asyncio.Event()
        inv1.closed_event = ev1
        w1 = _FakeWriter()
        inv1.pending_writers.add(w1)

        mgr._session = inv2
        # Delayed cleanup for stale inv1 with SAME PIN must not clear or mutate inv2
        mgr._invalidate_invite(inv1)
        assert mgr._session is inv2
        assert inv2.active is True
        assert inv2.failed_attempts == 0
        assert ev1.is_set() is True
        assert w1.closed is True

        # Exact deadline equality counts as expired
        now_val[0] = 1200.0
        assert mgr.is_active() is False
        st = mgr.status_payload()
        assert st["session"] is None

    asyncio.run(_run())


def test_pairing_release_gates_races_competing_finishes_and_failures(monkeypatch):
    """Lifecycle gate enforces zero-write/no-upsert under Stop, exact expiry, replacement, lockout, rotation, competition, and write vs persist failures."""
    import asyncio
    import json as _json

    now_val = [100.0]
    peers_store = []

    class _RecordingWriter:
        def __init__(self, *, closing=False, fail_write=False):
            self.closing = closing
            self.fail_write = fail_write
            self.closed = False
            self.writes = []

        def is_closing(self):
            return self.closing or self.closed

        def write(self, data):
            if self.fail_write:
                raise OSError("broken pipe")
            self.writes.append(data)

        async def drain(self):
            return None

        def close(self):
            self.closed = True

        async def wait_closed(self):
            return None

    def _new_invite(pin="111222", deadline=280.0, epoch=1):
        return gateway_app._PairInviteSession(
            pin=pin,
            port=50053,
            bind_host="127.0.0.1",
            transport_scope="loopback",
            deadline=deadline,
            captured_secret="a" * 64,
            captured_key_epoch=epoch,
        )

    dummy_finish = {"ok": True, "op": "PAIR_FINISH", "protocol": "aeromesh-pair-v2", "version": 2, "session_id": "s1"}
    dummy_peer = {"id": "p1", "node_name": "n1", "worker_endpoint": "10.0.0.2:50052"}

    async def _run():
        # 1. Stop, exact expiry, replacement, lockout, rotation beating barrier -> 0 writes, 0 upserts
        for reason in ("stop", "expiry", "replace", "lockout", "rotate"):
            now_val[0] = 100.0
            peers_store.clear()
            monkeypatch.setattr(gateway_app, "_CLUSTER_KEY_EPOCH", 1)
            mgr = gateway_app.ClusterPairingManager(
                clock=lambda: now_val[0],
                peer_upsert=lambda p: peers_store.append(p),
            )
            inv = _new_invite(deadline=280.0, epoch=1)
            mgr._session = inv
            w = _RecordingWriter()
            gate = asyncio.Event()

            async def _held_commit():
                await gate.wait()
                return await mgr._commit_and_drain(inv, w, dummy_finish, dict(dummy_peer))

            task = asyncio.create_task(_held_commit())
            await asyncio.sleep(0)

            if reason == "stop":
                await mgr.stop()
            elif reason == "expiry":
                now_val[0] = 280.0
            elif reason == "replace":
                mgr._session = _new_invite(pin="333444", deadline=300.0, epoch=1)
            elif reason == "lockout":
                for _ in range(gateway_app.PAIR_MAX_FAILED_ATTEMPTS):
                    mgr._record_failed_attempt(inv)
            elif reason == "rotate":
                monkeypatch.setattr(gateway_app, "_CLUSTER_KEY_EPOCH", 2)

            gate.set()
            outcome, _ = await task
            assert outcome in ("unavailable", "pin_exhausted"), f"{reason} produced {outcome}"
            assert w.writes == [], f"{reason} must emit zero writes"
            assert peers_store == [], f"{reason} must not upsert peer"

        # 2. Old proof failure after replacement does not charge new invite
        now_val[0] = 100.0
        mgr = gateway_app.ClusterPairingManager(clock=lambda: now_val[0], peer_upsert=lambda p: peers_store.append(p))
        old_inv = _new_invite(pin="555666", deadline=280.0, epoch=1)
        new_inv = _new_invite(pin="555666", deadline=300.0, epoch=1)
        mgr._session = new_inv
        counted, _, exhausted = mgr._record_failed_attempt(old_inv)
        assert counted is False
        assert exhausted is False
        assert new_inv.failed_attempts == 0
        assert mgr.pin_exhausted is False

        # 3. Two competing finishes on same invite -> exactly 1 write, 1 upsert, 1 consumed
        peers_store.clear()
        monkeypatch.setattr(gateway_app, "_CLUSTER_KEY_EPOCH", 1)
        mgr = gateway_app.ClusterPairingManager(clock=lambda: now_val[0], peer_upsert=lambda p: peers_store.append(p))
        inv = _new_invite()
        mgr._session = inv
        w_a, w_b = _RecordingWriter(), _RecordingWriter()
        out_a, out_b = await asyncio.gather(
            mgr._commit_and_drain(inv, w_a, dummy_finish, dict(dummy_peer)),
            mgr._commit_and_drain(inv, w_b, dummy_finish, dict(dummy_peer)),
        )
        outcomes = sorted([out_a[0], out_b[0]])
        assert outcomes == ["committed", "unavailable"]
        assert len(w_a.writes) + len(w_b.writes) == 1
        assert len(peers_store) == 1
        assert inv.paired_count == 1
        assert mgr.is_active() is False

        # 4. Write failure retires invite with 0 upserts; peer-store error keeps invite consumed
        peers_store.clear()
        mgr_fail = gateway_app.ClusterPairingManager(clock=lambda: now_val[0], peer_upsert=lambda p: peers_store.append(p))
        inv_f = _new_invite()
        mgr_fail._session = inv_f
        w_bad = _RecordingWriter(fail_write=True)
        out_bad, _ = await mgr_fail._commit_and_drain(inv_f, w_bad, dummy_finish, dict(dummy_peer))
        assert out_bad == "write_failed"
        assert inv_f.paired_count == 0
        assert mgr_fail.is_active() is False
        assert peers_store == []

        def _failing_store(_p):
            raise OSError("disk full")

        mgr_pe = gateway_app.ClusterPairingManager(clock=lambda: now_val[0], peer_upsert=_failing_store)
        inv_pe = _new_invite()
        mgr_pe._session = inv_pe
        w_ok = _RecordingWriter()
        out_pe, err_pe = await mgr_pe._commit_and_drain(inv_pe, w_ok, dummy_finish, dict(dummy_peer))
        assert out_pe == "committed_persist_error"
        assert "disk full" in (err_pe or "")
        assert len(w_ok.writes) == 1
        assert inv_pe.paired_count == 1
        assert mgr_pe.is_active() is False

        # 5. Publication winning before stop retains enrollment and stop cleans up cleanly
        peers_store.clear()
        mgr_win = gateway_app.ClusterPairingManager(clock=lambda: now_val[0], peer_upsert=lambda p: peers_store.append(p))
        inv_w = _new_invite()
        mgr_win._session = inv_w
        w_win = _RecordingWriter()
        out_w, _ = await mgr_win._commit_and_drain(inv_w, w_win, dummy_finish, dict(dummy_peer))
        await mgr_win.stop()
        assert out_w == "committed"
        assert len(peers_store) == 1
        assert _json.loads(w_win.writes[0].decode())["op"] == "PAIR_FINISH"

    asyncio.run(_run())


def test_pairing_release_outgoing_join_revokes_host_at_publish_without_blocking_stop(monkeypatch, tmp_path):
    """Outgoing join does not hold control lock across network exchange and revokes active invite before adopting credentials."""
    import asyncio
    import json as _json
    import socket
    import pairing_pake as pp

    monkeypatch.setenv("AEROMESH_WORKER_SECRET", "1" * 64)
    monkeypatch.setattr(gateway_app, "get_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(gateway_app, "get_local_wifi_ip", lambda: "127.0.0.1")

    host_port = _reserve_loopback_port()

    async def _run():
        mgr = gateway_app.ClusterPairingManager()
        monkeypatch.setattr(gateway_app, "pairing_manager", mgr)
        st = await mgr.start(bind_host="127.0.0.1", preferred_port=host_port)
        hosted_port = st["session"]["port"]

        join_entered_net = asyncio.Event()
        release_remote_host = asyncio.Event()

        async def _slow_remote_host(rd, wr):
            hs = pp.Spake2HostSession("Remote-Host", "sid-remote", "654321")
            wr.write((_json.dumps({
                "ok": True,
                "op": "PAIR_INIT",
                "protocol": "aeromesh-pair-v2",
                "version": 2,
                "session_id": "sid-remote",
                "host_id": "Remote-Host",
                "pB": hs.public_message_bytes().hex(),
                "node_name": "Remote-Host",
                "worker_endpoint": "10.9.9.9:50052",
            }) + "\n").encode())
            await wr.drain()
            msg = _json.loads((await rd.readline()).decode())
            join_entered_net.set()
            await release_remote_host.wait()
            ch, n, ct = hs.finish_and_seal(
                msg["joiner_id"],
                bytes.fromhex(msg["pA"]),
                bytes.fromhex(msg["confirm_joiner"]),
                _json.dumps({"worker_secret": "9" * 64, "key_epoch": 5}).encode(),
            )
            wr.write((_json.dumps({
                "ok": True,
                "op": "PAIR_FINISH",
                "protocol": "aeromesh-pair-v2",
                "version": 2,
                "session_id": "sid-remote",
                "confirm_host": ch.hex(),
                "nonce": n.hex(),
                "ciphertext": ct.hex(),
            }) + "\n").encode())
            await wr.drain()
            wr.close()
            await wr.wait_closed()

        srv = await asyncio.start_server(_slow_remote_host, "127.0.0.1", 0)
        rem_port = srv.sockets[0].getsockname()[1]
        try:
            join_task = asyncio.create_task(
                gateway_app._join_pairing_host(host_raw=f"127.0.0.1:{rem_port}", pin_raw="654321")
            )
            await asyncio.wait_for(join_entered_net.wait(), timeout=15.0)
            # Local Stop MUST NOT block while join is paused on remote network exchange
            await asyncio.wait_for(mgr.stop(), timeout=1.0)
            assert mgr.is_active() is False

            # Restart another hosted invite and let outgoing join finish -> adopting credentials must revoke hosted invite
            await mgr.start(bind_host="127.0.0.1", preferred_port=hosted_port)
            assert mgr.is_active() is True
            release_remote_host.set()
            res = await asyncio.wait_for(join_task, timeout=15.0)
            assert res["status"] == "paired"
            assert mgr.is_active() is False
        finally:
            await mgr.stop()
            srv.close()
            await srv.wait_closed()

    asyncio.run(_run())


def test_node_start_paired_peer_provenance_and_overlay_policy(client, monkeypatch, tmp_path):
    """
    Gateway /api/node/start and _validate_peers_csv bind non-loopback hops to
    paired_peers.json identities (<peer_id>@<ip:port>), reject unpaired or
    mismatched targets, propagate AEROMESH_PEER_ID into child env, and enforce
    AEROMESH_PIPELINE_OVERLAY_ONLY.
    """
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)
    model_path = models_dir / "TestModel-Q4_K_M.gguf"
    model_path.write_bytes(b"GGUF" + b"\x00" * 64)

    monkeypatch.setattr(gateway_app, "get_models_dirs", lambda: [str(models_dir)])
    monkeypatch.setattr(
        gateway_app,
        "load_paired_peers",
        lambda: [
            {"id": "p1", "peer_id": "worker-ts-01", "worker_endpoint": "100.64.55.12:50052"},
            {"id": "p2", "peer_id": "worker-lan-02", "worker_endpoint": "192.168.1.44:50052"},
        ],
    )
    monkeypatch.delenv("AEROMESH_PIPELINE_OVERLAY_ONLY", raising=False)

    # Unpaired IP must fail closed with unpaired_peer_address
    r_unpaired = client.post(
        "/api/node/start",
        json={"role": "coordinator", "model": "TestModel-Q4_K_M.gguf", "peers": "192.168.1.99:50052"},
    )
    assert r_unpaired.status_code == 400
    assert "unpaired_peer_address" in r_unpaired.text

    # Paired IP with wrong explicit peer_id must fail closed with unpaired_peer_mismatch
    r_mismatch = client.post(
        "/api/node/start",
        json={
            "role": "coordinator",
            "model": "TestModel-Q4_K_M.gguf",
            "peers": "rogue-peer@100.64.55.12:50052",
        },
    )
    assert r_mismatch.status_code == 400
    assert "unpaired_peer_mismatch" in r_mismatch.text

    # Valid paired Tailscale + loopback hops run through real NodeRuntimeManager.start()
    import io
    captured = {}
    nm = gateway_app.NodeRuntimeManager()

    class FakeProc:
        pid = 42424

        def __init__(self, cmd, **kwargs):
            captured["cmd"] = cmd
            captured["env"] = kwargs.get("env", {})
            self.stdout = io.StringIO("")
            self._stopped = False

        def poll(self):
            return 0 if self._stopped else None

        def terminate(self):
            self._stopped = True

        def kill(self):
            self._stopped = True

        def wait(self, timeout=None):
            self._stopped = True
            return 0

    monkeypatch.setattr(gateway_app.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(gateway_app, "get_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(gateway_app, "node_manager", nm)

    try:
        r_ok = client.post(
            "/api/node/start",
            json={
                "role": "coordinator",
                "model": "TestModel-Q4_K_M.gguf",
                "peers": "100.64.55.12:50052,127.0.0.1:50062",
            },
        )
        assert r_ok.status_code == 200
        local_id = gateway_app._local_peer_id()
        expected_peers = f"worker-ts-01@100.64.55.12:50052,{local_id}@127.0.0.1:50062"
        assert "--peers" in captured["cmd"]
        assert captured["cmd"][captured["cmd"].index("--peers") + 1] == expected_peers
        assert captured["env"]["AEROMESH_PEER_ID"] == local_id

        # Overlay-only policy must reject both LAN paired peers and loopback hops
        monkeypatch.setenv("AEROMESH_PIPELINE_OVERLAY_ONLY", "1")
        r_lan_blocked = client.post(
            "/api/node/start",
            json={"role": "coordinator", "model": "TestModel-Q4_K_M.gguf", "peers": "192.168.1.44:50052"},
        )
        assert r_lan_blocked.status_code == 400
        assert "overlay_policy_violation" in r_lan_blocked.text

        r_loopback_blocked = client.post(
            "/api/node/start",
            json={"role": "coordinator", "model": "TestModel-Q4_K_M.gguf", "peers": "127.0.0.1:50052"},
        )
        assert r_loopback_blocked.status_code == 400
        assert "overlay_policy_violation" in r_loopback_blocked.text

        # Tailscale overlay paired peer remains allowed under overlay-only mode
        r_ts_ok = client.post(
            "/api/node/start",
            json={"role": "coordinator", "model": "TestModel-Q4_K_M.gguf", "peers": "100.64.55.12:50052"},
        )
        assert r_ts_ok.status_code == 200
        assert captured["cmd"][captured["cmd"].index("--peers") + 1] == "worker-ts-01@100.64.55.12:50052"
    finally:
        nm.stop()


def test_pairing_release_invite_identity_same_pin_exact_deadline_and_wake(monkeypatch):
    """Per-invite cleanup only touches its own invite (even with identical PIN), treats exact deadline as expired, and wakes pending writers."""
    import asyncio

    now_val = [1000.0]
    mgr = gateway_app.ClusterPairingManager(clock=lambda: now_val[0], peer_upsert=lambda p: None)

    inv1 = gateway_app._PairInviteSession(
        pin="482915",
        port=50053,
        bind_host="127.0.0.1",
        transport_scope="loopback",
        deadline=1180.0,
        captured_secret="s" * 64,
        captured_key_epoch=1,
    )
    inv2 = gateway_app._PairInviteSession(
        pin="482915",
        port=50054,
        bind_host="127.0.0.1",
        transport_scope="loopback",
        deadline=1200.0,
        captured_secret="s" * 64,
        captured_key_epoch=1,
    )

    class _FakeWriter:
        def __init__(self):
            self.closed = False
            self.writes = []

        def is_closing(self):
            return self.closed

        def write(self, data):
            self.writes.append(data)

        async def drain(self):
            return None

        def close(self):
            self.closed = True

        async def wait_closed(self):
            return None

    async def _run():
        ev1 = asyncio.Event()
        inv1.closed_event = ev1
        w1 = _FakeWriter()
        inv1.pending_writers.add(w1)

        mgr._session = inv2
        # Delayed cleanup for stale inv1 with SAME PIN must not clear or mutate inv2
        mgr._invalidate_invite(inv1)
        assert mgr._session is inv2
        assert inv2.active is True
        assert inv2.failed_attempts == 0
        assert ev1.is_set() is True
        assert w1.closed is True

        # Exact deadline equality counts as expired
        now_val[0] = 1200.0
        assert mgr.is_active() is False
        st = mgr.status_payload()
        assert st["session"] is None

    asyncio.run(_run())


def test_pairing_release_gates_races_competing_finishes_and_failures(monkeypatch):
    """Lifecycle gate enforces zero-write/no-upsert under Stop, exact expiry, replacement, lockout, rotation, competition, and write vs persist failures."""
    import asyncio
    import json as _json

    now_val = [100.0]
    peers_store = []

    class _RecordingWriter:
        def __init__(self, *, closing=False, fail_write=False):
            self.closing = closing
            self.fail_write = fail_write
            self.closed = False
            self.writes = []

        def is_closing(self):
            return self.closing or self.closed

        def write(self, data):
            if self.fail_write:
                raise OSError("broken pipe")
            self.writes.append(data)

        async def drain(self):
            return None

        def close(self):
            self.closed = True

        async def wait_closed(self):
            return None

    def _new_invite(pin="111222", deadline=280.0, epoch=1):
        return gateway_app._PairInviteSession(
            pin=pin,
            port=50053,
            bind_host="127.0.0.1",
            transport_scope="loopback",
            deadline=deadline,
            captured_secret="a" * 64,
            captured_key_epoch=epoch,
        )

    dummy_finish = {"ok": True, "op": "PAIR_FINISH", "protocol": "aeromesh-pair-v2", "version": 2, "session_id": "s1"}
    dummy_peer = {"id": "p1", "node_name": "n1", "worker_endpoint": "10.0.0.2:50052"}

    async def _run():
        # 1. Stop, exact expiry, replacement, lockout, rotation beating barrier -> 0 writes, 0 upserts
        for reason in ("stop", "expiry", "replace", "lockout", "rotate"):
            now_val[0] = 100.0
            peers_store.clear()
            monkeypatch.setattr(gateway_app, "_CLUSTER_KEY_EPOCH", 1)
            mgr = gateway_app.ClusterPairingManager(
                clock=lambda: now_val[0],
                peer_upsert=lambda p: peers_store.append(p),
            )
            inv = _new_invite(deadline=280.0, epoch=1)
            mgr._session = inv
            w = _RecordingWriter()
            gate = asyncio.Event()

            async def _held_commit():
                await gate.wait()
                return await mgr._commit_and_drain(inv, w, dummy_finish, dict(dummy_peer))

            task = asyncio.create_task(_held_commit())
            await asyncio.sleep(0)

            if reason == "stop":
                await mgr.stop()
            elif reason == "expiry":
                now_val[0] = 280.0
            elif reason == "replace":
                mgr._session = _new_invite(pin="333444", deadline=300.0, epoch=1)
            elif reason == "lockout":
                for _ in range(gateway_app.PAIR_MAX_FAILED_ATTEMPTS):
                    mgr._record_failed_attempt(inv)
            elif reason == "rotate":
                monkeypatch.setattr(gateway_app, "_CLUSTER_KEY_EPOCH", 2)

            gate.set()
            outcome, _ = await task
            assert outcome in ("unavailable", "pin_exhausted"), f"{reason} produced {outcome}"
            assert w.writes == [], f"{reason} must emit zero writes"
            assert peers_store == [], f"{reason} must not upsert peer"

        # 2. Old proof failure after replacement does not charge new invite
        now_val[0] = 100.0
        mgr = gateway_app.ClusterPairingManager(clock=lambda: now_val[0], peer_upsert=lambda p: peers_store.append(p))
        old_inv = _new_invite(pin="555666", deadline=280.0, epoch=1)
        new_inv = _new_invite(pin="555666", deadline=300.0, epoch=1)
        mgr._session = new_inv
        counted, _, exhausted = mgr._record_failed_attempt(old_inv)
        assert counted is False
        assert exhausted is False
        assert new_inv.failed_attempts == 0
        assert mgr.pin_exhausted is False

        # 3. Two competing finishes on same invite -> exactly 1 write, 1 upsert, 1 consumed
        peers_store.clear()
        monkeypatch.setattr(gateway_app, "_CLUSTER_KEY_EPOCH", 1)
        mgr = gateway_app.ClusterPairingManager(clock=lambda: now_val[0], peer_upsert=lambda p: peers_store.append(p))
        inv = _new_invite()
        mgr._session = inv
        w_a, w_b = _RecordingWriter(), _RecordingWriter()
        out_a, out_b = await asyncio.gather(
            mgr._commit_and_drain(inv, w_a, dummy_finish, dict(dummy_peer)),
            mgr._commit_and_drain(inv, w_b, dummy_finish, dict(dummy_peer)),
        )
        outcomes = sorted([out_a[0], out_b[0]])
        assert outcomes == ["committed", "unavailable"]
        assert len(w_a.writes) + len(w_b.writes) == 1
        assert len(peers_store) == 1
        assert inv.paired_count == 1
        assert mgr.is_active() is False

        # 4. Write failure retires invite with 0 upserts; peer-store error keeps invite consumed
        peers_store.clear()
        mgr_fail = gateway_app.ClusterPairingManager(clock=lambda: now_val[0], peer_upsert=lambda p: peers_store.append(p))
        inv_f = _new_invite()
        mgr_fail._session = inv_f
        w_bad = _RecordingWriter(fail_write=True)
        out_bad, _ = await mgr_fail._commit_and_drain(inv_f, w_bad, dummy_finish, dict(dummy_peer))
        assert out_bad == "write_failed"
        assert inv_f.paired_count == 0
        assert mgr_fail.is_active() is False
        assert peers_store == []

        def _failing_store(_p):
            raise OSError("disk full")

        mgr_pe = gateway_app.ClusterPairingManager(clock=lambda: now_val[0], peer_upsert=_failing_store)
        inv_pe = _new_invite()
        mgr_pe._session = inv_pe
        w_ok = _RecordingWriter()
        out_pe, err_pe = await mgr_pe._commit_and_drain(inv_pe, w_ok, dummy_finish, dict(dummy_peer))
        assert out_pe == "committed_persist_error"
        assert "disk full" in (err_pe or "")
        assert len(w_ok.writes) == 1
        assert inv_pe.paired_count == 1
        assert mgr_pe.is_active() is False

        # 5. Publication winning before stop retains enrollment and stop cleans up cleanly
        peers_store.clear()
        mgr_win = gateway_app.ClusterPairingManager(clock=lambda: now_val[0], peer_upsert=lambda p: peers_store.append(p))
        inv_w = _new_invite()
        mgr_win._session = inv_w
        w_win = _RecordingWriter()
        out_w, _ = await mgr_win._commit_and_drain(inv_w, w_win, dummy_finish, dict(dummy_peer))
        await mgr_win.stop()
        assert out_w == "committed"
        assert len(peers_store) == 1
        assert _json.loads(w_win.writes[0].decode())["op"] == "PAIR_FINISH"

    asyncio.run(_run())


def test_pairing_release_outgoing_join_revokes_host_at_publish_without_blocking_stop(monkeypatch, tmp_path):
    """Outgoing join does not hold control lock across network exchange and revokes active invite before adopting credentials."""
    import asyncio
    import json as _json
    import socket
    import pairing_pake as pp

    monkeypatch.setenv("AEROMESH_WORKER_SECRET", "1" * 64)
    monkeypatch.setattr(gateway_app, "get_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(gateway_app, "get_local_wifi_ip", lambda: "127.0.0.1")

    host_port = _reserve_loopback_port()

    async def _run():
        mgr = gateway_app.ClusterPairingManager()
        monkeypatch.setattr(gateway_app, "pairing_manager", mgr)
        st = await mgr.start(bind_host="127.0.0.1", preferred_port=host_port)
        hosted_port = st["session"]["port"]

        join_entered_net = asyncio.Event()
        release_remote_host = asyncio.Event()

        async def _slow_remote_host(rd, wr):
            hs = pp.Spake2HostSession("Remote-Host", "sid-remote", "654321")
            wr.write((_json.dumps({
                "ok": True,
                "op": "PAIR_INIT",
                "protocol": "aeromesh-pair-v2",
                "version": 2,
                "session_id": "sid-remote",
                "host_id": "Remote-Host",
                "pB": hs.public_message_bytes().hex(),
                "node_name": "Remote-Host",
                "worker_endpoint": "10.9.9.9:50052",
            }) + "\n").encode())
            await wr.drain()
            msg = _json.loads((await rd.readline()).decode())
            join_entered_net.set()
            await release_remote_host.wait()
            ch, n, ct = hs.finish_and_seal(
                msg["joiner_id"],
                bytes.fromhex(msg["pA"]),
                bytes.fromhex(msg["confirm_joiner"]),
                _json.dumps({"worker_secret": "9" * 64, "key_epoch": 5}).encode(),
            )
            wr.write((_json.dumps({
                "ok": True,
                "op": "PAIR_FINISH",
                "protocol": "aeromesh-pair-v2",
                "version": 2,
                "session_id": "sid-remote",
                "confirm_host": ch.hex(),
                "nonce": n.hex(),
                "ciphertext": ct.hex(),
            }) + "\n").encode())
            await wr.drain()
            wr.close()
            await wr.wait_closed()

        srv = await asyncio.start_server(_slow_remote_host, "127.0.0.1", 0)
        rem_port = srv.sockets[0].getsockname()[1]
        try:
            join_task = asyncio.create_task(
                gateway_app._join_pairing_host(host_raw=f"127.0.0.1:{rem_port}", pin_raw="654321")
            )
            await asyncio.wait_for(join_entered_net.wait(), timeout=15.0)
            # Local Stop MUST NOT block while join is paused on remote network exchange
            await asyncio.wait_for(mgr.stop(), timeout=1.0)
            assert mgr.is_active() is False

            # Restart another hosted invite and let outgoing join finish -> adopting credentials must revoke hosted invite
            await mgr.start(bind_host="127.0.0.1", preferred_port=hosted_port)
            assert mgr.is_active() is True
            release_remote_host.set()
            res = await asyncio.wait_for(join_task, timeout=15.0)
            assert res["status"] == "paired"
            assert mgr.is_active() is False
        finally:
            await mgr.stop()
            srv.close()
            await srv.wait_closed()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# API key rotation: managed-coordinator ownership and activation proof
# ---------------------------------------------------------------------------
OLD_ROTATION_KEY = "sk-old-rotation-key-not-secret"


class FakeRotationCoordinator:
    """In-process stand-in for the coordinator's protected model-list route."""

    def __init__(self, accepted_keys):
        self.accepted_keys = set(accepted_keys)
        self.models = {
            "object": "list",
            "data": [{"id": "TestModel-Q4_K_M.gguf", "object": "model", "is_active": True}],
        }
        self.requests = []

    def client(self, base_url):
        return _FakeRotationClient(self, base_url)


class _FakeRotationClient:
    def __init__(self, coordinator, base_url):
        self.coordinator = coordinator
        self.base_url = base_url

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url, headers=None, timeout=None):
        headers = dict(headers or {})
        self.coordinator.requests.append((self.base_url, url, headers))
        if url == "/health":
            return MockResponse(200, {"status": "ok"})
        token = headers.get("Authorization", "")
        key = token[len("Bearer "):] if token.startswith("Bearer ") else ""
        if key in self.coordinator.accepted_keys:
            return MockResponse(200, self.coordinator.models)
        return MockResponse(
            401,
            {
                "error": {
                    "message": "Invalid API key provided in Bearer token",
                    "type": "authentication_error",
                    "code": "invalid_api_key",
                }
            },
        )


class FakeSupervisor:
    """Fake ProcessSupervisor used by the rotation transaction."""

    def __init__(
        self,
        *,
        role="coordinator",
        listener_addr="127.0.0.1:8080",
        running=True,
        launch_age=0.0,
        stop_ok=True,
        start_ok=True,
        start_listener="127.0.0.1:8080",
        wait_result=None,
        on_start=None,
    ):
        self.lock = threading.RLock()
        self.role = role
        self.listener_addr = listener_addr
        self.running = running
        self.process = object() if running else None
        self.original_process = self.process
        self.launch_started_at = time.monotonic() - launch_age if running else None
        self.launch_args = {
            "role": role,
            "model": "TestModel-Q4_K_M.gguf",
            "peers": "100.64.55.12:50052",
            "layers": "0:10",
            "n_ctx": 8192,
            "ngl": -1,
            "bind": "127.0.0.1",
        }
        self.model = "TestModel-Q4_K_M.gguf"
        self.peers = self.launch_args["peers"]
        self.layers = self.launch_args["layers"]
        self.n_ctx = self.launch_args["n_ctx"]
        self.ngl = self.launch_args["ngl"]
        self.bind = self.launch_args["bind"]
        self.stop_ok = stop_ok
        self.start_ok = start_ok
        self.start_listener = start_listener
        self.wait_result = wait_result
        self.on_start = on_start
        self.stop_calls = []
        self.start_calls = []

    def is_running(self):
        return self.running

    def supervisor_snapshot(self):
        return {
            "running": self.running,
            "process": self.process,
            "role": self.role,
            "model": self.model,
            "peers": self.peers,
            "layers": self.layers,
            "n_ctx": self.n_ctx,
            "ngl": self.ngl,
            "bind": self.bind,
            "listener_addr": self.listener_addr,
            "launch_started_at": self.launch_started_at,
            "launch_args": dict(self.launch_args),
        }

    def stop_exact(self, proc):
        self.stop_calls.append(proc)
        if not self.stop_ok or proc is None or proc is not self.process:
            return False
        self.process = None
        self.running = False
        self.listener_addr = None
        self.launch_started_at = None
        return True

    def start(self, role, model, peers, layers="", n_ctx=None, ngl=None, bind=None):
        self.start_calls.append({
            "role": role,
            "model": model,
            "peers": peers,
            "layers": layers,
            "n_ctx": n_ctx,
            "ngl": ngl,
            "bind": bind,
        })
        if not self.start_ok:
            return {"status": "error", "message": "fake start failure"}
        self.process = object()
        self.running = True
        self.role = role
        self.model = model
        self.listener_addr = None
        self.launch_started_at = time.monotonic()
        if self.on_start:
            self.on_start()
        self.listener_addr = self.start_listener
        self.launch_started_at = time.monotonic()
        return {"status": "ok"}

    async def wait_listener_ready(self, proc, timeout):
        return self.wait_result if self.wait_result is not None else self.start_listener

    def is_current_child(self, proc):
        return proc is not None and proc is self.process and self.running


def _install_rotation_harness(monkeypatch, tmp_path, supervisor, accepted_keys=(OLD_ROTATION_KEY,)):
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "TestModel-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\x00" * 16)
    monkeypatch.setattr(gateway_app, "get_models_dirs", lambda: [str(models_dir)])
    monkeypatch.setattr(gateway_app, "get_primary_models_dir", lambda: str(models_dir))
    monkeypatch.setattr(gateway_app, "get_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(gateway_app, "get_local_wifi_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(gateway_app, "get_tailscale_ip", lambda: "Not Connected")
    monkeypatch.setenv("AEROMESH_API_KEY", OLD_ROTATION_KEY)
    monkeypatch.setattr(gateway_app, "node_manager", supervisor)

    coordinator = FakeRotationCoordinator(accepted_keys)
    monkeypatch.setattr(gateway_app, "_direct_loopback_client", coordinator.client)
    _patch_backend(monkeypatch)

    async def _noop_reset():
        return None

    monkeypatch.setattr(gateway_app, "reset_backend_client", _noop_reset)

    env_path = tmp_path / ".env"
    env_path.write_text(f"AEROMESH_API_KEY={OLD_ROTATION_KEY}\n", encoding="utf-8")
    return coordinator, env_path


def _assert_credentials_untouched(env_path, supervisor, old_content):
    assert env_path.read_text(encoding="utf-8") == old_content
    assert os.environ["AEROMESH_API_KEY"] == OLD_ROTATION_KEY
    assert supervisor.stop_calls == []
    assert supervisor.start_calls == []


@pytest.mark.parametrize(
    "supervisor_kwargs,backend_url,expected_status",
    [
        ({"role": "coordinator", "listener_addr": "127.0.0.1:8080"}, "http://192.168.1.50:8080", "external_rotation_required"),
        ({"role": "coordinator", "running": False, "listener_addr": None}, None, "external_rotation_required"),
        ({"role": "worker", "listener_addr": "127.0.0.1:8080"}, None, "external_rotation_required"),
        ({"role": "coordinator", "listener_addr": None, "launch_age": 600.0}, None, "external_rotation_required"),
        ({"role": "coordinator", "listener_addr": None, "launch_age": 0.0}, None, "coordinator_not_ready"),
    ],
)
def test_api_key_rotation_refuses_unowned_or_unverified_backend(
    client, monkeypatch, tmp_path, supervisor_kwargs, backend_url, expected_status
):
    supervisor = FakeSupervisor(**supervisor_kwargs)
    _install_rotation_harness(monkeypatch, tmp_path, supervisor)
    if backend_url:
        monkeypatch.setattr(gateway_app, "AEROMESH_BACKEND_URL", backend_url)
    before = (tmp_path / ".env").read_text(encoding="utf-8")

    response = client.post("/api/server/api-key/rotate")

    assert response.status_code == 409
    data = response.json()
    assert data["rotation_status"] == expected_status
    assert data["rotated"] is False
    assert data["restarted"] is False
    assert data["key_saved"] is False
    assert OLD_ROTATION_KEY not in response.text
    _assert_credentials_untouched(tmp_path / ".env", supervisor, before)


def test_api_key_rotation_completes_only_after_new_accepted_and_old_rejected(
    client, monkeypatch, tmp_path
):
    supervisor = FakeSupervisor()
    coordinator, env_path = _install_rotation_harness(monkeypatch, tmp_path, supervisor)
    supervisor.on_start = lambda: setattr(
        coordinator, "accepted_keys", {os.environ["AEROMESH_API_KEY"]}
    )

    response = client.post("/api/server/api-key/rotate")

    assert response.status_code == 200
    data = response.json()
    assert data["rotation_status"] == "completed"
    assert data["rotated"] is True
    assert data["restarted"] is True
    assert data["key_saved"] is True
    assert data["previous_key_rejected"] is True
    new_key = os.environ["AEROMESH_API_KEY"]
    assert new_key.startswith("sk-aeromesh-")
    assert f"AEROMESH_API_KEY={new_key}" in env_path.read_text(encoding="utf-8")
    assert OLD_ROTATION_KEY not in response.text
    assert len(supervisor.stop_calls) == 1
    assert supervisor.stop_calls[0] is supervisor.original_process
    assert len(supervisor.start_calls) == 1
    start_call = supervisor.start_calls[0]
    assert start_call["role"] == "coordinator"
    assert start_call["model"] == "TestModel-Q4_K_M.gguf"
    assert start_call["peers"] == "100.64.55.12:50052"
    assert start_call["layers"] == "0:10"
    assert start_call["n_ctx"] == 8192
    assert start_call["ngl"] == -1
    assert start_call["bind"] == "127.0.0.1"
    probes = [r for r in coordinator.requests if r[1] == "/v1/models"]
    assert probes and all(r[2].get("Authorization", "").startswith("Bearer ") for r in probes)
    assert any(r[2]["Authorization"] == f"Bearer {new_key}" for r in probes)
    assert any(r[2]["Authorization"] == f"Bearer {OLD_ROTATION_KEY}" for r in probes)


def test_api_key_rotation_pending_when_replacement_still_accepts_previous_key(
    client, monkeypatch, tmp_path
):
    supervisor = FakeSupervisor()
    coordinator, env_path = _install_rotation_harness(monkeypatch, tmp_path, supervisor)
    # The replacement keeps accepting both credentials: explicit previous-key acceptance.
    supervisor.on_start = lambda: coordinator.accepted_keys.add(os.environ["AEROMESH_API_KEY"])

    response = client.post("/api/server/api-key/rotate")

    assert response.status_code == 503
    data = response.json()
    assert data["rotation_status"] == "activation_pending"
    assert data["rotated"] is False
    assert data["restarted"] is False
    assert data["key_saved"] is True
    assert data["replacement_stopped"] is True
    assert data["previous_key_rejected"] is False
    assert OLD_ROTATION_KEY not in response.text
    assert f"AEROMESH_API_KEY={os.environ['AEROMESH_API_KEY']}" in env_path.read_text(encoding="utf-8")
    # Original child + replacement both confirmed stopped.
    assert len(supervisor.stop_calls) == 2


def test_api_key_rotation_pending_on_ambiguous_authentication(
    client, monkeypatch, tmp_path
):
    supervisor = FakeSupervisor()
    coordinator, env_path = _install_rotation_harness(monkeypatch, tmp_path, supervisor)
    # Neither key is accepted: the new key is not proven and the old one is not an explicit 200.
    supervisor.on_start = lambda: coordinator.accepted_keys.clear()

    response = client.post("/api/server/api-key/rotate")

    assert response.status_code == 503
    data = response.json()
    assert data["rotation_status"] == "activation_pending"
    assert data["key_saved"] is True
    assert data["replacement_stopped"] is False
    assert data["previous_key_rejected"] is False
    assert OLD_ROTATION_KEY not in response.text
    new_key = os.environ["AEROMESH_API_KEY"]
    assert new_key.startswith("sk-aeromesh-")
    assert f"AEROMESH_API_KEY={new_key}" in env_path.read_text(encoding="utf-8")
    assert len(supervisor.stop_calls) == 1


def test_api_key_rotation_pending_when_replacement_never_becomes_ready(
    client, monkeypatch, tmp_path
):
    supervisor = FakeSupervisor(wait_result="", start_listener="127.0.0.1:8080")
    coordinator, env_path = _install_rotation_harness(monkeypatch, tmp_path, supervisor)

    response = client.post("/api/server/api-key/rotate")

    assert response.status_code == 503
    data = response.json()
    assert data["rotation_status"] == "activation_pending"
    assert data["key_saved"] is True
    assert data["rotated"] is False
    new_key = os.environ["AEROMESH_API_KEY"]
    assert new_key.startswith("sk-aeromesh-")
    assert f"AEROMESH_API_KEY={new_key}" in env_path.read_text(encoding="utf-8")


def test_api_key_rotation_fails_without_saving_when_original_child_will_not_exit(
    client, monkeypatch, tmp_path
):
    supervisor = FakeSupervisor(stop_ok=False)
    coordinator, env_path = _install_rotation_harness(monkeypatch, tmp_path, supervisor)
    before = env_path.read_text(encoding="utf-8")

    response = client.post("/api/server/api-key/rotate")

    assert response.status_code == 500
    data = response.json()
    assert data["rotation_status"] == "failed"
    assert data["key_saved"] is False
    assert OLD_ROTATION_KEY not in response.text
    assert len(supervisor.stop_calls) == 1
    assert supervisor.start_calls == []
    assert env_path.read_text(encoding="utf-8") == before
    assert os.environ["AEROMESH_API_KEY"] == OLD_ROTATION_KEY


def test_api_key_rotation_fails_without_spawning_when_save_fails(
    client, monkeypatch, tmp_path
):
    supervisor = FakeSupervisor()
    _install_rotation_harness(monkeypatch, tmp_path, supervisor)
    before = (tmp_path / ".env").read_text(encoding="utf-8")

    def _fail_upsert(key, value):
        raise OSError("disk full")

    monkeypatch.setattr(gateway_app, "_upsert_env_var", _fail_upsert)

    response = client.post("/api/server/api-key/rotate")

    assert response.status_code == 500
    data = response.json()
    assert data["rotation_status"] == "failed"
    assert data["key_saved"] is False
    assert OLD_ROTATION_KEY not in response.text
    assert len(supervisor.stop_calls) == 1
    assert supervisor.start_calls == []
    assert (tmp_path / ".env").read_text(encoding="utf-8") == before
    assert os.environ["AEROMESH_API_KEY"] == OLD_ROTATION_KEY


class _FakeStdout:
    def __init__(self, lines):
        self._lines = list(lines)

    def readline(self):
        return self._lines.pop(0) if self._lines else ""

    def close(self):
        pass


def test_api_key_rotation_listener_marker_binds_to_current_child_only(
    monkeypatch, tmp_path
):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "TestModel-Q4_K_M.gguf").write_bytes(b"GGUF" + b"\x00" * 16)
    monkeypatch.setattr(gateway_app, "get_models_dirs", lambda: [str(models_dir)])
    monkeypatch.setattr(gateway_app, "get_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(gateway_app.subprocess, "run", lambda *a, **k: None)

    spawned = []

    class FakeProc:
        def __init__(self, cmd, **kwargs):
            self.pid = 9000 + len(spawned)
            self.stdout = _FakeStdout(["AEROMESH_LISTENER_READY addr=127.0.0.1:8080\n"])
            self._stopped = False
            spawned.append(self)

        def poll(self):
            return 0 if self._stopped else None

        def kill(self):
            self._stopped = True

        def wait(self, timeout=None):
            self._stopped = True
            return 0

    monkeypatch.setattr(gateway_app.subprocess, "Popen", FakeProc)

    manager = gateway_app.NodeRuntimeManager()
    manager.start("coordinator", "TestModel-Q4_K_M.gguf", "", n_ctx=4096, ngl=0, bind="127.0.0.1")

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and manager.supervisor_snapshot()["listener_addr"] is None:
        time.sleep(0.01)
    assert manager.supervisor_snapshot()["listener_addr"] == "127.0.0.1:8080"
    first_proc = manager.supervisor_snapshot()["process"]

    # A new launch must clear readiness and ignore markers from the replaced child.
    manager.start("coordinator", "TestModel-Q4_K_M.gguf", "", n_ctx=4096, ngl=0, bind="127.0.0.1")
    assert manager.listener_addr is None
    manager._record_listener_ready(first_proc, "127.0.0.1:9999")
    assert manager.listener_addr is None

    assert manager.stop() is True
    assert manager.listener_addr is None


def _run_gateway_download_with_mock_transport(
    monkeypatch,
    tmp_path,
    initial_url: str,
    handler,
    *,
    filename: str = "TestModel-Q4_K_M.gguf",
    hf_token: str = "hf_dummy_secret_token",
    cancel_on_request: int | None = None,
):
    import httpx
    import uuid

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(gateway_app, "get_primary_models_dir", lambda: str(models_dir))

    download_id = f"dl_{uuid.uuid4().hex[:10]}"
    with gateway_app._DOWNLOAD_LOCK:
        gateway_app._DOWNLOAD_TASKS[download_id] = {
            "id": download_id,
            "filename": filename,
            "repo": "owner/repo",
            "status": "starting",
            "downloaded_bytes": 0,
            "total_bytes": 0,
            "percent": 0.0,
            "speed_mbps": 0.0,
            "eta_seconds": 0,
            "error": None,
        }
        gateway_app._DOWNLOAD_CANCEL[download_id] = False

    captured = []
    client_kwargs = []
    real_async_client = gateway_app.httpx.AsyncClient

    def wrapped_handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
            }
        )
        if cancel_on_request is not None and len(captured) >= cancel_on_request:
            gateway_app._DOWNLOAD_CANCEL[download_id] = True
        return handler(request, len(captured))

    def fake_async_client(*args, **kwargs):
        client_kwargs.append(dict(kwargs))
        kwargs["transport"] = httpx.MockTransport(wrapped_handler)
        return real_async_client(*args, **kwargs)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(gateway_app.httpx, "AsyncClient", fake_async_client)
            asyncio.run(
                gateway_app._run_model_download_task(
                    download_id,
                    initial_url,
                    filename,
                    "owner/repo",
                    hf_token,
                )
            )
        with gateway_app._DOWNLOAD_LOCK:
            task = dict(gateway_app._DOWNLOAD_TASKS[download_id])
        cancel_leftover = download_id in gateway_app._DOWNLOAD_CANCEL
    finally:
        with gateway_app._DOWNLOAD_LOCK:
            gateway_app._DOWNLOAD_TASKS.pop(download_id, None)
            gateway_app._DOWNLOAD_CANCEL.pop(download_id, None)

    return task, captured, client_kwargs, cancel_leftover, models_dir


def test_model_download_redirects_block_before_send(monkeypatch, tmp_path):
    import httpx

    # 1. Disallowed initial URL performs zero requests and creates zero files.
    for bad_url in (
        "http://huggingface.co/owner/repo/resolve/main/model.gguf",
        "https://evil-huggingface.co/model.gguf",
        "https://user:pass@huggingface.co/owner/repo/resolve/main/model.gguf",
    ):
        task, captured, _, cancel_leftover, models_dir = _run_gateway_download_with_mock_transport(
            monkeypatch,
            tmp_path / "init_bad",
            bad_url,
            lambda req, idx: httpx.Response(200, content=b"GGUF" + b"\x00" * 16),
        )
        assert captured == []
        assert task["status"] == "error"
        assert not cancel_leftover
        assert list(models_dir.iterdir()) == []

    # 2. Disallowed redirect, non-HTTPS redirect, missing Location, or multi-Location
    # stops after the last allowed request without touching the redirect target.
    bad_redirect_responses = [
        httpx.Response(302, headers={"Location": "https://evil.example/payload.gguf?sig=secret_sig_val"}),
        httpx.Response(302, headers={"Location": "https://not-hf.co/payload.gguf"}),
        httpx.Response(307, headers={"Location": "http://huggingface.co/insecure.gguf"}),
        httpx.Response(302, headers={"Location": "https://user@huggingface.co/model.gguf"}),
        httpx.Response(302),
        httpx.Response(
            302,
            headers=[
                ("Location", "https://huggingface.co/one.gguf"),
                ("Location", "https://huggingface.co/two.gguf"),
            ],
        ),
        httpx.Response(303, headers={"Location": "   "}),
        httpx.Response(302, headers={"Location": "https://[invalid"}),
        httpx.Response(302, headers={"Location": "//evil.example/payload.gguf"}),
        httpx.Response(302, headers={"Location": "ftp://huggingface.co/file.gguf"}),
    ]
    for idx_case, redir_resp in enumerate(bad_redirect_responses):
        def handler(request, call_idx, resp=redir_resp):
            if call_idx == 1:
                return resp
            return httpx.Response(200, content=b"GGUF" + b"\x00" * 16)

        task, captured, client_kwargs, cancel_leftover, models_dir = (
            _run_gateway_download_with_mock_transport(
                monkeypatch,
                tmp_path / f"redir_bad_{idx_case}",
                "https://huggingface.co/owner/repo/resolve/main/model.gguf",
                handler,
                hf_token="hf_secret_abc",
            )
        )
        assert len(captured) == 1, f"case {idx_case} sent extra request: {captured}"
        assert captured[0]["url"] == "https://huggingface.co/owner/repo/resolve/main/model.gguf"
        assert task["status"] == "error"
        assert not cancel_leftover
        assert list(models_dir.iterdir()) == []
        assert "hf_secret_abc" not in (task.get("error") or "")
        assert "secret_sig_val" not in (task.get("error") or "")
        assert client_kwargs and client_kwargs[0].get("follow_redirects") is False


def test_model_download_redirects_allow_provider_chain(monkeypatch, tmp_path):
    import httpx

    def handler(request, call_idx):
        if call_idx == 1:
            return httpx.Response(302, headers={"Location": "/owner/repo/resolve/main/mirror.gguf"})
        if call_idx == 2:
            return httpx.Response(
                307,
                headers={
                    "Location": "https://cas-bridge.xethub.hf.co/obj/blob?X-Amz-Signature=signed_blob_tok"
                },
            )
        if call_idx == 3:
            # Returning to initial origin must keep Authorization dropped.
            return httpx.Response(
                308,
                headers={"Location": "https://huggingface.co/cdn-final/model.gguf?sig=final_sig"},
            )
        return httpx.Response(
            200,
            headers={"content-length": "20"},
            content=b"GGUF" + b"\x00" * 16,
        )

    task, captured, _, cancel_leftover, models_dir = _run_gateway_download_with_mock_transport(
        monkeypatch,
        tmp_path,
        "https://huggingface.co/owner/repo/resolve/main/model.gguf",
        handler,
        hf_token="hf_dummy_bearer",
    )

    assert task["status"] == "completed"
    assert not cancel_leftover
    assert [c["url"] for c in captured] == [
        "https://huggingface.co/owner/repo/resolve/main/model.gguf",
        "https://huggingface.co/owner/repo/resolve/main/mirror.gguf",
        "https://cas-bridge.xethub.hf.co/obj/blob?X-Amz-Signature=signed_blob_tok",
        "https://huggingface.co/cdn-final/model.gguf?sig=final_sig",
    ]
    assert captured[0]["auth"] == "Bearer hf_dummy_bearer"
    assert captured[1]["auth"] == "Bearer hf_dummy_bearer"
    assert captured[2]["auth"] is None
    assert captured[3]["auth"] is None
    assert (models_dir / "TestModel-Q4_K_M.gguf").is_file()


def test_model_download_redirects_cap_and_cancel(monkeypatch, tmp_path):
    import httpx

    # 1. Repeating chain stops after 10 followed redirects (11 requests total).
    task_cap, captured_cap, _, cancel_leftover, models_dir = (
        _run_gateway_download_with_mock_transport(
            monkeypatch,
            tmp_path / "cap",
            "https://huggingface.co/owner/repo/resolve/main/model.gguf",
            lambda req, idx: httpx.Response(
                302,
                headers={"Location": f"https://huggingface.co/owner/repo/resolve/main/hop-{idx}.gguf"},
            ),
        )
    )
    assert len(captured_cap) == 11
    assert task_cap["status"] == "error"
    assert not cancel_leftover
    assert list((tmp_path / "cap" / "models").iterdir()) == []

    # 2. Cancellation triggered on first response stops before sending hop 2.
    task_cancel, captured_cancel, _, cancel_leftover2, _ = (
        _run_gateway_download_with_mock_transport(
            monkeypatch,
            tmp_path / "cancel",
            "https://huggingface.co/owner/repo/resolve/main/model.gguf",
            lambda req, idx: httpx.Response(
                302,
                headers={"Location": "https://cdn-lfs.huggingface.co/next.gguf"},
            ),
            cancel_on_request=1,
        )
    )
    assert len(captured_cancel) == 1
    assert task_cancel["status"] == "cancelled"
    assert not cancel_leftover2
    assert list((tmp_path / "cancel" / "models").iterdir()) == []


def test_model_download_redirects_stream_final_response(monkeypatch, tmp_path):
    import httpx

    payload = b"GGUF" + b"\x01\x02\x03\x04" * 8

    def ok_handler(request, idx):
        if idx == 1:
            return httpx.Response(
                302,
                headers={"Location": "https://cdn-lfs.huggingface.co/file.gguf?X-Amz-Signature=top_secret_sig"},
            )
        return httpx.Response(
            200,
            headers={"content-length": str(len(payload))},
            content=payload,
        )

    task_ok, captured_ok, _, cancel_leftover_ok, models_dir_ok = (
        _run_gateway_download_with_mock_transport(
            monkeypatch,
            tmp_path / "ok",
            "https://huggingface.co/owner/repo/resolve/main/model.gguf",
            ok_handler,
            hf_token="hf_stream_secret",
        )
    )
    assert task_ok["status"] == "completed"
    assert not cancel_leftover_ok
    dest = models_dir_ok / "TestModel-Q4_K_M.gguf"
    assert dest.read_bytes() == payload
    assert not (models_dir_ok / "TestModel-Q4_K_M.gguf.part").exists()
    assert len(captured_ok) == 2

    # Error responses (e.g. non-200 or network error with signed query) must not create
    # output files or leak tokens/signed query strings into the error status.
    def err_handler(request, idx):
        if idx == 1:
            return httpx.Response(
                302,
                headers={"Location": "https://cdn-lfs.huggingface.co/file.gguf?X-Amz-Signature=leak_check_sig"},
            )
        raise httpx.ConnectError("connection reset", request=request)

    task_err, captured_err, _, cancel_leftover_err, models_dir_err = (
        _run_gateway_download_with_mock_transport(
            monkeypatch,
            tmp_path / "err",
            "https://huggingface.co/owner/repo/resolve/main/model.gguf",
            err_handler,
            hf_token="hf_never_leak_me",
        )
    )
    assert task_err["status"] == "error"
    assert not cancel_leftover_err
    assert list(models_dir_err.iterdir()) == []
    err_text = task_err.get("error") or ""
    assert "hf_never_leak_me" not in err_text
    assert "leak_check_sig" not in err_text


def _reserve_loopback_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


SHARED_V2_HOST_METADATA = {
    "node_name": "Studio-Alpha-Node",
    "gpu": "NVIDIA RTX 4060",
    "wifi_ip": "192.168.10.25",
    "tailscale_ip": "100.64.10.25",
    "worker_endpoint": "100.64.10.25:50052",
    "models": [
        "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "Llama-3.2-3B-日本語-Q4_K_M.gguf",
    ],
}


def test_pairing_inventory_public_challenge_and_probe(monkeypatch, tmp_path):
    import json as _json

    monkeypatch.setattr(gateway_app, "get_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(gateway_app, "get_local_wifi_ip", lambda: "192.168.10.25")
    monkeypatch.setattr(gateway_app, "get_tailscale_ip", lambda: "100.64.10.25")
    monkeypatch.setattr(gateway_app, "_local_node_name", lambda: "Secret-Workstation-Name")
    monkeypatch.setattr(gateway_app, "get_gpu_summary", lambda: "NVIDIA RTX 4090 24GB")
    monkeypatch.setattr(
        gateway_app,
        "_local_llm_models",
        lambda: ["Private-Confidential-Model-Q4_K_M.gguf"],
    )

    host_port = _reserve_loopback_port()

    async def _run():
        mgr = gateway_app.ClusterPairingManager()
        st = await mgr.start(bind_host="127.0.0.1", preferred_port=host_port)
        port = st["session"]["port"]
        try:
            rd, wr = await asyncio.open_connection("127.0.0.1", port)
            try:
                init_msg = _json.loads((await rd.readline()).decode("utf-8"))
                assert set(init_msg.keys()) == {
                    "ok",
                    "op",
                    "protocol",
                    "version",
                    "session_id",
                    "host_id",
                    "pB",
                    "transport_scope",
                    "expires_in",
                }
                assert init_msg["host_id"] == gateway_app._opaque_pair_host_id(init_msg["session_id"])
                assert "Secret-Workstation-Name" not in _json.dumps(init_msg)
                assert "Private-Confidential" not in _json.dumps(init_msg)

                wr.write(b'{"op": "probe"}\n')
                await wr.drain()
                probe_reply = _json.loads((await rd.readline()).decode("utf-8"))
                assert set(probe_reply.keys()) == {
                    "ok",
                    "protocol",
                    "version",
                    "pair_port",
                    "expires_in",
                    "transport_scope",
                }
                assert probe_reply["pair_port"] == port
            finally:
                wr.close()
                await wr.wait_closed()
        finally:
            await mgr.stop()

    asyncio.run(_run())


def test_pairing_inventory_valid_with_protected_metadata(monkeypatch, tmp_path):
    import json as _json

    monkeypatch.setattr(gateway_app, "get_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(gateway_app, "get_local_wifi_ip", lambda: "192.168.10.25")
    monkeypatch.setattr(gateway_app, "get_tailscale_ip", lambda: "100.64.10.25")
    monkeypatch.setattr(gateway_app, "_local_node_name", lambda: SHARED_V2_HOST_METADATA["node_name"])
    monkeypatch.setattr(gateway_app, "get_gpu_summary", lambda: SHARED_V2_HOST_METADATA["gpu"])
    monkeypatch.setattr(gateway_app, "_local_llm_models", lambda: list(SHARED_V2_HOST_METADATA["models"]))

    # Also verify shared v2 plaintext fixture round-trip compatibility.
    shared_pt = gateway_app._budget_sealed_finish_plaintext(
        "shared-sid",
        "z" * 64,
        gateway_app._secret_fingerprint("z" * 64),
        4,
        "host-shared",
        SHARED_V2_HOST_METADATA,
    )
    parsed_shared = gateway_app._extract_authenticated_host_metadata(_json.loads(shared_pt), "10.0.0.9")
    assert parsed_shared["node_name"] == SHARED_V2_HOST_METADATA["node_name"]
    assert parsed_shared["worker_endpoint"] == SHARED_V2_HOST_METADATA["worker_endpoint"]
    assert parsed_shared["models"] == SHARED_V2_HOST_METADATA["models"]

    host_port = _reserve_loopback_port()

    async def _run():
        host_mgr = gateway_app.ClusterPairingManager()
        monkeypatch.setattr(gateway_app, "pairing_manager", host_mgr)
        st = await host_mgr.start(bind_host="127.0.0.1", preferred_port=host_port)
        port = st["session"]["port"]
        pin = st["session"]["pin"]
        try:
            res = await gateway_app._join_pairing_host(
                host_raw=f"127.0.0.1:{port}",
                pin_raw=pin,
            )
            assert res["status"] == "paired"
            assert res["paired_with"] == SHARED_V2_HOST_METADATA["node_name"]
            peers = gateway_app.load_paired_peers()
            assert len(peers) >= 1
            peer = peers[0]
            assert peer["node_name"] == SHARED_V2_HOST_METADATA["node_name"]
            assert peer["worker_endpoint"] == SHARED_V2_HOST_METADATA["worker_endpoint"]
            assert peer["models"] == SHARED_V2_HOST_METADATA["models"]
            assert peer["cluster_fingerprint"] == gateway_app._secret_fingerprint(
                os.environ["AEROMESH_WORKER_SECRET"]
            )
        finally:
            await host_mgr.stop()

    asyncio.run(_run())


def test_pairing_inventory_invalid_proof_revoked_and_tampered_ciphertext(monkeypatch, tmp_path):
    import json as _json
    import pairing_pake as pp

    monkeypatch.setattr(gateway_app, "get_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(gateway_app, "_local_node_name", lambda: "Sensitive-Host")
    monkeypatch.setattr(gateway_app, "_local_llm_models", lambda: ["Sensitive-Model.gguf"])

    host_port = _reserve_loopback_port()

    async def _run():
        mgr = gateway_app.ClusterPairingManager()
        st = await mgr.start(bind_host="127.0.0.1", preferred_port=host_port)
        port = st["session"]["port"]
        pin = st["session"]["pin"]
        wrong_pin = "000000" if pin != "000000" else "111111"
        try:
            # 1. Invalid proof releases zero metadata and fails.
            with pytest.raises(PermissionError):
                await gateway_app._join_pairing_host(host_raw=f"127.0.0.1:{port}", pin_raw=wrong_pin)
            assert gateway_app.load_paired_peers() == []

            # 2. Revoked invite releases zero metadata.
            await mgr.stop()
            with pytest.raises(Exception):
                await gateway_app._join_pairing_host(host_raw=f"127.0.0.1:{port}", pin_raw=pin)
            assert gateway_app.load_paired_peers() == []
        finally:
            await mgr.stop()

        # 3. Tampered PAIR_FINISH ciphertext rejects before persisting secret or peer.
        monkeypatch.setenv("AEROMESH_WORKER_SECRET", "original-secret-stays-intact-1234")
        async def _tampered_server(rd, wr):
            sid = "sid-tamper"
            hid = gateway_app._opaque_pair_host_id(sid)
            hs = pp.Spake2HostSession(hid, sid, "654321")
            wr.write((_json.dumps({
                "ok": True,
                "op": "PAIR_INIT",
                "protocol": "aeromesh-pair-v2",
                "version": 2,
                "session_id": sid,
                "host_id": hid,
                "pB": hs.public_message_bytes().hex(),
                "transport_scope": "lan",
                "expires_in": 180,
            }) + "\n").encode("utf-8"))
            await wr.drain()
            msg = _json.loads((await rd.readline()).decode("utf-8"))
            ch, nonce, ct = hs.finish_and_seal(
                msg["joiner_id"],
                bytes.fromhex(msg["pA"]),
                bytes.fromhex(msg["confirm_joiner"]),
                b'{"worker_secret":"' + b"x" * 64 + b'"}',
            )
            bad_ct = bytes([ct[0] ^ 0xFF]) + ct[1:]
            wr.write((_json.dumps({
                "ok": True,
                "op": "PAIR_FINISH",
                "protocol": "aeromesh-pair-v2",
                "version": 2,
                "session_id": sid,
                "confirm_host": ch.hex(),
                "nonce": nonce.hex(),
                "ciphertext": bad_ct.hex(),
            }) + "\n").encode("utf-8"))
            await wr.drain()
            wr.close()

        srv = await asyncio.start_server(_tampered_server, "127.0.0.1", 0)
        bad_port = srv.sockets[0].getsockname()[1]
        try:
            with pytest.raises(ValueError, match="cryptographic verification failed"):
                await gateway_app._join_pairing_host(
                    host_raw=f"127.0.0.1:{bad_port}",
                    pin_raw="654321",
                )
            assert os.environ["AEROMESH_WORKER_SECRET"] == "original-secret-stays-intact-1234"
            assert gateway_app.load_paired_peers() == []
        finally:
            srv.close()
            await srv.wait_closed()

    asyncio.run(_run())


def test_pairing_inventory_large_unicode_within_frame_cap(monkeypatch, tmp_path):
    monkeypatch.setattr(gateway_app, "get_data_dir", lambda: str(tmp_path))
    monkeypatch.setattr(gateway_app, "get_local_wifi_ip", lambda: "192.168.10.25")
    monkeypatch.setattr(gateway_app, "get_tailscale_ip", lambda: "100.64.10.25")
    monkeypatch.setattr(gateway_app, "_local_node_name", lambda: "Unicode-Host-日本語")
    unicode_models = [
        f"モデル-🚀-{i:03d}-{'あいうえお'*12}-Q4_K_M.gguf"
        for i in range(150)
    ]
    monkeypatch.setattr(gateway_app, "_local_llm_models", lambda: unicode_models)

    host_port = _reserve_loopback_port()

    async def _run():
        mgr = gateway_app.ClusterPairingManager()
        monkeypatch.setattr(gateway_app, "pairing_manager", mgr)
        st = await mgr.start(bind_host="127.0.0.1", preferred_port=host_port)
        port = st["session"]["port"]
        pin = st["session"]["pin"]
        try:
            res = await gateway_app._join_pairing_host(host_raw=f"127.0.0.1:{port}", pin_raw=pin)
            assert res["status"] == "paired"
            peers = gateway_app.load_paired_peers()
            assert len(peers) == 1
            models = peers[0]["models"]
            assert 1 <= len(models) <= 100
            for m in models:
                assert m in unicode_models
                assert m.endswith(".gguf")
        finally:
            await mgr.stop()

    asyncio.run(_run())


def test_pairing_inventory_legacy_v2_finish_and_discovery(monkeypatch, tmp_path):
    import json as _json
    import pairing_pake as pp

    monkeypatch.setattr(gateway_app, "get_data_dir", lambda: str(tmp_path))

    async def _run():
        # Legacy v2 host emits no host_metadata object in PAIR_FINISH.
        async def _legacy_v2_server(rd, wr):
            sid = "sid-legacy-v2"
            hid = gateway_app._opaque_pair_host_id(sid)
            hs = pp.Spake2HostSession(hid, sid, "246810")
            wr.write((_json.dumps({
                "ok": True,
                "op": "PAIR_INIT",
                "protocol": "aeromesh-pair-v2",
                "version": 2,
                "session_id": sid,
                "host_id": hid,
                "pB": hs.public_message_bytes().hex(),
                "transport_scope": "lan",
                "expires_in": 120,
            }) + "\n").encode("utf-8"))
            await wr.drain()
            first = _json.loads((await rd.readline()).decode("utf-8"))
            if first.get("op") == "probe":
                wr.write((_json.dumps({
                    "ok": True,
                    "protocol": "aeromesh-pair-v2",
                    "version": 2,
                    "pair_port": srv_port,
                    "expires_in": 120,
                    "transport_scope": "lan",
                }) + "\n").encode("utf-8"))
                await wr.drain()
                wr.close()
                return
            ch, nonce, ct = hs.finish_and_seal(
                first["joiner_id"],
                bytes.fromhex(first["pA"]),
                bytes.fromhex(first["confirm_joiner"]),
                _json.dumps({"worker_secret": "7" * 64, "key_epoch": 2}).encode("utf-8"),
            )
            wr.write((_json.dumps({
                "ok": True,
                "op": "PAIR_FINISH",
                "protocol": "aeromesh-pair-v2",
                "version": 2,
                "session_id": sid,
                "confirm_host": ch.hex(),
                "nonce": nonce.hex(),
                "ciphertext": ct.hex(),
            }) + "\n").encode("utf-8"))
            await wr.drain()
            wr.close()

        srv = await asyncio.start_server(_legacy_v2_server, "127.0.0.1", 0)
        srv_port = srv.sockets[0].getsockname()[1]
        try:
            card = await gateway_app._probe_pair_candidate("127.0.0.1", "Wi-Fi LAN", port=srv_port)
            assert card is not None
            assert card["host"] == "127.0.0.1"
            assert card["port"] == srv_port
            assert card["gpu"] == "GPU / CPU"
            assert card["cluster_fingerprint"] == ""
            assert card["node_name"] == "AeroMesh Host (127.0.0.1)"

            res = await gateway_app._join_pairing_host(
                host_raw=f"127.0.0.1:{srv_port}",
                pin_raw="246810",
            )
            assert res["status"] == "paired"
            peers = gateway_app.load_paired_peers()
            assert peers[0]["node_name"] == "AeroMesh-Host"
            assert peers[0]["gpu"] == "GPU / CPU"
            assert peers[0]["worker_endpoint"] == "127.0.0.1:50052"
            assert peers[0]["models"] == []
        finally:
            srv.close()
            await srv.wait_closed()

    asyncio.run(_run())


def test_system_build_info_endpoint_and_missing_changelog(client, monkeypatch, tmp_path):
    """GET /api/system/build-info returns non-empty version/runtime and handles missing CHANGELOG."""
    resp = client.get("/api/system/build-info")
    assert resp.status_code == 200
    data = resp.json()
    assert data["name"] == "AeroMESH"
    assert isinstance(data["version"], str) and len(data["version"]) > 0
    assert isinstance(data["git_commit"], str) and len(data["git_commit"]) > 0
    assert "python_version" in data["runtime"]
    assert "os" in data["runtime"]
    assert isinstance(data["release_notes"], str)
    assert isinstance(data["release_notes_sections"], list)

    # Missing CHANGELOG.md still succeeds with fallback version and empty release_notes.
    monkeypatch.setattr(gateway_app, "get_install_dir", lambda: str(tmp_path))
    fallback = client.get("/api/system/build-info")
    assert fallback.status_code == 200
    fb_data = fallback.json()
    assert isinstance(fb_data["version"], str) and len(fb_data["version"]) > 0
    assert fb_data["release_notes"] == ""
    assert fb_data["release_notes_sections"] == []
