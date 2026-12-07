import os
import sys
import re
import json
import glob
import hmac
import logging
import subprocess
import socket
import threading
import time
import asyncio
import base64
import hashlib
import ipaddress
import shutil
import secrets
import struct
import uuid
from urllib.parse import urlparse, quote
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Optional
import platform

import pairing_pake
from peer_model_sync import (
    DEFAULT_SYNC_PORT,
    SYNC_PROTOCOL_NUM_VERSION,
    SYNC_PROTOCOL_VERSION,
    PeerModelSyncServer,
    PeerSyncJobManager,
    SyncAuthError,
    SyncIntegrityError,
    SyncProtocolError,
    build_cluster_model_matrix,
    build_local_model_manifest,
    extract_host_from_endpoint,
    fetch_peer_manifest,
    is_slice_filename,
    resolve_confined_gguf,
    sync_overlay_only_enabled,
    validate_gguf_filename,
    validate_peer_host,
)
from vram_planner import (
    build_model_spec,
    detect_local_hardware,
    mb_to_gb_label,
    normalize_cluster_nodes,
    parse_gpu_vram_mb,
    plan_layer_split,
    validate_layer_range_arg,
)
from openai_compat import (
    DEFAULT_N_CTX,
    DEFAULT_NGL,
    build_tool_call_sse_frames,
    generate_api_key,
    generate_integration_snippets,
    load_server_config_file,
    mask_api_key,
    prepare_openai_request,
    save_server_config_file,
    transform_completion_response,
    validate_n_ctx,
    validate_ngl,
    validate_runtime_config,
)

# Ensure UTF-8 output on Windows consoles
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def get_install_dir() -> str:
    return os.environ.get("AEROMESH_INSTALL_DIR") or os.path.dirname(os.path.abspath(__file__))


def get_data_dir() -> str:
    explicit = os.environ.get("AEROMESH_DATA_DIR", "").strip()
    if explicit:
        return explicit
    install_dir = get_install_dir()
    if os.path.exists(os.path.join(install_dir, "Cargo.toml")) or os.path.exists(
        os.path.join(install_dir, ".aeromesh_portable")
    ):
        return install_dir
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            return os.path.join(local_app, "AeroMesh")
    return install_dir


def get_custom_model_paths_file() -> str:
    return os.path.join(get_data_dir(), "model_paths.json")


def load_custom_model_dirs() -> list:
    path = get_custom_model_paths_file()
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            return []
        result = []
        for item in data:
            if isinstance(item, str) and item.strip():
                norm = os.path.abspath(item.strip())
                if norm not in result:
                    result.append(norm)
        return result
    except Exception:
        return []


def save_custom_model_dirs(dirs: list) -> None:
    path = get_custom_model_paths_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(dirs, f, indent=2)


def get_primary_models_dir() -> str:
    explicit = os.environ.get("AEROMESH_MODELS_DIR", "").strip()
    target = explicit if explicit else os.path.join(get_data_dir(), "models")
    os.makedirs(target, exist_ok=True)
    return target


def get_models_dirs() -> list:
    dirs = []
    explicit = os.environ.get("AEROMESH_MODELS_DIR", "").strip()
    if explicit:
        dirs.append(explicit)
    for d in (
        os.path.join(get_data_dir(), "models"),
        os.path.join(get_install_dir(), "models"),
    ):
        if d not in dirs:
            dirs.append(d)
    for custom in load_custom_model_dirs():
        if os.path.isdir(custom) and custom not in dirs:
            dirs.append(custom)
    return dirs


def get_cache_dir() -> str:
    d = os.path.join(get_data_dir(), "cache")
    os.makedirs(d, exist_ok=True)
    return d


# Lightweight .env loader (checks writable data dir first, then install dir)
def load_dotenv():
    candidates = [
        os.path.join(get_data_dir(), ".env"),
        os.path.join(get_install_dir(), ".env"),
    ]
    for env_file in candidates:
        if os.path.exists(env_file):
            with open(env_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k not in os.environ:
                        os.environ[k] = v
            break

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("aeromesh-gateway")

from fastapi import FastAPI, Request, Depends, HTTPException, Response
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
import httpx
import uvicorn

# ---------------------------------------------------------------------------
# GATEWAY & BACKEND CONFIGURATION (FIX-16 / SEC-01)
# ---------------------------------------------------------------------------
# Architecture:
#   Browser -> FastAPI Gateway (7860) -> Axum Engine Server (8080)
#
# Environment variables:
#   AEROMESH_UI_HOST:    Gateway bind host (default: 127.0.0.1)
#   AEROMESH_UI_PORT:    Gateway bind port (default: 7860)
#   AEROMESH_BACKEND_URL: Axum coordinator backend URL (default: http://127.0.0.1:8080)
#   AEROMESH_API_KEY:    Bearer token forwarded to Axum backend
#   AEROMESH_GATEWAY_API_KEY: Optional bearer token required to access the gateway
# ---------------------------------------------------------------------------
AEROMESH_UI_HOST = os.getenv("AEROMESH_UI_HOST", os.getenv("HOST", "127.0.0.1"))
AEROMESH_UI_PORT = int(os.getenv("AEROMESH_UI_PORT", os.getenv("AEROMESH_PORT", os.getenv("PORT", "7860"))))
AEROMESH_BACKEND_URL = os.getenv("AEROMESH_BACKEND_URL", os.getenv("AEROMESH_ENDPOINT", "http://127.0.0.1:8080")).rstrip("/")

AEROMESH_API_KEY = os.getenv("AEROMESH_API_KEY", "")
GATEWAY_API_KEY = os.getenv("AEROMESH_GATEWAY_API_KEY", "")
OPERATOR_TOKEN = os.getenv("AEROMESH_OPERATOR_TOKEN", "").strip() or secrets.token_hex(32)
OPERATOR_TOKEN_HEADER = "x-aeromesh-operator-token"

# Supervised engine children announce the bound API listener on stdout with this
# marker once the socket is actually accepting connections. Keep in sync with
# `PipelineHttpServer::run` in crates/aeromesh-engine/src/server.rs.
LISTENER_READY_MARKER = "AEROMESH_LISTENER_READY"

# Bound for how long a managed coordinator may take to bind and begin serving
# before a key rotation treats it as not ready / unverified.
try:
    NODE_START_DEADLINE_SECONDS = float(os.getenv("AEROMESH_NODE_START_DEADLINE", "180"))
except ValueError:
    NODE_START_DEADLINE_SECONDS = 180.0

# Requests larger than this are rejected rather than buffered. The gateway
# historically read whole bodies into memory with no cap, which is a trivial
# memory-exhaustion vector on an interface that may be reachable from a LAN.
MAX_REQUEST_BYTES = int(os.getenv("AEROMESH_MAX_REQUEST_BYTES", str(8 * 1024 * 1024)))

# Hosts treated as "this machine". `testclient` is the Starlette TestClient host.
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "testclient"})

if AEROMESH_UI_HOST not in ("127.0.0.1", "localhost", "::1"):
    logger.warning(
        "AeroMESH gateway is binding to '%s', which is not loopback. "
        "Requests from non-loopback clients require AEROMESH_GATEWAY_API_KEY. "
        "This is intended for trusted tailnets only.",
        AEROMESH_UI_HOST,
    )
if not AEROMESH_API_KEY:
    logger.warning(
        "AEROMESH_API_KEY is not set. The coordinator will reject every proxied "
        "request with 401. Run ./start.ps1 once to generate .env, or set it manually."
    )

# Hop-by-hop headers that must not be forwarded by a proxy (RFC 7230 section 6.1)
HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
})

def filter_headers(headers) -> list:
    """Strip hop-by-hop HTTP headers before proxying.

    Returns a list of (name, value) pairs rather than a dict: `dict` collapses
    duplicate header names, which silently drops all but one `Set-Cookie`.
    """
    return [
        (key, value)
        for key, value in headers.items()
        if key.lower() not in HOP_BY_HOP_HEADERS
    ]


class HeaderPairs(list):
    """A list of (name, value) header pairs that also behaves like a Mapping.

    Starlette's `Response` accepts anything with `.items()` / `.raw`, but a
    plain `dict` would collapse repeated headers. This keeps duplicates while
    satisfying the interface, so a response can carry multiple `Set-Cookie`
    values without losing any.
    """

    _MISSING = object()

    def items(self):
        return list(self)

    def keys(self):
        return [k for k, _ in self]

    def get(self, key, default=None):
        lowered = key.lower()
        for k, v in self:
            if k.lower() == lowered:
                return v
        return default

    def __getitem__(self, key):
        if isinstance(key, (int, slice)):
            return super().__getitem__(key)
        value = self.get(key, self._MISSING)
        if value is self._MISSING:
            raise KeyError(key)
        return value

    def __setitem__(self, key, value):
        if isinstance(key, (int, slice)):
            super().__setitem__(key, value)
            return
        lowered = key.lower()
        for idx, (k, _) in enumerate(self):
            if k.lower() == lowered:
                super().__setitem__(idx, (key, str(value)))
                return
        self.append((key, str(value)))

    def __contains__(self, key):
        return self.get(key, self._MISSING) is not self._MISSING

    @property
    def raw(self):
        return [(k.lower().encode("latin-1"), str(v).encode("latin-1")) for k, v in self]


def get_auth_headers() -> dict:
    """Bearer credential injected on every upstream call."""
    key = os.getenv("AEROMESH_API_KEY", "")
    return {"Authorization": f"Bearer {key}"} if key else {}


def build_upstream_headers(client_headers) -> list:
    """Builds the header list sent to the coordinator.

    Two rules, both load-bearing:

    1. Hop-by-hop headers (RFC 7230 section 6.1) are dropped.
    2. **Any caller-supplied `Authorization` (or gateway operator token) is dropped.**
       The gateway owns the upstream credential. Retaining the caller's value
       produced two Authorization headers and the coordinator reads the first,
       i.e. the caller's. The gateway's own key is appended last so it always wins.

    Returns a list of pairs, preserving duplicates such as multiple Set-Cookie.
    """
    headers = [
        (name, value)
        for (name, value) in filter_headers(client_headers)
        if name.lower() not in ("authorization", OPERATOR_TOKEN_HEADER)
    ]
    headers.extend(get_auth_headers().items())
    return headers


def unauthorized(message: str, code: str = "invalid_api_key") -> HTTPException:
    return HTTPException(
        status_code=401,
        detail={"error": {"message": message, "type": "authentication_error",
                          "param": None, "code": code}},
    )


def forbidden(message: str, code: str = "untrusted_origin") -> HTTPException:
    return HTTPException(
        status_code=403,
        detail={"error": {"message": message, "type": "authorization_error",
                          "param": None, "code": code}},
    )


def _strip_host_brackets(host: str) -> str:
    h = host.strip().lower()
    if h.startswith("[") and h.endswith("]"):
        return h[1:-1]
    return h


def _parse_host_header(raw_host: str) -> Optional[tuple[str, Optional[int]]]:
    val = str(raw_host or "").strip()
    if not val or any(c.isspace() or c in "@/\\?#" for c in val):
        return None
    if val.startswith("["):
        end_idx = val.find("]")
        if end_idx <= 1:
            return None
        host_part = val[1:end_idx].lower()
        rest = val[end_idx + 1:]
        if not rest:
            return host_part, None
        if not rest.startswith(":"):
            return None
        port_s = rest[1:]
        if not port_s.isdigit():
            return None
        port = int(port_s)
        return (host_part, port) if 1 <= port <= 65535 else None
    if ":" in val:
        if val.count(":") > 1:
            # Bare IPv6 without port
            return val.lower(), None
        host_part, port_s = val.rsplit(":", 1)
        if not host_part or not port_s.isdigit():
            return None
        port = int(port_s)
        return (host_part.lower(), port) if 1 <= port <= 65535 else None
    return val.lower(), None


def _allowed_host_names() -> set[str]:
    names = {"127.0.0.1", "localhost", "::1", "testclient"}
    ui_host = _strip_host_brackets(AEROMESH_UI_HOST)
    if ui_host and ui_host not in ("0.0.0.0", "::"):
        names.add(ui_host)
    for origin in _allowed_browser_origins():
        parsed = urlparse(origin)
        if parsed.hostname:
            names.add(parsed.hostname.lower())
    for extra in os.getenv("AEROMESH_ALLOWED_HOSTS", "").split(","):
        cleaned = _strip_host_brackets(extra)
        if cleaned:
            names.add(cleaned)
    if ui_host in ("0.0.0.0", "::"):
        wifi_ip = _strip_host_brackets(get_local_wifi_ip())
        if wifi_ip:
            names.add(wifi_ip)
        ts_ip = _strip_host_brackets(get_tailscale_ip())
        if ts_ip and ts_ip != "not connected":
            names.add(ts_ip)
    return names


def _allowed_browser_origins() -> set[str]:
    origins = {
        f"http://127.0.0.1:{AEROMESH_UI_PORT}",
        f"http://localhost:{AEROMESH_UI_PORT}",
        f"http://[::1]:{AEROMESH_UI_PORT}",
        "http://testclient",
        "https://testclient",
    }
    if AEROMESH_UI_PORT == 80:
        origins.update({"http://127.0.0.1", "http://localhost", "http://[::1]"})
    ui_host = _strip_host_brackets(AEROMESH_UI_HOST)
    if ui_host and ui_host not in ("0.0.0.0", "::", "127.0.0.1", "localhost", "::1"):
        host_fmt = f"[{ui_host}]" if ":" in ui_host else ui_host
        origins.add(f"http://{host_fmt}:{AEROMESH_UI_PORT}")
    for extra in os.getenv("AEROMESH_ALLOWED_ORIGIN", "").split(","):
        norm = _normalize_origin(extra)
        if norm:
            origins.add(norm)
    return origins


def _normalize_origin(raw_origin: str) -> Optional[str]:
    val = str(raw_origin or "").strip()
    if not val or val.lower() == "null" or any(c.isspace() for c in val):
        return None
    parsed = urlparse(val)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return None
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        return None
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def _is_trusted_host(raw_host: str) -> bool:
    parsed = _parse_host_header(raw_host)
    if parsed is None:
        return False
    hostname, port = parsed
    if hostname not in _allowed_host_names():
        return False
    if port is not None and hostname != "testclient" and port != AEROMESH_UI_PORT:
        return False
    return True


def _is_trusted_origin(raw_origin: str) -> bool:
    norm = _normalize_origin(raw_origin)
    return norm is not None and norm in _allowed_browser_origins()


def _is_trusted_referer(raw_referer: str) -> bool:
    val = str(raw_referer or "").strip()
    if not val:
        return False
    parsed = urlparse(val)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return False
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}" in _allowed_browser_origins()


def _is_management_or_state_changing(method: str, path: str) -> bool:
    if method.upper() in ("POST", "PUT", "PATCH", "DELETE"):
        return True
    return path.startswith((
        "/api/node/",
        "/api/server/",
        "/api/models/",
        "/api/cluster/pair/",
        "/api/cluster/discover",
        "/api/cluster/hardware",
        "/api/cluster/models/",
    ))


def _is_openai_api_path(path: str) -> bool:
    return path.startswith("/v1/") and path != "/v1/models/load"


def _check_browser_origin_policy(method: str, path: str, headers) -> None:
    host_hdr = headers.get("host")
    if host_hdr is not None and not _is_trusted_host(host_hdr):
        raise forbidden("Untrusted Host header", code="untrusted_host")

    origin = headers.get("origin")
    if origin is not None and not _is_trusted_origin(origin):
        raise forbidden("Untrusted browser Origin", code="untrusted_origin")

    sec_fetch_site = (headers.get("sec-fetch-site") or "").strip().lower()
    is_top_level_doc_nav = (
        method.upper() == "GET"
        and path == "/"
        and (headers.get("sec-fetch-mode") or "").strip().lower() == "navigate"
        and (headers.get("sec-fetch-dest") or "").strip().lower() == "document"
        and origin is None
    )
    if sec_fetch_site == "cross-site" and not is_top_level_doc_nav:
        raise forbidden("Cross-site browser request rejected", code="untrusted_origin")
    if sec_fetch_site == "same-site" and method.upper() in ("POST", "PUT", "PATCH", "DELETE") and origin is None:
        raise forbidden("Cross-origin same-site state-changing request rejected", code="untrusted_origin")

    if origin is None and (path.startswith("/api/") or path.startswith("/v1/")):
        referer = headers.get("referer")
        if referer is not None and not _is_trusted_referer(referer):
            raise forbidden("Untrusted Referer origin", code="untrusted_origin")


async def verify_gateway_access(request: Request):
    """Authorise a request to a proxied or local management route.

    Policy:
      * Host, Origin, Sec-Fetch-Site, and Referer are verified against trusted
        gateway origins;
      * non-loopback clients must present AEROMESH_GATEWAY_API_KEY;
      * state-changing and management routes require the gateway operator token
        (or a valid headless Bearer credential when no browser context exists).
    """
    _check_browser_origin_policy(request.method, request.url.path, request.headers)

    client_host = request.client.host if request.client else "127.0.0.1"
    is_local = client_host in LOOPBACK_HOSTS

    if not is_local:
        if not GATEWAY_API_KEY:
            logger.warning(
                "Refused non-loopback request from %s: AEROMESH_GATEWAY_API_KEY is not "
                "configured. Set it to allow remote access to the gateway.",
                client_host,
            )
            raise unauthorized(
                "Gateway access from non-loopback clients requires AEROMESH_GATEWAY_API_KEY "
                "to be configured, or a valid Bearer token."
            )

        auth = request.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            raise unauthorized("Unauthorized gateway access")
        token = auth[len("Bearer "):].strip()
        if not hmac.compare_digest(token, GATEWAY_API_KEY):
            raise unauthorized("Invalid gateway API key")

    if _is_management_or_state_changing(request.method, request.url.path):
        op_token = (request.headers.get(OPERATOR_TOKEN_HEADER) or "").strip()
        if op_token:
            if not hmac.compare_digest(op_token, OPERATOR_TOKEN):
                raise unauthorized("Invalid operator session token", code="invalid_operator_token")
            return True

        has_browser_context = any(
            request.headers.get(h) is not None
            for h in ("origin", "referer", "sec-fetch-site", "sec-fetch-mode", "sec-fetch-dest")
        )
        if has_browser_context:
            raise unauthorized(
                "Browser management and state-changing routes require X-AeroMesh-Operator-Token.",
                code="missing_operator_token",
            )

        auth = request.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            bearer = auth[len("Bearer "):].strip()
            if GATEWAY_API_KEY and hmac.compare_digest(bearer, GATEWAY_API_KEY):
                return True
            api_key = os.getenv("AEROMESH_API_KEY", "").strip()
            if api_key and _is_openai_api_path(request.url.path) and hmac.compare_digest(bearer, api_key):
                return True

        raise unauthorized(
            "Operator session token or valid API Bearer token required for management routes.",
            code="missing_operator_token",
        )

    return True


# ---------------------------------------------------------------------------
# LIFESPAN & ASYNC HTTP CLIENT MANAGEMENT
# ---------------------------------------------------------------------------
backend_client: httpx.AsyncClient = None

def get_backend_client() -> httpx.AsyncClient:
    """Returns or lazily creates the shared async HTTP backend client."""
    global backend_client
    if backend_client is None or backend_client.is_closed:
        backend_client = httpx.AsyncClient(
            base_url=AEROMESH_BACKEND_URL,
            timeout=httpx.Timeout(
                connect=5.0,
                read=None,  # Do not drop long SSE streaming completions
                write=30.0,
                pool=10.0,
            ),
            follow_redirects=False,
        )
    return backend_client


async def reset_backend_client() -> None:
    """Closes and discards the pooled backend client so stale keep-alive sockets do not survive key rotation."""
    global backend_client
    client = backend_client
    backend_client = None
    if client is not None and not getattr(client, "is_closed", True):
        try:
            await client.aclose()
        except Exception:
            pass

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manages shared HTTP client and authenticated peer model sync daemon."""
    client = get_backend_client()
    if os.environ.get("AEROMESH_DISABLE_SYNC_SERVER", "").strip() not in ("1", "true", "yes"):
        try:
            sync_port = int(os.environ.get("AEROMESH_SYNC_PORT", str(DEFAULT_SYNC_PORT)))
            await peer_sync_server.start(bind_host="0.0.0.0", port=sync_port, ts_ip=get_tailscale_ip())
        except Exception as exc:
            logger.warning("Peer Model Sync daemon did not bind TCP port: %s", exc)
    yield
    try:
        await peer_sync_server.stop()
    except Exception:
        pass
    try:
        await pairing_manager.stop()
    except Exception:
        pass
    if client and not client.is_closed:
        await client.aclose()


from fastapi.middleware.cors import CORSMiddleware
from starlette.datastructures import Headers

app = FastAPI(
    title="AeroMesh Intelligence Engine Gateway",
    version="1.0.0",
    lifespan=lifespan,
)

_ALLOWED_CORS_ORIGINS = [
    f"http://127.0.0.1:{AEROMESH_UI_PORT}",
    f"http://localhost:{AEROMESH_UI_PORT}",
]
for _extra_origin in os.getenv("AEROMESH_ALLOWED_ORIGIN", "").split(","):
    _extra_origin = _extra_origin.strip()
    if _extra_origin and _extra_origin not in _ALLOWED_CORS_ORIGINS:
        _ALLOWED_CORS_ORIGINS.append(_extra_origin)


class OriginPolicyMiddleware:
    """Enforces trusted browser Origin / Fetch Metadata inside the CORS layer."""

    def __init__(self, asgi_app):
        self.app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http" and scope.get("method", "").upper() != "OPTIONS":
            headers = Headers(scope=scope)
            try:
                _check_browser_origin_policy(
                    scope.get("method", "GET"),
                    scope.get("path", "/"),
                    headers,
                )
            except HTTPException as exc:
                resp = JSONResponse(status_code=exc.status_code, content=exc.detail)
                await resp(scope, receive, send)
                return
        await self.app(scope, receive, send)


class HostValidationMiddleware:
    """Rejects DNS-rebinding / untrusted Host headers before routing or CORS."""

    def __init__(self, asgi_app):
        self.app = asgi_app

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http":
            hosts = [
                val.decode("latin-1")
                for key, val in scope.get("headers", ())
                if key.lower() == b"host"
            ]
            if len(hosts) != 1 or not _is_trusted_host(hosts[0]):
                resp = JSONResponse(
                    status_code=403,
                    content={
                        "error": {
                            "message": "Untrusted Host header",
                            "type": "authorization_error",
                            "param": None,
                            "code": "untrusted_host",
                        }
                    },
                )
                await resp(scope, receive, send)
                return
        await self.app(scope, receive, send)


# Starlette applies middleware in reverse registration order:
# HostValidationMiddleware (outermost) -> CORSMiddleware -> OriginPolicyMiddleware -> routes
app.add_middleware(OriginPolicyMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-AeroMesh-Operator-Token", "X-Model-Filename"],
)
app.add_middleware(HostValidationMiddleware)


# ---------------------------------------------------------------------------
# HEALTH & READINESS ENDPOINTS (FIX-16)
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    """
    Gateway Liveness Check.
    Returns 200 OK if the FastAPI gateway process is alive.
    """
    return {
        "gateway": "ok",
        "backend_url": AEROMESH_BACKEND_URL,
    }


@app.get("/ready")
async def ready():
    """
    End-to-End Readiness Probe.
    Checks whether the backend Axum coordinator server is reachable.
    """
    client = get_backend_client()
    try:
        resp = await client.get("/health", headers=get_auth_headers(), timeout=3.0)
        backend_ok = (resp.status_code == 200)
    except Exception:
        backend_ok = False

    if backend_ok:
        return {"gateway": "ok", "backend": "ok"}
    else:
        return JSONResponse(
            status_code=503,
            content={
                "gateway": "ok",
                "backend": "unreachable",
                "backend_url": AEROMESH_BACKEND_URL,
            },
        )


# ---------------------------------------------------------------------------
# CORE REUSABLE PROXY FUNCTION
# ---------------------------------------------------------------------------
PROXY_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]

async def read_body_limited(request: Request) -> bytes:
    """Reads the request body, rejecting anything over MAX_REQUEST_BYTES.

    The limit is enforced as chunks arrive rather than after buffering the
    whole body, so an oversized upload is refused without retaining it.
    Raises HTTPException(413) as soon as a chunk would cross the cap.
    """
    limit = MAX_REQUEST_BYTES

    def payload_too_large() -> HTTPException:
        return HTTPException(
            status_code=413,
            detail={"error": {"message": f"Request body exceeds {limit} bytes",
                              "type": "invalid_request_error", "param": None,
                              "code": "payload_too_large"}},
        )

    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > limit:
                raise payload_too_large()
        except ValueError:
            pass

    buffer = bytearray()
    async for chunk in request.stream():
        if len(chunk) > limit - len(buffer):
            raise payload_too_large()
        buffer.extend(chunk)
    return bytes(buffer)


async def proxy_request(request: Request, backend_path: str):
    """
    Forwards HTTP request to Axum backend, preserving stream semantics and headers.
    """
    client = get_backend_client()
    method = request.method
    headers = build_upstream_headers(dict(request.headers))

    params = request.query_params
    body = await read_body_limited(request)

    try:
        backend_request = client.build_request(
            method=method,
            url=backend_path,
            headers=headers,
            params=params,
            content=body if body else None,
        )
        backend_response = await client.send(backend_request, stream=True)
    except httpx.ConnectError:
        logger.warning("Backend unreachable at %s", AEROMESH_BACKEND_URL)
        return JSONResponse(
            status_code=502,
            content={
                "error": "backend_unreachable",
                "detail": "Cannot connect to the AeroMESH coordinator. Is it running?",
            },
        )
    except Exception:
        # Log the detail server-side; do not echo exception text to the client.
        logger.exception("Gateway proxy error")
        return JSONResponse(
            status_code=502,
            content={
                "error": "gateway_proxy_error",
                "detail": "The gateway could not complete the upstream request.",
            },
        )

    response_headers = HeaderPairs(filter_headers(dict(backend_response.headers)))
    content_type = backend_response.headers.get("content-type", "")

    if content_type.startswith("text/event-stream"):
        response_headers["Cache-Control"] = "no-cache"
        response_headers["X-Accel-Buffering"] = "no"

        async def event_stream():
            try:
                async for chunk in backend_response.aiter_raw():
                    yield chunk
            finally:
                await backend_response.aclose()

        return StreamingResponse(
            event_stream(),
            status_code=backend_response.status_code,
            headers=response_headers,
            media_type=content_type,
            background=BackgroundTask(backend_response.aclose),
        )

    content = await backend_response.aread()
    await backend_response.aclose()

    return Response(
        content=content,
        status_code=backend_response.status_code,
        headers=response_headers,
        media_type=content_type or None,
    )


# ---------------------------------------------------------------------------
# ROOT ROUTE - SERVE FULL-SPREAD CLAYMORPHIC SPA
# ---------------------------------------------------------------------------
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
os.makedirs(STATIC_DIR, exist_ok=True)

@app.get("/", response_class=HTMLResponse)
async def serve_spa():
    """Serves the single-page dashboard with an embedded per-session operator token."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            html = f.read()
        inject = f"<script>window.AEROMESH_OPERATOR_TOKEN = {json.dumps(OPERATOR_TOKEN)};</script>"
        head_pos = html.find("<head>")
        if head_pos != -1:
            html = html[:head_pos + 6] + inject + html[head_pos + 6:]
        return HTMLResponse(
            content=html,
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": "frame-ancestors 'none'",
            },
        )
    logger.error("static/index.html is missing; the dashboard cannot be served")
    return "<h1>AeroMesh UI error: static/index.html not found</h1>"


# ---------------------------------------------------------------------------
# SPECIALIZED API ENDPOINTS WITH GRACEFUL OFFLINE FALLBACKS
# ---------------------------------------------------------------------------
def _is_slice_file(name: str) -> bool:
    """True for internal partition files, which must never be offered as models.

    Covers both naming schemes the slicer can produce: `_stage1.gguf` /
    `_stage2.gguf` for a 2-stage split, and `_stage{N}_of_{M}.gguf` otherwise.
    """
    lowered = name.lower()
    if lowered.endswith("_stage1.gguf") or lowered.endswith("_stage2.gguf"):
        return True
    return bool(re.search(r"_stage\d+_of_\d+\.gguf$", lowered))


@app.get("/v1/models", dependencies=[Depends(verify_gateway_access)])
async def get_models():
    """
    Fetches active models from the running AeroMesh coordinator.
    If the coordinator is offline, discovers local GGUF models from models/.
    Internal partition slice files are excluded.
    """
    client = get_backend_client()
    try:
        resp = await client.get("/v1/models", headers=get_auth_headers(), timeout=2.5)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass

    # Coordinator offline: fall back to a local disk scan. The response shape
    # matches API_REFERENCE.md (id/object/created/owned_by/is_active).
    # Only the basename is exposed: absolute
    # local paths are not the client's business.
    local_models = []
    seen_names = set()
    for models_dir in get_models_dirs():
        if not os.path.isdir(models_dir):
            continue
        for f in sorted(glob.glob(os.path.join(models_dir, "*.gguf"))):
            name = os.path.basename(f)
            if _is_slice_file(name) or name.startswith(".aeromesh_") or name in seen_names:
                continue
            seen_names.add(name)
            try:
                mtime = int(os.path.getmtime(f))
            except OSError:
                mtime = int(time.time())
            local_models.append({
                "id": name,
                "object": "model",
                "created": mtime,
                "owned_by": "local_disk",
                "is_active": False,
            })

    return {
        "object": "list",
        "data": local_models
    }


@app.post("/api/model/switch", dependencies=[Depends(verify_gateway_access)])
@app.post("/v1/models/load", dependencies=[Depends(verify_gateway_access)])
async def switch_model(request: Request):
    """
    Proxies model switch requests to the AeroMesh coordinator.
    Uses a 180s timeout to allow large models (9GB+) to slice and memory-map.
    """
    client = get_backend_client()
    try:
        payload = await _read_json_body(request)
    except HTTPException as exc:
        if exc.status_code == 413:
            raise
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "Request body must be JSON",
                               "type": "invalid_request_error", "param": "model",
                               "code": "invalid_json"}},
        )
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "Request body must be JSON",
                               "type": "invalid_request_error", "param": "model",
                               "code": "invalid_json"}},
        )
    if not isinstance(payload, dict) or not payload.get("model"):
        return JSONResponse(
            status_code=422,
            content={"error": {"message": "Field 'model' is required",
                               "type": "invalid_request_error", "param": "model",
                               "code": "missing_required_field"}},
        )
    try:
        resp = await client.post("/api/model/switch", json=payload, headers=get_auth_headers(), timeout=180.0)
        try:
            content = resp.json()
        except Exception:
            content = {"status": "ok" if resp.status_code == 200 else "error", "message": resp.text}
        return JSONResponse(status_code=resp.status_code, content=content)
    except httpx.ConnectError:
        logger.warning("Backend unreachable during model switch")
        return JSONResponse(
            status_code=502,
            content={"error": "backend_unreachable",
                     "detail": "Cannot connect to the AeroMESH coordinator. Is it running?"}
        )
    except httpx.TimeoutException:
        logger.warning("Model switch request timed out after 180s")
        return JSONResponse(
            status_code=504,
            content={"status": "error", "message": "Model switch timed out (large model slicing / GPU allocation in progress). Check server logs."}
        )
    except Exception:
        logger.exception("Error during model switch")
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": "Model switch failed. Check the coordinator logs."}
        )


_PEER_EVENT_LOG: dict = {}
_PEER_EVENT_LOCK = threading.Lock()


def _record_peer_event(peer_key: str, kind: str, detail: str) -> None:
    key = str(peer_key or "").strip()
    if not key:
        return
    entry = {
        "ts": int(time.time()),
        "kind": str(kind or "info"),
        "detail": str(detail or ""),
    }
    with _PEER_EVENT_LOCK:
        buf = _PEER_EVENT_LOG.get(key)
        if buf is None:
            buf = deque(maxlen=25)
            _PEER_EVENT_LOG[key] = buf
        buf.appendleft(entry)


def _get_peer_events(peer_key: str) -> list:
    key = str(peer_key or "").strip()
    if not key:
        return []
    with _PEER_EVENT_LOCK:
        buf = _PEER_EVENT_LOG.get(key)
        return list(buf) if buf else []


def _parse_changelog_sections(changelog_path: str, max_sections: int = 3) -> tuple[str, list]:
    if not changelog_path or not os.path.isfile(changelog_path):
        return "", []
    try:
        with open(changelog_path, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
    except OSError:
        return "", []

    sections = []
    cur_header = None
    cur_ver = ""
    cur_date = ""
    cur_lines = []
    for line in raw.splitlines():
        m = re.match(r"^##\s+\[([^\]]+)\](?:\s*-\s*(.+))?$", line.strip())
        if m:
            if cur_header is not None:
                sections.append({
                    "version": cur_ver,
                    "date": cur_date,
                    "markdown": "\n".join([cur_header, *cur_lines]).strip(),
                })
                if len(sections) >= max_sections:
                    break
            cur_header = line.strip()
            cur_ver = m.group(1).strip()
            cur_date = (m.group(2) or "").strip()
            cur_lines = []
        elif cur_header is not None:
            if line.strip() == "---":
                continue
            cur_lines.append(line)

    if cur_header is not None and len(sections) < max_sections:
        sections.append({
            "version": cur_ver,
            "date": cur_date,
            "markdown": "\n".join([cur_header, *cur_lines]).strip(),
        })

    combined = "\n\n".join(s["markdown"] for s in sections if s.get("markdown"))
    return combined, sections


def _parse_toml_version(path: str) -> str:
    if not path or not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        m = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
        return m.group(1).strip() if m else ""
    except OSError:
        return ""


def _read_git_commit_short(repo_dir: str) -> str:
    for env_key in ("AEROMESH_GIT_COMMIT", "GIT_COMMIT", "GITHUB_SHA"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val[:12]
    try:
        creationflags = 0x08000000 if sys.platform == "win32" else 0
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=1.0,
            creationflags=creationflags,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()[:12]
    except Exception:
        pass
    return "unknown"


def _collect_build_info() -> dict:
    root_dir = get_install_dir()
    changelog_md, release_sections = _parse_changelog_sections(
        os.path.join(root_dir, "CHANGELOG.md"),
        max_sections=3,
    )
    pkg_ver = _parse_toml_version(os.path.join(root_dir, "pyproject.toml"))
    cargo_ver = _parse_toml_version(os.path.join(root_dir, "Cargo.toml"))
    changelog_ver = release_sections[0]["version"].lstrip("v") if release_sections else ""
    version = changelog_ver or pkg_ver or cargo_ver or getattr(app, "version", "0.1.0") or "0.1.0"

    hw = {}
    try:
        hw = detect_local_hardware() or {}
    except Exception:
        hw = {}
    gpu_summary = str(hw.get("gpu_name") or get_gpu_summary() or "CPU / Integrated GPU")
    vram_total_mb = int(hw.get("vram_total_mb") or 0)
    cuda_available = vram_total_mb > 0 or any(
        tok in gpu_summary.lower() for tok in ("nvidia", "rtx", "gtx", "tesla", "quadro", "cuda")
    )

    with node_manager.lock:
        active_role = node_manager.role
        node_running = node_manager.is_running()

    return {
        "name": "AeroMESH",
        "version": version,
        "package_version": pkg_ver or cargo_ver or version,
        "git_commit": _read_git_commit_short(root_dir),
        "runtime": {
            "os": platform.system(),
            "os_release": platform.release(),
            "arch": platform.machine(),
            "python_version": platform.python_version(),
            "backend": "CUDA + llama.cpp" if cuda_available else "CPU + llama.cpp",
            "cuda_available": bool(cuda_available),
            "gpu": gpu_summary,
            "vram_total_mb": vram_total_mb,
            "node_role": active_role,
            "node_running": bool(node_running),
        },
        "release_notes": changelog_md,
        "release_notes_sections": release_sections,
    }


@app.get("/api/system/build-info", dependencies=[Depends(verify_gateway_access)])
async def system_build_info():
    return JSONResponse(status_code=200, content=_collect_build_info())


@app.get("/api/cluster/status", dependencies=[Depends(verify_gateway_access)])
async def cluster_status():
    """
    Queries the live AeroMesh Coordinator node dynamically.
    Returns real connected node topology, layer distribution, and transport status.
    Guarantees fallback payload with state: 'offline' on connection error (never a raw 5xx).
    """
    client = get_backend_client()
    try:
        resp = await client.get("/api/cluster/status", headers=get_auth_headers(), timeout=2.0)
        if resp.status_code == 200:
            data = resp.json()
            if "state" not in data:
                data["state"] = "online_idle" if data.get("connected", True) else "offline"
            return data
    except Exception:
        pass

    # Coordinator is offline - fallback payload with state: "offline"
    return {
        "state": "offline",
        "status": "offline",
        "connected": False,
        "coordinator_endpoint": AEROMESH_BACKEND_URL,
        "message": "AeroMesh Coordinator is offline. Start the coordinator with: cargo run --bin aeromesh -- serve --model <model.gguf> --layers <range> --peers <worker-ip>:50052"
    }


# ---------------------------------------------------------------------------
# UNIFIED NODE CONTROL & CLUSTER DISCOVERY HELPERS (FOR DESKTOP / KIMI STUDIO)
# ---------------------------------------------------------------------------
_CACHED_GPU = None
def get_gpu_summary() -> str:
    global _CACHED_GPU
    if _CACHED_GPU is not None:
        return _CACHED_GPU
    candidates = [
        "nvidia-smi",
        r"C:\Windows\System32\nvidia-smi.exe",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
    ]
    creationflags = 0x08000000 if sys.platform == "win32" else 0
    for c in candidates:
        try:
            res = subprocess.run(
                [c, "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=2.0,
                creationflags=creationflags
            )
            if res.returncode == 0 and res.stdout.strip():
                _CACHED_GPU = res.stdout.strip().splitlines()[0]; return _CACHED_GPU
        except Exception:
            pass
    return "CPU / Integrated GPU"

def get_local_wifi_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

_CACHED_TS_IP = None
def get_tailscale_ip() -> str:
    global _CACHED_TS_IP
    if _CACHED_TS_IP is not None:
        return _CACHED_TS_IP
    creationflags = 0x08000000 if sys.platform == "win32" else 0
    try:
        res = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True, timeout=2.0, creationflags=creationflags)
        if res.returncode == 0 and res.stdout.strip():
            _CACHED_TS_IP = res.stdout.strip().splitlines()[0]
            return _CACHED_TS_IP
    except Exception:
        pass
    _CACHED_TS_IP = "Not Connected"
    return _CACHED_TS_IP

def _sanitize_model_name(raw_model: str) -> str:
    cleaned = str(raw_model or "").strip()
    if cleaned.startswith("models/") or cleaned.startswith("models\\"):
        cleaned = cleaned[7:]
    if (
        not cleaned
        or cleaned.startswith("-")
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or ":" in cleaned
    ):
        raise ValueError(f"Invalid model filename: {raw_model!r}")
    return cleaned


def _resolve_confined_model_file(raw_model: str) -> str:
    filename = _sanitize_model_name(raw_model)
    for models_dir in get_models_dirs():
        if not os.path.isdir(models_dir):
            continue
        base_real = os.path.realpath(models_dir)
        candidate = os.path.realpath(os.path.join(models_dir, filename))
        if candidate.startswith(base_real + os.sep) and os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"Model {filename!r} not found in models directory")


def _local_peer_id() -> str:
    explicit = os.environ.get("AEROMESH_PEER_ID", "").strip()
    if explicit:
        return explicit
    return _local_node_name()


def _is_tailscale_ip_obj(ip_obj) -> bool:
    if ip_obj.version == 4:
        return ip_obj in ipaddress.ip_network("100.64.0.0/10")
    return ip_obj in ipaddress.ip_network("fd7a:115c:a1e0::/48")


def _pipeline_overlay_only_enabled() -> bool:
    return os.getenv("AEROMESH_PIPELINE_OVERLAY_ONLY", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _validate_peers_csv(raw_peers: str) -> str:
    """
    Validate requested downstream hops strictly against paired_peers.json (or local
    loopback) and emit canonical `<peer_id>@<ip:port>` hop entries. Rejects arbitrary
    unpaired remote addresses, mismatched `(peer_id, addr)` pairs, and non-overlay
    addresses when `AEROMESH_PIPELINE_OVERLAY_ONLY` is set.
    """
    trimmed = str(raw_peers or "").strip()
    if not trimmed:
        return ""
    paired_peers = load_paired_peers()
    overlay_only = _pipeline_overlay_only_enabled()
    local_id = _local_peer_id()
    validated = []
    for item in trimmed.split(","):
        part = item.strip()
        if not part:
            continue
        explicit_id = None
        addr_part = part
        if "@" in part:
            explicit_id, addr_part = part.split("@", 1)
            explicit_id = explicit_id.strip()
            addr_part = addr_part.strip()
        if ":" not in addr_part:
            raise ValueError(f"Invalid peer address {part!r}: expected IP:PORT")
        host, port_s = addr_part.rsplit(":", 1)
        host = host.strip("[]")
        ip_obj = ipaddress.ip_address(host)
        port_num = int(port_s)
        if not (1 <= port_num <= 65535):
            raise ValueError(f"Invalid peer port in {part!r}")
        canonical_addr = f"[{host}]:{port_num}" if ip_obj.version == 6 else f"{host}:{port_num}"

        if overlay_only and not _is_tailscale_ip_obj(ip_obj):
            raise ValueError(
                f"overlay_policy_violation: Peer {canonical_addr} is outside the Tailscale overlay while AEROMESH_PIPELINE_OVERLAY_ONLY is enabled."
            )

        if ip_obj.is_loopback:
            if explicit_id and explicit_id != local_id:
                raise ValueError(
                    f"unpaired_peer_mismatch: Peer ID {explicit_id!r} does not match local identity {local_id!r} for {canonical_addr}."
                )
            resolved_id = local_id
        else:
            match = None
            for p in paired_peers:
                w_ep = str(p.get("worker_endpoint") or "").strip()
                if w_ep == canonical_addr or (
                    host in (str(p.get("wifi_ip") or "").strip(), str(p.get("tailscale_ip") or "").strip())
                    and extract_host_from_endpoint(w_ep) == host
                    and (":" not in w_ep or w_ep.rsplit(":", 1)[-1] == str(port_num))
                ):
                    match = p
                    break
            if match is None:
                raise ValueError(
                    f"unpaired_peer_address: Peer {canonical_addr} is not in the paired cluster registry."
                )
            reg_id = str(match.get("peer_id") or match.get("node_name") or "").strip()
            if not reg_id:
                raise ValueError(f"unpaired_peer_address: Paired peer {canonical_addr} is missing peer_id.")
            if explicit_id and explicit_id not in (reg_id, str(match.get("id") or "").strip()):
                raise ValueError(
                    f"unpaired_peer_mismatch: Peer ID {explicit_id!r} does not match paired identity {reg_id!r} for {canonical_addr}."
                )
            resolved_id = reg_id

        validated.append(f"{resolved_id}@{canonical_addr}")
    return ",".join(validated)


def get_server_config_file() -> str:
    return os.path.join(get_data_dir(), "server_config.json")


def _load_server_config() -> dict:
    cfg = load_server_config_file(get_server_config_file())
    if os.environ.get("AEROMESH_N_CTX"):
        try:
            cfg["n_ctx"] = validate_n_ctx(os.environ.get("AEROMESH_N_CTX"))
        except Exception:
            pass
    if os.environ.get("AEROMESH_NGL"):
        try:
            cfg["ngl"] = validate_ngl(os.environ.get("AEROMESH_NGL"))
        except Exception:
            pass
    return cfg


def _save_server_config(cfg: dict) -> dict:
    saved = save_server_config_file(get_server_config_file(), cfg)
    try:
        _upsert_env_var("AEROMESH_N_CTX", str(saved["n_ctx"]))
        _upsert_env_var("AEROMESH_NGL", str(saved["ngl"]))
    except Exception as exc:
        logger.warning("Could not mirror runtime config to .env: %s", exc)
    return saved


def _ensure_api_key() -> str:
    cur = os.environ.get("AEROMESH_API_KEY", "").strip()
    if cur:
        return cur
    fresh = generate_api_key()
    _upsert_env_var("AEROMESH_API_KEY", fresh)
    return fresh


def _pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _read_persisted_env_var(key: str) -> str:
    env_path = os.path.join(get_data_dir(), ".env")
    if os.path.isfile(env_path):
        prefix = f"{key}="
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if stripped.startswith(prefix):
                        return stripped[len(prefix):].strip().strip('"').strip("'")
        except Exception:
            pass
    return os.environ.get(key, "").strip()


class NodeRuntimeManager:
    def __init__(self):
        self.lock = threading.RLock()
        self.role = "idle"
        self.model = "test.gguf"
        self.peers = ""
        self.layers = ""
        cfg = _load_server_config()
        self.n_ctx = cfg.get("n_ctx", DEFAULT_N_CTX)
        self.ngl = cfg.get("ngl", DEFAULT_NGL)
        self.bind = cfg.get("bind_host", "127.0.0.1")
        self.process = None
        self.worker_id = "local-0"
        self.control_url: Optional[str] = None
        self.supervisor_token: Optional[str] = None
        self.key_epoch: int = int(os.environ.get("AEROMESH_KEY_EPOCH", "1") or "1")
        self.last_launch_args: Optional[dict] = None
        self.listener_addr: Optional[str] = None
        self.launch_started_at: Optional[float] = None
        self.logs = ["[AeroMesh Studio] Ready. Click a Role Card above to start Coordinator, Worker, or Full Local Mesh."]

    def push_log(self, line: str):
        with self.lock:
            self.logs.append(line)
            if len(self.logs) > 120:
                self.logs = self.logs[-120:]

    def is_running(self) -> bool:
        with self.lock:
            if self.process is None:
                return False
            poll = self.process.poll()
            if poll is not None:
                self.role = "idle"
                self.process = None
                self.listener_addr = None
                self.launch_started_at = None
                return False
            return True

    def is_current_child(self, proc) -> bool:
        """True only while `proc` is the supervised child and has not exited."""
        with self.lock:
            if proc is None or self.process is not proc:
                return False
            try:
                return proc.poll() is None
            except Exception:
                return False

    def _record_listener_ready(self, proc, addr: str) -> None:
        """Accepts a readiness marker only from the currently supervised child."""
        with self.lock:
            if self.process is not proc:
                return
            try:
                if proc.poll() is not None:
                    return
            except Exception:
                return
            self.listener_addr = addr

    async def wait_listener_ready(self, proc, timeout: float) -> Optional[str]:
        """Waits (without holding the manager lock) for `proc` to publish its bound listener."""
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            with self.lock:
                if self.process is not proc:
                    return None
                if self.listener_addr:
                    return self.listener_addr
                try:
                    exited = proc.poll() is not None
                except Exception:
                    exited = True
                if exited:
                    return None
            if time.monotonic() >= deadline:
                return None
            await asyncio.sleep(0.1)

    def supervisor_snapshot(self) -> dict:
        """Returns a lock-consistent snapshot of the supervised child and launch settings."""
        with self.lock:
            running = self.is_running()
            return {
                "running": running,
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
                "launch_args": dict(self.last_launch_args) if self.last_launch_args else None,
            }

    def stop(self) -> bool:
        """Stops the managed child process and verifies it has exited."""
        with self.lock:
            return self._stop_locked(self.process)

    def stop_exact(self, proc) -> bool:
        """Stops `proc` only if it is still the supervised child; True when exit is confirmed."""
        with self.lock:
            if proc is None or self.process is not proc:
                return False
            return self._stop_locked(proc)

    def _stop_locked(self, proc) -> bool:
        exited = True
        if proc is not None:
            pid = proc.pid
            if sys.platform == "win32":
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(pid)],
                        capture_output=True,
                        creationflags=0x08000000,
                        timeout=5,
                    )
                except Exception:
                    pass
            try:
                proc.kill()
                proc.wait(timeout=3)
            except Exception:
                pass
            exited = proc.poll() is not None
            if exited:
                self.process = None
        if exited:
            self.role = "idle"
            self.control_url = None
            self.supervisor_token = None
            self.listener_addr = None
            self.launch_started_at = None
            self.logs.append("[AeroMesh Studio] Node stopped by user.")
        return exited

    def build_spawn_env(
        self,
        safe_n_ctx: int,
        safe_ngl: int,
        control_bind: Optional[str],
        supervisor_token: str,
    ) -> dict:
        """Builds a fresh child environment from live persisted config (never a stale boot snapshot)."""
        env_map = os.environ.copy()
        latest_worker_secret = _read_persisted_env_var("AEROMESH_WORKER_SECRET")
        if latest_worker_secret:
            env_map["AEROMESH_WORKER_SECRET"] = latest_worker_secret
        latest_api_key = _read_persisted_env_var("AEROMESH_API_KEY")
        if latest_api_key:
            env_map["AEROMESH_API_KEY"] = latest_api_key
        env_map["AEROMESH_N_CTX"] = str(safe_n_ctx)
        env_map["AEROMESH_NGL"] = str(safe_ngl)
        env_map["AEROMESH_SUPERVISOR_TOKEN"] = supervisor_token
        if not env_map.get("AEROMESH_PEER_ID", "").strip():
            env_map["AEROMESH_PEER_ID"] = _local_peer_id()
        if control_bind:
            env_map["AEROMESH_CONTROL_BIND"] = control_bind
        else:
            env_map.pop("AEROMESH_CONTROL_BIND", None)
        return env_map

    def start(
        self,
        role: str,
        model: str,
        peers: str,
        layers: str = "",
        n_ctx: Optional[int] = None,
        ngl: Optional[int] = None,
        bind: Optional[str] = None,
    ) -> dict:
        role_clean = str(role or "").strip().lower()
        if role_clean not in ("worker", "coordinator", "all"):
            return {"status": "error", "message": f"Invalid role: {role!r}"}
        saved_cfg = _load_server_config()
        try:
            model_path = _resolve_confined_model_file(model)
            safe_peers = _validate_peers_csv(peers)
            safe_layers = validate_layer_range_arg(layers)
            safe_n_ctx = validate_n_ctx(n_ctx if n_ctx is not None else saved_cfg.get("n_ctx", DEFAULT_N_CTX))
            safe_ngl = validate_ngl(ngl if ngl is not None else saved_cfg.get("ngl", DEFAULT_NGL))
            raw_bind = bind if bind is not None else saved_cfg.get("bind_host", "127.0.0.1")
            safe_bind = "0.0.0.0" if str(raw_bind).strip() == "0.0.0.0" else "127.0.0.1"
        except Exception as exc:
            return {"status": "error", "message": str(exc)}

        if safe_bind == "0.0.0.0":
            _ensure_api_key()

        self.stop()
        install_dir = get_install_dir()
        data_dir = get_data_dir()
        os.makedirs(data_dir, exist_ok=True)
        exe_name = "aeromesh.exe" if sys.platform == "win32" else "aeromesh"
        release_engine = os.path.join(install_dir, "target", "release", exe_name)
        engine_candidates = [
            os.path.join(install_dir, exe_name),
            os.path.join(install_dir, "bin", exe_name),
        ]
        if os.path.isfile(os.path.join(install_dir, "Cargo.toml")):
            engine_candidates.insert(0, release_engine)
        else:
            engine_candidates.append(release_engine)
        engine_candidates.append(os.path.join(install_dir, "target", "debug", exe_name))
        engine_exe = next((c for c in engine_candidates if os.path.isfile(c)), exe_name)

        supervisor_token = secrets.token_hex(32)
        control_bind = None
        if role_clean == "worker":
            ctrl_port = _pick_free_loopback_port()
            control_bind = f"127.0.0.1:{ctrl_port}"
            control_url = f"http://{control_bind}/internal/rotate-cluster-key"
        else:
            control_url = f"{AEROMESH_BACKEND_URL}/internal/rotate-cluster-key"

        cmd = [engine_exe]
        if role_clean == "worker":
            cmd += [
                "start", "--role", "worker", "--port", "50052",
                "--model", model_path, "--ctx", str(safe_n_ctx), "--ngl", str(safe_ngl),
            ]
            if safe_layers:
                cmd += ["--layers", safe_layers]
        elif role_clean == "coordinator":
            cmd += [
                "start", "--role", "coordinator", "--model", model_path,
                "--port", "8080", "--bind", safe_bind,
                "--ctx", str(safe_n_ctx), "--ngl", str(safe_ngl),
            ]
            if safe_peers:
                cmd += ["--peers", safe_peers]
            if safe_layers:
                cmd += ["--layers", safe_layers]
        else:
            cmd += [
                "start", "--role", "all", "--model", model_path,
                "--port", "8080", "--bind", safe_bind,
                "--ctx", str(safe_n_ctx), "--ngl", str(safe_ngl),
            ]

        child_env = self.build_spawn_env(safe_n_ctx, safe_ngl, control_bind, supervisor_token)
        launch_snapshot = {
            "role": role_clean,
            "model": model_path,
            "peers": safe_peers,
            "layers": safe_layers,
            "n_ctx": safe_n_ctx,
            "ngl": safe_ngl,
            "bind": safe_bind,
        }

        with self.lock:
            self.logs.clear()
            self.logs.append(
                f"[AeroMesh Studio] Started role '{role_clean.upper()}' with model '{os.path.basename(model_path)}' "
                f"(ctx={safe_n_ctx}, ngl={'ALL' if safe_ngl < 0 else safe_ngl}, bind={safe_bind})"
            )
            # Every launch starts unverified: the listener marker from a previous
            # child must never authorize a rotation against the new one.
            self.listener_addr = None
            self.launch_started_at = time.monotonic()
            try:
                creationflags = 0x08000000 if sys.platform == "win32" else 0
                proc = subprocess.Popen(
                    cmd,
                    cwd=data_dir,
                    env=child_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    creationflags=creationflags,
                )
                self.process = proc
                self.role = role_clean
                self.model = os.path.basename(model_path)
                self.peers = safe_peers
                self.layers = safe_layers
                self.n_ctx = safe_n_ctx
                self.ngl = safe_ngl
                self.bind = safe_bind
                self.control_url = control_url
                self.supervisor_token = supervisor_token
                self.key_epoch = int(os.environ.get("AEROMESH_KEY_EPOCH", str(self.key_epoch)) or "1")
                self.last_launch_args = launch_snapshot

                def log_reader(p: subprocess.Popen):
                    for line in iter(p.stdout.readline, ""):
                        clean = line.rstrip()
                        if not clean:
                            continue
                        ready_addr = _parse_listener_ready_marker(clean)
                        if ready_addr is not None:
                            self._record_listener_ready(p, ready_addr)
                            continue
                        self.push_log(clean)
                    p.stdout.close()

                t = threading.Thread(target=log_reader, args=(proc,), daemon=True)
                t.start()
                return {
                    "status": "ok",
                    "role": role_clean,
                    "model": self.model,
                    "peers": safe_peers,
                    "n_ctx": safe_n_ctx,
                    "ngl": safe_ngl,
                    "bind_host": safe_bind,
                }
            except Exception as e:
                self.listener_addr = None
                self.launch_started_at = None
                self.logs.append(f"[AeroMesh Studio] Failed to start aeromesh.exe: {e}")
                return {"status": "error", "message": str(e)}

    def respawn_last(self) -> dict:
        with self.lock:
            args = dict(self.last_launch_args) if self.last_launch_args else None
        if not args:
            return {"status": "error", "message": "No previous launch parameters available for respawn."}
        return self.start(**args)

    async def _send_rotation_control(
        self,
        control_url: str,
        supervisor_token: str,
        new_secret: str,
        drain_timeout: float,
    ) -> dict:
        timeout_cfg = httpx.Timeout(connect=2.0, read=max(3.0, drain_timeout + 1.0), write=2.0, pool=2.0)
        async with httpx.AsyncClient(timeout=timeout_cfg, follow_redirects=False) as ctl:
            resp = await ctl.post(
                control_url,
                json={"new_secret": new_secret, "drain_timeout_ms": int(drain_timeout * 1000)},
                headers={"X-AeroMesh-Supervisor-Token": supervisor_token},
            )
            if resp.status_code != 200:
                raise RuntimeError(f"Worker rotation control returned HTTP {resp.status_code}")
            data = resp.json()
            if not isinstance(data, dict) or not data.get("ok"):
                raise RuntimeError(f"Worker rotation control rejected: {data}")
            return data

    async def rotate_managed_workers(
        self,
        new_secret: str,
        new_epoch: int,
        drain_timeout: float = 3.0,
    ) -> list:
        """Coordinates key rotation & live session revocation across all managed child processes."""
        if not self.is_running():
            return []

        with self.lock:
            worker_id = self.worker_id
            role = self.role
            control_url = self.control_url
            supervisor_token = self.supervisor_token
            can_respawn = self.last_launch_args is not None

        if control_url and supervisor_token:
            try:
                ack = await self._send_rotation_control(
                    control_url, supervisor_token, new_secret, drain_timeout
                )
                with self.lock:
                    self.key_epoch = new_epoch
                return [{
                    "worker_id": worker_id,
                    "role": role,
                    "method": "live_reload",
                    "revoked_sessions": int(ack.get("revoked_sessions") or 0),
                    "worker_epoch": int(ack.get("epoch") or new_epoch),
                    "verified": True,
                }]
            except Exception as exc:
                logger.warning(
                    "Live key rotation failed for managed worker '%s' (%s); falling back to termination%s.",
                    worker_id, exc, "/respawn" if can_respawn else "",
                )

        # Fail-closed fallback: terminate child process cleanly so old key sockets cannot remain open.
        exited = await asyncio.to_thread(self.stop)
        if not exited:
            return [{
                "worker_id": worker_id,
                "role": role,
                "method": "failed_revocation",
                "revoked_sessions": 0,
                "verified": False,
                "error": "Managed worker process failed to terminate after rotation timeout.",
            }]

        if can_respawn:
            respawn_res = await asyncio.to_thread(self.respawn_last)
            if respawn_res.get("status") != "ok":
                return [{
                    "worker_id": worker_id,
                    "role": role,
                    "method": "failed_revocation",
                    "revoked_sessions": 0,
                    "verified": False,
                    "error": respawn_res.get("message") or "Failed to respawn worker with rotated key.",
                }]
            with self.lock:
                self.key_epoch = new_epoch
            return [{
                "worker_id": worker_id,
                "role": role,
                "method": "respawned",
                "revoked_sessions": 0,
                "verified": True,
            }]

        with self.lock:
            self.key_epoch = new_epoch
        return [{
            "worker_id": worker_id,
            "role": role,
            "method": "terminated",
            "revoked_sessions": 0,
            "verified": True,
        }]


node_manager = NodeRuntimeManager()


# ---------------------------------------------------------------------------
# MANAGED COORDINATOR OWNERSHIP & READINESS
# ---------------------------------------------------------------------------
def _parse_listener_ready_marker(line: str) -> Optional[str]:
    """Extracts the bound listener address from a supervised engine marker line."""
    parts = str(line or "").strip().split()
    if not parts or parts[0] != LISTENER_READY_MARKER:
        return None
    for part in parts[1:]:
        if part.startswith("addr="):
            addr = part[len("addr="):].strip()
            return addr or None
    return None


def _split_socket_addr(addr: str) -> Optional[tuple[str, int]]:
    value = str(addr or "").strip()
    if not value:
        return None
    host, sep, port_raw = value.rpartition(":")
    if not sep:
        return None
    try:
        port = int(port_raw)
    except ValueError:
        return None
    return _strip_host_brackets(host), port


def _direct_loopback_backend_target() -> Optional[tuple[str, int]]:
    """Returns (host, port) only for a direct IPv4 loopback backend URL."""
    parsed = urlparse(AEROMESH_BACKEND_URL)
    if parsed.scheme != "http":
        return None
    if (parsed.hostname or "").strip().lower() != "127.0.0.1":
        return None
    try:
        port = parsed.port or 80
    except ValueError:
        return None
    return "127.0.0.1", port


def _managed_coordinator_state(snapshot: dict) -> str:
    """Classifies backend ownership as `managed`, `not_ready`, or `external`.

    A child only proves ownership when it is a live supervisor-launched
    `coordinator`/`all` process whose confirmed listener (loopback or wildcard
    IPv4) matches the configured direct loopback backend port. Everything else
    is externally managed and must be rotated through its own supervisor.
    """
    backend = _direct_loopback_backend_target()
    if backend is None:
        return "external"
    if not snapshot.get("running") or snapshot.get("role") not in ("coordinator", "all"):
        return "external"

    listener = _split_socket_addr(snapshot.get("listener_addr") or "")
    if listener is None:
        started = snapshot.get("launch_started_at")
        if started is not None and (time.monotonic() - float(started)) < NODE_START_DEADLINE_SECONDS:
            return "not_ready"
        return "external"

    host, port = listener
    if host not in ("127.0.0.1", "0.0.0.0") or port != backend[1]:
        return "external"
    return "managed"


ROTATION_PROBE_TIMEOUT = httpx.Timeout(connect=3.0, read=5.0, write=3.0, pool=3.0)


def _direct_loopback_client(base_url: str) -> httpx.AsyncClient:
    """Builds a proxy-free client pinned to the managed coordinator's loopback listener."""
    return httpx.AsyncClient(
        base_url=base_url,
        timeout=ROTATION_PROBE_TIMEOUT,
        follow_redirects=False,
        trust_env=False,
    )


def _bearer_headers(key: str) -> dict:
    return {"Authorization": f"Bearer {str(key or '').strip()}"}


def _is_valid_model_list(status_code: int, payload: Optional[dict]) -> bool:
    return (
        status_code == 200
        and isinstance(payload, dict)
        and isinstance(payload.get("data"), list)
    )


def _is_invalid_api_key_rejection(status_code: int, payload: Optional[dict]) -> bool:
    if status_code != 401 or not isinstance(payload, dict):
        return False
    error = payload.get("error")
    return isinstance(error, dict) and error.get("code") == "invalid_api_key"


def _active_model_id(payload: Optional[dict]) -> str:
    if not isinstance(payload, dict):
        return ""
    entries = [
        m for m in (payload.get("data") or [])
        if isinstance(m, dict) and m.get("id")
    ]
    for entry in entries:
        if entry.get("is_active"):
            return str(entry["id"])
    return str(entries[0]["id"]) if entries else ""


async def _coordinator_reachable(client) -> bool:
    try:
        resp = await client.get("/health")
        return int(resp.status_code) == 200
    except Exception:
        return False


async def _coordinator_models_probe(client, key: str) -> tuple[int, Optional[dict]]:
    """Reads the protected model list with an explicit bearer, never via the shared proxy client."""
    try:
        resp = await client.get("/v1/models", headers=_bearer_headers(key))
    except Exception:
        return 0, None
    try:
        payload = resp.json()
    except Exception:
        payload = None
    return int(resp.status_code), payload if isinstance(payload, dict) else None


@app.get("/api/node/state", dependencies=[Depends(verify_gateway_access)])
async def node_state():
    gguf_models = []
    image_models = []
    seen_gguf = set()
    seen_img = set()
    for models_dir in get_models_dirs():
        if os.path.isdir(models_dir):
            for f in sorted(os.listdir(models_dir)):
                if f.endswith(".gguf") and not _is_slice_file(f) and not is_slice_filename(f):
                    if f not in seen_gguf:
                        seen_gguf.add(f)
                        gguf_models.append(f)
                elif f.endswith(".safetensors"):
                    if f not in seen_img:
                        seen_img.add(f)
                        image_models.append(f)

    cfg = _load_server_config()
    with node_manager.lock:
        role = node_manager.role
        model = node_manager.model
        peers = node_manager.peers
        running = node_manager.is_running()
        logs_copy = list(node_manager.logs)
        active_n_ctx = node_manager.n_ctx if running else cfg.get("n_ctx", DEFAULT_N_CTX)
        active_ngl = node_manager.ngl if running else cfg.get("ngl", DEFAULT_NGL)
        active_bind = node_manager.bind if running else cfg.get("bind_host", "127.0.0.1")

    return {
        "role": role,
        "running": running,
        "model": model,
        "peers": peers,
        "n_ctx": active_n_ctx,
        "ngl": active_ngl,
        "bind_host": active_bind,
        "lan_exposed": active_bind == "0.0.0.0",
        "gpu": get_gpu_summary(),
        "hardware": detect_local_hardware(),
        "wifi_ip": get_local_wifi_ip(),
        "tailscale_ip": get_tailscale_ip(),
        "models_dir": get_models_dirs()[0],
        "models": gguf_models,
        "image_models": image_models,
        "cluster_fingerprint": _secret_fingerprint(os.environ.get("AEROMESH_WORKER_SECRET", "")),
        "paired_peers": load_paired_peers(),
        "logs": logs_copy,
    }


@app.post("/api/node/start", dependencies=[Depends(verify_gateway_access)])
async def node_start(request: Request):
    body = await _read_json_body(request)
    role = str(body.get("role", "all")).strip().lower()
    model = str(body.get("model", "")).strip()
    peers = str(body.get("peers", "")).strip()
    layers = str(body.get("layers", "") or "").strip()
    n_ctx = body.get("n_ctx")
    ngl = body.get("ngl")
    bind = body.get("bind_host") or body.get("bind")
    if bind is None and "lan_exposed" in body:
        bind = "0.0.0.0" if bool(body.get("lan_exposed")) else "127.0.0.1"

    if role == "auto":
        discovered = await asyncio.to_thread(discover_mesh_workers_sync, 50052)
        if discovered:
            peers = ",".join(d["endpoint"] for d in discovered)
            role = "coordinator"
        else:
            role = "all"

    async with _get_node_operation_lock():
        res = node_manager.start(
            role,
            model,
            peers,
            layers=layers,
            n_ctx=n_ctx,
            ngl=ngl,
            bind=bind,
        )
    status_code = 200 if res.get("status") == "ok" else 400
    return JSONResponse(status_code=status_code, content=res)


@app.post("/api/node/stop", dependencies=[Depends(verify_gateway_access)])
async def node_stop():
    async with _get_node_operation_lock():
        node_manager.stop()
    return {"status": "stopped", "role": "idle"}


async def _build_server_config_payload(*, ensure_key: bool = True) -> dict:
    cfg = _load_server_config()
    api_key = _ensure_api_key() if ensure_key else os.environ.get("AEROMESH_API_KEY", "").strip()
    wifi_ip = get_local_wifi_ip()
    ts_ip = get_tailscale_ip()
    ts_connected = bool(ts_ip and ts_ip != "Not Connected")

    coordinator_online = False
    active_model = ""
    try:
        client = get_backend_client()
        resp = await client.get("/v1/models", headers=get_auth_headers(), timeout=1.5)
        if resp.status_code == 200:
            coordinator_online = True
            data = resp.json()
            models_list = data.get("data") or []
            active_entry = next(
                (m for m in models_list if isinstance(m, dict) and m.get("is_active")),
                models_list[0] if (models_list and isinstance(models_list[0], dict)) else None,
            )
            if active_entry:
                active_model = str(active_entry.get("id") or "")
    except Exception:
        pass

    with node_manager.lock:
        node_running = node_manager.is_running()
        node_role = node_manager.role
        if not active_model and node_manager.model and node_manager.model != "test.gguf":
            active_model = node_manager.model

    if not active_model:
        active_model = "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf"

    lan_exposed = bool(cfg.get("lan_exposed", False))
    bind_host = "0.0.0.0" if lan_exposed else "127.0.0.1"
    base_url = f"{AEROMESH_BACKEND_URL.rstrip('/')}/v1"
    gateway_base_url = f"http://127.0.0.1:{AEROMESH_UI_PORT}/v1"
    lan_url = f"http://{wifi_ip}:8080/v1" if wifi_ip and wifi_ip != "127.0.0.1" else ""
    tailscale_url = f"http://{ts_ip}:8080/v1" if ts_connected else ""
    display_url = lan_url if (lan_exposed and lan_url) else base_url

    snippets = generate_integration_snippets(
        base_url=display_url,
        api_key_placeholder="YOUR_AEROMESH_API_KEY",
        model_name=active_model,
    )

    return {
        "base_url": base_url,
        "gateway_base_url": gateway_base_url,
        "lan_url": lan_url,
        "tailscale_url": tailscale_url,
        "active_endpoint_url": display_url,
        "lan_exposed": lan_exposed,
        "bind_host": bind_host,
        "api_key": api_key,
        "api_key_masked": mask_api_key(api_key),
        "api_key_configured": bool(api_key),
        "n_ctx": cfg.get("n_ctx", DEFAULT_N_CTX),
        "ngl": cfg.get("ngl", DEFAULT_NGL),
        "active_model": active_model,
        "coordinator_online": coordinator_online,
        "node_running": node_running,
        "node_role": node_role,
        "capabilities": {
            "chat_completions": True,
            "streaming_sse": True,
            "tool_calling": True,
            "json_mode": True,
            "json_schema": True,
            "openai_compatible": True,
        },
        "snippets": snippets,
    }


@app.get("/api/server/config", dependencies=[Depends(verify_gateway_access)])
async def get_server_config_endpoint():
    return await _build_server_config_payload()


@app.post("/api/server/config", dependencies=[Depends(verify_gateway_access)])
async def update_server_config_endpoint(request: Request):
    body = await _read_json_body(request)
    current = _load_server_config()
    try:
        validated = validate_runtime_config(
            n_ctx=body.get("n_ctx", current.get("n_ctx", DEFAULT_N_CTX)),
            ngl=body.get("ngl", current.get("ngl", DEFAULT_NGL)),
            lan_exposed=body.get("lan_exposed", current.get("lan_exposed", False)),
            bind_host=body.get("bind_host"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    if validated["lan_exposed"]:
        _ensure_api_key()

    saved = _save_server_config(validated)

    restarted = False
    restart_error = None
    if bool(body.get("apply_restart", False)):
        async with _get_node_operation_lock():
            with node_manager.lock:
                is_running = node_manager.is_running()
                cur_role = node_manager.role
                cur_model = node_manager.model
                cur_peers = node_manager.peers
                cur_layers = node_manager.layers
            if is_running and cur_role in ("coordinator", "worker", "all") and cur_model:
                res = await asyncio.to_thread(
                    node_manager.start,
                    cur_role,
                    cur_model,
                    cur_peers,
                    layers=cur_layers,
                    n_ctx=saved["n_ctx"],
                    ngl=saved["ngl"],
                    bind=saved["bind_host"],
                )
                if res.get("status") == "ok":
                    restarted = True
                else:
                    restart_error = res.get("message")

    payload = await _build_server_config_payload()
    payload["saved"] = True
    payload["restarted"] = restarted
    if restart_error:
        payload["restart_error"] = restart_error
    return payload


async def _rotation_result(
    status_code: int,
    rotation_status: str,
    message: str,
    *,
    rotated: bool = False,
    restarted: bool = False,
    key_saved: bool = False,
    include_config: bool = False,
    ensure_key: bool = False,
    **extra,
) -> JSONResponse:
    """Builds a rotation response without ever echoing the previous credential."""
    payload = await _build_server_config_payload(ensure_key=ensure_key) if include_config else {}
    payload.update({
        "rotation_status": rotation_status,
        "rotated": bool(rotated),
        "restarted": bool(restarted),
        "key_saved": bool(key_saved),
        "message": message,
    })
    payload.update(extra)
    return JSONResponse(status_code=status_code, content=payload)


async def _rotate_api_key_transaction() -> JSONResponse:
    """Rotates the coordinator key only after proving a managed coordinator owns the backend.

    Order of operations mirrors the audit contract: ownership is established
    before any credential is generated, the original child must exit before the
    new value is persisted, and `completed` requires the replacement to both
    accept the new bearer and explicitly reject the previous one.
    """
    snapshot = node_manager.supervisor_snapshot()
    ownership = _managed_coordinator_state(snapshot)

    if ownership == "not_ready":
        return await _rotation_result(
            409,
            "coordinator_not_ready",
            "The managed coordinator is still starting. Wait for it to bind its listener, then retry the rotation.",
        )
    if ownership != "managed":
        return await _rotation_result(
            409,
            "external_rotation_required",
            "The configured backend is not served by a managed coordinator. Rotate AEROMESH_API_KEY in the coordinator supervisor, then update the gateway .env and reload the gateway.",
        )

    backend = _direct_loopback_backend_target()
    base_url = f"http://127.0.0.1:{backend[1]}"
    previous_key = os.environ.get("AEROMESH_API_KEY", "").strip()
    if not previous_key:
        return await _rotation_result(
            409,
            "coordinator_not_ready",
            "The gateway has no current API key to verify against the managed coordinator. Configure AEROMESH_API_KEY and retry.",
        )

    # Confirm the managed child is actually serving with the current key before
    # disrupting it, and capture the model that is active right now.
    async with _direct_loopback_client(base_url) as probe:
        if not await _coordinator_reachable(probe):
            return await _rotation_result(
                409,
                "coordinator_not_ready",
                "The managed coordinator listener is bound but not reachable yet. Retry once it reports online.",
            )
        current_status, current_models = await _coordinator_models_probe(probe, previous_key)

    if not _is_valid_model_list(current_status, current_models):
        return await _rotation_result(
            409,
            "coordinator_not_ready",
            "The managed coordinator did not accept the current gateway key. Verify the gateway and coordinator configuration, then retry.",
        )

    spawn_model = _active_model_id(current_models) or snapshot.get("model") or ""
    try:
        _resolve_confined_model_file(spawn_model)
    except Exception:
        return await _rotation_result(
            409,
            "failed",
            "The coordinator's active model is not available in the local models directory. Restore the model file before rotating the key.",
        )

    original = snapshot.get("process")
    exited = await asyncio.to_thread(node_manager.stop_exact, original)
    if not exited:
        return await _rotation_result(
            500,
            "failed",
            "The original managed coordinator did not exit. No key was changed; stop the node manually and retry.",
        )

    fresh = generate_api_key()
    try:
        await asyncio.to_thread(_upsert_env_var, "AEROMESH_API_KEY", fresh)
    except Exception as exc:
        logger.warning("Could not persist rotated API key: %s", exc)
        return await _rotation_result(
            500,
            "failed",
            "The replacement key could not be saved. The original coordinator was stopped and no replacement was started.",
        )

    launch = dict(snapshot.get("launch_args") or {})
    start_args = {
        "role": launch.get("role") or snapshot.get("role") or "coordinator",
        "model": spawn_model,
        "peers": launch.get("peers", snapshot.get("peers", "")),
        "layers": launch.get("layers", snapshot.get("layers", "")),
        "n_ctx": launch.get("n_ctx", snapshot.get("n_ctx")),
        "ngl": launch.get("ngl", snapshot.get("ngl")),
        "bind": launch.get("bind", snapshot.get("bind")),
    }
    try:
        start_res = await asyncio.to_thread(node_manager.start, **start_args)
    except Exception as exc:
        start_res = {"status": "error", "message": str(exc)}

    if start_res.get("status") != "ok":
        return await _rotation_result(
            503,
            "activation_pending",
            "The replacement key was saved but the managed coordinator could not be restarted. Start the managed node to activate the new key.",
            key_saved=True,
            include_config=True,
            ensure_key=True,
        )

    replacement = node_manager.supervisor_snapshot().get("process")
    await reset_backend_client()
    ready_addr = await node_manager.wait_listener_ready(replacement, NODE_START_DEADLINE_SECONDS)
    if not ready_addr:
        return await _rotation_result(
            503,
            "activation_pending",
            "The replacement key was saved but the restarted coordinator did not become ready in time. Start the managed node to activate the new key.",
            key_saved=True,
            include_config=True,
            ensure_key=True,
        )

    async with _direct_loopback_client(base_url) as probe:
        if not await _coordinator_reachable(probe):
            return await _rotation_result(
                503,
                "activation_pending",
                "The replacement key was saved but the restarted coordinator is not reachable yet. Start the managed node to activate the new key.",
                key_saved=True,
                include_config=True,
                ensure_key=True,
            )
        new_status, new_models = await _coordinator_models_probe(probe, fresh)
        old_status, old_payload = await _coordinator_models_probe(probe, previous_key)

    # Evidence is only valid while the verified replacement is still the child
    # that owns the listener.
    if not node_manager.is_current_child(replacement):
        return await _rotation_result(
            503,
            "activation_pending",
            "The restarted coordinator exited before verification completed. Start the managed node to activate the new key.",
            key_saved=True,
            include_config=True,
            ensure_key=True,
        )

    if _is_valid_model_list(new_status, new_models) and _is_invalid_api_key_rejection(old_status, old_payload):
        return await _rotation_result(
            200,
            "completed",
            "Rotated AEROMESH_API_KEY. The managed coordinator accepted the new key and rejected the previous key.",
            rotated=True,
            restarted=True,
            key_saved=True,
            include_config=True,
            ensure_key=True,
            previous_key_rejected=True,
        )

    if _is_valid_model_list(old_status, old_payload):
        stopped = await asyncio.to_thread(node_manager.stop_exact, replacement)
        return await _rotation_result(
            503,
            "activation_pending",
            (
                "The restarted coordinator still accepted the previous key and was "
                + ("stopped." if stopped else "left running because exit was not confirmed.")
                + " The new key is saved; start the managed node to activate it."
            ),
            key_saved=True,
            include_config=True,
            ensure_key=True,
            replacement_stopped=bool(stopped),
            previous_key_rejected=False,
        )

    return await _rotation_result(
        503,
        "activation_pending",
        "The restarted coordinator did not clearly accept the new key and reject the previous key. The new key is saved; restart the managed node to activate it.",
        key_saved=True,
        include_config=True,
        ensure_key=True,
        replacement_stopped=False,
        previous_key_rejected=False,
    )


@app.post("/api/server/api-key/rotate", dependencies=[Depends(verify_gateway_access)])
async def rotate_api_key_endpoint():
    async with _get_node_operation_lock():
        return await _rotate_api_key_transaction()


async def _read_json_body(request: Request) -> dict:
    """Reads and validates a JSON object body."""
    raw = await read_body_limited(request)
    try:
        body = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail={"error": {"message": "Request body must be valid JSON",
                              "type": "invalid_request_error", "param": None,
                              "code": "invalid_json"}},
        )
    if not isinstance(body, dict):
        raise HTTPException(
            status_code=400,
            detail={"error": {"message": "Request body must be a JSON object",
                              "type": "invalid_request_error", "param": None,
                              "code": "invalid_json"}},
        )
    return body


def _sse_error_frame(message: str) -> str:
    """Builds an SSE data frame carrying a user-visible error message."""
    payload = json.dumps({"choices": [{"index": 0, "delta": {"content": message}}]})
    return f"data: {payload}\n\n"


@app.post("/v1/chat/completions", dependencies=[Depends(verify_gateway_access)])
@app.post("/api/chat", dependencies=[Depends(verify_gateway_access)])
async def chat_completions(request: Request):
    """OpenAI-compatible chat completions proxy with full Tool-Calling & JSON-Mode support.

    Streaming requests (`stream: true`, the default) are delegated to the SSE
    path. Tool-calling (`tools`, `tool_choice`, `role: "tool"`) and structured
    output (`response_format`: `json_object` / `json_schema`) are translated
    cleanly so Continue.dev, Cline, Roo Code, Cursor, Open WebUI, and the
    OpenAI Python SDK work out-of-the-box.
    """
    body = await _read_json_body(request)
    upstream_body, compat_meta = prepare_openai_request(body)

    if body.get("stream", True):
        return _stream_response(upstream_body, compat_meta=compat_meta)

    client = get_backend_client()
    try:
        resp = await client.post(
            "/v1/chat/completions",
            json=upstream_body,
            headers=get_auth_headers(),
            timeout=httpx.Timeout(180.0, connect=10.0),
        )
        try:
            content = resp.json()
        except ValueError:
            content = {
                "error": {
                    "message": resp.text[:500] or f"Upstream returned HTTP {resp.status_code}",
                    "type": "api_error",
                    "param": None,
                    "code": "upstream_non_json",
                }
            }
        if resp.status_code == 200 and (compat_meta.get("tools_enabled") or compat_meta.get("json_mode")):
            content = transform_completion_response(content, compat_meta)
        return JSONResponse(status_code=resp.status_code, content=content)
    except httpx.ConnectError:
        logger.warning("Backend unreachable during chat completion")
        return JSONResponse(
            status_code=502,
            content={"error": "backend_unreachable",
                     "detail": "Cannot connect to the AeroMESH coordinator. Is it running?"}
        )
    except Exception:
        logger.exception("Chat completion proxy failed")
        return JSONResponse(
            status_code=500,
            content={"error": {"message": "Upstream request failed",
                               "type": "api_error", "param": None, "code": None}}
        )


@app.post("/api/chat/abort", dependencies=[Depends(verify_gateway_access)])
async def chat_abort():
    """Signals stream cancellation to the backend coordinator."""
    client = get_backend_client()
    try:
        resp = await client.post("/api/chat/abort", headers=get_auth_headers(), timeout=2.0)
        # Report the real outcome rather than always claiming success.
        return JSONResponse(
            status_code=200,
            content={"status": "aborted", "backend_status": resp.status_code},
        )
    except Exception as exc:
        logger.info("Abort signal could not be delivered: %s", exc)
        return JSONResponse(
            status_code=200,
            content={"status": "aborted",
                     "backend_status": None,
                     "detail": "Coordinator unreachable; the client-side stream was still cancelled."},
        )


@app.post("/api/chat/stream", dependencies=[Depends(verify_gateway_access)])
async def chat_stream_endpoint(request: Request):
    """SSE streaming endpoint used by the browser dashboard."""
    body = await _read_json_body(request)
    upstream_body, compat_meta = prepare_openai_request(body)
    return _stream_response(upstream_body, compat_meta=compat_meta)


def _stream_response(body: dict, compat_meta: Optional[dict] = None) -> StreamingResponse:
    """Streams a chat completion as Server-Sent Events.

    Note on timeouts: `read=None` is deliberate. A finite read timeout would
    terminate long reasoning traces mid-generation. When tool-calling or JSON
    mode is active, tokens are buffered and emitted as spec-compliant OpenAI
    `tool_calls` or JSON SSE chunks; regular chat streams pass through with
    zero added buffering latency.
    """
    client = get_backend_client()
    needs_structured_parse = bool(
        compat_meta and (compat_meta.get("tools_enabled") or compat_meta.get("json_mode"))
    )

    async def stream_generator():
        try:
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json=body,
                headers=get_auth_headers(),
                timeout=httpx.Timeout(connect=10.0, read=None, write=30.0, pool=10.0),
            ) as response:
                if response.status_code != 200:
                    err_text = (await response.aread()).decode("utf-8", errors="ignore")
                    logger.warning("Backend returned HTTP %s: %s", response.status_code, err_text[:500])
                    yield _sse_error_frame(
                        f"\n\n❌ **AeroMesh backend error**: HTTP {response.status_code}\n\n"
                        f"```\n{err_text[:1000]}\n```"
                    )
                    return

                if not needs_structured_parse:
                    async for chunk in response.aiter_raw():
                        yield chunk
                    return

                # Structured tool-calling / JSON-mode stream framing
                collected_parts = []
                completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                model_name = str(body.get("model") or "aeromesh-model")
                buf = ""
                async for raw_bytes in response.aiter_bytes():
                    buf += raw_bytes.decode("utf-8", errors="ignore")
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        stripped = line.strip()
                        if not stripped.startswith("data:"):
                            continue
                        data_str = stripped[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            evt = json.loads(data_str)
                            if evt.get("id"):
                                completion_id = str(evt["id"])
                            if evt.get("model"):
                                model_name = str(evt["model"])
                            choices = evt.get("choices") or []
                            if choices and isinstance(choices[0], dict):
                                delta = choices[0].get("delta") or {}
                                content_piece = delta.get("content")
                                if isinstance(content_piece, str):
                                    collected_parts.append(content_piece)
                        except Exception:
                            pass

                full_text = "".join(collected_parts)
                for frame in build_tool_call_sse_frames(
                    full_text=full_text,
                    meta=compat_meta or {},
                    completion_id=completion_id,
                    model=model_name,
                ):
                    yield frame
        except httpx.ConnectError:
            yield _sse_error_frame(
                "❌ **AeroMesh coordinator is offline**\n\n"
                f"Could not connect to `{AEROMESH_BACKEND_URL}`.\n\n"
                "Start the zero-weight cluster coordinator with:\n"
                "```powershell\n"
                "aeromesh serve --model models/<model>.gguf --layers 0..24 --peers <worker-ip>:50052 --port 8080\n"
                "```"
            )
        except Exception:
            logger.exception("SSE stream failed")
            yield _sse_error_frame(
                "\n\n❌ **Pipeline error**: the coordinator connection dropped. "
                "Check the coordinator logs for details."
            )

    return StreamingResponse(
        stream_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# LOCAL STABLE DIFFUSION IMAGE GENERATION & PEER DISCOVERY
# ---------------------------------------------------------------------------
def _find_sd_binary_and_model():
    install_dir = get_install_dir()
    sd_candidates = [
        os.path.join(install_dir, "bin", "diffusion", "sd-cli.exe"),
        os.path.join(install_dir, "bin", "sd-cli.exe"),
        os.path.join(install_dir, "bin", "sd.exe"),
        os.path.join(install_dir, "bin", "stable-diffusion.exe"),
    ]
    sd_bin = next((p for p in sd_candidates if os.path.exists(p)), None)
    sd_model = None
    candidates = []
    for models_dir in get_models_dirs():
        if os.path.isdir(models_dir):
            candidates += (
                glob.glob(os.path.join(models_dir, "*.safetensors"))
                + glob.glob(os.path.join(models_dir, "diffusion", "*.gguf"))
                + glob.glob(os.path.join(models_dir, "diffusion", "*.safetensors"))
            )
    if candidates:
        preferred = [
            c for c in candidates
            if "realvis" in os.path.basename(c).lower() or "dreamshaper" in os.path.basename(c).lower()
        ]
        sd_model = sorted(preferred)[0] if preferred else sorted(candidates)[0]
    return sd_bin, sd_model


def _probe_worker_port(ip_str: str, port: int = 50052, timeout: float = 0.35):
    t0 = time.perf_counter()
    try:
        with socket.create_connection((ip_str, port), timeout=timeout):
            rtt = round((time.perf_counter() - t0) * 1000.0, 2)
            return {"endpoint": f"{ip_str}:{port}", "ip": ip_str, "port": port, "rtt_ms": rtt}
    except Exception:
        return None


def discover_mesh_workers_sync(port: int = 50052):
    """Scans Tailscale mesh peers and local Wi-Fi LAN ARP neighbors in parallel."""
    candidate_ips = {}
    creationflags = 0x08000000 if sys.platform == "win32" else 0
    try:
        res = subprocess.run(
            ["tailscale", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=2.0,
            creationflags=creationflags,
        )
        if res.returncode == 0 and res.stdout:
            ts_data = json.loads(res.stdout)
            for peer in (ts_data.get("Peer") or {}).values():
                if not peer.get("Online"):
                    continue
                host = peer.get("HostName", "tailscale-peer")
                for ip in (peer.get("TailscaleIPs") or []):
                    if "." in ip:
                        candidate_ips[ip] = {"type": "Tailscale Direct WireGuard", "hostname": host}
    except Exception:
        pass

    local_ips = {"127.0.0.1", "0.0.0.0"}
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            local_ips.add(info[4][0])
    except Exception:
        pass

    try:
        arp = subprocess.run(
            ["arp", "-a"],
            capture_output=True,
            text=True,
            timeout=2.0,
            creationflags=creationflags,
        )
        if arp.returncode == 0:
            for m in re.finditer(r"(\d+\.\d+\.\d+\.\d+)\s+[0-9a-fA-F-]+\s+dynamic", arp.stdout):
                ip = m.group(1)
                if ip not in local_ips and not ip.endswith(".255") and not ip.startswith("224."):
                    candidate_ips.setdefault(ip, {"type": "Wi-Fi / LAN Direct TCP", "hostname": f"lan-{ip.split('.')[-1]}"})
    except Exception:
        pass

    discovered = []
    if candidate_ips:
        with ThreadPoolExecutor(max_workers=min(32, len(candidate_ips))) as ex:
            futures = {ex.submit(_probe_worker_port, ip, port): (ip, meta) for ip, meta in candidate_ips.items()}
            for fut, (ip, meta) in futures.items():
                hit = fut.result()
                if hit:
                    hit.update(meta)
                    discovered.append(hit)
    discovered.sort(key=lambda x: x["rtt_ms"])
    return discovered


@app.get("/api/cluster/discover", dependencies=[Depends(verify_gateway_access)])
async def cluster_discover():
    peers = await asyncio.to_thread(discover_mesh_workers_sync, 50052)
    sd_bin, sd_model = _find_sd_binary_and_model()
    return {
        "discovered_workers": peers,
        "count": len(peers),
        "diffusion_engine_ready": bool(sd_bin and sd_model),
        "diffusion_model": os.path.basename(sd_model) if sd_model else None,
    }


def _run_sd_cli_sync(
    sd_bin: str,
    sd_model: str,
    prompt: str,
    steps: int,
    width: int,
    height: int,
    out_png: str,
):
    creationflags = 0x08000000 if sys.platform == "win32" else 0
    cmd = [
        sd_bin,
        "-m", sd_model,
        "--type", "f16",
        "-p", prompt,
        "-n", "blurry, out of focus, low quality, deformed, watermark, text",
        "--cfg-scale", "7.0",
        "--sampling-method", "euler_a",
        "--steps", str(steps),
        "-W", str(width),
        "-H", str(height),
        "-o", out_png,
    ]
    logger.info("Launching local sd-cli (%dx%d, %d steps)", width, height, steps)
    res = subprocess.run(
        cmd,
        cwd=os.path.dirname(sd_bin),
        capture_output=True,
        text=True,
        timeout=180,
        creationflags=creationflags,
    )
    if res.returncode != 0:
        raise RuntimeError(((res.stderr or "") + "\n" + (res.stdout or "")).strip()[-300:] or f"sd-cli exited with {res.returncode}")


@app.post("/v1/images/generations", dependencies=[Depends(verify_gateway_access)])
@app.post("/api/image/stream", dependencies=[Depends(verify_gateway_access)])
async def generate_image_pipeline(request: Request):
    body = await _read_json_body(request)
    prompt = str(body.get("prompt", "")).strip()
    if not prompt:
        raise HTTPException(
            status_code=422,
            detail={"error": {"message": "Field 'prompt' is required",
                              "type": "invalid_request_error", "param": "prompt",
                              "code": "missing_required_field"}},
        )

    sd_bin, sd_model = _find_sd_binary_and_model()
    model_label = os.path.basename(sd_model) if sd_model else "Not Installed"
    try:
        steps = max(1, min(int(body.get("steps", 12)), 50))
        width = (max(256, min(int(body.get("width", 512)), 1024)) // 64) * 64
        height = (max(256, min(int(body.get("height", 512)), 1024)) // 64) * 64
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=422,
            detail={"error": {"message": "Fields 'steps', 'width', and 'height' must be integers",
                              "type": "invalid_request_error", "param": "steps",
                              "code": "invalid_value"}},
        )
    stream = bool(body.get("stream", True))

    async def dit_event_stream():
        t0 = time.perf_counter()
        client = get_backend_client()

        cluster_meta = {
            "connected": False,
            "transport": "Local GPU/CPU Stable Diffusion (sd-cli)",
            "rtt_ms": 0.0,
        }
        try:
            c_resp = await client.get("/api/cluster/status", headers=get_auth_headers(), timeout=1.5)
            if c_resp.status_code == 200:
                c_data = c_resp.json()
                cluster_meta.update(c_data)
                cluster_meta["connected"] = bool(c_data.get("connected", False))
        except Exception:
            pass

        mesh_active = bool(cluster_meta.get("connected"))
        transport_label = (
            f"Local sd-cli + LLM Prompt Conditioning ({cluster_meta.get('transport', 'Local')})"
            if mesh_active
            else "Local GPU/CPU Stable Diffusion (sd-cli)"
        )

        enhanced_prompt = prompt
        mesh_tokens_generated = 0
        if mesh_active:
            try:
                cond_resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "messages": [
                            {"role": "user", "content": f"Write a 12-word vivid visual lighting and lens description for: {prompt}"}
                        ],
                        "max_tokens": 24,
                        "temperature": 0.6,
                        "stream": False,
                    },
                    headers=get_auth_headers(),
                    timeout=10.0,
                )
                if cond_resp.status_code == 200:
                    ext = cond_resp.json().get("choices", [{}])[0].get("message", {}).get("content", "").strip()
                    ext = re.sub(r"<think>[\s\S]*?</think>", "", ext).strip()
                    if ext:
                        enhanced_prompt = f"{prompt}, {ext}"
                        mesh_tokens_generated = len(ext.split())
            except Exception as e:
                logger.warning("Prompt conditioning fallback: %s", e)

        if not (sd_bin and sd_model):
            final_evt = {
                "type": "dit_complete",
                "prompt": prompt,
                "conditioning": enhanced_prompt[:240],
                "mesh_active": mesh_active,
                "model_name": model_label,
                "steps": steps,
                "width": width,
                "height": height,
                "accum_wire_mb": 0.0,
                "weights_on_wire_mb": 0.0,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "b64_png": None,
                "sd_error": "Stable Diffusion engine (sd-cli.exe) or a .safetensors model is not installed. Select the Stable Diffusion component in the AeroMESH installer.",
                "transport": "Local sd-cli (Not Installed)",
            }
            yield f"data: {json.dumps(final_evt)}\n\n"
            yield "data: [DONE]\n\n"
            return

        yield f"data: {json.dumps({'type': 'dit_step', 'step': 1, 'total_steps': steps, 'mesh_active': mesh_active, 'stage1_blocks': 'Local UNet + CLIP Conditioning', 'stage2_blocks': f'Local FP16 VAE ({model_label})', 'step_wire_mb': 0.0, 'accum_wire_mb': 0.0, 'elapsed_s': round(time.perf_counter() - t0, 2), 'transport': transport_label, 'conditioning': enhanced_prompt[:180], 'model_name': model_label})}\n\n"

        out_png = os.path.join(get_cache_dir(), f".aeromesh_sd_{os.getpid()}_{int(time.time()*1000)}.png")
        b64_png = None
        sd_error = None
        try:
            await asyncio.to_thread(_run_sd_cli_sync, sd_bin, sd_model, enhanced_prompt, steps, width, height, out_png)
            if os.path.exists(out_png):
                with open(out_png, "rb") as f:
                    b64_png = base64.b64encode(f.read()).decode("ascii")
                os.remove(out_png)
        except Exception as e:
            sd_error = str(e)[:200]
            logger.warning("sd-cli error: %s", e)

        seed_hex = hashlib.sha256(enhanced_prompt.encode("utf-8")).hexdigest()[:12]
        final_evt = {
            "type": "dit_complete",
            "prompt": prompt,
            "conditioning": enhanced_prompt[:240],
            "mesh_active": mesh_active,
            "mesh_tokens_generated": mesh_tokens_generated,
            "model_name": model_label,
            "steps": steps,
            "width": width,
            "height": height,
            "accum_wire_mb": 0.0,
            "weights_on_wire_mb": 0.0,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "seed": seed_hex,
            "b64_png": b64_png,
            "sd_error": sd_error,
            "transport": transport_label,
        }
        yield f"data: {json.dumps(final_evt)}\n\n"
        yield "data: [DONE]\n\n"

    if stream:
        return StreamingResponse(
            dit_event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    frames = []
    async for chunk in dit_event_stream():
        if chunk.startswith("data: ") and not chunk.startswith("data: [DONE]"):
            frames.append(json.loads(chunk[6:].strip()))
    last = frames[-1] if frames else {}
    return JSONResponse(status_code=200, content={"created": int(time.time()), "data": [{"b64_json": last.get("b64_png")}]})


# ---------------------------------------------------------------------------
# MODEL HUB & INSTALLER ROUTES (LM Studio / Ollama-style Library & HF Hub)
# ---------------------------------------------------------------------------
ALLOWED_DOWNLOAD_HOSTS = frozenset({
    "huggingface.co",
    "www.huggingface.co",
    "hf.co",
    "cdn-lfs.huggingface.co",
    "cdn-lfs-us-1.huggingface.co",
    "cdn-lfs-eu-1.huggingface.co",
    "cas-bridge.xethub.hf.co",
})
ALLOWED_DOWNLOAD_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
MAX_DOWNLOAD_REDIRECTS = 10

CURATED_MODEL_CATALOG = [
    {
        "id": "qwen2.5-1.5b",
        "name": "Qwen 2.5 1.5B Instruct",
        "repo": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "recommended_file": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "params": "1.5B",
        "quant": "Q4_K_M",
        "size_hint": "~1.1 GB",
        "vram_hint": "2 GB VRAM / CPU",
        "category": "Fast & Compact",
        "description": "Ultra-fast starter model for quick testing, laptops, and CPU fallback.",
    },
    {
        "id": "llama-3.2-3b",
        "name": "Llama 3.2 3B Instruct",
        "repo": "bartowski/Llama-3.2-3B-Instruct-GGUF",
        "recommended_file": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "params": "3B",
        "quant": "Q4_K_M",
        "size_hint": "~2.0 GB",
        "vram_hint": "3 GB VRAM",
        "category": "General Chat",
        "description": "Balanced everyday assistant with high token speed on single GPUs and Wi-Fi meshes.",
    },
    {
        "id": "qwen2.5-7b",
        "name": "Qwen 2.5 7B Instruct",
        "repo": "bartowski/Qwen2.5-7B-Instruct-GGUF",
        "recommended_file": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "params": "7B",
        "quant": "Q4_K_M",
        "size_hint": "~4.7 GB",
        "vram_hint": "6 GB VRAM",
        "category": "General & Coding",
        "description": "Strong instruction following and coding quality that fits comfortably in 6-8 GB VRAM.",
    },
    {
        "id": "deepseek-r1-7b",
        "name": "DeepSeek-R1 Distill Qwen 7B",
        "repo": "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        "recommended_file": "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
        "params": "7B",
        "quant": "Q4_K_M",
        "size_hint": "~4.7 GB",
        "vram_hint": "6 GB VRAM",
        "category": "Reasoning",
        "description": "Step-by-step chain-of-thought reasoning with native <think> foldout support.",
    },
    {
        "id": "deepseek-r1-14b",
        "name": "DeepSeek-R1 Distill Qwen 14B",
        "repo": "bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF",
        "recommended_file": "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf",
        "params": "14B",
        "quant": "Q4_K_M",
        "size_hint": "~9.0 GB",
        "vram_hint": "2x 8 GB Cluster",
        "category": "Cluster Flagship",
        "description": "Built for 2-node AeroMESH layer pipelining across two 6-8 GB gaming laptops.",
    },
    {
        "id": "qwen2.5-coder-14b",
        "name": "Qwen 2.5 Coder 14B Instruct",
        "repo": "bartowski/Qwen2.5-Coder-14B-Instruct-GGUF",
        "recommended_file": "Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf",
        "params": "14B",
        "quant": "Q4_K_M",
        "size_hint": "~9.0 GB",
        "vram_hint": "2x 8 GB Cluster",
        "category": "Coding Cluster",
        "description": "High-accuracy local software engineering model designed for distributed VRAM pooling.",
    },
    {
        "id": "qwen2.5-32b",
        "name": "Qwen 2.5 32B Instruct",
        "repo": "bartowski/Qwen2.5-32B-Instruct-GGUF",
        "recommended_file": "Qwen2.5-32B-Instruct-Q4_K_M.gguf",
        "params": "32B",
        "quant": "Q4_K_M",
        "size_hint": "~19.8 GB",
        "vram_hint": "24 GB+ / 3-Node Cluster",
        "category": "Heavyweight Cluster",
        "description": "Frontier-class 32B model for 24 GB+ multi-GPU pools or hybrid GPU + System RAM layer pipelines.",
    },
]

_DOWNLOAD_LOCK = threading.Lock()
_DOWNLOAD_TASKS: dict = {}
_DOWNLOAD_CANCEL: dict = {}


def _format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 ** 3:
        return f"{num_bytes / (1024 ** 3):.2f} GB"
    if num_bytes >= 1024 ** 2:
        return f"{num_bytes / (1024 ** 2):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes} B"


def _extract_quant_tag(filename: str) -> str:
    m = re.search(r'(?i)(I?Q\d_[A-Z0-9_]+|Q\d_0|F16|BF16|F32|FP16)', filename)
    return m.group(1).upper() if m else ("FP16" if filename.lower().endswith(".safetensors") else "GGUF")


def _verify_gguf_magic_file(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"
    except Exception:
        return False


def _validate_hf_download_url(raw_url) -> httpx.URL:
    if isinstance(raw_url, httpx.URL):
        parsed = raw_url
    else:
        text = str(raw_url or "").strip()
        if not text:
            raise ValueError("Download URL is required.")
        try:
            parsed = httpx.URL(text)
        except httpx.InvalidURL as exc:
            raise ValueError("Invalid download URL.") from exc
    if parsed.scheme.lower() != "https":
        raise ValueError("Only HTTPS download URLs are permitted.")
    if parsed.userinfo or parsed.username or parsed.password or b"@" in parsed.netloc:
        raise ValueError("Download URL must not include userinfo.")
    host = (parsed.host or "").lower()
    if not host or (
        host not in ALLOWED_DOWNLOAD_HOSTS
        and not host.endswith(".hf.co")
        and not host.endswith(".huggingface.co")
    ):
        raise ValueError(f"Download host '{host}' is not on the Hugging Face allowlist.")
    if not parsed.path or ".." in parsed.path:
        raise ValueError("Invalid download URL path.")
    return parsed


def _hf_url_origin(url: httpx.URL) -> tuple[str, str, int]:
    scheme = url.scheme.lower()
    host = (url.host or "").lower()
    port = url.port if url.port is not None else (443 if scheme == "https" else 80)
    return (scheme, host, port)


def _sanitize_download_error(exc: BaseException, hf_token: str = "") -> str:
    msg = re.sub(r"(https?://[^\s?#'\")\]]+)\?[^\s'\")\]]*", r"\1?[redacted]", str(exc))
    token = str(hf_token or "").strip()
    if token:
        msg = msg.replace(token, "[redacted]")
    return msg[:240]


def _validate_hf_repo_id(repo_id: str) -> str:
    cleaned = str(repo_id or "").strip().strip("/")
    if not re.match(r'^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$', cleaned):
        raise ValueError("Invalid Hugging Face repository ID (expected 'owner/repo').")
    return cleaned


def _list_model_library() -> dict:
    primary_dir = get_primary_models_dir()
    primary_real = os.path.realpath(primary_dir)
    custom_dirs = load_custom_model_dirs()
    custom_norm = {os.path.realpath(d).lower() for d in custom_dirs if os.path.isdir(d)}

    directories = []
    models = []
    seen_real_files = set()

    for idx, d in enumerate(get_models_dirs()):
        exists = os.path.isdir(d)
        real_d = os.path.realpath(d) if exists else d
        count = 0
        if exists:
            try:
                for entry in os.scandir(d):
                    if not entry.is_file():
                        continue
                    fname = entry.name
                    lower = fname.lower()
                    if lower.endswith(".gguf"):
                        if "_stage" in fname or fname.startswith(".aeromesh_"):
                            continue
                        kind = "llm"
                    elif lower.endswith(".safetensors"):
                        kind = "diffusion"
                    else:
                        continue
                    real_file = os.path.realpath(entry.path)
                    if real_file in seen_real_files:
                        continue
                    seen_real_files.add(real_file)
                    st = entry.stat()
                    count += 1
                    quant = _extract_quant_tag(fname)
                    model_item = {
                        "name": fname,
                        "path": entry.path,
                        "directory": d,
                        "size_bytes": st.st_size,
                        "size_label": _format_bytes(st.st_size),
                        "kind": kind,
                        "quant": quant,
                        "managed": real_file.startswith(primary_real + os.sep),
                        "modified_ts": int(st.st_mtime),
                    }
                    if kind == "llm":
                        try:
                            spec = build_model_spec(
                                fname,
                                size_bytes=st.st_size,
                                quant_hint=quant,
                                file_path=entry.path,
                            )
                            model_item["architecture"] = spec.get("architecture") or ""
                            model_item["context_length"] = int(spec.get("context_length") or 0)
                            model_item["layer_count"] = int(spec.get("layers") or 0)
                            model_item["params_b"] = spec.get("params_b")
                            model_item["vram_est_mb"] = int(spec.get("weights_mb") or 0)
                        except Exception:
                            pass
                    models.append(model_item)
            except OSError:
                pass

        if real_d.lower() == primary_real.lower() and idx == 0:
            dir_kind = "primary"
        elif real_d.lower() in custom_norm:
            dir_kind = "custom"
        else:
            dir_kind = "default"
        directories.append({
            "path": d,
            "kind": dir_kind,
            "exists": exists,
            "model_count": count,
        })

    models.sort(key=lambda m: (0 if m["kind"] == "llm" else 1, m["name"].lower()))
    with _DOWNLOAD_LOCK:
        downloads = list(_DOWNLOAD_TASKS.values())

    disk_free_bytes = 0
    try:
        disk_free_bytes = shutil.disk_usage(primary_dir).free
    except Exception:
        pass

    return {
        "primary_dir": primary_dir,
        "disk_free_bytes": disk_free_bytes,
        "disk_free_label": _format_bytes(disk_free_bytes),
        "directories": directories,
        "models": models,
        "catalog": CURATED_MODEL_CATALOG,
        "downloads": downloads,
        "cluster_hardware": _get_cluster_hardware_payload(),
    }


def _browse_windows_dialog(mode: str) -> Optional[str]:
    if sys.platform != "win32":
        return None
    if mode == "folder":
        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
            "$d.Description = 'Select a folder containing GGUF or Safetensors models'; "
            "$d.UseDescriptionForTitle = $true; "
            "if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.SelectedPath }"
        )
    else:
        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$d = New-Object System.Windows.Forms.OpenFileDialog; "
            "$d.Title = 'Select a GGUF or Safetensors Model File'; "
            "$d.Filter = 'AI Models (*.gguf;*.safetensors)|*.gguf;*.safetensors|All Files (*.*)|*.*'; "
            "if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.FileName }"
        )
    flags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    res = subprocess.run(
        ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
        capture_output=True,
        text=True,
        timeout=120,
        creationflags=flags,
    )
    selected = (res.stdout or "").strip()
    return selected or None


@asynccontextmanager
async def _open_validated_hf_download(
    client: httpx.AsyncClient,
    initial_url,
    hf_token: str = "",
    cancel_check=None,
):
    """Open a streamed GET across validated HTTPS Hugging Face hops only."""
    current_url = _validate_hf_download_url(initial_url)
    token = str(hf_token or "").strip()
    send_auth = bool(token)
    redirects = 0

    while True:
        if cancel_check is not None and cancel_check():
            raise asyncio.CancelledError("Cancelled by user")
        headers = {"User-Agent": "AeroMESH-Studio/0.3"}
        if send_auth and token:
            headers["Authorization"] = f"Bearer {token}"

        stream_cm = client.stream("GET", current_url, headers=headers)
        resp = await stream_cm.__aenter__()
        if resp.status_code in ALLOWED_DOWNLOAD_REDIRECT_STATUSES:
            try:
                locations = resp.headers.get_list("location", split_commas=False)
            finally:
                await stream_cm.__aexit__(None, None, None)

            if redirects >= MAX_DOWNLOAD_REDIRECTS:
                raise ValueError(
                    f"Exceeded maximum of {MAX_DOWNLOAD_REDIRECTS} redirects during model download."
                )
            if len(locations) == 0:
                raise ValueError("Redirect response missing Location header.")
            if len(locations) > 1:
                raise ValueError("Redirect response contained multiple Location headers.")
            loc_raw = locations[0].strip()
            if not loc_raw:
                raise ValueError("Redirect response contained an empty Location header.")
            try:
                joined = current_url.join(loc_raw)
            except httpx.InvalidURL as exc:
                raise ValueError("Redirect Location is not a valid URL.") from exc
            next_url = _validate_hf_download_url(joined)
            if _hf_url_origin(current_url) != _hf_url_origin(next_url):
                send_auth = False
            current_url = next_url
            redirects += 1
            continue

        exc_info = (None, None, None)
        try:
            _validate_hf_download_url(resp.url)
            yield resp
        except BaseException as exc:
            exc_info = (type(exc), exc, exc.__traceback__)
            raise
        finally:
            await stream_cm.__aexit__(*exc_info)
        return


async def _run_model_download_task(download_id: str, url, filename: str, repo: str, hf_token: str = ""):
    primary_dir = get_primary_models_dir()
    dest_path = os.path.join(primary_dir, filename)
    part_path = dest_path + ".part"

    t_start = time.perf_counter()
    try:
        validated_url = _validate_hf_download_url(url)
        if _DOWNLOAD_CANCEL.get(download_id):
            raise asyncio.CancelledError("Cancelled by user")

        async with httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(connect=15.0, read=60.0, write=30.0, pool=15.0),
        ) as client:
            async with _open_validated_hf_download(
                client,
                validated_url,
                hf_token=hf_token,
                cancel_check=lambda: bool(_DOWNLOAD_CANCEL.get(download_id)),
            ) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f"Hugging Face returned HTTP {resp.status_code}")

                total_bytes = int(resp.headers.get("content-length") or 0)
                downloaded = 0
                magic_checked = False
                is_gguf = filename.lower().endswith(".gguf")

                with _DOWNLOAD_LOCK:
                    _DOWNLOAD_TASKS[download_id]["total_bytes"] = total_bytes
                    _DOWNLOAD_TASKS[download_id]["status"] = "downloading"

                with open(part_path, "wb") as out_f:
                    async for chunk in resp.aiter_bytes(chunk_size=1024 * 512):
                        if _DOWNLOAD_CANCEL.get(download_id):
                            raise asyncio.CancelledError("Cancelled by user")
                        if not chunk:
                            continue
                        if not magic_checked and is_gguf:
                            if len(chunk) >= 4 and chunk[:4] != b"GGUF":
                                raise ValueError("Downloaded payload is not a valid GGUF file (missing GGUF magic header).")
                            magic_checked = True
                        out_f.write(chunk)
                        downloaded += len(chunk)
                        elapsed = max(0.05, time.perf_counter() - t_start)
                        speed_mbps = round((downloaded / (1024 * 1024)) / elapsed, 2)
                        pct = round((downloaded / total_bytes) * 100.0, 1) if total_bytes > 0 else 0.0
                        eta = int((total_bytes - downloaded) / (downloaded / elapsed)) if (total_bytes > downloaded > 0) else 0
                        with _DOWNLOAD_LOCK:
                            task = _DOWNLOAD_TASKS[download_id]
                            task["downloaded_bytes"] = downloaded
                            task["percent"] = pct
                            task["speed_mbps"] = speed_mbps
                            task["eta_seconds"] = eta

        if filename.lower().endswith(".gguf") and not _verify_gguf_magic_file(part_path):
            raise ValueError("Downloaded file failed GGUF header verification.")

        os.replace(part_path, dest_path)
        with _DOWNLOAD_LOCK:
            task = _DOWNLOAD_TASKS[download_id]
            task["status"] = "completed"
            task["percent"] = 100.0
            task["downloaded_bytes"] = os.path.getsize(dest_path)
            task["total_bytes"] = task["downloaded_bytes"]
            task["path"] = dest_path
            task["eta_seconds"] = 0
    except asyncio.CancelledError:
        try:
            if os.path.exists(part_path):
                os.remove(part_path)
        except OSError:
            pass
        with _DOWNLOAD_LOCK:
            _DOWNLOAD_TASKS[download_id]["status"] = "cancelled"
            _DOWNLOAD_TASKS[download_id]["error"] = "Cancelled by user"
    except Exception as exc:
        try:
            if os.path.exists(part_path):
                os.remove(part_path)
        except OSError:
            pass
        with _DOWNLOAD_LOCK:
            _DOWNLOAD_TASKS[download_id]["status"] = "error"
            _DOWNLOAD_TASKS[download_id]["error"] = _sanitize_download_error(exc, hf_token)
    finally:
        _DOWNLOAD_CANCEL.pop(download_id, None)


@app.get("/api/models/library", dependencies=[Depends(verify_gateway_access)])
async def get_models_library():
    return JSONResponse(status_code=200, content=_list_model_library())


@app.post("/api/models/paths", dependencies=[Depends(verify_gateway_access)])
async def manage_model_paths(request: Request):
    body = await _read_json_body(request)
    action = str(body.get("action", "add")).strip().lower()
    raw_path = str(body.get("path", "")).strip().strip('"')
    if not raw_path:
        raise HTTPException(status_code=400, detail="Directory path is required.")

    abs_path = os.path.abspath(os.path.expanduser(raw_path))
    dirs = load_custom_model_dirs()
    if action == "add":
        if not os.path.isdir(abs_path):
            raise HTTPException(status_code=400, detail=f"Folder does not exist: {abs_path}")
        if not any(os.path.realpath(d).lower() == os.path.realpath(abs_path).lower() for d in dirs):
            dirs.append(abs_path)
            save_custom_model_dirs(dirs)
    elif action == "remove":
        target_low = os.path.realpath(abs_path).lower() if os.path.exists(abs_path) else abs_path.lower()
        dirs = [d for d in dirs if os.path.realpath(d).lower() != target_low and d.lower() != abs_path.lower()]
        save_custom_model_dirs(dirs)
    else:
        raise HTTPException(status_code=400, detail="Unsupported action (expected 'add' or 'remove').")

    return JSONResponse(status_code=200, content={"status": "ok", "library": _list_model_library()})


@app.post("/api/models/import-path", dependencies=[Depends(verify_gateway_access)])
async def import_model_by_path(request: Request):
    body = await _read_json_body(request)
    raw_path = str(body.get("path", "")).strip().strip('"')
    copy_to_library = bool(body.get("copy_to_library", False))
    if not raw_path:
        raise HTTPException(status_code=400, detail="Model file path is required.")

    abs_path = os.path.abspath(os.path.expanduser(raw_path))
    if os.path.isdir(abs_path):
        # User pasted a directory into the path bar — register it as a custom model folder
        dirs = load_custom_model_dirs()
        if not any(os.path.realpath(d).lower() == os.path.realpath(abs_path).lower() for d in dirs):
            dirs.append(abs_path)
            save_custom_model_dirs(dirs)
        return JSONResponse(status_code=200, content={"status": "ok", "imported_type": "directory", "path": abs_path, "library": _list_model_library()})

    if not os.path.isfile(abs_path):
        raise HTTPException(status_code=404, detail=f"File not found: {abs_path}")

    fname = os.path.basename(abs_path)
    lower = fname.lower()
    if not (lower.endswith(".gguf") or lower.endswith(".safetensors")):
        raise HTTPException(status_code=400, detail="Only .gguf and .safetensors model files are supported.")
    if lower.endswith(".gguf") and not _verify_gguf_magic_file(abs_path):
        raise HTTPException(status_code=400, detail="Selected file is not a valid GGUF model (missing GGUF magic header).")

    if copy_to_library:
        safe_name = _sanitize_model_name(fname)
        dest = os.path.join(get_primary_models_dir(), safe_name)
        part = dest + ".part"
        await asyncio.to_thread(shutil.copy2, abs_path, part)
        os.replace(part, dest)
        final_path = dest
    else:
        parent_dir = os.path.dirname(abs_path)
        dirs = load_custom_model_dirs()
        if not any(os.path.realpath(d).lower() == os.path.realpath(parent_dir).lower() for d in dirs):
            dirs.append(parent_dir)
            save_custom_model_dirs(dirs)
        final_path = abs_path

    return JSONResponse(
        status_code=200,
        content={"status": "ok", "imported_type": "file", "model": fname, "path": final_path, "library": _list_model_library()},
    )


@app.post("/api/models/browse", dependencies=[Depends(verify_gateway_access)])
async def browse_local_model_path(request: Request):
    body = await _read_json_body(request)
    mode = str(body.get("mode", "file")).strip().lower()
    if sys.platform != "win32":
        return JSONResponse(status_code=200, content={"supported": False, "path": None, "message": "Native folder/file picker is available on Windows desktop; type or paste the path directly."})
    selected = await asyncio.to_thread(_browse_windows_dialog, mode)
    return JSONResponse(status_code=200, content={"supported": True, "path": selected})


@app.post("/api/models/upload", dependencies=[Depends(verify_gateway_access)])
async def upload_dropped_model(request: Request):
    raw_name = request.query_params.get("filename") or request.headers.get("x-model-filename") or ""
    try:
        filename = _sanitize_model_name(raw_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    lower = filename.lower()
    if not (lower.endswith(".gguf") or lower.endswith(".safetensors")):
        raise HTTPException(status_code=400, detail="Only .gguf and .safetensors model files can be uploaded.")

    primary_dir = get_primary_models_dir()
    dest = os.path.join(primary_dir, filename)
    part = dest + ".part"
    written = 0
    header_buf = bytearray()
    try:
        with open(part, "wb") as out_f:
            async for chunk in request.stream():
                if not chunk:
                    continue
                if len(header_buf) < 4:
                    header_buf.extend(chunk[: 4 - len(header_buf)])
                    if len(header_buf) == 4 and lower.endswith(".gguf") and bytes(header_buf) != b"GGUF":
                        raise HTTPException(status_code=400, detail="Dropped file is not a valid GGUF model (missing GGUF header).")
                out_f.write(chunk)
                written += len(chunk)
        if written == 0:
            raise HTTPException(status_code=400, detail="Uploaded file was empty.")
        if lower.endswith(".gguf") and bytes(header_buf) != b"GGUF":
            raise HTTPException(status_code=400, detail="Dropped file is not a valid GGUF model (missing GGUF header).")
        os.replace(part, dest)
    except Exception:
        try:
            if os.path.exists(part):
                os.remove(part)
        except OSError:
            pass
        raise

    return JSONResponse(
        status_code=200,
        content={"status": "ok", "model": filename, "size_bytes": written, "path": dest, "library": _list_model_library()},
    )


@app.post("/api/models/delete", dependencies=[Depends(verify_gateway_access)])
async def delete_managed_model(request: Request):
    body = await _read_json_body(request)
    raw_name = str(body.get("name", "")).strip()
    try:
        filename = _sanitize_model_name(raw_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    primary_dir = get_primary_models_dir()
    primary_real = os.path.realpath(primary_dir)
    candidate = os.path.realpath(os.path.join(primary_dir, filename))
    if not candidate.startswith(primary_real + os.sep) or not os.path.isfile(candidate):
        raise HTTPException(
            status_code=404,
            detail="Only model files stored in AeroMESH's managed models directory can be deleted from the UI. To unlink an external folder, remove it from Model Folders.",
        )
    os.remove(candidate)
    return JSONResponse(status_code=200, content={"status": "ok", "deleted": filename, "library": _list_model_library()})


@app.get("/api/models/hf/search", dependencies=[Depends(verify_gateway_access)])
async def search_hf_gguf_models(q: str = "", limit: int = 12):
    query = str(q or "").strip()
    lim = max(1, min(int(limit), 25))
    params = {
        "filter": "gguf",
        "sort": "downloads",
        "direction": "-1",
        "limit": str(lim),
    }
    if query:
        params["search"] = query
    try:
        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.get(
                "https://huggingface.co/api/models",
                params=params,
                headers={"User-Agent": "AeroMESH-Studio/0.3"},
            )
            if resp.status_code != 200:
                raise HTTPException(status_code=502, detail=f"Hugging Face search returned HTTP {resp.status_code}")
            items = resp.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach Hugging Face Hub: {exc}")

    results = []
    for item in items:
        repo_id = item.get("id") or item.get("modelId") or ""
        if not repo_id:
            continue
        results.append({
            "repo": repo_id,
            "author": item.get("author") or repo_id.split("/")[0],
            "downloads": item.get("downloads", 0),
            "likes": item.get("likes", 0),
            "gated": bool(item.get("gated", False)),
            "last_modified": item.get("lastModified", ""),
        })
    return JSONResponse(status_code=200, content={"results": results})


@app.get("/api/models/hf/files", dependencies=[Depends(verify_gateway_access)])
async def list_hf_repo_gguf_files(repo: str):
    try:
        repo_id = _validate_hf_repo_id(repo)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.get(
                f"https://huggingface.co/api/models/{repo_id}/tree/main",
                headers={"User-Agent": "AeroMESH-Studio/0.3"},
            )
            if resp.status_code != 200:
                raise HTTPException(status_code=resp.status_code, detail=f"Hugging Face returned HTTP {resp.status_code} for {repo_id}")
            entries = resp.json()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not inspect repository {repo_id}: {exc}")

    files = []
    for entry in entries:
        path = str(entry.get("path") or "")
        if not path.lower().endswith(".gguf"):
            continue
        size = int(entry.get("size") or (entry.get("lfs") or {}).get("size") or 0)
        fname = os.path.basename(path)
        est_vram_gb = round((size / (1024 ** 3)) * 1.18 + 0.5, 1) if size > 0 else 0.0
        files.append({
            "filename": fname,
            "path": path,
            "size_bytes": size,
            "size_label": _format_bytes(size) if size > 0 else "Unknown",
            "quant": _extract_quant_tag(fname),
            "est_vram_gb": est_vram_gb,
            "download_url": f"https://huggingface.co/{repo_id}/resolve/main/{quote(path, safe='/')}",
            "recommended": "Q4_K_M" in fname.upper(),
        })
    files.sort(key=lambda f: (0 if f["recommended"] else 1, f["size_bytes"]))
    return JSONResponse(status_code=200, content={"repo": repo_id, "files": files})


@app.post("/api/models/download", dependencies=[Depends(verify_gateway_access)])
async def start_model_download(request: Request):
    body = await _read_json_body(request)
    raw_url = str(body.get("url", "")).strip()
    repo = str(body.get("repo", "")).strip()
    raw_filename = str(body.get("filename", "")).strip()
    hf_token = str(body.get("hf_token", "")).strip()

    try:
        if not raw_url and repo and raw_filename:
            repo_id = _validate_hf_repo_id(repo)
            _sanitize_model_name(os.path.basename(raw_filename))
            raw_url = f"https://huggingface.co/{repo_id}/resolve/main/{quote(raw_filename, safe='/')}"
        url = _validate_hf_download_url(raw_url)
        if not raw_filename:
            raw_filename = os.path.basename(url.path)
        filename = _sanitize_model_name(os.path.basename(raw_filename))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if not (filename.lower().endswith(".gguf") or filename.lower().endswith(".safetensors")):
        raise HTTPException(status_code=400, detail="Only .gguf and .safetensors files can be downloaded.")

    download_id = uuid.uuid4().hex[:12]
    task_info = {
        "id": download_id,
        "filename": filename,
        "repo": repo or url.path.strip("/"),
        "status": "starting",
        "downloaded_bytes": 0,
        "total_bytes": 0,
        "percent": 0.0,
        "speed_mbps": 0.0,
        "eta_seconds": 0,
        "error": None,
    }
    with _DOWNLOAD_LOCK:
        _DOWNLOAD_TASKS[download_id] = task_info
        _DOWNLOAD_CANCEL[download_id] = False

    asyncio.create_task(_run_model_download_task(download_id, url, filename, repo, hf_token))
    return JSONResponse(status_code=202, content={"status": "started", "download": task_info})


@app.get("/api/models/downloads", dependencies=[Depends(verify_gateway_access)])
async def list_model_downloads():
    with _DOWNLOAD_LOCK:
        items = list(_DOWNLOAD_TASKS.values())
    return JSONResponse(status_code=200, content={"downloads": items})


@app.post("/api/models/download/cancel", dependencies=[Depends(verify_gateway_access)])
async def cancel_model_download(request: Request):
    body = await _read_json_body(request)
    download_id = str(body.get("id", "")).strip()
    with _DOWNLOAD_LOCK:
        if download_id not in _DOWNLOAD_TASKS:
            raise HTTPException(status_code=404, detail="Download task not found.")
        _DOWNLOAD_CANCEL[download_id] = True
    return JSONResponse(status_code=200, content={"status": "cancelling", "id": download_id})


# ============================================================================
# ONE-CLICK CLUSTER PAIRING & ENCRYPTED SECRET SYNC (aeromesh-pair-v2, SPAKE2)
# ============================================================================
DEFAULT_PAIR_PORT = 50053
PAIR_SESSION_TTL_SECS = pairing_pake.PAIR_SESSION_TTL_SECS
PAIR_MAX_FAILED_ATTEMPTS = pairing_pake.PAIR_MAX_FAILED_ATTEMPTS
PAIR_MAX_LINE_BYTES = 16 * 1024
PAIR_PROTOCOL_V2 = pairing_pake.PAIR_PROTOCOL_V2
PAIR_PROTOCOL_VERSION = pairing_pake.PAIR_PROTOCOL_VERSION


def _is_tailscale_ipv4(ip_str: str) -> bool:
    try:
        ip_obj = ipaddress.ip_address(str(ip_str or "").strip())
        return ip_obj.version == 4 and ip_obj in ipaddress.ip_network("100.64.0.0/10")
    except ValueError:
        return False


def _is_loopback_host(host: str) -> bool:
    clean = str(host or "").strip().lower()
    if clean in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(clean).is_loopback
    except ValueError:
        return False


def _resolve_pair_bind_host(requested: str = "0.0.0.0", ts_ip: Optional[str] = None) -> tuple[str, str]:
    """Resolve bind address and classify transport_scope ('tailscale' | 'lan' | 'loopback')."""
    resolved_ts = str(ts_ip if ts_ip is not None else get_tailscale_ip() or "").strip()
    overlay_only = os.getenv("AEROMESH_PAIRING_BIND_OVERLAY_ONLY", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if overlay_only:
        if not _is_tailscale_ipv4(resolved_ts):
            raise RuntimeError(
                "AEROMESH_PAIRING_BIND_OVERLAY_ONLY is enabled, but no active Tailscale IPv4 interface was found."
            )
        return resolved_ts, "tailscale"

    clean_req = str(requested or "0.0.0.0").strip() or "0.0.0.0"
    if _is_loopback_host(clean_req):
        return clean_req, "loopback"
    if _is_tailscale_ipv4(clean_req) or _is_tailscale_ipv4(resolved_ts):
        return clean_req, "tailscale"
    return clean_req, "lan"


def get_paired_peers_file() -> str:
    return os.path.join(get_data_dir(), "paired_peers.json")


def _secret_fingerprint(secret: str) -> str:
    s = str(secret or "").strip()
    if not s:
        return "UNSET"
    digest = hashlib.sha256(b"aeromesh-cluster-fingerprint-v1:" + s.encode("utf-8")).digest()
    h = digest[:4].hex().upper()
    return f"KEY-{h[:4]}-{h[4:8]}"


def _format_pin_display(pin: str) -> str:
    digits = "".join(ch for ch in str(pin or "") if ch.isdigit())
    if len(digits) == 6:
        return f"{digits[:3]}-{digits[3:]}"
    return digits


def _upsert_env_var(key: str, value: str) -> str:
    clean_key = str(key or "").strip()
    if not clean_key or not re.fullmatch(r"[A-Za-z0-9_]+", clean_key):
        raise ValueError(f"Invalid environment variable name '{key}'")
    if any(c in str(value) for c in ("\n", "\r", "\x00")):
        raise ValueError("Environment variable value cannot contain control characters")

    env_path = os.path.join(get_data_dir(), ".env")
    os.makedirs(os.path.dirname(env_path), exist_ok=True)

    lines = []
    if os.path.isfile(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()

    prefix = f"{clean_key}="
    replaced = False
    new_lines = []
    for line in lines:
        if line.lstrip().startswith(prefix):
            new_lines.append(f"{clean_key}={value}")
            replaced = True
        else:
            new_lines.append(line)
    if not replaced:
        new_lines.append(f"{clean_key}={value}")

    tmp_path = env_path + ".tmp"
    content = "\n".join(new_lines) + "\n"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(content)
    if os.name != "nt":
        try:
            os.chmod(tmp_path, 0o600)
        except Exception:
            pass
    os.replace(tmp_path, env_path)
    os.environ[clean_key] = value
    return env_path


def _ensure_worker_secret() -> str:
    cur = os.environ.get("AEROMESH_WORKER_SECRET", "").strip()
    if cur:
        return cur
    fresh = secrets.token_hex(32)
    _upsert_env_var("AEROMESH_WORKER_SECRET", fresh)
    return fresh


def _parse_pair_join_target(invite_code: str, host_raw: str, pin_raw: str):
    host_part = str(host_raw or "").strip()
    pin_part = str(pin_raw or "").strip()
    inv = str(invite_code or "").strip()
    if inv:
        if inv.upper().startswith("AERO-"):
            inv = inv[5:]
        if "-" not in inv:
            raise ValueError("Invalid invite code format (expected AERO-<ip>:50053-<6-digit-pin>).")
        h, p = inv.rsplit("-", 1)
        host_part = h.strip()
        pin_part = p.strip()

    pin_digits = "".join(ch for ch in pin_part if ch.isdigit())
    if len(pin_digits) != 6:
        raise ValueError("Pairing code must be exactly 6 digits (e.g. 482-915).")

    cleaned = re.sub(r"^https?://", "", host_part).rstrip("/")
    if not cleaned or "/" in cleaned or " " in cleaned:
        raise ValueError("Enter a valid peer IP address or hostname.")

    if cleaned.startswith("["):
        close_idx = cleaned.find("]")
        if close_idx <= 1:
            raise ValueError("Invalid bracketed IPv6 pairing host.")
        host = cleaned[1:close_idx].strip()
        rest = cleaned[close_idx + 1:].strip()
        if rest:
            if not rest.startswith(":"):
                raise ValueError("Invalid pairing host syntax after IPv6 brackets.")
            try:
                port = int(rest[1:])
            except ValueError:
                raise ValueError("Invalid pairing port number.")
        else:
            port = DEFAULT_PAIR_PORT
    elif ":" in cleaned and cleaned.count(":") == 1:
        h_only, p_str = cleaned.rsplit(":", 1)
        try:
            port = int(p_str)
        except ValueError:
            raise ValueError("Invalid pairing port number.")
        host = h_only.strip()
    else:
        host = cleaned
        port = DEFAULT_PAIR_PORT

    if port < 1024 or port > 65535:
        raise ValueError("Pairing port must be between 1024 and 65535.")

    try:
        ip_obj = ipaddress.ip_address(host)
        if ip_obj.is_link_local or ip_obj.is_unspecified or ip_obj.is_multicast:
            raise ValueError("Link-local, unspecified, or multicast addresses are not permitted for pairing.")
    except ValueError as exc:
        if "not permitted" in str(exc):
            raise
        if len(host) > 253 or not re.fullmatch(r"[A-Za-z0-9.-]+", host):
            raise ValueError("Invalid peer hostname.")

    return host, port, pin_digits


def load_paired_peers() -> list:
    path = get_paired_peers_file()
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_paired_peers(peers: list) -> None:
    path = get_paired_peers_file()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(peers, f, indent=2)


def upsert_paired_peer(peer: dict) -> list:
    peers = load_paired_peers()
    ep = peer.get("worker_endpoint", "")
    pid = peer.get("id", "")
    replaced = False
    for idx, cur in enumerate(peers):
        if cur.get("id") == pid or (ep and cur.get("worker_endpoint") == ep):
            peers[idx] = peer
            replaced = True
            break
    if not replaced:
        peers.insert(0, peer)
    save_paired_peers(peers)
    return peers


def remove_paired_peer(id_or_endpoint: str) -> list:
    target = str(id_or_endpoint or "").strip()
    peers = [p for p in load_paired_peers() if p.get("id") != target and p.get("worker_endpoint") != target]
    save_paired_peers(peers)
    return peers


def _local_node_name() -> str:
    return (os.environ.get("COMPUTERNAME") or os.environ.get("HOSTNAME") or socket.gethostname() or "AeroMesh-Node").strip()


def _local_llm_models() -> list:
    models = []
    seen = set()
    for d in get_models_dirs():
        if os.path.isdir(d):
            for fname in sorted(os.listdir(d)):
                if fname.lower().endswith(".gguf") and not _is_slice_file(fname) and not is_slice_filename(fname):
                    if fname not in seen:
                        seen.add(fname)
                        models.append(fname)
    return models


PAIR_MAX_HOST_MODELS = 100


def _opaque_pair_host_id(session_id: str) -> str:
    digest = hashlib.sha256(f"aeromesh-pair-host|{session_id}".encode("utf-8")).hexdigest()[:16]
    return f"host-{digest}"


def _bound_pair_str(val: object, max_chars: int, default: str = "") -> str:
    s = str(val or "").strip()
    return s[:max_chars] if s else default


def _sanitize_model_basenames(raw_models) -> list[str]:
    if not isinstance(raw_models, list):
        return []
    out = []
    seen = set()
    for item in raw_models:
        if not isinstance(item, str):
            continue
        base = os.path.basename(item.strip())
        if not base or "/" in base or "\\" in base or ".." in base or any(ord(c) < 32 for c in base):
            continue
        bounded = base[:255]
        if bounded not in seen:
            seen.add(bounded)
            out.append(bounded)
        if len(out) >= PAIR_MAX_HOST_MODELS:
            break
    return out


def _capture_host_metadata_snapshot() -> dict:
    wifi_ip = get_local_wifi_ip()
    ts_ip = get_tailscale_ip()
    return {
        "node_name": _bound_pair_str(_local_node_name(), 80, "AeroMesh-Host"),
        "gpu": _bound_pair_str(get_gpu_summary(), 120, "GPU / CPU"),
        "wifi_ip": _bound_pair_str(wifi_ip, 64, "127.0.0.1"),
        "tailscale_ip": _bound_pair_str(ts_ip, 64, "Not Connected"),
        "worker_endpoint": _bound_pair_str(_preferred_worker_endpoint(wifi_ip, ts_ip), 128, "127.0.0.1:50052"),
        "models": _sanitize_model_basenames(_local_llm_models()),
    }


def _pair_finish_line_bytes(envelope: dict) -> bytes:
    return (json.dumps(envelope, ensure_ascii=False) + "\n").encode("utf-8")


def _fit_models_to_budget(models: list[str], measure_line) -> int:
    lo, hi = 0, len(models)
    best = -1
    while lo <= hi:
        mid = (lo + hi) // 2
        if measure_line(mid) <= PAIR_MAX_LINE_BYTES:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def _budget_sealed_finish_plaintext(
    session_id: str,
    secret: str,
    fp: str,
    key_epoch: int,
    host_id: str,
    host_metadata: dict,
    *,
    max_line_bytes: int = PAIR_MAX_LINE_BYTES,
) -> bytes:
    """Serialize PAIR_FINISH plaintext with whole model names trimmed to fit the 16 KiB frame cap."""
    models = _sanitize_model_basenames(host_metadata.get("models"))
    base_meta = {
        "node_name": _bound_pair_str(host_metadata.get("node_name"), 80, "AeroMesh-Host"),
        "gpu": _bound_pair_str(host_metadata.get("gpu"), 120, "GPU / CPU"),
        "wifi_ip": _bound_pair_str(host_metadata.get("wifi_ip"), 64, "127.0.0.1"),
        "tailscale_ip": _bound_pair_str(host_metadata.get("tailscale_ip"), 64, "Not Connected"),
        "worker_endpoint": _bound_pair_str(host_metadata.get("worker_endpoint"), 128, "127.0.0.1:50052"),
    }

    def _build_pt(model_count: int) -> tuple[bytes, int]:
        meta = dict(base_meta)
        meta["models"] = models[:model_count]
        pt = json.dumps(
            {
                "worker_secret": secret,
                "cluster_fingerprint": fp,
                "key_epoch": key_epoch,
                "host_id": host_id,
                "host_metadata": meta,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        probe_env = {
            "ok": True,
            "op": "PAIR_FINISH",
            "protocol": PAIR_PROTOCOL_V2,
            "version": PAIR_PROTOCOL_VERSION,
            "session_id": session_id,
            "confirm_host": "0" * 64,
            "nonce": "0" * 24,
            "ciphertext": "0" * ((len(pt) + 16) * 2),
        }
        return pt, len(_pair_finish_line_bytes(probe_env))

    lo, hi = 0, len(models)
    best_pt: Optional[bytes] = None
    while lo <= hi:
        mid = (lo + hi) // 2
        pt, line_len = _build_pt(mid)
        if line_len <= max_line_bytes:
            best_pt = pt
            lo = mid + 1
        else:
            hi = mid - 1

    if best_pt is None:
        raise ValueError("Sealed PAIR_FINISH payload exceeds 16 KiB limit.")
    return best_pt


def _validate_worker_endpoint(raw_ep: str, fallback_host: str) -> str:
    ep = str(raw_ep or "").strip()
    if not ep or ep.startswith("127.0.0.1"):
        return f"{fallback_host}:50052"
    if len(ep) > 128 or any(c.isspace() or ord(c) < 32 for c in ep):
        raise ValueError("Invalid authenticated worker_endpoint.")
    if ":" not in ep:
        raise ValueError("Authenticated worker_endpoint missing port.")
    host_part, port_part = ep.rsplit(":", 1)
    try:
        port_num = int(port_part)
    except ValueError as exc:
        raise ValueError("Invalid port in authenticated worker_endpoint.") from exc
    if not host_part or not (1 <= port_num <= 65535):
        raise ValueError("Invalid host or port in authenticated worker_endpoint.")
    return ep


def _extract_authenticated_host_metadata(payload: dict, connected_host: str) -> dict:
    raw_meta = payload.get("host_metadata")
    if raw_meta is None:
        return {
            "node_name": "AeroMesh-Host",
            "gpu": "GPU / CPU",
            "wifi_ip": _bound_pair_str(connected_host, 64, connected_host),
            "tailscale_ip": "Not Connected",
            "worker_endpoint": f"{connected_host}:50052",
            "models": [],
        }
    if not isinstance(raw_meta, dict):
        raise ValueError("Authenticated host_metadata must be a JSON object.")

    for key in ("node_name", "gpu", "wifi_ip", "tailscale_ip", "worker_endpoint"):
        val = raw_meta.get(key)
        if val is not None and not isinstance(val, str):
            raise ValueError(f"Authenticated host_metadata.{key} must be a string.")

    raw_models = raw_meta.get("models")
    models_out: list[str] = []
    if raw_models is not None:
        if not isinstance(raw_models, list):
            raise ValueError("Authenticated host_metadata.models must be an array.")
        seen = set()
        for item in raw_models:
            if not isinstance(item, str):
                raise ValueError("Authenticated host_metadata.models entries must be strings.")
            name = item.strip()
            if (
                not name
                or len(name) > 255
                or "/" in name
                or "\\" in name
                or ".." in name
                or any(ord(c) < 32 for c in name)
            ):
                raise ValueError("Authenticated host_metadata.models contains invalid model name.")
            if name not in seen:
                seen.add(name)
                models_out.append(name)
            if len(models_out) >= PAIR_MAX_HOST_MODELS:
                break

    wifi_raw = (raw_meta.get("wifi_ip") or "").strip()
    wifi_ip = _bound_pair_str(
        connected_host if not wifi_raw or wifi_raw == "127.0.0.1" else wifi_raw,
        64,
        connected_host,
    )
    ts_ip = _bound_pair_str(raw_meta.get("tailscale_ip"), 64, "Not Connected")
    worker_ep = _validate_worker_endpoint(raw_meta.get("worker_endpoint") or "", connected_host)

    return {
        "node_name": _bound_pair_str(raw_meta.get("node_name"), 80, "AeroMesh-Host"),
        "gpu": _bound_pair_str(raw_meta.get("gpu"), 120, "GPU / CPU"),
        "wifi_ip": wifi_ip,
        "tailscale_ip": ts_ip,
        "worker_endpoint": worker_ep,
        "models": models_out,
    }


def _preferred_worker_endpoint(wifi_ip: str, ts_ip: str) -> str:
    if ts_ip and ts_ip not in ("Not Connected", "Local") and "." in ts_ip:
        return f"{ts_ip}:50052"
    return f"{wifi_ip}:50052"


async def _pair_read_json_line(reader: asyncio.StreamReader) -> dict:
    raw = await asyncio.wait_for(reader.readline(), timeout=8.0)
    if not raw:
        raise ValueError("Peer closed connection.")
    if len(raw) > PAIR_MAX_LINE_BYTES:
        raise ValueError("Peer message exceeded maximum allowed length.")
    obj = json.loads(raw.decode("utf-8").strip())
    if not isinstance(obj, dict):
        raise ValueError("Malformed JSON from peer.")
    return obj


async def _pair_write_json_line(writer: asyncio.StreamWriter, payload: dict) -> None:
    raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    writer.write(raw)
    await asyncio.wait_for(writer.drain(), timeout=8.0)


class _PairInviteSession:
    def __init__(
        self,
        *,
        pin: str,
        port: int,
        bind_host: str,
        transport_scope: str,
        deadline: float,
        captured_secret: str,
        captured_key_epoch: int,
        attempt_lock: Optional[asyncio.Lock] = None,
        closed_event: Optional[asyncio.Event] = None,
        host_metadata: Optional[dict] = None,
    ):
        self.pin = pin
        self.port = port
        self.bind_host = bind_host
        self.transport_scope = transport_scope
        self.deadline = deadline
        self.captured_secret = captured_secret
        self.captured_key_epoch = captured_key_epoch
        self.host_metadata = dict(host_metadata) if host_metadata is not None else None
        self.failed_attempts: int = 0
        self.paired_count: int = 0
        self.active: bool = True
        self.pin_exhausted: bool = False
        self.revoked: bool = False
        self.finish_owner: Optional[object] = None
        self.server: Optional[asyncio.AbstractServer] = None
        self.expiry_task: Optional[asyncio.Task] = None
        self.pending_writers: set = set()
        self.post_init_writers: set = set()
        self.closed_event: Optional[asyncio.Event] = closed_event
        self.attempt_lock: Optional[asyncio.Lock] = attempt_lock


class ClusterPairingManager:
    def __init__(self, clock=None, peer_upsert=None):
        self._session: Optional[_PairInviteSession] = None
        self._clock = clock if clock is not None else time.monotonic
        self._peer_upsert = peer_upsert if peer_upsert is not None else upsert_paired_peer
        self._last_bind_host: str = "0.0.0.0"
        self._last_transport_scope: str = "lan"
        self._last_failed_attempts: int = 0
        self._last_pin_exhausted: bool = False

    def _get_control_lock(self) -> asyncio.Lock:
        return _get_rotation_lock()

    def _authorize_invite_sync(self, invite: _PairInviteSession) -> Optional[str]:
        if self._session is not invite:
            if invite.pin_exhausted or invite.failed_attempts >= PAIR_MAX_FAILED_ATTEMPTS:
                # Only surface pin_exhausted when not replaced by another invite
                if self._session is None:
                    return "pin_exhausted"
            return "unavailable"
        if invite.pin_exhausted or invite.failed_attempts >= PAIR_MAX_FAILED_ATTEMPTS:
            return "pin_exhausted"
        now = self._clock()
        if (
            invite.revoked
            or not invite.active
            or invite.paired_count > 0
            or now >= invite.deadline
            or _CLUSTER_KEY_EPOCH != invite.captured_key_epoch
        ):
            return "unavailable"
        return None

    def _invalidate_invite(
        self,
        expected: Optional[_PairInviteSession] = None,
        *,
        pin_exhausted: bool = False,
    ) -> Optional[_PairInviteSession]:
        inv = expected if expected is not None else self._session
        if inv is None:
            return None
        inv.revoked = True
        inv.active = False
        inv.pin = ""
        if pin_exhausted:
            inv.pin_exhausted = True

        if self._session is inv:
            self._session = None
            self._last_bind_host = inv.bind_host
            self._last_transport_scope = inv.transport_scope
            self._last_failed_attempts = inv.failed_attempts
            self._last_pin_exhausted = inv.pin_exhausted

        if inv.closed_event is not None:
            inv.closed_event.set()
        lockout_frame = None
        if pin_exhausted and inv.post_init_writers:
            lockout_frame = (
                json.dumps(
                    {
                        "ok": False,
                        "protocol": PAIR_PROTOCOL_V2,
                        "version": PAIR_PROTOCOL_VERSION,
                        "error": "pin_exhausted",
                        "attempts_remaining": 0,
                        "detail": "Too many invalid pairing attempts. Pairing session locked and closed.",
                    }
                )
                + "\n"
            ).encode("utf-8")
        for w in list(inv.pending_writers):
            try:
                if not w.is_closing():
                    if lockout_frame is not None and w in inv.post_init_writers:
                        w.write(lockout_frame)
                    w.close()
            except Exception:
                pass
        inv.pending_writers.clear()
        inv.post_init_writers.clear()

        try:
            cur_task = asyncio.current_task()
        except RuntimeError:
            cur_task = None
        if inv.expiry_task is not None and not inv.expiry_task.done() and inv.expiry_task is not cur_task:
            inv.expiry_task.cancel()

        if inv.server is not None:
            try:
                inv.server.close()
            except Exception:
                pass
        return inv

    @staticmethod
    async def _close_invite_resources(inv: Optional[_PairInviteSession]) -> None:
        if inv is None:
            return
        if inv.server is not None:
            try:
                await inv.server.wait_closed()
            except Exception:
                pass

    def is_active(self) -> bool:
        inv = self._session
        if inv is None:
            return False
        if self._authorize_invite_sync(inv) is not None:
            self._invalidate_invite(inv)
            return False
        return True

    @property
    def active(self) -> bool:
        return self.is_active()

    @property
    def pin(self) -> str:
        return self._session.pin if self.is_active() and self._session is not None else ""

    @property
    def port(self) -> int:
        return self._session.port if self._session is not None else DEFAULT_PAIR_PORT

    @property
    def bind_host(self) -> str:
        return self._session.bind_host if self._session is not None else self._last_bind_host

    @property
    def transport_scope(self) -> str:
        return self._session.transport_scope if self._session is not None else self._last_transport_scope

    @property
    def failed_attempts(self) -> int:
        return self._session.failed_attempts if self._session is not None else self._last_failed_attempts

    @property
    def paired_count(self) -> int:
        return self._session.paired_count if self._session is not None else 0

    @property
    def pin_exhausted(self) -> bool:
        return self._session.pin_exhausted if self._session is not None else self._last_pin_exhausted

    async def _stop_locked(self, expected: Optional[_PairInviteSession] = None) -> None:
        inv = self._invalidate_invite(expected)
        await self._close_invite_resources(inv)

    async def stop(self) -> None:
        async with self._get_control_lock():
            await self._stop_locked()

    async def start(
        self,
        bind_host: Optional[str] = None,
        preferred_port: int = DEFAULT_PAIR_PORT,
    ) -> dict:
        async with self._get_control_lock():
            await self._stop_locked()
            captured_secret = _ensure_worker_secret()
            captured_epoch = _CLUSTER_KEY_EPOCH
            self._last_failed_attempts = 0
            self._last_pin_exhausted = False

            host_metadata = await asyncio.to_thread(_capture_host_metadata_snapshot)
            requested_bind = bind_host if bind_host is not None else "0.0.0.0"
            resolved_bind, scope = _resolve_pair_bind_host(requested_bind, host_metadata["tailscale_ip"])

            pin_val = f"{secrets.randbelow(1_000_000):06d}"
            deadline = self._clock() + PAIR_SESSION_TTL_SECS
            invite = _PairInviteSession(
                pin=pin_val,
                port=preferred_port,
                bind_host=resolved_bind,
                transport_scope=scope,
                deadline=deadline,
                captured_secret=captured_secret,
                captured_key_epoch=captured_epoch,
                attempt_lock=asyncio.Lock(),
                closed_event=asyncio.Event(),
                host_metadata=host_metadata,
            )

            server = None
            bound_port = preferred_port
            for p in range(preferred_port, preferred_port + 6):
                try:
                    server = await asyncio.start_server(
                        lambda rd, wr, _inv=invite: self._handle_client(rd, wr, invite=_inv),
                        resolved_bind,
                        p,
                        start_serving=False,
                    )
                    bound_port = p
                    break
                except OSError:
                    continue
            if server is None:
                raise RuntimeError(f"Could not bind pairing port {preferred_port} on {resolved_bind}.")

            invite.port = bound_port
            invite.server = server
            self._last_bind_host = resolved_bind
            self._last_transport_scope = scope
            self._session = invite

            async def _auto_expire(_inv: _PairInviteSession):
                try:
                    delay = max(0.0, _inv.deadline - self._clock())
                    await asyncio.sleep(delay)
                    async with self._get_control_lock():
                        await self._stop_locked(expected=_inv)
                except asyncio.CancelledError:
                    pass

            invite.expiry_task = asyncio.create_task(_auto_expire(invite))
            await server.start_serving()
            return self.status_payload()

    def _record_failed_attempt(self, invite: _PairInviteSession):
        if self._authorize_invite_sync(invite) is not None:
            return False, 0, False
        invite.failed_attempts += 1
        if invite.failed_attempts >= PAIR_MAX_FAILED_ATTEMPTS:
            self._invalidate_invite(invite, pin_exhausted=True)
            return True, 0, True
        rem = max(0, PAIR_MAX_FAILED_ATTEMPTS - invite.failed_attempts)
        return True, rem, False

    def _commit_finish_sync(
        self,
        invite: _PairInviteSession,
        writer,
        raw_bytes: bytes,
        peer_record: dict,
        conn_token: object,
    ):
        err = self._authorize_invite_sync(invite)
        if err is not None:
            if err == "unavailable" and self._session is invite:
                self._invalidate_invite(invite)
            return err, None
        if invite.finish_owner is not None and invite.finish_owner is not conn_token:
            return "unavailable", None
        try:
            if writer.is_closing():
                self._invalidate_invite(invite)
                return "write_failed", "Peer writer closed before PAIR_FINISH write."
        except Exception as exc:
            self._invalidate_invite(invite)
            return "write_failed", str(exc)

        invite.finish_owner = conn_token
        try:
            writer.write(raw_bytes)
        except Exception as exc:
            self._invalidate_invite(invite)
            logger.warning(
                "PAIR_FINISH local write failed (%s); invite retired without peer upsert.",
                type(exc).__name__,
            )
            return "write_failed", str(exc)

        invite.pending_writers.discard(writer)
        invite.paired_count += 1
        self._invalidate_invite(invite)

        try:
            self._peer_upsert(peer_record)
        except Exception as exc:
            logger.warning(
                "PAIR_FINISH accepted by writer, but paired_peers persistence failed (%s): %s",
                type(exc).__name__,
                exc,
            )
            return "committed_persist_error", str(exc)
        return "committed", None

    async def _commit_and_drain(
        self,
        invite: _PairInviteSession,
        writer,
        finish_payload: dict,
        peer_record: dict,
    ):
        raw = _pair_finish_line_bytes(finish_payload)
        if len(raw) > PAIR_MAX_LINE_BYTES:
            self._invalidate_invite(invite)
            return "write_failed", "PAIR_FINISH frame exceeded 16 KiB limit."
        outcome, detail = self._commit_finish_sync(invite, writer, raw, peer_record, object())
        if outcome in ("committed", "committed_persist_error"):
            try:
                remaining = max(0.05, min(8.0, invite.deadline - self._clock()))
                await asyncio.wait_for(writer.drain(), timeout=remaining)
            except Exception:
                pass
            if invite.server is not None:
                asyncio.create_task(self._close_invite_resources(invite))
        return outcome, detail

    async def _read_line_until_revoked(
        self,
        reader: asyncio.StreamReader,
        invite: _PairInviteSession,
    ) -> Optional[dict]:
        rem = min(20.0, invite.deadline - self._clock())
        if rem <= 0 or invite.revoked or self._session is not invite:
            return None
        if invite.closed_event is None:
            invite.closed_event = asyncio.Event()
        if invite.closed_event.is_set():
            return None

        read_task = asyncio.create_task(_pair_read_json_line(reader))
        wait_close_task = asyncio.create_task(invite.closed_event.wait())
        try:
            done, pending = await asyncio.wait(
                {read_task, wait_close_task},
                timeout=rem,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            if read_task in done:
                return read_task.result()
            return None
        except (asyncio.IncompleteReadError, ValueError, asyncio.TimeoutError, Exception):
            return None

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        invite: Optional[_PairInviteSession] = None,
    ) -> None:
        inv = invite if invite is not None else self._session
        if inv is None:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
            return

        inv.pending_writers.add(writer)
        peer_info = writer.get_extra_info("peername")
        peer_ip = peer_info[0] if isinstance(peer_info, tuple) and peer_info else "127.0.0.1"
        pake_session: Optional[pairing_pake.Spake2HostSession] = None
        if inv.attempt_lock is None:
            inv.attempt_lock = asyncio.Lock()
        try:
            if self._authorize_invite_sync(inv) is not None:
                err_code = "pin_exhausted" if inv.pin_exhausted else "pairing_session_unavailable"
                await _pair_write_json_line(
                    writer,
                    {
                        "ok": False,
                        "protocol": PAIR_PROTOCOL_V2,
                        "version": PAIR_PROTOCOL_VERSION,
                        "error": err_code,
                        "detail": "Pairing session expired, exhausted, or already consumed.",
                    },
                )
                return

            host_metadata = inv.host_metadata
            if host_metadata is None:
                host_metadata = await asyncio.to_thread(_capture_host_metadata_snapshot)
            secret = inv.captured_secret
            key_epoch = inv.captured_key_epoch
            fp = _secret_fingerprint(secret)

            async with inv.attempt_lock:
                auth_err = self._authorize_invite_sync(inv)
                if auth_err is not None:
                    err_code = "pin_exhausted" if auth_err == "pin_exhausted" else "pairing_session_unavailable"
                    await _pair_write_json_line(
                        writer,
                        {
                            "ok": False,
                            "protocol": PAIR_PROTOCOL_V2,
                            "version": PAIR_PROTOCOL_VERSION,
                            "error": err_code,
                            "detail": "Pairing session expired, exhausted, or already consumed.",
                        },
                    )
                    return
                session_id = secrets.token_hex(16)
                host_id = _opaque_pair_host_id(session_id)
                pin_snapshot = inv.pin
                expires_in_secs = max(0, int(inv.deadline - self._clock()))
                pake_session = await asyncio.to_thread(
                    pairing_pake.Spake2HostSession,
                    host_id,
                    session_id,
                    pin_snapshot,
                )

            await _pair_write_json_line(
                writer,
                {
                    "ok": True,
                    "op": "PAIR_INIT",
                    "protocol": PAIR_PROTOCOL_V2,
                    "version": PAIR_PROTOCOL_VERSION,
                    "session_id": session_id,
                    "host_id": host_id,
                    "pB": pake_session.public_message_bytes().hex(),
                    "transport_scope": inv.transport_scope,
                    "expires_in": expires_in_secs,
                },
            )
            inv.post_init_writers.add(writer)

            msg = await self._read_line_until_revoked(reader, inv)
            inv.pending_writers.discard(writer)
            inv.post_init_writers.discard(writer)
            if not isinstance(msg, dict):
                return

            op = str(msg.get("op", ""))
            if op == "probe":
                await _pair_write_json_line(
                    writer,
                    {
                        "ok": True,
                        "protocol": PAIR_PROTOCOL_V2,
                        "version": PAIR_PROTOCOL_VERSION,
                        "pair_port": inv.port,
                        "expires_in": max(0, int(inv.deadline - self._clock())),
                        "transport_scope": inv.transport_scope,
                    },
                )
                return

            msg_proto = str(msg.get("protocol", ""))
            try:
                msg_ver = int(msg.get("version") or 0)
            except (TypeError, ValueError):
                msg_ver = 0
            if msg_proto != PAIR_PROTOCOL_V2 or msg_ver != PAIR_PROTOCOL_VERSION or op != "PAIR_AUTH":
                await _pair_write_json_line(
                    writer,
                    {
                        "ok": False,
                        "protocol": PAIR_PROTOCOL_V2,
                        "version": PAIR_PROTOCOL_VERSION,
                        "error": "unsupported_pairing_protocol",
                        "min_version": PAIR_PROTOCOL_VERSION,
                        "detail": "Peer sent an unsupported or legacy pairing frame; aeromesh-pair-v2 is required.",
                    },
                )
                return

            if str(msg.get("session_id", "")) != session_id:
                await _pair_write_json_line(
                    writer,
                    {
                        "ok": False,
                        "protocol": PAIR_PROTOCOL_V2,
                        "version": PAIR_PROTOCOL_VERSION,
                        "error": "session_mismatch",
                        "detail": "Pairing session ID mismatch.",
                    },
                )
                return

            joiner_id = str(msg.get("joiner_id") or msg.get("node_name") or "Remote-Node")[:80]
            try:
                pa_bytes = bytes.fromhex(str(msg.get("pA", "")))
                confirm_joiner = bytes.fromhex(str(msg.get("confirm_joiner", "")))
            except ValueError:
                pa_bytes = b""
                confirm_joiner = b""

            secret_payload = _budget_sealed_finish_plaintext(
                session_id,
                secret,
                fp,
                key_epoch,
                host_id,
                host_metadata,
            )

            async with inv.attempt_lock:
                auth_err = self._authorize_invite_sync(inv)
                if auth_err is not None:
                    err_code = "pin_exhausted" if auth_err == "pin_exhausted" else "pairing_session_unavailable"
                    await _pair_write_json_line(
                        writer,
                        {
                            "ok": False,
                            "protocol": PAIR_PROTOCOL_V2,
                            "version": PAIR_PROTOCOL_VERSION,
                            "error": err_code,
                            "detail": "Pairing session locked, expired, or already completed.",
                        },
                    )
                    return

                try:
                    confirm_host, nonce, ciphertext = pake_session.finish_and_seal(
                        joiner_id, pa_bytes, confirm_joiner, secret_payload
                    )
                except pairing_pake.PakeError as exc:
                    counted, rem, exhausted = self._record_failed_attempt(inv)
                    if not counted:
                        await _pair_write_json_line(
                            writer,
                            {
                                "ok": False,
                                "protocol": PAIR_PROTOCOL_V2,
                                "version": PAIR_PROTOCOL_VERSION,
                                "error": "pairing_session_unavailable",
                                "detail": "Pairing session locked, expired, or already completed.",
                            },
                        )
                    elif exhausted:
                        await _pair_write_json_line(
                            writer,
                            {
                                "ok": False,
                                "protocol": PAIR_PROTOCOL_V2,
                                "version": PAIR_PROTOCOL_VERSION,
                                "error": "pin_exhausted",
                                "attempts_remaining": 0,
                                "detail": "Too many invalid pairing attempts. Pairing session locked and closed.",
                            },
                        )
                        if inv.server is not None:
                            asyncio.create_task(self._close_invite_resources(inv))
                    else:
                        err_out = "invalid_point" if exc.code == "invalid_point" else "invalid_pin"
                        await _pair_write_json_line(
                            writer,
                            {
                                "ok": False,
                                "protocol": PAIR_PROTOCOL_V2,
                                "version": PAIR_PROTOCOL_VERSION,
                                "error": err_out,
                                "attempts_remaining": rem,
                                "detail": f"Invalid pairing credentials ({rem} attempts remaining).",
                            },
                        )
                    return

            peer_wifi = str(msg.get("wifi_ip", "")).strip()
            if not peer_wifi or peer_wifi == "127.0.0.1":
                peer_wifi = peer_ip
            peer_ts = str(msg.get("tailscale_ip", "Not Connected")).strip()
            peer_ep = str(msg.get("worker_endpoint", "")).strip()
            if not peer_ep or peer_ep.startswith("127.0.0.1"):
                peer_ep = _preferred_worker_endpoint(peer_wifi, peer_ts)
            peer_models = [str(m) for m in (msg.get("models") or []) if isinstance(m, str)][:100]
            ts_now = int(time.time())
            prepared_peer = {
                "id": hashlib.sha256(peer_ep.encode("utf-8")).digest()[:6].hex(),
                "node_name": str(msg.get("node_name") or joiner_id)[:80],
                "gpu": str(msg.get("gpu", "GPU / CPU"))[:120],
                "wifi_ip": peer_wifi,
                "tailscale_ip": peer_ts,
                "worker_endpoint": peer_ep,
                "models": peer_models,
                "cluster_fingerprint": fp,
                "paired_at": ts_now,
                "last_seen_at": ts_now,
            }
            finish_payload = {
                "ok": True,
                "op": "PAIR_FINISH",
                "protocol": PAIR_PROTOCOL_V2,
                "version": PAIR_PROTOCOL_VERSION,
                "session_id": session_id,
                "confirm_host": confirm_host.hex(),
                "nonce": nonce.hex(),
                "ciphertext": ciphertext.hex(),
            }
            if len(_pair_finish_line_bytes(finish_payload)) > PAIR_MAX_LINE_BYTES:
                self._invalidate_invite(inv)
                return

            outcome, _ = await self._commit_and_drain(inv, writer, finish_payload, prepared_peer)
            if outcome in ("unavailable", "pin_exhausted"):
                err_code = "pin_exhausted" if outcome == "pin_exhausted" else "pairing_session_unavailable"
                await _pair_write_json_line(
                    writer,
                    {
                        "ok": False,
                        "protocol": PAIR_PROTOCOL_V2,
                        "version": PAIR_PROTOCOL_VERSION,
                        "error": err_code,
                        "detail": "Pairing session locked, expired, or already completed.",
                    },
                )
        except Exception:
            pass
        finally:
            inv.pending_writers.discard(writer)
            inv.post_init_writers.discard(writer)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    def status_payload(self) -> dict:
        secret = os.environ.get("AEROMESH_WORKER_SECRET", "").strip()
        fp = _secret_fingerprint(secret)
        wifi_ip = get_local_wifi_ip()
        ts_ip = get_tailscale_ip()
        local_models = _local_llm_models()
        is_live = self.is_active()
        inv = self._session if is_live else None
        _, default_scope = _resolve_pair_bind_host(self.bind_host, ts_ip) if inv is None else (inv.bind_host, inv.transport_scope)

        session_obj = None
        if inv is not None:
            primary_host = ts_ip if _is_tailscale_ipv4(ts_ip) else wifi_ip
            rem_secs = max(0, int(inv.deadline - self._clock()))
            session_obj = {
                "active": True,
                "protocol": PAIR_PROTOCOL_V2,
                "protocol_version": PAIR_PROTOCOL_VERSION,
                "transport_scope": inv.transport_scope,
                "pin": inv.pin,
                "pin_formatted": _format_pin_display(inv.pin),
                "port": inv.port,
                "expires_in": rem_secs,
                "failed_attempts": inv.failed_attempts,
                "max_attempts": PAIR_MAX_FAILED_ATTEMPTS,
                "paired_count": inv.paired_count,
                "pin_exhausted": inv.pin_exhausted,
                "invite_code": f"AERO-{primary_host}:{inv.port}-{inv.pin}",
                "invite_lan": f"AERO-{wifi_ip}:{inv.port}-{inv.pin}",
            }

        peers_out = []
        for p in load_paired_peers():
            p_models = p.get("models") if isinstance(p.get("models"), list) else []
            shared = [m for m in p_models if m in local_models]
            item = dict(p)
            item["shared_models"] = shared
            item["secret_synced"] = (p.get("cluster_fingerprint") == fp and fp != "UNSET")
            peer_key = str(item.get("id") or item.get("worker_endpoint") or "")
            events = _get_peer_events(peer_key) or _get_peer_events(str(item.get("worker_endpoint") or ""))
            if not events and item.get("paired_at"):
                events = [{"ts": int(item["paired_at"]), "kind": "paired", "detail": f"Paired ({item.get('worker_endpoint') or peer_key})"}]
            item["connection_events"] = events
            peers_out.append(item)

        return {
            "node_name": _local_node_name(),
            "gpu": get_gpu_summary(),
            "wifi_ip": wifi_ip,
            "tailscale_ip": ts_ip,
            "worker_endpoint": _preferred_worker_endpoint(wifi_ip, ts_ip),
            "sync_port": peer_sync_server.port if peer_sync_server.active else DEFAULT_SYNC_PORT,
            "sync_active": peer_sync_server.active,
            "sync_protocol": SYNC_PROTOCOL_VERSION,
            "sync_protocol_version": SYNC_PROTOCOL_NUM_VERSION,
            "sync_transport_scope": peer_sync_server.transport_scope,
            "secret_configured": bool(secret),
            "cluster_fingerprint": fp,
            "protocol": PAIR_PROTOCOL_V2,
            "protocol_version": PAIR_PROTOCOL_VERSION,
            "transport_scope": inv.transport_scope if inv is not None else default_scope,
            "overlay_only": os.getenv("AEROMESH_PAIRING_BIND_OVERLAY_ONLY", "").strip().lower() in ("1", "true", "yes", "on"),
            "pin_exhausted": self.pin_exhausted,
            "local_models": local_models,
            "session": session_obj,
            "paired_peers": peers_out,
        }


pairing_manager = ClusterPairingManager()


async def _join_pairing_host(invite_code: str = "", host_raw: str = "", pin_raw: str = "") -> dict:
    host, port, pin_digits = _parse_pair_join_target(invite_code, host_raw, pin_raw)
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=6.0)
    except Exception as exc:
        raise RuntimeError(
            f"Could not connect to pairing host {host}:{port} (ensure 'Host Pairing Session' is open on that PC): {exc}"
        )

    try:
        init_msg = await _pair_read_json_line(reader)
        if not init_msg.get("ok"):
            err = str(init_msg.get("error") or "Host rejected pairing connection.")
            if err == "pin_exhausted":
                raise PermissionError(
                    "pin_exhausted: Host pairing session is locked after too many wrong attempts. Start a new pairing session on the host."
                )
            if err == "unsupported_pairing_protocol":
                raise ValueError(
                    "unsupported_pairing_protocol: Peer is running an older incompatible pairing protocol; update the peer node before pairing."
                )
            raise ValueError(init_msg.get("detail") or err)

        if str(init_msg.get("protocol", "")) != PAIR_PROTOCOL_V2 or int(init_msg.get("version") or 0) != PAIR_PROTOCOL_VERSION:
            raise ValueError(
                "unsupported_pairing_protocol: Peer is running an older incompatible pairing protocol; update the peer node before pairing."
            )

        session_id = str(init_msg.get("session_id", "")).strip()
        host_id = str(init_msg.get("host_id") or init_msg.get("node_name") or host).strip()
        pb_bytes = bytes.fromhex(str(init_msg.get("pB", "")))
        if not session_id or len(pb_bytes) != 65:
            raise ValueError("Invalid SPAKE2 PAIR_INIT parameters from host.")

        my_name = _local_node_name()
        my_wifi = get_local_wifi_ip()
        my_ts = get_tailscale_ip()

        joiner_session = await asyncio.to_thread(pairing_pake.Spake2JoinerSession, my_name, pin_digits)
        pa_bytes, confirm_joiner = joiner_session.start(host_id, session_id, pb_bytes)

        my_models = _sanitize_model_basenames(_local_llm_models())
        auth_base = {
            "op": "PAIR_AUTH",
            "protocol": PAIR_PROTOCOL_V2,
            "version": PAIR_PROTOCOL_VERSION,
            "session_id": session_id,
            "joiner_id": my_name,
            "pA": pa_bytes.hex(),
            "confirm_joiner": confirm_joiner.hex(),
            "node_name": _bound_pair_str(my_name, 80, "AeroMesh-Node"),
            "gpu": _bound_pair_str(get_gpu_summary(), 120, "GPU / CPU"),
            "wifi_ip": my_wifi,
            "tailscale_ip": my_ts,
            "worker_endpoint": _preferred_worker_endpoint(my_wifi, my_ts),
        }
        fit_n = _fit_models_to_budget(
            my_models,
            lambda n: len(_pair_finish_line_bytes({**auth_base, "models": my_models[:n]})),
        )
        auth_base["models"] = my_models[: max(0, fit_n)]
        await _pair_write_json_line(writer, auth_base)

        resp = await _pair_read_json_line(reader)
        if not resp.get("ok"):
            err = str(resp.get("error") or "Pairing code rejected by host.")
            if err == "pin_exhausted":
                raise PermissionError(
                    "pin_exhausted: Too many invalid attempts; host locked and closed this pairing session."
                )
            if err == "unsupported_pairing_protocol":
                raise ValueError(
                    "unsupported_pairing_protocol: Peer is running an older incompatible pairing protocol; update the peer node before pairing."
                )
            if err in ("invalid_pin", "invalid_point"):
                raise PermissionError(resp.get("detail") or err)
            raise ValueError(resp.get("detail") or err)

        if (
            str(resp.get("protocol", "")) != PAIR_PROTOCOL_V2
            or int(resp.get("version") or 0) != PAIR_PROTOCOL_VERSION
            or str(resp.get("session_id", "")) != session_id
        ):
            raise ValueError("Invalid PAIR_FINISH envelope from host.")

        confirm_host = bytes.fromhex(str(resp.get("confirm_host", "")))
        nonce = bytes.fromhex(str(resp.get("nonce", "")))
        ciphertext = bytes.fromhex(str(resp.get("ciphertext", "")))
        plaintext = joiner_session.verify_and_decrypt(confirm_host, nonce, ciphertext)

        payload = json.loads(plaintext.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Decrypted pairing payload was malformed.")
        new_secret = str(payload.get("worker_secret", "")).strip()
        if len(new_secret) < 16:
            raise ValueError("Host did not provide a valid cluster secret.")

        auth_meta = _extract_authenticated_host_metadata(payload, host)
        host_name = auth_meta["node_name"]
        host_gpu = auth_meta["gpu"]
        host_wifi = auth_meta["wifi_ip"]
        host_ts = auth_meta["tailscale_ip"]
        host_ep = auth_meta["worker_endpoint"]
        host_models = auth_meta["models"]
        fp = _secret_fingerprint(new_secret)
        ts_now = int(time.time())
        peer_record = {
            "id": hashlib.sha256(host_ep.encode("utf-8")).digest()[:6].hex(),
            "node_name": host_name,
            "gpu": host_gpu,
            "wifi_ip": host_wifi,
            "tailscale_ip": host_ts,
            "worker_endpoint": host_ep,
            "models": host_models,
            "cluster_fingerprint": fp,
            "paired_at": ts_now,
            "last_seen_at": ts_now,
        }

        global _CLUSTER_KEY_EPOCH
        async with _get_rotation_lock():
            await pairing_manager._stop_locked()
            _upsert_env_var("AEROMESH_WORKER_SECRET", new_secret)
            _CLUSTER_KEY_EPOCH += 1
            _upsert_env_var("AEROMESH_KEY_EPOCH", str(_CLUSTER_KEY_EPOCH))
            upsert_paired_peer(peer_record)

        return {
            "status": "paired",
            "protocol": PAIR_PROTOCOL_V2,
            "protocol_version": PAIR_PROTOCOL_VERSION,
            "paired_with": host_name,
            "cluster_fingerprint": fp,
            "pair_status": pairing_manager.status_payload(),
        }
    except pairing_pake.PakeError as exc:
        raise ValueError(f"Pairing cryptographic verification failed ({exc.code}): {exc.message}")
    finally:
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass


@app.get("/api/cluster/pair/status", dependencies=[Depends(verify_gateway_access)])
async def cluster_pair_status():
    return JSONResponse(status_code=200, content=pairing_manager.status_payload())


@app.post("/api/cluster/pair/start", dependencies=[Depends(verify_gateway_access)])
async def cluster_pair_start():
    try:
        st = await pairing_manager.start()
        return JSONResponse(status_code=200, content={"status": "started", "pair_status": st})
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/cluster/pair/stop", dependencies=[Depends(verify_gateway_access)])
async def cluster_pair_stop():
    await pairing_manager.stop()
    return JSONResponse(status_code=200, content={"status": "stopped", "pair_status": pairing_manager.status_payload()})


@app.post("/api/cluster/pair/join", dependencies=[Depends(verify_gateway_access)])
async def cluster_pair_join(request: Request):
    body = await _read_json_body(request)
    try:
        res = await _join_pairing_host(
            invite_code=str(body.get("invite_code", "")),
            host_raw=str(body.get("host", "")),
            pin_raw=str(body.get("pin", "")),
        )
        return JSONResponse(status_code=200, content=res)
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


async def _probe_pair_candidate(ip: str, net_type: str, port: int = DEFAULT_PAIR_PORT) -> Optional[dict]:
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(ip, port), timeout=0.45)
        try:
            info = await _pair_read_json_line(reader)
            if info.get("ok") and str(info.get("protocol", "")) == PAIR_PROTOCOL_V2 and int(info.get("version") or 0) == PAIR_PROTOCOL_VERSION:
                probe_port = port
                expires_in = int(info.get("expires_in") or 0)
                transport_scope = str(info.get("transport_scope") or ("tailscale" if net_type == "Tailscale" else "lan"))
                try:
                    await _pair_write_json_line(writer, {"op": "probe"})
                    probe_info = await _pair_read_json_line(reader)
                    if probe_info.get("ok") and str(probe_info.get("protocol", "")) == PAIR_PROTOCOL_V2 and int(probe_info.get("version") or 0) == PAIR_PROTOCOL_VERSION:
                        probe_port = int(probe_info.get("pair_port") or probe_port)
                        expires_in = int(probe_info.get("expires_in") or expires_in)
                        transport_scope = str(probe_info.get("transport_scope") or transport_scope)
                except Exception:
                    pass
                return {
                    "host": ip,
                    "port": probe_port,
                    "network": net_type,
                    "node_name": f"AeroMesh Host ({ip})",
                    "gpu": "GPU / CPU",
                    "expires_in": expires_in,
                    "cluster_fingerprint": "",
                    "protocol_version": PAIR_PROTOCOL_VERSION,
                    "transport_scope": transport_scope,
                }
        finally:
            writer.close()
            await writer.wait_closed()
    except Exception:
        return None
    return None


@app.get("/api/cluster/pair/discover", dependencies=[Depends(verify_gateway_access)])
async def cluster_pair_discover():
    candidates = {}
    my_wifi = get_local_wifi_ip()
    my_ts = get_tailscale_ip()

    # Check Tailscale peers
    try:
        out = subprocess.check_output(["tailscale", "status", "--json"], text=True, timeout=2.0)
        data = json.loads(out)
        for peer in (data.get("Peer") or {}).values():
            if peer.get("Online"):
                for ip in (peer.get("TailscaleIPs") or []):
                    if "." in ip and ip != my_ts:
                        candidates[ip] = "Tailscale"
    except Exception:
        pass

    # Check ARP table for passive LAN peers
    try:
        out = subprocess.check_output(["arp", "-a"], text=True, timeout=2.0)
        for m in re.findall(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b", out):
            if m != my_wifi and not m.endswith(".255") and not m.startswith(("224.", "239.", "127.")):
                candidates.setdefault(m, "Wi-Fi LAN")
    except Exception:
        pass

    results = await asyncio.gather(*(_probe_pair_candidate(ip, net) for ip, net in candidates.items()))
    hosts = [r for r in results if r is not None]
    return JSONResponse(status_code=200, content={"pairing_hosts": hosts})


import weakref
_ROTATION_LOOP_LOCKS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = weakref.WeakKeyDictionary()
_CLUSTER_KEY_EPOCH = int(os.getenv("AEROMESH_KEY_EPOCH", "1") or "1")


def _get_rotation_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _ROTATION_LOOP_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _ROTATION_LOOP_LOCKS[loop] = lock
    return lock


_NODE_OPERATION_LOCKS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = weakref.WeakKeyDictionary()


def _get_node_operation_lock() -> asyncio.Lock:
    """Serializes managed-node Start, Stop, restart, and key-rotation transactions."""
    loop = asyncio.get_running_loop()
    lock = _NODE_OPERATION_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _NODE_OPERATION_LOCKS[loop] = lock
    return lock


@app.post("/api/cluster/pair/rotate", dependencies=[Depends(verify_gateway_access)])
async def cluster_pair_rotate():
    global _CLUSTER_KEY_EPOCH
    async with _get_rotation_lock():
        await pairing_manager._stop_locked()
        new_secret = secrets.token_hex(32)
        _CLUSTER_KEY_EPOCH += 1
        new_epoch = _CLUSTER_KEY_EPOCH

        _upsert_env_var("AEROMESH_WORKER_SECRET", new_secret)
        _upsert_env_var("AEROMESH_KEY_EPOCH", str(new_epoch))

        await reset_backend_client()
        revoked_sync = await peer_sync_server.revoke_active_sessions()
        revoked_sync += peer_sync_jobs.revoke_active_transfers("Cluster key rotated.")

        async with _get_node_operation_lock():
            managed_workers = await node_manager.rotate_managed_workers(new_secret, new_epoch)
        unmanaged_peers = [
            str(p.get("id") or p.get("node_name") or p.get("worker_endpoint") or "remote-peer")
            for p in load_paired_peers()
        ]

        any_failed = any(not bool(w.get("verified")) for w in managed_workers)
        if any_failed:
            status_str = "failed"
            http_status = 500
        elif unmanaged_peers:
            status_str = "partial_manual_action_required"
            http_status = 200
        else:
            status_str = "completed"
            http_status = 200

        return JSONResponse(
            status_code=http_status,
            content={
                "status": status_str,
                "key_epoch": new_epoch,
                "cluster_fingerprint": _secret_fingerprint(new_secret),
                "managed_workers": managed_workers,
                "unmanaged_peers_requiring_rejoin": unmanaged_peers,
                "revoked_sync_sessions": revoked_sync,
                "pair_status": pairing_manager.status_payload(),
            },
        )


@app.post("/api/cluster/pair/remove", dependencies=[Depends(verify_gateway_access)])
async def cluster_pair_remove(request: Request):
    body = await _read_json_body(request)
    remove_paired_peer(str(body.get("id", "")))
    return JSONResponse(status_code=200, content={"status": "removed", "pair_status": pairing_manager.status_payload()})


# ============================================================================
# AUTOMATIC MULTI-NODE MODEL CHECK & PEER MODEL SYNC (aeromesh-sync-v2, AEAD)
# ============================================================================
def _sync_node_meta() -> dict:
    secret = os.environ.get("AEROMESH_WORKER_SECRET", "").strip()
    hw = detect_local_hardware()
    return {
        "node_name": _local_node_name(),
        "gpu": get_gpu_summary(),
        "vram_total_mb": hw["vram_total_mb"],
        "vram_free_mb": hw["vram_free_mb"],
        "ram_total_mb": hw["ram_total_mb"],
        "ram_available_mb": hw["ram_available_mb"],
        "wifi_ip": get_local_wifi_ip(),
        "tailscale_ip": get_tailscale_ip(),
        "cluster_fingerprint": _secret_fingerprint(secret),
    }


peer_sync_server = PeerModelSyncServer(
    get_secret=lambda: os.environ.get("AEROMESH_WORKER_SECRET", "").strip(),
    get_models_dirs=lambda: get_models_dirs(),
    get_primary_dir=lambda: get_primary_models_dir(),
    get_node_meta=_sync_node_meta,
)
peer_sync_jobs = PeerSyncJobManager()


def _resolve_check_targets(explicit_peers: list) -> list:
    """Combine saved paired peers and any explicitly requested worker endpoints."""
    targets = []
    seen_hosts = set()
    saved = load_paired_peers()
    saved_by_host = {}
    for p in saved:
        h = extract_host_from_endpoint(p.get("worker_endpoint", "")) or p.get("tailscale_ip") or p.get("wifi_ip") or ""
        if h and h not in ("Not Connected", "Local"):
            saved_by_host[h] = p

    if explicit_peers:
        for raw_ep in explicit_peers:
            ep_str = str(raw_ep or "").strip()
            if not ep_str:
                continue
            host = extract_host_from_endpoint(ep_str)
            if not host or host in seen_hosts:
                continue
            seen_hosts.add(host)
            existing = saved_by_host.get(host) or {}
            sync_port = int(existing.get("sync_port") or DEFAULT_SYNC_PORT)
            targets.append({
                "id": existing.get("id") or hashlib.sha256(f"{host}:50052".encode("utf-8")).digest()[:6].hex(),
                "node_name": existing.get("node_name") or host,
                "host": host,
                "worker_endpoint": existing.get("worker_endpoint") or (ep_str if ":" in ep_str else f"{host}:50052"),
                "sync_port": sync_port,
                "saved_peer": existing if existing else None,
            })
        return targets

    for p in saved:
        host = extract_host_from_endpoint(p.get("worker_endpoint", ""))
        if not host or host in seen_hosts:
            continue
        seen_hosts.add(host)
        targets.append({
            "id": p.get("id") or hashlib.sha256(host.encode("utf-8")).digest()[:6].hex(),
            "node_name": p.get("node_name") or host,
            "host": host,
            "worker_endpoint": p.get("worker_endpoint") or f"{host}:50052",
            "sync_port": int(p.get("sync_port") or DEFAULT_SYNC_PORT),
            "saved_peer": p,
        })
    return targets


@app.post("/api/cluster/models/check", dependencies=[Depends(verify_gateway_access)])
async def cluster_models_check(request: Request):
    """
    Query paired (or explicitly specified) cluster peers over authenticated TCP :50054
    and verify exact GGUF header + content fingerprints across all nodes.
    """
    body = await _read_json_body(request)
    target_model = str(body.get("model", "") or "").strip()
    raw_peers = body.get("peers")
    explicit_peers = []
    if isinstance(raw_peers, str):
        explicit_peers = [p.strip() for p in raw_peers.split(",") if p.strip()]
    elif isinstance(raw_peers, list):
        explicit_peers = [str(p).strip() for p in raw_peers if str(p).strip()]

    secret = os.environ.get("AEROMESH_WORKER_SECRET", "").strip()
    local_models = await asyncio.to_thread(build_local_model_manifest, get_models_dirs())
    targets = _resolve_check_targets(explicit_peers)

    async def _query_one(t: dict) -> dict:
        if not secret:
            return {
                **t,
                "status": "auth_mismatch",
                "error": "Cluster secret not configured locally. Pair nodes first.",
                "models": [],
            }
        try:
            manifest = await fetch_peer_manifest(t["host"], int(t["sync_port"]), secret)
            peer_models = manifest.get("models") if isinstance(manifest.get("models"), list) else []
            # Refresh saved peer inventory if this peer is in paired_peers.json
            if t.get("saved_peer"):
                updated = dict(t["saved_peer"])
                updated["node_name"] = str(manifest.get("node_name") or updated.get("node_name") or t["host"])[:80]
                updated["gpu"] = str(manifest.get("gpu") or updated.get("gpu") or "GPU / CPU")[:120]
                if manifest.get("vram_total_mb"):
                    updated["vram_total_mb"] = int(manifest.get("vram_total_mb") or 0)
                    updated["vram_free_mb"] = int(manifest.get("vram_free_mb") or 0)
                if manifest.get("ram_total_mb"):
                    updated["ram_total_mb"] = int(manifest.get("ram_total_mb") or 0)
                    updated["ram_available_mb"] = int(manifest.get("ram_available_mb") or 0)
                updated["models"] = [m.get("name") for m in peer_models if isinstance(m, dict) and m.get("name")][:100]
                updated["sync_port"] = int(manifest.get("sync_port") or t["sync_port"])
                updated["disk_free_label"] = str(manifest.get("disk_free_label") or "")
                updated["cluster_fingerprint"] = str(manifest.get("cluster_fingerprint") or updated.get("cluster_fingerprint") or "")
                updated["last_seen_at"] = int(time.time())
                upsert_paired_peer(updated)

            _record_peer_event(
                t["id"],
                "online",
                f"Heartbeat OK on :{manifest.get('sync_port') or t['sync_port']}" + (f" ({manifest.get('rtt_ms')}ms)" if manifest.get("rtt_ms") is not None else ""),
            )
            return {
                "id": t["id"],
                "node_name": manifest.get("node_name") or t["node_name"],
                "host": t["host"],
                "worker_endpoint": t["worker_endpoint"],
                "sync_port": int(manifest.get("sync_port") or t["sync_port"]),
                "status": "online",
                "error": "",
                "error_code": "",
                "rtt_ms": manifest.get("rtt_ms"),
                "gpu": manifest.get("gpu") or "",
                "vram_total_mb": int(manifest.get("vram_total_mb") or 0),
                "vram_free_mb": int(manifest.get("vram_free_mb") or 0),
                "disk_free_bytes": int(manifest.get("disk_free_bytes") or 0),
                "disk_free_label": str(manifest.get("disk_free_label") or ""),
                "cluster_fingerprint": str(manifest.get("cluster_fingerprint") or ""),
                "transport_scope": str(manifest.get("transport_scope") or ""),
                "protocol_version": int(manifest.get("protocol_version") or SYNC_PROTOCOL_NUM_VERSION),
                "models": peer_models,
                "connection_events": _get_peer_events(t["id"]),
            }
        except SyncProtocolError as exc:
            _record_peer_event(t["id"], "error", f"Protocol error: {exc}")
            return {
                "id": t["id"],
                "node_name": t["node_name"],
                "host": t["host"],
                "worker_endpoint": t["worker_endpoint"],
                "sync_port": t["sync_port"],
                "status": "unsupported_sync_protocol",
                "error_code": "unsupported_sync_protocol",
                "error": str(exc),
                "models": [],
                "connection_events": _get_peer_events(t["id"]),
            }
        except SyncIntegrityError as exc:
            _record_peer_event(t["id"], "error", f"Integrity check failed: {exc}")
            return {
                "id": t["id"],
                "node_name": t["node_name"],
                "host": t["host"],
                "worker_endpoint": t["worker_endpoint"],
                "sync_port": t["sync_port"],
                "status": "integrity_error",
                "error_code": "sync_integrity_failed",
                "error": str(exc),
                "models": [],
                "connection_events": _get_peer_events(t["id"]),
            }
        except PermissionError as exc:
            _record_peer_event(t["id"], "auth_mismatch", "Cluster key mismatch")
            return {
                "id": t["id"],
                "node_name": t["node_name"],
                "host": t["host"],
                "worker_endpoint": t["worker_endpoint"],
                "sync_port": t["sync_port"],
                "status": "auth_mismatch",
                "error_code": "sync_auth_failed",
                "error": str(exc),
                "models": [],
                "connection_events": _get_peer_events(t["id"]),
            }
        except Exception as exc:
            _record_peer_event(t["id"], "offline", f"Unreachable on :{t['sync_port']}")
            return {
                "id": t["id"],
                "node_name": t["node_name"],
                "host": t["host"],
                "worker_endpoint": t["worker_endpoint"],
                "sync_port": t["sync_port"],
                "status": "offline",
                "error_code": getattr(exc, "code", "") or "sync_offline",
                "error": f"Sync daemon unreachable on {t['host']}:{t['sync_port']} ({exc})",
                "models": [],
                "connection_events": _get_peer_events(t["id"]),
            }

    peer_checks = list(await asyncio.gather(*(_query_one(t) for t in targets))) if targets else []
    report = build_cluster_model_matrix(local_models, peer_checks, target_model=target_model)
    report["sync_port"] = peer_sync_server.port if peer_sync_server.active else DEFAULT_SYNC_PORT
    report["sync_active"] = peer_sync_server.active
    report["sync_protocol"] = SYNC_PROTOCOL_VERSION
    report["sync_protocol_version"] = SYNC_PROTOCOL_NUM_VERSION
    report["sync_transport_scope"] = peer_sync_server.transport_scope
    report["sync_overlay_only"] = sync_overlay_only_enabled()
    return JSONResponse(status_code=200, content=report)


@app.post("/api/cluster/models/sync", dependencies=[Depends(verify_gateway_access)])
async def cluster_models_sync(request: Request):
    """Start an authenticated, resumable peer-to-peer GGUF push or pull transfer."""
    body = await _read_json_body(request)
    direction = str(body.get("direction", "push") or "push").strip().lower()
    if direction not in ("push", "pull"):
        raise HTTPException(status_code=400, detail="direction must be 'push' or 'pull'.")

    raw_model = str(body.get("model", "") or "").strip()
    try:
        safe_model = validate_gguf_filename(raw_model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    secret = os.environ.get("AEROMESH_WORKER_SECRET", "").strip()
    if not secret:
        raise HTTPException(status_code=400, detail="Cluster secret is not configured. Pair your nodes first.")

    peer_id = str(body.get("peer_id", "") or "").strip()
    peer_host_raw = str(body.get("peer_host", "") or "").strip()
    try:
        sync_port = int(body.get("sync_port") or DEFAULT_SYNC_PORT)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="sync_port must be a valid integer port.")
    peer_name = str(body.get("peer_name", "") or "").strip()

    if peer_id and not peer_host_raw:
        for p in load_paired_peers():
            if p.get("id") == peer_id:
                peer_host_raw = extract_host_from_endpoint(p.get("worker_endpoint", ""))
                sync_port = int(p.get("sync_port") or DEFAULT_SYNC_PORT)
                peer_name = peer_name or str(p.get("node_name") or peer_host_raw)
                break

    if not peer_host_raw:
        raise HTTPException(status_code=400, detail="Specify a valid peer_id or peer_host to sync with.")

    try:
        host, port = validate_peer_host(
            peer_host_raw if ":" in peer_host_raw else f"{peer_host_raw}:{sync_port}",
            default_port=DEFAULT_SYNC_PORT,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        if direction == "push":
            local_path = resolve_confined_gguf(safe_model, get_models_dirs())
            if not local_path:
                raise HTTPException(status_code=404, detail=f"Local model '{safe_model}' not found.")
            job = peer_sync_jobs.start_push(
                peer_name=peer_name or host,
                host=host,
                port=port,
                filename=safe_model,
                local_path=local_path,
                secret=secret,
            )
        else:
            job = peer_sync_jobs.start_pull(
                peer_name=peer_name or host,
                host=host,
                port=port,
                filename=safe_model,
                primary_dir=get_primary_models_dir(),
                secret=secret,
            )
        return JSONResponse(status_code=200, content={"status": "started", "job": job})
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/cluster/models/sync/jobs", dependencies=[Depends(verify_gateway_access)])
async def cluster_models_sync_jobs():
    return JSONResponse(
        status_code=200,
        content={
            "sync_port": peer_sync_server.port if peer_sync_server.active else DEFAULT_SYNC_PORT,
            "sync_active": peer_sync_server.active,
            "sync_protocol": SYNC_PROTOCOL_VERSION,
            "sync_protocol_version": SYNC_PROTOCOL_NUM_VERSION,
            "sync_transport_scope": peer_sync_server.transport_scope,
            "jobs": peer_sync_jobs.list_jobs(),
        },
    )


@app.post("/api/cluster/models/sync/cancel", dependencies=[Depends(verify_gateway_access)])
async def cluster_models_sync_cancel(request: Request):
    body = await _read_json_body(request)
    job_id = str(body.get("id", "") or "").strip()
    if not job_id:
        raise HTTPException(status_code=400, detail="Missing sync job id.")
    cancelled = peer_sync_jobs.cancel_job(job_id)
    if not cancelled:
        raise HTTPException(status_code=404, detail="Sync job not found.")
    return JSONResponse(status_code=200, content={"status": "cancelled", "id": job_id})


# ============================================================================
# HARDWARE-AWARE VRAM FIT METER & AUTO LAYER-SPLIT PLANNER
# ============================================================================
def _get_cluster_hardware_payload(explicit_peers: Optional[list] = None, include_paired: bool = True) -> dict:
    hw = detect_local_hardware()
    nodes = [
        {
            "id": "local",
            "name": _local_node_name(),
            "role": "coordinator",
            "gpu_name": hw["gpu_name"],
            "vram_total_mb": hw["vram_total_mb"],
            "vram_free_mb": hw["vram_free_mb"],
            "ram_total_mb": hw["ram_total_mb"],
            "ram_available_mb": hw["ram_available_mb"],
            "online": True,
            "endpoint": "127.0.0.1:8080",
        }
    ]
    saved = load_paired_peers()
    saved_by_host = {}
    for p in saved:
        h = extract_host_from_endpoint(p.get("worker_endpoint", "")) or p.get("tailscale_ip") or p.get("wifi_ip") or ""
        if h:
            saved_by_host[h] = p

    if explicit_peers is not None and len(explicit_peers) > 0:
        seen = set()
        for idx, raw_ep in enumerate(explicit_peers[:7]):
            ep = str(raw_ep or "").strip()
            host = extract_host_from_endpoint(ep)
            if not host or host in seen:
                continue
            seen.add(host)
            p = saved_by_host.get(host) or {}
            gpu_str = str(p.get("gpu") or "Remote Worker GPU, 8192 MiB")
            g_name, g_vram, g_used = parse_gpu_vram_mb(gpu_str)
            vram_tot = int(p.get("vram_total_mb") or g_vram)
            vram_free = int(p.get("vram_free_mb") or max(0, vram_tot - g_used))
            ram_tot = int(p.get("ram_total_mb") or 16384)
            ram_avail = int(p.get("ram_available_mb") or int(ram_tot * 0.72))
            nodes.append({
                "id": p.get("id") or f"worker-{idx+1}",
                "name": str(p.get("node_name") or host),
                "role": "worker",
                "gpu_name": g_name,
                "vram_total_mb": vram_tot,
                "vram_free_mb": vram_free,
                "ram_total_mb": ram_tot,
                "ram_available_mb": ram_avail,
                "online": True,
                "endpoint": ep if ":" in ep else f"{host}:50052",
            })
    elif include_paired:
        for idx, p in enumerate(saved[:7]):
            gpu_str = str(p.get("gpu") or "GPU / CPU")
            g_name, g_vram, g_used = parse_gpu_vram_mb(gpu_str)
            vram_tot = int(p.get("vram_total_mb") or g_vram)
            vram_free = int(p.get("vram_free_mb") or max(0, vram_tot - g_used))
            ram_tot = int(p.get("ram_total_mb") or 16384)
            ram_avail = int(p.get("ram_available_mb") or int(ram_tot * 0.72))
            nodes.append({
                "id": p.get("id") or f"worker-{idx+1}",
                "name": str(p.get("node_name") or f"Worker-{idx+1}"),
                "role": "worker",
                "gpu_name": g_name,
                "vram_total_mb": vram_tot,
                "vram_free_mb": vram_free,
                "ram_total_mb": ram_tot,
                "ram_available_mb": ram_avail,
                "online": True,
                "endpoint": str(p.get("worker_endpoint") or ""),
            })

    norm = normalize_cluster_nodes(nodes)
    tot_vram = sum(n["vram_total_mb"] for n in norm)
    tot_ram = sum(n["ram_total_mb"] for n in norm)
    return {
        "local": hw,
        "nodes": norm,
        "total_vram_mb": tot_vram,
        "total_vram_label": mb_to_gb_label(tot_vram),
        "total_ram_mb": tot_ram,
        "total_ram_label": mb_to_gb_label(tot_ram),
    }


@app.get("/api/cluster/hardware", dependencies=[Depends(verify_gateway_access)])
async def cluster_hardware_info():
    return JSONResponse(status_code=200, content=_get_cluster_hardware_payload())


@app.post("/api/cluster/fit/plan", dependencies=[Depends(verify_gateway_access)])
async def cluster_fit_plan(request: Request):
    """
    Compute a hardware-aware VRAM fit analysis and heterogeneous multi-node
    layer-split plan for any local GGUF or pre-download catalog/HF model.
    """
    body = await _read_json_body(request)
    model_name = str(body.get("model") or body.get("name") or "").strip()
    if not model_name or len(model_name) > 260:
        raise HTTPException(status_code=400, detail="Provide a valid model name or filename.")

    try:
        context_length = max(512, min(131072, int(body.get("context_length") or 4096)))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="context_length must be an integer between 512 and 131072.")

    try:
        size_bytes = max(0, int(body.get("size_bytes") or 0))
    except (TypeError, ValueError):
        size_bytes = 0

    size_hint = str(body.get("size_hint") or "").strip()[:40]
    params_hint = str(body.get("params") or "").strip()[:20]
    quant_hint = str(body.get("quant") or "").strip()[:20]
    mode = str(body.get("mode") or "cluster").strip().lower()

    # Check if this model exists locally so we can parse its exact GGUF v2/v3 KV header
    local_file = None
    try:
        local_file = resolve_confined_gguf(model_name, get_models_dirs())
    except ValueError:
        local_file = None

    spec = await asyncio.to_thread(
        build_model_spec,
        name=model_name,
        size_bytes=size_bytes,
        size_hint=size_hint,
        params_hint=params_hint,
        quant_hint=quant_hint,
        file_path=local_file,
    )

    # Resolve target node list: custom_nodes (simulator) OR explicit peers OR live cluster / local-only
    custom_nodes = body.get("custom_nodes")
    if isinstance(custom_nodes, list) and len(custom_nodes) > 0:
        sanitized_nodes = []
        for idx, cn in enumerate(custom_nodes[:8]):
            if not isinstance(cn, dict):
                continue
            try:
                vram_mb = max(0, min(524288, int(cn.get("vram_total_mb") or 0)))
                ram_mb = max(2048, min(2097152, int(cn.get("ram_total_mb") or 16384)))
            except (TypeError, ValueError):
                continue
            sanitized_nodes.append({
                "id": str(cn.get("id") or f"sim-{idx}")[:40],
                "name": str(cn.get("name") or f"Node-{idx+1}")[:60],
                "role": "coordinator" if idx == 0 else "worker",
                "gpu_name": str(cn.get("gpu_name") or cn.get("gpu") or "GPU")[:80],
                "vram_total_mb": vram_mb,
                "vram_free_mb": vram_mb,
                "ram_total_mb": ram_mb,
                "ram_available_mb": int(ram_mb * 0.78),
                "online": bool(cn.get("online", True)),
                "endpoint": str(cn.get("endpoint") or "")[:64],
            })
        target_nodes = sanitized_nodes
    else:
        raw_peers = body.get("peers")
        explicit_peers = None
        if isinstance(raw_peers, str) and raw_peers.strip():
            explicit_peers = [p.strip() for p in raw_peers.split(",") if p.strip()]
        elif isinstance(raw_peers, list) and raw_peers:
            explicit_peers = [str(p).strip() for p in raw_peers if str(p).strip()]
        hw_payload = _get_cluster_hardware_payload(
            explicit_peers=explicit_peers,
            include_paired=(mode != "local"),
        )
        target_nodes = hw_payload["nodes"]

    plan = plan_layer_split(spec, target_nodes, context_length=context_length)
    return JSONResponse(status_code=200, content=plan)


# ---------------------------------------------------------------------------
# CATCH-ALL PROXY ROUTES FOR ARBITRARY /v1/* AND /api/* TRAFFIC
# ---------------------------------------------------------------------------
@app.api_route("/api/{path:path}", methods=PROXY_METHODS, dependencies=[Depends(verify_gateway_access)])
async def proxy_api_catchall(path: str, request: Request):
    """Catch-all proxy for /api/* routes."""
    return await proxy_request(request, f"/api/{path}")


@app.api_route("/v1/{path:path}", methods=PROXY_METHODS, dependencies=[Depends(verify_gateway_access)])
async def proxy_v1_catchall(path: str, request: Request):
    """Catch-all proxy for /v1/* routes."""
    return await proxy_request(request, f"/v1/{path}")


# ---------------------------------------------------------------------------
# MOUNT STATIC ASSETS
# ---------------------------------------------------------------------------
# Mounted after API routes to guarantee static files do not shadow endpoints
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ---------------------------------------------------------------------------
# MAIN ENTRYPOINT
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("\n========================================================")
    print("   [+] AEROMESH LIQUID GLASS CHAT GATEWAY                 ")
    print("========================================================")
    print(f"  Web Interface URL:      http://{AEROMESH_UI_HOST}:{AEROMESH_UI_PORT}")
    print(f"  Target Coordinator API: {AEROMESH_BACKEND_URL}")
    print(f"  Theme:                  Liquid Glass & Fluid Topological Mesh")
    print(f"  Dynamic Backend:        ENABLED")
    print("========================================================\n")
    uvicorn.run(app, host=AEROMESH_UI_HOST, port=AEROMESH_UI_PORT)
