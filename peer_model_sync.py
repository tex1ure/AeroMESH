"""
AeroMESH Automatic Multi-Node Model Check & Peer Model Sync (aeromesh-sync-v2)

Provides:
  1. Full-file streaming GGUF SHA-256 digest (`compute_file_sha256`) with a
     stat-validated cache keyed by `(resolved_path, st_size, st_mtime_ns, st_ino)`.
  2. Authenticated and ChaCha20-Poly1305 AEAD encrypted TCP channel (`aeromesh-sync-v2`)
     with HKDF-SHA256 session keys bound to the v2 handshake transcript hash,
     strict monotonic sequence numbers, OOM-safe bounded frame headers, and
     key zeroization on close.
  3. Unified single-pass SHA-256 verification and atomic `.aeromesh-sync-<uuid>.part`
     staging/publication (`receive_and_publish_model`) for both PUSH and PULL,
     with live cluster key-rotation cancellation.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import secrets
import shutil
import struct
import time
import uuid
from typing import Callable, Dict, List, Optional, Tuple

from pairing_pake import (
    chacha20_poly1305_open as _py_aead_open,
    chacha20_poly1305_seal as _py_aead_seal,
    hkdf_sha256,
)

try:
    from cryptography.exceptions import InvalidTag as _CryptoInvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305 as _CryptoChaCha20Poly1305
except Exception:  # pragma: no cover - fallback for stripped environments
    _CryptoChaCha20Poly1305 = None

    class _CryptoInvalidTag(Exception):
        pass


logger = logging.getLogger("aeromesh.sync")

DEFAULT_SYNC_PORT = 50054
SYNC_PROTOCOL_VERSION = "aeromesh-sync-v2"
SYNC_PROTOCOL_NUM_VERSION = 2
SYNC_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks
SYNC_MAX_LINE_BYTES = 64 * 1024
SYNC_MAX_AEAD_FRAME_BYTES = 2 * 1024 * 1024 + 4096
SYNC_MAX_MODEL_BYTES = 512 * 1024 * 1024 * 1024  # 512 GiB hard ceiling
SYNC_CONNECT_TIMEOUT = 3.5
SYNC_IO_TIMEOUT = 15.0
SYNC_PART_PREFIX = ".aeromesh-sync-"
SYNC_PART_SUFFIX = ".part"

FRAME_MANIFEST_RESP = 1
FRAME_METADATA = 2
FRAME_DATA = 3
FRAME_COMMIT = 4
FRAME_ACK = 5
FRAME_ERROR = 6

FLAG_NONE = 0x00
FLAG_FINAL = 0x01

_FRAME_HEADER_STRUCT = struct.Struct(">BBQI")  # type(1), flags(1), seq(8), ct_len(4)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_GGUF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,200}\.gguf$", re.IGNORECASE)

# Stat-validated SHA-256 cache: real_path -> (st_size, st_mtime_ns, st_ino, sha256_hex)
_SHA256_CACHE: Dict[str, Tuple[int, int, int, str]] = {}
# Parsed GGUF header metadata cache: real_path -> (st_size, st_mtime_ns, st_ino, dict)
_GGUF_INFO_CACHE: Dict[str, Tuple[int, int, int, dict]] = {}


class SyncAuthError(PermissionError):
    """Authentication failure during sync handshake or key rotation."""

    def __init__(self, message: str, code: str = "sync_auth_failed"):
        super().__init__(message)
        self.code = code


class SyncProtocolError(ValueError):
    """Unsupported or downgraded sync protocol version."""

    def __init__(self, message: str, code: str = "unsupported_sync_protocol"):
        super().__init__(message)
        self.code = code


class SyncIntegrityError(RuntimeError):
    """AEAD failure, sequence error, truncation, size/digest mismatch, or invalid GGUF."""

    def __init__(self, message: str, code: str = "sync_integrity_failed"):
        super().__init__(message)
        self.code = code


def format_bytes(num_bytes: int) -> str:
    val = float(max(0, int(num_bytes or 0)))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{int(num_bytes)} B"


def extract_quant_tag(filename: str) -> str:
    stem = os.path.splitext(str(filename or ""))[0]
    m = re.search(
        r"[-_.]((?:I?Q[1-8]_[A-Z0-9_]+|F16|BF16|F32))(?:[-_.]|$)",
        stem,
        re.IGNORECASE,
    )
    return m.group(1).upper() if m else "GGUF"


def is_slice_filename(name: str) -> bool:
    low = str(name or "").lower()
    return (
        low.startswith(".aeromesh_")
        or low.startswith(SYNC_PART_PREFIX)
        or low.endswith(SYNC_PART_SUFFIX)
        or "_stage" in low
        or ".stage" in low
    )


def validate_gguf_filename(filename: str) -> str:
    raw = str(filename or "").strip()
    if not raw or os.path.basename(raw) != raw or "/" in raw or "\\" in raw or ".." in raw:
        raise ValueError(f"Invalid GGUF filename '{filename}'.")
    if is_slice_filename(raw):
        raise ValueError(f"Internal staging/slice file '{raw}' cannot be synced.")
    if not _SAFE_GGUF_RE.fullmatch(raw):
        raise ValueError(f"Unsafe or unsupported model filename '{raw}'.")
    return raw


def resolve_confined_gguf(filename: str, models_dirs: List[str]) -> Optional[str]:
    safe_name = validate_gguf_filename(filename)
    for d in models_dirs:
        if not d:
            continue
        base_real = os.path.realpath(d)
        candidate = os.path.realpath(os.path.join(base_real, safe_name))
        if os.path.commonpath([base_real, candidate]) != base_real:
            continue
        if os.path.isfile(candidate):
            return candidate
    return None


def confined_target_path(filename: str, primary_dir: str) -> str:
    safe_name = validate_gguf_filename(filename)
    base_real = os.path.realpath(primary_dir)
    os.makedirs(base_real, exist_ok=True)
    target = os.path.realpath(os.path.join(base_real, safe_name))
    if os.path.commonpath([base_real, target]) != base_real:
        raise ValueError("Target model path escapes models directory.")
    return target


def validate_peer_host(raw_host: str, default_port: int = DEFAULT_SYNC_PORT) -> Tuple[str, int]:
    """Validate host/port against link-local metadata/unspecified/multicast SSRF targets."""
    cleaned = str(raw_host or "").strip()
    if not cleaned or any(c in cleaned for c in (" ", "/", "?", "#")):
        raise ValueError("Invalid peer host.")
    cleaned = re.sub(r"^https?://", "", cleaned).rstrip("/")

    if cleaned.startswith("["):
        end_idx = cleaned.find("]")
        if end_idx <= 1:
            raise ValueError("Invalid bracketed IPv6 peer host.")
        host = cleaned[1:end_idx].strip()
        rest = cleaned[end_idx + 1 :].strip()
        if rest:
            if not rest.startswith(":"):
                raise ValueError("Invalid peer port suffix.")
            port = int(rest[1:])
        else:
            port = default_port
    elif ":" in cleaned and cleaned.count(":") == 1:
        host, p_str = cleaned.rsplit(":", 1)
        host = host.strip()
        port = int(p_str)
    else:
        host = cleaned
        port = default_port

    if not (1024 <= port <= 65535):
        raise ValueError(f"Sync port {port} outside permitted range 1024..65535.")

    try:
        ip_obj = ipaddress.ip_address(host)
        if ip_obj.is_link_local or ip_obj.is_unspecified or ip_obj.is_multicast:
            raise ValueError(f"Blocked unsafe peer IP '{host}'.")
    except ValueError as exc:
        if "Blocked unsafe" in str(exc):
            raise
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,250}", host):
            raise ValueError(f"Invalid peer hostname '{host}'.")
    return host, port


def extract_host_from_endpoint(endpoint: str) -> str:
    s = str(endpoint or "").strip()
    if not s:
        return ""
    s = re.sub(r"^https?://", "", s, flags=re.IGNORECASE).split("/", 1)[0].strip()
    if s.startswith("["):
        end_idx = s.find("]")
        if end_idx > 1:
            return s[1:end_idx].strip()
    if s.count(":") == 1:
        return s.rsplit(":", 1)[0].strip()
    return s


def is_tailscale_ipv4(ip_str: str) -> bool:
    try:
        ip_obj = ipaddress.ip_address(str(ip_str or "").strip())
        return ip_obj.version == 4 and ip_obj in ipaddress.ip_network("100.64.0.0/10")
    except ValueError:
        return False


def is_loopback_host(host: str) -> bool:
    clean = str(host or "").strip().lower()
    if clean in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(clean).is_loopback
    except ValueError:
        return False


def sync_overlay_only_enabled() -> bool:
    return os.getenv("AEROMESH_SYNC_BIND_OVERLAY_ONLY", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def resolve_sync_bind_host(requested: str = "0.0.0.0", ts_ip: str = "") -> Tuple[str, str]:
    """Resolve sync daemon bind IP and classify transport_scope ('tailscale' | 'lan' | 'loopback')."""
    clean_ts = str(ts_ip or "").strip()
    if sync_overlay_only_enabled():
        if not is_tailscale_ipv4(clean_ts):
            raise RuntimeError(
                "AEROMESH_SYNC_BIND_OVERLAY_ONLY is enabled, but no active Tailscale IPv4 interface was found."
            )
        return clean_ts, "tailscale"

    clean_req = str(requested or "0.0.0.0").strip() or "0.0.0.0"
    if is_loopback_host(clean_req):
        return clean_req, "loopback"
    if is_tailscale_ipv4(clean_req) or is_tailscale_ipv4(clean_ts):
        return clean_req, "tailscale"
    return clean_req, "lan"


# ============================================================================
# FULL-FILE STREAMING SHA-256 & GGUF INSPECTION
# ============================================================================
def compute_file_sha256(path: str) -> str:
    """
    Compute lowercase hex full-file SHA-256 by streaming 1 MiB chunks.
    Uses a stat-validated cache keyed by (real_path, st_size, st_mtime_ns, st_ino).
    """
    real_path = os.path.realpath(path)
    st = os.stat(real_path)
    cache_key = (
        int(st.st_size),
        int(st.st_mtime_ns),
        int(getattr(st, "st_ino", 0) or 0),
    )
    cached = _SHA256_CACHE.get(real_path)
    if cached is not None and cached[:3] == cache_key:
        return cached[3]

    hasher = hashlib.sha256()
    total_read = 0
    with open(real_path, "rb") as f:
        while True:
            chunk = f.read(SYNC_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
            total_read += len(chunk)

    st_after = os.stat(real_path)
    if total_read != st_after.st_size:
        raise SyncIntegrityError(
            f"File changed during SHA-256 read ({total_read} != {st_after.st_size})."
        )

    digest_hex = hasher.hexdigest()
    final_key = (
        int(st_after.st_size),
        int(st_after.st_mtime_ns),
        int(getattr(st_after, "st_ino", 0) or 0),
    )
    _SHA256_CACHE[real_path] = (final_key[0], final_key[1], final_key[2], digest_hex)
    return digest_hex


def inspect_gguf_file(file_path: str) -> dict:
    """Inspect GGUF v2/v3 header fields and return full-file SHA-256 metadata."""
    real_path = os.path.realpath(file_path)
    st = os.stat(real_path)
    size_bytes = int(st.st_size)
    mtime_ns = int(st.st_mtime_ns)
    ino = int(getattr(st, "st_ino", 0) or 0)

    cached = _GGUF_INFO_CACHE.get(real_path)
    if cached is not None and cached[:3] == (size_bytes, mtime_ns, ino):
        return dict(cached[3])

    gguf_valid = False
    gguf_version = 0
    tensor_count = 0
    kv_count = 0
    with open(real_path, "rb") as f:
        header = f.read(24)
    if len(header) >= 24 and header[:4] == b"GGUF":
        gguf_valid = True
        gguf_version, tensor_count, kv_count = struct.unpack("<IQQ", header[4:24])
    elif len(header) >= 4 and header[:4] == b"GGUF":
        gguf_valid = True

    sha256_hex = compute_file_sha256(real_path)
    name = os.path.basename(real_path)
    info = {
        "name": name,
        "size_bytes": size_bytes,
        "size_label": format_bytes(size_bytes),
        "quant": extract_quant_tag(name),
        "gguf_valid": gguf_valid,
        "gguf_version": gguf_version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "sha256": sha256_hex,
        "fingerprint": sha256_hex,
        "fingerprint_short": sha256_hex[:12].upper(),
    }
    _GGUF_INFO_CACHE[real_path] = (size_bytes, mtime_ns, ino, dict(info))
    return info


def build_local_model_manifest(models_dirs: List[str]) -> List[dict]:
    """Scan configured model directories and return full-SHA256 GGUF entries."""
    entries: List[dict] = []
    seen = set()
    for d in models_dirs:
        if not d or not os.path.isdir(d):
            continue
        try:
            names = sorted(os.listdir(d))
        except Exception:
            continue
        for fname in names:
            if not fname.lower().endswith(".gguf") or is_slice_filename(fname):
                continue
            if fname in seen:
                continue
            full_path = os.path.join(d, fname)
            if not os.path.isfile(full_path):
                continue
            try:
                info = inspect_gguf_file(full_path)
                seen.add(fname)
                entries.append(info)
            except Exception:
                continue
    return entries


# ============================================================================
# V2 HANDSHAKE AUTHENTICATION & AEAD STREAM FRAMING (aeromesh-sync-v2)
# ============================================================================
def compute_sync_transcript_hash(
    op: str,
    filename: str,
    server_nonce: bytes,
    client_nonce: bytes,
    version: int = SYNC_PROTOCOL_NUM_VERSION,
) -> bytes:
    """Bind protocol version, op, normalized filename, and both nonces into transcript hash H."""
    h = hashlib.sha256()
    for part in (
        b"aeromesh-sync-v2",
        struct.pack(">H", int(version)),
        str(op).encode("utf-8"),
        str(filename).encode("utf-8"),
        server_nonce,
        client_nonce,
    ):
        h.update(struct.pack("<I", len(part)))
        h.update(part)
    return h.digest()


def compute_sync_auth_tag(
    secret: str,
    server_nonce: bytes,
    client_nonce: bytes,
    op: str,
    filename: str = "",
) -> bytes:
    transcript_hash = compute_sync_transcript_hash(op, filename, server_nonce, client_nonce)
    ikm = secret.encode("utf-8")
    auth_key = hkdf_sha256(
        transcript_hash, ikm, b"aeromesh-sync-v2-auth-c2s", 32
    )
    return hmac.new(auth_key, transcript_hash, hashlib.sha256).digest()


def compute_sync_server_tag(
    secret: str,
    server_nonce: bytes,
    client_nonce: bytes,
    op: str,
    filename: str = "",
) -> bytes:
    transcript_hash = compute_sync_transcript_hash(op, filename, server_nonce, client_nonce)
    ikm = secret.encode("utf-8")
    auth_key = hkdf_sha256(
        transcript_hash, ikm, b"aeromesh-sync-v2-auth-s2c", 32
    )
    return hmac.new(auth_key, transcript_hash, hashlib.sha256).digest()


def derive_sync_session_keys(cluster_key: str, transcript_hash: bytes) -> Tuple[bytes, bytes]:
    """Derive independent ChaCha20-Poly1305 direction keys (c2s_key, s2c_key) via HKDF-SHA256."""
    if len(transcript_hash) != 32:
        raise ValueError("transcript_hash must be 32 bytes.")
    ikm = str(cluster_key or "").encode("utf-8")
    c2s_key = hkdf_sha256(transcript_hash, ikm, b"aeromesh-sync-v2-aead-c2s", 32)
    s2c_key = hkdf_sha256(transcript_hash, ikm, b"aeromesh-sync-v2-aead-s2c", 32)
    return c2s_key, s2c_key


class EncryptedSyncStream:
    """
    ChaCha20-Poly1305 authenticated encrypted framing after v2 handshake.
    Enforces strict monotonic sequence numbers, transcript-bound AAD, bounded
    allocation before read, immediate socket close on tampering, and key zeroization.
    """

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        cluster_key: str,
        transcript_hash: bytes,
        *,
        is_client: bool,
    ) -> None:
        self._reader = reader
        self._writer = writer
        c2s_key, s2c_key = derive_sync_session_keys(cluster_key, transcript_hash)
        if is_client:
            self._tx_key = bytearray(c2s_key)
            self._rx_key = bytearray(s2c_key)
            self._tx_dir = b"C2S\x00"
            self._rx_dir = b"S2C\x00"
        else:
            self._tx_key = bytearray(s2c_key)
            self._rx_key = bytearray(c2s_key)
            self._tx_dir = b"S2C\x00"
            self._rx_dir = b"C2S\x00"
        self._transcript_hash = bytearray(transcript_hash)
        self._send_seq = 0
        self._recv_seq = 0
        self._closed = False
        self._tx_aead = (
            _CryptoChaCha20Poly1305(bytes(self._tx_key))
            if _CryptoChaCha20Poly1305 is not None
            else None
        )
        self._rx_aead = (
            _CryptoChaCha20Poly1305(bytes(self._rx_key))
            if _CryptoChaCha20Poly1305 is not None
            else None
        )

    @staticmethod
    def _build_aad(transcript_hash: bytes, frame_type: int, flags: int, seq_no: int) -> bytes:
        return b"aeromesh-sync-v2|" + transcript_hash + struct.pack(">BBQ", frame_type, flags, seq_no)

    async def send_frame(
        self,
        frame_type: int,
        payload: bytes,
        *,
        is_final: bool = False,
        timeout: float = SYNC_IO_TIMEOUT,
    ) -> None:
        if self._closed:
            raise ConnectionError("EncryptedSyncStream is closed.")
        flags = FLAG_FINAL if is_final else FLAG_NONE
        seq_no = self._send_seq
        nonce = self._tx_dir + struct.pack(">Q", seq_no)
        aad = self._build_aad(bytes(self._transcript_hash), frame_type, flags, seq_no)

        if self._tx_aead is not None:
            ciphertext = self._tx_aead.encrypt(nonce, payload, aad)
        else:
            ciphertext = _py_aead_seal(bytes(self._tx_key), nonce, aad, payload)

        if len(ciphertext) > SYNC_MAX_AEAD_FRAME_BYTES:
            raise ValueError("Outgoing sync AEAD frame exceeds hard ceiling.")

        header = _FRAME_HEADER_STRUCT.pack(frame_type, flags, seq_no, len(ciphertext))
        self._writer.write(header + ciphertext)
        await asyncio.wait_for(self._writer.drain(), timeout=timeout)
        self._send_seq += 1

    async def send_json(
        self,
        frame_type: int,
        obj: dict,
        *,
        is_final: bool = False,
        timeout: float = SYNC_IO_TIMEOUT,
    ) -> None:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        await self.send_frame(frame_type, raw, is_final=is_final, timeout=timeout)

    async def recv_frame(
        self,
        expected_types: Optional[Tuple[int, ...]] = None,
        *,
        timeout: float = SYNC_IO_TIMEOUT,
    ) -> Tuple[int, int, bytes]:
        if self._closed:
            raise ConnectionError("EncryptedSyncStream is closed.")
        try:
            hdr_bytes = await asyncio.wait_for(
                self._reader.readexactly(_FRAME_HEADER_STRUCT.size), timeout=timeout
            )
        except asyncio.IncompleteReadError as exc:
            await self.close()
            raise SyncIntegrityError(
                "Connection closed or truncated mid-stream before authenticated EOF."
            ) from exc
        except Exception:
            await self.close()
            raise

        frame_type, flags, seq_no, ct_len = _FRAME_HEADER_STRUCT.unpack(hdr_bytes)
        if ct_len < 16 or ct_len > SYNC_MAX_AEAD_FRAME_BYTES:
            await self.close()
            raise SyncIntegrityError(
                f"Sync frame length {ct_len} violates AEAD bounds (16..{SYNC_MAX_AEAD_FRAME_BYTES})."
            )
        if seq_no != self._recv_seq:
            await self.close()
            raise SyncIntegrityError(
                f"Sync stream sequence mismatch (got {seq_no}, expected {self._recv_seq})."
            )

        try:
            ciphertext = await asyncio.wait_for(self._reader.readexactly(ct_len), timeout=timeout)
        except asyncio.IncompleteReadError as exc:
            await self.close()
            raise SyncIntegrityError("Truncated encrypted sync frame body.") from exc
        except Exception:
            await self.close()
            raise

        nonce = self._rx_dir + struct.pack(">Q", seq_no)
        aad = self._build_aad(bytes(self._transcript_hash), frame_type, flags, seq_no)
        try:
            if self._rx_aead is not None:
                plaintext = self._rx_aead.decrypt(nonce, ciphertext, aad)
            else:
                plaintext = _py_aead_open(bytes(self._rx_key), nonce, aad, ciphertext)
        except (_CryptoInvalidTag, Exception) as exc:
            await self.close()
            raise SyncIntegrityError(
                "AEAD authentication failed (InvalidTag) on sync frame."
            ) from exc

        self._recv_seq += 1

        if frame_type == FRAME_ERROR:
            try:
                err_obj = json.loads(plaintext.decode("utf-8"))
                msg = str(err_obj.get("error") or "Peer aborted sync transfer.")
                code = str(err_obj.get("code") or "")
            except Exception:
                msg = "Peer aborted sync transfer."
                code = ""
            await self.close()
            if code == "sync_auth_failed":
                raise SyncAuthError(msg, code=code)
            raise SyncIntegrityError(msg, code=code or "sync_integrity_failed")

        if expected_types is not None and frame_type not in expected_types:
            await self.close()
            raise SyncIntegrityError(
                f"Unexpected sync frame type {frame_type}; expected {expected_types}."
            )
        return frame_type, flags, plaintext

    async def recv_json(
        self,
        expected_types: Optional[Tuple[int, ...]] = None,
        *,
        timeout: float = SYNC_IO_TIMEOUT,
    ) -> Tuple[int, int, dict]:
        frame_type, flags, pt = await self.recv_frame(expected_types, timeout=timeout)
        try:
            obj = json.loads(pt.decode("utf-8"))
        except Exception as exc:
            await self.close()
            raise SyncIntegrityError("Malformed encrypted JSON sync payload.") from exc
        if not isinstance(obj, dict):
            await self.close()
            raise SyncIntegrityError("Encrypted sync JSON frame must be an object.")
        return frame_type, flags, obj

    def force_abort(self) -> None:
        """Synchronously wipe session keys and close transport on rotation/cancel."""
        if self._closed:
            return
        self._closed = True
        for buf in (self._tx_key, self._rx_key, self._transcript_hash):
            for i in range(len(buf)):
                buf[i] = 0
        self._tx_aead = None
        self._rx_aead = None
        try:
            self._writer.close()
        except Exception:
            pass

    async def close(self) -> None:
        was_closed = self._closed
        self.force_abort()
        if was_closed:
            return
        try:
            await self._writer.wait_closed()
        except Exception:
            pass


async def _read_json_line(reader: asyncio.StreamReader, timeout: float = SYNC_IO_TIMEOUT) -> dict:
    raw = await asyncio.wait_for(reader.readline(), timeout=timeout)
    if not raw:
        raise ConnectionError("Peer closed sync connection.")
    if len(raw) > SYNC_MAX_LINE_BYTES:
        raise ValueError("Sync control frame exceeded maximum length.")
    obj = json.loads(raw.decode("utf-8").strip())
    if not isinstance(obj, dict):
        raise ValueError("Malformed sync JSON frame.")
    return obj


async def _write_json_line(
    writer: asyncio.StreamWriter, payload: dict, timeout: float = SYNC_IO_TIMEOUT
) -> None:
    raw = (json.dumps(payload) + "\n").encode("utf-8")
    writer.write(raw)
    await asyncio.wait_for(writer.drain(), timeout=timeout)


def _validate_transfer_metadata(meta: dict, expected_filename: str) -> Tuple[str, int, str]:
    fname = str(meta.get("filename") or "").strip()
    if fname != expected_filename:
        raise SyncIntegrityError(
            f"Metadata filename mismatch ('{fname}' != '{expected_filename}')."
        )
    try:
        total_bytes = int(meta.get("total_bytes"))
    except (TypeError, ValueError) as exc:
        raise SyncIntegrityError("Invalid total_bytes in sync metadata.") from exc
    if total_bytes < 24 or total_bytes > SYNC_MAX_MODEL_BYTES:
        raise SyncIntegrityError(f"Out-of-bounds total_bytes {total_bytes} in sync metadata.")
    sha256_hex = str(meta.get("sha256") or "").strip().lower()
    if not _HEX64_RE.fullmatch(sha256_hex):
        raise SyncIntegrityError("Invalid SHA-256 digest in sync metadata.")
    return fname, total_bytes, sha256_hex


async def send_model_stream(
    stream: EncryptedSyncStream,
    safe_name: str,
    resolved_path: str,
    *,
    check_abort: Optional[Callable[[], None]] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
    await_meta_ack: bool = True,
) -> dict:
    """
    Stream a local GGUF model inside an EncryptedSyncStream:
      METADATA -> optional ACK -> DATA chunks -> COMMIT(FINAL) -> ACK.
    Protects against sender TOCTOU by hashing exact bytes read from the open fd.
    """
    initial_sha256 = await asyncio.to_thread(compute_file_sha256, resolved_path)
    with open(resolved_path, "rb") as f:
        st = os.fstat(f.fileno())
        total_bytes = int(st.st_size)
        header = f.read(24)
        if len(header) < 24 or header[:4] != b"GGUF":
            raise SyncIntegrityError(f"Local file '{safe_name}' does not have valid GGUF magic.")
        f.seek(0)

        await stream.send_json(
            FRAME_METADATA,
            {
                "filename": safe_name,
                "total_bytes": total_bytes,
                "sha256": initial_sha256,
            },
        )

        if await_meta_ack:
            _, _, ack = await stream.recv_json((FRAME_ACK, FRAME_ERROR))
            if not ack.get("ok"):
                raise SyncIntegrityError(ack.get("error") or "Receiver rejected transfer metadata.")
            if ack.get("already_synced"):
                return {
                    "already_synced": True,
                    "total_bytes": total_bytes,
                    "sha256": initial_sha256,
                }

        stream_hasher = hashlib.sha256()
        sent = 0
        while sent < total_bytes:
            if check_abort is not None:
                check_abort()
            to_read = min(SYNC_CHUNK_BYTES, total_bytes - sent)
            chunk = await asyncio.to_thread(f.read, to_read)
            if not chunk:
                raise SyncIntegrityError(
                    f"Source file '{safe_name}' truncated mid-read ({sent}/{total_bytes} bytes)."
                )
            stream_hasher.update(chunk)
            await stream.send_frame(FRAME_DATA, chunk, is_final=False)
            sent += len(chunk)
            if on_progress is not None:
                on_progress(sent, total_bytes)

        # Verify file neither shrunk, grew, nor mutated during streaming (TOCTOU defense).
        extra = await asyncio.to_thread(f.read, 1)
        if extra or sent != total_bytes:
            await stream.send_json(
                FRAME_ERROR,
                {"code": "sync_integrity_failed", "error": "Source file mutated during transfer."},
                is_final=True,
            )
            raise SyncIntegrityError("Source file size changed mid-transfer.")

        streamed_sha256 = stream_hasher.hexdigest()
        if not hmac.compare_digest(streamed_sha256, initial_sha256):
            await stream.send_json(
                FRAME_ERROR,
                {"code": "sync_integrity_failed", "error": "Source file SHA-256 mutated mid-transfer."},
                is_final=True,
            )
            raise SyncIntegrityError("Source file digest changed mid-transfer.")

    await stream.send_json(
        FRAME_COMMIT,
        {
            "filename": safe_name,
            "total_bytes": total_bytes,
            "sha256": streamed_sha256,
        },
        is_final=True,
    )

    _, _, final_ack = await stream.recv_json((FRAME_ACK, FRAME_ERROR), timeout=30.0)
    if not final_ack.get("ok"):
        raise SyncIntegrityError(final_ack.get("error") or "Receiver verification failed.")
    return {
        "already_synced": False,
        "total_bytes": total_bytes,
        "sha256": streamed_sha256,
        "ack": final_ack,
    }


async def receive_and_publish_model(
    stream: EncryptedSyncStream,
    expected_filename: str,
    primary_dir: str,
    *,
    allow_already_synced_skip: bool = True,
    send_meta_ack: bool = True,
    check_abort: Optional[Callable[[], None]] = None,
    on_metadata: Optional[Callable[[int, str], None]] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> dict:
    """
    Shared receiver verification & atomic publication pipeline for both PUSH and PULL:
      1. Read encrypted METADATA -> validate filename, total_bytes, 64-hex sha256.
      2. Check disk space and optional full-SHA256 dedup before staging.
      3. Stream decrypted DATA chunks into private `.aeromesh-sync-<uuid>.part`,
         incrementally hashing every byte and verifying GGUF header on initial bytes.
      4. Require encrypted COMMIT with FLAG_FINAL; reject early EOF/truncation.
      5. Assert exact byte count + constant-time sha256 match against BOTH METADATA & COMMIT.
      6. Flush + os.fsync() staging file, close it, atomically publish via os.replace.
      7. Unlink staging file in finally on any failure so partial/corrupt files never persist.
    """
    target_path = confined_target_path(expected_filename, primary_dir)
    staging_name = f"{SYNC_PART_PREFIX}{uuid.uuid4().hex}{SYNC_PART_SUFFIX}"
    staging_path = os.path.join(os.path.dirname(target_path), staging_name)
    staging_file = None
    published = False

    try:
        _, _, meta = await stream.recv_json((FRAME_METADATA, FRAME_ERROR))
        _, total_bytes, meta_sha256 = _validate_transfer_metadata(meta, expected_filename)

        if on_metadata is not None:
            on_metadata(total_bytes, meta_sha256)

        if allow_already_synced_skip and os.path.isfile(target_path):
            try:
                existing_info = await asyncio.to_thread(inspect_gguf_file, target_path)
                if (
                    existing_info.get("gguf_valid")
                    and int(existing_info.get("size_bytes") or 0) == total_bytes
                    and hmac.compare_digest(
                        str(existing_info.get("sha256") or ""), meta_sha256
                    )
                ):
                    if send_meta_ack:
                        await stream.send_json(
                            FRAME_ACK,
                            {
                                "ok": True,
                                "already_synced": True,
                                "sha256": meta_sha256,
                                "total_bytes": total_bytes,
                            },
                            is_final=True,
                        )
                    published = True
                    return {
                        "already_synced": True,
                        "total_bytes": total_bytes,
                        "sha256": meta_sha256,
                    }
            except Exception:
                pass

        try:
            free_bytes = shutil.disk_usage(os.path.dirname(target_path)).free
        except Exception:
            free_bytes = total_bytes + (64 * 1024 * 1024)
        if free_bytes < total_bytes + (16 * 1024 * 1024):
            err_msg = (
                f"Not enough free disk space ({format_bytes(free_bytes)} free, need {format_bytes(total_bytes)})."
            )
            if send_meta_ack:
                try:
                    await stream.send_json(FRAME_ERROR, {"code": "disk_full", "error": err_msg}, is_final=True)
                except Exception:
                    pass
            raise RuntimeError(err_msg)

        if send_meta_ack:
            await stream.send_json(FRAME_ACK, {"ok": True, "already_synced": False})

        fd = os.open(staging_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        staging_file = os.fdopen(fd, "wb")

        stream_hasher = hashlib.sha256()
        received = 0
        header_buf = bytearray()
        gguf_checked = False
        commit_obj: Optional[dict] = None

        while True:
            if check_abort is not None:
                check_abort()
            frame_type, flags, payload = await stream.recv_frame((FRAME_DATA, FRAME_COMMIT, FRAME_ERROR))

            if frame_type == FRAME_COMMIT:
                if (flags & FLAG_FINAL) == 0:
                    raise SyncIntegrityError("COMMIT frame missing FINAL flag.")
                try:
                    parsed = json.loads(payload.decode("utf-8"))
                except Exception as exc:
                    raise SyncIntegrityError("Malformed COMMIT JSON payload.") from exc
                if not isinstance(parsed, dict):
                    raise SyncIntegrityError("COMMIT frame must contain a JSON object.")
                commit_obj = parsed
                break

            # FRAME_DATA
            if not payload:
                continue
            if received + len(payload) > total_bytes:
                raise SyncIntegrityError(
                    f"Received bytes exceed declared total_bytes ({received + len(payload)} > {total_bytes})."
                )
            if not gguf_checked:
                need = max(0, 24 - len(header_buf))
                header_buf.extend(payload[:need])
                if len(header_buf) >= 4 and bytes(header_buf[:4]) != b"GGUF":
                    raise SyncIntegrityError("Invalid GGUF header magic in transferred model.")
                if len(header_buf) >= 24:
                    gguf_checked = True

            await asyncio.to_thread(staging_file.write, payload)
            stream_hasher.update(payload)
            received += len(payload)
            if on_progress is not None:
                on_progress(received, total_bytes)

        if commit_obj is None:
            raise SyncIntegrityError("Transfer terminated without authenticated COMMIT frame.")

        _, commit_bytes, commit_sha256 = _validate_transfer_metadata(commit_obj, expected_filename)
        if not gguf_checked or bytes(header_buf[:4]) != b"GGUF":
            raise SyncIntegrityError("Received file is missing a valid 24-byte GGUF header.")
        if received != total_bytes or commit_bytes != total_bytes:
            raise SyncIntegrityError(
                f"Transferred size mismatch (received={received}, meta={total_bytes}, commit={commit_bytes})."
            )

        computed_sha256 = stream_hasher.hexdigest()
        if not hmac.compare_digest(computed_sha256, meta_sha256) or not hmac.compare_digest(
            computed_sha256, commit_sha256
        ):
            raise SyncIntegrityError("Integrity check failed on received GGUF file (SHA-256 mismatch).")

        def _flush_and_fsync() -> None:
            staging_file.flush()
            os.fsync(staging_file.fileno())

        await asyncio.to_thread(_flush_and_fsync)
        staging_file.close()
        staging_file = None

        os.replace(staging_path, target_path)
        published = True
        # Refresh SHA-256 / info cache for the newly published model cleanly.
        try:
            st_pub = os.stat(target_path)
            _SHA256_CACHE[os.path.realpath(target_path)] = (
                int(st_pub.st_size),
                int(st_pub.st_mtime_ns),
                int(getattr(st_pub, "st_ino", 0) or 0),
                computed_sha256,
            )
            _GGUF_INFO_CACHE.pop(os.path.realpath(target_path), None)
        except Exception:
            pass

        await stream.send_json(
            FRAME_ACK,
            {
                "ok": True,
                "verified": True,
                "sha256": computed_sha256,
                "total_bytes": total_bytes,
            },
            is_final=True,
        )
        return {
            "already_synced": False,
            "total_bytes": total_bytes,
            "sha256": computed_sha256,
        }
    finally:
        if staging_file is not None:
            try:
                staging_file.close()
            except Exception:
                pass
        if not published and os.path.exists(staging_path):
            try:
                os.unlink(staging_path)
            except OSError:
                pass


# ============================================================================
# AUTHENTICATED & ENCRYPTED SYNC DAEMON (:50054, aeromesh-sync-v2)
# ============================================================================
class PeerModelSyncServer:
    """
    Background TCP daemon answering authenticated + AEAD-encrypted model checks
    (`manifest`) and GGUF transfers (`pull` / `push`) over `aeromesh-sync-v2`.
    """

    def __init__(
        self,
        get_secret: Callable[[], str],
        get_models_dirs: Callable[[], List[str]],
        get_primary_dir: Callable[[], str],
        get_node_meta: Callable[[], dict],
    ):
        self._get_secret = get_secret
        self._get_models_dirs = get_models_dirs
        self._get_primary_dir = get_primary_dir
        self._get_node_meta = get_node_meta
        self.server: Optional[asyncio.AbstractServer] = None
        self.port: int = DEFAULT_SYNC_PORT
        self.bind_host: str = "0.0.0.0"
        self.transport_scope: str = "lan"
        self.active: bool = False
        self._key_epoch: int = 1
        self._active_streams: Dict[EncryptedSyncStream, int] = {}
        self._active_writers: Dict[asyncio.StreamWriter, int] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    async def start(
        self,
        bind_host: Optional[str] = None,
        port: int = DEFAULT_SYNC_PORT,
        ts_ip: str = "",
    ) -> int:
        if self.active and self.server is not None:
            return self.port
        meta = self._get_node_meta() or {}
        effective_ts = ts_ip or str(meta.get("tailscale_ip") or "")
        requested = bind_host if bind_host is not None else "0.0.0.0"
        resolved_bind, scope = resolve_sync_bind_host(requested, effective_ts)
        self._loop = asyncio.get_running_loop()
        self.server = await asyncio.start_server(self._handle_client, resolved_bind, port)
        sockets = self.server.sockets or []
        self.port = int(sockets[0].getsockname()[1]) if sockets else port
        self.bind_host = resolved_bind
        self.transport_scope = scope
        self.active = True
        logger.info(
            "PeerModelSyncServer started (protocol=%s, bind=%s:%s, transport_scope=%s)",
            SYNC_PROTOCOL_VERSION,
            self.bind_host,
            self.port,
            self.transport_scope,
        )
        return self.port

    async def revoke_active_sessions(self) -> int:
        """Increment key epoch and immediately terminate all active sync sessions."""
        self._key_epoch += 1
        revoked = 0
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        for stream in list(self._active_streams.keys()):
            revoked += 1
            try:
                if self._loop is not None and running_loop is not self._loop and not self._loop.is_closed():
                    self._loop.call_soon_threadsafe(stream.force_abort)
                else:
                    stream.force_abort()
            except Exception:
                pass

        for w in list(self._active_writers.keys()):
            if w not in {getattr(s, "_writer", None) for s in self._active_streams}:
                revoked += 1
            try:
                if self._loop is not None and running_loop is not self._loop and not self._loop.is_closed():
                    self._loop.call_soon_threadsafe(w.close)
                else:
                    w.close()
            except Exception:
                pass
        return revoked

    async def stop(self) -> None:
        self.active = False
        await self.revoke_active_sessions()
        if self.server is not None:
            try:
                self.server.close()
                await self.server.wait_closed()
            except Exception:
                pass
            self.server = None

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        stream: Optional[EncryptedSyncStream] = None
        try:
            session_epoch = self._key_epoch
            self._active_writers[writer] = session_epoch
            secret = str(self._get_secret() or "").strip()
            if not secret:
                await _write_json_line(
                    writer,
                    {
                        "ok": False,
                        "protocol": SYNC_PROTOCOL_VERSION,
                        "version": SYNC_PROTOCOL_NUM_VERSION,
                        "code": "sync_auth_failed",
                        "error": "Cluster secret not configured on peer.",
                    },
                )
                return

            server_nonce = secrets.token_bytes(16)
            meta = self._get_node_meta() or {}
            await _write_json_line(
                writer,
                {
                    "ok": True,
                    "protocol": SYNC_PROTOCOL_VERSION,
                    "version": SYNC_PROTOCOL_NUM_VERSION,
                    "server_nonce": server_nonce.hex(),
                    "node_name": meta.get("node_name", "AeroMesh-Node"),
                    "cluster_fingerprint": meta.get("cluster_fingerprint", "UNSET"),
                    "transport_scope": self.transport_scope,
                },
            )

            req = await _read_json_line(reader)
            try:
                req_ver = int(req.get("version") or 0)
            except (TypeError, ValueError):
                req_ver = 0
            req_proto = str(req.get("protocol") or "").strip()
            if req_ver != SYNC_PROTOCOL_NUM_VERSION or req_proto != SYNC_PROTOCOL_VERSION:
                await _write_json_line(
                    writer,
                    {
                        "ok": False,
                        "protocol": SYNC_PROTOCOL_VERSION,
                        "version": SYNC_PROTOCOL_NUM_VERSION,
                        "code": "unsupported_sync_protocol",
                        "error": "unsupported_sync_protocol: Model Sync v2 (AEAD) is required; upgrade peer.",
                    },
                )
                return

            op = str(req.get("op", "")).strip()
            raw_filename = str(req.get("filename", "")).strip()
            if op == "manifest":
                norm_filename = ""
            elif op in ("pull", "push"):
                try:
                    norm_filename = validate_gguf_filename(raw_filename)
                except ValueError as exc:
                    await _write_json_line(writer, {"ok": False, "code": "bad_request", "error": str(exc)})
                    return
            else:
                await _write_json_line(writer, {"ok": False, "code": "bad_request", "error": f"Unknown sync op '{op}'."})
                return

            try:
                client_nonce = bytes.fromhex(str(req.get("client_nonce", "")))
                client_tag = bytes.fromhex(str(req.get("auth_tag", "")))
            except ValueError:
                await _write_json_line(
                    writer, {"ok": False, "code": "sync_auth_failed", "error": "Malformed auth fields."}
                )
                return

            if len(client_nonce) != 16 or len(client_tag) != 32:
                await _write_json_line(
                    writer, {"ok": False, "code": "sync_auth_failed", "error": "Invalid auth parameters."}
                )
                return

            # Re-read live secret before verification so recent rotations apply immediately.
            live_secret = str(self._get_secret() or "").strip()
            if not live_secret or self._key_epoch != session_epoch:
                await _write_json_line(
                    writer, {"ok": False, "code": "sync_auth_failed", "error": "Sync session invalidated."}
                )
                return

            expected = compute_sync_auth_tag(live_secret, server_nonce, client_nonce, op, norm_filename)
            if not hmac.compare_digest(expected, client_tag):
                await _write_json_line(
                    writer,
                    {
                        "ok": False,
                        "code": "sync_auth_failed",
                        "error": "Cluster secret mismatch — re-pair this node in the Cluster tab.",
                    },
                )
                return

            server_tag = compute_sync_server_tag(
                live_secret, server_nonce, client_nonce, op, norm_filename
            ).hex()
            await _write_json_line(
                writer,
                {
                    "ok": True,
                    "protocol": SYNC_PROTOCOL_VERSION,
                    "version": SYNC_PROTOCOL_NUM_VERSION,
                    "server_tag": server_tag,
                },
            )

            transcript_hash = compute_sync_transcript_hash(
                op, norm_filename, server_nonce, client_nonce
            )
            stream = EncryptedSyncStream(
                reader, writer, live_secret, transcript_hash, is_client=False
            )
            self._active_streams[stream] = session_epoch

            def _check_not_revoked() -> None:
                if self._key_epoch != session_epoch:
                    raise SyncAuthError("Sync session revoked due to cluster key rotation.")

            if op == "manifest":
                models = await asyncio.to_thread(build_local_model_manifest, self._get_models_dirs())
                primary_dir = self._get_primary_dir()
                os.makedirs(primary_dir, exist_ok=True)
                try:
                    disk_free = int(shutil.disk_usage(primary_dir).free)
                except Exception:
                    disk_free = 0
                await stream.send_json(
                    FRAME_MANIFEST_RESP,
                    {
                        "ok": True,
                        "protocol": SYNC_PROTOCOL_VERSION,
                        "protocol_version": SYNC_PROTOCOL_NUM_VERSION,
                        "transport_scope": self.transport_scope,
                        "node_name": meta.get("node_name", "AeroMesh-Node"),
                        "gpu": meta.get("gpu", "GPU / CPU"),
                        "vram_total_mb": int(meta.get("vram_total_mb") or 0),
                        "vram_free_mb": int(meta.get("vram_free_mb") or 0),
                        "ram_total_mb": int(meta.get("ram_total_mb") or 0),
                        "ram_available_mb": int(meta.get("ram_available_mb") or 0),
                        "wifi_ip": meta.get("wifi_ip", ""),
                        "tailscale_ip": meta.get("tailscale_ip", ""),
                        "cluster_fingerprint": meta.get("cluster_fingerprint", "UNSET"),
                        "sync_port": self.port,
                        "disk_free_bytes": disk_free,
                        "disk_free_label": format_bytes(disk_free),
                        "models": models,
                    },
                    is_final=True,
                )
                return

            if op == "pull":
                resolved = resolve_confined_gguf(norm_filename, self._get_models_dirs())
                if not resolved:
                    await stream.send_json(
                        FRAME_ERROR,
                        {"code": "not_found", "error": f"Model '{norm_filename}' not found on peer."},
                        is_final=True,
                    )
                    return
                await send_model_stream(
                    stream,
                    norm_filename,
                    resolved,
                    check_abort=_check_not_revoked,
                    await_meta_ack=True,
                )
                return

            if op == "push":
                primary_dir = self._get_primary_dir()
                await receive_and_publish_model(
                    stream,
                    norm_filename,
                    primary_dir,
                    allow_already_synced_skip=True,
                    send_meta_ack=True,
                    check_abort=_check_not_revoked,
                )
                return
        except Exception:
            pass
        finally:
            if stream is not None:
                self._active_streams.pop(stream, None)
                await stream.close()
            self._active_writers.pop(writer, None)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


# ============================================================================
# AUTHENTICATED PEER SYNC CLIENT + MULTI-NODE MODEL MATRIX + JOB MANAGER
# ============================================================================
async def _open_authenticated_sync_channel(
    host: str,
    port: int,
    secret: str,
    op: str,
    filename: str = "",
    timeout: float = SYNC_CONNECT_TIMEOUT,
) -> EncryptedSyncStream:
    if not secret:
        raise SyncAuthError("Cluster secret is not configured. Pair nodes first.")

    safe_host, safe_port = validate_peer_host(f"{host}:{port}", default_port=DEFAULT_SYNC_PORT)
    norm_filename = validate_gguf_filename(filename) if op in ("pull", "push") else ""
    reader, writer = await asyncio.wait_for(asyncio.open_connection(safe_host, safe_port), timeout=timeout)
    try:
        hello = await _read_json_line(reader, timeout=timeout)
        try:
            srv_ver = int(hello.get("version") or 0)
        except (TypeError, ValueError):
            srv_ver = 0
        if srv_ver != SYNC_PROTOCOL_NUM_VERSION or str(hello.get("protocol") or "") != SYNC_PROTOCOL_VERSION:
            raise SyncProtocolError(
                "unsupported_sync_protocol: Peer is using an incompatible legacy sync protocol; upgrade peer to v2."
            )
        if not hello.get("ok"):
            code = str(hello.get("code") or "")
            msg = str(hello.get("error") or "Peer rejected sync handshake.")
            if code == "sync_auth_failed":
                raise SyncAuthError(msg, code=code)
            raise RuntimeError(msg)

        server_nonce = bytes.fromhex(str(hello.get("server_nonce", "")))
        if len(server_nonce) != 16:
            raise SyncProtocolError("Invalid peer nonce.")

        client_nonce = secrets.token_bytes(16)
        auth_tag = compute_sync_auth_tag(secret, server_nonce, client_nonce, op, norm_filename)
        await _write_json_line(
            writer,
            {
                "protocol": SYNC_PROTOCOL_VERSION,
                "version": SYNC_PROTOCOL_NUM_VERSION,
                "op": op,
                "filename": norm_filename,
                "client_nonce": client_nonce.hex(),
                "auth_tag": auth_tag.hex(),
            },
            timeout=SYNC_IO_TIMEOUT,
        )

        resp = await _read_json_line(reader, timeout=SYNC_IO_TIMEOUT)
        if not resp.get("ok"):
            code = str(resp.get("code") or "")
            msg = str(resp.get("error") or "Peer denied sync request.")
            if code == "unsupported_sync_protocol":
                raise SyncProtocolError(msg, code=code)
            if code in ("sync_auth_failed", "auth_mismatch"):
                raise SyncAuthError(msg, code="sync_auth_failed")
            raise RuntimeError(msg)

        if int(resp.get("version") or 0) != SYNC_PROTOCOL_NUM_VERSION or str(resp.get("protocol") or "") != SYNC_PROTOCOL_VERSION:
            raise SyncProtocolError("unsupported_sync_protocol: Peer failed v2 negotiation.")

        srv_tag_hex = str(resp.get("server_tag", ""))
        expected_srv = compute_sync_server_tag(secret, server_nonce, client_nonce, op, norm_filename)
        if not srv_tag_hex or not hmac.compare_digest(expected_srv, bytes.fromhex(srv_tag_hex)):
            raise SyncAuthError("Mutual peer verification failed.")

        transcript_hash = compute_sync_transcript_hash(op, norm_filename, server_nonce, client_nonce)
        return EncryptedSyncStream(
            reader, writer, secret, transcript_hash, is_client=True
        )
    except Exception:
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass
        raise


async def fetch_peer_manifest(
    host: str,
    port: int,
    secret: str,
    timeout: float = SYNC_CONNECT_TIMEOUT,
) -> dict:
    t0 = time.perf_counter()
    stream = await _open_authenticated_sync_channel(
        host=host,
        port=port,
        secret=secret,
        op="manifest",
        timeout=timeout,
    )
    try:
        _, flags, manifest = await stream.recv_json(
            (FRAME_MANIFEST_RESP, FRAME_ERROR), timeout=max(timeout, SYNC_IO_TIMEOUT)
        )
        if (flags & FLAG_FINAL) == 0:
            raise SyncIntegrityError("Manifest frame missing FINAL flag.")
        rtt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        manifest["rtt_ms"] = rtt_ms
        return manifest
    finally:
        await stream.close()


def _model_digest(entry: dict) -> str:
    return str(entry.get("sha256") or entry.get("fingerprint") or "").strip().lower()


def build_cluster_model_matrix(
    local_models: List[dict],
    peer_checks: List[dict],
    target_model: str = "",
) -> dict:
    """
    Pure comparison engine: computes per-model multi-node readiness across the
    local node and all queried peers using full-file SHA-256 digests.
    """
    local_by_name = {m["name"]: m for m in local_models if isinstance(m, dict) and m.get("name")}
    all_model_names = set(local_by_name.keys())
    if target_model:
        all_model_names.add(target_model)

    for pc in peer_checks:
        for m in pc.get("models") or []:
            if isinstance(m, dict) and m.get("name"):
                all_model_names.add(m["name"])

    matrix = []
    for name in sorted(all_model_names):
        local_m = local_by_name.get(name)
        node_states = []
        ready_peers = 0
        online_peers = 0
        missing_peers = []
        mismatch_peers = []
        pull_sources = []

        for pc in peer_checks:
            peer_id = pc.get("id", "")
            peer_name = pc.get("node_name") or pc.get("host") or "Peer"
            peer_host = pc.get("host", "")
            sync_port = int(pc.get("sync_port") or DEFAULT_SYNC_PORT)

            if pc.get("status") != "online":
                node_states.append(
                    {
                        "peer_id": peer_id,
                        "node_name": peer_name,
                        "host": peer_host,
                        "sync_port": sync_port,
                        "state": pc.get("status", "offline"),
                        "detail": pc.get("error") or "Peer sync daemon unreachable",
                    }
                )
                continue

            online_peers += 1
            peer_map = {
                m["name"]: m for m in (pc.get("models") or []) if isinstance(m, dict) and m.get("name")
            }
            pm = peer_map.get(name)

            if local_m and pm:
                local_digest = _model_digest(local_m)
                peer_digest = _model_digest(pm)
                if (
                    local_digest
                    and hmac.compare_digest(local_digest, peer_digest)
                    and local_m.get("size_bytes") == pm.get("size_bytes")
                ):
                    ready_peers += 1
                    node_states.append(
                        {
                            "peer_id": peer_id,
                            "node_name": peer_name,
                            "host": peer_host,
                            "sync_port": sync_port,
                            "state": "verified",
                            "size_label": pm.get("size_label", ""),
                            "sha256": peer_digest,
                            "fingerprint_short": pm.get("fingerprint_short", ""),
                            "detail": "Exact GGUF SHA-256 match",
                        }
                    )
                else:
                    mismatch_peers.append(peer_id)
                    node_states.append(
                        {
                            "peer_id": peer_id,
                            "node_name": peer_name,
                            "host": peer_host,
                            "sync_port": sync_port,
                            "state": "mismatch",
                            "size_label": pm.get("size_label", ""),
                            "sha256": peer_digest,
                            "fingerprint_short": pm.get("fingerprint_short", ""),
                            "detail": f"SHA-256 mismatch (peer {pm.get('fingerprint_short', '?')} vs local {local_m.get('fingerprint_short', '?')})",
                        }
                    )
            elif local_m and not pm:
                missing_peers.append(peer_id)
                node_states.append(
                    {
                        "peer_id": peer_id,
                        "node_name": peer_name,
                        "host": peer_host,
                        "sync_port": sync_port,
                        "state": "missing_on_peer",
                        "detail": "Missing on peer — ready to push over AEAD v2 sync",
                    }
                )
            elif not local_m and pm:
                pull_sources.append(
                    {
                        "peer_id": peer_id,
                        "node_name": peer_name,
                        "host": peer_host,
                        "sync_port": sync_port,
                        "size_bytes": pm.get("size_bytes", 0),
                        "size_label": pm.get("size_label", ""),
                        "sha256": _model_digest(pm),
                        "fingerprint_short": pm.get("fingerprint_short", ""),
                    }
                )
                node_states.append(
                    {
                        "peer_id": peer_id,
                        "node_name": peer_name,
                        "host": peer_host,
                        "sync_port": sync_port,
                        "state": "available_on_peer",
                        "size_label": pm.get("size_label", ""),
                        "sha256": _model_digest(pm),
                        "fingerprint_short": pm.get("fingerprint_short", ""),
                        "detail": "Available on peer — ready to pull to this PC",
                    }
                )
            else:
                node_states.append(
                    {
                        "peer_id": peer_id,
                        "node_name": peer_name,
                        "host": peer_host,
                        "sync_port": sync_port,
                        "state": "missing_everywhere",
                        "detail": "Not downloaded on either node yet",
                    }
                )

        if local_m and online_peers > 0 and ready_peers == online_peers:
            overall = "ready"
        elif local_m and mismatch_peers:
            overall = "mismatch"
        elif local_m and missing_peers:
            overall = "needs_sync"
        elif not local_m and pull_sources:
            overall = "missing_locally"
        elif peer_checks and online_peers == 0:
            overall = "peers_offline"
        else:
            overall = "local_only"

        entry = {
            "name": name,
            "local_present": bool(local_m),
            "size_bytes": local_m.get("size_bytes", 0) if local_m else (pull_sources[0]["size_bytes"] if pull_sources else 0),
            "size_label": local_m.get("size_label", "") if local_m else (pull_sources[0]["size_label"] if pull_sources else ""),
            "quant": local_m.get("quant", extract_quant_tag(name)) if local_m else extract_quant_tag(name),
            "sha256": _model_digest(local_m) if local_m else "",
            "fingerprint_short": local_m.get("fingerprint_short", "") if local_m else "",
            "overall_status": overall,
            "ready_peers": ready_peers,
            "online_peers": online_peers,
            "total_peers": len(peer_checks),
            "nodes": node_states,
            "pull_sources": pull_sources,
        }
        matrix.append(entry)

    selected_summary = None
    if target_model:
        for m in matrix:
            if m["name"] == target_model:
                selected_summary = m
                break

    return {
        "protocol": SYNC_PROTOCOL_VERSION,
        "protocol_version": SYNC_PROTOCOL_NUM_VERSION,
        "local_count": len(local_models),
        "peers": [
            {
                "id": pc.get("id", ""),
                "node_name": pc.get("node_name") or pc.get("host") or "Peer",
                "host": pc.get("host", ""),
                "worker_endpoint": pc.get("worker_endpoint", ""),
                "sync_port": int(pc.get("sync_port") or DEFAULT_SYNC_PORT),
                "status": pc.get("status", "offline"),
                "error": pc.get("error", ""),
                "error_code": pc.get("error_code", ""),
                "rtt_ms": pc.get("rtt_ms"),
                "gpu": pc.get("gpu", ""),
                "disk_free_label": pc.get("disk_free_label", ""),
                "disk_free_bytes": pc.get("disk_free_bytes", 0),
                "cluster_fingerprint": pc.get("cluster_fingerprint", ""),
                "transport_scope": pc.get("transport_scope", ""),
                "protocol_version": pc.get("protocol_version", SYNC_PROTOCOL_NUM_VERSION),
                "model_count": len(pc.get("models") or []),
            }
            for pc in peer_checks
        ],
        "models": matrix,
        "selected": selected_summary,
    }


class PeerSyncJobManager:
    """Tracks active and completed peer-to-peer GGUF transfers (push & pull) over AEAD v2."""

    def __init__(self):
        self._jobs: Dict[str, dict] = {}
        self._tasks: Dict[str, asyncio.Task] = {}
        self._cancel_flags: Dict[str, bool] = {}
        self._key_epoch: int = 1
        self._job_epochs: Dict[str, int] = {}
        self._active_streams: Dict[str, EncryptedSyncStream] = {}

    def revoke_active_transfers(self, reason: str = "Cluster key rotated.") -> int:
        """Advance epoch, cancel queued/active sync tasks, and close open encrypted streams."""
        self._key_epoch += 1
        revoked = 0
        for job_id, job in list(self._jobs.items()):
            if job.get("status") in ("queued", "syncing"):
                revoked += 1
                self._cancel_flags[job_id] = True
                stream = self._active_streams.get(job_id)
                if stream is not None:
                    stream.force_abort()
                task = self._tasks.get(job_id)
                if task and not task.done():
                    task.cancel()
                job["status"] = "cancelled"
                job["error_code"] = "sync_auth_failed"
                job["error"] = reason
                job["finished_at"] = time.time()
        return revoked

    def list_jobs(self) -> List[dict]:
        items = list(self._jobs.values())
        items.sort(key=lambda j: j.get("started_at", 0), reverse=True)
        return items[:25]

    def get_job(self, job_id: str) -> Optional[dict]:
        return self._jobs.get(job_id)

    def cancel_job(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if not job:
            return False
        self._cancel_flags[job_id] = True
        task = self._tasks.get(job_id)
        if task and not task.done():
            task.cancel()
        if job.get("status") in ("queued", "syncing"):
            job["status"] = "cancelled"
            job["error"] = "Cancelled by user."
        return True

    def start_push(
        self,
        peer_name: str,
        host: str,
        port: int,
        filename: str,
        local_path: str,
        secret: str,
        on_complete: Optional[Callable[[], None]] = None,
    ) -> dict:
        safe_name = validate_gguf_filename(filename)
        info = inspect_gguf_file(local_path)
        if not info["gguf_valid"]:
            raise ValueError(f"'{safe_name}' is not a valid GGUF file.")

        for cur in self._jobs.values():
            if (
                cur.get("status") in ("queued", "syncing")
                and cur.get("direction") == "push"
                and cur.get("filename") == safe_name
                and cur.get("peer_host") == host
            ):
                return dict(cur)

        job_id = f"sync-{uuid.uuid4().hex[:8]}"
        job = {
            "id": job_id,
            "protocol": SYNC_PROTOCOL_VERSION,
            "protocol_version": SYNC_PROTOCOL_NUM_VERSION,
            "direction": "push",
            "filename": safe_name,
            "peer_name": peer_name or host,
            "peer_host": host,
            "sync_port": port,
            "status": "queued",
            "percent": 0.0,
            "transferred_bytes": 0,
            "total_bytes": int(info["size_bytes"]),
            "transferred_label": "0.0 B",
            "total_label": info["size_label"],
            "resumed_from_bytes": 0,
            "speed_mbps": 0.0,
            "eta_seconds": None,
            "sha256": info["sha256"],
            "fingerprint_short": info["fingerprint_short"],
            "error_code": "",
            "error": "",
            "started_at": time.time(),
            "finished_at": None,
        }
        self._jobs[job_id] = job
        self._cancel_flags[job_id] = False
        self._job_epochs[job_id] = self._key_epoch
        self._tasks[job_id] = asyncio.create_task(
            self._run_push(job_id, host, port, safe_name, local_path, info, secret, on_complete)
        )
        return dict(job)

    def start_pull(
        self,
        peer_name: str,
        host: str,
        port: int,
        filename: str,
        primary_dir: str,
        secret: str,
        on_complete: Optional[Callable[[], None]] = None,
    ) -> dict:
        safe_name = validate_gguf_filename(filename)
        confined_target_path(safe_name, primary_dir)

        for cur in self._jobs.values():
            if (
                cur.get("status") in ("queued", "syncing")
                and cur.get("direction") == "pull"
                and cur.get("filename") == safe_name
                and cur.get("peer_host") == host
            ):
                return dict(cur)

        job_id = f"sync-{uuid.uuid4().hex[:8]}"
        job = {
            "id": job_id,
            "protocol": SYNC_PROTOCOL_VERSION,
            "protocol_version": SYNC_PROTOCOL_NUM_VERSION,
            "direction": "pull",
            "filename": safe_name,
            "peer_name": peer_name or host,
            "peer_host": host,
            "sync_port": port,
            "status": "queued",
            "percent": 0.0,
            "transferred_bytes": 0,
            "total_bytes": 0,
            "transferred_label": "0.0 B",
            "total_label": "Checking...",
            "resumed_from_bytes": 0,
            "speed_mbps": 0.0,
            "eta_seconds": None,
            "sha256": "",
            "fingerprint_short": "",
            "error_code": "",
            "error": "",
            "started_at": time.time(),
            "finished_at": None,
        }
        self._jobs[job_id] = job
        self._cancel_flags[job_id] = False
        self._job_epochs[job_id] = self._key_epoch
        self._tasks[job_id] = asyncio.create_task(
            self._run_pull(job_id, host, port, safe_name, primary_dir, secret, on_complete)
        )
        return dict(job)

    async def _run_push(
        self,
        job_id: str,
        host: str,
        port: int,
        filename: str,
        local_path: str,
        info: dict,
        secret: str,
        on_complete: Optional[Callable[[], None]],
    ) -> None:
        job = self._jobs[job_id]
        expected_epoch = self._job_epochs.get(job_id, self._key_epoch)
        stream: Optional[EncryptedSyncStream] = None
        try:
            job["status"] = "syncing"
            if self._key_epoch != expected_epoch:
                raise asyncio.CancelledError()
            stream = await _open_authenticated_sync_channel(
                host=host,
                port=port,
                secret=secret,
                op="push",
                filename=filename,
                timeout=6.0,
            )
            self._active_streams[job_id] = stream
            t_start = time.perf_counter()

            def _check_abort() -> None:
                if self._cancel_flags.get(job_id) or self._key_epoch != expected_epoch:
                    raise asyncio.CancelledError()

            def _on_progress(sent: int, total: int) -> None:
                elapsed = max(0.001, time.perf_counter() - t_start)
                speed_bps = sent / elapsed
                job["transferred_bytes"] = sent
                job["transferred_label"] = format_bytes(sent)
                job["percent"] = round((sent / max(1, total)) * 100.0, 1)
                job["speed_mbps"] = round(speed_bps / (1024 * 1024), 2)
                job["eta_seconds"] = int((total - sent) / speed_bps) if speed_bps > 1 else None

            res = await send_model_stream(
                stream,
                filename,
                local_path,
                check_abort=_check_abort,
                on_progress=_on_progress,
                await_meta_ack=True,
            )

            size_bytes = int(res["total_bytes"])
            job["transferred_bytes"] = size_bytes
            job["transferred_label"] = format_bytes(size_bytes)
            job["sha256"] = res["sha256"]
            job["fingerprint_short"] = res["sha256"][:12].upper()
            job["percent"] = 100.0
            job["eta_seconds"] = 0
            job["status"] = "completed"
            job["finished_at"] = time.time()
            if on_complete:
                on_complete()
        except asyncio.CancelledError:
            job["status"] = "cancelled"
            if not job["error"]:
                job["error"] = "Cancelled by user."
            job["finished_at"] = time.time()
        except Exception as exc:
            job["status"] = "error"
            job["error_code"] = getattr(exc, "code", "") or "sync_error"
            job["error"] = str(exc)
            job["finished_at"] = time.time()
        finally:
            self._active_streams.pop(job_id, None)
            if stream is not None:
                await stream.close()

    async def _run_pull(
        self,
        job_id: str,
        host: str,
        port: int,
        filename: str,
        primary_dir: str,
        secret: str,
        on_complete: Optional[Callable[[], None]],
    ) -> None:
        job = self._jobs[job_id]
        expected_epoch = self._job_epochs.get(job_id, self._key_epoch)
        stream: Optional[EncryptedSyncStream] = None
        try:
            job["status"] = "syncing"
            if self._key_epoch != expected_epoch:
                raise asyncio.CancelledError()
            stream = await _open_authenticated_sync_channel(
                host=host,
                port=port,
                secret=secret,
                op="pull",
                filename=filename,
                timeout=6.0,
            )
            self._active_streams[job_id] = stream
            t_start = time.perf_counter()

            def _check_abort() -> None:
                if self._cancel_flags.get(job_id) or self._key_epoch != expected_epoch:
                    raise asyncio.CancelledError()

            def _on_meta(total: int, sha256_hex: str) -> None:
                job["total_bytes"] = total
                job["total_label"] = format_bytes(total)
                job["sha256"] = sha256_hex
                job["fingerprint_short"] = sha256_hex[:12].upper()

            def _on_progress(received: int, total: int) -> None:
                elapsed = max(0.001, time.perf_counter() - t_start)
                speed_bps = received / elapsed
                job["transferred_bytes"] = received
                job["transferred_label"] = format_bytes(received)
                job["percent"] = round((received / max(1, total)) * 100.0, 1)
                job["speed_mbps"] = round(speed_bps / (1024 * 1024), 2)
                job["eta_seconds"] = int((total - received) / speed_bps) if speed_bps > 1 else None

            res = await receive_and_publish_model(
                stream,
                filename,
                primary_dir,
                allow_already_synced_skip=False,
                send_meta_ack=True,
                check_abort=_check_abort,
                on_metadata=_on_meta,
                on_progress=_on_progress,
            )

            size_bytes = int(res["total_bytes"])
            job["transferred_bytes"] = size_bytes
            job["transferred_label"] = format_bytes(size_bytes)
            job["sha256"] = res["sha256"]
            job["fingerprint_short"] = res["sha256"][:12].upper()
            job["percent"] = 100.0
            job["eta_seconds"] = 0
            job["status"] = "completed"
            job["finished_at"] = time.time()
            if on_complete:
                on_complete()
        except asyncio.CancelledError:
            job["status"] = "cancelled"
            if not job["error"]:
                job["error"] = "Cancelled by user."
            job["finished_at"] = time.time()
        except Exception as exc:
            job["status"] = "error"
            job["error_code"] = getattr(exc, "code", "") or "sync_error"
            job["error"] = str(exc)
            job["finished_at"] = time.time()
        finally:
            self._active_streams.pop(job_id, None)
            if stream is not None:
                await stream.close()
