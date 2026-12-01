"""
RFC 9382 SPAKE2-P256-SHA256-HKDF-HMAC + RFC 8439 ChaCha20-Poly1305 AEAD
for AeroMESH cluster pairing (aeromesh-pair-v2).

Byte-for-byte compatible with crates/aeromesh-core/src/pairing_pake.rs.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import struct
from typing import Optional

PAIR_PROTOCOL_V2 = "aeromesh-pair-v2"
PAIR_PROTOCOL_VERSION = 2
PAIR_MAX_FAILED_ATTEMPTS = 5
PAIR_SESSION_TTL_SECS = 180

PBKDF2_W_SALT = b"aeromesh-spake2-p256-w-v2"
PBKDF2_W_ITERS = 100_000

HKDF_INFO_CONFIRM_JOINER = b"aeromesh-pairing-v2-confirm-joiner"
HKDF_INFO_CONFIRM_HOST = b"aeromesh-pairing-v2-confirm-host"
HKDF_INFO_PAYLOAD_AEAD = b"aeromesh-pairing-v2-payload-aead"

# NIST P-256 domain parameters
P256_P = 0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF
P256_A = (P256_P - 3) % P256_P
P256_B = 0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B
P256_N = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551

P256_G = (
    0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
    0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5,
)

# RFC 9382 Section 4 standard P-256 blinding points M and N (uncompressed)
P256_M = (
    0x886E2F97ACE46E55BA9DD7242579F2993B64E16EF3DCAB95AFD497333D8FA12F,
    0x5FF355163E43CE224E0B0E65FF02AC8E5C7BE09419C785E0CA547D55A12E2D20,
)
P256_N_BLIND = (
    0xD8BBD6C639C62937B04D997F38C3770719C629D7014D49A24B4F98BAA1292B49,
    0x07D60AA6BFADE45008A636337F5168C64D9BD36034808CD564490B1E656EDBE7,
)


class PakeError(ValueError):
    """Raised on invalid SPAKE2 points, confirmation mismatch, or tampering."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _zero_bytearray(buf: Optional[bytearray]) -> None:
    if isinstance(buf, bytearray):
        for i in range(len(buf)):
            buf[i] = 0


def _inv_mod_p(x: int) -> int:
    # Fermat inversion uses fixed prime exponent P256_P - 2.
    return pow(x % P256_P, P256_P - 2, P256_P)


def _jac_double(pt: tuple[int, int, int]) -> tuple[int, int, int]:
    """Complete-style Jacobian point doubling on P-256 (a = -3)."""
    X1, Y1, Z1 = pt
    if Z1 == 0 or Y1 == 0:
        return (0, 1, 0)
    Z1Z1 = (Z1 * Z1) % P256_P
    Y1Y1 = (Y1 * Y1) % P256_P
    S = (4 * X1 * Y1Y1) % P256_P
    # M = 3*(X1^2 - Z1^4) when a = -3
    M = (3 * ((X1 - Z1Z1) % P256_P) * ((X1 + Z1Z1) % P256_P)) % P256_P
    X3 = (M * M - 2 * S) % P256_P
    Y3 = (M * ((S - X3) % P256_P) - 8 * Y1Y1 * Y1Y1) % P256_P
    Z3 = (2 * Y1 * Z1) % P256_P
    return (X3, Y3, Z3)


def _jac_add(pt1: tuple[int, int, int], pt2: tuple[int, int, int]) -> tuple[int, int, int]:
    """Jacobian point addition handling infinity and doubling safely."""
    X1, Y1, Z1 = pt1
    X2, Y2, Z2 = pt2
    if Z1 == 0:
        return pt2
    if Z2 == 0:
        return pt1
    Z1Z1 = (Z1 * Z1) % P256_P
    Z2Z2 = (Z2 * Z2) % P256_P
    U1 = (X1 * Z2Z2) % P256_P
    U2 = (X2 * Z1Z1) % P256_P
    S1 = (Y1 * Z2 * Z2Z2) % P256_P
    S2 = (Y2 * Z1 * Z1Z1) % P256_P
    H = (U2 - U1) % P256_P
    R = (S2 - S1) % P256_P
    if H == 0:
        if R == 0:
            return _jac_double(pt1)
        return (0, 1, 0)
    HH = (H * H) % P256_P
    HHH = (H * HH) % P256_P
    V = (U1 * HH) % P256_P
    X3 = (R * R - HHH - 2 * V) % P256_P
    Y3 = (R * ((V - X3) % P256_P) - S1 * HHH) % P256_P
    Z3 = (H * Z1 * Z2) % P256_P
    return (X3, Y3, Z3)


def _jac_to_affine(pt: tuple[int, int, int]) -> Optional[tuple[int, int]]:
    X, Y, Z = pt
    if Z == 0:
        return None
    zinv = _inv_mod_p(Z)
    zinv2 = (zinv * zinv) % P256_P
    zinv3 = (zinv2 * zinv) % P256_P
    return ((X * zinv2) % P256_P, (Y * zinv3) % P256_P)


def _point_add(
    p1: Optional[tuple[int, int]], p2: Optional[tuple[int, int]]
) -> Optional[tuple[int, int]]:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    return _jac_to_affine(_jac_add((p1[0], p1[1], 1), (p2[0], p2[1], 1)))


def _point_neg(pt: Optional[tuple[int, int]]) -> Optional[tuple[int, int]]:
    if pt is None:
        return None
    return (pt[0], (P256_P - pt[1]) % P256_P)


def _scalar_mul(k: int, pt: tuple[int, int]) -> Optional[tuple[int, int]]:
    """Fixed-step Montgomery ladder (256 iterations) over Jacobian coordinates."""
    k = k % P256_N
    if k == 0:
        return None
    r0 = (0, 1, 0)
    r1 = (pt[0], pt[1], 1)
    for bit_idx in range(255, -1, -1):
        bit = (k >> bit_idx) & 1
        sum_pt = _jac_add(r0, r1)
        dbl_0 = _jac_double(r0)
        dbl_1 = _jac_double(r1)
        if bit == 0:
            r0 = dbl_0
            r1 = sum_pt
        else:
            r0 = sum_pt
            r1 = dbl_1
    return _jac_to_affine(r0)


def encode_uncompressed_point(pt: Optional[tuple[int, int]]) -> bytes:
    if pt is None:
        raise PakeError("invalid_point", "Cannot encode point at infinity.")
    x, y = pt
    return b"\x04" + x.to_bytes(32, "big") + y.to_bytes(32, "big")


def validate_uncompressed_point(raw: bytes) -> tuple[int, int]:
    """Validate 65-byte uncompressed SEC1 P-256 point (on-curve, non-infinity, cofactor=1)."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) != 65 or raw[0] != 0x04:
        raise PakeError("invalid_point", "Malformed uncompressed P-256 point.")
    x = int.from_bytes(raw[1:33], "big")
    y = int.from_bytes(raw[33:65], "big")
    if x >= P256_P or y >= P256_P:
        raise PakeError("invalid_point", "P-256 coordinate out of field range.")
    if x == 0 and y == 0:
        raise PakeError("invalid_point", "Point at infinity is not allowed.")
    lhs = (y * y) % P256_P
    rhs = (pow(x, 3, P256_P) + P256_A * x + P256_B) % P256_P
    if lhs != rhs:
        raise PakeError("invalid_point", "Point does not lie on NIST P-256 curve.")
    return (x, y)


def pin_to_scalar(pin: str) -> int:
    """Derive a non-zero SPAKE2 scalar w in [1, n-1] from the pairing PIN."""
    cleaned = "".join(ch for ch in str(pin or "") if not ch.isspace())
    if not cleaned:
        raise PakeError("invalid_pin", "Pairing PIN must not be empty.")
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        cleaned.encode("utf-8"),
        PBKDF2_W_SALT,
        PBKDF2_W_ITERS,
        dklen=40,
    )
    return (int.from_bytes(dk, "big") % (P256_N - 1)) + 1


def hkdf_extract(salt: bytes, ikm: bytes) -> bytes:
    actual_salt = salt if salt else (b"\x00" * 32)
    return hmac.new(actual_salt, ikm, hashlib.sha256).digest()


def hkdf_expand(prk: bytes, info: bytes, length: int) -> bytes:
    if length <= 0 or length > 255 * 32:
        raise ValueError("Invalid HKDF output length")
    okm = bytearray()
    prev = b""
    counter = 1
    while len(okm) < length:
        prev = hmac.new(prk, prev + info + bytes([counter]), hashlib.sha256).digest()
        okm.extend(prev)
        counter += 1
    return bytes(okm[:length])


def hkdf_sha256(salt: bytes, ikm: bytes, info: bytes, length: int) -> bytes:
    prk = bytearray(hkdf_extract(salt, ikm))
    try:
        return hkdf_expand(bytes(prk), info, length)
    finally:
        _zero_bytearray(prk)


def _rotl32(v: int, c: int) -> int:
    return ((v << c) | (v >> (32 - c))) & 0xFFFFFFFF


def _quarter_round(st: list[int], a: int, b: int, c: int, d: int) -> None:
    st[a] = (st[a] + st[b]) & 0xFFFFFFFF
    st[d] = _rotl32(st[d] ^ st[a], 16)
    st[c] = (st[c] + st[d]) & 0xFFFFFFFF
    st[b] = _rotl32(st[b] ^ st[c], 12)
    st[a] = (st[a] + st[b]) & 0xFFFFFFFF
    st[d] = _rotl32(st[d] ^ st[a], 8)
    st[c] = (st[c] + st[d]) & 0xFFFFFFFF
    st[b] = _rotl32(st[b] ^ st[c], 7)


def _chacha20_block(key: bytes, counter: int, nonce: bytes) -> bytes:
    constants = (0x61707865, 0x3320646E, 0x79622D32, 0x6B206574)
    key_words = struct.unpack("<8I", key)
    nonce_words = struct.unpack("<3I", nonce)
    initial = list(constants) + list(key_words) + [counter & 0xFFFFFFFF] + list(nonce_words)
    working = list(initial)
    for _ in range(10):
        _quarter_round(working, 0, 4, 8, 12)
        _quarter_round(working, 1, 5, 9, 13)
        _quarter_round(working, 2, 6, 10, 14)
        _quarter_round(working, 3, 7, 11, 15)
        _quarter_round(working, 0, 5, 10, 15)
        _quarter_round(working, 1, 6, 11, 12)
        _quarter_round(working, 2, 7, 8, 13)
        _quarter_round(working, 3, 4, 9, 14)
    out = [(working[i] + initial[i]) & 0xFFFFFFFF for i in range(16)]
    return struct.pack("<16I", *out)


def _chacha20_xor(key: bytes, counter: int, nonce: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    offset = 0
    blk_ctr = counter
    while offset < len(data):
        ks = _chacha20_block(key, blk_ctr, nonce)
        chunk_len = min(64, len(data) - offset)
        for i in range(chunk_len):
            out[offset + i] = data[offset + i] ^ ks[i]
        offset += chunk_len
        blk_ctr += 1
    return bytes(out)


def _poly1305_mac(one_time_key: bytes, data: bytes) -> bytes:
    """RFC 8439 Section 2.5 Poly1305 one-time authenticator."""
    r = int.from_bytes(one_time_key[:16], "little")
    r &= 0x0FFFFFFC0FFFFFFC0FFFFFFC0FFFFFFF
    s = int.from_bytes(one_time_key[16:32], "little")
    prime = (1 << 130) - 5
    acc = 0
    for i in range(0, len(data), 16):
        block = data[i : i + 16]
        n = int.from_bytes(block + b"\x01", "little")
        acc = ((acc + n) * r) % prime
    tag = (acc + s) % (1 << 128)
    return tag.to_bytes(16, "little")


def _pad16(data: bytes) -> bytes:
    rem = len(data) % 16
    return b"" if rem == 0 else (b"\x00" * (16 - rem))


def chacha20_poly1305_seal(key: bytes, nonce: bytes, aad: bytes, plaintext: bytes) -> bytes:
    """RFC 8439 Section 2.8 AEAD encryption -> ciphertext || 16-byte tag."""
    if len(key) != 32 or len(nonce) != 12:
        raise PakeError("invalid_aead_params", "ChaCha20-Poly1305 requires 32B key and 12B nonce.")
    otk = bytearray(_chacha20_block(key, 0, nonce)[:32])
    try:
        ciphertext = _chacha20_xor(key, 1, nonce, plaintext)
        mac_data = (
            aad
            + _pad16(aad)
            + ciphertext
            + _pad16(ciphertext)
            + struct.pack("<QQ", len(aad), len(ciphertext))
        )
        tag = _poly1305_mac(bytes(otk), mac_data)
        return ciphertext + tag
    finally:
        _zero_bytearray(otk)


def chacha20_poly1305_open(
    key: bytes, nonce: bytes, aad: bytes, ciphertext_with_tag: bytes
) -> bytes:
    """RFC 8439 Section 2.8 AEAD decryption with constant-time Poly1305 verification."""
    if len(key) != 32 or len(nonce) != 12:
        raise PakeError("invalid_aead_params", "ChaCha20-Poly1305 requires 32B key and 12B nonce.")
    if len(ciphertext_with_tag) < 16:
        raise PakeError("aead_auth_failed", "Ciphertext truncated.")
    ciphertext = ciphertext_with_tag[:-16]
    received_tag = ciphertext_with_tag[-16:]
    otk = bytearray(_chacha20_block(key, 0, nonce)[:32])
    try:
        mac_data = (
            aad
            + _pad16(aad)
            + ciphertext
            + _pad16(ciphertext)
            + struct.pack("<QQ", len(aad), len(ciphertext))
        )
        expected_tag = _poly1305_mac(bytes(otk), mac_data)
        if not hmac.compare_digest(expected_tag, received_tag):
            raise PakeError("aead_auth_failed", "Payload authentication tag mismatch.")
        return _chacha20_xor(key, 1, nonce, ciphertext)
    finally:
        _zero_bytearray(otk)


def _len_prefixed(data: bytes) -> bytes:
    return struct.pack("<Q", len(data)) + data


def build_spake2_transcript(
    joiner_id: bytes,
    host_id: bytes,
    pa_bytes: bytes,
    pb_bytes: bytes,
    k_bytes: bytes,
    w_bytes: bytes,
) -> bytes:
    """RFC 9382 Section 3.3 transcript TT with 8-byte little-endian lengths."""
    return b"".join(
        (
            _len_prefixed(joiner_id),
            _len_prefixed(host_id),
            _len_prefixed(pa_bytes),
            _len_prefixed(pb_bytes),
            _len_prefixed(k_bytes),
            _len_prefixed(w_bytes),
        )
    )


def derive_rfc9382_confirmation(tt: bytes, aad: bytes = b"") -> dict[str, bytes]:
    """RFC 9382 Section 3.3 key schedule for KAT verification."""
    tt_hash = hashlib.sha256(tt).digest()
    ke = tt_hash[:16]
    ka = tt_hash[16:32]
    confirm_keys = hkdf_sha256(b"", ka, b"ConfirmationKeys" + aad, 32)
    kc_a = confirm_keys[:16]
    kc_b = confirm_keys[16:32]
    c_a = hmac.new(kc_a, tt, hashlib.sha256).digest()
    c_b = hmac.new(kc_b, tt, hashlib.sha256).digest()
    return {
        "tt_hash": tt_hash,
        "ke": ke,
        "ka": ka,
        "kc_a": kc_a,
        "kc_b": kc_b,
        "confirm_a": c_a,
        "confirm_b": c_b,
    }


def _derive_session_material(tt: bytes, session_id: bytes) -> dict[str, bytes]:
    tt_hash = bytearray(hashlib.sha256(tt).digest())
    try:
        tt_hash_bytes = bytes(tt_hash)
        confirm_joiner_key = bytearray(
            hkdf_sha256(session_id, tt_hash_bytes, HKDF_INFO_CONFIRM_JOINER, 32)
        )
        confirm_host_key = bytearray(
            hkdf_sha256(session_id, tt_hash_bytes, HKDF_INFO_CONFIRM_HOST, 32)
        )
        payload_aead_key = hkdf_sha256(session_id, tt_hash_bytes, HKDF_INFO_PAYLOAD_AEAD, 32)
        confirm_joiner = hmac.new(bytes(confirm_joiner_key), tt_hash_bytes, hashlib.sha256).digest()
        confirm_host = hmac.new(bytes(confirm_host_key), tt_hash_bytes, hashlib.sha256).digest()
        aad = b"aeromesh-pair-v2|" + session_id + b"|" + tt_hash_bytes
        return {
            "tt_hash": tt_hash_bytes,
            "confirm_joiner": confirm_joiner,
            "confirm_host": confirm_host,
            "payload_aead_key": payload_aead_key,
            "aad": aad,
        }
    finally:
        _zero_bytearray(tt_hash)
        if "confirm_joiner_key" in locals():
            _zero_bytearray(confirm_joiner_key)
        if "confirm_host_key" in locals():
            _zero_bytearray(confirm_host_key)


def _random_scalar() -> int:
    return (int.from_bytes(secrets.token_bytes(40), "big") % (P256_N - 1)) + 1


class Spake2HostSession:
    """
    Single-connection SPAKE2 responder (Host, blinding point N).

    Each accepted socket MUST instantiate a fresh Spake2HostSession so the
    ephemeral scalar y is never reused across attempts or connections.
    """

    def __init__(
        self,
        host_id: str,
        session_id: str,
        pin: Optional[str] = None,
        *,
        w_scalar: Optional[int] = None,
        y_scalar: Optional[int] = None,
    ) -> None:
        self.host_id = str(host_id)
        self.session_id = str(session_id)
        self._w = int(w_scalar) % P256_N if w_scalar is not None else pin_to_scalar(pin or "")
        if self._w == 0:
            raise PakeError("invalid_pin", "Password scalar must be non-zero.")
        self._y = int(y_scalar) % P256_N if y_scalar is not None else _random_scalar()
        if self._y == 0:
            raise PakeError("invalid_scalar", "Host ephemeral scalar must be non-zero.")
        pb_pt = _point_add(_scalar_mul(self._y, P256_G), _scalar_mul(self._w, P256_N_BLIND))
        self._pb_bytes = encode_uncompressed_point(pb_pt)
        self._consumed = False

    def public_message_bytes(self) -> bytes:
        return self._pb_bytes

    def finish_and_seal(
        self,
        joiner_id: str,
        pa_bytes: bytes,
        confirm_joiner: bytes,
        payload_plaintext: bytes,
        *,
        nonce: Optional[bytes] = None,
    ) -> tuple[bytes, bytes, bytes]:
        """Verify joiner MAC in constant time and AEAD-seal credential payload."""
        if self._consumed:
            raise PakeError("session_reused", "Spake2HostSession cannot be reused.")
        self._consumed = True
        aead_key_buf: Optional[bytearray] = None
        w_bytes_buf: Optional[bytearray] = None
        try:
            pa_pt = validate_uncompressed_point(pa_bytes)
            neg_wm = _point_neg(_scalar_mul(self._w, P256_M))
            unblinded = _point_add(pa_pt, neg_wm)
            if unblinded is None:
                raise PakeError("invalid_point", "SPAKE2 shared element degenerate.")
            k_pt = _scalar_mul(self._y, unblinded)
            k_bytes = encode_uncompressed_point(k_pt)
            w_bytes_buf = bytearray(self._w.to_bytes(32, "big"))
            tt = build_spake2_transcript(
                str(joiner_id).encode("utf-8"),
                self.host_id.encode("utf-8"),
                pa_bytes,
                self._pb_bytes,
                k_bytes,
                bytes(w_bytes_buf),
            )
            mat = _derive_session_material(tt, self.session_id.encode("utf-8"))
            aead_key_buf = bytearray(mat["payload_aead_key"])
            if len(confirm_joiner) != 32 or not hmac.compare_digest(
                mat["confirm_joiner"], confirm_joiner
            ):
                raise PakeError("auth_failed", "Pairing PIN verification failed.")
            used_nonce = nonce if nonce is not None else secrets.token_bytes(12)
            ciphertext = chacha20_poly1305_seal(
                bytes(aead_key_buf), used_nonce, mat["aad"], payload_plaintext
            )
            return mat["confirm_host"], used_nonce, ciphertext
        finally:
            self._w = 0
            self._y = 0
            _zero_bytearray(aead_key_buf)
            _zero_bytearray(w_bytes_buf)


class Spake2JoinerSession:
    """
    Single-connection SPAKE2 initiator (Joiner, blinding point M).
    """

    def __init__(
        self,
        joiner_id: str,
        pin: Optional[str] = None,
        *,
        w_scalar: Optional[int] = None,
        x_scalar: Optional[int] = None,
    ) -> None:
        self.joiner_id = str(joiner_id)
        self._w = int(w_scalar) % P256_N if w_scalar is not None else pin_to_scalar(pin or "")
        if self._w == 0:
            raise PakeError("invalid_pin", "Password scalar must be non-zero.")
        self._x = int(x_scalar) % P256_N if x_scalar is not None else _random_scalar()
        if self._x == 0:
            raise PakeError("invalid_scalar", "Joiner ephemeral scalar must be non-zero.")
        self._pa_bytes = encode_uncompressed_point(
            _point_add(_scalar_mul(self._x, P256_G), _scalar_mul(self._w, P256_M))
        )
        self._expected_confirm_host: Optional[bytes] = None
        self._payload_aead_key: Optional[bytearray] = None
        self._aad: Optional[bytes] = None
        self._started = False
        self._finished = False

    def start(self, host_id: str, session_id: str, pb_bytes: bytes) -> tuple[bytes, bytes]:
        """Validate host pB, derive shared keys, and produce (pA, confirm_joiner)."""
        if self._started:
            raise PakeError("session_reused", "Spake2JoinerSession already started.")
        self._started = True
        w_bytes_buf: Optional[bytearray] = None
        try:
            pb_pt = validate_uncompressed_point(pb_bytes)
            neg_wn = _point_neg(_scalar_mul(self._w, P256_N_BLIND))
            unblinded = _point_add(pb_pt, neg_wn)
            if unblinded is None:
                raise PakeError("invalid_point", "SPAKE2 shared element degenerate.")
            k_pt = _scalar_mul(self._x, unblinded)
            k_bytes = encode_uncompressed_point(k_pt)
            w_bytes_buf = bytearray(self._w.to_bytes(32, "big"))
            tt = build_spake2_transcript(
                self.joiner_id.encode("utf-8"),
                str(host_id).encode("utf-8"),
                self._pa_bytes,
                pb_bytes,
                k_bytes,
                bytes(w_bytes_buf),
            )
            mat = _derive_session_material(tt, str(session_id).encode("utf-8"))
            self._expected_confirm_host = mat["confirm_host"]
            self._payload_aead_key = bytearray(mat["payload_aead_key"])
            self._aad = mat["aad"]
            return self._pa_bytes, mat["confirm_joiner"]
        finally:
            self._w = 0
            self._x = 0
            _zero_bytearray(w_bytes_buf)

    def verify_and_decrypt(self, confirm_host: bytes, nonce: bytes, ciphertext: bytes) -> bytes:
        """Constant-time check host confirmation MAC BEFORE decrypting AEAD payload."""
        if not self._started or self._finished:
            raise PakeError("invalid_state", "Joiner session is not awaiting confirmation.")
        self._finished = True
        try:
            if (
                self._expected_confirm_host is None
                or len(confirm_host) != 32
                or not hmac.compare_digest(self._expected_confirm_host, confirm_host)
            ):
                raise PakeError("host_auth_failed", "Host key confirmation tag mismatch.")
            if self._payload_aead_key is None or self._aad is None:
                raise PakeError("invalid_state", "Missing AEAD session key.")
            return chacha20_poly1305_open(bytes(self._payload_aead_key), nonce, self._aad, ciphertext)
        finally:
            _zero_bytearray(self._payload_aead_key)
            self._expected_confirm_host = None
            self._aad = None
