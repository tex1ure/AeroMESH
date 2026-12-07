# AeroMESH Security Architecture

AeroMESH runs distributed inference across consumer laptops and desktops over home Wi-Fi or Tailscale networks. Every hop between the browser, gateway, coordinator, and remote workers enforces explicit trust boundaries and constant-time secret verification.

---

## Contents

1. [Trust Boundaries & Architecture](#1-trust-boundaries--architecture)
2. [Network Surfaces](#2-network-surfaces)
3. [Authentication by Layer](#3-authentication-by-layer)
4. [One-Click Cluster Pairing Cryptography (:50053)](#4-one-click-cluster-pairing-cryptography-50053)
5. [Constant-Time Comparisons](#5-constant-time-comparisons)
6. [Bounded Wire Deserialization (Anti-DoS)](#6-bounded-wire-deserialization-anti-dos)
7. [Secret Provisioning & Hygiene](#7-secret-provisioning--hygiene)
8. [Client-Side Security & Offline Assets](#8-client-side-security--offline-assets)
9. [Recommended Tailscale ACLs](#9-recommended-tailscale-acls)
10. [Reporting Vulnerabilities](#10-reporting-vulnerabilities)

---

## 1. Trust Boundaries & Architecture

```mermaid
flowchart TB
    subgraph T0["Tier 0 · Browser / Desktop UI"]
        UI["Single-Page App<br/>DOMPurify XSS Sanitization<br/>Local Vendored Assets + SRI Fallback"]
    end

    subgraph T1["Tier 1 · FastAPI Gateway (127.0.0.1:7860)"]
        GW["Loopback Guard (verify_gateway_access)<br/>8 MB JSON Payload Cap · RFC 7230 Header Filter<br/>Injects AEROMESH_API_KEY Upstream"]
        PAIR["Ephemeral Pairing Listener (:50053)<br/>SPAKE2-P256 PAKE + ChaCha20-Poly1305 · 3m Single-Use"]
    end

    subgraph T2["Tier 2 · Axum Coordinator (127.0.0.1:8080)"]
        COORD["Constant-Time Bearer Auth (AEROMESH_API_KEY)<br/>Rate Limits: 60/m health · 15/m completions<br/>Strict OpenAI 422 Input Validation"]
    end

    subgraph T3["Tier 3 · Worker Mesh (0.0.0.0:50052)"]
        WORK["Protocol v4 + aeromesh-hop-v2 · AuthenticatedHopChannel<br/>AMSH + ChaCha20-Poly1305 AEAD · Epoch Revocation<br/>128 MB Frame Cap · S*d Overflow Checks<br/>Win32 Job Object VRAM Reclamation"]
    end

    UI -->|"HTTP / SSE (Loopback)"| GW
    GW -->|"Authenticated HTTP (:8080)"| COORD
    COORD -->|"Protocol v4 Binary TCP (:50052)<br/>Tailscale Direct WireGuard"| WORK
    PAIR -.->|"One-Time Encrypted Secret Sync"| WORK
```

---

## 2. Network Surfaces

| Surface | Default Bind | Protocol | Authentication | Exposure |
|:---|:---|:---|:---|:---|
| **Web Gateway** | `127.0.0.1:7860` | HTTP / SSE | Loopback allowlist or `AEROMESH_GATEWAY_API_KEY` | Loopback only |
| **Coordinator API** | `127.0.0.1:8080` | HTTP / JSON | Constant-time Bearer (`AEROMESH_API_KEY`) | Loopback or private Tailnet |
| **Worker Mesh** | `0.0.0.0:50052` | Binary TCP (`AERO` v4 + `aeromesh-hop-v2`) | AMSH mutual handshake + destination-bound hop proofs & per-hop AEAD (`AEROMESH_WORKER_SECRET`) | LAN / Tailscale ACLs (`AEROMESH_PIPELINE_OVERLAY_ONLY=1` for Tailnet-only) |
| **Pairing Listener** | `0.0.0.0:50053` *(off by default; `AEROMESH_PAIRING_BIND_OVERLAY_ONLY` restricts to Tailscale IP)* | `aeromesh-pair-v2` (JSON over TCP) | 6-digit single-use PIN (RFC 9382 SPAKE2-P256 + ChaCha20-Poly1305) | Ephemeral (max 3 min, single-use while hosting) |
| **Peer Model Sync** | `0.0.0.0:50054` *(or Tailscale overlay IP via `AEROMESH_SYNC_BIND_OVERLAY_ONLY=1`)* | `aeromesh-sync-v2` (HKDF + ChaCha20-Poly1305 AEAD TCP) | Mutual transcript-bound HMAC-SHA256 + per-session AEAD (`AEROMESH_WORKER_SECRET`) | LAN / Tailscale ACLs only |

---

## 3. Authentication by Layer

### Web Gateway (`app.py` :7860)
- **Loopback enforcement (`verify_gateway_access`):** Requests from `127.0.0.1`, `localhost`, or `::1` are permitted locally. Any non-loopback caller must supply `Authorization: Bearer <AEROMESH_GATEWAY_API_KEY>`; if unset, external callers receive `401 Unauthorized`.
- **Credential ownership:** Browser JavaScript never reads `AEROMESH_API_KEY`. Any incoming `Authorization` header is stripped before the gateway injects its internal Bearer secret on loopback calls to `:8080`.
- **Payload limits:** JSON proxy requests are capped at `MAX_REQUEST_BYTES = 8_388_608` (8 MB) before buffering.

### Coordinator Engine (`crates/aeromesh-engine/src/server.rs` :8080)
- **Constant-time Bearer check:** All routes except `GET /health` verify `AEROMESH_API_KEY` using `constant_time_eq_str`. If the key is missing from the environment, protected routes fail closed.
- **Rate limiting:** Separate token buckets cap `/health` at 60 req/min and completions at 15 req/min, returning OpenAI-format `429` responses.

### Worker P2P Mesh (`crates/aeromesh-core/src/activation.rs`, `secure_channel.rs`, `transport.rs` :50052)
- **Protocol pinning:** Connections below Protocol Version 4 or `hop_protocol_version != 2` are rejected immediately.
- **AMSH + Per-Hop Peer Authentication (`aeromesh-hop-v2`):** Every coordinator-to-worker (`hop_index == 0`) and intermediate worker-to-worker (`hop_index >= 1`) connection passes through the unified `AuthenticatedHopChannel` path (`connect_authenticated_next_hop`):
  - The transport establishes a mutually authenticated, ChaCha20-Poly1305 encrypted `SecureTcpChannel` (`ClusterKeyState` epoch-bound), optionally filtering allowed upstream `peer_id`s.
  - Both peers bind `HopAuthContext` (`session_id`, `hop_index`, `initiator_peer_id`, `expected_responder_peer_id`, `canonical_target_addr`, `layer_range`, `key_epoch`) into domain-separated proofs (`aeromesh-hop-v2-init|` and `aeromesh-hop-v2-resp|`) verified in constant time (`subtle::ConstantTimeEq`), defeating missing, spoofed, reflected, or misrouted hop tokens before any activation tensor bytes are emitted (failing closed with `downstream_peer_auth_failed`).
  - Verified handshakes rekey the `AuthenticatedHopChannel` with directional per-hop AEAD keys (`rekey_for_hop`) and subscribe the channel to `ClusterKeyState` epoch rotation for immediate revocation.
- **Coordinator-controlled paired-peer addressing & overlay policy:** Control planes (`app.py`, `aeromesh-cli`, `aeromesh_desktop.rs`) resolve downstream hops as `<peer_id>@<ip:port>` from `paired_peers.json` (plus loopback local tests), rejecting unpaired arbitrary IPs (`unpaired_peer_address`) or `(peer_id, addr)` mismatches (`unpaired_peer_mismatch`). Setting `AEROMESH_PIPELINE_OVERLAY_ONLY=1` enforces Tailscale overlay IPs (`100.64.0.0/10`, `fd7a:115c:a1e0::/48`) and rejects LAN/loopback hops (`overlay_policy_violation`).

---

## 4. One-Click Cluster Pairing Cryptography (:50053)

To eliminate manual `.env` copy-pasting between machines, the **Cluster** tab supports one-click secret sync over Wi-Fi or Tailscale using `aeromesh-pair-v2`:

1. **Off by default & optional overlay binding:** TCP port `50053` is closed unless the user explicitly clicks **Start Pairing Session**. Setting `AEROMESH_PAIRING_BIND_OVERLAY_ONLY=1` binds the listener strictly to the Tailscale IPv4 interface (`100.64.0.0/10`) and fails closed if Tailscale is inactive.
2. **Short TTL, single-use & serialized brute-force lockout:** Each session generates a fresh 6-digit PIN (`secrets.randbelow`), expires automatically after **3 minutes (180s)**, closes immediately after **1** successful pairing, and serializes attempt accounting under an async/mutex lock to enforce permanent lockout after **5 failed attempts** (`pin_exhausted`).
3. **Offline brute-force resistant PAKE (RFC 9382 SPAKE2-P256):** Passive network captures of `PAIR_INIT`, `PAIR_AUTH`, and `PAIR_FINISH` contain blinded NIST P-256 curve points `pA` and `pB` plus confirmation MACs derived from fresh per-socket ephemeral scalars (`x`, `y`). Unauthenticated `PAIR_INIT` and `probe` messages expose only pairing service availability, protocol/version, ephemeral `session_id` with an opaque session-derived `host_id`, `pB`, pairing port, expiry, and `transport_scope`; discovery builds generic host cards by answering IP with an empty fingerprint. Without `x` or `y`, offline dictionary attacks over all `10^6` PINs cannot verify a candidate PIN against captured messages.
4. **Mutual key confirmation & AEAD payload sealing:** Both sides validate incoming uncompressed SEC1 P-256 points (field range, non-infinity, curve equation), derive domain-separated subkeys via HKDF-SHA256 over the transcript hash `TT_hash`, exchange `confirm_joiner` / `confirm_host` HMAC-SHA256 tags verified in constant time, and seal `AEROMESH_WORKER_SECRET` plus a Start-captured `host_metadata` snapshot (`node_name`, `gpu`, `wifi_ip`, `tailscale_ip`, `worker_endpoint`, and up to 100 `.gguf` basenames, trimmed to fit the 16 KiB `PAIR_FINISH` frame limit) with RFC 8439 **ChaCha20-Poly1305** bound to `TT_hash` and `session_id`. Joiners parse `host_metadata` only after decrypting and verifying `PAIR_FINISH` (falling back to generic labels, `<connected_host>:50052`, and an empty inventory for compatible legacy `aeromesh-pair-v2` finishes without `host_metadata`). Legacy `aeromesh-pair-v1` frames are rejected cleanly with `unsupported_pairing_protocol`.
5. **Coordinated key rotation & session revocation:** Clicking **Rotate Cluster Key** (`POST /api/cluster/pair/rotate`) acquires a serialization lock, writes a new 256-bit `AEROMESH_WORKER_SECRET`, increments `key_epoch`, purges gateway HTTP/sync session state, and notifies supervisor-managed workers via a loopback-only control endpoint (`POST /internal/rotate-cluster-key`) authenticated with a per-spawn `X-AeroMesh-Supervisor-Token` (unreachable to remote peers). Managed workers immediately abort pre-rotation TCP sessions tied to older epochs and reject new old-key handshakes; if live notification fails, the supervisor terminates and respawns the managed child with the fresh persisted secret (or returns HTTP `500`). Standalone/remote nodes outside the host supervisor cannot be remotely rotated and are returned explicitly in `unmanaged_peers_requiring_rejoin` (`partial_manual_action_required`) so operators rotate or re-pair those hosts directly.

### Peer Model Check & Sync Daemon (`:50054`, `aeromesh-sync-v2`)
- **Mutual v2 handshake & HKDF-SHA256 ChaCha20-Poly1305 AEAD channel:** Every `manifest`, `push`, and `pull` connection negotiates `version = 2` (`aeromesh-sync-v2`), binds `(version, op, normalized filename, server_nonce, client_nonce)` into handshake transcript hash `H`, verifies mutual HMAC proofs, and derives directional ChaCha20-Poly1305 session keys via HKDF-SHA256 (`aeromesh-sync-v2-aead-c2s` / `aeromesh-sync-v2-aead-s2c`). Legacy `v1` or plaintext frames are hard-rejected (`unsupported_sync_protocol`). Every post-handshake frame enforces monotonic sequence numbers, transcript-bound AAD, bounded frame sizing before allocation, immediate socket abort + key wipe on `InvalidTag` or rotation, and Tailscale overlay pinning when `AEROMESH_SYNC_BIND_OVERLAY_ONLY=1`.
- **Single-pass full-file SHA-256 & atomic publication:** Sync operations strictly validate base `.gguf` filenames, reject internal `.aeromesh-sync-*.part` / `.aeromesh_` / `_stage` / traversal paths, confine all reads and writes via `os.path.realpath`, stream `METADATA` -> `DATA` -> `COMMIT(FINAL)` into private `.aeromesh-sync-<uuid>.part` staging files verified via **full-file SHA-256** (no sampled-window shortcuts) and `os.fsync()` before `os.replace`, and unlink staging immediately on any error or key-rotation abort. Direct LAN is usable behind private firewalls; Tailscale overlay ACLs + `AEROMESH_SYNC_BIND_OVERLAY_ONLY=1` are recommended across untrusted networks.

---

## 5. Constant-Time Comparisons

All API key and worker handshake comparisons avoid early-exit timing leaks:

```rust
pub fn constant_time_eq_str(a: &str, b: &str) -> bool {
    let hash_a = sha2::Sha256::digest(a.as_bytes());
    let hash_b = sha2::Sha256::digest(b.as_bytes());
    constant_time_eq_32(&hash_a.into(), &hash_b.into())
}

pub fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}
```

---

## 6. Bounded Wire Deserialization (Anti-DoS)

Incoming binary frames on `:50052` are validated before any heap allocation:
1. **Payload cap:** `MAX_FRAME_PAYLOAD_BYTES = 134_217_728` (128 MB).
2. **Tensor bounds:** Sequence length $S \le 131{,}072$, hidden dimension $d \le 65{,}536$.
3. **Exact size invariant:** `header.payload_bytes` must equal the exact byte size implied by $S$, $d$, and `dtype` using checked arithmetic. Mismatches or overflows drop the frame immediately.

---

## 7. Secret Provisioning & Hygiene

On first run, `start.ps1` and the Windows installer generate cryptographically secure 256-bit random keys for `AEROMESH_API_KEY` and `AEROMESH_WORKER_SECRET` via `System.Security.Cryptography.RandomNumberGenerator` (or Python's `secrets.token_hex(32)` in the gateway).

`.env`, `.env.*`, and temporary `.aeromesh_ephemeral_*` slice files are excluded in `.gitignore`.

---

## 8. Client-Side Security & Offline Assets

- **DOMPurify sanitization:** Markdown and `<think>` reasoning blocks rendered in the browser pass through DOMPurify before DOM insertion.
- **Offline-first vendored libraries:** Frontend libraries (Lucide, Marked, DOMPurify, Highlight.js, KaTeX) are bundled locally under `static/vendor/` so the UI works offline without external requests; optional CDN fallbacks are pinned with SHA-384/SHA-512 Subresource Integrity (SRI) hashes.
- **Strict CORS:** The Axum coordinator restricts CORS to the local gateway origin (`http://127.0.0.1:7860`).

---

## 9. Recommended Tailscale ACLs

When running across machines on a Tailscale tailnet, restrict port `50052` to tagged coordinator and worker hosts:

```json
{
  "acls": [
    {
      "action": "accept",
      "src": ["tag:coordinator"],
      "dst": ["tag:worker:50052"]
    }
  ],
  "tagOwners": {
    "tag:coordinator": ["autogroup:admin"],
    "tag:worker": ["autogroup:admin"]
  }
}
```

---

## 10. Reporting Vulnerabilities

If you find a security issue or auth bypass, please do not open a public GitHub issue. Contact the maintainers privately with reproduction steps and environment details; we aim to acknowledge reports within 48 hours.
