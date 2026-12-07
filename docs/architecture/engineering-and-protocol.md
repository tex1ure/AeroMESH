# AeroMESH Engineering & Protocol v4 Reference

This document covers the low-level design details behind AeroMESH's zero-weight distributed pipeline: ephemeral GGUF stage loading, Outlier-INT8 activation compression, Windows TCP socket tuning, shared-memory transport, and the Protocol v4 wire format.

For quickstart instructions and high-level usage, see [README.md](../../README.md).

---

## 1. Ephemeral VRAM Loading & Identity RMSNorm

Splitting a Transformer model across two `llama.cpp` processes creates two problems if done naively: double normalization at the stage boundary and duplicated `.gguf` files eating up SSD space.

### Fixing Double Normalization

Modern Transformer architectures (Llama 3, Qwen 2.5, DeepSeek-R1) finish with an RMSNorm (`output_norm.weight`) right before the LM head (`output.weight`):

$$\mathbf{x}_{\text{final}} = \text{RMSNorm}(\mathbf{x}_L, \mathbf{w}_{\text{norm}}) = \frac{\mathbf{x}_L}{\sqrt{\frac{1}{d} \sum_{i=1}^d x_{L, i}^2 + \epsilon}} \odot \mathbf{w}_{\text{norm}}, \qquad \mathbf{z} = \mathbf{x}_{\text{final}} \cdot \mathbf{W}_{\text{head}}$$

If Stage 1 runs as a standard `llama.cpp` model, it applies the trained `output_norm.weight` to the intermediate hidden state $\mathbf{x}_K$ before returning activations. Stage 2 then receives a distorted, pre-normalized residual stream, which degrades attention scores and triggers repetition loops.

`crates/aeromesh-engine/src/gguf_slicer.rs` avoids this during slicing:

- **Identity RMSNorm on non-terminal stages**: Replaces `output_norm.weight` with $\mathbf{w}_{\text{identity}} = [1.0, 1.0, \dots, 1.0]$ so the intermediate residual stream passes through intact.
- **LM head stripping**: Drops `output.weight` and `output.bias` from non-terminal stages, saving several hundred MB of VRAM on the Coordinator.
- **Contiguous block re-indexing**: On Worker stages (Stage 2+), re-indexes assigned layers starting from `blk.0.*` with 32-byte tensor alignment while keeping the real `output_norm.weight` and `output.weight` on the final stage.
- **0.0 MB persistent disk overhead (`InPlaceStageGuard`)**: Writes temporary `.aeromesh_ephemeral_*` stage slices, loads them directly into GPU VRAM with `use_mmap = false`, and immediately unlinks and deletes the temporary file once VRAM initialization completes.

---

## 2. Outlier-Preserving INT8 Activation Codec

Models like DeepSeek-R1, Qwen 2.5, and Llama 3 produce large activation outliers in a handful of channels ($|x_j| > 50.0$) while most channels sit within $[-1.5, 1.5]$. Standard per-row INT8 scaling ($\text{scale} = \max_j |x_j| / 127$) gets stretched by those outliers, collapsing normal channels down to `0` or `±1` and breaking output coherence.

AeroMESH's `Int8PerRow` codec (`crates/aeromesh-core/src/activation.rs`) separates outliers before quantization for hidden dimensions $d \ge 256$:

```mermaid
flowchart TB
    IN["Raw FP32 Hidden State<br/>(d = 5120 → 20.48 KB)"] --> SPLIT{"Split Channels"}
    SPLIT --> OUT["Top-8 Outliers (Exact FP32)<br/>8 × (u16 index + f32 value) = 48 B"]
    SPLIT --> REM["Remaining 5,112 Channels (INT8)<br/>scale = max|x_rem| / 127 → 5,120 B + 4 B scale"]
    OUT --> PACK["Coalesced Outlier-INT8 Payload<br/>5,172 B (~5.05 KB) — 74.8% smaller"]
    REM --> PACK
    PACK --> DEC["Stage 2 Dequantize<br/>q_j × scale, then restore 8 exact FP32 outliers"]
```

### Wire Layout (per row, $d \ge 256$)

1. `[4 bytes]` — `scale` (`f32` little-endian), computed only over non-outlier channels.
2. `[d bytes]` — quantized `i8` values: $q_j = \text{clamp}(\lfloor x_j / \text{scale} + 0.5 \rfloor, -127, 127)$.
3. `[48 bytes]` — Top-8 outlier entries as `(u16 index, f32 value)` pairs.

| Format | Tag | Bytes / Element | Size ($d=3072$) | Size ($d=5120$) | Bandwidth Saved |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Raw FP32** | `RawF32` | 4 B | 12,288 B | 20,480 B | Baseline |
| **FP16 / BF16** | `Fp16` / `Bf16` | 2 B | 6,144 B | 10,240 B | 50.0% |
| **FP8 (E4M3)** | `Fp8E4M3` | 1 B | 3,072 B | 5,120 B | 75.0% |
| **Outlier-INT8** | `Int8PerRow` | 1 B + 48 B outliers | **3,124 B (3.05 KB)** | **5,172 B (5.05 KB)** | **~74.8%** |

---

## 3. Windows TCP Delayed-ACK Bypass

Tailscale WireGuard uses a 1280-byte MTU (1240-byte TCP MSS). A 14B Outlier-INT8 activation frame is $5172 + 44 = 5216$ bytes, which splits into $\lceil 5216 / 1240 \rceil = 5$ TCP segments.

Because `5` is odd, Windows' default `TcpAckFrequency = 2` ACKs segments 1–2 and 3–4 right away, then stalls up to **200 ms** waiting for a 6th segment that never comes. That single timer caps distributed generation to ~5 tok/s.

`crates/aeromesh-core/src/transport.rs` applies Win32 `WSAIoctl` tuning to every coordinator and worker socket:

- `SIO_TCP_SET_ACK_FREQUENCY = 1` (`0x98000017`) — ACK every incoming segment immediately.
- `SIO_LOOPBACK_FAST_PATH = 1` (`0x98000010`) — fast-path loopback routing on Windows.
- `TCP_NODELAY = true` — disables Nagle buffering.
- `512 KB` `SO_SNDBUF` / `SO_RCVBUF` + coalesced `BytesMut` writes (44-byte header and payload sent in a single syscall).

In testing across two RTX 4060 laptops over 5 GHz Wi-Fi + Tailscale WireGuard, this lifts generation throughput from **2–5 tok/s to 15–41 tok/s**.

---

## 4. Intra-Host Execution & Authenticated Loopback Transport

AeroMESH handles single-machine multi-stage setups in one of two ways:

- **Attached In-Process Local Mesh (`start --role all` / Role 3):** The coordinator holds Stage 2 in-process via `LocalMeshWorker` and passes typed `ActivationFrame` values directly under the worker mutex with zero network hops and no OS-shared memory-mapped files.
- **Separately Launched Loopback Worker (`aeromesh worker` + `aeromesh start`):** Separate processes on `127.0.0.1` connect over the same mutually authenticated and encrypted hop TCP channel (`AuthenticatedHopChannel` / AMSH) used for remote peers, enforcing `AEROMESH_WORKER_SECRET` and paired peer identity checks. When upgrading an existing installation that runs separate local coordinator and worker processes, upgrade both binaries together and pair/configure matching worker credentials.

---

## 5. Tailscale Probing, Job Objects & Safety Checks

- **Direct WireGuard Detection (`tailscale.rs`)**: Parses `tailscale status --json` and probes worker sockets (`aeromesh probe <ip>:50052`). Flags DERP relay connections (which add 80–300 ms) and gates automatic admission on direct links with RTT $\le 150\text{ ms}$.
- **Win32 Job Objects (`job_object.rs`)**: Spawns native child processes inside a `SafeProcessJob` with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. If the coordinator exits, crashes, or gets killed in Task Manager, Windows immediately terminates child processes and frees locked CUDA VRAM.
- **RPC Cache Pre-Priming (`cache_prime.rs`)**: For optional fallback `--mode rpc`, `aeromesh prime-cache` hashes local `.gguf` tensors (>10 MB) with 64-bit FNV-1a (`0xcbf29ce484222325`) and populates `%LOCALAPPDATA%\llama.cpp\rpc\<hash>` directly from NVMe.
- **Activation Watchdog**: `aeromesh_core::inspect_activations` traps `NaN`/`Inf` values, warns on near-zero dead tensors ($\|A\|_F < 10^{-7}$), and rejects requests exceeding `n_ctx - max_tokens` with HTTP `422` before allocating GPU buffers.

---

## 6. Binary Wire Protocol Specification (Protocol v4)

All multi-byte integer fields in Protocol v4 frames use **Big-Endian** byte order.

### ActivationHeader (44 Bytes Fixed)

Sent from upstream to downstream stage ahead of the raw or quantized activation payload.

| Offset | Field | Type | Description |
| :---: | :--- | :---: | :--- |
| `0..4` | `magic` | `[u8; 4]` | `b"AERO"` (`0x41 0x45 0x52 0x4F`) |
| `4..6` | `version` | `u16` | Protocol version (`4`; frames `< 4` are rejected) |
| `6..14` | `session_id` | `u64` | Monotonic conversation session ID |
| `14..22` | `sequence_id` | `u64` | Monotonic step counter |
| `22..26` | `sequence_length` | `u32` | Token count $S$ ($S=1$ decode, $S>1$ prefill; max `131,072`) |
| `26..30` | `token_position` | `u32` | Global RoPE / KV-cache sequence position |
| `30..31` | `stage_index` | `u8` | 0-indexed sender stage |
| `31..32` | `total_stages` | `u8` | Total pipeline stages ($\ge 2$) |
| `32..34` | `layer_index` | `u16` | Split layer boundary (e.g., `13`, `22`) |
| `34..38` | `hidden_dim` | `u32` | Model hidden dimension $d_{\text{model}}$ |
| `38..39` | `dtype` | `u8` | `0`=FP32, `1`=FP16, `2`=BF16, `3`=Outlier-INT8, `4`=FP8 |
| `39..40` | `flags` | `u8` | Bitmask: `0x01`=Clear KV, `0x02`=Prefill, `0x04`=EOS |
| `40..44` | `payload_bytes` | `u32` | Exact payload byte length (hard cap: `128 MB`) |

### TokenResponseFrame (35 Bytes Fixed Header + UTF-8 Payload)

Returned directly from the terminal stage to the Coordinator in 1 hop.

| Offset | Field | Type | Description |
| :---: | :--- | :---: | :--- |
| `0..4` | `magic` | `[u8; 4]` | `b"ATOK"` (`0x41 0x54 0x4F 0x4B`) |
| `4..6` | `version` | `u16` | Protocol version (`4`) |
| `6..14` | `session_id` | `u64` | Matching session ID |
| `14..22` | `sequence_id` | `u64` | Matching sequence ID |
| `22..26` | `token_id` | `i32` | Sampled vocabulary token ID |
| `26..27` | `is_eos` | `u8` | `1` if end-of-sequence, `0` otherwise |
| `27..31` | `eval_time_ms` | `f32` | Terminal worker GPU eval time (ms) |
| `31..35` | `text_len` | `u32` | Byte length of UTF-8 token text |
| `35..end` | `token_text` | `[u8]` | Decoded UTF-8 token fragment |

### Mutual Hop Handshake (`AHSK` / `AHSR` + `aeromesh-hop-v2`)

Before streaming activations on any hop (coordinator hop 0 or intermediate relay hop ≥ 1):
1. Control planes pass explicit `<peer_id>@<ip:port>` hops resolved from `paired_peers.json` (or loopback for local dev) and inject `AEROMESH_PEER_ID` into managed workers. When `AEROMESH_PIPELINE_OVERLAY_ONLY=1` is set, non-Tailscale hops are rejected (`overlay_policy_violation`).
2. Both coordinator and intermediate relays connect exclusively via `connect_authenticated_next_hop` -> `AuthenticatedHopChannel::establish_verified`:
   - `SecureTcpChannel` completes the AMSH mutual handshake (`ClusterKeyState` epoch-checked) and ChaCha20-Poly1305 AEAD transport setup.
   - Sender computes a destination-bound initiator proof (`aeromesh-hop-v2-init|`) over `HopAuthContext` (`session_id`, `hop_index`, `initiator_peer_id`, `expected_responder_peer_id`, `canonical_target_addr`, `layer_range`, `key_epoch`) and fresh non-zero `initiator_nonce`, transmitting `HandshakeRequest` (`b"AHSK"`, `hop_protocol_version == 2`).
   - Receiver validates `hop_protocol_version == 2`, layer slice ownership, non-reflection, and initiator proof in constant time (`subtle::ConstantTimeEq`), replies with `HandshakeResponse` (`b"AHSR"`) carrying its `responder_peer_id`, fresh non-zero `responder_nonce` != `initiator_nonce`, and responder proof (`aeromesh-hop-v2-resp|`).
3. Sender verifies `responder_peer_id == expected_responder_peer_id` and `responder_proof` in constant time, then both sides derive per-hop directional AEAD keys via `rekey_for_hop`. Any failure rejects with `downstream_peer_auth_failed` before any activation bytes are written, and active hops abort immediately on `ClusterKeyState` epoch rotation.

---

## 7. Cluster Pairing Protocol (`aeromesh-pair-v2`, TCP `:50053`)

Before nodes share `AEROMESH_WORKER_SECRET`, initial secret exchange runs over `aeromesh-pair-v2` (`crates/aeromesh-core/src/pairing_pake.rs` & `pairing_pake.py`), implementing **RFC 9382 `SPAKE2-P256-SHA256-HKDF-HMAC`** + **RFC 8439 ChaCha20-Poly1305 AEAD**:

1. **Per-connection ephemeral blinding (`PAIR_INIT`) & public discovery (`probe`)**: On TCP connect, the host generates a fresh `session_id`, derives an opaque `host_id` from `session_id`, and picks a single-use ephemeral scalar $y \in [1, n-1]$, outputting `ok`, `op`, `protocol: "aeromesh-pair-v2"`, `version: 2`, `session_id`, `host_id`, $p_B = y \cdot G + w \cdot N$, `transport_scope`, and `expires_in`. Explicit `probe` queries return only `ok`, `protocol`, `version`, `pair_port`, `expires_in`, and `transport_scope`, while discovery cards populate generic labels from the answering IP with an empty fingerprint. No hostname, GPU, worker endpoint, cluster fingerprint, or model inventory is sent before authentication.
2. **Joiner key derivation & confirmation (`PAIR_AUTH`)**: The joiner rejects any non-v2 host (`unsupported_pairing_protocol`), uses `PAIR_INIT.host_id` strictly as the PAKE responder identity, validates $p_B$ (on-curve, non-infinity, NIST P-256 cofactor 1), generates ephemeral $x \in [1, n-1]$, sends $p_A = x \cdot G + w \cdot M$ and `confirm_joiner = HMAC-SHA256(HKDF("aeromesh-pairing-v2-confirm-joiner"), TT_hash)`.
3. **Host verification, lockout & AEAD sealing (`PAIR_FINISH`)**: Under an attempt lock enforcing a 5-guess cap (`pin_exhausted`), 180s TTL, and single-use session consumption, the host verifies `confirm_joiner` in constant time before emitting `confirm_host` and sealing `AEROMESH_WORKER_SECRET`, `key_epoch`, `cluster_fingerprint`, and the Start-captured `host_metadata` snapshot (`node_name`, `gpu`, `wifi_ip`, `tailscale_ip`, `worker_endpoint`, and up to 100 `.gguf` basenames, deterministically trimmed to keep the encoded frame within 16 KiB) with ChaCha20-Poly1305 bound to `TT_hash` and `session_id`.
4. **Mixed-version compatibility & authenticated metadata handling**: Joiners validate the `PAIR_FINISH` envelope, verify `confirm_host`, and decrypt before validating or storing `host_metadata`, and always derive `cluster_fingerprint` from the verified secret. If a compatible v2 peer omits `host_metadata` in `PAIR_FINISH`, the joiner persists generic host labels, `<connected_host>:50052`, and an empty model list.

---

## 8. Peer Model Sync Protocol (`aeromesh-sync-v2`, TCP `:50054`)

Peer GGUF inspection and pre-execution synchronization run over `aeromesh-sync-v2` (`peer_model_sync.py`):

1. **Transcript-bound mutual v2 handshake**: Client and server exchange 16-byte nonces, reject any `version != 2` peer (`unsupported_sync_protocol`), hash `(version, op, normalized filename, server_nonce, client_nonce)` into `H`, verify directional HKDF-HMAC tags, and switch all traffic into `EncryptedSyncStream`.
2. **ChaCha20-Poly1305 AEAD framing**: Each binary frame (`14`-byte header `type|flags|seq|ct_len`) enforces `ct_len <= 2 MiB + 4 KiB` before reading, uses `dir || seq` as the 12-byte nonce, binds `(H, type, flags, seq)` in AAD, and aborts + zeroizes keys immediately on `InvalidTag` or sequence mismatch.
3. **Full-file streaming SHA-256 & atomic publish**: Sampled-window fingerprinting is removed; `compute_file_sha256` streams the complete `.gguf` with `(realpath, size, mtime_ns, ino)` cache validation. Receivers buffer into private `.aeromesh-sync-<uuid>.part` files, enforce GGUF magic and `METADATA -> DATA -> COMMIT(FINAL)` byte/SHA-256 equality (and sender open-fd TOCTOU checks), flush + `os.fsync()`, and publish atomically via `os.replace`—preferring Tailscale overlay (`AEROMESH_SYNC_BIND_OVERLAY_ONLY=1`) over untrusted LANs.
