//! Authenticated encrypted transport and nonce-bound mutual authentication
//! for coordinator <-> worker and worker <-> worker TCP channels.
//!
//! Security properties:
//! - Fresh 256-bit CSPRNG nonces on both initiator and responder per connection.
//! - Mutual HMAC-SHA256 authentication bound to the full handshake transcript
//!   and peer identities (never transmits static secrets or static hashes).
//! - Supports optional individually scoped peer secrets (`AEROMESH_PEER_SECRETS`)
//!   and peer identity allowlists (`AEROMESH_ALLOWED_PEER_IDS`), falling back to
//!   `AEROMESH_WORKER_SECRET` for zero-config paired clusters.
//! - Direction-separated per-session SHA-256-CTR + HMAC-SHA256 (Encrypt-then-MAC)
//!   record framing with strict monotonic sequence numbers to prevent sniffing,
//!   tampering, reflection, and replay.
//! - Explicitly rejects unencrypted / legacy static-token `AHSK` connections.

use anyhow::{bail, ensure, Context, Result};
use bytes::BytesMut;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Cursor;
use std::sync::atomic::{compiler_fence, AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, RwLock};
use std::time::{Duration, Instant};
use subtle::ConstantTimeEq;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::{watch, Mutex, Notify};
use zeroize::Zeroize;

use crate::activation::{
    ActivationFrame, HandshakeRequest, HandshakeResponse, TokenResponseFrame, HANDSHAKE_REQ_MAGIC,
    HOP_PROTOCOL_VERSION, MAX_ACTIVATION_PAYLOAD_BYTES,
};

pub const SECURE_HELLO_MAGIC: [u8; 4] = *b"AMSH";
pub const SECURE_CHALLENGE_MAGIC: [u8; 4] = *b"AMSC";
pub const SECURE_AUTH_MAGIC: [u8; 4] = *b"AMSA";
pub const SECURE_RECORD_MAGIC: [u8; 4] = *b"AECR";
pub const SECURE_CHANNEL_VERSION: u16 = 1;
pub const MAX_PEER_ID_LEN: usize = 128;
pub const MAX_SECURE_RECORD_BYTES: usize = (MAX_ACTIVATION_PAYLOAD_BYTES as usize) + 512;

const DIR_C2W: [u8; 8] = *b"AERO_C2W";
const DIR_W2C: [u8; 8] = *b"AERO_W2C";

/// Constant-time slice comparison backed by `subtle::ConstantTimeEq`.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    bool::from(a.ct_eq(b))
}

/// Fill `out` using OS CSPRNG without exposing `getrandom::Error` directly.
pub fn fill_random_bytes(out: &mut [u8]) -> Result<()> {
    getrandom::getrandom(out).map_err(|e| anyhow::anyhow!("CSPRNG failure: {}", e))
}

/// Destination-bound context authenticated in every per-hop handshake (`aeromesh-hop-v2`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HopAuthContext {
    pub session_id: u64,
    pub hop_index: u16,
    pub initiator_peer_id: String,
    pub expected_responder_peer_id: String,
    pub canonical_target_addr: String,
    pub layer_start: u32,
    pub layer_end: u32,
    pub key_epoch: u64,
}

fn push_lp(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
    buf.extend_from_slice(bytes);
}

/// Canonical transcript serialization shared by initiator and responder for per-hop proof verification.
pub fn build_hop_transcript(
    ctx: &HopAuthContext,
    amsh_binding: &[u8; 32],
    initiator_nonce: &[u8; 32],
    responder_nonce: &[u8; 32],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        128 + ctx.initiator_peer_id.len()
            + ctx.expected_responder_peer_id.len()
            + ctx.canonical_target_addr.len(),
    );
    out.extend_from_slice(&HOP_PROTOCOL_VERSION.to_be_bytes());
    out.extend_from_slice(&ctx.session_id.to_be_bytes());
    out.extend_from_slice(&ctx.hop_index.to_be_bytes());
    push_lp(&mut out, ctx.initiator_peer_id.as_bytes());
    push_lp(&mut out, ctx.expected_responder_peer_id.as_bytes());
    push_lp(&mut out, ctx.canonical_target_addr.as_bytes());
    out.extend_from_slice(&ctx.layer_start.to_be_bytes());
    out.extend_from_slice(&ctx.layer_end.to_be_bytes());
    out.extend_from_slice(&ctx.key_epoch.to_be_bytes());
    out.extend_from_slice(amsh_binding);
    out.extend_from_slice(initiator_nonce);
    out.extend_from_slice(responder_nonce);
    out
}

pub fn compute_hop_init_proof(
    secret: &str,
    ctx: &HopAuthContext,
    amsh_req_bind: &[u8; 32],
    initiator_nonce: &[u8; 32],
) -> [u8; 32] {
    let transcript = build_hop_transcript(ctx, amsh_req_bind, initiator_nonce, &[0u8; 32]);
    let mut prk_in = Vec::with_capacity(24 + transcript.len());
    prk_in.extend_from_slice(b"aeromesh-hop-v2-init|");
    prk_in.extend_from_slice(&transcript);
    let root = hmac_sha256(secret.trim().as_bytes(), &prk_in);
    let tag = hmac_sha256(&root, &transcript);
    prk_in.zeroize();
    tag
}

pub fn verify_hop_init_proof(
    secret: &str,
    ctx: &HopAuthContext,
    amsh_req_bind: &[u8; 32],
    initiator_nonce: &[u8; 32],
    presented: &[u8; 32],
) -> bool {
    if initiator_nonce.iter().all(|&b| b == 0) || presented.iter().all(|&b| b == 0) {
        return false;
    }
    let expected = compute_hop_init_proof(secret, ctx, amsh_req_bind, initiator_nonce);
    constant_time_eq(&expected, presented)
}

pub fn compute_hop_resp_proof(
    secret: &str,
    ctx: &HopAuthContext,
    amsh_resp_bind: &[u8; 32],
    initiator_nonce: &[u8; 32],
    responder_nonce: &[u8; 32],
) -> [u8; 32] {
    let transcript = build_hop_transcript(ctx, amsh_resp_bind, initiator_nonce, responder_nonce);
    let mut prk_in = Vec::with_capacity(24 + transcript.len());
    prk_in.extend_from_slice(b"aeromesh-hop-v2-resp|");
    prk_in.extend_from_slice(&transcript);
    let root = hmac_sha256(secret.trim().as_bytes(), &prk_in);
    let tag = hmac_sha256(&root, &transcript);
    prk_in.zeroize();
    tag
}

pub fn verify_hop_resp_proof(
    secret: &str,
    ctx: &HopAuthContext,
    amsh_resp_bind: &[u8; 32],
    initiator_nonce: &[u8; 32],
    responder_nonce: &[u8; 32],
    presented: &[u8; 32],
) -> bool {
    if responder_nonce.iter().all(|&b| b == 0)
        || presented.iter().all(|&b| b == 0)
        || constant_time_eq(responder_nonce, initiator_nonce)
    {
        return false;
    }
    let expected = compute_hop_resp_proof(
        secret,
        ctx,
        amsh_resp_bind,
        initiator_nonce,
        responder_nonce,
    );
    constant_time_eq(&expected, presented)
}

/// RFC 2104 HMAC-SHA256.
pub fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut key_block = [0u8; 64];
    if key.len() > 64 {
        let hashed = Sha256::digest(key);
        key_block[..32].copy_from_slice(&hashed);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(data);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    let res = outer.finalize();

    let mut out = [0u8; 32];
    out.copy_from_slice(&res);
    out
}

fn csprng_32() -> Result<[u8; 32]> {
    let mut buf = [0u8; 32];
    getrandom::getrandom(&mut buf)
        .map_err(|e| anyhow::anyhow!("OS CSPRNG unavailable for secure handshake: {}", e))?;
    Ok(buf)
}

fn sha256_ctr_xor_in_place(enc_key: &[u8; 32], iv: &[u8; 16], data: &mut [u8]) {
    let mut counter: u32 = 0;
    for chunk in data.chunks_mut(32) {
        let mut h = Sha256::new();
        h.update(enc_key);
        h.update(iv);
        h.update(counter.to_be_bytes());
        let keystream = h.finalize();
        for (dst, &ks) in chunk.iter_mut().zip(keystream.iter()) {
            *dst ^= ks;
        }
        counter = counter.wrapping_add(1);
    }
}

fn record_iv(dir_tag: &[u8; 8], seq: u64) -> [u8; 16] {
    let mut iv = [0u8; 16];
    iv[..8].copy_from_slice(dir_tag);
    iv[8..16].copy_from_slice(&seq.to_be_bytes());
    iv
}

fn compute_record_tag(mac_key: &[u8; 32], seq: u64, ciphertext: &[u8]) -> [u8; 32] {
    let mut mac_input = Vec::with_capacity(12 + 8 + 4 + ciphertext.len());
    mac_input.extend_from_slice(b"AECR-MAC-v1|");
    mac_input.extend_from_slice(&seq.to_be_bytes());
    mac_input.extend_from_slice(&(ciphertext.len() as u32).to_be_bytes());
    mac_input.extend_from_slice(ciphertext);
    hmac_sha256(mac_key, &mac_input)
}

fn build_transcript(
    client_nonce: &[u8; 32],
    server_nonce: &[u8; 32],
    client_id: &str,
    server_id: &str,
) -> Vec<u8> {
    let c_bytes = client_id.as_bytes();
    let s_bytes = server_id.as_bytes();
    let mut transcript = Vec::with_capacity(16 + 64 + 4 + c_bytes.len() + s_bytes.len());
    transcript.extend_from_slice(b"aeromesh-tcp-v1|");
    transcript.extend_from_slice(client_nonce);
    transcript.extend_from_slice(server_nonce);
    transcript.extend_from_slice(&(c_bytes.len() as u16).to_be_bytes());
    transcript.extend_from_slice(c_bytes);
    transcript.extend_from_slice(&(s_bytes.len() as u16).to_be_bytes());
    transcript.extend_from_slice(s_bytes);
    transcript
}

fn derive_auth_root(secret: &str) -> [u8; 32] {
    hmac_sha256(b"aeromesh-auth-root-v1", secret.trim().as_bytes())
}

fn compute_proof(auth_root: &[u8; 32], label: &[u8], transcript: &[u8]) -> [u8; 32] {
    let mut msg = Vec::with_capacity(label.len() + transcript.len());
    msg.extend_from_slice(label);
    msg.extend_from_slice(transcript);
    hmac_sha256(auth_root, &msg)
}

struct DerivedSessionKeys {
    c2w_enc: [u8; 32],
    c2w_mac: [u8; 32],
    w2c_enc: [u8; 32],
    w2c_mac: [u8; 32],
    req_bind: [u8; 32],
    resp_bind: [u8; 32],
}

fn derive_session_keys(secret: &str, transcript: &[u8]) -> DerivedSessionKeys {
    let mut prk_in = Vec::with_capacity(24 + transcript.len());
    prk_in.extend_from_slice(b"aeromesh-session-prk-v1|");
    prk_in.extend_from_slice(transcript);
    let session_prk = hmac_sha256(secret.trim().as_bytes(), &prk_in);

    let expand = |label: &[u8]| -> [u8; 32] {
        let mut msg = Vec::with_capacity(label.len() + transcript.len());
        msg.extend_from_slice(label);
        msg.extend_from_slice(transcript);
        hmac_sha256(&session_prk, &msg)
    };

    DerivedSessionKeys {
        c2w_enc: expand(b"c2w-enc|"),
        c2w_mac: expand(b"c2w-mac|"),
        w2c_enc: expand(b"w2c-enc|"),
        w2c_mac: expand(b"w2c-mac|"),
        req_bind: expand(b"ahsk-req-bind|"),
        resp_bind: expand(b"ahsk-resp-bind|"),
    }
}

fn validate_peer_id(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    ensure!(
        !trimmed.is_empty() && trimmed.len() <= MAX_PEER_ID_LEN,
        "Peer identity must be 1..={} bytes",
        MAX_PEER_ID_LEN
    );
    ensure!(
        !trimmed.chars().any(char::is_control),
        "Peer identity contains invalid control characters"
    );
    Ok(trimmed.to_string())
}

/// Resolves the local peer identity sent in the AMSH and per-hop v2 handshakes.
pub fn resolve_local_peer_id(default_role: &str) -> String {
    for var_name in ["AEROMESH_PEER_ID", "AEROMESH_NODE_ID"] {
        if let Ok(explicit) = std::env::var(var_name) {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() && trimmed.len() <= MAX_PEER_ID_LEN {
                return trimmed.to_string();
            }
        }
    }
    let host = std::env::var("COMPUTERNAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| "node".to_string());
    let candidate = format!("{}-{}", default_role.trim(), host.trim());
    if candidate.len() > MAX_PEER_ID_LEN {
        candidate[..MAX_PEER_ID_LEN].to_string()
    } else {
        candidate
    }
}

/// Resolves optional allowed remote peer identities from `AEROMESH_ALLOWED_PEER_IDS`.
pub fn resolve_allowed_peer_ids() -> Vec<String> {
    std::env::var("AEROMESH_ALLOWED_PEER_IDS")
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// Resolves the shared `AEROMESH_WORKER_SECRET` (failing closed if missing/empty).
pub fn resolve_worker_secret() -> Result<String> {
    let secret = std::env::var("AEROMESH_WORKER_SECRET").unwrap_or_default();
    let trimmed = secret.trim();
    if trimmed.is_empty() {
        bail!("AEROMESH_WORKER_SECRET is not configured");
    }
    Ok(trimmed.to_string())
}

/// Parses optional per-peer scoped secrets from `AEROMESH_PEER_SECRETS`
/// (`{"peer-1":"sec1"}` JSON or `peer-1=sec1,peer-2=sec2` CSV).
pub fn parse_scoped_peer_secrets(raw: &str) -> HashMap<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return HashMap::new();
    }
    if trimmed.starts_with('{') {
        if let Ok(map) = serde_json::from_str::<HashMap<String, String>>(trimmed) {
            return map
                .into_iter()
                .filter(|(k, v)| !k.trim().is_empty() && !v.trim().is_empty())
                .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
                .collect();
        }
    }
    let mut out = HashMap::new();
    for pair in trimmed.split(',') {
        if let Some((k, v)) = pair.split_once('=') {
            let k_clean = k.trim();
            let v_clean = v.trim();
            if !k_clean.is_empty() && !v_clean.is_empty() {
                out.insert(k_clean.to_string(), v_clean.to_string());
            }
        }
    }
    out
}

fn select_secret_for_peer(
    remote_peer_id: &str,
    default_secret: &str,
    scoped_secrets: &HashMap<String, String>,
) -> Result<String> {
    if let Some(scoped) = scoped_secrets.get(remote_peer_id) {
        let s = scoped.trim();
        if !s.is_empty() {
            return Ok(s.to_string());
        }
    }
    let fallback = default_secret.trim();
    if fallback.is_empty() {
        bail!(
            "No worker secret configured for peer '{}' (and AEROMESH_WORKER_SECRET is unset)",
            remote_peer_id
        );
    }
    Ok(fallback.to_string())
}

fn check_peer_allowed(remote_peer_id: &str, allowed_remote_ids: &[String]) -> Result<()> {
    if allowed_remote_ids.is_empty() {
        return Ok(());
    }
    if allowed_remote_ids.iter().any(|id| id == remote_peer_id) {
        return Ok(());
    }
    bail!(
        "Peer identity '{}' is not in AEROMESH_ALLOWED_PEER_IDS allowlist",
        remote_peer_id
    )
}

/// Zeroized-on-drop wrapper for cluster secret bytes.
#[derive(Clone, Default)]
pub struct SecretBytes(Vec<u8>);

impl SecretBytes {
    pub fn from_str_trimmed(raw: &str) -> Self {
        Self(raw.trim().as_bytes().to_vec())
    }

    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Drop for SecretBytes {
    fn drop(&mut self) {
        for b in &mut self.0 {
            unsafe {
                std::ptr::write_volatile(b, 0);
            }
        }
        compiler_fence(Ordering::SeqCst);
        self.0.clear();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RotationResult {
    pub previous_epoch: u64,
    pub epoch: u64,
    pub revoked_sessions: usize,
}

#[derive(Default)]
struct KeyMaterial {
    secret: SecretBytes,
    epoch: u64,
}

/// Thread-safe live cluster key state with monotonic epoch tracking and
/// immediate active-session invalidation signals.
pub struct ClusterKeyState {
    material: RwLock<KeyMaterial>,
    epoch: AtomicU64,
    epoch_tx: watch::Sender<u64>,
    active_by_epoch: StdMutex<HashMap<u64, usize>>,
    drain_notify: Notify,
    revoked_sessions: AtomicU64,
    rotation_lock: Mutex<()>,
}

/// RAII lease representing a single active authenticated peer session bound to `session_epoch`.
pub struct SessionLease {
    state: Arc<ClusterKeyState>,
    session_epoch: u64,
    revoked_counted: AtomicBool,
}

impl SessionLease {
    pub fn session_epoch(&self) -> u64 {
        self.session_epoch
    }

    pub fn mark_revoked(&self) {
        if !self.revoked_counted.swap(true, Ordering::SeqCst) {
            self.state.revoked_sessions.fetch_add(1, Ordering::SeqCst);
        }
    }
}

impl Drop for SessionLease {
    fn drop(&mut self) {
        if let Ok(mut map) = self.state.active_by_epoch.lock() {
            if let Some(cnt) = map.get_mut(&self.session_epoch) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    map.remove(&self.session_epoch);
                }
            }
        }
        self.state.drain_notify.notify_waiters();
    }
}

impl ClusterKeyState {
    pub fn new(initial_secret: &str) -> Self {
        let trimmed = initial_secret.trim();
        let initial_epoch = if trimmed.is_empty() { 0 } else { 1 };
        let (epoch_tx, _) = watch::channel(initial_epoch);
        Self {
            material: RwLock::new(KeyMaterial {
                secret: SecretBytes::from_str_trimmed(trimmed),
                epoch: initial_epoch,
            }),
            epoch: AtomicU64::new(initial_epoch),
            epoch_tx,
            active_by_epoch: StdMutex::new(HashMap::new()),
            drain_notify: Notify::new(),
            revoked_sessions: AtomicU64::new(0),
            rotation_lock: Mutex::new(()),
        }
    }

    pub fn from_env() -> Self {
        let secret = std::env::var("AEROMESH_WORKER_SECRET").unwrap_or_default();
        Self::new(&secret)
    }

    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    pub fn revoked_sessions_total(&self) -> u64 {
        self.revoked_sessions.load(Ordering::SeqCst)
    }

    pub fn active_sessions_before_epoch(&self, cutoff_epoch: u64) -> usize {
        self.active_by_epoch
            .lock()
            .map(|m| {
                m.iter()
                    .filter(|(ep, _)| **ep < cutoff_epoch)
                    .map(|(_, c)| *c)
                    .sum()
            })
            .unwrap_or(0)
    }

    /// Constant-time check of presented secret bytes against the active key.
    /// Returns the matched key epoch on success.
    pub fn verify(&self, presented: &[u8]) -> Option<u64> {
        let guard = self.material.read().ok()?;
        let active = guard.secret.as_bytes();
        let presented_trimmed = match std::str::from_utf8(presented) {
            Ok(s) => s.trim().as_bytes(),
            Err(_) => presented,
        };
        if active.is_empty() || guard.epoch == 0 {
            return None;
        }
        if constant_time_eq(presented_trimmed, active) {
            Some(guard.epoch)
        } else {
            None
        }
    }

    pub(crate) fn snapshot_secret_string(&self) -> Result<(String, u64)> {
        let guard = self
            .material
            .read()
            .map_err(|_| anyhow::anyhow!("ClusterKeyState lock poisoned"))?;
        if guard.secret.is_empty() || guard.epoch == 0 {
            bail!("AEROMESH_WORKER_SECRET is not configured");
        }
        let s = std::str::from_utf8(guard.secret.as_bytes())
            .context("Cluster secret contains invalid UTF-8")?
            .to_string();
        Ok((s, guard.epoch))
    }

    pub fn resolve_secret_for_peer(&self, peer_id: &str) -> Result<(String, u64)> {
        let (default_secret, epoch) = self.snapshot_secret_string()?;
        let scoped =
            parse_scoped_peer_secrets(&std::env::var("AEROMESH_PEER_SECRETS").unwrap_or_default());
        let selected = select_secret_for_peer(peer_id, &default_secret, &scoped)?;
        Ok((selected, epoch))
    }

    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.epoch_tx.subscribe()
    }

    pub fn register_session(self: &Arc<Self>, session_epoch: u64) -> SessionLease {
        if let Ok(mut map) = self.active_by_epoch.lock() {
            *map.entry(session_epoch).or_insert(0) += 1;
        }
        SessionLease {
            state: Arc::clone(self),
            session_epoch,
            revoked_counted: AtomicBool::new(false),
        }
    }

    /// Atomically replaces the active secret, increments `epoch`, and broadcasts
    /// the new epoch so subscribed connections abort immediately.
    pub fn rotate(&self, new_key: SecretBytes) -> Result<RotationResult> {
        let trimmed = match std::str::from_utf8(new_key.as_bytes()) {
            Ok(s) => SecretBytes::from_str_trimmed(s),
            Err(_) => new_key,
        };
        ensure!(
            !trimmed.is_empty(),
            "Rotated cluster secret cannot be empty"
        );
        let mut guard = self
            .material
            .write()
            .map_err(|_| anyhow::anyhow!("ClusterKeyState lock poisoned"))?;
        let previous_epoch = guard.epoch;
        let new_epoch = previous_epoch
            .checked_add(1)
            .context("Cluster key epoch overflow")?;
        guard.secret = trimmed;
        guard.epoch = new_epoch;
        self.epoch.store(new_epoch, Ordering::SeqCst);
        let _ = self.epoch_tx.send(new_epoch);
        let active_prior = self.active_sessions_before_epoch(new_epoch);
        Ok(RotationResult {
            previous_epoch,
            epoch: new_epoch,
            revoked_sessions: active_prior,
        })
    }

    /// Serialized rotation with a bounded drain barrier awaiting teardown of all
    /// sessions authenticated under older epochs.
    pub async fn rotate_and_drain(
        &self,
        new_key: SecretBytes,
        drain_timeout: Duration,
    ) -> Result<RotationResult> {
        let _guard = self.rotation_lock.lock().await;
        let revoked_before = self.revoked_sessions.load(Ordering::SeqCst);
        let mut res = self.rotate(new_key)?;
        let prior_active = res.revoked_sessions;
        let deadline = Instant::now() + drain_timeout;

        while self.active_sessions_before_epoch(res.epoch) > 0 {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            tokio::select! {
                _ = self.drain_notify.notified() => {}
                _ = tokio::time::sleep(deadline - now) => break,
            }
        }

        let revoked_delta = self
            .revoked_sessions
            .load(Ordering::SeqCst)
            .saturating_sub(revoked_before) as usize;
        res.revoked_sessions = revoked_delta.max(prior_active);
        Ok(res)
    }
}

/// Resolves once `epoch_rx` observes an epoch strictly newer than `session_epoch`.
pub async fn wait_for_epoch_advance(epoch_rx: &mut watch::Receiver<u64>, session_epoch: u64) {
    if session_epoch == 0 {
        std::future::pending::<()>().await;
        return;
    }
    if *epoch_rx.borrow() > session_epoch {
        return;
    }
    loop {
        if epoch_rx.changed().await.is_err() {
            std::future::pending::<()>().await;
            return;
        }
        if *epoch_rx.borrow() > session_epoch {
            return;
        }
    }
}

/// Authenticated, encrypted TCP channel between AeroMESH cluster peers.
pub struct SecureTcpChannel {
    stream: TcpStream,
    send_enc: [u8; 32],
    send_mac: [u8; 32],
    send_dir: [u8; 8],
    send_seq: u64,
    recv_enc: [u8; 32],
    recv_mac: [u8; 32],
    recv_dir: [u8; 8],
    recv_seq: u64,
    req_bind: [u8; 32],
    resp_bind: [u8; 32],
    remote_peer_id: String,
    session_epoch: u64,
    write_buf: BytesMut,
}

impl SecureTcpChannel {
    /// Performs the initiator (coordinator / upstream relay) side of the AMSH
    /// nonce-bound mutual authentication handshake using environment configuration.
    pub async fn connect(stream: TcpStream, default_role: &str) -> Result<Self> {
        let default_secret = resolve_worker_secret()?;
        let local_id = resolve_local_peer_id(default_role);
        let allowed_ids = resolve_allowed_peer_ids();
        let scoped =
            parse_scoped_peer_secrets(&std::env::var("AEROMESH_PEER_SECRETS").unwrap_or_default());
        Self::connect_with_config(stream, &default_secret, &local_id, &allowed_ids, &scoped).await
    }

    /// Performs the initiator side of AMSH against a live [`ClusterKeyState`],
    /// optionally enforcing an explicit allowed remote peer allowlist.
    pub async fn connect_with_key_state(
        stream: TcpStream,
        default_role: &str,
        key_state: &ClusterKeyState,
    ) -> Result<Self> {
        let env_allowed = resolve_allowed_peer_ids();
        Self::connect_with_key_state_and_allowed(stream, default_role, key_state, &env_allowed)
            .await
    }

    pub async fn connect_with_key_state_and_allowed(
        stream: TcpStream,
        default_role: &str,
        key_state: &ClusterKeyState,
        allowed_remote_ids: &[String],
    ) -> Result<Self> {
        let (default_secret, session_epoch) = key_state.snapshot_secret_string()?;
        let local_id = resolve_local_peer_id(default_role);
        let scoped =
            parse_scoped_peer_secrets(&std::env::var("AEROMESH_PEER_SECRETS").unwrap_or_default());
        let mut ch = Self::connect_with_config(
            stream,
            &default_secret,
            &local_id,
            allowed_remote_ids,
            &scoped,
        )
        .await?;
        if key_state.epoch() > session_epoch {
            ch.shutdown().await;
            bail!("Cluster key rotated during handshake; aborting stale session");
        }
        ch.session_epoch = session_epoch;
        Ok(ch)
    }

    pub async fn connect_with_config(
        mut stream: TcpStream,
        default_secret: &str,
        local_peer_id: &str,
        allowed_remote_ids: &[String],
        scoped_secrets: &HashMap<String, String>,
    ) -> Result<Self> {
        let client_id = validate_peer_id(local_peer_id)?;
        let client_nonce = csprng_32()?;

        // 1. Send ClientHello (magic + version + client_nonce + client_peer_id).
        let id_bytes = client_id.as_bytes();
        let mut hello = BytesMut::with_capacity(4 + 2 + 32 + 2 + id_bytes.len());
        hello.extend_from_slice(&SECURE_HELLO_MAGIC);
        hello.extend_from_slice(&SECURE_CHANNEL_VERSION.to_be_bytes());
        hello.extend_from_slice(&client_nonce);
        hello.extend_from_slice(&(id_bytes.len() as u16).to_be_bytes());
        hello.extend_from_slice(id_bytes);
        stream.write_all(&hello).await?;
        stream.flush().await?;

        // 2. Receive ServerChallenge (magic + version + server_nonce + server_peer_id + server_proof).
        let mut magic = [0u8; 4];
        stream
            .read_exact(&mut magic)
            .await
            .context("Failed to read worker secure challenge magic")?;
        if magic == crate::activation::HANDSHAKE_RESP_MAGIC {
            let mut cursor_head = magic.to_vec();
            let mut rest = Vec::new();
            let _ = tokio::time::timeout(
                std::time::Duration::from_millis(250),
                stream.read_to_end(&mut rest),
            )
            .await;
            cursor_head.extend_from_slice(&rest);
            let mut cur = Cursor::new(cursor_head);
            if let Ok(rej) = HandshakeResponse::decode_async(&mut cur).await {
                bail!("Worker rejected secure handshake: {}", rej.error_message);
            }
            bail!("Worker rejected connection with unencrypted response");
        }
        ensure!(
            magic == SECURE_CHALLENGE_MAGIC,
            "Unexpected secure challenge magic: {:?}",
            magic
        );

        let version = stream.read_u16().await?;
        ensure!(
            version == SECURE_CHANNEL_VERSION,
            "Unsupported secure channel version {}",
            version
        );

        let mut server_nonce = [0u8; 32];
        stream.read_exact(&mut server_nonce).await?;

        let server_id_len = stream.read_u16().await? as usize;
        ensure!(
            (1..=MAX_PEER_ID_LEN).contains(&server_id_len),
            "Invalid server peer_id length {}",
            server_id_len
        );
        let mut server_id_buf = vec![0u8; server_id_len];
        stream.read_exact(&mut server_id_buf).await?;
        let server_id = validate_peer_id(
            std::str::from_utf8(&server_id_buf).context("Non-UTF-8 server peer_id")?,
        )?;
        check_peer_allowed(&server_id, allowed_remote_ids)?;

        let mut server_proof = [0u8; 32];
        stream.read_exact(&mut server_proof).await?;

        // 3. Verify server_proof bound to (client_nonce, server_nonce, client_id, server_id).
        let active_secret = select_secret_for_peer(&server_id, default_secret, scoped_secrets)?;
        let transcript = build_transcript(&client_nonce, &server_nonce, &client_id, &server_id);
        let auth_root = derive_auth_root(&active_secret);
        let expected_server_proof = compute_proof(&auth_root, b"server-proof|", &transcript);
        if !constant_time_eq(&server_proof, &expected_server_proof) {
            bail!(
                "Worker '{}' failed nonce-bound mutual authentication",
                server_id
            );
        }

        // 4. Send ClientAuth proof bound to the same transcript.
        let client_proof = compute_proof(&auth_root, b"client-proof|", &transcript);
        let mut auth_msg = [0u8; 4 + 32];
        auth_msg[..4].copy_from_slice(&SECURE_AUTH_MAGIC);
        auth_msg[4..].copy_from_slice(&client_proof);
        stream.write_all(&auth_msg).await?;
        stream.flush().await?;

        let keys = derive_session_keys(&active_secret, &transcript);
        Ok(Self {
            stream,
            send_enc: keys.c2w_enc,
            send_mac: keys.c2w_mac,
            send_dir: DIR_C2W,
            send_seq: 0,
            recv_enc: keys.w2c_enc,
            recv_mac: keys.w2c_mac,
            recv_dir: DIR_W2C,
            recv_seq: 0,
            req_bind: keys.req_bind,
            resp_bind: keys.resp_bind,
            remote_peer_id: server_id,
            session_epoch: 0,
            write_buf: BytesMut::with_capacity(64 * 1024),
        })
    }

    /// Performs the responder (worker) side of AMSH against a live [`ClusterKeyState`],
    /// binding the session to the matched key epoch and aborting if rotation occurs mid-handshake.
    pub async fn accept_with_key_state(
        stream: TcpStream,
        key_state: &ClusterKeyState,
    ) -> Result<Self> {
        let (default_secret, session_epoch) = key_state.snapshot_secret_string()?;
        let local_id = resolve_local_peer_id("worker");
        let allowed_ids = resolve_allowed_peer_ids();
        let scoped =
            parse_scoped_peer_secrets(&std::env::var("AEROMESH_PEER_SECRETS").unwrap_or_default());
        let mut ch =
            Self::accept_with_config(stream, &default_secret, &local_id, &allowed_ids, &scoped)
                .await?;
        if key_state.epoch() > session_epoch {
            ch.shutdown().await;
            bail!("Cluster key rotated during worker handshake; rejecting stale session");
        }
        ch.session_epoch = session_epoch;
        Ok(ch)
    }

    /// Performs the responder (worker) side of the AMSH handshake using environment configuration.
    pub async fn accept(stream: TcpStream) -> Result<Self> {
        let default_secret = resolve_worker_secret()?;
        let local_id = resolve_local_peer_id("worker");
        let allowed_ids = resolve_allowed_peer_ids();
        let scoped =
            parse_scoped_peer_secrets(&std::env::var("AEROMESH_PEER_SECRETS").unwrap_or_default());
        Self::accept_with_config(stream, &default_secret, &local_id, &allowed_ids, &scoped).await
    }

    pub async fn accept_with_config(
        mut stream: TcpStream,
        default_secret: &str,
        local_peer_id: &str,
        allowed_remote_ids: &[String],
        scoped_secrets: &HashMap<String, String>,
    ) -> Result<Self> {
        let server_id = validate_peer_id(local_peer_id)?;

        // 1. Read ClientHello magic; reject unencrypted legacy static-token AHSK connections.
        let mut magic = [0u8; 4];
        stream
            .read_exact(&mut magic)
            .await
            .context("Connection closed before AMSH secure handshake")?;
        if magic == HANDSHAKE_REQ_MAGIC {
            let reject = HandshakeResponse::reject(
                "Encrypted AMSH handshake required; unauthenticated static-token AHSK handshakes are rejected",
            );
            let _ = stream.write_all(&reject.encode()).await;
            let _ = stream.flush().await;
            let _ = stream.shutdown().await;
            bail!("Rejected unencrypted legacy AHSK handshake");
        }
        ensure!(
            magic == SECURE_HELLO_MAGIC,
            "Invalid secure handshake magic: {:?}",
            magic
        );

        let version = stream.read_u16().await?;
        ensure!(
            version == SECURE_CHANNEL_VERSION,
            "Unsupported secure channel version {}",
            version
        );

        let mut client_nonce = [0u8; 32];
        stream.read_exact(&mut client_nonce).await?;

        let client_id_len = stream.read_u16().await? as usize;
        ensure!(
            (1..=MAX_PEER_ID_LEN).contains(&client_id_len),
            "Invalid client peer_id length {}",
            client_id_len
        );
        let mut client_id_buf = vec![0u8; client_id_len];
        stream.read_exact(&mut client_id_buf).await?;
        let client_id = validate_peer_id(
            std::str::from_utf8(&client_id_buf).context("Non-UTF-8 client peer_id")?,
        )?;
        check_peer_allowed(&client_id, allowed_remote_ids)?;

        let active_secret = select_secret_for_peer(&client_id, default_secret, scoped_secrets)?;
        let server_nonce = csprng_32()?;
        let transcript = build_transcript(&client_nonce, &server_nonce, &client_id, &server_id);
        let auth_root = derive_auth_root(&active_secret);
        let server_proof = compute_proof(&auth_root, b"server-proof|", &transcript);

        // 2. Send ServerChallenge.
        let sid_bytes = server_id.as_bytes();
        let mut chal = BytesMut::with_capacity(4 + 2 + 32 + 2 + sid_bytes.len() + 32);
        chal.extend_from_slice(&SECURE_CHALLENGE_MAGIC);
        chal.extend_from_slice(&SECURE_CHANNEL_VERSION.to_be_bytes());
        chal.extend_from_slice(&server_nonce);
        chal.extend_from_slice(&(sid_bytes.len() as u16).to_be_bytes());
        chal.extend_from_slice(sid_bytes);
        chal.extend_from_slice(&server_proof);
        stream.write_all(&chal).await?;
        stream.flush().await?;

        // 3. Read & verify ClientAuth.
        let mut auth_magic = [0u8; 4];
        stream.read_exact(&mut auth_magic).await?;
        ensure!(
            auth_magic == SECURE_AUTH_MAGIC,
            "Invalid client auth magic: {:?}",
            auth_magic
        );
        let mut client_proof = [0u8; 32];
        stream.read_exact(&mut client_proof).await?;

        let expected_client_proof = compute_proof(&auth_root, b"client-proof|", &transcript);
        if !constant_time_eq(&client_proof, &expected_client_proof) {
            let _ = stream.shutdown().await;
            bail!(
                "Rejected peer '{}': nonce-bound client authentication failed",
                client_id
            );
        }

        let keys = derive_session_keys(&active_secret, &transcript);
        Ok(Self {
            stream,
            send_enc: keys.w2c_enc,
            send_mac: keys.w2c_mac,
            send_dir: DIR_W2C,
            send_seq: 0,
            recv_enc: keys.c2w_enc,
            recv_mac: keys.c2w_mac,
            recv_dir: DIR_C2W,
            recv_seq: 0,
            req_bind: keys.req_bind,
            resp_bind: keys.resp_bind,
            remote_peer_id: client_id,
            session_epoch: 0,
            write_buf: BytesMut::with_capacity(64 * 1024),
        })
    }

    pub fn session_epoch(&self) -> u64 {
        self.session_epoch
    }

    pub fn req_binding_token(&self) -> [u8; 32] {
        self.req_bind
    }

    pub fn resp_binding_token(&self) -> [u8; 32] {
        self.resp_bind
    }

    pub fn remote_peer_id(&self) -> &str {
        &self.remote_peer_id
    }

    /// Encrypts and authenticates a single framed payload into an AECR record.
    pub async fn write_record(&mut self, plaintext: &[u8]) -> Result<()> {
        ensure!(
            plaintext.len() <= MAX_SECURE_RECORD_BYTES,
            "Record size ({}) exceeds MAX_SECURE_RECORD_BYTES ({})",
            plaintext.len(),
            MAX_SECURE_RECORD_BYTES
        );
        let seq = self.send_seq;
        self.send_seq = self
            .send_seq
            .checked_add(1)
            .context("SecureTcpChannel send sequence overflow")?;

        let total_len = 16 + plaintext.len() + 32;
        self.write_buf.clear();
        self.write_buf.reserve(total_len);
        self.write_buf.extend_from_slice(&SECURE_RECORD_MAGIC);
        self.write_buf.extend_from_slice(&seq.to_be_bytes());
        self.write_buf
            .extend_from_slice(&(plaintext.len() as u32).to_be_bytes());

        let cipher_start = self.write_buf.len();
        self.write_buf.extend_from_slice(plaintext);
        let cipher_end = self.write_buf.len();

        let iv = record_iv(&self.send_dir, seq);
        sha256_ctr_xor_in_place(
            &self.send_enc,
            &iv,
            &mut self.write_buf[cipher_start..cipher_end],
        );

        let tag = compute_record_tag(
            &self.send_mac,
            seq,
            &self.write_buf[cipher_start..cipher_end],
        );
        self.write_buf.extend_from_slice(&tag);

        self.stream.write_all(&self.write_buf).await?;
        self.stream.flush().await?;
        Ok(())
    }

    /// Reads, sequence-checks, MAC-verifies, and decrypts the next AECR record.
    pub async fn read_record(&mut self) -> Result<Vec<u8>> {
        let mut header = [0u8; 16];
        self.stream.read_exact(&mut header).await?;
        ensure!(
            header[0..4] == SECURE_RECORD_MAGIC,
            "Invalid encrypted record magic"
        );

        let seq = u64::from_be_bytes(header[4..12].try_into().unwrap());
        ensure!(
            seq == self.recv_seq,
            "Unexpected encrypted record sequence {} (expected {})",
            seq,
            self.recv_seq
        );

        let cipher_len = u32::from_be_bytes(header[12..16].try_into().unwrap()) as usize;
        ensure!(
            cipher_len <= MAX_SECURE_RECORD_BYTES,
            "Encrypted record length ({}) exceeds safety ceiling ({})",
            cipher_len,
            MAX_SECURE_RECORD_BYTES
        );

        let mut buf = vec![0u8; cipher_len];
        self.stream.read_exact(&mut buf).await?;
        let mut tag = [0u8; 32];
        self.stream.read_exact(&mut tag).await?;

        let expected_tag = compute_record_tag(&self.recv_mac, seq, &buf);
        if !constant_time_eq(&expected_tag, &tag) {
            bail!("Encrypted record MAC verification failed (corrupted or tampered frame)");
        }

        let iv = record_iv(&self.recv_dir, seq);
        sha256_ctr_xor_in_place(&self.recv_enc, &iv, &mut buf);

        self.recv_seq = self
            .recv_seq
            .checked_add(1)
            .context("SecureTcpChannel recv sequence overflow")?;

        Ok(buf)
    }

    pub async fn write_handshake_request(&mut self, req: &HandshakeRequest) -> Result<()> {
        let bytes = req.encode();
        self.write_record(&bytes).await
    }

    pub async fn read_handshake_request(&mut self) -> Result<HandshakeRequest> {
        let record = self.read_record().await?;
        let total = record.len();
        let mut cursor = Cursor::new(record);
        let req = HandshakeRequest::decode_async(&mut cursor).await?;
        ensure!(
            cursor.position() as usize == total,
            "Trailing bytes after HandshakeRequest in encrypted record"
        );
        Ok(req)
    }

    pub async fn write_handshake_response(&mut self, resp: &HandshakeResponse) -> Result<()> {
        let bytes = resp.encode();
        self.write_record(&bytes).await
    }

    pub async fn read_handshake_response(&mut self) -> Result<HandshakeResponse> {
        let record = self.read_record().await?;
        let total = record.len();
        let mut cursor = Cursor::new(record);
        let resp = HandshakeResponse::decode_async(&mut cursor).await?;
        ensure!(
            cursor.position() as usize == total,
            "Trailing bytes after HandshakeResponse in encrypted record"
        );
        Ok(resp)
    }

    pub async fn write_activation(&mut self, frame: &ActivationFrame) -> Result<()> {
        let bytes = frame.encode();
        self.write_record(&bytes).await
    }

    pub async fn read_activation(&mut self) -> Result<ActivationFrame> {
        let record = self.read_record().await?;
        let total = record.len();
        let mut cursor = Cursor::new(record);
        let frame = ActivationFrame::decode_sync(&mut cursor)?;
        ensure!(
            cursor.position() as usize == total,
            "Trailing bytes after ActivationFrame in encrypted record"
        );
        Ok(frame)
    }

    pub async fn write_token_response(&mut self, frame: &TokenResponseFrame) -> Result<()> {
        let bytes = frame.encode();
        self.write_record(&bytes).await
    }

    pub async fn read_token_response(&mut self) -> Result<TokenResponseFrame> {
        let record = self.read_record().await?;
        let total = record.len();
        let mut cursor = Cursor::new(record);
        let resp = TokenResponseFrame::decode_sync(&mut cursor)?;
        ensure!(
            cursor.position() as usize == total,
            "Trailing bytes after TokenResponseFrame in encrypted record"
        );
        Ok(resp)
    }

    pub async fn read_activation_with_epoch(
        &mut self,
        epoch_rx: &mut watch::Receiver<u64>,
        session_epoch: u64,
    ) -> Result<ActivationFrame> {
        let outcome = tokio::select! {
            biased;
            _ = wait_for_epoch_advance(epoch_rx, session_epoch) => Err(anyhow::anyhow!("Session revoked by cluster key rotation")),
            res = self.read_activation() => res,
        };
        if outcome.is_err() {
            self.shutdown().await;
        }
        outcome
    }

    pub async fn read_token_response_with_epoch(
        &mut self,
        epoch_rx: &mut watch::Receiver<u64>,
        session_epoch: u64,
    ) -> Result<TokenResponseFrame> {
        let outcome = tokio::select! {
            biased;
            _ = wait_for_epoch_advance(epoch_rx, session_epoch) => Err(anyhow::anyhow!("Session revoked by cluster key rotation")),
            res = self.read_token_response() => res,
        };
        if outcome.is_err() {
            self.shutdown().await;
        }
        outcome
    }

    /// Derives fresh per-hop directional AEAD keys from a verified `aeromesh-hop-v2`
    /// handshake transcript and switches subsequent record encryption onto those keys.
    pub fn rekey_for_hop(&mut self, secret: &str, hop_transcript: &[u8]) {
        let mut prk_in = Vec::with_capacity(28 + hop_transcript.len());
        prk_in.extend_from_slice(b"aeromesh-hop-v2-aead-prk|");
        prk_in.extend_from_slice(hop_transcript);
        let mut prk = hmac_sha256(secret.trim().as_bytes(), &prk_in);
        prk_in.zeroize();

        let expand = |label: &[u8]| -> [u8; 32] {
            let mut msg = Vec::with_capacity(label.len() + hop_transcript.len());
            msg.extend_from_slice(label);
            msg.extend_from_slice(hop_transcript);
            let k = hmac_sha256(&prk, &msg);
            msg.zeroize();
            k
        };

        let c2w_enc = expand(b"hop-c2w-enc|");
        let c2w_mac = expand(b"hop-c2w-mac|");
        let w2c_enc = expand(b"hop-w2c-enc|");
        let w2c_mac = expand(b"hop-w2c-mac|");
        prk.zeroize();

        if self.send_dir == DIR_C2W {
            self.send_enc = c2w_enc;
            self.send_mac = c2w_mac;
            self.recv_enc = w2c_enc;
            self.recv_mac = w2c_mac;
        } else {
            self.send_enc = w2c_enc;
            self.send_mac = w2c_mac;
            self.recv_enc = c2w_enc;
            self.recv_mac = c2w_mac;
        }
    }

    pub async fn shutdown(&mut self) {
        self.send_enc.zeroize();
        self.send_mac.zeroize();
        self.recv_enc.zeroize();
        self.recv_mac.zeroize();
        let _ = self.stream.shutdown().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::activation::{ActivationDtype, PROTOCOL_VERSION};
    use tokio::net::TcpListener;

    async fn spawn_test_pair(
        client_secret: &str,
        server_secret: &str,
        client_id: &str,
        server_id: &str,
        allowed_clients: Vec<String>,
        scoped_server: HashMap<String, String>,
    ) -> (Result<SecureTcpChannel>, Result<SecureTcpChannel>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let srv_sec = server_secret.to_string();
        let srv_id = server_id.to_string();
        let srv_task = tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            SecureTcpChannel::accept_with_config(
                sock,
                &srv_sec,
                &srv_id,
                &allowed_clients,
                &scoped_server,
            )
            .await
        });

        let cli_sock = TcpStream::connect(addr).await.unwrap();
        let cli_res = SecureTcpChannel::connect_with_config(
            cli_sock,
            client_secret,
            client_id,
            &[],
            &HashMap::new(),
        )
        .await;
        let srv_res = srv_task.await.unwrap();
        (cli_res, srv_res)
    }

    #[tokio::test]
    async fn test_secure_channel_roundtrip_and_no_static_digest_on_wire() {
        let secret = "super-secret-cluster-key-2026";
        let static_digest: [u8; 32] = Sha256::digest(secret.as_bytes()).into();

        let worker_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker_addr = worker_listener.local_addr().unwrap();
        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();

        let captured_c2w = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
        let captured_w2c = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
        let c2w_clone = captured_c2w.clone();
        let w2c_clone = captured_w2c.clone();

        let proxy_task = tokio::spawn(async move {
            let (mut in_sock, _) = proxy_listener.accept().await.unwrap();
            let mut out_sock = TcpStream::connect(worker_addr).await.unwrap();
            let (mut in_r, mut in_w) = in_sock.split();
            let (mut out_r, mut out_w) = out_sock.split();

            let f1 = async {
                let mut buf = [0u8; 4096];
                loop {
                    let n = in_r.read(&mut buf).await.unwrap_or(0);
                    if n == 0 {
                        let _ = out_w.shutdown().await;
                        break;
                    }
                    c2w_clone.lock().unwrap().extend_from_slice(&buf[..n]);
                    if out_w.write_all(&buf[..n]).await.is_err() {
                        break;
                    }
                }
            };
            let f2 = async {
                let mut buf = [0u8; 4096];
                loop {
                    let n = out_r.read(&mut buf).await.unwrap_or(0);
                    if n == 0 {
                        let _ = in_w.shutdown().await;
                        break;
                    }
                    w2c_clone.lock().unwrap().extend_from_slice(&buf[..n]);
                    if in_w.write_all(&buf[..n]).await.is_err() {
                        break;
                    }
                }
            };
            tokio::join!(f1, f2);
        });

        let sec_w = secret.to_string();
        let worker_task = tokio::spawn(async move {
            let (sock, _) = worker_listener.accept().await.unwrap();
            let mut ch = SecureTcpChannel::accept_with_config(
                sock,
                &sec_w,
                "worker-1",
                &[],
                &HashMap::new(),
            )
            .await
            .unwrap();
            let req = ch.read_handshake_request().await.unwrap();
            assert!(constant_time_eq(&req.auth_token, &ch.req_binding_token()));
            assert!(!constant_time_eq(&req.auth_token, &static_digest));

            let resp = HandshakeResponse::ok_with_layers(ch.resp_binding_token(), 12);
            ch.write_handshake_response(&resp).await.unwrap();

            let act = ch.read_activation().await.unwrap();
            assert_eq!(act.header.session_id, 42);

            let tok = TokenResponseFrame {
                session_id: 42,
                sequence_id: 0,
                token_id: 123,
                is_eos: false,
                token_text: "sensitive-token-output".to_string(),
                eval_time_ms: 4.5,
            };
            ch.write_token_response(&tok).await.unwrap();
            ch.shutdown().await;
        });

        let cli_sock = TcpStream::connect(proxy_addr).await.unwrap();
        let mut cli = SecureTcpChannel::connect_with_config(
            cli_sock,
            secret,
            "coordinator-1",
            &[],
            &HashMap::new(),
        )
        .await
        .unwrap();

        let req = HandshakeRequest {
            version: PROTOCOL_VERSION,
            hop_protocol_version: HOP_PROTOCOL_VERSION,
            session_id: 42,
            hop_index: 0,
            initiator_peer_id: "coordinator-1".to_string(),
            expected_responder_peer_id: "worker-1".to_string(),
            canonical_target_addr: "127.0.0.1:50052".to_string(),
            initiator_nonce: [9u8; 32],
            auth_token: cli.req_binding_token(),
            stage_index: 1,
            total_stages: 2,
            downstream_peer: "10.0.0.99:50052".to_string(),
            model_architecture: "llama-secret-arch".to_string(),
            hidden_dim: 64,
            total_layers: 24,
            worker_layer_start: 12,
            worker_layer_end: 23,
            checksum_prefix: "aeromesh-p2p".to_string(),
        };
        cli.write_handshake_request(&req).await.unwrap();
        let resp = cli.read_handshake_response().await.unwrap();
        assert!(resp.accepted);
        assert!(constant_time_eq(
            &resp.auth_token,
            &cli.resp_binding_token()
        ));
        assert!(!constant_time_eq(&resp.auth_token, &static_digest));

        let data = vec![1.25f32; 64];
        let act = ActivationFrame::from_f32_matrix_quantized_stage(
            42,
            0,
            1,
            0,
            0,
            2,
            11,
            64,
            &data,
            ActivationDtype::RawF32,
            0,
        );
        cli.write_activation(&act).await.unwrap();
        let tok = cli.read_token_response().await.unwrap();
        assert_eq!(tok.token_text, "sensitive-token-output");
        cli.shutdown().await;

        worker_task.await.unwrap();
        proxy_task.await.unwrap();

        let wire_c2w = captured_c2w.lock().unwrap();
        let wire_w2c = captured_w2c.lock().unwrap();

        // Static SHA-256 digest and plaintext secrets/payloads must NEVER appear on the wire.
        assert!(!wire_c2w.windows(32).any(|w| w == static_digest));
        assert!(!wire_w2c.windows(32).any(|w| w == static_digest));
        assert!(!wire_c2w
            .windows(secret.len())
            .any(|w| w == secret.as_bytes()));
        assert!(!wire_c2w.windows(4).any(|w| w == b"AHSK"));
        assert!(!wire_c2w.windows(4).any(|w| w == b"AERO"));
        assert!(!wire_c2w
            .windows(b"10.0.0.99:50052".len())
            .any(|w| w == b"10.0.0.99:50052"));
        assert!(!wire_c2w
            .windows(b"llama-secret-arch".len())
            .any(|w| w == b"llama-secret-arch"));
        assert!(!wire_w2c
            .windows(b"sensitive-token-output".len())
            .any(|w| w == b"sensitive-token-output"));
    }

    #[tokio::test]
    async fn test_secure_channel_rejects_replay_of_captured_handshake() {
        let secret = "replay-test-secret";
        let worker_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let worker_addr = worker_listener.local_addr().unwrap();

        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();
        let captured_c2w = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
        let cap_clone = captured_c2w.clone();

        let proxy_task = tokio::spawn(async move {
            let (mut in_sock, _) = proxy_listener.accept().await.unwrap();
            let mut out_sock = TcpStream::connect(worker_addr).await.unwrap();
            let (mut in_r, mut in_w) = in_sock.split();
            let (mut out_r, mut out_w) = out_sock.split();
            let f1 = async {
                let mut buf = [0u8; 4096];
                loop {
                    let n = in_r.read(&mut buf).await.unwrap_or(0);
                    if n == 0 {
                        let _ = out_w.shutdown().await;
                        break;
                    }
                    cap_clone.lock().unwrap().extend_from_slice(&buf[..n]);
                    if out_w.write_all(&buf[..n]).await.is_err() {
                        break;
                    }
                }
            };
            let f2 = async {
                let _ = tokio::io::copy(&mut out_r, &mut in_w).await;
            };
            tokio::join!(f1, f2);
        });

        let sec_w = secret.to_string();
        let w_task1 = tokio::spawn(async move {
            let (sock, _) = worker_listener.accept().await.unwrap();
            let mut ch = SecureTcpChannel::accept_with_config(
                sock,
                &sec_w,
                "worker-1",
                &[],
                &HashMap::new(),
            )
            .await
            .unwrap();
            ch.shutdown().await;

            // Second connection on same worker: attacker replays captured c2w transcript
            let (sock2, _) = worker_listener.accept().await.unwrap();
            let res2 = SecureTcpChannel::accept_with_config(
                sock2,
                &sec_w,
                "worker-1",
                &[],
                &HashMap::new(),
            )
            .await;
            assert!(
                res2.is_err(),
                "Worker must reject replayed handshake bytes due to fresh server_nonce"
            );
        });

        let cli_sock = TcpStream::connect(proxy_addr).await.unwrap();
        let mut cli = SecureTcpChannel::connect_with_config(
            cli_sock,
            secret,
            "coord-1",
            &[],
            &HashMap::new(),
        )
        .await
        .unwrap();
        cli.shutdown().await;
        proxy_task.await.unwrap();

        // Replay the exact captured bytes directly to the worker
        let replayed = captured_c2w.lock().unwrap().clone();
        let mut attacker = TcpStream::connect(worker_addr).await.unwrap();
        attacker.write_all(&replayed).await.unwrap();
        attacker.flush().await.unwrap();
        let _ = attacker.shutdown().await;

        w_task1.await.unwrap();
    }

    #[tokio::test]
    async fn test_secure_channel_rejects_plaintext_legacy_ahsk_and_tampering() {
        let secret = "test-secret";
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let srv = tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            SecureTcpChannel::accept_with_config(sock, secret, "worker-1", &[], &HashMap::new())
                .await
        });

        let static_token: [u8; 32] = Sha256::digest(secret.as_bytes()).into();
        let legacy_req = HandshakeRequest {
            version: PROTOCOL_VERSION,
            hop_protocol_version: HOP_PROTOCOL_VERSION,
            session_id: 1,
            hop_index: 0,
            initiator_peer_id: "coordinator".to_string(),
            expected_responder_peer_id: "worker-1".to_string(),
            canonical_target_addr: "127.0.0.1:50052".to_string(),
            initiator_nonce: [2u8; 32],
            auth_token: static_token,
            stage_index: 1,
            total_stages: 2,
            downstream_peer: String::new(),
            model_architecture: "llama".to_string(),
            hidden_dim: 64,
            total_layers: 24,
            worker_layer_start: 12,
            worker_layer_end: 23,
            checksum_prefix: "aeromesh-p2p".to_string(),
        };
        let mut cli = TcpStream::connect(addr).await.unwrap();
        cli.write_all(&legacy_req.encode()).await.unwrap();
        cli.flush().await.unwrap();

        let resp = HandshakeResponse::decode_async(&mut cli).await.unwrap();
        assert!(!resp.accepted);
        assert!(resp.error_message.contains("Encrypted AMSH"));
        assert!(srv.await.unwrap().is_err());
    }

    #[tokio::test]
    async fn test_secure_channel_rejects_mismatched_secret_and_disallowed_peer_id() {
        let (cli_res, srv_res) = spawn_test_pair(
            "secret-A",
            "secret-B",
            "coord-1",
            "worker-1",
            Vec::new(),
            HashMap::new(),
        )
        .await;
        assert!(cli_res.is_err());
        assert!(srv_res.is_err());

        let (cli_res2, srv_res2) = spawn_test_pair(
            "shared-secret",
            "shared-secret",
            "rogue-coord",
            "worker-1",
            vec!["trusted-coord".to_string()],
            HashMap::new(),
        )
        .await;
        assert!(cli_res2.is_err());
        assert!(srv_res2.is_err());

        let mut scoped = HashMap::new();
        scoped.insert("coord-scoped".to_string(), "peer-specific-key".to_string());
        let (cli_res3, srv_res3) = spawn_test_pair(
            "peer-specific-key",
            "fallback-key",
            "coord-scoped",
            "worker-1",
            vec!["coord-scoped".to_string()],
            scoped,
        )
        .await;
        assert!(cli_res3.is_ok());
        assert!(srv_res3.is_ok());
    }

    #[tokio::test]
    async fn test_cluster_key_state_verify_rotate_and_session_revocation() {
        let srv_state = Arc::new(ClusterKeyState::new("cluster-key-v1"));
        let cli_v1_state = Arc::new(ClusterKeyState::new("cluster-key-v1"));
        let cli_v2_state = Arc::new(ClusterKeyState::new("cluster-key-v2"));

        assert_eq!(srv_state.verify(b"cluster-key-v1"), Some(1));
        assert_eq!(srv_state.verify(b"cluster-key-v2"), None);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let srv_state_clone = srv_state.clone();
        let server_task = tokio::spawn(async move {
            // Peer A authenticates under epoch 1 and stays idle/open during rotation.
            let (sock1, _) = listener.accept().await.unwrap();
            let mut ch1 = SecureTcpChannel::accept_with_key_state(sock1, &srv_state_clone)
                .await
                .unwrap();
            assert_eq!(ch1.session_epoch(), 1);
            let mut rx1 = srv_state_clone.subscribe();
            let lease1 = srv_state_clone.register_session(ch1.session_epoch());

            let frame = ch1
                .read_activation_with_epoch(&mut rx1, ch1.session_epoch())
                .await
                .unwrap();
            assert_eq!(frame.to_f32_vec().unwrap(), vec![3.0f32; 4]);
            ch1.write_token_response(&TokenResponseFrame {
                session_id: 1,
                sequence_id: 0,
                token_id: 7,
                is_eos: false,
                token_text: "ok".into(),
                eval_time_ms: 1.0,
            })
            .await
            .unwrap();

            // Wait on next activation: rotation must abort this live session immediately.
            let err = ch1
                .read_activation_with_epoch(&mut rx1, ch1.session_epoch())
                .await
                .expect_err("Rotating cluster key must abort open v1 session");
            lease1.mark_revoked();
            drop(lease1);
            assert!(err.to_string().contains("revoked"));

            // New connection with v1 must fail.
            let (sock_bad, _) = listener.accept().await.unwrap();
            assert!(
                SecureTcpChannel::accept_with_key_state(sock_bad, &srv_state_clone)
                    .await
                    .is_err()
            );

            // New connection with v2 succeeds at epoch 2.
            let (sock2, _) = listener.accept().await.unwrap();
            let ch2 = SecureTcpChannel::accept_with_key_state(sock2, &srv_state_clone)
                .await
                .unwrap();
            assert_eq!(ch2.session_epoch(), 2);
        });

        let sock_a = TcpStream::connect(addr).await.unwrap();
        let mut ch_a =
            SecureTcpChannel::connect_with_key_state(sock_a, "coordinator", &cli_v1_state)
                .await
                .unwrap();
        let ping = ActivationFrame::from_f32_matrix(1, 0, 1, 0, 0, 4, &[3.0f32; 4]);
        ch_a.write_activation(&ping).await.unwrap();
        let resp = ch_a.read_token_response().await.unwrap();
        assert_eq!(resp.token_id, 7);

        // Rotate while ch_a is still open and holding lease1.
        let rot = srv_state
            .rotate_and_drain(
                SecretBytes::from_str_trimmed("cluster-key-v2"),
                Duration::from_secs(2),
            )
            .await
            .unwrap();
        assert_eq!(rot.previous_epoch, 1);
        assert_eq!(rot.epoch, 2);
        assert!(rot.revoked_sessions >= 1);
        assert_eq!(srv_state.verify(b"cluster-key-v1"), None);
        assert_eq!(srv_state.verify(b"cluster-key-v2"), Some(2));

        // Peer A cannot send another frame on the revoked connection.
        tokio::time::sleep(Duration::from_millis(50)).await;
        let _ = ch_a.write_activation(&ping).await;
        assert!(ch_a.read_token_response().await.is_err());

        // Attempt new connection with stale key v1 -> rejected.
        let sock_stale = TcpStream::connect(addr).await.unwrap();
        assert!(
            SecureTcpChannel::connect_with_key_state(sock_stale, "coordinator", &cli_v1_state)
                .await
                .is_err()
        );

        // Attempt new connection with rotated key v2 -> accepted.
        let sock_b = TcpStream::connect(addr).await.unwrap();
        let ch_b = SecureTcpChannel::connect_with_key_state(sock_b, "coordinator", &cli_v2_state)
            .await
            .unwrap();
        assert_eq!(ch_b.session_epoch(), 1);

        server_task.await.unwrap();
    }
}
