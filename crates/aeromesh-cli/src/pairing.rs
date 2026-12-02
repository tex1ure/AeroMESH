//! One-Click Cluster Pairing & Encrypted Secret Sync (`aeromesh-pair-v2`).
//!
//! Allows two AeroMESH PCs over Wi-Fi LAN or Tailscale to pair with a
//! short-lived 6-digit PIN (or 1-line `AERO-...` invite code), establish
//! an authenticated session key via RFC 9382 SPAKE2-P256-SHA256-HKDF-HMAC
//! (offline brute-force resistant PAKE), exchange `AEROMESH_WORKER_SECRET`
//! sealed with RFC 8439 ChaCha20-Poly1305 AEAD bound to the transcript hash,
//! and persist mutual peer metadata in `<data_dir>/paired_peers.json`.

use std::collections::HashMap;
use std::env;
use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;
use std::pin::Pin;
#[cfg(target_os = "windows")]
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use aeromesh_core::{
    Spake2HostSession, Spake2JoinerSession, PAIR_MAX_FAILED_ATTEMPTS, PAIR_PROTOCOL_V2,
    PAIR_PROTOCOL_VERSION, PAIR_SESSION_TTL_SECS,
};
use axum::{extract::State, http::StatusCode, response::IntoResponse, Json};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;

pub const DEFAULT_PAIR_PORT: u16 = 50053;
const MAX_LINE_BYTES: usize = 16 * 1024;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PairedPeer {
    pub id: String,
    pub node_name: String,
    pub gpu: String,
    pub wifi_ip: String,
    pub tailscale_ip: String,
    pub worker_endpoint: String,
    pub models: Vec<String>,
    pub cluster_fingerprint: String,
    pub paired_at: u64,
    pub last_seen_at: u64,
}

#[derive(Clone)]
pub struct ActivePairSession {
    pub pin: String,
    pub port: u16,
    pub bind_host: String,
    pub transport_scope: String,
    pub expires_at: u64,
    pub failed_attempts: Arc<AtomicU32>,
    pub paired_count: Arc<AtomicU32>,
    pub active: Arc<AtomicBool>,
    pub pin_exhausted: Arc<AtomicBool>,
    pub attempt_lock: Arc<tokio::sync::Mutex<()>>,
    pub shutdown_tx: Arc<Mutex<Option<oneshot::Sender<()>>>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ManagedWorkerRotationOutcome {
    pub worker_id: String,
    pub role: String,
    pub method: String,
    pub revoked_sessions: usize,
    pub verified: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

pub trait ManagedWorkerCoordinator: Send + Sync {
    fn coordinate_rotation<'a>(
        &'a self,
        new_secret: &'a str,
        new_epoch: u64,
    ) -> Pin<Box<dyn Future<Output = Vec<ManagedWorkerRotationOutcome>> + Send + 'a>>;
}

#[derive(Clone)]
pub struct PairingState {
    pub session: Arc<Mutex<Option<ActivePairSession>>>,
    pub key_epoch: Arc<AtomicU64>,
    pub rotation_lock: Arc<tokio::sync::Mutex<()>>,
    pub coordinator: Option<Arc<dyn ManagedWorkerCoordinator>>,
    pub last_pin_exhausted: Arc<AtomicBool>,
}

impl Default for PairingState {
    fn default() -> Self {
        let initial_epoch = env::var("AEROMESH_KEY_EPOCH")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&e| e > 0)
            .unwrap_or(1);
        Self {
            session: Arc::new(Mutex::new(None)),
            key_epoch: Arc::new(AtomicU64::new(initial_epoch)),
            rotation_lock: Arc::new(tokio::sync::Mutex::new(())),
            coordinator: None,
            last_pin_exhausted: Arc::new(AtomicBool::new(false)),
        }
    }
}

fn is_tailscale_ipv4(ip: &str) -> bool {
    ip.trim()
        .parse::<Ipv4Addr>()
        .map(|addr| {
            let oct = addr.octets();
            oct[0] == 100 && (64..=127).contains(&oct[1])
        })
        .unwrap_or(false)
}

fn is_loopback_host(host: &str) -> bool {
    let clean = host.trim();
    if clean.eq_ignore_ascii_case("localhost") || clean == "127.0.0.1" || clean == "::1" {
        return true;
    }
    clean
        .parse::<IpAddr>()
        .map(|a| a.is_loopback())
        .unwrap_or(false)
}

fn overlay_only_enabled() -> bool {
    env::var("AEROMESH_PAIRING_BIND_OVERLAY_ONLY")
        .ok()
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn resolve_pair_bind_host(
    requested: Option<&str>,
    ts_ip: &str,
) -> Result<(String, String), String> {
    if overlay_only_enabled() {
        if !is_tailscale_ipv4(ts_ip) {
            return Err(
                "AEROMESH_PAIRING_BIND_OVERLAY_ONLY is enabled, but no active Tailscale IPv4 interface was found."
                    .to_string(),
            );
        }
        return Ok((ts_ip.to_string(), "tailscale".to_string()));
    }
    let clean = requested.unwrap_or("0.0.0.0").trim();
    let bind = if clean.is_empty() { "0.0.0.0" } else { clean };
    if is_loopback_host(bind) {
        return Ok((bind.to_string(), "loopback".to_string()));
    }
    if is_tailscale_ipv4(bind) || is_tailscale_ipv4(ts_ip) {
        return Ok((bind.to_string(), "tailscale".to_string()));
    }
    Ok((bind.to_string(), "lan".to_string()))
}

/// Calls a managed engine process's loopback `/internal/rotate-cluster-key`
/// endpoint using the per-spawn supervisor control token.
pub async fn dispatch_supervisor_rotation(
    control_url: &str,
    supervisor_token: &str,
    new_secret: &str,
    drain_timeout_ms: u64,
) -> Result<(u64, usize), String> {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(2))
        .timeout(Duration::from_millis(drain_timeout_ms + 1500))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| format!("Failed to build rotation HTTP client: {}", e))?;

    let resp = client
        .post(control_url)
        .header("X-AeroMesh-Supervisor-Token", supervisor_token)
        .json(&json!({
            "new_secret": new_secret,
            "drain_timeout_ms": drain_timeout_ms,
        }))
        .send()
        .await
        .map_err(|e| format!("Rotation control request failed: {}", e))?;

    let status = resp.status();
    let payload: Value = resp
        .json()
        .await
        .map_err(|e| format!("Invalid rotation control response JSON: {}", e))?;

    if !status.is_success() || payload.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        let err = payload
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown error");
        return Err(format!(
            "Control endpoint rejected rotation ({}): {}",
            status, err
        ));
    }

    let epoch = payload.get("epoch").and_then(|v| v.as_u64()).unwrap_or(0);
    let revoked_sessions = payload
        .get("revoked_sessions")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    Ok((epoch, revoked_sessions))
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn random_bytes<const N: usize>() -> [u8; N] {
    let mut buf = [0u8; N];
    if getrandom::getrandom(&mut buf).is_err() {
        let mut h = Sha256::new();
        h.update(now_unix_secs().to_le_bytes());
        h.update(std::process::id().to_le_bytes());
        let digest = h.finalize();
        for i in 0..N {
            buf[i] = digest[i % digest.len()];
        }
    }
    buf
}

fn generate_six_digit_pin() -> String {
    let raw = random_bytes::<4>();
    let n = u32::from_be_bytes(raw) % 1_000_000;
    format!("{:06}", n)
}

pub fn format_pin_display(pin: &str) -> String {
    let digits: String = pin.chars().filter(|c| c.is_ascii_digit()).collect();
    if digits.len() == 6 {
        format!("{}-{}", &digits[..3], &digits[3..])
    } else {
        digits
    }
}

/// Short non-reversible visual fingerprint of `AEROMESH_WORKER_SECRET` (e.g. `KEY-A4F1-90C2`).
pub fn secret_fingerprint(secret: &str) -> String {
    let trimmed = secret.trim();
    if trimmed.is_empty() {
        return "UNSET".to_string();
    }
    let mut h = Sha256::new();
    h.update(b"aeromesh-cluster-fingerprint-v1:");
    h.update(trimmed.as_bytes());
    let digest = h.finalize();
    let hex_str = hex::encode(&digest[..4]).to_ascii_uppercase();
    format!("KEY-{}-{}", &hex_str[..4], &hex_str[4..8])
}

fn current_worker_secret() -> String {
    env::var("AEROMESH_WORKER_SECRET").unwrap_or_default()
}

fn local_node_name() -> String {
    for var in ["COMPUTERNAME", "HOSTNAME"] {
        if let Ok(val) = env::var(var) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    "AeroMesh-Node".to_string()
}

fn local_wifi_ip() -> String {
    if let Ok(sock) = std::net::UdpSocket::bind("0.0.0.0:0") {
        if sock.connect("8.8.8.8:80").is_ok() {
            if let Ok(addr) = sock.local_addr() {
                return addr.ip().to_string();
            }
        }
    }
    "127.0.0.1".to_string()
}

fn local_tailscale_ip() -> String {
    #[cfg(target_os = "windows")]
    {
        if let Ok(out) = Command::new("tailscale")
            .creation_flags(CREATE_NO_WINDOW)
            .args(["ip", "-4"])
            .output()
        {
            if out.status.success() {
                if let Some(line) = String::from_utf8_lossy(&out.stdout).lines().next() {
                    let trimmed = line.trim();
                    if !trimmed.is_empty() {
                        return trimmed.to_string();
                    }
                }
            }
        }
    }
    "Not Connected".to_string()
}

fn local_gpu_summary() -> String {
    #[cfg(target_os = "windows")]
    {
        let candidates = [
            "nvidia-smi",
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ];
        for p in candidates {
            if let Ok(out) = Command::new(p)
                .creation_flags(CREATE_NO_WINDOW)
                .args(["--query-gpu=name,memory.total", "--format=csv,noheader"])
                .output()
            {
                if out.status.success() {
                    if let Some(line) = String::from_utf8_lossy(&out.stdout).lines().next() {
                        let trimmed = line.trim();
                        if !trimmed.is_empty() {
                            return trimmed.to_string();
                        }
                    }
                }
            }
        }
    }
    "CPU / Integrated GPU".to_string()
}

fn local_llm_models() -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for dir in aeromesh_core::model_search_dirs() {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                let low = name.to_ascii_lowercase();
                if low.ends_with(".gguf")
                    && !name.contains("_stage")
                    && !name.starts_with(".aeromesh_")
                    && seen.insert(name.clone())
                {
                    out.push(name);
                }
            }
        }
    }
    out.sort();
    out
}

fn preferred_worker_endpoint(wifi_ip: &str, tailscale_ip: &str) -> String {
    if !tailscale_ip.is_empty()
        && tailscale_ip != "Not Connected"
        && tailscale_ip != "Local"
        && tailscale_ip.contains('.')
    {
        format!("{}:50052", tailscale_ip)
    } else {
        format!("{}:50052", wifi_ip)
    }
}

// ---------------------------------------------------------------------------
// Paired Peers Registry (`paired_peers.json`)
// ---------------------------------------------------------------------------

pub fn load_paired_peers() -> Vec<PairedPeer> {
    let path = aeromesh_core::paired_peers_file();
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return Vec::new();
    };
    serde_json::from_str::<Vec<PairedPeer>>(&raw).unwrap_or_default()
}

pub fn save_paired_peers(peers: &[PairedPeer]) {
    let path = aeromesh_core::paired_peers_file();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(payload) = serde_json::to_string_pretty(peers) {
        let _ = std::fs::write(&path, payload);
    }
}

pub fn upsert_paired_peer(peer: PairedPeer) -> Vec<PairedPeer> {
    let mut peers = load_paired_peers();
    if let Some(existing) = peers.iter_mut().find(|p| {
        p.id == peer.id
            || (!peer.worker_endpoint.is_empty() && p.worker_endpoint == peer.worker_endpoint)
    }) {
        *existing = peer;
    } else {
        peers.insert(0, peer);
    }
    save_paired_peers(&peers);
    peers
}

pub fn remove_paired_peer(id_or_endpoint: &str) -> Vec<PairedPeer> {
    let target = id_or_endpoint.trim();
    let mut peers = load_paired_peers();
    peers.retain(|p| p.id != target && p.worker_endpoint != target);
    save_paired_peers(&peers);
    peers
}

// ---------------------------------------------------------------------------
// Invite Code & Target Validation
// ---------------------------------------------------------------------------

/// Parses either a compact invite string (`AERO-192.168.1.42:50053-842917`)
/// or explicit `(host, pin)` inputs.
fn parse_join_target(
    invite: &str,
    host_raw: &str,
    pin_raw: &str,
) -> Result<(String, u16, String), String> {
    let mut host_part = host_raw.trim().to_string();
    let mut pin_part = pin_raw.trim().to_string();

    let inv = invite.trim();
    if !inv.is_empty() {
        let stripped = inv
            .strip_prefix("AERO-")
            .or_else(|| inv.strip_prefix("aero-"))
            .unwrap_or(inv);
        if let Some((h, p)) = stripped.rsplit_once('-') {
            host_part = h.trim().to_string();
            pin_part = p.trim().to_string();
        } else {
            return Err(
                "Invalid invite code format (expected AERO-<ip>:50053-<6-digit-pin>).".to_string(),
            );
        }
    }

    let pin_digits: String = pin_part.chars().filter(|c| c.is_ascii_digit()).collect();
    if pin_digits.len() != 6 {
        return Err("Pairing code must be exactly 6 digits (e.g. 482-915).".to_string());
    }

    let cleaned_host = host_part
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/');
    if cleaned_host.is_empty() || cleaned_host.contains('/') || cleaned_host.contains(' ') {
        return Err("Enter a valid peer IP address or hostname.".to_string());
    }

    let (host, port) = if let Some((h, p_str)) = cleaned_host.rsplit_once(':') {
        if let Ok(port_num) = p_str.parse::<u16>() {
            (h.trim().to_string(), port_num)
        } else {
            return Err("Invalid pairing port number.".to_string());
        }
    } else {
        (cleaned_host.to_string(), DEFAULT_PAIR_PORT)
    };

    if port < 1024 {
        return Err("Pairing port must be between 1024 and 65535.".to_string());
    }

    // Block cloud metadata link-local addresses
    if let Ok(ip) = host.parse::<IpAddr>() {
        if let IpAddr::V4(v4) = ip {
            let oct = v4.octets();
            if oct[0] == 169 && oct[1] == 254 {
                return Err(
                    "Link-local metadata addresses are not permitted for pairing.".to_string(),
                );
            }
        }
    } else {
        let valid_hostname = !host.is_empty()
            && host.len() <= 253
            && host
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-'));
        if !valid_hostname {
            return Err("Invalid peer hostname.".to_string());
        }
    }

    Ok((host, port, pin_digits))
}

async fn read_bounded_json_line(
    reader: &mut BufReader<tokio::net::tcp::ReadHalf<'_>>,
) -> Result<Value, String> {
    let mut line = String::new();
    let n = tokio::time::timeout(Duration::from_secs(20), reader.read_line(&mut line))
        .await
        .map_err(|_| "Timed out waiting for peer message.".to_string())?
        .map_err(|e| format!("Socket read error: {}", e))?;
    if n == 0 {
        return Err("Peer closed connection.".to_string());
    }
    if line.len() > MAX_LINE_BYTES {
        return Err("Peer message exceeded maximum allowed length.".to_string());
    }
    serde_json::from_str::<Value>(line.trim()).map_err(|_| "Malformed JSON from peer.".to_string())
}

async fn write_json_line(
    writer: &mut tokio::net::tcp::WriteHalf<'_>,
    val: &Value,
) -> Result<(), String> {
    let mut raw = serde_json::to_string(val).map_err(|e| e.to_string())?;
    raw.push('\n');
    tokio::time::timeout(Duration::from_secs(8), writer.write_all(raw.as_bytes()))
        .await
        .map_err(|_| "Timed out writing to peer.".to_string())?
        .map_err(|e| format!("Socket write error: {}", e))?;
    let _ = writer.flush().await;
    Ok(())
}

// ---------------------------------------------------------------------------
// Host Pairing Session TCP Listener (`0.0.0.0:50053`)
// ---------------------------------------------------------------------------

async fn handle_pair_client(
    mut stream: TcpStream,
    peer_addr: SocketAddr,
    session: ActivePairSession,
    key_epoch: u64,
    last_pin_exhausted: Arc<AtomicBool>,
) {
    let (rd, mut wr) = stream.split();
    let mut reader = BufReader::new(rd);

    let wifi_ip = local_wifi_ip();
    let ts_ip = local_tailscale_ip();
    let node_name = local_node_name();
    let gpu = local_gpu_summary();
    let models = local_llm_models();
    let worker_endpoint = preferred_worker_endpoint(&wifi_ip, &ts_ip);
    let secret = current_worker_secret();
    let fp = secret_fingerprint(&secret);

    let (session_id, pake_session) = {
        let _guard = session.attempt_lock.lock().await;
        let now = now_unix_secs();
        let exhausted = session.pin_exhausted.load(Ordering::Relaxed);
        let consumed = session.paired_count.load(Ordering::Relaxed) > 0;
        if exhausted
            || consumed
            || !session.active.load(Ordering::Relaxed)
            || now >= session.expires_at
        {
            let err_code = if exhausted {
                "pin_exhausted"
            } else {
                "pairing_session_unavailable"
            };
            let _ = write_json_line(
                &mut wr,
                &json!({
                    "ok": false,
                    "protocol": PAIR_PROTOCOL_V2,
                    "version": PAIR_PROTOCOL_VERSION,
                    "error": err_code,
                    "detail": "Pairing session expired, exhausted, or already consumed."
                }),
            )
            .await;
            return;
        }

        let sid = hex::encode(random_bytes::<16>());
        let pin_copy = session.pin.clone();
        let host_copy = node_name.clone();
        let sid_copy = sid.clone();
        let pake_res = tokio::task::spawn_blocking(move || {
            Spake2HostSession::new(host_copy, sid_copy, &pin_copy)
        })
        .await;
        match pake_res {
            Ok(Ok(pake)) => (sid, pake),
            _ => return,
        }
    };

    let init_banner = json!({
        "ok": true,
        "op": "PAIR_INIT",
        "protocol": PAIR_PROTOCOL_V2,
        "version": PAIR_PROTOCOL_VERSION,
        "session_id": session_id,
        "host_id": node_name,
        "pB": hex::encode(pake_session.public_message_bytes()),
        "node_name": node_name,
        "gpu": gpu,
        "wifi_ip": wifi_ip,
        "tailscale_ip": ts_ip,
        "worker_endpoint": worker_endpoint,
        "models": models,
        "cluster_fingerprint": fp,
        "transport_scope": session.transport_scope,
        "expires_in": session.expires_at.saturating_sub(now_unix_secs())
    });
    if write_json_line(&mut wr, &init_banner).await.is_err() {
        return;
    }

    let auth_msg = match read_bounded_json_line(&mut reader).await {
        Ok(v) => v,
        Err(_) => return,
    };

    let op = auth_msg.get("op").and_then(|v| v.as_str()).unwrap_or("");
    if op == "probe" {
        let _ = write_json_line(
            &mut wr,
            &json!({
                "ok": true,
                "protocol": PAIR_PROTOCOL_V2,
                "version": PAIR_PROTOCOL_VERSION,
                "node_name": node_name,
                "gpu": gpu,
                "wifi_ip": wifi_ip,
                "tailscale_ip": ts_ip,
                "pair_port": session.port,
                "transport_scope": session.transport_scope,
                "expires_in": session.expires_at.saturating_sub(now_unix_secs()),
                "cluster_fingerprint": fp
            }),
        )
        .await;
        return;
    }

    let proto = auth_msg
        .get("protocol")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let ver = auth_msg
        .get("version")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    if proto != PAIR_PROTOCOL_V2 || ver != u64::from(PAIR_PROTOCOL_VERSION) || op != "PAIR_AUTH" {
        let _ = write_json_line(
            &mut wr,
            &json!({
                "ok": false,
                "protocol": PAIR_PROTOCOL_V2,
                "version": PAIR_PROTOCOL_VERSION,
                "error": "unsupported_pairing_protocol",
                "min_version": PAIR_PROTOCOL_VERSION,
                "detail": "Peer sent an unsupported or legacy pairing frame; aeromesh-pair-v2 is required."
            }),
        )
        .await;
        return;
    }

    if auth_msg.get("session_id").and_then(|v| v.as_str()) != Some(session_id.as_str()) {
        let _ = write_json_line(
            &mut wr,
            &json!({
                "ok": false,
                "protocol": PAIR_PROTOCOL_V2,
                "version": PAIR_PROTOCOL_VERSION,
                "error": "session_mismatch",
                "detail": "Pairing session ID mismatch."
            }),
        )
        .await;
        return;
    }

    let joiner_id = auth_msg
        .get("joiner_id")
        .or_else(|| auth_msg.get("node_name"))
        .and_then(|v| v.as_str())
        .unwrap_or("Remote-Node")
        .chars()
        .take(80)
        .collect::<String>();

    let pa_bytes = auth_msg
        .get("pA")
        .and_then(|v| v.as_str())
        .and_then(|s| hex::decode(s).ok())
        .unwrap_or_default();
    let confirm_joiner = auth_msg
        .get("confirm_joiner")
        .and_then(|v| v.as_str())
        .and_then(|s| hex::decode(s).ok())
        .unwrap_or_default();

    let secret_payload = json!({
        "worker_secret": secret,
        "cluster_fingerprint": fp,
        "key_epoch": key_epoch,
        "host_id": node_name
    })
    .to_string();

    let finish_out = {
        let _guard = session.attempt_lock.lock().await;
        let now = now_unix_secs();
        let exhausted = session.pin_exhausted.load(Ordering::Relaxed);
        let fails_so_far = session.failed_attempts.load(Ordering::Relaxed);
        let consumed = session.paired_count.load(Ordering::Relaxed) > 0;
        if exhausted
            || fails_so_far >= PAIR_MAX_FAILED_ATTEMPTS
            || consumed
            || !session.active.load(Ordering::Relaxed)
            || now >= session.expires_at
        {
            let err_code = if exhausted || fails_so_far >= PAIR_MAX_FAILED_ATTEMPTS {
                "pin_exhausted"
            } else {
                "pairing_session_unavailable"
            };
            let _ = write_json_line(
                &mut wr,
                &json!({
                    "ok": false,
                    "protocol": PAIR_PROTOCOL_V2,
                    "version": PAIR_PROTOCOL_VERSION,
                    "error": err_code,
                    "detail": "Pairing session locked, expired, or already completed."
                }),
            )
            .await;
            return;
        }

        match pake_session.finish_and_seal(
            &joiner_id,
            &pa_bytes,
            &confirm_joiner,
            secret_payload.as_bytes(),
        ) {
            Ok(out) => {
                session.paired_count.fetch_add(1, Ordering::Relaxed);
                session.active.store(false, Ordering::Relaxed);
                out
            }
            Err(e) => {
                let fails = session.failed_attempts.fetch_add(1, Ordering::Relaxed) + 1;
                if fails >= PAIR_MAX_FAILED_ATTEMPTS {
                    session.pin_exhausted.store(true, Ordering::Relaxed);
                    last_pin_exhausted.store(true, Ordering::Relaxed);
                    session.active.store(false, Ordering::Relaxed);
                    if let Ok(mut tx) = session.shutdown_tx.lock() {
                        if let Some(s) = tx.take() {
                            let _ = s.send(());
                        }
                    }
                    let _ = write_json_line(
                        &mut wr,
                        &json!({
                            "ok": false,
                            "protocol": PAIR_PROTOCOL_V2,
                            "version": PAIR_PROTOCOL_VERSION,
                            "error": "pin_exhausted",
                            "attempts_remaining": 0,
                            "detail": "Too many invalid pairing attempts. Pairing session locked and closed."
                        }),
                    )
                    .await;
                } else {
                    let remaining = PAIR_MAX_FAILED_ATTEMPTS.saturating_sub(fails);
                    let err_str = e.to_string();
                    let err_code = if err_str.contains("point") || err_str.contains("curve") {
                        "invalid_point"
                    } else {
                        "invalid_pin"
                    };
                    let _ = write_json_line(
                        &mut wr,
                        &json!({
                            "ok": false,
                            "protocol": PAIR_PROTOCOL_V2,
                            "version": PAIR_PROTOCOL_VERSION,
                            "error": err_code,
                            "attempts_remaining": remaining,
                            "detail": format!("Invalid pairing credentials ({} attempts remaining).", remaining)
                        }),
                    )
                    .await;
                }
                return;
            }
        }
    };

    // Record joining peer in local paired_peers.json
    let peer_node_name = auth_msg
        .get("node_name")
        .and_then(|v| v.as_str())
        .unwrap_or(&joiner_id)
        .chars()
        .take(80)
        .collect::<String>();
    let peer_gpu = auth_msg
        .get("gpu")
        .and_then(|v| v.as_str())
        .unwrap_or("GPU / CPU")
        .chars()
        .take(120)
        .collect::<String>();
    let peer_wifi = auth_msg
        .get("wifi_ip")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty() && *s != "127.0.0.1")
        .map(|s| s.to_string())
        .unwrap_or_else(|| peer_addr.ip().to_string());
    let peer_ts = auth_msg
        .get("tailscale_ip")
        .and_then(|v| v.as_str())
        .unwrap_or("Not Connected")
        .to_string();
    let peer_worker_ep = auth_msg
        .get("worker_endpoint")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty() && !s.starts_with("127.0.0.1"))
        .map(|s| s.to_string())
        .unwrap_or_else(|| preferred_worker_endpoint(&peer_wifi, &peer_ts));
    let peer_models: Vec<String> = auth_msg
        .get("models")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .take(100)
                .collect()
        })
        .unwrap_or_default();

    let peer_id = hex::encode(&Sha256::digest(peer_worker_ep.as_bytes())[..6]);
    let ts_now = now_unix_secs();
    upsert_paired_peer(PairedPeer {
        id: peer_id,
        node_name: peer_node_name,
        gpu: peer_gpu,
        wifi_ip: peer_wifi,
        tailscale_ip: peer_ts,
        worker_endpoint: peer_worker_ep,
        models: peer_models,
        cluster_fingerprint: fp,
        paired_at: ts_now,
        last_seen_at: ts_now,
    });

    let _ = write_json_line(
        &mut wr,
        &json!({
            "ok": true,
            "op": "PAIR_FINISH",
            "protocol": PAIR_PROTOCOL_V2,
            "version": PAIR_PROTOCOL_VERSION,
            "session_id": session_id,
            "confirm_host": hex::encode(finish_out.confirm_host),
            "nonce": hex::encode(finish_out.nonce),
            "ciphertext": hex::encode(finish_out.ciphertext)
        }),
    )
    .await;

    // Close ephemeral listener cleanly after single-use consumption.
    if let Ok(mut tx) = session.shutdown_tx.lock() {
        if let Some(s) = tx.take() {
            let _ = s.send(());
        }
    }
}

// ---------------------------------------------------------------------------
// HTTP Endpoints (`/api/cluster/pair/*`)
// ---------------------------------------------------------------------------

pub fn build_pair_status_payload(state: &PairingState) -> Value {
    let secret = current_worker_secret();
    let fp = secret_fingerprint(&secret);
    let wifi_ip = local_wifi_ip();
    let ts_ip = local_tailscale_ip();
    let local_models = local_llm_models();
    let now = now_unix_secs();
    let (_, default_scope) = resolve_pair_bind_host(None, &ts_ip)
        .unwrap_or_else(|_| ("0.0.0.0".to_string(), "lan".to_string()));

    let mut active_scope = default_scope;
    let mut active_session_json = Value::Null;
    if let Ok(mut guard) = state.session.lock() {
        if let Some(sess) = guard.as_ref() {
            let alive = sess.active.load(Ordering::Relaxed)
                && !sess.pin_exhausted.load(Ordering::Relaxed)
                && now < sess.expires_at;
            if alive {
                active_scope = sess.transport_scope.clone();
                let primary_host = if is_tailscale_ipv4(&ts_ip) {
                    &ts_ip
                } else {
                    &wifi_ip
                };
                let invite_lan = format!("AERO-{}:{}-{}", wifi_ip, sess.port, sess.pin);
                let invite_primary = format!("AERO-{}:{}-{}", primary_host, sess.port, sess.pin);
                active_session_json = json!({
                    "active": true,
                    "protocol": PAIR_PROTOCOL_V2,
                    "protocol_version": PAIR_PROTOCOL_VERSION,
                    "transport_scope": sess.transport_scope,
                    "pin": sess.pin,
                    "pin_formatted": format_pin_display(&sess.pin),
                    "port": sess.port,
                    "expires_in": sess.expires_at.saturating_sub(now),
                    "failed_attempts": sess.failed_attempts.load(Ordering::Relaxed),
                    "max_attempts": PAIR_MAX_FAILED_ATTEMPTS,
                    "paired_count": sess.paired_count.load(Ordering::Relaxed),
                    "pin_exhausted": sess.pin_exhausted.load(Ordering::Relaxed),
                    "invite_code": invite_primary,
                    "invite_lan": invite_lan
                });
            } else {
                *guard = None;
            }
        }
    }

    let peers: Vec<Value> = load_paired_peers()
        .into_iter()
        .map(|p| {
            let secret_synced = p.cluster_fingerprint == fp && fp != "UNSET";
            let shared_models: Vec<String> = p
                .models
                .iter()
                .filter(|m| local_models.contains(*m))
                .cloned()
                .collect();
            json!({
                "id": p.id,
                "node_name": p.node_name,
                "gpu": p.gpu,
                "wifi_ip": p.wifi_ip,
                "tailscale_ip": p.tailscale_ip,
                "worker_endpoint": p.worker_endpoint,
                "models": p.models,
                "shared_models": shared_models,
                "cluster_fingerprint": p.cluster_fingerprint,
                "secret_synced": secret_synced,
                "paired_at": p.paired_at,
                "last_seen_at": p.last_seen_at
            })
        })
        .collect();

    json!({
        "node_name": local_node_name(),
        "gpu": local_gpu_summary(),
        "wifi_ip": wifi_ip,
        "tailscale_ip": ts_ip,
        "worker_endpoint": preferred_worker_endpoint(&wifi_ip, &ts_ip),
        "secret_configured": !secret.trim().is_empty(),
        "cluster_fingerprint": fp,
        "protocol": PAIR_PROTOCOL_V2,
        "protocol_version": PAIR_PROTOCOL_VERSION,
        "transport_scope": active_scope,
        "overlay_only": overlay_only_enabled(),
        "pin_exhausted": state.last_pin_exhausted.load(Ordering::Relaxed),
        "local_models": local_models,
        "session": active_session_json,
        "paired_peers": peers
    })
}

pub async fn get_pair_status(State(state): State<PairingState>) -> impl IntoResponse {
    (StatusCode::OK, Json(build_pair_status_payload(&state)))
}

pub async fn post_pair_start(State(state): State<PairingState>) -> impl IntoResponse {
    // Stop any previous active session cleanly
    if let Ok(mut guard) = state.session.lock() {
        if let Some(prev) = guard.take() {
            prev.active.store(false, Ordering::Relaxed);
            if let Ok(mut tx) = prev.shutdown_tx.lock() {
                if let Some(s) = tx.take() {
                    let _ = s.send(());
                }
            }
        }
    }

    let ts_ip = local_tailscale_ip();
    let (bind_host, transport_scope) = match resolve_pair_bind_host(None, &ts_ip) {
        Ok(v) => v,
        Err(e) => {
            return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"detail": e})));
        }
    };

    // Bind ephemeral TCP pairing listener on 50053..=50058
    let mut listener_opt = None;
    let mut bound_port = DEFAULT_PAIR_PORT;
    for port in DEFAULT_PAIR_PORT..=(DEFAULT_PAIR_PORT + 5) {
        if let Ok(l) = TcpListener::bind((bind_host.as_str(), port)).await {
            listener_opt = Some(l);
            bound_port = port;
            break;
        }
    }
    let Some(listener) = listener_opt else {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(
                json!({"detail": format!("Could not bind pairing port 50053 on {} (check firewall or existing session).", bind_host)}),
            ),
        );
    };

    let pin = generate_six_digit_pin();
    let expires_at = now_unix_secs() + PAIR_SESSION_TTL_SECS;
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
    state.last_pin_exhausted.store(false, Ordering::Relaxed);

    let session = ActivePairSession {
        pin,
        port: bound_port,
        bind_host,
        transport_scope,
        expires_at,
        failed_attempts: Arc::new(AtomicU32::new(0)),
        paired_count: Arc::new(AtomicU32::new(0)),
        active: Arc::new(AtomicBool::new(true)),
        pin_exhausted: Arc::new(AtomicBool::new(false)),
        attempt_lock: Arc::new(tokio::sync::Mutex::new(())),
        shutdown_tx: Arc::new(Mutex::new(Some(shutdown_tx))),
    };

    if let Ok(mut guard) = state.session.lock() {
        *guard = Some(session.clone());
    }

    let state_clone = state.clone();
    let sess_loop = session.clone();
    let key_epoch = state.key_epoch.load(Ordering::Relaxed);
    let last_exhausted = state.last_pin_exhausted.clone();
    tokio::spawn(async move {
        let sleep_ttl = tokio::time::sleep(Duration::from_secs(PAIR_SESSION_TTL_SECS));
        tokio::pin!(sleep_ttl);

        loop {
            tokio::select! {
                _ = &mut shutdown_rx => {
                    break;
                }
                _ = &mut sleep_ttl => {
                    break;
                }
                accept_res = listener.accept() => {
                    if !sess_loop.active.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Ok((stream, addr)) = accept_res {
                        let s_ref = sess_loop.clone();
                        let lex_ref = last_exhausted.clone();
                        tokio::spawn(async move {
                            handle_pair_client(stream, addr, s_ref, key_epoch, lex_ref).await;
                        });
                    }
                }
            }
        }
        sess_loop.active.store(false, Ordering::Relaxed);
        if let Ok(mut guard) = state_clone.session.lock() {
            if let Some(cur) = guard.as_ref() {
                if cur.pin == sess_loop.pin {
                    *guard = None;
                }
            }
        }
    });

    (
        StatusCode::OK,
        Json(json!({"status": "started", "pair_status": build_pair_status_payload(&state)})),
    )
}

pub async fn post_pair_stop(State(state): State<PairingState>) -> impl IntoResponse {
    if let Ok(mut guard) = state.session.lock() {
        if let Some(prev) = guard.take() {
            prev.active.store(false, Ordering::Relaxed);
            if let Ok(mut tx) = prev.shutdown_tx.lock() {
                if let Some(s) = tx.take() {
                    let _ = s.send(());
                }
            }
        }
    }
    (
        StatusCode::OK,
        Json(json!({"status": "stopped", "pair_status": build_pair_status_payload(&state)})),
    )
}

#[derive(Deserialize)]
pub struct PairJoinReq {
    pub invite_code: Option<String>,
    pub host: Option<String>,
    pub pin: Option<String>,
}

pub async fn post_pair_join(
    State(state): State<PairingState>,
    Json(req): Json<PairJoinReq>,
) -> impl IntoResponse {
    let invite = req.invite_code.unwrap_or_default();
    let host_raw = req.host.unwrap_or_default();
    let pin_raw = req.pin.unwrap_or_default();

    let (host, port, pin_digits) = match parse_join_target(&invite, &host_raw, &pin_raw) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"detail": e}))),
    };

    let target = format!("{}:{}", host, port);
    let mut stream = match tokio::time::timeout(Duration::from_secs(6), TcpStream::connect(&target))
        .await
    {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(
                    json!({"detail": format!("Could not connect to pairing host {}: {}", target, e)}),
                ),
            )
        }
        Err(_) => {
            return (
                StatusCode::GATEWAY_TIMEOUT,
                Json(
                    json!({"detail": format!("Timed out connecting to pairing host {} (ensure 'Host Pairing Session' is open on that PC and port {} is allowed).", target, port)}),
                ),
            )
        }
    };

    let (rd, mut wr) = stream.split();
    let mut reader = BufReader::new(rd);

    let init_msg = match read_bounded_json_line(&mut reader).await {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_GATEWAY, Json(json!({"detail": e}))),
    };
    if init_msg.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        let err = init_msg
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("Host rejected pairing connection.");
        if err == "pin_exhausted" {
            return (
                StatusCode::UNAUTHORIZED,
                Json(
                    json!({"detail": "pin_exhausted: Host pairing session is locked after too many wrong attempts. Start a new pairing session on the host."}),
                ),
            );
        }
        let msg = init_msg
            .get("detail")
            .and_then(|v| v.as_str())
            .unwrap_or(err);
        return (StatusCode::BAD_REQUEST, Json(json!({"detail": msg})));
    }

    let host_proto = init_msg
        .get("protocol")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let host_ver = init_msg
        .get("version")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    if host_proto != PAIR_PROTOCOL_V2 || host_ver != u64::from(PAIR_PROTOCOL_VERSION) {
        return (
            StatusCode::BAD_REQUEST,
            Json(
                json!({"detail": "unsupported_pairing_protocol: Peer is running an older incompatible pairing protocol; update the peer node before pairing."}),
            ),
        );
    }

    let session_id = init_msg
        .get("session_id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let host_id = init_msg
        .get("host_id")
        .or_else(|| init_msg.get("node_name"))
        .and_then(|v| v.as_str())
        .unwrap_or(&host)
        .trim()
        .to_string();
    let pb_bytes = match init_msg
        .get("pB")
        .and_then(|v| v.as_str())
        .and_then(|s| hex::decode(s).ok())
        .filter(|b| b.len() == 65)
    {
        Some(b) => b,
        None => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({"detail": "Invalid SPAKE2 pB point in pairing handshake."})),
            )
        }
    };
    if session_id.is_empty() {
        return (
            StatusCode::BAD_GATEWAY,
            Json(json!({"detail": "Missing pairing session_id from host."})),
        );
    }

    let my_name = local_node_name();
    let my_wifi = local_wifi_ip();
    let my_ts = local_tailscale_ip();
    let my_name_copy = my_name.clone();
    let pin_copy = pin_digits.clone();
    let host_id_copy = host_id.clone();
    let session_id_copy = session_id.clone();
    let (mut joiner_session, j_start) = match tokio::task::spawn_blocking(move || {
        let mut js = Spake2JoinerSession::new(my_name_copy, &pin_copy)?;
        let out = js.start(&host_id_copy, &session_id_copy, &pb_bytes)?;
        Ok::<_, anyhow::Error>((js, out))
    })
    .await
    {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"detail": format!("SPAKE2 handshake failed: {}", e)})),
            )
        }
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"detail": format!("SPAKE2 task failed: {}", e)})),
            )
        }
    };

    let auth_frame = json!({
        "op": "PAIR_AUTH",
        "protocol": PAIR_PROTOCOL_V2,
        "version": PAIR_PROTOCOL_VERSION,
        "session_id": session_id,
        "joiner_id": my_name,
        "pA": hex::encode(j_start.pa),
        "confirm_joiner": hex::encode(j_start.confirm_joiner),
        "node_name": local_node_name(),
        "gpu": local_gpu_summary(),
        "wifi_ip": my_wifi,
        "tailscale_ip": my_ts,
        "worker_endpoint": preferred_worker_endpoint(&my_wifi, &my_ts),
        "models": local_llm_models()
    });
    if let Err(e) = write_json_line(&mut wr, &auth_frame).await {
        return (StatusCode::BAD_GATEWAY, Json(json!({"detail": e})));
    }

    let resp = match read_bounded_json_line(&mut reader).await {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_GATEWAY, Json(json!({"detail": e}))),
    };
    if resp.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        let err = resp
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or("Pairing code rejected by host.");
        if err == "pin_exhausted" {
            return (
                StatusCode::UNAUTHORIZED,
                Json(
                    json!({"detail": "pin_exhausted: Too many invalid attempts; host locked and closed this pairing session."}),
                ),
            );
        }
        if err == "unsupported_pairing_protocol" {
            return (
                StatusCode::BAD_REQUEST,
                Json(
                    json!({"detail": "unsupported_pairing_protocol: Peer is running an older incompatible pairing protocol; update the peer node before pairing."}),
                ),
            );
        }
        let msg = resp.get("detail").and_then(|v| v.as_str()).unwrap_or(err);
        return (StatusCode::UNAUTHORIZED, Json(json!({"detail": msg})));
    }

    let resp_proto = resp.get("protocol").and_then(|v| v.as_str()).unwrap_or("");
    let resp_ver = resp.get("version").and_then(|v| v.as_u64()).unwrap_or(0);
    let resp_sid = resp
        .get("session_id")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if resp_proto != PAIR_PROTOCOL_V2
        || resp_ver != u64::from(PAIR_PROTOCOL_VERSION)
        || resp_sid != session_id
    {
        return (
            StatusCode::BAD_GATEWAY,
            Json(json!({"detail": "Invalid PAIR_FINISH envelope from host."})),
        );
    }

    let confirm_host = resp
        .get("confirm_host")
        .and_then(|v| v.as_str())
        .and_then(|s| hex::decode(s).ok())
        .unwrap_or_default();
    let nonce = resp
        .get("nonce")
        .and_then(|v| v.as_str())
        .and_then(|s| hex::decode(s).ok())
        .unwrap_or_default();
    let ct = resp
        .get("ciphertext")
        .and_then(|v| v.as_str())
        .and_then(|s| hex::decode(s).ok())
        .unwrap_or_default();

    let plaintext = match joiner_session.verify_and_decrypt(&confirm_host, &nonce, &ct) {
        Ok(p) => p,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(
                    json!({"detail": format!("Mutual host authentication or decryption failed: {}", e)}),
                ),
            )
        }
    };
    let Ok(payload_json) = serde_json::from_slice::<Value>(&plaintext) else {
        return (
            StatusCode::BAD_GATEWAY,
            Json(json!({"detail": "Decrypted pairing payload was malformed."})),
        );
    };
    let new_secret = payload_json
        .get("worker_secret")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if new_secret.len() < 16 {
        return (
            StatusCode::BAD_GATEWAY,
            Json(json!({"detail": "Host did not provide a valid cluster secret."})),
        );
    }

    if let Err(e) = aeromesh_core::upsert_env_var("AEROMESH_WORKER_SECRET", new_secret) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": format!("Synced secret could not be saved to .env: {}", e)})),
        );
    }

    let fp = secret_fingerprint(new_secret);
    let host_name = init_msg
        .get("node_name")
        .and_then(|v| v.as_str())
        .unwrap_or(&host)
        .to_string();
    let host_gpu = init_msg
        .get("gpu")
        .and_then(|v| v.as_str())
        .unwrap_or("GPU / CPU")
        .to_string();
    let host_wifi = init_msg
        .get("wifi_ip")
        .and_then(|v| v.as_str())
        .unwrap_or(&host)
        .to_string();
    let host_ts = init_msg
        .get("tailscale_ip")
        .and_then(|v| v.as_str())
        .unwrap_or("Not Connected")
        .to_string();
    let host_worker_ep = init_msg
        .get("worker_endpoint")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty() && !s.starts_with("127.0.0.1"))
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("{}:50052", host));
    let host_models: Vec<String> = init_msg
        .get("models")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .take(100)
                .collect()
        })
        .unwrap_or_default();

    let peer_id = hex::encode(&Sha256::digest(host_worker_ep.as_bytes())[..6]);
    let ts_now = now_unix_secs();
    upsert_paired_peer(PairedPeer {
        id: peer_id,
        node_name: host_name.clone(),
        gpu: host_gpu,
        wifi_ip: host_wifi,
        tailscale_ip: host_ts,
        worker_endpoint: host_worker_ep,
        models: host_models,
        cluster_fingerprint: fp.clone(),
        paired_at: ts_now,
        last_seen_at: ts_now,
    });

    (
        StatusCode::OK,
        Json(json!({
            "status": "paired",
            "protocol": PAIR_PROTOCOL_V2,
            "protocol_version": PAIR_PROTOCOL_VERSION,
            "paired_with": host_name,
            "cluster_fingerprint": fp,
            "pair_status": build_pair_status_payload(&state)
        })),
    )
}

pub async fn get_pair_discover() -> impl IntoResponse {
    let mut candidates: HashMap<String, String> = HashMap::new();
    let my_wifi = local_wifi_ip();
    let my_ts = local_tailscale_ip();

    #[cfg(target_os = "windows")]
    {
        if let Ok(out) = Command::new("tailscale")
            .creation_flags(CREATE_NO_WINDOW)
            .args(["status", "--json"])
            .output()
        {
            if out.status.success() {
                if let Ok(v) = serde_json::from_slice::<Value>(&out.stdout) {
                    if let Some(peers) = v.get("Peer").and_then(|p| p.as_object()) {
                        for peer in peers.values() {
                            if peer.get("Online").and_then(|o| o.as_bool()) == Some(true) {
                                if let Some(ips) =
                                    peer.get("TailscaleIPs").and_then(|i| i.as_array())
                                {
                                    for ip in ips.iter().filter_map(|x| x.as_str()) {
                                        if ip.contains('.') && ip != my_ts {
                                            candidates
                                                .insert(ip.to_string(), "Tailscale".to_string());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Ok(out) = Command::new("arp")
            .creation_flags(CREATE_NO_WINDOW)
            .arg("-a")
            .output()
        {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                if line.contains("dynamic") {
                    if let Some(ip_tok) = line.split_whitespace().next() {
                        if ip_tok != my_wifi
                            && !ip_tok.ends_with(".255")
                            && !ip_tok.starts_with("224.")
                            && !ip_tok.starts_with("239.")
                        {
                            candidates
                                .entry(ip_tok.to_string())
                                .or_insert_with(|| "Wi-Fi LAN".to_string());
                        }
                    }
                }
            }
        }
    }
    let _ = (&my_wifi, &my_ts);

    let mut handles = Vec::new();
    for (ip, net_type) in candidates {
        handles.push(tokio::spawn(async move {
            let target = format!("{}:{}", ip, DEFAULT_PAIR_PORT);
            let Ok(Ok(mut stream)) =
                tokio::time::timeout(Duration::from_millis(450), TcpStream::connect(&target)).await
            else {
                return None;
            };
            let (rd, _wr) = stream.split();
            let mut reader = BufReader::new(rd);
            let info = read_bounded_json_line(&mut reader).await.ok()?;
            if info.get("ok").and_then(|v| v.as_bool()) != Some(true)
                || info.get("protocol").and_then(|v| v.as_str()) != Some(PAIR_PROTOCOL_V2)
                || info.get("version").and_then(|v| v.as_u64()) != Some(u64::from(PAIR_PROTOCOL_VERSION))
            {
                return None;
            }
            Some(json!({
                "host": ip,
                "port": DEFAULT_PAIR_PORT,
                "network": net_type,
                "node_name": info.get("node_name").and_then(|v| v.as_str()).unwrap_or("AeroMesh-Host"),
                "gpu": info.get("gpu").and_then(|v| v.as_str()).unwrap_or("GPU / CPU"),
                "expires_in": info.get("expires_in").and_then(|v| v.as_u64()).unwrap_or(0),
                "cluster_fingerprint": info.get("cluster_fingerprint").and_then(|v| v.as_str()).unwrap_or(""),
                "protocol_version": PAIR_PROTOCOL_VERSION,
                "transport_scope": info.get("transport_scope").and_then(|v| v.as_str()).unwrap_or("lan")
            }))
        }));
    }

    let mut hosts = Vec::new();
    for h in handles {
        if let Ok(Some(item)) = h.await {
            hosts.push(item);
        }
    }

    (StatusCode::OK, Json(json!({"pairing_hosts": hosts})))
}

pub async fn post_pair_rotate_secret(State(state): State<PairingState>) -> impl IntoResponse {
    let _rot_guard = state.rotation_lock.lock().await;

    // Close any active pairing session first so old code cannot leak the new secret
    if let Ok(mut guard) = state.session.lock() {
        if let Some(prev) = guard.take() {
            prev.active.store(false, Ordering::Relaxed);
            if let Ok(mut tx) = prev.shutdown_tx.lock() {
                if let Some(s) = tx.take() {
                    let _ = s.send(());
                }
            }
        }
    }

    let new_secret = hex::encode(random_bytes::<32>());
    let new_epoch = state.key_epoch.fetch_add(1, Ordering::SeqCst) + 1;
    if let Err(e) = aeromesh_core::upsert_env_var("AEROMESH_WORKER_SECRET", &new_secret) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(
                json!({"status": "failed", "detail": format!("Failed to rotate cluster secret: {}", e)}),
            ),
        );
    }
    let _ = aeromesh_core::upsert_env_var("AEROMESH_KEY_EPOCH", &new_epoch.to_string());

    let managed_workers = if let Some(ref coord) = state.coordinator {
        coord.coordinate_rotation(&new_secret, new_epoch).await
    } else {
        Vec::new()
    };

    let unmanaged_peers: Vec<String> = load_paired_peers()
        .into_iter()
        .map(|p| {
            if !p.id.trim().is_empty() {
                p.id
            } else if !p.node_name.trim().is_empty() {
                p.node_name
            } else {
                p.worker_endpoint
            }
        })
        .collect();

    let any_failed = managed_workers.iter().any(|w| !w.verified);
    let (http_status, status_str) = if any_failed {
        (StatusCode::INTERNAL_SERVER_ERROR, "failed")
    } else if !unmanaged_peers.is_empty() {
        (StatusCode::OK, "partial_manual_action_required")
    } else {
        (StatusCode::OK, "completed")
    };

    (
        http_status,
        Json(json!({
            "status": status_str,
            "key_epoch": new_epoch,
            "cluster_fingerprint": secret_fingerprint(&new_secret),
            "managed_workers": managed_workers,
            "unmanaged_peers_requiring_rejoin": unmanaged_peers,
            "pair_status": build_pair_status_payload(&state)
        })),
    )
}

#[derive(Deserialize)]
pub struct UnpairReq {
    pub id: String,
}

pub async fn post_pair_remove(
    State(state): State<PairingState>,
    Json(req): Json<UnpairReq>,
) -> impl IntoResponse {
    remove_paired_peer(&req.id);
    (
        StatusCode::OK,
        Json(json!({"status": "removed", "pair_status": build_pair_status_payload(&state)})),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::response::IntoResponse;

    struct MockCoordinator {
        outcomes: Vec<ManagedWorkerRotationOutcome>,
    }

    impl ManagedWorkerCoordinator for MockCoordinator {
        fn coordinate_rotation<'a>(
            &'a self,
            _new_secret: &'a str,
            _new_epoch: u64,
        ) -> Pin<Box<dyn Future<Output = Vec<ManagedWorkerRotationOutcome>> + Send + 'a>> {
            let out = self.outcomes.clone();
            Box::pin(async move { out })
        }
    }

    #[tokio::test]
    async fn test_rotate_secret_reports_failure_when_managed_worker_unverified() {
        let tmp = std::env::temp_dir().join(format!("aeromesh_pair_rot_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        std::env::set_var("AEROMESH_DATA_DIR", &tmp);

        let fail_state = PairingState {
            coordinator: Some(Arc::new(MockCoordinator {
                outcomes: vec![ManagedWorkerRotationOutcome {
                    worker_id: "desktop-local-0".to_string(),
                    role: "worker".to_string(),
                    method: "failed_revocation".to_string(),
                    revoked_sessions: 0,
                    verified: false,
                    error: Some("control timed out".to_string()),
                }],
            })),
            ..Default::default()
        };

        let resp = post_pair_rotate_secret(State(fail_state))
            .await
            .into_response();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
            .await
            .unwrap();
        let val: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(val["status"], "failed");
        assert_eq!(val["managed_workers"][0]["verified"], false);

        let ok_state = PairingState {
            coordinator: Some(Arc::new(MockCoordinator {
                outcomes: vec![ManagedWorkerRotationOutcome {
                    worker_id: "desktop-local-0".to_string(),
                    role: "all".to_string(),
                    method: "live_reload".to_string(),
                    revoked_sessions: 2,
                    verified: true,
                    error: None,
                }],
            })),
            ..Default::default()
        };

        let ok_resp = post_pair_rotate_secret(State(ok_state))
            .await
            .into_response();
        assert_eq!(ok_resp.status(), StatusCode::OK);
        let ok_bytes = axum::body::to_bytes(ok_resp.into_body(), 64 * 1024)
            .await
            .unwrap();
        let ok_val: Value = serde_json::from_slice(&ok_bytes).unwrap();
        assert_eq!(ok_val["status"], "completed");
        assert_eq!(ok_val["managed_workers"][0]["revoked_sessions"], 2);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn test_pairing_v2_rejects_v1_downgrade_and_locks_out_on_bad_pin() {
        let tmp = std::env::temp_dir().join(format!("aeromesh_pair_v2_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        std::env::set_var("AEROMESH_DATA_DIR", &tmp);

        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
        let session = ActivePairSession {
            pin: "482915".to_string(),
            port,
            bind_host: "127.0.0.1".to_string(),
            transport_scope: "loopback".to_string(),
            expires_at: now_unix_secs() + PAIR_SESSION_TTL_SECS,
            failed_attempts: Arc::new(AtomicU32::new(0)),
            paired_count: Arc::new(AtomicU32::new(0)),
            active: Arc::new(AtomicBool::new(true)),
            pin_exhausted: Arc::new(AtomicBool::new(false)),
            attempt_lock: Arc::new(tokio::sync::Mutex::new(())),
            shutdown_tx: Arc::new(Mutex::new(Some(shutdown_tx))),
        };
        let last_ex = Arc::new(AtomicBool::new(false));
        let sess_accept = session.clone();
        let ex_accept = last_ex.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut shutdown_rx => break,
                    res = listener.accept() => {
                        let Ok((sock, addr)) = res else { break };
                        let sr = sess_accept.clone();
                        let er = ex_accept.clone();
                        tokio::spawn(async move {
                            handle_pair_client(sock, addr, sr, 1, er).await;
                        });
                    }
                }
            }
        });

        // 1. Legacy v1 client frame must be rejected cleanly.
        {
            let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
            let (rd, mut wr) = stream.split();
            let mut reader = BufReader::new(rd);
            let init = read_bounded_json_line(&mut reader).await.unwrap();
            assert_eq!(init["protocol"], PAIR_PROTOCOL_V2);
            assert_eq!(init["version"], PAIR_PROTOCOL_VERSION);
            write_json_line(
                &mut wr,
                &json!({"op": "hello", "protocol": "aeromesh-pair-v1"}),
            )
            .await
            .unwrap();
            let err_resp = read_bounded_json_line(&mut reader).await.unwrap();
            assert_eq!(err_resp["ok"], false);
            assert_eq!(err_resp["error"], "unsupported_pairing_protocol");
        }

        // 2. Wrong-PIN attempts lock out at PAIR_MAX_FAILED_ATTEMPTS with pin_exhausted.
        for i in 0..PAIR_MAX_FAILED_ATTEMPTS {
            let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
            let (rd, mut wr) = stream.split();
            let mut reader = BufReader::new(rd);
            let init = read_bounded_json_line(&mut reader).await.unwrap();
            let sid = init["session_id"].as_str().unwrap();
            let hid = init["host_id"].as_str().unwrap();
            let pb = hex::decode(init["pB"].as_str().unwrap()).unwrap();

            let mut js = Spake2JoinerSession::new("test-joiner", "000000").unwrap();
            let j_out = js.start(hid, sid, &pb).unwrap();
            write_json_line(
                &mut wr,
                &json!({
                    "op": "PAIR_AUTH",
                    "protocol": PAIR_PROTOCOL_V2,
                    "version": PAIR_PROTOCOL_VERSION,
                    "session_id": sid,
                    "joiner_id": "test-joiner",
                    "pA": hex::encode(j_out.pa),
                    "confirm_joiner": hex::encode(j_out.confirm_joiner),
                }),
            )
            .await
            .unwrap();
            let resp = read_bounded_json_line(&mut reader).await.unwrap();
            assert_eq!(resp["ok"], false);
            if i + 1 == PAIR_MAX_FAILED_ATTEMPTS {
                assert_eq!(resp["error"], "pin_exhausted");
            } else {
                assert_eq!(resp["error"], "invalid_pin");
            }
        }
        assert!(session.pin_exhausted.load(Ordering::Relaxed));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
