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
use tokio::sync::watch;
use tracing::warn;

pub const DEFAULT_PAIR_PORT: u16 = 50053;
const MAX_LINE_BYTES: usize = 16 * 1024;
const PAIR_MAX_HOST_MODELS: usize = 100;

fn opaque_pair_host_id(session_id: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(format!("aeromesh-pair-host|{}", session_id).as_bytes());
    let digest = hasher.finalize();
    format!("host-{}", hex::encode(&digest[..8]))
}

fn bound_pair_str(raw: &str, max_chars: usize, default: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        default.to_string()
    } else {
        trimmed.chars().take(max_chars).collect()
    }
}

fn sanitize_model_basenames(models: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for item in models {
        let trimmed = item.trim();
        let base = std::path::Path::new(trimmed)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .trim();
        if base.is_empty()
            || base.contains('/')
            || base.contains('\\')
            || base.contains("..")
            || base.chars().any(|c| (c as u32) < 32)
        {
            continue;
        }
        let bounded: String = base.chars().take(255).collect();
        if seen.insert(bounded.clone()) {
            out.push(bounded);
        }
        if out.len() >= PAIR_MAX_HOST_MODELS {
            break;
        }
    }
    out
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HostMetadataSnapshot {
    pub node_name: String,
    pub gpu: String,
    pub wifi_ip: String,
    pub tailscale_ip: String,
    pub worker_endpoint: String,
    pub models: Vec<String>,
}

impl HostMetadataSnapshot {
    pub fn generic_fallback() -> Self {
        Self {
            node_name: "AeroMesh-Host".to_string(),
            gpu: "GPU / CPU".to_string(),
            wifi_ip: "127.0.0.1".to_string(),
            tailscale_ip: "Not Connected".to_string(),
            worker_endpoint: "127.0.0.1:50052".to_string(),
            models: Vec::new(),
        }
    }
}

fn capture_host_metadata_snapshot() -> HostMetadataSnapshot {
    let wifi_ip = local_wifi_ip();
    let ts_ip = local_tailscale_ip();
    let ep = preferred_worker_endpoint(&wifi_ip, &ts_ip);
    HostMetadataSnapshot {
        node_name: bound_pair_str(&local_node_name(), 80, "AeroMesh-Host"),
        gpu: bound_pair_str(&local_gpu_summary(), 120, "GPU / CPU"),
        wifi_ip: bound_pair_str(&wifi_ip, 64, "127.0.0.1"),
        tailscale_ip: bound_pair_str(&ts_ip, 64, "Not Connected"),
        worker_endpoint: bound_pair_str(&ep, 128, "127.0.0.1:50052"),
        models: sanitize_model_basenames(&local_llm_models()),
    }
}

fn budget_sealed_finish_plaintext(
    session_id: &str,
    secret: &str,
    fp: &str,
    key_epoch: u64,
    host_id: &str,
    meta: &HostMetadataSnapshot,
    max_line_bytes: usize,
) -> Result<Vec<u8>, String> {
    let models = sanitize_model_basenames(&meta.models);
    let node_name = bound_pair_str(&meta.node_name, 80, "AeroMesh-Host");
    let gpu = bound_pair_str(&meta.gpu, 120, "GPU / CPU");
    let wifi_ip = bound_pair_str(&meta.wifi_ip, 64, "127.0.0.1");
    let tailscale_ip = bound_pair_str(&meta.tailscale_ip, 64, "Not Connected");
    let worker_endpoint = bound_pair_str(&meta.worker_endpoint, 128, "127.0.0.1:50052");

    let build_pt = |model_count: usize| -> Result<(Vec<u8>, usize), String> {
        let pt = serde_json::to_vec(&json!({
            "worker_secret": secret,
            "cluster_fingerprint": fp,
            "key_epoch": key_epoch,
            "host_id": host_id,
            "host_metadata": {
                "node_name": node_name,
                "gpu": gpu,
                "wifi_ip": wifi_ip,
                "tailscale_ip": tailscale_ip,
                "worker_endpoint": worker_endpoint,
                "models": &models[..model_count],
            }
        }))
        .map_err(|e| e.to_string())?;
        let probe_env = json!({
            "ok": true,
            "op": "PAIR_FINISH",
            "protocol": PAIR_PROTOCOL_V2,
            "version": PAIR_PROTOCOL_VERSION,
            "session_id": session_id,
            "confirm_host": "0".repeat(64),
            "nonce": "0".repeat(24),
            "ciphertext": "0".repeat((pt.len() + 16) * 2),
        });
        let mut line = serde_json::to_string(&probe_env).map_err(|e| e.to_string())?;
        line.push('\n');
        Ok((pt, line.len()))
    };

    let mut lo = 0usize;
    let mut hi = models.len();
    let mut best: Option<Vec<u8>> = None;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let (pt, line_len) = build_pt(mid)?;
        if line_len <= max_line_bytes {
            best = Some(pt);
            lo = mid + 1;
        } else if mid == 0 {
            break;
        } else {
            hi = mid - 1;
        }
    }

    best.ok_or_else(|| "Sealed PAIR_FINISH payload exceeds 16 KiB limit.".to_string())
}

fn validate_worker_endpoint(raw_ep: &str, fallback_host: &str) -> Result<String, String> {
    let ep = raw_ep.trim();
    if ep.is_empty() || ep.starts_with("127.0.0.1") {
        return Ok(format!("{}:50052", fallback_host));
    }
    if ep.len() > 128 || ep.chars().any(|c| c.is_whitespace() || (c as u32) < 32) {
        return Err("Invalid authenticated worker_endpoint.".to_string());
    }
    let Some((host_part, port_part)) = ep.rsplit_once(':') else {
        return Err("Authenticated worker_endpoint missing port.".to_string());
    };
    let port_num: u16 = port_part
        .parse()
        .map_err(|_| "Invalid port in authenticated worker_endpoint.".to_string())?;
    if host_part.is_empty() || port_num == 0 {
        return Err("Invalid host or port in authenticated worker_endpoint.".to_string());
    }
    Ok(ep.to_string())
}

fn extract_authenticated_host_metadata(
    payload: &Value,
    connected_host: &str,
) -> Result<HostMetadataSnapshot, String> {
    let Some(raw_meta) = payload.get("host_metadata") else {
        return Ok(HostMetadataSnapshot {
            node_name: "AeroMesh-Host".to_string(),
            gpu: "GPU / CPU".to_string(),
            wifi_ip: bound_pair_str(connected_host, 64, connected_host),
            tailscale_ip: "Not Connected".to_string(),
            worker_endpoint: format!("{}:50052", connected_host),
            models: Vec::new(),
        });
    };
    if raw_meta.is_null() {
        return Ok(HostMetadataSnapshot {
            node_name: "AeroMesh-Host".to_string(),
            gpu: "GPU / CPU".to_string(),
            wifi_ip: bound_pair_str(connected_host, 64, connected_host),
            tailscale_ip: "Not Connected".to_string(),
            worker_endpoint: format!("{}:50052", connected_host),
            models: Vec::new(),
        });
    }
    let Some(obj) = raw_meta.as_object() else {
        return Err("Authenticated host_metadata must be a JSON object.".to_string());
    };

    let get_opt_str = |key: &str| -> Result<Option<String>, String> {
        match obj.get(key) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) => Ok(Some(s.clone())),
            _ => Err(format!(
                "Authenticated host_metadata.{} must be a string.",
                key
            )),
        }
    };

    let node_raw = get_opt_str("node_name")?.unwrap_or_default();
    let gpu_raw = get_opt_str("gpu")?.unwrap_or_default();
    let wifi_raw = get_opt_str("wifi_ip")?.unwrap_or_default();
    let ts_raw = get_opt_str("tailscale_ip")?.unwrap_or_default();
    let ep_raw = get_opt_str("worker_endpoint")?.unwrap_or_default();

    let mut models_out = Vec::new();
    if let Some(raw_models) = obj.get("models") {
        if !raw_models.is_null() {
            let Some(arr) = raw_models.as_array() else {
                return Err("Authenticated host_metadata.models must be an array.".to_string());
            };
            let mut seen = std::collections::HashSet::new();
            for item in arr {
                let Some(s) = item.as_str() else {
                    return Err(
                        "Authenticated host_metadata.models entries must be strings.".to_string(),
                    );
                };
                let trimmed = s.trim();
                if trimmed.is_empty()
                    || trimmed.chars().count() > 255
                    || trimmed.contains('/')
                    || trimmed.contains('\\')
                    || trimmed.contains("..")
                    || trimmed.chars().any(|c| (c as u32) < 32)
                {
                    return Err(
                        "Authenticated host_metadata.models contains invalid model name."
                            .to_string(),
                    );
                }
                if seen.insert(trimmed.to_string()) {
                    models_out.push(trimmed.to_string());
                }
                if models_out.len() >= PAIR_MAX_HOST_MODELS {
                    break;
                }
            }
        }
    }

    let wifi_trimmed = wifi_raw.trim();
    let wifi_ip = if wifi_trimmed.is_empty() || wifi_trimmed == "127.0.0.1" {
        bound_pair_str(connected_host, 64, connected_host)
    } else {
        bound_pair_str(wifi_trimmed, 64, connected_host)
    };
    let tailscale_ip = bound_pair_str(&ts_raw, 64, "Not Connected");
    let worker_endpoint = validate_worker_endpoint(&ep_raw, connected_host)?;

    Ok(HostMetadataSnapshot {
        node_name: bound_pair_str(&node_raw, 80, "AeroMesh-Host"),
        gpu: bound_pair_str(&gpu_raw, 120, "GPU / CPU"),
        wifi_ip,
        tailscale_ip,
        worker_endpoint,
        models: models_out,
    })
}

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

pub struct ActivePairSession {
    pub pin: String,
    pub port: u16,
    pub bind_host: String,
    pub transport_scope: String,
    pub deadline: tokio::time::Instant,
    pub expires_at: u64,
    pub captured_secret: String,
    pub captured_key_epoch: u64,
    pub host_metadata: HostMetadataSnapshot,
    pub failed_attempts: Arc<AtomicU32>,
    pub paired_count: Arc<AtomicU32>,
    pub active: Arc<AtomicBool>,
    pub pin_exhausted: Arc<AtomicBool>,
    pub finish_owner: AtomicU64,
    pub attempt_lock: Arc<tokio::sync::Mutex<()>>,
    pub revoked_tx: watch::Sender<bool>,
}

impl ActivePairSession {
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_deadline(
        pin: String,
        port: u16,
        bind_host: String,
        transport_scope: String,
        deadline: tokio::time::Instant,
        expires_at: u64,
        captured_secret: String,
        captured_key_epoch: u64,
    ) -> Self {
        let (revoked_tx, _) = watch::channel(false);
        Self {
            pin,
            port,
            bind_host,
            transport_scope,
            deadline,
            expires_at,
            captured_secret,
            captured_key_epoch,
            host_metadata: HostMetadataSnapshot::generic_fallback(),
            failed_attempts: Arc::new(AtomicU32::new(0)),
            paired_count: Arc::new(AtomicU32::new(0)),
            active: Arc::new(AtomicBool::new(true)),
            pin_exhausted: Arc::new(AtomicBool::new(false)),
            finish_owner: AtomicU64::new(0),
            attempt_lock: Arc::new(tokio::sync::Mutex::new(())),
            revoked_tx,
        }
    }

    pub fn with_host_metadata(mut self, host_metadata: HostMetadataSnapshot) -> Self {
        self.host_metadata = host_metadata;
        self
    }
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
    pub session: Arc<Mutex<Option<Arc<ActivePairSession>>>>,
    pub key_epoch: Arc<AtomicU64>,
    pub rotation_lock: Arc<tokio::sync::Mutex<()>>,
    pub coordinator: Option<Arc<dyn ManagedWorkerCoordinator>>,
    pub last_pin_exhausted: Arc<AtomicBool>,
    pub clock: Arc<dyn Fn() -> tokio::time::Instant + Send + Sync>,
    pub peer_upsert: Arc<dyn Fn(PairedPeer) -> Result<(), String> + Send + Sync>,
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
            clock: Arc::new(tokio::time::Instant::now),
            peer_upsert: Arc::new(|peer| upsert_paired_peer(peer).map(|_| ())),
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

pub fn save_paired_peers(peers: &[PairedPeer]) -> Result<(), String> {
    let path = aeromesh_core::paired_peers_file();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating paired_peers directory: {}", e))?;
    }
    let payload = serde_json::to_string_pretty(peers)
        .map_err(|e| format!("Failed serializing paired peers: {}", e))?;
    std::fs::write(&path, payload)
        .map_err(|e| format!("Failed writing paired_peers store: {}", e))?;
    Ok(())
}

pub fn upsert_paired_peer(peer: PairedPeer) -> Result<Vec<PairedPeer>, String> {
    let mut peers = load_paired_peers();
    if let Some(existing) = peers.iter_mut().find(|p| {
        p.id == peer.id
            || (!peer.worker_endpoint.is_empty() && p.worker_endpoint == peer.worker_endpoint)
    }) {
        *existing = peer;
    } else {
        peers.insert(0, peer);
    }
    save_paired_peers(&peers)?;
    Ok(peers)
}

pub fn remove_paired_peer(id_or_endpoint: &str) -> Vec<PairedPeer> {
    let target = id_or_endpoint.trim();
    let mut peers = load_paired_peers();
    peers.retain(|p| p.id != target && p.worker_endpoint != target);
    let _ = save_paired_peers(&peers);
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
// Host Pairing Session TCP Listener & Lifecycle Gate (`0.0.0.0:50053`)
// ---------------------------------------------------------------------------

static NEXT_PAIR_CONN_ID: AtomicU64 = AtomicU64::new(1);

trait PairFrameWriter: Send {
    fn try_write_frame(&mut self, buf: &[u8]) -> std::io::Result<usize>;
    fn wait_writable<'a>(
        &'a mut self,
    ) -> Pin<Box<dyn Future<Output = std::io::Result<()>> + Send + 'a>>;
}

impl PairFrameWriter for tokio::net::tcp::WriteHalf<'_> {
    fn try_write_frame(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.try_write(buf)
    }

    fn wait_writable<'a>(
        &'a mut self,
    ) -> Pin<Box<dyn Future<Output = std::io::Result<()>> + Send + 'a>> {
        Box::pin(async move { self.writable().await })
    }
}

#[derive(Debug)]
enum FailedAttemptOutcome {
    Remaining(u32),
    Exhausted,
    Stale,
}

#[derive(Debug)]
enum FinishCommitOutcome {
    Committed,
    CommittedWithPersistError(String),
    Rejected(&'static str),
    WriteFailed(String),
}

fn mark_invite_terminal_in_guard(
    guard: &mut Option<Arc<ActivePairSession>>,
    expected: &Arc<ActivePairSession>,
    last_pin_exhausted: Option<&AtomicBool>,
    mark_pin_exhausted: bool,
) -> bool {
    expected.active.store(false, Ordering::Relaxed);
    if mark_pin_exhausted {
        expected.pin_exhausted.store(true, Ordering::Relaxed);
    }
    let _ = expected.revoked_tx.send(true);
    if guard.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, expected)) {
        *guard = None;
        if mark_pin_exhausted {
            if let Some(flag) = last_pin_exhausted {
                flag.store(true, Ordering::Relaxed);
            }
        }
        true
    } else {
        false
    }
}

fn invalidate_session(
    state: &PairingState,
    expected: &Arc<ActivePairSession>,
    mark_pin_exhausted: bool,
) -> bool {
    if let Ok(mut guard) = state.session.lock() {
        mark_invite_terminal_in_guard(
            &mut guard,
            expected,
            Some(&state.last_pin_exhausted),
            mark_pin_exhausted,
        )
    } else {
        expected.active.store(false, Ordering::Relaxed);
        if mark_pin_exhausted {
            expected.pin_exhausted.store(true, Ordering::Relaxed);
        }
        let _ = expected.revoked_tx.send(true);
        false
    }
}

fn invalidate_active_session(state: &PairingState) {
    if let Ok(mut guard) = state.session.lock() {
        if let Some(prev) = guard.take() {
            prev.active.store(false, Ordering::Relaxed);
            let _ = prev.revoked_tx.send(true);
        }
    }
}

fn authorize_invite_locked(
    guard: &Option<Arc<ActivePairSession>>,
    expected: &Arc<ActivePairSession>,
    state: &PairingState,
    now: tokio::time::Instant,
) -> Result<(), &'static str> {
    match guard.as_ref() {
        Some(cur) if !Arc::ptr_eq(cur, expected) => return Err("pairing_session_unavailable"),
        _ => {}
    }
    if expected.pin_exhausted.load(Ordering::Relaxed)
        || expected.failed_attempts.load(Ordering::Relaxed) >= PAIR_MAX_FAILED_ATTEMPTS
    {
        return Err("pin_exhausted");
    }
    if guard.is_none()
        || !expected.active.load(Ordering::Relaxed)
        || expected.paired_count.load(Ordering::Relaxed) > 0
        || now >= expected.deadline
        || state.key_epoch.load(Ordering::SeqCst) != expected.captured_key_epoch
    {
        return Err("pairing_session_unavailable");
    }
    Ok(())
}

fn record_failed_attempt_if_current(
    state: &PairingState,
    expected: &Arc<ActivePairSession>,
) -> FailedAttemptOutcome {
    let Ok(mut guard) = state.session.lock() else {
        return FailedAttemptOutcome::Stale;
    };
    let now = (state.clock)();
    if authorize_invite_locked(&guard, expected, state, now).is_err() {
        return FailedAttemptOutcome::Stale;
    }
    let fails = expected.failed_attempts.fetch_add(1, Ordering::Relaxed) + 1;
    if fails >= PAIR_MAX_FAILED_ATTEMPTS {
        mark_invite_terminal_in_guard(&mut guard, expected, Some(&state.last_pin_exhausted), true);
        FailedAttemptOutcome::Exhausted
    } else {
        FailedAttemptOutcome::Remaining(PAIR_MAX_FAILED_ATTEMPTS.saturating_sub(fails))
    }
}

async fn authorize_and_commit_finish<W: PairFrameWriter>(
    state: &PairingState,
    expected: &Arc<ActivePairSession>,
    writer: &mut W,
    conn_id: u64,
    finish_payload: &Value,
    peer: PairedPeer,
    write_timeout: Duration,
) -> FinishCommitOutcome {
    let mut raw = match serde_json::to_string(finish_payload) {
        Ok(s) => s,
        Err(e) => {
            invalidate_session(state, expected, false);
            return FinishCommitOutcome::WriteFailed(e.to_string());
        }
    };
    raw.push('\n');
    let bytes = raw.into_bytes();
    if bytes.len() > MAX_LINE_BYTES {
        invalidate_session(state, expected, false);
        return FinishCommitOutcome::WriteFailed(
            "PAIR_FINISH frame exceeded 16 KiB limit.".to_string(),
        );
    }

    let start_now = (state.clock)();
    let op_deadline = expected.deadline.min(start_now + write_timeout);
    let mut written: usize = 0;
    let mut revoked_rx = expected.revoked_tx.subscribe();

    loop {
        enum Step {
            Committed,
            NeedWritable,
            Outcome(FinishCommitOutcome),
        }

        let step = {
            let Ok(mut guard) = state.session.lock() else {
                return FinishCommitOutcome::Rejected("pairing_session_unavailable");
            };
            let now = (state.clock)();
            if let Err(err_code) = authorize_invite_locked(&guard, expected, state, now) {
                if written > 0 || guard.as_ref().is_some_and(|c| Arc::ptr_eq(c, expected)) {
                    let exhaust = err_code == "pin_exhausted";
                    mark_invite_terminal_in_guard(
                        &mut guard,
                        expected,
                        Some(&state.last_pin_exhausted),
                        exhaust,
                    );
                }
                Step::Outcome(FinishCommitOutcome::Rejected(err_code))
            } else {
                let owner = expected.finish_owner.load(Ordering::Relaxed);
                if owner != 0 && owner != conn_id {
                    Step::Outcome(FinishCommitOutcome::Rejected("pairing_session_unavailable"))
                } else {
                    if owner == 0 {
                        expected.finish_owner.store(conn_id, Ordering::Relaxed);
                    }
                    match writer.try_write_frame(&bytes[written..]) {
                        Ok(0) => {
                            mark_invite_terminal_in_guard(
                                &mut guard,
                                expected,
                                Some(&state.last_pin_exhausted),
                                false,
                            );
                            Step::Outcome(FinishCommitOutcome::WriteFailed(
                                "Peer closed connection during PAIR_FINISH write.".to_string(),
                            ))
                        }
                        Ok(n) => {
                            written += n;
                            if written >= bytes.len() {
                                expected.paired_count.fetch_add(1, Ordering::Relaxed);
                                mark_invite_terminal_in_guard(
                                    &mut guard,
                                    expected,
                                    Some(&state.last_pin_exhausted),
                                    false,
                                );
                                Step::Committed
                            } else {
                                Step::NeedWritable
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => Step::NeedWritable,
                        Err(e) => {
                            mark_invite_terminal_in_guard(
                                &mut guard,
                                expected,
                                Some(&state.last_pin_exhausted),
                                false,
                            );
                            Step::Outcome(FinishCommitOutcome::WriteFailed(format!(
                                "Socket write error during PAIR_FINISH: {}",
                                e
                            )))
                        }
                    }
                }
            }
        };

        match step {
            Step::Committed => break,
            Step::Outcome(o) => return o,
            Step::NeedWritable => {
                let now_wait = (state.clock)();
                let remaining = op_deadline.saturating_duration_since(now_wait);
                if remaining.is_zero() {
                    invalidate_session(state, expected, false);
                    return FinishCommitOutcome::Rejected("pairing_session_unavailable");
                }
                tokio::select! {
                    biased;
                    _ = revoked_rx.changed(), if !*revoked_rx.borrow() => {
                        invalidate_session(state, expected, false);
                        return FinishCommitOutcome::Rejected("pairing_session_unavailable");
                    }
                    _ = tokio::time::sleep(remaining) => {
                        invalidate_session(state, expected, false);
                        return FinishCommitOutcome::WriteFailed("Timed out waiting for PAIR_FINISH socket writability.".to_string());
                    }
                    wres = writer.wait_writable() => {
                        if let Err(e) = wres {
                            invalidate_session(state, expected, false);
                            return FinishCommitOutcome::WriteFailed(format!("Socket writability wait error: {}", e));
                        }
                    }
                }
            }
        }
    }

    if let Err(e) = (state.peer_upsert)(peer) {
        warn!(error = %e, conn_id = conn_id, "PAIR_FINISH accepted by writer, but paired_peers persistence failed");
        return FinishCommitOutcome::CommittedWithPersistError(e);
    }
    FinishCommitOutcome::Committed
}

async fn handle_pair_client(
    mut stream: TcpStream,
    peer_addr: SocketAddr,
    state: PairingState,
    session: Arc<ActivePairSession>,
) {
    let conn_id = NEXT_PAIR_CONN_ID.fetch_add(1, Ordering::Relaxed);
    let mut revoked_rx = session.revoked_tx.subscribe();
    let (rd, mut wr) = stream.split();
    let mut reader = BufReader::new(rd);

    let host_metadata = session.host_metadata.clone();
    let secret = session.captured_secret.clone();
    let key_epoch = session.captured_key_epoch;
    let fp = secret_fingerprint(&secret);

    let (session_id, host_id, pake_session, expires_in_secs) = {
        let _guard = session.attempt_lock.lock().await;
        let auth_err = {
            let Ok(guard) = state.session.lock() else {
                return;
            };
            authorize_invite_locked(&guard, &session, &state, (state.clock)()).err()
        };
        if let Some(err_code) = auth_err {
            let _ = write_json_line(
                &mut wr,
                &json!({
                    "ok": false,
                    "protocol": PAIR_PROTOCOL_V2,
                    "version": PAIR_PROTOCOL_VERSION,
                    "error": err_code,
                    "detail": "Pairing session expired, exhausted, or already completed."
                }),
            )
            .await;
            return;
        }

        let sid = hex::encode(random_bytes::<16>());
        let hid = opaque_pair_host_id(&sid);
        let pin_copy = session.pin.clone();
        let host_copy = hid.clone();
        let sid_copy = sid.clone();
        let exp_secs = session
            .deadline
            .saturating_duration_since((state.clock)())
            .as_secs();
        let pake_res = tokio::task::spawn_blocking(move || {
            Spake2HostSession::new(host_copy, sid_copy, &pin_copy)
        })
        .await;
        match pake_res {
            Ok(Ok(pake)) => (sid, hid, pake, exp_secs),
            _ => return,
        }
    };

    let init_banner = json!({
        "ok": true,
        "op": "PAIR_INIT",
        "protocol": PAIR_PROTOCOL_V2,
        "version": PAIR_PROTOCOL_VERSION,
        "session_id": session_id,
        "host_id": host_id,
        "pB": hex::encode(pake_session.public_message_bytes()),
        "transport_scope": session.transport_scope,
        "expires_in": expires_in_secs
    });
    if write_json_line(&mut wr, &init_banner).await.is_err() {
        return;
    }

    let auth_msg = if *revoked_rx.borrow() {
        return;
    } else {
        let now_rd = (state.clock)();
        let rem_rd = session.deadline.saturating_duration_since(now_rd);
        if rem_rd.is_zero() {
            return;
        }
        tokio::select! {
            biased;
            _ = revoked_rx.changed() => return,
            _ = tokio::time::sleep(rem_rd) => return,
            res = read_bounded_json_line(&mut reader) => match res {
                Ok(v) => v,
                Err(_) => return,
            }
        }
    };

    let op = auth_msg.get("op").and_then(|v| v.as_str()).unwrap_or("");
    if op == "probe" {
        let _ = write_json_line(
            &mut wr,
            &json!({
                "ok": true,
                "protocol": PAIR_PROTOCOL_V2,
                "version": PAIR_PROTOCOL_VERSION,
                "pair_port": session.port,
                "expires_in": session.deadline.saturating_duration_since((state.clock)()).as_secs(),
                "transport_scope": session.transport_scope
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

    let Ok(secret_payload) = budget_sealed_finish_plaintext(
        &session_id,
        &secret,
        &fp,
        key_epoch,
        &host_id,
        &host_metadata,
        MAX_LINE_BYTES,
    ) else {
        invalidate_session(&state, &session, false);
        return;
    };

    let finish_out = {
        let _guard = session.attempt_lock.lock().await;
        let auth_err = {
            let Ok(guard) = state.session.lock() else {
                return;
            };
            authorize_invite_locked(&guard, &session, &state, (state.clock)()).err()
        };
        if let Some(err_code) = auth_err {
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

        match pake_session.finish_and_seal(&joiner_id, &pa_bytes, &confirm_joiner, &secret_payload)
        {
            Ok(out) => out,
            Err(e) => {
                match record_failed_attempt_if_current(&state, &session) {
                    FailedAttemptOutcome::Exhausted => {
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
                    }
                    FailedAttemptOutcome::Remaining(remaining) => {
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
                    FailedAttemptOutcome::Stale => {
                        let _ = write_json_line(
                            &mut wr,
                            &json!({
                                "ok": false,
                                "protocol": PAIR_PROTOCOL_V2,
                                "version": PAIR_PROTOCOL_VERSION,
                                "error": "pairing_session_unavailable",
                                "detail": "Pairing session locked, expired, or already completed."
                            }),
                        )
                        .await;
                    }
                }
                return;
            }
        }
    };

    // Prepare peer record before the gated commit section.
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
    let prepared_peer = PairedPeer {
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
    };

    let finish_frame = json!({
        "ok": true,
        "op": "PAIR_FINISH",
        "protocol": PAIR_PROTOCOL_V2,
        "version": PAIR_PROTOCOL_VERSION,
        "session_id": session_id,
        "confirm_host": hex::encode(finish_out.confirm_host),
        "nonce": hex::encode(finish_out.nonce),
        "ciphertext": hex::encode(finish_out.ciphertext)
    });

    match authorize_and_commit_finish(
        &state,
        &session,
        &mut wr,
        conn_id,
        &finish_frame,
        prepared_peer,
        Duration::from_secs(8),
    )
    .await
    {
        FinishCommitOutcome::Committed => {
            let _ = wr.flush().await;
        }
        FinishCommitOutcome::CommittedWithPersistError(err_msg) => {
            warn!(error = %err_msg, conn_id = conn_id, "PAIR_FINISH accepted by writer, but peer store write failed");
            let _ = wr.flush().await;
        }
        FinishCommitOutcome::Rejected(err_code) => {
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
        }
        FinishCommitOutcome::WriteFailed(err_msg) => {
            warn!(error = %err_msg, conn_id = conn_id, "PAIR_FINISH local write failed; invite retired");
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
    let now_inst = (state.clock)();
    let (_, default_scope) = resolve_pair_bind_host(None, &ts_ip)
        .unwrap_or_else(|_| ("0.0.0.0".to_string(), "lan".to_string()));

    let mut active_scope = default_scope;
    let mut active_session_json = Value::Null;
    if let Ok(mut guard) = state.session.lock() {
        if let Some(sess) = guard.as_ref().cloned() {
            let alive = sess.active.load(Ordering::Relaxed)
                && !sess.pin_exhausted.load(Ordering::Relaxed)
                && sess.paired_count.load(Ordering::Relaxed) == 0
                && now_inst < sess.deadline
                && state.key_epoch.load(Ordering::SeqCst) == sess.captured_key_epoch;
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
                    "expires_in": sess.deadline.saturating_duration_since(now_inst).as_secs(),
                    "failed_attempts": sess.failed_attempts.load(Ordering::Relaxed),
                    "max_attempts": PAIR_MAX_FAILED_ATTEMPTS,
                    "paired_count": sess.paired_count.load(Ordering::Relaxed),
                    "pin_exhausted": sess.pin_exhausted.load(Ordering::Relaxed),
                    "invite_code": invite_primary,
                    "invite_lan": invite_lan
                });
            } else {
                mark_invite_terminal_in_guard(
                    &mut guard,
                    &sess,
                    Some(&state.last_pin_exhausted),
                    false,
                );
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
    let _ctrl_guard = state.rotation_lock.lock().await;
    // Stop any previous active session cleanly before starting replacement invite
    invalidate_active_session(&state);

    let host_metadata = tokio::task::spawn_blocking(capture_host_metadata_snapshot)
        .await
        .unwrap_or_else(|_| HostMetadataSnapshot::generic_fallback());
    let (bind_host, transport_scope) =
        match resolve_pair_bind_host(None, &host_metadata.tailscale_ip) {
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
    let now_inst = (state.clock)();
    let deadline = now_inst + Duration::from_secs(PAIR_SESSION_TTL_SECS);
    let expires_at = now_unix_secs() + PAIR_SESSION_TTL_SECS;
    let captured_secret = current_worker_secret();
    let captured_key_epoch = state.key_epoch.load(Ordering::SeqCst);
    state.last_pin_exhausted.store(false, Ordering::Relaxed);

    let session = Arc::new(
        ActivePairSession::new_with_deadline(
            pin,
            bound_port,
            bind_host,
            transport_scope,
            deadline,
            expires_at,
            captured_secret,
            captured_key_epoch,
        )
        .with_host_metadata(host_metadata),
    );

    if let Ok(mut guard) = state.session.lock() {
        *guard = Some(session.clone());
    }

    let state_clone = state.clone();
    let sess_loop = session.clone();
    let mut revoked_rx = sess_loop.revoked_tx.subscribe();
    tokio::spawn(async move {
        let sleep_ttl = tokio::time::sleep_until(sess_loop.deadline);
        tokio::pin!(sleep_ttl);

        loop {
            if *revoked_rx.borrow() || !sess_loop.active.load(Ordering::Relaxed) {
                break;
            }
            tokio::select! {
                biased;
                _ = revoked_rx.changed() => {
                    if *revoked_rx.borrow() {
                        break;
                    }
                }
                _ = &mut sleep_ttl => {
                    break;
                }
                accept_res = listener.accept() => {
                    if *revoked_rx.borrow() || !sess_loop.active.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Ok((stream, addr)) = accept_res {
                        let st_ref = state_clone.clone();
                        let s_ref = sess_loop.clone();
                        tokio::spawn(async move {
                            handle_pair_client(stream, addr, st_ref, s_ref).await;
                        });
                    }
                }
            }
        }
        invalidate_session(&state_clone, &sess_loop, false);
    });

    (
        StatusCode::OK,
        Json(json!({"status": "started", "pair_status": build_pair_status_payload(&state)})),
    )
}

pub async fn post_pair_stop(State(state): State<PairingState>) -> impl IntoResponse {
    let _ctrl_guard = state.rotation_lock.lock().await;
    invalidate_active_session(&state);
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
    let (joiner_session, j_start) = match tokio::task::spawn_blocking(move || {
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

    let fp = secret_fingerprint(new_secret);
    let auth_meta = match extract_authenticated_host_metadata(&payload_json, &host) {
        Ok(m) => m,
        Err(e) => return (StatusCode::BAD_GATEWAY, Json(json!({"detail": e}))),
    };
    let host_name = auth_meta.node_name;
    let host_gpu = auth_meta.gpu;
    let host_wifi = auth_meta.wifi_ip;
    let host_ts = auth_meta.tailscale_ip;
    let host_worker_ep = auth_meta.worker_endpoint;
    let host_models = auth_meta.models;

    let peer_id = hex::encode(&Sha256::digest(host_worker_ep.as_bytes())[..6]);
    let ts_now = now_unix_secs();
    let joined_peer = PairedPeer {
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
    };

    // Acquire host control lock only at credential publication time so slow
    // outgoing network exchanges never delay local Stop.
    {
        let _ctrl_guard = state.rotation_lock.lock().await;
        invalidate_active_session(&state);
        if let Err(e) = aeromesh_core::upsert_env_var("AEROMESH_WORKER_SECRET", new_secret) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"detail": format!("Synced secret could not be saved to .env: {}", e)})),
            );
        }
        let next_epoch = state.key_epoch.fetch_add(1, Ordering::SeqCst) + 1;
        let _ = aeromesh_core::upsert_env_var("AEROMESH_KEY_EPOCH", &next_epoch.to_string());
        if let Err(e) = (state.peer_upsert)(joined_peer) {
            warn!(error = %e, "Outgoing pairing credential adopted, but saving paired_peers store failed");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(
                    json!({"detail": format!("Cluster secret synced, but paired peer store could not be saved: {}", e)}),
                ),
            );
        }
    }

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

async fn probe_discovery_host(ip: String, port: u16, net_type: String) -> Option<Value> {
    let target = format!("{}:{}", ip, port);
    let Ok(Ok(mut stream)) =
        tokio::time::timeout(Duration::from_millis(450), TcpStream::connect(&target)).await
    else {
        return None;
    };
    let (rd, mut wr) = stream.split();
    let mut reader = BufReader::new(rd);
    let info = read_bounded_json_line(&mut reader).await.ok()?;
    if info.get("ok").and_then(|v| v.as_bool()) != Some(true)
        || info.get("protocol").and_then(|v| v.as_str()) != Some(PAIR_PROTOCOL_V2)
        || info.get("version").and_then(|v| v.as_u64()) != Some(u64::from(PAIR_PROTOCOL_VERSION))
    {
        return None;
    }
    let mut active_port = port;
    let mut expires_in = info.get("expires_in").and_then(|v| v.as_u64()).unwrap_or(0);
    let mut scope = info
        .get("transport_scope")
        .and_then(|v| v.as_str())
        .unwrap_or("lan")
        .to_string();
    if write_json_line(&mut wr, &json!({"op": "probe"}))
        .await
        .is_ok()
    {
        if let Ok(probe_info) = read_bounded_json_line(&mut reader).await {
            if probe_info.get("ok").and_then(|v| v.as_bool()) == Some(true)
                && probe_info.get("protocol").and_then(|v| v.as_str()) == Some(PAIR_PROTOCOL_V2)
                && probe_info.get("version").and_then(|v| v.as_u64())
                    == Some(u64::from(PAIR_PROTOCOL_VERSION))
            {
                if let Some(p) = probe_info.get("pair_port").and_then(|v| v.as_u64()) {
                    active_port = p as u16;
                }
                if let Some(e) = probe_info.get("expires_in").and_then(|v| v.as_u64()) {
                    expires_in = e;
                }
                if let Some(s) = probe_info.get("transport_scope").and_then(|v| v.as_str()) {
                    scope = s.to_string();
                }
            }
        }
    }
    Some(json!({
        "host": ip,
        "port": active_port,
        "network": net_type,
        "node_name": format!("AeroMesh Host ({})", ip),
        "gpu": "GPU / CPU",
        "expires_in": expires_in,
        "cluster_fingerprint": "",
        "protocol_version": PAIR_PROTOCOL_VERSION,
        "transport_scope": scope
    }))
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
        handles.push(tokio::spawn(probe_discovery_host(
            ip,
            DEFAULT_PAIR_PORT,
            net_type,
        )));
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
    invalidate_active_session(&state);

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
        let state = PairingState::default();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(PAIR_SESSION_TTL_SECS);
        let session = Arc::new(ActivePairSession::new_with_deadline(
            "482915".to_string(),
            port,
            "127.0.0.1".to_string(),
            "loopback".to_string(),
            deadline,
            now_unix_secs() + PAIR_SESSION_TTL_SECS,
            "test-secret-key-for-v2-pairing-1234".to_string(),
            state.key_epoch.load(Ordering::SeqCst),
        ));
        *state.session.lock().unwrap() = Some(session.clone());
        let st_accept = state.clone();
        let sess_accept = session.clone();
        let mut revoked_rx = sess_accept.revoked_tx.subscribe();
        tokio::spawn(async move {
            loop {
                if *revoked_rx.borrow() {
                    break;
                }
                tokio::select! {
                    biased;
                    _ = revoked_rx.changed() => break,
                    res = listener.accept() => {
                        let Ok((sock, addr)) = res else { break };
                        let st_c = st_accept.clone();
                        let sr = sess_accept.clone();
                        tokio::spawn(async move {
                            handle_pair_client(sock, addr, st_c, sr).await;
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

    #[derive(Clone)]
    struct MockPairClock(Arc<std::sync::Mutex<tokio::time::Instant>>);

    impl MockPairClock {
        fn new(t: tokio::time::Instant) -> Self {
            Self(Arc::new(std::sync::Mutex::new(t)))
        }
        fn now(&self) -> tokio::time::Instant {
            *self.0.lock().unwrap()
        }
        fn advance_to(&self, t: tokio::time::Instant) {
            *self.0.lock().unwrap() = t;
        }
    }

    struct MockPairWriter {
        chunks: Vec<Vec<u8>>,
        written_bytes: Vec<u8>,
        max_per_write: usize,
        would_block_count: usize,
        fail_after_bytes: Option<usize>,
        closed: bool,
        notify_writable: Arc<tokio::sync::Notify>,
    }

    impl MockPairWriter {
        fn new() -> Self {
            Self {
                chunks: Vec::new(),
                written_bytes: Vec::new(),
                max_per_write: usize::MAX,
                would_block_count: 0,
                fail_after_bytes: None,
                closed: false,
                notify_writable: Arc::new(tokio::sync::Notify::new()),
            }
        }
    }

    impl PairFrameWriter for MockPairWriter {
        fn try_write_frame(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if self.closed {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "writer closed",
                ));
            }
            if let Some(limit) = self.fail_after_bytes {
                if self.written_bytes.len() >= limit {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "injected failure",
                    ));
                }
            }
            if self.would_block_count > 0 {
                self.would_block_count -= 1;
                return Err(std::io::Error::from(std::io::ErrorKind::WouldBlock));
            }
            let n = buf.len().min(self.max_per_write);
            if let Some(limit) = self.fail_after_bytes {
                let remaining = limit.saturating_sub(self.written_bytes.len());
                let take = n.min(remaining);
                if take == 0 {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "injected partial failure",
                    ));
                }
                self.chunks.push(buf[..take].to_vec());
                self.written_bytes.extend_from_slice(&buf[..take]);
                return Ok(take);
            }
            self.chunks.push(buf[..n].to_vec());
            self.written_bytes.extend_from_slice(&buf[..n]);
            Ok(n)
        }

        fn wait_writable<'a>(
            &'a mut self,
        ) -> Pin<Box<dyn Future<Output = std::io::Result<()>> + Send + 'a>> {
            let n = self.notify_writable.clone();
            Box::pin(async move {
                n.notify_one();
                tokio::task::yield_now().await;
                Ok(())
            })
        }
    }

    fn make_test_state_with_store(
        clock: MockPairClock,
        store: Arc<std::sync::Mutex<Vec<PairedPeer>>>,
        fail_store: bool,
    ) -> PairingState {
        let mut st = PairingState::default();
        st.clock = Arc::new(move || clock.now());
        st.peer_upsert = Arc::new(move |peer| {
            if fail_store {
                return Err("disk full".to_string());
            }
            store.lock().unwrap().push(peer);
            Ok(())
        });
        st
    }

    fn dummy_peer(name: &str) -> PairedPeer {
        PairedPeer {
            id: format!("id-{}", name),
            node_name: name.to_string(),
            gpu: "RTX 4060".to_string(),
            wifi_ip: "10.0.0.2".to_string(),
            tailscale_ip: "Not Connected".to_string(),
            worker_endpoint: "10.0.0.2:50052".to_string(),
            models: vec![],
            cluster_fingerprint: "KEY-ABCD-EF01".to_string(),
            paired_at: 1,
            last_seen_at: 1,
        }
    }

    #[tokio::test]
    async fn pairing_release_invite_identity_same_pin_exact_deadline_and_wake() {
        let base = tokio::time::Instant::now();
        let clock = MockPairClock::new(base);
        let store = Arc::new(std::sync::Mutex::new(Vec::new()));
        let state = make_test_state_with_store(clock.clone(), store, false);

        let inv1 = Arc::new(ActivePairSession::new_with_deadline(
            "482915".into(),
            50053,
            "127.0.0.1".into(),
            "loopback".into(),
            base + Duration::from_secs(180),
            1000 + 180,
            "sec".into(),
            1,
        ));
        let inv2 = Arc::new(ActivePairSession::new_with_deadline(
            "482915".into(),
            50054,
            "127.0.0.1".into(),
            "loopback".into(),
            base + Duration::from_secs(200),
            1000 + 200,
            "sec".into(),
            1,
        ));

        let mut rx1 = inv1.revoked_tx.subscribe();
        {
            let mut g = state.session.lock().unwrap();
            *g = Some(inv2.clone());
        }

        // Cleanup of stale inv1 with identical PIN must not clear or mutate inv2
        invalidate_session(&state, &inv1, false);
        assert!(rx1.changed().await.is_ok());
        assert!(*rx1.borrow());
        {
            let g = state.session.lock().unwrap();
            assert!(g.as_ref().is_some_and(|c| Arc::ptr_eq(c, &inv2)));
            assert!(inv2.active.load(Ordering::Relaxed));
            assert_eq!(inv2.failed_attempts.load(Ordering::Relaxed), 0);
        }

        // Exact deadline equality is expired
        clock.advance_to(base + Duration::from_secs(200));
        let mut wr = MockPairWriter::new();
        let dummy_fin = json!({"ok": true, "op": "PAIR_FINISH", "protocol": PAIR_PROTOCOL_V2, "version": PAIR_PROTOCOL_VERSION, "session_id": "s1"});
        let outcome = authorize_and_commit_finish(
            &state,
            &inv2,
            &mut wr,
            1,
            &dummy_fin,
            dummy_peer("p1"),
            Duration::from_secs(8),
        )
        .await;
        assert!(matches!(
            outcome,
            FinishCommitOutcome::Rejected("pairing_session_unavailable")
        ));
        assert!(wr.written_bytes.is_empty());
    }

    #[tokio::test]
    async fn pairing_release_gates_races_competing_finishes_and_write_failures() {
        let dummy_fin = json!({"ok": true, "op": "PAIR_FINISH", "protocol": PAIR_PROTOCOL_V2, "version": PAIR_PROTOCOL_VERSION, "session_id": "s1"});

        // 1. Stop, exact expiry, replacement, lockout, rotation beating barrier -> zero writes & zero upserts
        for reason in ["stop", "expiry", "replace", "lockout", "rotate"] {
            let base = tokio::time::Instant::now();
            let clock = MockPairClock::new(base);
            let store = Arc::new(std::sync::Mutex::new(Vec::new()));
            let state = make_test_state_with_store(clock.clone(), store.clone(), false);
            let inv = Arc::new(ActivePairSession::new_with_deadline(
                "111222".into(),
                50053,
                "127.0.0.1".into(),
                "loopback".into(),
                base + Duration::from_secs(180),
                1180,
                "sec".into(),
                1,
            ));
            *state.session.lock().unwrap() = Some(inv.clone());

            let gate = Arc::new(tokio::sync::Notify::new());
            let gate_c = gate.clone();
            let st_c = state.clone();
            let inv_c = inv.clone();
            let fin_c = dummy_fin.clone();
            let h = tokio::spawn(async move {
                let mut wr = MockPairWriter::new();
                gate_c.notified().await;
                let res = authorize_and_commit_finish(
                    &st_c,
                    &inv_c,
                    &mut wr,
                    1,
                    &fin_c,
                    dummy_peer(reason),
                    Duration::from_secs(8),
                )
                .await;
                (res, wr.written_bytes)
            });
            tokio::task::yield_now().await;

            match reason {
                "stop" => invalidate_active_session(&state),
                "expiry" => clock.advance_to(base + Duration::from_secs(180)),
                "replace" => {
                    let next = Arc::new(ActivePairSession::new_with_deadline(
                        "333444".into(),
                        50053,
                        "127.0.0.1".into(),
                        "loopback".into(),
                        base + Duration::from_secs(200),
                        1200,
                        "sec".into(),
                        1,
                    ));
                    *state.session.lock().unwrap() = Some(next);
                }
                "lockout" => {
                    for _ in 0..PAIR_MAX_FAILED_ATTEMPTS {
                        record_failed_attempt_if_current(&state, &inv);
                    }
                }
                "rotate" => {
                    state.key_epoch.fetch_add(1, Ordering::SeqCst);
                }
                _ => unreachable!(),
            }
            gate.notify_one();
            let (out, bytes) = h.await.unwrap();
            assert!(
                matches!(
                    out,
                    FinishCommitOutcome::Rejected("pairing_session_unavailable")
                        | FinishCommitOutcome::Rejected("pin_exhausted")
                ),
                "reason={} got {:?}",
                reason,
                out
            );
            assert!(bytes.is_empty(), "reason={} emitted bytes", reason);
            assert!(
                store.lock().unwrap().is_empty(),
                "reason={} upserted peer",
                reason
            );
        }

        // 2. Old proof failure after replacement does not mutate new invite
        let base = tokio::time::Instant::now();
        let clock = MockPairClock::new(base);
        let store = Arc::new(std::sync::Mutex::new(Vec::new()));
        let state = make_test_state_with_store(clock.clone(), store.clone(), false);
        let old_inv = Arc::new(ActivePairSession::new_with_deadline(
            "123456".into(),
            50053,
            "127.0.0.1".into(),
            "loopback".into(),
            base + Duration::from_secs(180),
            1180,
            "sec".into(),
            1,
        ));
        let new_inv = Arc::new(ActivePairSession::new_with_deadline(
            "123456".into(),
            50053,
            "127.0.0.1".into(),
            "loopback".into(),
            base + Duration::from_secs(200),
            1200,
            "sec".into(),
            1,
        ));
        *state.session.lock().unwrap() = Some(new_inv.clone());
        let fail_out = record_failed_attempt_if_current(&state, &old_inv);
        assert!(matches!(fail_out, FailedAttemptOutcome::Stale));
        assert_eq!(new_inv.failed_attempts.load(Ordering::Relaxed), 0);
        assert!(!state.last_pin_exhausted.load(Ordering::Relaxed));

        // 3. Competing finishes on same invite -> 1 write, 1 upsert, 1 consumed
        let inv_comp = new_inv.clone();
        let mut wr_a = MockPairWriter::new();
        let mut wr_b = MockPairWriter::new();
        let (o1, o2) = tokio::join!(
            authorize_and_commit_finish(
                &state,
                &inv_comp,
                &mut wr_a,
                1,
                &dummy_fin,
                dummy_peer("A"),
                Duration::from_secs(8),
            ),
            authorize_and_commit_finish(
                &state,
                &inv_comp,
                &mut wr_b,
                2,
                &dummy_fin,
                dummy_peer("B"),
                Duration::from_secs(8),
            ),
        );
        let committed_cnt = [
            matches!(o1, FinishCommitOutcome::Committed),
            matches!(o2, FinishCommitOutcome::Committed),
        ]
        .into_iter()
        .filter(|x| *x)
        .count();
        let rejected_cnt = [
            matches!(
                o1,
                FinishCommitOutcome::Rejected("pairing_session_unavailable")
            ),
            matches!(
                o2,
                FinishCommitOutcome::Rejected("pairing_session_unavailable")
            ),
        ]
        .into_iter()
        .filter(|x| *x)
        .count();
        assert_eq!(committed_cnt, 1);
        assert_eq!(rejected_cnt, 1);
        assert_eq!(store.lock().unwrap().len(), 1);
        assert_eq!(inv_comp.paired_count.load(Ordering::Relaxed), 1);

        // 4. Partial write interrupted by revocation / failure -> retires invite, 0 peer upsert
        let store2 = Arc::new(std::sync::Mutex::new(Vec::new()));
        let state2 = make_test_state_with_store(clock.clone(), store2.clone(), false);
        let inv_part = Arc::new(ActivePairSession::new_with_deadline(
            "654321".into(),
            50053,
            "127.0.0.1".into(),
            "loopback".into(),
            base + Duration::from_secs(180),
            1180,
            "sec".into(),
            1,
        ));
        *state2.session.lock().unwrap() = Some(inv_part.clone());
        let mut wr_part = MockPairWriter::new();
        wr_part.max_per_write = 10;
        wr_part.fail_after_bytes = Some(10);
        let out_part = authorize_and_commit_finish(
            &state2,
            &inv_part,
            &mut wr_part,
            1,
            &dummy_fin,
            dummy_peer("partial"),
            Duration::from_secs(8),
        )
        .await;
        assert!(matches!(out_part, FinishCommitOutcome::WriteFailed(_)));
        assert_eq!(inv_part.paired_count.load(Ordering::Relaxed), 0);
        assert!(!inv_part.active.load(Ordering::Relaxed));
        assert!(store2.lock().unwrap().is_empty());

        // 5. Complete local write followed by peer store failure -> invite stays consumed, persist error reported
        let store3 = Arc::new(std::sync::Mutex::new(Vec::new()));
        let state3 = make_test_state_with_store(clock.clone(), store3, true);
        let inv_pe = Arc::new(ActivePairSession::new_with_deadline(
            "777888".into(),
            50053,
            "127.0.0.1".into(),
            "loopback".into(),
            base + Duration::from_secs(180),
            1180,
            "sec".into(),
            1,
        ));
        *state3.session.lock().unwrap() = Some(inv_pe.clone());
        let mut wr_pe = MockPairWriter::new();
        wr_pe.max_per_write = 16; // multi-chunk partial try_write completing cleanly
        wr_pe.would_block_count = 1;
        let out_pe = authorize_and_commit_finish(
            &state3,
            &inv_pe,
            &mut wr_pe,
            1,
            &dummy_fin,
            dummy_peer("persist_err"),
            Duration::from_secs(8),
        )
        .await;
        assert!(matches!(
            out_pe,
            FinishCommitOutcome::CommittedWithPersistError(_)
        ));
        assert_eq!(inv_pe.paired_count.load(Ordering::Relaxed), 1);
        assert!(!inv_pe.active.load(Ordering::Relaxed));
    }

    #[tokio::test]
    async fn pairing_release_outgoing_join_revokes_host_at_publish_without_blocking_stop() {
        let tmp =
            std::env::temp_dir().join(format!("aeromesh_pair_join_rev_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        std::env::set_var("AEROMESH_DATA_DIR", &tmp);

        let state = PairingState::default();
        let _start_resp = post_pair_start(State(state.clone())).await.into_response();
        assert!(state.session.lock().unwrap().is_some());

        let rem_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let rem_port = rem_listener.local_addr().unwrap().port();
        let entered_net = Arc::new(tokio::sync::Notify::new());
        let release_net = Arc::new(tokio::sync::Notify::new());
        let en_c = entered_net.clone();
        let rn_c = release_net.clone();

        tokio::spawn(async move {
            let (mut sock, _) = rem_listener.accept().await.unwrap();
            let (rd, mut wr) = sock.split();
            let mut reader = BufReader::new(rd);
            let hs = Spake2HostSession::new("Remote-Host", "sid-rem", "654321").unwrap();
            write_json_line(
                &mut wr,
                &json!({
                    "ok": true,
                    "op": "PAIR_INIT",
                    "protocol": PAIR_PROTOCOL_V2,
                    "version": PAIR_PROTOCOL_VERSION,
                    "session_id": "sid-rem",
                    "host_id": "Remote-Host",
                    "pB": hex::encode(hs.public_message_bytes()),
                    "node_name": "Remote-Host",
                    "worker_endpoint": "10.8.8.8:50052"
                }),
            )
            .await
            .unwrap();
            let auth = read_bounded_json_line(&mut reader).await.unwrap();
            en_c.notify_one();
            rn_c.notified().await;
            let payload = json!({"worker_secret": "z".repeat(64), "key_epoch": 3}).to_string();
            let out = hs
                .finish_and_seal(
                    auth["joiner_id"].as_str().unwrap(),
                    &hex::decode(auth["pA"].as_str().unwrap()).unwrap(),
                    &hex::decode(auth["confirm_joiner"].as_str().unwrap()).unwrap(),
                    payload.as_bytes(),
                )
                .unwrap();
            write_json_line(
                &mut wr,
                &json!({
                    "ok": true,
                    "op": "PAIR_FINISH",
                    "protocol": PAIR_PROTOCOL_V2,
                    "version": PAIR_PROTOCOL_VERSION,
                    "session_id": "sid-rem",
                    "confirm_host": hex::encode(out.confirm_host),
                    "nonce": hex::encode(out.nonce),
                    "ciphertext": hex::encode(out.ciphertext)
                }),
            )
            .await
            .unwrap();
        });

        let st_c = state.clone();
        let join_handle = tokio::spawn(async move {
            post_pair_join(
                State(st_c),
                Json(PairJoinReq {
                    invite_code: None,
                    host: Some(format!("127.0.0.1:{}", rem_port)),
                    pin: Some("654321".to_string()),
                }),
            )
            .await
            .into_response()
        });

        entered_net.notified().await;
        // Stop must not block on paused network join
        tokio::time::timeout(Duration::from_secs(1), post_pair_stop(State(state.clone())))
            .await
            .expect("post_pair_stop must not be blocked by remote join network exchange");
        assert!(state.session.lock().unwrap().is_none());

        // Start a fresh hosted invite and release join -> credential adoption revokes hosted invite
        let _ = post_pair_start(State(state.clone())).await.into_response();
        assert!(state.session.lock().unwrap().is_some());
        release_net.notify_one();
        let join_resp = join_handle.await.unwrap();
        assert_eq!(join_resp.status(), StatusCode::OK);
        assert!(state.session.lock().unwrap().is_none());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    static TEST_ENV_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    fn shared_v2_metadata_fixture() -> HostMetadataSnapshot {
        HostMetadataSnapshot {
            node_name: "Studio-Alpha-Node".to_string(),
            gpu: "NVIDIA RTX 4060".to_string(),
            wifi_ip: "192.168.10.25".to_string(),
            tailscale_ip: "100.64.10.25".to_string(),
            worker_endpoint: "100.64.10.25:50052".to_string(),
            models: vec![
                "Qwen2.5-7B-Instruct-Q4_K_M.gguf".to_string(),
                "Llama-3.2-3B-日本語-Q4_K_M.gguf".to_string(),
            ],
        }
    }

    async fn spawn_test_pair_host(
        pin: &str,
        secret: &str,
        meta: HostMetadataSnapshot,
    ) -> (
        u16,
        Arc<Mutex<Vec<PairedPeer>>>,
        PairingState,
        Arc<ActivePairSession>,
    ) {
        let store = Arc::new(Mutex::new(Vec::new()));
        let store_ref = store.clone();
        let state = PairingState {
            session: Arc::new(Mutex::new(None)),
            key_epoch: Arc::new(AtomicU64::new(1)),
            rotation_lock: Arc::new(tokio::sync::Mutex::new(())),
            coordinator: None,
            last_pin_exhausted: Arc::new(AtomicBool::new(false)),
            clock: Arc::new(tokio::time::Instant::now),
            peer_upsert: Arc::new(move |p| {
                store_ref.lock().unwrap().push(p);
                Ok(())
            }),
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let deadline = (state.clock)() + Duration::from_secs(PAIR_SESSION_TTL_SECS);
        let session = Arc::new(
            ActivePairSession::new_with_deadline(
                pin.to_string(),
                port,
                "127.0.0.1".to_string(),
                "lan".to_string(),
                deadline,
                now_unix_secs() + PAIR_SESSION_TTL_SECS,
                secret.to_string(),
                1,
            )
            .with_host_metadata(meta),
        );
        *state.session.lock().unwrap() = Some(session.clone());
        let st_clone = state.clone();
        let sess_clone = session.clone();
        tokio::spawn(async move {
            let mut rx = sess_clone.revoked_tx.subscribe();
            loop {
                if *rx.borrow() {
                    break;
                }
                tokio::select! {
                    biased;
                    _ = rx.changed() => break,
                    res = listener.accept() => {
                        if let Ok((sock, addr)) = res {
                            let st_c = st_clone.clone();
                            let sr = sess_clone.clone();
                            tokio::spawn(async move {
                                handle_pair_client(sock, addr, st_c, sr).await;
                            });
                        }
                    }
                }
            }
        });
        (port, store, state, session)
    }

    #[tokio::test]
    async fn test_pairing_inventory_public_challenge_and_probe() {
        let meta = HostMetadataSnapshot {
            node_name: "Secret-Workstation-Name".to_string(),
            gpu: "NVIDIA RTX 4090 24GB".to_string(),
            wifi_ip: "192.168.10.25".to_string(),
            tailscale_ip: "100.64.10.25".to_string(),
            worker_endpoint: "100.64.10.25:50052".to_string(),
            models: vec!["Private-Confidential-Model-Q4_K_M.gguf".to_string()],
        };
        let (port, _, state, _) = spawn_test_pair_host("482913", &"k".repeat(64), meta).await;

        let mut stream = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        let (rd, mut wr) = stream.split();
        let mut reader = BufReader::new(rd);
        let init_msg = read_bounded_json_line(&mut reader).await.unwrap();
        let keys: std::collections::BTreeSet<&str> = init_msg
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let expected: std::collections::BTreeSet<&str> = [
            "ok",
            "op",
            "protocol",
            "version",
            "session_id",
            "host_id",
            "pB",
            "transport_scope",
            "expires_in",
        ]
        .into_iter()
        .collect();
        assert_eq!(keys, expected);
        let sid = init_msg["session_id"].as_str().unwrap();
        assert_eq!(
            init_msg["host_id"].as_str().unwrap(),
            opaque_pair_host_id(sid)
        );
        let init_raw = serde_json::to_string(&init_msg).unwrap();
        assert!(!init_raw.contains("Secret-Workstation-Name"));
        assert!(!init_raw.contains("Private-Confidential"));

        write_json_line(&mut wr, &json!({"op": "probe"}))
            .await
            .unwrap();
        let probe_reply = read_bounded_json_line(&mut reader).await.unwrap();
        let probe_keys: std::collections::BTreeSet<&str> = probe_reply
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let expected_probe: std::collections::BTreeSet<&str> = [
            "ok",
            "protocol",
            "version",
            "pair_port",
            "expires_in",
            "transport_scope",
        ]
        .into_iter()
        .collect();
        assert_eq!(probe_keys, expected_probe);
        assert_eq!(probe_reply["pair_port"].as_u64(), Some(u64::from(port)));
        invalidate_active_session(&state);
    }

    #[tokio::test]
    async fn test_pairing_inventory_valid_with_protected_metadata() {
        let _guard = TEST_ENV_LOCK.lock().await;
        let tmp = std::env::temp_dir().join("aeromesh_pair_inv_valid");
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::create_dir_all(&tmp);
        env::set_var("AEROMESH_DATA_DIR", &tmp);

        let fixture = shared_v2_metadata_fixture();
        // Verify shared v2 plaintext serializer & parser compatibility.
        let shared_pt = budget_sealed_finish_plaintext(
            "shared-sid",
            &"z".repeat(64),
            &secret_fingerprint(&"z".repeat(64)),
            4,
            "host-shared",
            &fixture,
            MAX_LINE_BYTES,
        )
        .unwrap();
        let pt_val: Value = serde_json::from_slice(&shared_pt).unwrap();
        let parsed_shared = extract_authenticated_host_metadata(&pt_val, "10.0.0.9").unwrap();
        assert_eq!(parsed_shared.node_name, fixture.node_name);
        assert_eq!(parsed_shared.worker_endpoint, fixture.worker_endpoint);
        assert_eq!(parsed_shared.models, fixture.models);

        let host_secret = "s".repeat(64);
        let (port, _, state, _) =
            spawn_test_pair_host("593827", &host_secret, fixture.clone()).await;

        let join_store = Arc::new(Mutex::new(Vec::<PairedPeer>::new()));
        let join_store_ref = join_store.clone();
        let join_state = PairingState {
            session: Arc::new(Mutex::new(None)),
            key_epoch: Arc::new(AtomicU64::new(1)),
            rotation_lock: Arc::new(tokio::sync::Mutex::new(())),
            coordinator: None,
            last_pin_exhausted: Arc::new(AtomicBool::new(false)),
            clock: Arc::new(tokio::time::Instant::now),
            peer_upsert: Arc::new(move |p| {
                join_store_ref.lock().unwrap().push(p);
                Ok(())
            }),
        };

        let resp = post_pair_join(
            State(join_state),
            Json(PairJoinReq {
                invite_code: None,
                host: Some(format!("127.0.0.1:{}", port)),
                pin: Some("593827".to_string()),
            }),
        )
        .await
        .into_response();
        assert_eq!(resp.status(), StatusCode::OK);
        let peers = join_store.lock().unwrap().clone();
        assert_eq!(peers.len(), 1);
        assert_eq!(peers[0].node_name, fixture.node_name);
        assert_eq!(peers[0].worker_endpoint, fixture.worker_endpoint);
        assert_eq!(peers[0].models, fixture.models);
        assert_eq!(
            peers[0].cluster_fingerprint,
            secret_fingerprint(&host_secret)
        );

        invalidate_active_session(&state);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn test_pairing_inventory_invalid_proof_revoked_and_tampered_ciphertext() {
        let _guard = TEST_ENV_LOCK.lock().await;
        let tmp = std::env::temp_dir().join("aeromesh_pair_inv_bad");
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::create_dir_all(&tmp);
        env::set_var("AEROMESH_DATA_DIR", &tmp);

        let meta = shared_v2_metadata_fixture();
        let (port, _, state, _) = spawn_test_pair_host("135790", &"t".repeat(64), meta).await;

        let join_store = Arc::new(Mutex::new(Vec::<PairedPeer>::new()));
        let join_store_ref = join_store.clone();
        let join_state = PairingState {
            session: Arc::new(Mutex::new(None)),
            key_epoch: Arc::new(AtomicU64::new(1)),
            rotation_lock: Arc::new(tokio::sync::Mutex::new(())),
            coordinator: None,
            last_pin_exhausted: Arc::new(AtomicBool::new(false)),
            clock: Arc::new(tokio::time::Instant::now),
            peer_upsert: Arc::new(move |p| {
                join_store_ref.lock().unwrap().push(p);
                Ok(())
            }),
        };

        // 1. Invalid PIN returns unauthorized and persists nothing.
        let r_bad = post_pair_join(
            State(join_state.clone()),
            Json(PairJoinReq {
                invite_code: None,
                host: Some(format!("127.0.0.1:{}", port)),
                pin: Some("000000".to_string()),
            }),
        )
        .await
        .into_response();
        assert_eq!(r_bad.status(), StatusCode::UNAUTHORIZED);
        assert!(join_store.lock().unwrap().is_empty());

        // 2. Revoked invite refuses join and persists nothing.
        invalidate_active_session(&state);
        let r_rev = post_pair_join(
            State(join_state.clone()),
            Json(PairJoinReq {
                invite_code: None,
                host: Some(format!("127.0.0.1:{}", port)),
                pin: Some("135790".to_string()),
            }),
        )
        .await
        .into_response();
        assert_ne!(r_rev.status(), StatusCode::OK);
        assert!(join_store.lock().unwrap().is_empty());

        // 3. Tampered PAIR_FINISH ciphertext rejects before persisting credentials or peer.
        env::set_var(
            "AEROMESH_WORKER_SECRET",
            "original-secret-stays-intact-1234",
        );
        let tamper_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let tamper_port = tamper_listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let (mut sock, _) = tamper_listener.accept().await.unwrap();
            let (rd, mut wr) = sock.split();
            let mut reader = BufReader::new(rd);
            let sid = "sid-tamper";
            let hid = opaque_pair_host_id(sid);
            let hs = Spake2HostSession::new(&hid, sid, "654321").unwrap();
            write_json_line(
                &mut wr,
                &json!({
                    "ok": true,
                    "op": "PAIR_INIT",
                    "protocol": PAIR_PROTOCOL_V2,
                    "version": PAIR_PROTOCOL_VERSION,
                    "session_id": sid,
                    "host_id": hid,
                    "pB": hex::encode(hs.public_message_bytes()),
                    "transport_scope": "lan",
                    "expires_in": 180
                }),
            )
            .await
            .unwrap();
            let auth = read_bounded_json_line(&mut reader).await.unwrap();
            let out = hs
                .finish_and_seal(
                    auth["joiner_id"].as_str().unwrap(),
                    &hex::decode(auth["pA"].as_str().unwrap()).unwrap(),
                    &hex::decode(auth["confirm_joiner"].as_str().unwrap()).unwrap(),
                    json!({"worker_secret": "x".repeat(64)})
                        .to_string()
                        .as_bytes(),
                )
                .unwrap();
            let mut bad_ct = out.ciphertext;
            bad_ct[0] ^= 0xff;
            write_json_line(
                &mut wr,
                &json!({
                    "ok": true,
                    "op": "PAIR_FINISH",
                    "protocol": PAIR_PROTOCOL_V2,
                    "version": PAIR_PROTOCOL_VERSION,
                    "session_id": sid,
                    "confirm_host": hex::encode(out.confirm_host),
                    "nonce": hex::encode(out.nonce),
                    "ciphertext": hex::encode(bad_ct)
                }),
            )
            .await
            .unwrap();
        });

        let r_tamper = post_pair_join(
            State(join_state),
            Json(PairJoinReq {
                invite_code: None,
                host: Some(format!("127.0.0.1:{}", tamper_port)),
                pin: Some("654321".to_string()),
            }),
        )
        .await
        .into_response();
        assert_eq!(r_tamper.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            env::var("AEROMESH_WORKER_SECRET").unwrap(),
            "original-secret-stays-intact-1234"
        );
        assert!(join_store.lock().unwrap().is_empty());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn test_pairing_inventory_large_unicode_within_frame_cap() {
        let _guard = TEST_ENV_LOCK.lock().await;
        let tmp = std::env::temp_dir().join("aeromesh_pair_inv_unicode");
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::create_dir_all(&tmp);
        env::set_var("AEROMESH_DATA_DIR", &tmp);

        let unicode_models: Vec<String> = (0..150)
            .map(|i| format!("モデル-🚀-{:03}-{}-Q4_K_M.gguf", i, "あいうえお".repeat(12)))
            .collect();
        let meta = HostMetadataSnapshot {
            node_name: "Unicode-Host-日本語".to_string(),
            gpu: "NVIDIA RTX 4060".to_string(),
            wifi_ip: "192.168.10.25".to_string(),
            tailscale_ip: "100.64.10.25".to_string(),
            worker_endpoint: "100.64.10.25:50052".to_string(),
            models: unicode_models.clone(),
        };
        let (port, _, state, _) = spawn_test_pair_host("864209", &"u".repeat(64), meta).await;

        let join_store = Arc::new(Mutex::new(Vec::<PairedPeer>::new()));
        let join_store_ref = join_store.clone();
        let join_state = PairingState {
            session: Arc::new(Mutex::new(None)),
            key_epoch: Arc::new(AtomicU64::new(1)),
            rotation_lock: Arc::new(tokio::sync::Mutex::new(())),
            coordinator: None,
            last_pin_exhausted: Arc::new(AtomicBool::new(false)),
            clock: Arc::new(tokio::time::Instant::now),
            peer_upsert: Arc::new(move |p| {
                join_store_ref.lock().unwrap().push(p);
                Ok(())
            }),
        };
        let resp = post_pair_join(
            State(join_state),
            Json(PairJoinReq {
                invite_code: None,
                host: Some(format!("127.0.0.1:{}", port)),
                pin: Some("864209".to_string()),
            }),
        )
        .await
        .into_response();
        assert_eq!(resp.status(), StatusCode::OK);
        let peers = join_store.lock().unwrap().clone();
        assert_eq!(peers.len(), 1);
        assert!(!peers[0].models.is_empty() && peers[0].models.len() <= 100);
        for m in &peers[0].models {
            assert!(unicode_models.contains(m));
            assert!(m.ends_with(".gguf"));
        }

        invalidate_active_session(&state);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn test_pairing_inventory_legacy_v2_finish_and_discovery() {
        let _guard = TEST_ENV_LOCK.lock().await;
        let tmp = std::env::temp_dir().join("aeromesh_pair_inv_legacy");
        let _ = std::fs::remove_dir_all(&tmp);
        let _ = std::fs::create_dir_all(&tmp);
        env::set_var("AEROMESH_DATA_DIR", &tmp);

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            for _ in 0..2 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let (rd, mut wr) = sock.split();
                    let mut reader = BufReader::new(rd);
                    let sid = "sid-legacy-v2";
                    let hid = opaque_pair_host_id(sid);
                    let hs = Spake2HostSession::new(&hid, sid, "246810").unwrap();
                    write_json_line(
                        &mut wr,
                        &json!({
                            "ok": true,
                            "op": "PAIR_INIT",
                            "protocol": PAIR_PROTOCOL_V2,
                            "version": PAIR_PROTOCOL_VERSION,
                            "session_id": sid,
                            "host_id": hid,
                            "pB": hex::encode(hs.public_message_bytes()),
                            "transport_scope": "lan",
                            "expires_in": 120
                        }),
                    )
                    .await
                    .unwrap();
                    let msg = read_bounded_json_line(&mut reader).await.unwrap();
                    if msg.get("op").and_then(|v| v.as_str()) == Some("probe") {
                        write_json_line(
                            &mut wr,
                            &json!({
                                "ok": true,
                                "protocol": PAIR_PROTOCOL_V2,
                                "version": PAIR_PROTOCOL_VERSION,
                                "pair_port": port,
                                "expires_in": 120,
                                "transport_scope": "lan"
                            }),
                        )
                        .await
                        .unwrap();
                        return;
                    }
                    let out = hs
                        .finish_and_seal(
                            msg["joiner_id"].as_str().unwrap(),
                            &hex::decode(msg["pA"].as_str().unwrap()).unwrap(),
                            &hex::decode(msg["confirm_joiner"].as_str().unwrap()).unwrap(),
                            json!({"worker_secret": "7".repeat(64), "key_epoch": 2})
                                .to_string()
                                .as_bytes(),
                        )
                        .unwrap();
                    write_json_line(
                        &mut wr,
                        &json!({
                            "ok": true,
                            "op": "PAIR_FINISH",
                            "protocol": PAIR_PROTOCOL_V2,
                            "version": PAIR_PROTOCOL_VERSION,
                            "session_id": sid,
                            "confirm_host": hex::encode(out.confirm_host),
                            "nonce": hex::encode(out.nonce),
                            "ciphertext": hex::encode(out.ciphertext)
                        }),
                    )
                    .await
                    .unwrap();
                });
            }
        });

        let card = probe_discovery_host("127.0.0.1".to_string(), port, "Wi-Fi LAN".to_string())
            .await
            .expect("discovery probe should succeed");
        assert_eq!(card["host"], "127.0.0.1");
        assert_eq!(card["port"], port);
        assert_eq!(card["gpu"], "GPU / CPU");
        assert_eq!(card["cluster_fingerprint"], "");
        assert_eq!(card["node_name"], "AeroMesh Host (127.0.0.1)");

        let join_store = Arc::new(Mutex::new(Vec::<PairedPeer>::new()));
        let join_store_ref = join_store.clone();
        let join_state = PairingState {
            session: Arc::new(Mutex::new(None)),
            key_epoch: Arc::new(AtomicU64::new(1)),
            rotation_lock: Arc::new(tokio::sync::Mutex::new(())),
            coordinator: None,
            last_pin_exhausted: Arc::new(AtomicBool::new(false)),
            clock: Arc::new(tokio::time::Instant::now),
            peer_upsert: Arc::new(move |p| {
                join_store_ref.lock().unwrap().push(p);
                Ok(())
            }),
        };
        let resp = post_pair_join(
            State(join_state),
            Json(PairJoinReq {
                invite_code: None,
                host: Some(format!("127.0.0.1:{}", port)),
                pin: Some("246810".to_string()),
            }),
        )
        .await
        .into_response();
        assert_eq!(resp.status(), StatusCode::OK);
        let peers = join_store.lock().unwrap().clone();
        assert_eq!(peers[0].node_name, "AeroMesh-Host");
        assert_eq!(peers[0].gpu, "GPU / CPU");
        assert_eq!(peers[0].worker_endpoint, "127.0.0.1:50052");
        assert!(peers[0].models.is_empty());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
