#![windows_subsystem = "windows"]
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader as StdBufReader};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::{
    body::Body,
    extract::{DefaultBodyLimit, Path as AxumPath, Request, State},
    http::{header, HeaderMap, HeaderValue, Method, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use bytes::Bytes;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;
use tower_http::cors::{Any, CorsLayer};

use aeromesh_engine::SafeProcessJob;

#[path = "../model_hub.rs"]
mod model_hub;
#[path = "../pairing.rs"]
mod pairing;

const CREATE_NO_WINDOW: u32 = 0x08000000;

struct RuntimeProcess {
    role: String,
    model: String,
    model_arg: String,
    peers: String,
    child: Option<Child>,
    job: Option<SafeProcessJob>,
    worker_id: String,
    control_url: Option<String>,
    supervisor_token: Option<String>,
    key_epoch: u64,
    logs: Arc<Mutex<Vec<String>>>,
}

#[derive(Clone)]
struct DesktopState {
    install_dir: PathBuf,
    data_dir: PathBuf,
    api_key: String,
    operator_token: String,
    port: u16,
    runtime: Arc<Mutex<RuntimeProcess>>,
}

fn generate_csprng_hex(num_bytes: usize) -> String {
    let mut buf = vec![0u8; num_bytes];
    if getrandom::getrandom(&mut buf).is_ok() {
        return hex::encode(buf);
    }
    // Fallback mixing high-resolution time + PID + stack address if OS RNG fails unexpectedly
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let mut h = Sha256::new();
    h.update(now.to_le_bytes());
    h.update(std::process::id().to_le_bytes());
    h.update((&buf as *const Vec<u8> as usize).to_le_bytes());
    hex::encode(h.finalize())
}

fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn ensure_env_secrets() -> (String, String) {
    let mut api_key = env::var("AEROMESH_API_KEY").unwrap_or_default();
    let mut worker_secret = env::var("AEROMESH_WORKER_SECRET").unwrap_or_default();

    for candidate in aeromesh_core::env_search_paths() {
        if candidate.is_file() {
            if let Ok(content) = fs::read_to_string(&candidate) {
                for line in content.lines() {
                    let line = line.trim();
                    if line.is_empty() || line.starts_with('#') {
                        continue;
                    }
                    if let Some((k, v)) = line.split_once('=') {
                        let k = k.trim();
                        let v = v.trim().trim_matches('"').trim_matches('\'');
                        if env::var(k).is_err() {
                            env::set_var(k, v);
                        }
                        if k == "AEROMESH_API_KEY" && api_key.is_empty() {
                            api_key = v.to_string();
                        }
                        if k == "AEROMESH_WORKER_SECRET" && worker_secret.is_empty() {
                            worker_secret = v.to_string();
                        }
                    }
                }
            }
            break;
        }
    }

    if api_key.trim().is_empty() {
        api_key = generate_csprng_hex(32);
    }
    if worker_secret.trim().is_empty() {
        worker_secret = generate_csprng_hex(32);
    }

    env::set_var("AEROMESH_API_KEY", &api_key);
    env::set_var("AEROMESH_WORKER_SECRET", &worker_secret);
    if env::var("AEROMESH_ACTIVATION_DTYPE").is_err() {
        env::set_var("AEROMESH_ACTIVATION_DTYPE", "int8");
    }

    let env_path = aeromesh_core::env_file_path();
    if !env_path.exists() {
        if let Some(parent) = env_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(
            &env_path,
            format!(
                "AEROMESH_API_KEY={}\nAEROMESH_WORKER_SECRET={}\nAEROMESH_ACTIVATION_DTYPE=int8\n",
                api_key, worker_secret
            ),
        );
    }
    (api_key, worker_secret)
}

fn get_local_wifi_ip() -> String {
    if let Ok(sock) = UdpSocket::bind("0.0.0.0:0") {
        if sock.connect("8.8.8.8:80").is_ok() {
            if let Ok(addr) = sock.local_addr() {
                return addr.ip().to_string();
            }
        }
    }
    "127.0.0.1".to_string()
}

fn get_tailscale_ip() -> String {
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
    "Not Connected".to_string()
}

fn get_gpu_summary() -> String {
    let candidates = [
        "nvidia-smi",
        r"C:\Windows\System32\nvidia-smi.exe",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
    ];
    for p in candidates {
        if let Ok(out) = Command::new(p)
            .creation_flags(CREATE_NO_WINDOW)
            .args([
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader",
            ])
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
    "CPU / Integrated GPU".to_string()
}

async fn discover_workers(port: u16) -> Vec<Value> {
    let mut candidates: HashMap<String, (String, String)> = HashMap::new();
    let my_wifi = get_local_wifi_ip();
    let my_ts = get_tailscale_ip();

    // 1. Tailscale peers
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
                            let host = peer
                                .get("HostName")
                                .and_then(|h| h.as_str())
                                .unwrap_or("tailscale-peer")
                                .to_string();
                            if let Some(ips) = peer.get("TailscaleIPs").and_then(|i| i.as_array()) {
                                for ip in ips.iter().filter_map(|x| x.as_str()) {
                                    if ip.contains('.') && ip != my_ts {
                                        candidates.insert(
                                            ip.to_string(),
                                            (
                                                "Tailscale Direct WireGuard".to_string(),
                                                host.clone(),
                                            ),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Local Wi-Fi / LAN ARP table (passive, avoids noisy /24 port sweeps)
    if let Ok(out) = Command::new("arp")
        .creation_flags(CREATE_NO_WINDOW)
        .arg("-a")
        .output()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines() {
            if line.contains("dynamic") {
                if let Some(ip_tok) = line.split_whitespace().next() {
                    if ip_tok.chars().filter(|&c| c == '.').count() == 3
                        && !ip_tok.ends_with(".255")
                        && !ip_tok.starts_with("224.")
                        && ip_tok != "127.0.0.1"
                        && ip_tok != my_wifi
                    {
                        candidates.entry(ip_tok.to_string()).or_insert_with(|| {
                            (
                                "Wi-Fi / LAN Direct TCP".to_string(),
                                format!("lan-{}", ip_tok),
                            )
                        });
                    }
                }
            }
        }
    }

    let mut handles = Vec::new();
    for (ip, (net_type, host)) in candidates {
        handles.push(tokio::spawn(async move {
            let addr_str = format!("{}:{}", ip, port);
            let sock_addr: SocketAddr = addr_str.parse().ok()?;
            let t0 = Instant::now();
            match tokio::time::timeout(Duration::from_millis(350), TcpStream::connect(sock_addr))
                .await
            {
                Ok(Ok(_)) => {
                    let rtt = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
                    Some(json!({
                        "endpoint": addr_str,
                        "ip": ip,
                        "port": port,
                        "type": net_type,
                        "hostname": host,
                        "rtt_ms": rtt
                    }))
                }
                _ => None,
            }
        }));
    }

    let mut found = Vec::new();
    for h in handles {
        if let Ok(Some(hit)) = h.await {
            found.push(hit);
        }
    }
    found
}

fn push_log(logs: &Arc<Mutex<Vec<String>>>, line: String) {
    if let Ok(mut guard) = logs.lock() {
        guard.push(line);
        if guard.len() > 120 {
            let drain_count = guard.len() - 120;
            guard.drain(0..drain_count);
        }
    }
}

fn pick_free_loopback_port() -> Result<u16, String> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("Failed to reserve loopback control port: {}", e))?;
    listener
        .local_addr()
        .map(|a| a.port())
        .map_err(|e| format!("Failed to read reserved control port: {}", e))
}

fn read_latest_persisted_env_var(key: &str) -> Option<String> {
    for candidate in aeromesh_core::env_search_paths() {
        if candidate.is_file() {
            if let Ok(content) = fs::read_to_string(&candidate) {
                let prefix = format!("{}=", key);
                for line in content.lines() {
                    let trimmed = line.trim();
                    if trimmed.starts_with(&prefix) {
                        let val = trimmed[prefix.len()..]
                            .trim()
                            .trim_matches('"')
                            .trim_matches('\'')
                            .to_string();
                        if !val.is_empty() {
                            return Some(val);
                        }
                    }
                }
            }
            break;
        }
    }
    env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn stop_child_runtime(rt: &mut RuntimeProcess) -> bool {
    let mut exited = true;
    if let Some(mut old) = rt.child.take() {
        exited = aeromesh_engine::terminate_child_process(&mut old);
        if !exited {
            rt.child = Some(old);
        }
    }
    if exited {
        // Dropping the Job Object immediately guarantees kernel reclamation of any nested processes/VRAM
        rt.job.take();
        rt.control_url = None;
        rt.supervisor_token = None;
    }
    exited
}

fn validate_peers_list(raw_peers: &str) -> Result<String, String> {
    let trimmed = raw_peers.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    let paired = pairing::load_paired_peers();
    let overlay_only = aeromesh_core::overlay_only_pipeline_enabled();
    let local_worker_id = aeromesh_core::resolve_local_peer_id("worker");
    let mut valid = Vec::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let (explicit_id, addr_raw) = match p.split_once('@') {
            Some((pid, a)) => (Some(pid.trim()), a.trim()),
            None => (None, p),
        };
        let addr: SocketAddr = addr_raw
            .parse()
            .map_err(|_| format!("Invalid peer socket address '{}'. Expected IP:PORT.", p))?;
        if overlay_only && !aeromesh_core::is_tailscale_overlay_ip(addr.ip()) {
            return Err(format!(
                "overlay_policy_violation: Peer '{}' is outside Tailscale overlay while AEROMESH_PIPELINE_OVERLAY_ONLY is enabled.",
                addr
            ));
        }
        let addr_str = addr.to_string();
        let peer_id = if addr.ip().is_loopback() {
            if let Some(pid) = explicit_id {
                if pid != local_worker_id {
                    return Err(format!(
                        "unpaired_peer_mismatch: Peer ID '{}' does not match loopback identity '{}'.",
                        pid, local_worker_id
                    ));
                }
            }
            local_worker_id.clone()
        } else if let Some(reg) = paired
            .iter()
            .find(|entry| entry.worker_endpoint == addr_str)
        {
            let reg_id = reg.node_name.trim();
            if reg_id.is_empty() {
                return Err(format!(
                    "Paired peer {} is missing a node identity.",
                    addr_str
                ));
            }
            if let Some(pid) = explicit_id {
                if pid != reg_id && pid != reg.id {
                    return Err(format!(
                        "unpaired_peer_mismatch: Peer ID '{}' does not match paired identity '{}' for {}.",
                        pid, reg_id, addr_str
                    ));
                }
            }
            reg_id.to_string()
        } else {
            return Err(format!(
                "unpaired_peer_address: Peer '{}' is not in the paired cluster registry.",
                addr_str
            ));
        };
        valid.push(aeromesh_core::format_hop_spec(&peer_id, &addr_str));
    }
    Ok(valid.join(","))
}

fn spawn_role_process(
    install_dir: &Path,
    data_dir: &Path,
    rt: &mut RuntimeProcess,
    role: &str,
    model: &str,
    peers: &str,
) -> Result<(), String> {
    if !matches!(role, "worker" | "coordinator" | "all") {
        return Err(format!("Unsupported role '{}'", role));
    }

    let safe_peers = validate_peers_list(peers)?;
    let model_path =
        aeromesh_core::resolve_confined_model_path(model).map_err(|e| e.to_string())?;
    let model_arg = model_path.to_string_lossy().to_string();

    if !stop_child_runtime(rt) {
        return Err("Previous managed engine process refused to terminate".to_string());
    }

    let release_engine = install_dir
        .join("target")
        .join("release")
        .join("aeromesh.exe");
    // Match launch-app.bat in source checkouts, where stale copies may also exist.
    let engine_exe = install_dir
        .join("Cargo.toml")
        .is_file()
        .then(|| release_engine.clone())
        .into_iter()
        .chain([
            install_dir.join("aeromesh.exe"),
            install_dir.join("bin").join("aeromesh.exe"),
            release_engine,
        ])
        .find(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from("aeromesh.exe"));

    let supervisor_token = generate_csprng_hex(32);
    let mut control_bind: Option<String> = None;
    let control_url = if role == "worker" {
        let ctrl_port = pick_free_loopback_port()?;
        let bind_str = format!("127.0.0.1:{}", ctrl_port);
        control_bind = Some(bind_str.clone());
        format!("http://{}/internal/rotate-cluster-key", bind_str)
    } else {
        "http://127.0.0.1:8080/internal/rotate-cluster-key".to_string()
    };

    let latest_worker_secret = read_latest_persisted_env_var("AEROMESH_WORKER_SECRET");
    let latest_api_key = read_latest_persisted_env_var("AEROMESH_API_KEY");
    let latest_epoch = read_latest_persisted_env_var("AEROMESH_KEY_EPOCH")
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&e| e > 0)
        .unwrap_or(1);

    let mut cmd = Command::new(&engine_exe);
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd.current_dir(data_dir);
    cmd.env("AEROMESH_SUPERVISOR_TOKEN", &supervisor_token);
    if env::var("AEROMESH_PEER_ID")
        .map(|s| s.trim().is_empty())
        .unwrap_or(true)
    {
        cmd.env(
            "AEROMESH_PEER_ID",
            &aeromesh_core::resolve_local_peer_id(role),
        );
    }
    if let Some(ref sec) = latest_worker_secret {
        cmd.env("AEROMESH_WORKER_SECRET", sec);
        env::set_var("AEROMESH_WORKER_SECRET", sec);
    }
    if let Some(ref api) = latest_api_key {
        cmd.env("AEROMESH_API_KEY", api);
    }
    if let Some(ref bind_str) = control_bind {
        cmd.env("AEROMESH_CONTROL_BIND", bind_str);
    } else {
        cmd.env_remove("AEROMESH_CONTROL_BIND");
    }
    if role == "worker" {
        cmd.args([
            "start", "--role", "worker", "--port", "50052", "--model", &model_arg,
        ]);
    } else if role == "coordinator" {
        if safe_peers.is_empty() {
            cmd.args([
                "start",
                "--role",
                "coordinator",
                "--model",
                &model_arg,
                "--port",
                "8080",
            ]);
        } else {
            cmd.args([
                "start",
                "--role",
                "coordinator",
                "--model",
                &model_arg,
                "--port",
                "8080",
                "--peers",
                &safe_peers,
            ]);
        }
    } else {
        cmd.args([
            "start", "--role", "all", "--model", &model_arg, "--port", "8080",
        ]);
    }

    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn {}: {}", engine_exe.display(), e))?;

    // Assign child process to a Win32 Job Object so closing or crashing the desktop app
    // immediately terminates aeromesh.exe and frees GPU VRAM.
    let job = match SafeProcessJob::new() {
        Ok(j) => {
            let _ = j.assign_child(&child);
            Some(j)
        }
        Err(_) => None,
    };

    let logs_ref = rt.logs.clone();
    if let Ok(mut g) = logs_ref.lock() {
        g.clear();
        g.push(format!(
            "[AeroMesh Studio] Started role '{}' with model '{}'",
            role.to_uppercase(),
            model_path
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| model.to_string())
        ));
    }

    if let Some(stdout) = child.stdout.take() {
        let logs_out = logs_ref.clone();
        std::thread::spawn(move || {
            let reader = StdBufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                println!("{}", line);
                push_log(&logs_out, line);
            }
        });
    }
    if let Some(stderr) = child.stderr.take() {
        let logs_err = logs_ref.clone();
        std::thread::spawn(move || {
            let reader = StdBufReader::new(stderr);
            for line in reader.lines().map_while(Result::ok) {
                eprintln!("{}", line);
                push_log(&logs_err, line);
            }
        });
    }

    rt.role = role.to_string();
    rt.model = model_path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| model_arg.clone());
    rt.model_arg = model_arg;
    rt.peers = safe_peers;
    rt.child = Some(child);
    rt.job = job;
    rt.control_url = Some(control_url);
    rt.supervisor_token = Some(supervisor_token);
    rt.key_epoch = latest_epoch;
    Ok(())
}

fn list_discovered_models() -> (Vec<String>, Vec<String>) {
    let mut gguf_seen = HashSet::new();
    let mut img_seen = HashSet::new();
    let mut gguf_models = Vec::new();
    let mut image_models = Vec::new();

    for dir in aeromesh_core::model_search_dirs() {
        if let Ok(entries) = fs::read_dir(&dir) {
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                if name.ends_with(".gguf")
                    && !name.contains("_stage")
                    && !name.starts_with(".aeromesh_")
                {
                    if gguf_seen.insert(name.clone()) {
                        gguf_models.push(name);
                    }
                } else if name.ends_with(".safetensors") && img_seen.insert(name.clone()) {
                    image_models.push(name);
                }
            }
        }
    }

    gguf_models.sort();
    image_models.sort();
    (gguf_models, image_models)
}

async fn get_node_state(State(st): State<Arc<DesktopState>>) -> impl IntoResponse {
    let (role, model, peers, running, logs) = {
        let mut rt = st.runtime.lock().unwrap();
        let is_alive = if let Some(ref mut c) = rt.child {
            matches!(c.try_wait(), Ok(None))
        } else {
            false
        };
        if !is_alive && rt.role != "idle" {
            rt.role = "idle".to_string();
        }
        let log_snapshot = rt.logs.lock().map(|g| g.clone()).unwrap_or_default();
        (
            rt.role.clone(),
            rt.model.clone(),
            rt.peers.clone(),
            is_alive,
            log_snapshot,
        )
    };

    let (gguf_models, image_models) = list_discovered_models();

    let cluster_fp =
        pairing::secret_fingerprint(&env::var("AEROMESH_WORKER_SECRET").unwrap_or_default());
    let paired_peers = pairing::load_paired_peers();

    Json(json!({
        "role": role,
        "running": running,
        "model": model,
        "peers": peers,
        "gpu": get_gpu_summary(),
        "tailscale_ip": get_tailscale_ip(),
        "wifi_ip": get_local_wifi_ip(),
        "models_dir": aeromesh_core::models_dir().to_string_lossy(),
        "models": gguf_models,
        "image_models": image_models,
        "cluster_fingerprint": cluster_fp,
        "paired_peers": paired_peers,
        "logs": logs
    }))
}

async fn post_node_start(
    State(st): State<Arc<DesktopState>>,
    Json(req): Json<Value>,
) -> impl IntoResponse {
    let mut role = req
        .get("role")
        .and_then(|r| r.as_str())
        .unwrap_or("all")
        .trim()
        .to_lowercase();
    let model = req
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or("")
        .to_string();
    let mut peers = req
        .get("peers")
        .and_then(|p| p.as_str())
        .unwrap_or("")
        .to_string();

    if role == "auto" {
        let discovered = discover_workers(50052).await;
        if !discovered.is_empty() {
            let eps: Vec<String> = discovered
                .iter()
                .filter_map(|d| {
                    d.get("endpoint")
                        .and_then(|e| e.as_str())
                        .map(|s| s.to_string())
                })
                .collect();
            peers = eps.join(",");
            role = "coordinator".to_string();
        } else {
            role = "all".to_string();
        }
    }

    let res = {
        let mut rt = st.runtime.lock().unwrap();
        spawn_role_process(
            &st.install_dir,
            &st.data_dir,
            &mut rt,
            &role,
            &model,
            &peers,
        )
    };

    match res {
        Ok(()) => Json(json!({ "status": "ok", "role": role, "model": model, "peers": peers })),
        Err(e) => Json(json!({ "status": "error", "message": e })),
    }
}

async fn post_node_stop(State(st): State<Arc<DesktopState>>) -> impl IntoResponse {
    let mut rt = st.runtime.lock().unwrap();
    stop_child_runtime(&mut rt);
    rt.role = "idle".to_string();
    push_log(
        &rt.logs,
        "[AeroMesh Studio] Node stopped by user.".to_string(),
    );
    Json(json!({ "status": "stopped", "role": "idle" }))
}

fn decode_chunked_body(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let Some(rel_crlf) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_line = String::from_utf8_lossy(&raw[pos..pos + rel_crlf]);
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let Ok(chunk_len) = usize::from_str_radix(size_hex, 16) else {
            break;
        };
        pos += rel_crlf + 2;
        if chunk_len == 0 {
            break;
        }
        let end = (pos + chunk_len).min(raw.len());
        out.extend_from_slice(&raw[pos..end]);
        pos = end;
        if pos + 2 <= raw.len() && &raw[pos..pos + 2] == b"\r\n" {
            pos += 2;
        }
    }
    out
}

enum BackendRequestError {
    Unreachable(String),
    Response(String),
}

async fn backend_http_json(
    method: &str,
    path: &str,
    api_key: &str,
    body: Option<&[u8]>,
    read_timeout: Duration,
) -> Result<(u16, Vec<u8>), BackendRequestError> {
    let mut stream = tokio::time::timeout(
        Duration::from_millis(1500),
        TcpStream::connect("127.0.0.1:8080"),
    )
    .await
    .map_err(|_| {
        BackendRequestError::Unreachable("Timed out connecting to the coordinator.".into())
    })?
    .map_err(|e| BackendRequestError::Unreachable(e.to_string()))?;

    let payload = body.unwrap_or(&[]);
    let req_head = format!(
        "{} {} HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        method,
        path,
        api_key,
        payload.len()
    );
    stream
        .write_all(req_head.as_bytes())
        .await
        .map_err(|e| BackendRequestError::Response(e.to_string()))?;
    if !payload.is_empty() {
        stream
            .write_all(payload)
            .await
            .map_err(|e| BackendRequestError::Response(e.to_string()))?;
    }

    let mut raw = Vec::new();
    tokio::time::timeout(read_timeout, stream.read_to_end(&mut raw))
        .await
        .map_err(|_| {
            BackendRequestError::Response("Timed out waiting for the coordinator response.".into())
        })?
        .map_err(|e| BackendRequestError::Response(e.to_string()))?;

    let Some(sep) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
        return Err(BackendRequestError::Response(
            "Malformed HTTP response from coordinator".into(),
        ));
    };
    let head_str = String::from_utf8_lossy(&raw[..sep]);
    let status = head_str
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(502);
    let is_chunked = head_str.lines().any(|l| {
        let lower = l.to_ascii_lowercase();
        lower.starts_with("transfer-encoding:") && lower.contains("chunked")
    });
    let raw_body = &raw[sep + 4..];
    let body_bytes = if is_chunked {
        decode_chunked_body(raw_body)
    } else {
        raw_body.to_vec()
    };
    Ok((status, body_bytes))
}

async fn serve_index(State(st): State<Arc<DesktopState>>, headers: HeaderMap) -> impl IntoResponse {
    let p = st.install_dir.join("static").join("index.html");
    let mut html = fs::read_to_string(p)
        .unwrap_or_else(|_| "<h1>AeroMesh UI missing static/index.html</h1>".to_string());
    let origin = resolve_request_ui_origin(&headers, st.port);
    let inject = format!(
        "<script>window.AEROMESH_API_BASE = '{}';window.AEROMESH_OPERATOR_TOKEN = '{}';</script><base href=\"{}/\">",
        origin, st.operator_token, origin
    );
    if let Some(pos) = html.find("<head>") {
        html.insert_str(pos + 6, &inject);
    }
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache, no-store, must-revalidate")
        .header("X-Frame-Options", "DENY")
        .header("Content-Security-Policy", "frame-ancestors 'none'")
        .body(Body::from(html))
        .unwrap()
}

async fn serve_static(
    State(st): State<Arc<DesktopState>>,
    AxumPath(rel): AxumPath<String>,
) -> impl IntoResponse {
    let static_root = st.install_dir.join("static");
    let Some(full) = aeromesh_core::resolve_confined_static_path(&static_root, &rel) else {
        return Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(Body::from("Not Found"))
            .unwrap();
    };
    let ext = full
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mime = match ext.as_str() {
        "css" => "text/css; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "svg" => "image/svg+xml",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "ttf" => "font/ttf",
        _ => "application/octet-stream",
    };
    match fs::read(&full) {
        Ok(bytes) => Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, mime)
            .header(header::CACHE_CONTROL, "no-cache")
            .body(Body::from(bytes))
            .unwrap(),
        Err(_) => Response::builder()
            .status(StatusCode::NOT_FOUND)
            .body(Body::from("Not Found"))
            .unwrap(),
    }
}

async fn get_models(State(st): State<Arc<DesktopState>>) -> impl IntoResponse {
    if let Ok((200, bytes)) = backend_http_json(
        "GET",
        "/v1/models",
        &st.api_key,
        None,
        Duration::from_secs(5),
    )
    .await
    {
        if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
            return Json(v);
        }
    }
    let (gguf_models, _) = list_discovered_models();
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let list: Vec<Value> = gguf_models
        .into_iter()
        .map(|name| {
            json!({
                "id": name,
                "object": "model",
                "created": now_secs,
                "owned_by": "local_disk",
                "is_active": false
            })
        })
        .collect();
    Json(json!({ "object": "list", "data": list }))
}

async fn get_cluster_status(State(st): State<Arc<DesktopState>>) -> impl IntoResponse {
    if let Ok((200, bytes)) = backend_http_json(
        "GET",
        "/api/cluster/status",
        &st.api_key,
        None,
        Duration::from_secs(5),
    )
    .await
    {
        if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
            return Json(v);
        }
    }
    let role = st
        .runtime
        .lock()
        .map(|r| r.role.clone())
        .unwrap_or_else(|_| "idle".to_string());
    Json(json!({
        "state": if role == "worker" { "worker_mode" } else { "offline" },
        "status": "offline",
        "connected": false,
        "role": role,
        "coordinator_endpoint": "http://127.0.0.1:8080"
    }))
}

async fn get_cluster_discover(State(st): State<Arc<DesktopState>>) -> impl IntoResponse {
    let peers = discover_workers(50052).await;
    let (sd_bin, sd_model) = find_sd_assets(&st.install_dir);
    Json(json!({
        "discovered_workers": peers,
        "count": peers.len(),
        "diffusion_engine_ready": sd_bin.is_some() && sd_model.is_some(),
        "diffusion_model": sd_model.and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
    }))
}

async fn post_chat_abort(State(st): State<Arc<DesktopState>>) -> impl IntoResponse {
    let _ = backend_http_json(
        "POST",
        "/api/chat/abort",
        &st.api_key,
        Some(b"{}"),
        Duration::from_secs(5),
    )
    .await;
    Json(json!({ "status": "aborted" }))
}

async fn post_model_switch(State(st): State<Arc<DesktopState>>, body: Bytes) -> impl IntoResponse {
    match backend_http_json(
        "POST",
        "/api/model/switch",
        &st.api_key,
        Some(&body),
        Duration::from_secs(180),
    )
    .await
    {
        Ok((code, resp)) => Response::builder()
            .status(StatusCode::from_u16(code).unwrap_or(StatusCode::OK))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(resp))
            .unwrap(),
        Err(error) => {
            let (code, message) = match error {
                BackendRequestError::Unreachable(message) => ("backend_unreachable", message),
                BackendRequestError::Response(message) => ("backend_response_error", message),
            };
            (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": code, "message": message })),
            )
                .into_response()
        }
    }
}

async fn post_chat_stream(State(st): State<Arc<DesktopState>>, body: Bytes) -> impl IntoResponse {
    let api_key = st.api_key.clone();
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);

    tokio::spawn(async move {
        let conn =
            tokio::time::timeout(Duration::from_secs(5), TcpStream::connect("127.0.0.1:8080"))
                .await;
        let mut stream = match conn {
            Ok(Ok(s)) => s,
            _ => {
                let msg = json!({"choices":[{"index":0,"delta":{"content":"Coordinator is warming up or stopped. Open Node Control in the top bar to start Coordinator or Local Mesh."}}]}).to_string();
                let _ = tx.send(Ok(Bytes::from(format!("data: {}\n\n", msg)))).await;
                let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
                return;
            }
        };

        let req_head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            api_key,
            body.len()
        );
        if stream.write_all(req_head.as_bytes()).await.is_err()
            || stream.write_all(&body).await.is_err()
        {
            return;
        }

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        if reader.read_line(&mut status_line).await.unwrap_or(0) == 0 {
            return;
        }
        let status_code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(502);

        let mut is_chunked = false;
        let mut line = String::new();
        loop {
            line.clear();
            if reader.read_line(&mut line).await.unwrap_or(0) == 0 || line == "\r\n" || line == "\n"
            {
                break;
            }
            let lower = line.to_ascii_lowercase();
            if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
                is_chunked = true;
            }
        }

        if status_code != 200 {
            let mut err_buf = Vec::new();
            let _ = reader.read_to_end(&mut err_buf).await;
            let err_bytes = if is_chunked {
                decode_chunked_body(&err_buf)
            } else {
                err_buf
            };
            let err_text = String::from_utf8_lossy(&err_bytes).trim().to_string();
            let msg = json!({"choices":[{"index":0,"delta":{"content": format!("Coordinator returned HTTP {}: {}", status_code, err_text)}}]}).to_string();
            let _ = tx.send(Ok(Bytes::from(format!("data: {}\n\n", msg)))).await;
            let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
            return;
        }

        if is_chunked {
            let mut pending = String::new();
            loop {
                let mut size_line = String::new();
                if reader.read_line(&mut size_line).await.unwrap_or(0) == 0 {
                    break;
                }
                let size_hex = size_line.split(';').next().unwrap_or("").trim();
                let Ok(chunk_len) = usize::from_str_radix(size_hex, 16) else {
                    break;
                };
                if chunk_len == 0 {
                    break;
                }
                let mut chunk = vec![0u8; chunk_len];
                if reader.read_exact(&mut chunk).await.is_err() {
                    break;
                }
                let mut crlf = [0u8; 2];
                let _ = reader.read_exact(&mut crlf).await;

                pending.push_str(&String::from_utf8_lossy(&chunk));
                while let Some(idx) = pending.find('\n') {
                    let row = pending[..idx].trim().to_string();
                    pending.drain(..=idx);
                    if row.starts_with("data:")
                        && tx
                            .send(Ok(Bytes::from(format!("{}\n\n", row))))
                            .await
                            .is_err()
                    {
                        return;
                    }
                }
            }
        } else {
            loop {
                line.clear();
                match reader.read_line(&mut line).await {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let trimmed = line.trim();
                        if trimmed.starts_with("data:")
                            && tx
                                .send(Ok(Bytes::from(format!("{}\n\n", trimmed))))
                                .await
                                .is_err()
                        {
                            break;
                        }
                    }
                }
            }
        }
    });

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap()
}

fn find_sd_assets(install_dir: &Path) -> (Option<PathBuf>, Option<PathBuf>) {
    let sd_candidates = [
        install_dir.join("bin").join("diffusion").join("sd-cli.exe"),
        install_dir.join("bin").join("sd-cli.exe"),
        install_dir.join("bin").join("sd.exe"),
    ];
    let sd_bin = sd_candidates.into_iter().find(|p| p.is_file());
    let mut safetensors: Vec<PathBuf> = Vec::new();
    for dir in aeromesh_core::model_search_dirs() {
        if let Ok(entries) = fs::read_dir(&dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.is_file() && p.extension().and_then(|x| x.to_str()) == Some("safetensors") {
                    safetensors.push(p);
                }
            }
        }
    }
    safetensors.sort();
    let sd_model = safetensors
        .iter()
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_lowercase()
                .contains("dreamshaper")
        })
        .cloned()
        .or_else(|| safetensors.into_iter().next());
    (sd_bin, sd_model)
}

async fn post_image_stream(
    State(st): State<Arc<DesktopState>>,
    Json(req): Json<Value>,
) -> impl IntoResponse {
    let prompt = req
        .get("prompt")
        .and_then(|p| p.as_str())
        .unwrap_or("cyberpunk city")
        .to_string();
    let steps = req
        .get("steps")
        .and_then(|v| v.as_u64())
        .unwrap_or(12)
        .clamp(1, 50) as usize;
    let width = ((req
        .get("width")
        .and_then(|v| v.as_u64())
        .unwrap_or(512)
        .clamp(256, 1024)
        / 64)
        * 64) as usize;
    let height = ((req
        .get("height")
        .and_then(|v| v.as_u64())
        .unwrap_or(512)
        .clamp(256, 1024)
        / 64)
        * 64) as usize;

    let install_dir = st.install_dir.clone();
    let api_key = st.api_key.clone();
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);

    tokio::spawn(async move {
        let t0 = Instant::now();
        let mut mesh_active = false;
        let mut transport = "Local GPU/CPU Stable Diffusion (sd-cli)".to_string();

        if let Ok((200, bytes)) = backend_http_json(
            "GET",
            "/api/cluster/status",
            &api_key,
            None,
            Duration::from_secs(3),
        )
        .await
        {
            if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                mesh_active = v
                    .get("connected")
                    .and_then(|c| c.as_bool())
                    .unwrap_or(false);
                if let Some(t) = v.get("transport").and_then(|t| t.as_str()) {
                    transport = format!("Local sd-cli + LLM Prompt Conditioning ({})", t);
                }
            }
        }

        let mut enhanced_prompt = prompt.clone();
        if mesh_active {
            let cond_body = json!({
                "messages": [{"role": "user", "content": format!("Write a 12-word vivid visual lighting and lens description for: {}", prompt)}],
                "max_tokens": 24,
                "temperature": 0.6,
                "stream": false
            })
            .to_string();
            if let Ok((200, resp_bytes)) = backend_http_json(
                "POST",
                "/v1/chat/completions",
                &api_key,
                Some(cond_body.as_bytes()),
                Duration::from_secs(20),
            )
            .await
            {
                if let Ok(v) = serde_json::from_slice::<Value>(&resp_bytes) {
                    if let Some(ext) = v
                        .pointer("/choices/0/message/content")
                        .and_then(|c| c.as_str())
                    {
                        let clean = ext.trim();
                        if !clean.is_empty() {
                            enhanced_prompt = format!("{}, {}", prompt, clean);
                        }
                    }
                }
            }
        }

        let (sd_bin, sd_model) = find_sd_assets(&install_dir);
        let model_label = sd_model
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "Not Installed".to_string());

        let cache_dir = aeromesh_core::cache_dir();
        let _ = fs::create_dir_all(&cache_dir);
        let out_png = cache_dir.join(format!(
            ".aeromesh_sd_{}_{}.png",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis()
        ));

        let Some((bin, model)) = sd_bin.zip(sd_model) else {
            let final_evt = json!({
                "type": "dit_complete",
                "prompt": prompt,
                "conditioning": enhanced_prompt,
                "mesh_active": mesh_active,
                "model_name": model_label,
                "steps": steps,
                "width": width,
                "height": height,
                "accum_wire_mb": 0.0,
                "weights_on_wire_mb": 0.0,
                "elapsed_s": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
                "b64_png": Value::Null,
                "sd_error": "Stable Diffusion engine (sd-cli.exe) or a .safetensors checkpoint is not installed. Select the Stable Diffusion component in the AeroMESH installer or place a checkpoint in %LOCALAPPDATA%\\AeroMesh\\models.",
                "transport": "Local sd-cli (Not Installed)"
            });
            let _ = tx
                .send(Ok(Bytes::from(format!("data: {}\n\n", final_evt))))
                .await;
            let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
            return;
        };

        let start_evt = json!({
            "type": "dit_step",
            "step": 1,
            "total_steps": steps,
            "mesh_active": mesh_active,
            "stage1_blocks": "Local UNet + CLIP Conditioning",
            "stage2_blocks": format!("Local FP16 VAE ({})", model_label),
            "step_wire_mb": 0.0,
            "accum_wire_mb": 0.0,
            "elapsed_s": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
            "transport": transport,
            "conditioning": enhanced_prompt,
            "model_name": model_label
        });
        let _ = tx
            .send(Ok(Bytes::from(format!("data: {}\n\n", start_evt))))
            .await;

        let p_clone = enhanced_prompt.clone();
        let out_clone = out_png.clone();
        let steps_str = steps.to_string();
        let width_str = width.to_string();
        let height_str = height.to_string();

        let sd_res = tokio::task::spawn_blocking(move || {
            let mut cmd = Command::new(&bin);
            cmd.creation_flags(CREATE_NO_WINDOW);
            cmd.current_dir(bin.parent().unwrap_or_else(|| Path::new(".")))
                .args([
                    "-m",
                    &model.to_string_lossy(),
                    "--type",
                    "f16",
                    "-p",
                    &p_clone,
                    "-n",
                    "blurry, out of focus, low quality, deformed, watermark, text",
                    "--cfg-scale",
                    "7.0",
                    "--sampling-method",
                    "euler_a",
                    "--steps",
                    &steps_str,
                    "-W",
                    &width_str,
                    "-H",
                    &height_str,
                    "-o",
                    &out_clone.to_string_lossy(),
                ]);
            cmd.output()
        })
        .await;

        let mut b64_png = None;
        let mut sd_error = None;
        match sd_res {
            Ok(Ok(out)) => {
                if out_png.exists() {
                    if let Ok(bytes) = fs::read(&out_png) {
                        b64_png = Some(base64_encode(&bytes));
                    }
                    let _ = fs::remove_file(&out_png);
                } else {
                    let msg = format!(
                        "{}{}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    );
                    let tail: String = msg
                        .chars()
                        .rev()
                        .take(240)
                        .collect::<String>()
                        .chars()
                        .rev()
                        .collect();
                    sd_error = Some(tail.trim().to_string());
                }
            }
            Ok(Err(e)) => sd_error = Some(format!("Failed to launch sd-cli.exe: {}", e)),
            Err(e) => sd_error = Some(format!("Diffusion task failed: {}", e)),
        }

        let mut hasher = Sha256::new();
        hasher.update(enhanced_prompt.as_bytes());
        let seed_hex = hex::encode(hasher.finalize())[..12].to_string();

        let final_evt = json!({
            "type": "dit_complete",
            "prompt": prompt,
            "conditioning": enhanced_prompt,
            "mesh_active": mesh_active,
            "model_name": model_label,
            "steps": steps,
            "width": width,
            "height": height,
            "accum_wire_mb": 0.0,
            "weights_on_wire_mb": 0.0,
            "elapsed_s": (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
            "seed": seed_hex,
            "b64_png": b64_png,
            "sd_error": sd_error,
            "transport": transport
        });
        let _ = tx
            .send(Ok(Bytes::from(format!("data: {}\n\n", final_evt))))
            .await;
        let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n"))).await;
    });

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap()
}

fn spawn_desktop_window(data_dir: &Path, url: &str) -> Option<Child> {
    let profile_dir = data_dir.join("app_profile");
    let _ = fs::create_dir_all(&profile_dir);

    let mut browser_paths: Vec<PathBuf> = vec![
        PathBuf::from(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        PathBuf::from(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        PathBuf::from(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        PathBuf::from(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    ];
    if let Ok(local_app) = env::var("LOCALAPPDATA") {
        let base = PathBuf::from(local_app);
        browser_paths.push(base.join(r"Microsoft\Edge\Application\msedge.exe"));
        browser_paths.push(base.join(r"Google\Chrome\Application\chrome.exe"));
    }

    for browser in browser_paths {
        if browser.is_file() {
            if let Ok(child) = Command::new(&browser)
                .creation_flags(CREATE_NO_WINDOW)
                .args([
                    &format!("--user-data-dir={}", profile_dir.display()),
                    "--no-first-run",
                    "--no-default-browser-check",
                    &format!("--app={}", url),
                    "--window-size=1460,940",
                ])
                .spawn()
            {
                return Some(child);
            }
        }
    }
    let _ = Command::new("cmd")
        .creation_flags(CREATE_NO_WINDOW)
        .args(["/C", "start", "", url])
        .spawn();
    None
}

fn run_checkout_gateway(install_dir: &Path, data_dir: &Path) -> anyhow::Result<bool> {
    let python = install_dir.join(".venv").join("Scripts").join("python.exe");
    let launcher = install_dir.join("scripts").join("launch-desktop.py");
    if !install_dir.join("Cargo.toml").is_file() || !python.is_file() || !launcher.is_file() {
        return Ok(false);
    }

    let log_dir = data_dir.join("logs");
    fs::create_dir_all(&log_dir)?;
    let log = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_dir.join("desktop-gateway.log"))?;
    let status = Command::new(python)
        .arg(launcher)
        .current_dir(install_dir)
        .env("AEROMESH_DATA_DIR", data_dir)
        .creation_flags(CREATE_NO_WINDOW)
        .stdout(log.try_clone()?)
        .stderr(log)
        .status()?;

    anyhow::ensure!(
        status.success(),
        "Source desktop gateway exited with {status}"
    );
    Ok(true)
}

const OPERATOR_TOKEN_HEADER: &str = "x-aeromesh-operator-token";

fn parse_host_header(raw: &str) -> Option<(String, Option<u16>)> {
    let v = raw.trim();
    if v.is_empty()
        || v.chars()
            .any(|c| c.is_whitespace() || matches!(c, '@' | '/' | '\\' | '?' | '#'))
    {
        return None;
    }
    if let Some(rest) = v.strip_prefix('[') {
        let end = rest.find(']')?;
        let host = &rest[..end];
        if host.is_empty() {
            return None;
        }
        let tail = &rest[end + 1..];
        if tail.is_empty() {
            return Some((host.to_ascii_lowercase(), None));
        }
        let port_str = tail.strip_prefix(':')?;
        let port: u16 = port_str.parse().ok()?;
        if port == 0 {
            return None;
        }
        return Some((host.to_ascii_lowercase(), Some(port)));
    }
    if v.matches(':').count() > 1 {
        return Some((v.to_ascii_lowercase(), None));
    }
    if let Some((host, port_str)) = v.rsplit_once(':') {
        if host.is_empty() {
            return None;
        }
        let port: u16 = port_str.parse().ok()?;
        if port == 0 {
            return None;
        }
        return Some((host.to_ascii_lowercase(), Some(port)));
    }
    Some((v.to_ascii_lowercase(), None))
}

fn normalize_origin(raw: &str, allow_path: bool) -> Option<String> {
    let v = raw.trim();
    if v.is_empty() || v.eq_ignore_ascii_case("null") || v.chars().any(char::is_whitespace) {
        return None;
    }
    let (scheme, after_scheme) = if let Some(r) = v.strip_prefix("http://") {
        ("http", r)
    } else if let Some(r) = v.strip_prefix("https://") {
        ("https", r)
    } else if v.len() >= 7 && v[..7].eq_ignore_ascii_case("http://") {
        ("http", &v[7..])
    } else if v.len() >= 8 && v[..8].eq_ignore_ascii_case("https://") {
        ("https", &v[8..])
    } else {
        return None;
    };

    let split_idx = after_scheme
        .find(|c| matches!(c, '/' | '?' | '#'))
        .unwrap_or(after_scheme.len());
    let authority = &after_scheme[..split_idx];
    let suffix = &after_scheme[split_idx..];
    if !allow_path && (!suffix.is_empty() && suffix != "/") {
        return None;
    }
    parse_host_header(authority)?;
    Some(format!("{}://{}", scheme, authority.to_ascii_lowercase()))
}

fn allowed_browser_origins(port: u16) -> Vec<String> {
    let mut origins = vec![
        format!("http://127.0.0.1:{}", port),
        format!("http://localhost:{}", port),
        format!("http://[::1]:{}", port),
    ];
    if port == 80 {
        origins.push("http://127.0.0.1".to_string());
        origins.push("http://localhost".to_string());
        origins.push("http://[::1]".to_string());
    }
    if let Ok(custom) = env::var("AEROMESH_ALLOWED_ORIGIN") {
        for origin in custom.split(',') {
            if let Some(norm) = normalize_origin(origin, false) {
                if !origins.contains(&norm) {
                    origins.push(norm);
                }
            }
        }
    }
    origins
}

fn is_trusted_host(raw_host: &str, bound_port: u16) -> bool {
    let Some((hostname, port)) = parse_host_header(raw_host) else {
        return false;
    };
    if let Some(p) = port {
        if p != bound_port {
            return false;
        }
    }
    if matches!(hostname.as_str(), "127.0.0.1" | "localhost" | "::1") {
        return true;
    }
    for origin in allowed_browser_origins(bound_port) {
        if let Some((_, rest)) = origin.split_once("://") {
            if let Some((allowed_host, _)) = parse_host_header(rest) {
                if allowed_host == hostname {
                    return true;
                }
            }
        }
    }
    if let Ok(extra_hosts) = env::var("AEROMESH_ALLOWED_HOSTS") {
        for h in extra_hosts.split(',') {
            let clean = h.trim().trim_start_matches('[').trim_end_matches(']');
            if !clean.is_empty() && clean.eq_ignore_ascii_case(&hostname) {
                return true;
            }
        }
    }
    false
}

fn resolve_request_ui_origin(headers: &HeaderMap, bound_port: u16) -> String {
    if let Some(host_val) = headers.get(header::HOST).and_then(|v| v.to_str().ok()) {
        if is_trusted_host(host_val, bound_port) {
            if let Some((h, p)) = parse_host_header(host_val) {
                let port = p.unwrap_or(bound_port);
                let host_fmt = if h.contains(':') {
                    format!("[{}]", h)
                } else {
                    h
                };
                return format!("http://{}:{}", host_fmt, port);
            }
        }
    }
    format!("http://127.0.0.1:{}", bound_port)
}

fn json_error_response(status: StatusCode, code: &str, err_type: &str, message: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message,
                "type": err_type,
                "param": Value::Null,
                "code": code
            }
        })),
    )
        .into_response()
}

fn is_state_changing_method(method: &Method) -> bool {
    matches!(
        *method,
        Method::POST | Method::PUT | Method::PATCH | Method::DELETE
    )
}

fn is_management_or_state_changing(method: &Method, path: &str) -> bool {
    is_state_changing_method(method)
        || path.starts_with("/api/node/")
        || path.starts_with("/api/models/")
        || path.starts_with("/api/cluster/pair/")
        || path == "/api/cluster/discover"
}

fn is_openai_api_path(path: &str) -> bool {
    path.starts_with("/v1/") && path != "/v1/models/load"
}

async fn host_guard_middleware(
    State(st): State<Arc<DesktopState>>,
    req: Request,
    next: Next,
) -> Response {
    let mut host_iter = req.headers().get_all(header::HOST).iter();
    let first = host_iter.next();
    let has_duplicate = host_iter.next().is_some();
    let host_ok = !has_duplicate
        && first
            .and_then(|v| v.to_str().ok())
            .map(|h| is_trusted_host(h, st.port))
            .unwrap_or(false);
    if !host_ok {
        return json_error_response(
            StatusCode::FORBIDDEN,
            "untrusted_host",
            "authorization_error",
            "Untrusted Host header",
        );
    }
    next.run(req).await
}

async fn operator_guard_middleware(
    State(st): State<Arc<DesktopState>>,
    req: Request,
    next: Next,
) -> Response {
    if req.method() == Method::OPTIONS {
        return next.run(req).await;
    }

    let path = req.uri().path().to_string();
    let headers = req.headers();
    let allowed_origins = allowed_browser_origins(st.port);

    let origin_hdr = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok());
    if let Some(raw_origin) = origin_hdr {
        let trusted = normalize_origin(raw_origin, false)
            .map(|o| allowed_origins.contains(&o))
            .unwrap_or(false);
        if !trusted {
            return json_error_response(
                StatusCode::FORBIDDEN,
                "untrusted_origin",
                "authorization_error",
                "Untrusted browser Origin",
            );
        }
    }

    let sec_fetch_site = headers
        .get("sec-fetch-site")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let sec_fetch_mode = headers
        .get("sec-fetch-mode")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let sec_fetch_dest = headers
        .get("sec-fetch-dest")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();

    let is_top_level_doc_nav = *req.method() == Method::GET
        && path == "/"
        && sec_fetch_mode == "navigate"
        && sec_fetch_dest == "document"
        && origin_hdr.is_none();

    if sec_fetch_site == "cross-site" && !is_top_level_doc_nav {
        return json_error_response(
            StatusCode::FORBIDDEN,
            "untrusted_origin",
            "authorization_error",
            "Cross-site browser request rejected",
        );
    }
    if sec_fetch_site == "same-site"
        && is_state_changing_method(req.method())
        && origin_hdr.is_none()
    {
        return json_error_response(
            StatusCode::FORBIDDEN,
            "untrusted_origin",
            "authorization_error",
            "Cross-origin same-site state-changing request rejected",
        );
    }

    if origin_hdr.is_none() && (path.starts_with("/api/") || path.starts_with("/v1/")) {
        if let Some(raw_ref) = headers.get(header::REFERER).and_then(|v| v.to_str().ok()) {
            let trusted_ref = normalize_origin(raw_ref, true)
                .map(|o| allowed_origins.contains(&o))
                .unwrap_or(false);
            if !trusted_ref {
                return json_error_response(
                    StatusCode::FORBIDDEN,
                    "untrusted_origin",
                    "authorization_error",
                    "Untrusted Referer origin",
                );
            }
        }
    }

    if is_management_or_state_changing(req.method(), &path) {
        if let Some(op_val) = headers
            .get(OPERATOR_TOKEN_HEADER)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
        {
            if !op_val.is_empty()
                && aeromesh_engine::constant_time_eq_str(op_val, &st.operator_token)
            {
                return next.run(req).await;
            }
            return json_error_response(
                StatusCode::UNAUTHORIZED,
                "invalid_operator_token",
                "authentication_error",
                "Invalid operator session token",
            );
        }

        let has_browser_context = origin_hdr.is_some()
            || headers.contains_key(header::REFERER)
            || headers.contains_key("sec-fetch-site")
            || headers.contains_key("sec-fetch-mode")
            || headers.contains_key("sec-fetch-dest");
        if has_browser_context {
            return json_error_response(
                StatusCode::UNAUTHORIZED,
                "missing_operator_token",
                "authentication_error",
                "Browser management and state-changing routes require X-AeroMesh-Operator-Token.",
            );
        }

        if let Some(auth_val) = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
        {
            if let Some(bearer) = auth_val.strip_prefix("Bearer ").map(str::trim) {
                if !st.api_key.trim().is_empty()
                    && is_openai_api_path(&path)
                    && aeromesh_engine::constant_time_eq_str(bearer, st.api_key.trim())
                {
                    return next.run(req).await;
                }
            }
        }

        return json_error_response(
            StatusCode::UNAUTHORIZED,
            "missing_operator_token",
            "authentication_error",
            "Operator session token or valid API Bearer token required for management routes.",
        );
    }

    next.run(req).await
}

fn build_local_cors_layer(port: u16) -> CorsLayer {
    let mut allowed_origins = Vec::new();
    for origin in allowed_browser_origins(port) {
        if let Ok(val) = origin.parse::<HeaderValue>() {
            allowed_origins.push(val);
        }
    }
    CorsLayer::new()
        .allow_origin(allowed_origins)
        .allow_methods([
            Method::GET,
            Method::POST,
            Method::PUT,
            Method::PATCH,
            Method::DELETE,
            Method::OPTIONS,
        ])
        .allow_headers(Any)
}

struct DesktopWorkerCoordinator {
    install_dir: PathBuf,
    data_dir: PathBuf,
    runtime: Arc<Mutex<RuntimeProcess>>,
}

impl pairing::ManagedWorkerCoordinator for DesktopWorkerCoordinator {
    fn coordinate_rotation<'a>(
        &'a self,
        new_secret: &'a str,
        new_epoch: u64,
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = Vec<pairing::ManagedWorkerRotationOutcome>>
                + Send
                + 'a,
        >,
    > {
        Box::pin(async move {
            let snapshot = {
                let mut rt = self.runtime.lock().unwrap();
                let running = match rt.child.as_mut() {
                    Some(ch) => matches!(ch.try_wait(), Ok(None)),
                    None => false,
                };
                if !running {
                    rt.child = None;
                    rt.role = "idle".to_string();
                    rt.control_url = None;
                    rt.supervisor_token = None;
                    return Vec::new();
                }
                (
                    rt.worker_id.clone(),
                    rt.role.clone(),
                    rt.model_arg.clone(),
                    rt.peers.clone(),
                    rt.control_url.clone(),
                    rt.supervisor_token.clone(),
                )
            };

            let (worker_id, role, model_arg, peers, control_url, sup_token) = snapshot;
            if let (Some(url), Some(tok)) = (control_url, sup_token) {
                match pairing::dispatch_supervisor_rotation(&url, &tok, new_secret, 2500).await {
                    Ok((_epoch, revoked_sessions)) => {
                        let mut rt = self.runtime.lock().unwrap();
                        rt.key_epoch = new_epoch;
                        return vec![pairing::ManagedWorkerRotationOutcome {
                            worker_id,
                            role,
                            method: "live_reload".to_string(),
                            revoked_sessions,
                            verified: true,
                            error: None,
                        }];
                    }
                    Err(e) => {
                        let rt = self.runtime.lock().unwrap();
                        push_log(
                            &rt.logs,
                            format!(
                                "[AeroMesh Studio] Live rotation failed for managed process ({}); restarting with rotated key.",
                                e
                            ),
                        );
                    }
                }
            }

            // Fail-closed fallback: terminate child (Job Object + taskkill) and respawn with fresh key.
            let mut rt = self.runtime.lock().unwrap();
            if !stop_child_runtime(&mut rt) {
                return vec![pairing::ManagedWorkerRotationOutcome {
                    worker_id,
                    role,
                    method: "failed_revocation".to_string(),
                    revoked_sessions: 0,
                    verified: false,
                    error: Some(
                        "Failed to terminate managed worker holding stale secret".to_string(),
                    ),
                }];
            }

            if model_arg.is_empty() {
                rt.key_epoch = new_epoch;
                return vec![pairing::ManagedWorkerRotationOutcome {
                    worker_id,
                    role,
                    method: "terminated".to_string(),
                    revoked_sessions: 0,
                    verified: true,
                    error: None,
                }];
            }

            match spawn_role_process(
                &self.install_dir,
                &self.data_dir,
                &mut rt,
                &role,
                &model_arg,
                &peers,
            ) {
                Ok(()) => {
                    rt.key_epoch = new_epoch;
                    vec![pairing::ManagedWorkerRotationOutcome {
                        worker_id,
                        role,
                        method: "respawned".to_string(),
                        revoked_sessions: 0,
                        verified: true,
                        error: None,
                    }]
                }
                Err(e) => vec![pairing::ManagedWorkerRotationOutcome {
                    worker_id,
                    role,
                    method: "failed_revocation".to_string(),
                    revoked_sessions: 0,
                    verified: false,
                    error: Some(format!("Terminated old worker, but respawn failed: {}", e)),
                }],
            }
        })
    }
}

fn build_desktop_router(state: Arc<DesktopState>) -> Router {
    let cors = build_local_cors_layer(state.port);

    let hub_state = model_hub::ModelHubState::default();
    let model_hub_router = Router::new()
        .route("/api/models/library", get(model_hub::get_models_library))
        .route("/api/models/paths", post(model_hub::post_model_paths))
        .route(
            "/api/models/import-path",
            post(model_hub::post_import_model_path),
        )
        .route("/api/models/browse", post(model_hub::post_browse_path))
        .route(
            "/api/models/upload",
            post(model_hub::post_upload_model).layer(DefaultBodyLimit::disable()),
        )
        .route("/api/models/delete", post(model_hub::post_delete_model))
        .route("/api/models/hf/search", get(model_hub::get_hf_search))
        .route("/api/models/hf/files", get(model_hub::get_hf_files))
        .route("/api/models/download", post(model_hub::post_start_download))
        .route("/api/models/downloads", get(model_hub::get_downloads))
        .route(
            "/api/models/download/cancel",
            post(model_hub::post_cancel_download),
        )
        .with_state(hub_state);

    let pair_state = pairing::PairingState {
        coordinator: Some(Arc::new(DesktopWorkerCoordinator {
            install_dir: state.install_dir.clone(),
            data_dir: state.data_dir.clone(),
            runtime: state.runtime.clone(),
        })),
        ..Default::default()
    };
    let pairing_router = Router::new()
        .route("/api/cluster/pair/status", get(pairing::get_pair_status))
        .route("/api/cluster/pair/start", post(pairing::post_pair_start))
        .route("/api/cluster/pair/stop", post(pairing::post_pair_stop))
        .route("/api/cluster/pair/join", post(pairing::post_pair_join))
        .route(
            "/api/cluster/pair/discover",
            get(pairing::get_pair_discover),
        )
        .route(
            "/api/cluster/pair/rotate",
            post(pairing::post_pair_rotate_secret),
        )
        .route("/api/cluster/pair/remove", post(pairing::post_pair_remove))
        .with_state(pair_state);

    Router::new()
        .route("/", get(serve_index))
        .route("/static/*path", get(serve_static))
        .route("/health", get(|| async { Json(json!({"gateway": "ok"})) }))
        .route("/v1/models", get(get_models))
        .route("/api/cluster/status", get(get_cluster_status))
        .route("/api/cluster/discover", get(get_cluster_discover))
        .route("/api/node/state", get(get_node_state))
        .route("/api/node/start", post(post_node_start))
        .route("/api/node/stop", post(post_node_stop))
        .route("/api/chat/abort", post(post_chat_abort))
        .route("/api/model/switch", post(post_model_switch))
        .route("/v1/models/load", post(post_model_switch))
        .route("/api/chat/stream", post(post_chat_stream))
        .route("/v1/chat/completions", post(post_chat_stream))
        .route("/api/chat", post(post_chat_stream))
        .route("/api/image/stream", post(post_image_stream))
        .route("/v1/images/generations", post(post_image_stream))
        .with_state(state.clone())
        .merge(model_hub_router)
        .merge(pairing_router)
        .layer(middleware::from_fn_with_state(
            state.clone(),
            operator_guard_middleware,
        ))
        .layer(cors)
        .layer(middleware::from_fn_with_state(state, host_guard_middleware))
}

async fn wait_for_desktop_shutdown(shutdown_rx: oneshot::Receiver<()>) {
    tokio::select! {
        res = shutdown_rx => {
            if res.is_err() {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
        _ = tokio::signal::ctrl_c() => {}
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let install_dir = aeromesh_core::install_dir();
    let data_dir = aeromesh_core::data_dir();
    let _ = aeromesh_core::ensure_data_dirs();

    // Prepend installed runtime DLL directories cleanly (no hardcoded dev toolchains)
    let bin_path = install_dir.join("bin");
    let diff_path = bin_path.join("diffusion");
    let current_path = env::var("PATH").unwrap_or_default();
    env::set_var(
        "PATH",
        format!(
            "{};{};{};{}",
            install_dir.display(),
            bin_path.display(),
            diff_path.display(),
            current_path
        ),
    );

    if run_checkout_gateway(&install_dir, &data_dir)? {
        return Ok(());
    }
    let (api_key, _) = ensure_env_secrets();
    let operator_token = generate_csprng_hex(32);

    println!("========================================================================");
    println!("   AEROMESH UNIFIED DESKTOP STUDIO (COORDINATOR + WORKER + UI)          ");
    println!("========================================================================");

    let (initial_models, _) = list_discovered_models();
    let default_model = initial_models
        .into_iter()
        .next()
        .unwrap_or_else(|| "test.gguf".to_string());

    let runtime = Arc::new(Mutex::new(RuntimeProcess {
        role: "idle".to_string(),
        model: default_model.clone(),
        model_arg: default_model,
        peers: String::new(),
        child: None,
        job: None,
        worker_id: "desktop-local-0".to_string(),
        control_url: None,
        supervisor_token: None,
        key_epoch: 1,
        logs: Arc::new(Mutex::new(vec![
            "[AeroMesh Studio] Ready. Select your node role (Coordinator, Worker, or Local Mesh) in the window.".to_string(),
        ])),
    }));

    // Find available loopback bind port (7860..=7875)
    let mut bound_listener = None;
    let mut bound_port = 7860;
    for test_port in 7860..=7875 {
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)), test_port);
        if let Ok(listener) = tokio::net::TcpListener::bind(addr).await {
            bound_listener = Some(listener);
            bound_port = test_port;
            break;
        }
    }

    let state = Arc::new(DesktopState {
        install_dir: install_dir.clone(),
        data_dir: data_dir.clone(),
        api_key: api_key.clone(),
        operator_token,
        port: bound_port,
        runtime: runtime.clone(),
    });

    let app = build_desktop_router(state);

    let target_url = format!("http://127.0.0.1:{}", bound_port);
    if let Some(listener) = bound_listener {
        println!("[AeroMesh Studio] Running unified server on {}", target_url);
        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();

        if let Some(mut window_child) = spawn_desktop_window(&data_dir, &target_url) {
            let spawned_at = Instant::now();
            // Monitor desktop window exit so closing the window cleanly shuts down the
            // HTTP server and terminates aeromesh.exe (freeing GPU VRAM instead of orphaning it).
            // Ignore near-instant exits (< 3s), which occur when Edge/Chrome hands the --app
            // window off to an existing browser process and exits the launcher stub.
            std::thread::spawn(move || {
                let _ = window_child.wait();
                if spawned_at.elapsed() >= Duration::from_secs(3) {
                    let _ = shutdown_tx.send(());
                }
            });
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(wait_for_desktop_shutdown(shutdown_rx))
                .await;
        } else {
            // Fallback to OS default browser: keep server alive until Ctrl-C / termination signal.
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = tokio::signal::ctrl_c().await;
                })
                .await;
        }
    } else {
        let _ = spawn_desktop_window(&data_dir, &target_url);
    }

    if let Ok(mut rt) = runtime.lock() {
        stop_child_runtime(&mut rt);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tower::ServiceExt;

    fn make_test_state(temp_root: &Path) -> Arc<DesktopState> {
        let static_dir = temp_root.join("static");
        fs::create_dir_all(&static_dir).unwrap();
        fs::write(
            static_dir.join("index.html"),
            "<!doctype html><html><head></head><body>AeroMesh Test UI</body></html>",
        )
        .unwrap();
        let runtime = Arc::new(Mutex::new(RuntimeProcess {
            role: "idle".to_string(),
            model: "test.gguf".to_string(),
            model_arg: "test.gguf".to_string(),
            peers: String::new(),
            child: None,
            job: None,
            worker_id: "desktop-local-0".to_string(),
            control_url: None,
            supervisor_token: None,
            key_epoch: 1,
            logs: Arc::new(Mutex::new(Vec::new())),
        }));
        Arc::new(DesktopState {
            install_dir: temp_root.to_path_buf(),
            data_dir: temp_root.to_path_buf(),
            api_key: "sk-desktop-test-api-key".to_string(),
            operator_token: "op-desktop-test-token-9876".to_string(),
            port: 7860,
            runtime,
        })
    }

    fn extract_operator_token(html: &str) -> String {
        let marker = "window.AEROMESH_OPERATOR_TOKEN = '";
        let start = html.find(marker).expect("operator token script missing") + marker.len();
        let end = html[start..].find('\'').expect("closing quote missing") + start;
        html[start..end].to_string()
    }

    #[tokio::test]
    async fn test_desktop_root_bootstraps_operator_token_and_framing_headers() {
        let tmp =
            std::env::temp_dir().join(format!("aeromesh_desktop_root_{}", std::process::id()));
        let state = make_test_state(&tmp);
        let app = build_desktop_router(state);

        let req = Request::builder()
            .method(Method::GET)
            .uri("/")
            .header(header::HOST, "127.0.0.1:7860")
            .body(Body::empty())
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get("x-frame-options")
                .and_then(|v| v.to_str().ok()),
            Some("DENY")
        );
        assert!(resp
            .headers()
            .get("content-security-policy")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .contains("frame-ancestors 'none'"));
        assert!(resp
            .headers()
            .get(header::CACHE_CONTROL)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .contains("no-store"));

        let body = axum::body::to_bytes(resp.into_body(), 64 * 1024)
            .await
            .unwrap();
        let html = String::from_utf8(body.to_vec()).unwrap();
        assert!(html.contains("window.AEROMESH_API_BASE = 'http://127.0.0.1:7860';"));
        assert_eq!(extract_operator_token(&html), "op-desktop-test-token-9876");

        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn test_desktop_rejects_untrusted_origins_hosts_and_tokenless_mutations() {
        let tmp =
            std::env::temp_dir().join(format!("aeromesh_desktop_csrf_{}", std::process::id()));
        let state = make_test_state(&tmp);
        let token = state.operator_token.clone();

        let cross_origin_cases = [
            ("Origin", "https://evil.com"),
            ("Origin", "http://127.0.0.1:9999"),
            ("Origin", "null"),
            ("Sec-Fetch-Site", "cross-site"),
            ("Referer", "https://evil.com/csrf.html"),
        ];
        for (hdr_name, hdr_val) in cross_origin_cases {
            for path in [
                "/api/node/stop",
                "/api/node/start",
                "/api/cluster/pair/start",
                "/api/model/switch",
                "/v1/chat/completions",
            ] {
                let req = Request::builder()
                    .method(Method::POST)
                    .uri(path)
                    .header(header::HOST, "127.0.0.1:7860")
                    .header(hdr_name, hdr_val)
                    .header("x-aeromesh-operator-token", token.as_str())
                    .body(Body::empty())
                    .unwrap();
                let resp = build_desktop_router(state.clone())
                    .oneshot(req)
                    .await
                    .unwrap();
                assert_eq!(
                    resp.status(),
                    StatusCode::FORBIDDEN,
                    "Expected 403 for {}: {} on {}",
                    hdr_name,
                    hdr_val,
                    path
                );
            }
        }

        // Untrusted Host (DNS rebinding) rejected even with valid token.
        let rebind_req = Request::builder()
            .method(Method::POST)
            .uri("/api/node/stop")
            .header(header::HOST, "evil.com:7860")
            .header("x-aeromesh-operator-token", token.as_str())
            .body(Body::empty())
            .unwrap();
        let rebind_resp = build_desktop_router(state.clone())
            .oneshot(rebind_req)
            .await
            .unwrap();
        assert_eq!(rebind_resp.status(), StatusCode::FORBIDDEN);

        // Tokenless body-free POST /api/node/stop on loopback rejected with 401.
        let unauth_req = Request::builder()
            .method(Method::POST)
            .uri("/api/node/stop")
            .header(header::HOST, "127.0.0.1:7860")
            .body(Body::empty())
            .unwrap();
        let unauth_resp = build_desktop_router(state.clone())
            .oneshot(unauth_req)
            .await
            .unwrap();
        assert_eq!(unauth_resp.status(), StatusCode::UNAUTHORIZED);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn test_desktop_allows_bootstrapped_operator_ui_on_trusted_origin() {
        let tmp = std::env::temp_dir().join(format!("aeromesh_desktop_ok_{}", std::process::id()));
        let state = make_test_state(&tmp);

        let root_req = Request::builder()
            .method(Method::GET)
            .uri("/")
            .header(header::HOST, "127.0.0.1:7860")
            .body(Body::empty())
            .unwrap();
        let root_resp = build_desktop_router(state.clone())
            .oneshot(root_req)
            .await
            .unwrap();
        let body = axum::body::to_bytes(root_resp.into_body(), 64 * 1024)
            .await
            .unwrap();
        let token = extract_operator_token(&String::from_utf8(body.to_vec()).unwrap());

        let stop_req = Request::builder()
            .method(Method::POST)
            .uri("/api/node/stop")
            .header(header::HOST, "127.0.0.1:7860")
            .header(header::ORIGIN, "http://127.0.0.1:7860")
            .header("x-aeromesh-operator-token", token.as_str())
            .body(Body::empty())
            .unwrap();
        let stop_resp = build_desktop_router(state.clone())
            .oneshot(stop_req)
            .await
            .unwrap();
        assert_eq!(stop_resp.status(), StatusCode::OK);

        let state_req = Request::builder()
            .method(Method::GET)
            .uri("/api/node/state")
            .header(header::HOST, "127.0.0.1:7860")
            .header(header::ORIGIN, "http://127.0.0.1:7860")
            .header("x-aeromesh-operator-token", token.as_str())
            .body(Body::empty())
            .unwrap();
        let state_resp = build_desktop_router(state.clone())
            .oneshot(state_req)
            .await
            .unwrap();
        assert_eq!(state_resp.status(), StatusCode::OK);

        let rot_req = Request::builder()
            .method(Method::POST)
            .uri("/api/cluster/pair/rotate")
            .header(header::HOST, "127.0.0.1:7860")
            .header(header::ORIGIN, "http://127.0.0.1:7860")
            .header("x-aeromesh-operator-token", token.as_str())
            .body(Body::empty())
            .unwrap();
        let rot_resp = build_desktop_router(state.clone())
            .oneshot(rot_req)
            .await
            .unwrap();
        assert_eq!(rot_resp.status(), StatusCode::OK);
        let rot_body = axum::body::to_bytes(rot_resp.into_body(), 64 * 1024)
            .await
            .unwrap();
        let rot_json: Value = serde_json::from_slice(&rot_body).unwrap();
        assert_eq!(rot_json["status"], "completed");
        assert!(rot_json["key_epoch"].as_u64().unwrap_or(0) >= 2);
        assert!(rot_json["managed_workers"].is_array());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn test_desktop_shutdown_ignores_dropped_stub_sender() {
        let (tx_drop, rx_drop) = oneshot::channel::<()>();
        drop(tx_drop);
        let timed_out = tokio::time::timeout(
            Duration::from_millis(50),
            wait_for_desktop_shutdown(rx_drop),
        )
        .await
        .is_err();
        assert!(
            timed_out,
            "dropping shutdown sender on immediate browser exit must not abort server"
        );

        let (tx_send, rx_send) = oneshot::channel::<()>();
        let _ = tx_send.send(());
        tokio::time::timeout(
            Duration::from_millis(100),
            wait_for_desktop_shutdown(rx_send),
        )
        .await
        .expect("explicit shutdown signal must resolve immediately");
    }
}
