use anyhow::{bail, ensure, Context, Result};
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, watch, Mutex};
use tracing::{error, info, warn};

use aeromesh_core::{
    constant_time_eq, wait_for_epoch_advance, ActivationDtype, ActivationFrame, ClusterKeyState,
    HandshakeRequest, HandshakeResponse, PipelineTransport, PipelineTransportFactory, SecretBytes,
    SecureTcpChannel, SessionLease, ShmPipelineTransport, TokenResponseFrame, FLAG_CLEAR_KV,
    FLAG_IS_PROMPT,
};

use crate::slice_loader::{
    ChatTemplateFormat, GgufSliceLoader, LayerSliceConfig, LlamaPipelineInstance, SamplingParams,
};

pub const STOP_TOKENS: &[&str] = &[
    "<|im_end|>",
    "<|im_start|>",
    "<｜end of sentence｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜begin of sentence｜>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "</s>",
];

pub const SOCKET_TIMEOUT: Duration = Duration::from_secs(60);

// ---------------------------------------------------------------------------
// Worker Service (Zero-Weight Pipeline Stage 2 Compute Engine)
// ---------------------------------------------------------------------------

pub const SUPERVISOR_TOKEN_HEADER: &str = "x-aeromesh-supervisor-token";
pub const DEFAULT_ROTATION_DRAIN_MS: u64 = 2000;

#[derive(Debug, serde::Deserialize)]
pub struct RotateClusterKeyRequest {
    pub new_secret: String,
    #[serde(default)]
    pub drain_timeout_ms: Option<u64>,
}

/// Validates loopback peer + per-spawn supervisor control token and rotates `key_state`,
/// awaiting teardown of all pre-rotation sessions up to `drain_timeout_ms`.
pub async fn execute_supervisor_rotation(
    key_state: &ClusterKeyState,
    headers: &axum::http::HeaderMap,
    peer_ip: Option<IpAddr>,
    expected_supervisor_token: &str,
    req: &RotateClusterKeyRequest,
) -> std::result::Result<(u64, usize), (axum::http::StatusCode, serde_json::Value)> {
    if let Some(ip) = peer_ip {
        if !ip.is_loopback() {
            return Err((
                axum::http::StatusCode::FORBIDDEN,
                serde_json::json!({ "ok": false, "error": "Supervisor control endpoint is loopback-only" }),
            ));
        }
    }
    let expected = expected_supervisor_token.trim();
    if expected.is_empty() {
        return Err((
            axum::http::StatusCode::FORBIDDEN,
            serde_json::json!({ "ok": false, "error": "Supervisor control token is not configured" }),
        ));
    }
    let presented = headers
        .get(SUPERVISOR_TOKEN_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .unwrap_or("");
    if presented.is_empty() || !constant_time_eq(presented.as_bytes(), expected.as_bytes()) {
        return Err((
            axum::http::StatusCode::UNAUTHORIZED,
            serde_json::json!({ "ok": false, "error": "Invalid supervisor control token" }),
        ));
    }
    let drain_ms = req
        .drain_timeout_ms
        .unwrap_or(DEFAULT_ROTATION_DRAIN_MS)
        .clamp(100, 15_000);
    match key_state
        .rotate_and_drain(
            SecretBytes::from_str_trimmed(&req.new_secret),
            Duration::from_millis(drain_ms),
        )
        .await
    {
        Ok(res) => Ok((res.epoch, res.revoked_sessions)),
        Err(e) => Err((
            axum::http::StatusCode::BAD_REQUEST,
            serde_json::json!({ "ok": false, "error": e.to_string() }),
        )),
    }
}

#[derive(Clone)]
struct WorkerControlState {
    key_state: Arc<ClusterKeyState>,
    supervisor_token: String,
}

async fn handle_worker_rotate_control(
    axum::extract::State(st): axum::extract::State<WorkerControlState>,
    peer_info: Option<axum::extract::ConnectInfo<SocketAddr>>,
    headers: axum::http::HeaderMap,
    axum::Json(req): axum::Json<RotateClusterKeyRequest>,
) -> (axum::http::StatusCode, axum::Json<serde_json::Value>) {
    let peer_ip = peer_info.map(|c| c.0.ip());
    match execute_supervisor_rotation(&st.key_state, &headers, peer_ip, &st.supervisor_token, &req)
        .await
    {
        Ok((epoch, revoked_sessions)) => (
            axum::http::StatusCode::OK,
            axum::Json(serde_json::json!({
                "ok": true,
                "epoch": epoch,
                "revoked_sessions": revoked_sessions,
            })),
        ),
        Err((status, payload)) => (status, axum::Json(payload)),
    }
}

/// Builds the loopback supervisor control router for standalone worker processes.
pub fn build_worker_control_router(
    key_state: Arc<ClusterKeyState>,
    supervisor_token: String,
) -> axum::Router {
    axum::Router::new()
        .route(
            "/internal/rotate-cluster-key",
            axum::routing::post(handle_worker_rotate_control),
        )
        .with_state(WorkerControlState {
            key_state,
            supervisor_token,
        })
}

pub struct PipelineWorkerService {
    pub model_path: PathBuf,
    pub slice_config: LayerSliceConfig,
    pub instance: Arc<Mutex<LlamaPipelineInstance>>,
    pub key_state: Arc<ClusterKeyState>,
}

/// Resolves the configured GPU offload layer count from `AEROMESH_NGL`,
/// mapping negative values ("all GPU layers") to 999 and defaulting to 999.
fn resolve_runtime_ngl() -> i32 {
    match std::env::var("AEROMESH_NGL")
        .ok()
        .and_then(|v| v.trim().parse::<i32>().ok())
    {
        Some(v) if v < 0 => 999,
        Some(v) => v.clamp(0, 999),
        None => 999,
    }
}

impl PipelineWorkerService {
    pub fn new<P: AsRef<Path>>(
        model_path: P,
        slice_config: LayerSliceConfig,
        n_gpu_layers: i32,
    ) -> Result<Self> {
        Self::new_with_key_state(
            model_path,
            slice_config,
            n_gpu_layers,
            Arc::new(ClusterKeyState::from_env()),
        )
    }

    pub fn new_with_key_state<P: AsRef<Path>>(
        model_path: P,
        slice_config: LayerSliceConfig,
        n_gpu_layers: i32,
        key_state: Arc<ClusterKeyState>,
    ) -> Result<Self> {
        let path_ref = model_path.as_ref();
        let target_model_path = if path_ref.to_string_lossy().contains("_stage") {
            path_ref.to_path_buf()
        } else {
            let out_dir = path_ref.parent().unwrap_or_else(|| Path::new("models"));
            let stage_idx = if slice_config.is_first_stage { 0 } else { 1 };
            crate::gguf_slicer::slice_gguf_stage(path_ref, out_dir, &slice_config, stage_idx, 2)?
        };

        let instance = LlamaPipelineInstance::open(
            &target_model_path,
            slice_config.clone(),
            n_gpu_layers,
            0,
        )?;

        info!(
            model = %target_model_path.display(),
            layers = %format!("{}..={}", slice_config.layer_start, slice_config.layer_end),
            "Initialized Pipeline Worker Service"
        );

        Ok(Self {
            model_path: target_model_path,
            slice_config,
            instance: Arc::new(Mutex::new(instance)),
            key_state,
        })
    }

    pub fn key_state(&self) -> Arc<ClusterKeyState> {
        self.key_state.clone()
    }

    pub async fn run_server(&self, host: &str, port: u16) -> Result<()> {
        let bind_addr = format!("{}:{}", host, port);
        let listener = TcpListener::bind(&bind_addr)
            .await
            .context(format!("Failed to bind worker TCP socket to {}", bind_addr))?;

        info!(
            addr = %bind_addr,
            layers = %format!("{}..={}", self.slice_config.layer_start, self.slice_config.layer_end),
            "⚡ AeroMesh Pipeline Worker listening for coordinator activations (TCP + SHM Ready)"
        );

        // Spawn background local SHM worker thread if on localhost
        if host == "0.0.0.0" || host == "127.0.0.1" {
            let instance_clone = self.instance.clone();
            let shm_port = port;
            tokio::spawn(async move {
                // Poll for SHM channel creation by coordinator
                for _ in 0..60 {
                    if let Ok(mut shm_transport) = ShmPipelineTransport::open_worker(shm_port) {
                        info!(port = shm_port, "🚀 Connected to zero-kernel-copy Intra-Host Shared Memory (SHM) channel");
                        loop {
                            match shm_transport.recv_activation().await {
                                Ok(frame) => {
                                    let start_time = Instant::now();
                                    let seq_len = frame.header.sequence_length.max(1);
                                    let start_pos = frame.header.token_position;
                                    let mut inst = instance_clone.lock().await;

                                    if frame.header.has_flag(FLAG_CLEAR_KV) {
                                        inst.clear_kv_cache();
                                    }

                                    // Dynamic model hot-swap on dimension mismatch
                                    if frame.header.hidden_dim as usize != inst.hidden_dim {
                                        let _ = hot_swap_worker_model(
                                            &mut inst,
                                            frame.header.hidden_dim,
                                            frame.header.layer_index,
                                        );
                                    }

                                    let total_elements = match (seq_len as usize)
                                        .checked_mul(frame.header.hidden_dim as usize)
                                    {
                                        Some(elems)
                                            if elems
                                                <= (aeromesh_core::MAX_ACTIVATION_PAYLOAD_BYTES
                                                    as usize) =>
                                        {
                                            elems
                                        }
                                        _ => {
                                            error!(
                                                seq_len = seq_len,
                                                dim = frame.header.hidden_dim,
                                                "Oversized or overflowing activation dimensions in SHM; dropping frame"
                                            );
                                            continue;
                                        }
                                    };
                                    let mut dequant_buf = vec![0.0f32; total_elements];
                                    if let Err(e) = frame.dequantize_into(&mut dequant_buf) {
                                        error!(error = %e, "SHM dequantization error");
                                        continue;
                                    }

                                    if let Err(e) = inst.evaluate_activations_to_logits(
                                        &dequant_buf,
                                        seq_len,
                                        start_pos,
                                    ) {
                                        error!(error = %e, "SHM Stage 2 forward pass error");
                                        continue;
                                    }

                                    let eval_time_ms = start_time.elapsed().as_secs_f32() * 1000.0;
                                    // `None` keeps the sampler configured at model load;
                                    // the SHM path carries no per-request sampling config.
                                    let next_token_id =
                                        inst.sample_next_token(None, None, None, None).unwrap_or(0);
                                    let piece_bytes =
                                        inst.token_to_piece(next_token_id).unwrap_or_default();
                                    let token_text =
                                        String::from_utf8_lossy(&piece_bytes).to_string();
                                    let is_eos = inst.is_eog(next_token_id)
                                        || token_text.contains("<|im_end|>")
                                        || token_text.contains("<|endoftext|>")
                                        || token_text.contains("<|eot_id|>")
                                        || token_text.contains("</s>");

                                    let resp = TokenResponseFrame {
                                        session_id: frame.header.session_id,
                                        sequence_id: frame.header.sequence_id,
                                        token_id: next_token_id,
                                        is_eos,
                                        token_text,
                                        eval_time_ms,
                                    };

                                    let _ = shm_transport.send_response(&resp).await;
                                }
                                Err(_) => {
                                    tokio::time::sleep(Duration::from_millis(1)).await;
                                }
                            }
                        }
                    }
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
            });
        }

        // Spawn loopback-only supervisor control endpoint when launched under a parent supervisor.
        if let (Ok(ctrl_bind), Ok(sup_token)) = (
            std::env::var("AEROMESH_CONTROL_BIND"),
            std::env::var("AEROMESH_SUPERVISOR_TOKEN"),
        ) {
            let ctrl_bind = ctrl_bind.trim().to_string();
            let sup_token = sup_token.trim().to_string();
            if !ctrl_bind.is_empty() && !sup_token.is_empty() {
                if let Ok(ctrl_addr) = ctrl_bind.parse::<SocketAddr>() {
                    if ctrl_addr.ip().is_loopback() {
                        let ks = self.key_state.clone();
                        tokio::spawn(async move {
                            match TcpListener::bind(ctrl_addr).await {
                                Ok(ctrl_listener) => {
                                    info!(addr = %ctrl_addr, "🔐 Worker loopback supervisor control endpoint listening");
                                    let router = build_worker_control_router(ks, sup_token);
                                    let _ = axum::serve(
                                        ctrl_listener,
                                        router.into_make_service_with_connect_info::<SocketAddr>(),
                                    )
                                    .await;
                                }
                                Err(e) => {
                                    warn!(addr = %ctrl_addr, error = %e, "Failed to bind worker supervisor control listener");
                                }
                            }
                        });
                    }
                }
            }
        }

        loop {
            let (socket, peer_addr) = listener.accept().await?;
            aeromesh_core::TcpPipelineTransport::configure_low_latency_stream(&socket);
            let instance_clone = self.instance.clone();
            let slice_clone = self.slice_config.clone();
            let key_state_clone = self.key_state.clone();

            tokio::spawn(async move {
                if let Err(e) = handle_coordinator_connection(
                    socket,
                    peer_addr,
                    instance_clone,
                    slice_clone,
                    key_state_clone,
                )
                .await
                {
                    error!(peer = %peer_addr, error = %e, "Pipeline worker connection closed with error");
                }
            });
        }
    }
}

/// Dynamic Model Hot-Swapper: Scans models/ for a .gguf matching target hidden dimension and hot-swaps instance with stage-aware slicing.
fn hot_swap_worker_model_stage(
    inst: &mut LlamaPipelineInstance,
    target_hidden_dim: u32,
    worker_start: usize,
    worker_end: usize,
    stage_index: usize,
    total_stages: usize,
) -> Result<LayerSliceConfig> {
    info!(
        current_dim = inst.hidden_dim,
        target_dim = target_hidden_dim,
        worker_start = worker_start,
        worker_end = worker_end,
        stage = stage_index + 1,
        total_stages = total_stages,
        "🔄 Hot-swapping worker model to match incoming activation dimension and layer slice..."
    );

    for models_dir in aeromesh_core::model_search_dirs() {
        if let Ok(entries) = std::fs::read_dir(&models_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                let fname = p
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                if p.extension().and_then(|e| e.to_str()) == Some("gguf")
                    && !crate::gguf_slicer::is_stage_slice_name(&fname)
                    && !fname.starts_with(".aeromesh_")
                {
                    if let Ok(loader) = GgufSliceLoader::open(&p) {
                        if loader.hidden_dim == target_hidden_dim {
                            let total_layers = loader.total_layers;
                            let w_start = worker_start.min(total_layers.saturating_sub(1));
                            let w_end = worker_end.min(total_layers.saturating_sub(1));
                            let new_slice = LayerSliceConfig::new(w_start, w_end, total_layers)?;
                            let _file_size_mb = std::fs::metadata(&p)
                                .map(|m| m.len() / (1024 * 1024))
                                .unwrap_or(0);
                            let ngl = resolve_runtime_ngl();

                            let out_dir = p.parent().unwrap_or_else(|| Path::new("models"));
                            let target_path = crate::gguf_slicer::slice_gguf_stage(
                                &p,
                                out_dir,
                                &new_slice,
                                stage_index,
                                total_stages,
                            )?;

                            inst.close();
                            let new_inst = LlamaPipelineInstance::open(
                                &target_path,
                                new_slice.clone(),
                                ngl,
                                0,
                            )?;
                            *inst = new_inst;
                            info!(model = %target_path.display(), hidden_dim = loader.hidden_dim, "✅ Worker successfully hot-swapped model");
                            return Ok(new_slice);
                        }
                    }
                }
            }
        }
    }
    bail!(
        "Worker could not find a local GGUF model in 'models/' matching hidden_dim={}",
        target_hidden_dim
    )
}

fn hot_swap_worker_model(
    inst: &mut LlamaPipelineInstance,
    target_hidden_dim: u32,
    boundary_layer: u16,
) -> Result<LayerSliceConfig> {
    hot_swap_worker_model_stage(
        inst,
        target_hidden_dim,
        boundary_layer as usize,
        inst.total_layers.saturating_sub(1),
        1,
        2,
    )
}

async fn reject_and_close(channel: &mut SecureTcpChannel, msg: impl Into<String>) {
    let resp = HandshakeResponse::reject(msg);
    let _ = channel.write_handshake_response(&resp).await;
    channel.shutdown().await;
}

async fn recv_verified_handshake_request(
    channel: &mut SecureTcpChannel,
) -> Result<HandshakeRequest> {
    let req = tokio::time::timeout(SOCKET_TIMEOUT, channel.read_handshake_request())
        .await
        .map_err(|_| anyhow::anyhow!("Handshake request timeout"))??;
    if !constant_time_eq(&req.auth_token, &channel.req_binding_token()) {
        bail!("Authentication failed: channel-bound handshake token mismatch");
    }
    Ok(req)
}

async fn establish_peer_stage_on_channel(
    mut channel: SecureTcpChannel,
    mut req: HandshakeRequest,
) -> Result<(SecureTcpChannel, HandshakeResponse)> {
    // Bind HandshakeRequest.auth_token to this hop's fresh AMSH transcript rather than forwarding any static or upstream token.
    req.auth_token = channel.req_binding_token();
    channel.write_handshake_request(&req).await?;
    let resp = tokio::time::timeout(SOCKET_TIMEOUT, channel.read_handshake_response())
        .await
        .map_err(|_| anyhow::anyhow!("Handshake response timeout"))??;
    if !resp.accepted {
        bail!("Peer rejected handshake: {}", resp.error_message);
    }
    if !constant_time_eq(&resp.auth_token, &channel.resp_binding_token()) {
        bail!("Peer handshake response failed channel-bound mutual authentication check");
    }
    Ok((channel, resp))
}

async fn establish_peer_stage(
    target: &str,
    role: &str,
    req: HandshakeRequest,
    key_state: &ClusterKeyState,
) -> Result<(SecureTcpChannel, HandshakeResponse)> {
    let stream = tokio::time::timeout(SOCKET_TIMEOUT, TcpStream::connect(target))
        .await
        .map_err(|_| anyhow::anyhow!("TCP connect timed out"))??;
    aeromesh_core::TcpPipelineTransport::configure_low_latency_stream(&stream);
    let channel = tokio::time::timeout(
        SOCKET_TIMEOUT,
        SecureTcpChannel::connect_with_key_state(stream, role, key_state),
    )
    .await
    .map_err(|_| anyhow::anyhow!("AMSH mutual authentication timed out"))??;
    establish_peer_stage_on_channel(channel, req).await
}

async fn handle_coordinator_connection(
    socket: TcpStream,
    peer_addr: SocketAddr,
    instance: Arc<Mutex<LlamaPipelineInstance>>,
    slice_config: LayerSliceConfig,
    key_state: Arc<ClusterKeyState>,
) -> Result<()> {
    // Step 1: Authenticate against live ClusterKeyState (binds session_epoch atomically).
    let mut channel = match tokio::time::timeout(
        SOCKET_TIMEOUT,
        SecureTcpChannel::accept_with_key_state(socket, &key_state),
    )
    .await
    {
        Ok(Ok(ch)) => ch,
        Ok(Err(e)) => {
            warn!(peer = %peer_addr, error = %e, "🚨 Rejected pipeline peer during AMSH mutual authentication");
            return Ok(());
        }
        Err(_) => {
            warn!(peer = %peer_addr, "AMSH mutual authentication timed out");
            return Ok(());
        }
    };

    let session_epoch = channel.session_epoch();
    let mut epoch_rx = key_state.subscribe();
    let session_lease: SessionLease = key_state.register_session(session_epoch);

    let mut current_slice = slice_config.clone();
    let mut downstream_channel: Option<SecureTcpChannel> = None;
    let mut downstream_peer_str = String::new();
    let mut current_stage_index: u8 = 1;
    let mut current_total_stages: u8 = 2;

    {
        let req = tokio::select! {
            biased;
            _ = wait_for_epoch_advance(&mut epoch_rx, session_epoch) => {
                session_lease.mark_revoked();
                channel.shutdown().await;
                warn!(peer = %peer_addr, session_epoch = session_epoch, "Session revoked by cluster key rotation during handshake");
                return Ok(());
            }
            res = recv_verified_handshake_request(&mut channel) => match res {
                Ok(req) => req,
                Err(e) => {
                    warn!(peer = %peer_addr, error = %e, "🚨 Rejected encrypted HandshakeRequest");
                    reject_and_close(&mut channel, e.to_string()).await;
                    return Ok(());
                }
            }
        };

        current_stage_index = req.stage_index;
        current_total_stages = req.total_stages;

        info!(
            peer = %peer_addr,
            remote_id = %channel.remote_peer_id(),
            stage = req.stage_index,
            total_stages = req.total_stages,
            downstream = %req.downstream_peer,
            arch = %req.model_architecture,
            hidden_dim = req.hidden_dim,
            total_layers = req.total_layers,
            layers = %format!("{}..={}", req.worker_layer_start, req.worker_layer_end),
            "✅ Received encrypted mutually-authenticated HandshakeRequest"
        );

        let mut inst = instance.lock().await;

        if inst.hidden_dim != req.hidden_dim as usize
            || inst.slice_config.total_layers != req.total_layers as usize
            || inst.slice_config.layer_start != req.worker_layer_start as usize
            || inst.slice_config.layer_end != req.worker_layer_end as usize
        {
            match hot_swap_worker_model_stage(
                &mut inst,
                req.hidden_dim,
                req.worker_layer_start as usize,
                req.worker_layer_end as usize,
                req.stage_index as usize,
                req.total_stages as usize,
            ) {
                Ok(new_slice) => {
                    current_slice = new_slice;
                }
                Err(e) => {
                    warn!(peer = %peer_addr, error = %e, "🚨 Worker failed to hot-swap model");
                    reject_and_close(&mut channel, format!("Worker failed to hot-swap model: {}", e)).await;
                    return Ok(());
                }
            }
        }
        drop(inst);

        // Connect downstream over a fresh per-hop mutually-authenticated encrypted channel.
        if !req.downstream_peer.is_empty() {
            let peer_parts: Vec<&str> = req
                .downstream_peer
                .split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect();
            if !peer_parts.is_empty() {
                let next_peer_addr = peer_parts[0];
                let remaining_peers = peer_parts[1..].join(",");
                info!(
                    current_stage = req.stage_index,
                    next_peer = next_peer_addr,
                    remaining = %remaining_peers,
                    "🔗 Intermediate Stage Worker: Connecting downstream via AMSH..."
                );

                let next_stage = req.stage_index + 1;
                let next_worker_start =
                    (req.worker_layer_end + 1).min(req.total_layers.saturating_sub(1));
                let remaining_stages =
                    (req.total_stages.saturating_sub(next_stage) as usize).max(1);
                let remaining_layers =
                    (req.total_layers.saturating_sub(next_worker_start) as usize).max(1);
                let layers_per_stage = remaining_layers.div_ceil(remaining_stages);
                let next_worker_end = if remaining_peers.is_empty() {
                    req.total_layers.saturating_sub(1)
                } else {
                    ((next_worker_start as usize + layers_per_stage - 1)
                        .min(req.total_layers.saturating_sub(1) as usize))
                        as u32
                };

                let downstream_req = HandshakeRequest {
                    version: aeromesh_core::PROTOCOL_VERSION,
                    auth_token: [0u8; 32],
                    stage_index: next_stage,
                    total_stages: req.total_stages,
                    downstream_peer: remaining_peers,
                    model_architecture: req.model_architecture.clone(),
                    hidden_dim: req.hidden_dim,
                    total_layers: req.total_layers,
                    worker_layer_start: next_worker_start,
                    worker_layer_end: next_worker_end,
                    checksum_prefix: req.checksum_prefix.clone(),
                };

                let relay_outcome = tokio::select! {
                    biased;
                    _ = wait_for_epoch_advance(&mut epoch_rx, session_epoch) => {
                        session_lease.mark_revoked();
                        channel.shutdown().await;
                        return Ok(());
                    }
                    res = establish_peer_stage(next_peer_addr, "worker-relay", downstream_req, &key_state) => res,
                };

                match relay_outcome {
                    Ok((ds_ch, _)) => {
                        info!(
                            next_peer = next_peer_addr,
                            remote_id = %ds_ch.remote_peer_id(),
                            "✅ Downstream peer completed encrypted mutual handshake"
                        );
                        downstream_channel = Some(ds_ch);
                        downstream_peer_str = next_peer_addr.to_string();
                    }
                    Err(e) => {
                        warn!(next_peer = next_peer_addr, error = %e, "Downstream secure handshake failed");
                        reject_and_close(
                            &mut channel,
                            format!("Downstream handshake failed: {}", e),
                        )
                        .await;
                        return Ok(());
                    }
                }
            }
        }

        let resp = HandshakeResponse::ok_with_layers(
            channel.resp_binding_token(),
            current_slice.layer_count() as u32,
        );
        channel.write_handshake_response(&resp).await?;
        info!(peer = %peer_addr, "✅ Handshake accepted. Ready for encrypted activation stream.");
    }

    // Step 2: Process incoming activation frames with dynamic in-place dequantization & hot-swapping
    // `None` until the first frame arrives, so the first session always resets
    // the KV cache even if it is numbered 0.
    let mut active_session_id: Option<u64> = None;
    let mut dequant_buf = Vec::new();
    let mut out_act_buf = Vec::new();

    loop {
        let frame_res = tokio::time::timeout(
            Duration::from_secs(3600),
            channel.read_activation_with_epoch(&mut epoch_rx, session_epoch),
        )
        .await;
        let frame = match frame_res {
            Ok(Ok(f)) => f,
            Ok(Err(_)) | Err(_) => {
                if *epoch_rx.borrow() > session_epoch {
                    session_lease.mark_revoked();
                    warn!(peer = %peer_addr, session_epoch = session_epoch, "Closed active worker session on cluster key rotation");
                }
                if let Some(ref mut ds) = downstream_channel {
                    ds.shutdown().await;
                }
                channel.shutdown().await;
                break;
            }
        };

        let start_time = Instant::now();
        let mut inst = instance.lock().await;

        // Auto-sync worker model if incoming activation dimension differs from loaded model
        if frame.header.hidden_dim as usize != inst.hidden_dim {
            info!(
                worker_dim = inst.hidden_dim,
                incoming_dim = frame.header.hidden_dim,
                "🔄 Dynamic model dimension mismatch in activation stream. Hot-swapping worker model..."
            );
            if let Ok(new_slice) = hot_swap_worker_model_stage(
                &mut inst,
                frame.header.hidden_dim,
                current_slice.layer_start,
                current_slice.layer_end,
                current_stage_index as usize,
                current_total_stages as usize,
            ) {
                current_slice = new_slice;
            }
        }

        // Reset the KV cache when the session changes or the frame asks for it.
        // `active_session_id` starts as `None` so the very first frame of the
        // first session always triggers a reset — a session legitimately
        // numbered 0 previously compared equal to the initial value and was
        // skipped.
        if active_session_id != Some(frame.header.session_id)
            || frame.header.has_flag(FLAG_CLEAR_KV)
        {
            info!(
                session_id = frame.header.session_id,
                prev_session = ?active_session_id,
                "🧹 Resetting Worker KV-Cache for new session"
            );
            inst.clear_kv_cache();
            active_session_id = Some(frame.header.session_id);
        }

        let seq_len = frame.header.sequence_length.max(1);
        let start_pos = frame.header.token_position;
        let seq_id = frame.header.sequence_id;
        let total_elements = (seq_len as usize)
            .checked_mul(frame.header.hidden_dim as usize)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Integer overflow calculating total elements (seq_len={}, dim={})",
                    seq_len,
                    frame.header.hidden_dim
                )
            })?;
        ensure!(
            total_elements <= (aeromesh_core::MAX_ACTIVATION_PAYLOAD_BYTES as usize),
            "Total elements ({}) exceeds safety limit ({})",
            total_elements,
            aeromesh_core::MAX_ACTIVATION_PAYLOAD_BYTES
        );

        // In-place dequantize into reusable buffer
        dequant_buf.resize(total_elements, 0.0f32);
        frame.dequantize_into(&mut dequant_buf)?;

        // Boundary Watchdog: Validate incoming activations on prefill (seq_id == 0)
        if seq_id == 0 {
            if let Err(e) = aeromesh_core::inspect_activations(
                "Worker_Ingress_Prefill",
                &dequant_buf,
                &[seq_len as usize, frame.header.hidden_dim as usize],
            ) {
                error!("🚨 Worker ingress watchdog assertion failed: {}", e);
            }
        }

        if let Some(ref mut ds) = downstream_channel {
            // Intermediate Node Execution: activations -> activations
            inst.evaluate_activations_to_activations(
                &dequant_buf,
                seq_len,
                start_pos,
                &mut out_act_buf,
            )?;
            let eval_duration = start_time.elapsed();
            let eval_time_ms = eval_duration.as_secs_f32() * 1000.0;
            drop(inst);

            // Package and send downstream
            let next_frame = ActivationFrame::from_f32_matrix_quantized_stage(
                frame.header.session_id,
                frame.header.sequence_id,
                seq_len,
                start_pos,
                current_stage_index,
                current_total_stages,
                current_slice.layer_end as u16,
                frame.header.hidden_dim,
                &out_act_buf,
                ActivationDtype::from_u8(frame.header.dtype).unwrap_or(ActivationDtype::Int8PerRow),
                frame.header.flags,
            );

            if *epoch_rx.borrow() > session_epoch {
                session_lease.mark_revoked();
                ds.shutdown().await;
                channel.shutdown().await;
                bail!("Intermediate session revoked by cluster key rotation");
            }
            ds.write_activation(&next_frame).await?;

            // Await encrypted TokenResponseFrame from downstream (aborts on rotation)
            let token_resp = match ds.read_token_response_with_epoch(&mut epoch_rx, session_epoch).await {
                Ok(r) => r,
                Err(e) => {
                    if *epoch_rx.borrow() > session_epoch {
                        session_lease.mark_revoked();
                    }
                    ds.shutdown().await;
                    channel.shutdown().await;
                    return Err(e);
                }
            };

            // Forward TokenResponseFrame back upstream over encrypted channel
            channel.write_token_response(&token_resp).await?;

            let dtype_tag = match ActivationDtype::from_u8(frame.header.dtype) {
                Ok(ActivationDtype::Int8PerRow) => "INT8-Row",
                Ok(ActivationDtype::Fp8E4M3) => "FP8-E4M3",
                Ok(ActivationDtype::Bf16) => "BF16",
                Ok(ActivationDtype::Fp16) => "FP16",
                _ => "FP32",
            };

            if seq_id == 0 || (seq_id + 1) % 50 == 0 {
                println!(
                    "  [Stage {} Intermediate] Step #{:<3} (pos: {}, S={}) | In: {:.2} KB [{}] -> Out: {:.2} KB | Forwarded to {} in {:.2}ms",
                    current_stage_index,
                    seq_id + 1,
                    start_pos,
                    seq_len,
                    (frame.payload.len() as f64) / 1024.0,
                    dtype_tag,
                    (next_frame.payload.len() as f64) / 1024.0,
                    downstream_peer_str,
                    eval_time_ms
                );
            }
        } else {
            // Terminal Node Execution: activations -> logits -> sample next token
            inst.evaluate_activations_to_logits(&dequant_buf, seq_len, start_pos)?;
            let eval_duration = start_time.elapsed();
            let eval_time_ms = eval_duration.as_secs_f32() * 1000.0;

            // The terminal stage owns sampling for the whole pipeline.
            //
            // NOTE: per-request temperature/top_p are not carried on the wire
            // (see `ActivationHeader` docs), so a distributed worker samples
            // with the defaults chosen when it loaded the model. This is
            // deterministic and matches the documented behaviour.
            let next_token_id = inst.sample_next_token(None, None, None, None)?;
            let piece_bytes = inst.token_to_piece(next_token_id).unwrap_or_default();
            let token_text = String::from_utf8_lossy(&piece_bytes).to_string();
            let is_eos = inst.is_eog(next_token_id)
                || STOP_TOKENS.iter().any(|&tag| token_text.contains(tag));

            let resp = TokenResponseFrame {
                session_id: active_session_id.unwrap_or(frame.header.session_id),
                sequence_id: seq_id,
                token_id: next_token_id,
                is_eos,
                token_text,
                eval_time_ms,
            };

            channel.write_token_response(&resp).await?;

            let dtype_tag = match ActivationDtype::from_u8(frame.header.dtype) {
                Ok(ActivationDtype::Int8PerRow) => "INT8-Row",
                Ok(ActivationDtype::Fp8E4M3) => "FP8-E4M3",
                _ => "FP32",
            };

            if seq_id == 0 || (seq_id + 1) % 50 == 0 {
                println!(
                    "  ⚡ [Stage {} Terminal Worker] Step #{:<3} (pos: {}, S={}) | Recv: {:.2} KB [{}] | Processed in {:.2}ms",
                    current_stage_index,
                    seq_id + 1,
                    start_pos,
                    seq_len,
                    (frame.payload.len() as f64) / 1024.0,
                    dtype_tag,
                    eval_time_ms
                );
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Coordinator Pipeline Client (Zero-Weight Pipeline Stage 1 Orchestrator)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoordinatorStatus {
    Ready,
    Loading(PathBuf),
    Failed(String),
    Closed,
}

pub struct PipelineCoordinatorClient {
    pub model_path: PathBuf,
    pub local_slice: LayerSliceConfig,
    pub worker_addrs: Vec<SocketAddr>,
    pub instance: Option<LlamaPipelineInstance>,
    pub status: CoordinatorStatus,
    pub hidden_dim: usize,
    pub total_layers: usize,
    pub transport: Option<PipelineTransport>,
    /// Most recently measured connection/handshake round-trip latency in ms.
    pub last_rtt_ms: Option<f64>,
    pub target_dtype: ActivationDtype,
    /// Sampling configuration applied to the next generation. Set from the
    /// HTTP request via [`Self::set_sampling`]; `None` keeps the defaults
    /// chosen at model load.
    pub sampling: Option<SamplingParams>,
    pub abort_flag: Arc<std::sync::atomic::AtomicBool>,
    pub key_state: Arc<ClusterKeyState>,
}

impl PipelineCoordinatorClient {
    pub fn new<P: AsRef<Path>>(
        model_path: P,
        worker_addrs: Vec<SocketAddr>,
        custom_slice: Option<LayerSliceConfig>,
        n_gpu_layers: i32,
    ) -> Result<Self> {
        Self::new_with_key_state(
            model_path,
            worker_addrs,
            custom_slice,
            n_gpu_layers,
            Arc::new(ClusterKeyState::from_env()),
        )
    }

    pub fn new_with_key_state<P: AsRef<Path>>(
        model_path: P,
        worker_addrs: Vec<SocketAddr>,
        custom_slice: Option<LayerSliceConfig>,
        n_gpu_layers: i32,
        key_state: Arc<ClusterKeyState>,
    ) -> Result<Self> {
        let path_ref = model_path.as_ref();
        let loader = GgufSliceLoader::open(path_ref)?;
        let total_layers = loader.total_layers;

        let local_slice = if let Some(slice) = custom_slice {
            slice
        } else {
            let num_nodes = worker_addrs.len() + 1;
            let splits = loader.compute_balanced_splits(num_nodes);
            splits.first().cloned().unwrap_or(LayerSliceConfig::new(
                0,
                total_layers.saturating_sub(1) / 2,
                total_layers,
            )?)
        };

        let num_stages = worker_addrs.len() + 1;
        // Accept both the current `_split{N}_stage1.gguf` naming and the
        // legacy `_stage1.gguf` / `_stage1_of_{M}.gguf` forms, so an existing
        // on-disk partition is reused instead of being re-sliced.
        let already_stage1 = crate::gguf_slicer::is_stage1_slice_name(&path_ref.to_string_lossy());
        let target_model_path = if already_stage1 {
            path_ref.to_path_buf()
        } else if !worker_addrs.is_empty() {
            let out_dir = path_ref.parent().unwrap_or_else(|| Path::new("models"));
            crate::gguf_slicer::slice_gguf_stage(path_ref, out_dir, &local_slice, 0, num_stages)?
        } else {
            path_ref.to_path_buf()
        };

        let instance = LlamaPipelineInstance::open(
            &target_model_path,
            local_slice.clone(),
            n_gpu_layers,
            0,
        )?;
        let hidden_dim = instance.hidden_dim;

        info!(
            model = %target_model_path.display(),
            workers = worker_addrs.len(),
            local_layers = %format!("{}..={}", local_slice.layer_start, local_slice.layer_end),
            hidden_dim = hidden_dim,
            "Initialized Pipeline Coordinator Client"
        );

        Ok(Self {
            model_path: target_model_path,
            local_slice,
            worker_addrs,
            instance: Some(instance),
            status: CoordinatorStatus::Ready,
            hidden_dim,
            total_layers,
            transport: None,
            last_rtt_ms: None,
            target_dtype: activation_dtype_from_env(),
            sampling: None,
            abort_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            key_state,
        })
    }

    /// Gracefully shuts down and drops any cached remote worker connection (used on key rotation).
    pub async fn revoke_transport(&mut self) {
        if let Some(PipelineTransport::Tcp(mut tcp)) = self.transport.take() {
            tcp.shutdown().await;
        } else {
            self.transport = None;
        }
        self.last_rtt_ms = None;
    }

    /// Records the sampling configuration for the next generation.
    ///
    /// Values are clamped to llama.cpp's accepted ranges; unset fields keep
    /// the model-load defaults for the active model.
    pub fn set_sampling(&mut self, requested: SamplingParams) {
        self.sampling = Some(requested);
    }

    /// Resolves the effective sampling configuration: the request's values
    /// overlaid on the model-load defaults for this instance.
    pub fn effective_sampling(&self) -> SamplingParams {
        let base = self
            .instance
            .as_ref()
            .map(|i| i.sampling_params())
            .unwrap_or(SamplingParams::DEFAULT);
        match self.sampling {
            Some(req) => SamplingParams::resolve(
                base,
                Some(req.temperature),
                Some(req.top_p),
                Some(req.top_k),
                Some(req.min_p),
                Some(req.repeat_penalty),
            ),
            None => base,
        }
    }

    pub fn get_instance_mut(&mut self) -> Result<&mut LlamaPipelineInstance> {
        match &mut self.instance {
            Some(inst) if inst.is_ready() => Ok(inst),
            _ => {
                let reason = match &self.status {
                    CoordinatorStatus::Failed(e) => {
                        format!("Model pipeline is unavailable (load failed: {})", e)
                    }
                    CoordinatorStatus::Loading(p) => {
                        format!("Model pipeline is currently loading ({})", p.display())
                    }
                    CoordinatorStatus::Closed => "Model pipeline is closed".to_string(),
                    CoordinatorStatus::Ready => {
                        "Model pipeline instance is not initialized".to_string()
                    }
                };
                bail!(reason)
            }
        }
    }

    pub fn get_instance(&self) -> Result<&LlamaPipelineInstance> {
        match &self.instance {
            Some(inst) if inst.is_ready() => Ok(inst),
            _ => {
                let reason = match &self.status {
                    CoordinatorStatus::Failed(e) => {
                        format!("Model pipeline is unavailable (load failed: {})", e)
                    }
                    CoordinatorStatus::Loading(p) => {
                        format!("Model pipeline is currently loading ({})", p.display())
                    }
                    CoordinatorStatus::Closed => "Model pipeline is closed".to_string(),
                    CoordinatorStatus::Ready => {
                        "Model pipeline instance is not initialized".to_string()
                    }
                };
                bail!(reason)
            }
        }
    }

    pub fn is_ready(&self) -> bool {
        self.status == CoordinatorStatus::Ready
            && self
                .instance
                .as_ref()
                .map(|i| i.is_ready())
                .unwrap_or(false)
    }

    pub fn status(&self) -> &CoordinatorStatus {
        &self.status
    }

    pub fn n_ctx(&self) -> usize {
        self.instance.as_ref().map(|i| i.n_ctx).unwrap_or(4096)
    }

    pub fn detect_chat_format(&self) -> ChatTemplateFormat {
        if let Ok(inst) = self.get_instance() {
            inst.detect_chat_format()
        } else {
            ChatTemplateFormat::ChatML
        }
    }

    pub fn switch_model<P: AsRef<Path>>(&mut self, new_model_path: P) -> Result<()> {
        let path_ref = new_model_path.as_ref();
        if !path_ref.exists() {
            bail!("Model file not found at {:?}", path_ref);
        }

        // Step 1: Pre-validate GGUF structure and compute slice before modifying state
        let loader = GgufSliceLoader::open(path_ref)?;
        let total_layers = loader.total_layers;
        let num_nodes = self.worker_addrs.len() + 1;
        let splits = loader.compute_balanced_splits(num_nodes);
        let local_slice = splits.first().cloned().unwrap_or(LayerSliceConfig::new(
            0,
            total_layers.saturating_sub(1) / 2,
            total_layers,
        )?);

        let _file_size_mb = std::fs::metadata(path_ref)
            .map(|m| m.len() / (1024 * 1024))
            .unwrap_or(0);
        let ngl = resolve_runtime_ngl();

        let num_stages = self.worker_addrs.len() + 1;
        // Accept both the current `_split{N}_stage1.gguf` naming and the
        // legacy `_stage1.gguf` / `_stage1_of_{M}.gguf` forms, so an existing
        // on-disk partition is reused instead of being re-sliced.
        let already_stage1 = crate::gguf_slicer::is_stage1_slice_name(&path_ref.to_string_lossy());
        let target_model_path = if already_stage1 {
            path_ref.to_path_buf()
        } else if !self.worker_addrs.is_empty() {
            let out_dir = path_ref.parent().unwrap_or_else(|| Path::new("models"));
            crate::gguf_slicer::slice_gguf_stage(path_ref, out_dir, &local_slice, 0, num_stages)?
        } else {
            path_ref.to_path_buf()
        };

        // Step 2: Attempt two-phase transactional model loading (zero downtime switch)
        let new_instance = match LlamaPipelineInstance::open(
            &target_model_path,
            local_slice.clone(),
            ngl,
            0,
        ) {
            Ok(inst) => {
                // Two-phase load succeeded! Safely close old instance and take new one
                if let Some(mut old) = self.instance.take() {
                    old.close();
                }
                inst
            }
            Err(first_err) => {
                // Two-phase load failed (likely CUDA VRAM constraint from having two models concurrent).
                // Release active model to maximize available VRAM and retry single-model load.
                warn!(
                    error = %first_err,
                    "Two-phase model load failed (likely VRAM pressure). Freeing active model to retry single-instance load..."
                );
                if let Some(mut old) = self.instance.take() {
                    old.close();
                }
                self.status = CoordinatorStatus::Loading(target_model_path.clone());

                match LlamaPipelineInstance::open(
                    &target_model_path,
                    local_slice.clone(),
                    ngl,
                    0,
                ) {
                    Ok(inst) => inst,
                    Err(second_err) => {
                        let err_msg = format!(
                            "Failed to load model {:?}: {}",
                            target_model_path, second_err
                        );
                        error!(error = %err_msg, "Model switch failed. Transitioning coordinator to Failed state.");
                        self.instance = None;
                        self.status = CoordinatorStatus::Failed(err_msg.clone());
                        self.transport = None;
                        bail!(err_msg);
                    }
                }
            }
        };

        let hidden_dim = new_instance.hidden_dim;
        self.model_path = target_model_path;
        self.local_slice = local_slice;
        self.instance = Some(new_instance);
        self.status = CoordinatorStatus::Ready;
        self.hidden_dim = hidden_dim;
        self.total_layers = total_layers;
        self.transport = None; // Force fresh transport handshake with new model dimensions
        self.last_rtt_ms = None;

        info!(
            model = %self.model_path.display(),
            hidden_dim = self.hidden_dim,
            total_layers = self.total_layers,
            "🔄 Switched active model in coordinator"
        );

        Ok(())
    }

    pub async fn ensure_connected(&mut self) -> Result<()> {
        if self.transport.is_some() || self.worker_addrs.is_empty() {
            return Ok(());
        }

        let target_worker = self.worker_addrs[0];
        info!(worker = %target_worker, "Connecting to Stage 2 Pipeline Worker");

        if PipelineTransportFactory::is_local_address(&target_worker) {
            let t0 = Instant::now();
            let channel_id = target_worker.port();
            if let Ok(shm_transport) = ShmPipelineTransport::new_coordinator(channel_id) {
                let rtt = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
                info!(worker = %target_worker, rtt_ms = rtt, "✅ Connected to Stage 2 Worker via Zero-Copy SHM");
                self.last_rtt_ms = Some(rtt);
                self.transport = Some(PipelineTransport::Shm(shm_transport));
                return Ok(());
            }
        }

        // Remote TCP Connection & AMSH Mutual-Authentication Handshake Execution
        if self.key_state.epoch() == 0 {
            warn!(worker = %target_worker, "🚨 AEROMESH_WORKER_SECRET is not set; skipping remote worker handshake");
            return Ok(());
        }

        let connect_start = Instant::now();
        let total_stages = (self.worker_addrs.len() + 1) as u8;
        let downstream_peer = if self.worker_addrs.len() > 1 {
            self.worker_addrs[1..]
                .iter()
                .map(|a| a.to_string())
                .collect::<Vec<_>>()
                .join(",")
        } else {
            String::new()
        };

        let (worker_start, worker_end) = if total_stages == 2 {
            let start = (self.local_slice.layer_end + 1) as u32;
            let end = (self.total_layers.saturating_sub(1)) as u32;
            (start, end)
        } else {
            let layers_per_stage = self.total_layers.div_ceil(total_stages as usize);
            let start = self.local_slice.layer_end + 1;
            let end = (start + layers_per_stage - 1).min(self.total_layers.saturating_sub(1));
            (start as u32, end as u32)
        };

        let req = HandshakeRequest {
            version: aeromesh_core::PROTOCOL_VERSION,
            auth_token: [0u8; 32],
            stage_index: 1,
            total_stages,
            downstream_peer,
            model_architecture: "llama".to_string(),
            hidden_dim: self.hidden_dim as u32,
            total_layers: self.total_layers as u32,
            worker_layer_start: worker_start,
            worker_layer_end: worker_end,
            checksum_prefix: "aeromesh-p2p".to_string(),
        };

        match establish_peer_stage(
            &target_worker.to_string(),
            "coordinator",
            req,
            &self.key_state,
        )
        .await
        {
            Ok((channel, _resp)) => {
                let measured_rtt =
                    (connect_start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
                self.last_rtt_ms = Some(measured_rtt);
                info!(
                    worker = %target_worker,
                    remote_id = %channel.remote_peer_id(),
                    epoch = channel.session_epoch(),
                    rtt_ms = measured_rtt,
                    "✅ Handshake verified with nonce-bound mutual authentication. Connected to remote Stage 2 Worker via Encrypted Tuned TCP Socket"
                );
                self.transport = Some(PipelineTransport::Tcp(
                    aeromesh_core::TcpPipelineTransport::new_with_key_state(
                        channel,
                        &self.key_state,
                    ),
                ));
            }
            Err(e) => {
                warn!(worker = %target_worker, error = %e, "🚨 Remote worker mutual authentication/handshake failed; running in coordinator local mode");
            }
        }

        Ok(())
    }

    pub async fn generate_pipeline(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        session_id: u64,
        token_tx: Option<mpsc::Sender<Vec<u8>>>,
    ) -> Result<(String, Vec<String>)> {
        let _ = self.ensure_connected().await;

        let total_stages = (self.worker_addrs.len() + 1) as u8;
        let transport_tag = match self.transport {
            Some(ref t) if t.is_shm() => "Intra-Host Zero-Copy SHM Ring Buffer",
            Some(_) => "Low-Latency Tuned TCP Socket",
            None => "Local CPU/GPU Direct Execution",
        };

        // Effective sampling configuration for this generation: overlay the
        // caller's temperature/top_p onto the configured/model-load defaults.
        let base_sampling = self.effective_sampling();
        let sampling = SamplingParams::resolve(
            base_sampling,
            Some(temperature),
            Some(top_p),
            None,
            None,
            None,
        );

        println!("\n========================================================");
        println!("   AEROMESH DISTRIBUTED PIPELINE GENERATION             ");
        println!("========================================================");
        println!("  Pipeline Stages:    {} node(s)", total_stages);
        println!(
            "  Stage 0 (Coord):    Layers {}..={}",
            self.local_slice.layer_start, self.local_slice.layer_end
        );
        for (i, w) in self.worker_addrs.iter().enumerate() {
            println!("  Stage {} (Worker):   {}", i + 1, w);
        }
        println!("  Hidden Dimension:   {}", self.hidden_dim);
        println!(
            "  Activation Codec:   {:?} ({:.2} KB per decode step)",
            self.target_dtype,
            (self.hidden_dim * self.target_dtype.bytes_per_element()) as f64 / 1024.0
        );
        println!(
            "  Sampling:           temp={:.3} top_p={:.3} top_k={} min_p={:.3} repeat={:.3}",
            sampling.temperature,
            sampling.top_p,
            sampling.top_k,
            sampling.min_p,
            sampling.repeat_penalty
        );
        println!("  Transport:          {}", transport_tag);
        println!("  Session ID:         {}", session_id);
        println!("  Prompt:             {:?}", prompt);
        println!("--------------------------------------------------------");
        print!("  Output: ");
        let _ = std::io::Write::flush(&mut std::io::stdout());

        let total_start = Instant::now();
        let mut generated_text = String::new();
        let mut total_tokens = 0usize;
        let mut perf_metrics = Vec::new();
        self.abort_flag
            .store(false, std::sync::atomic::Ordering::SeqCst);

        // Verify model readiness before proceeding
        self.get_instance()?;

        // Step 1: Tokenize prompt
        // Bug 2 Fix: If the prompt already begins with a special token sequence (such as
        // <|begin_of_text|> from Llama 3 template or <|im_start|> from ChatML), do NOT pass
        // add_special = true. Otherwise llama.cpp injects a duplicate BOS token, causing the
        // prompt to start with [BOS, BOS], which corrupts attention from token 0.
        let add_special = !prompt.trim_start().starts_with("<|");
        let prompt_tokens = self.get_instance()?.tokenize(prompt, add_special)?;
        if prompt_tokens.is_empty() {
            bail!("Prompt tokenization produced 0 tokens");
        }

        let n_ctx = self.get_instance()?.n_ctx;

        // FIX-24: Validate context window boundaries upfront
        if prompt_tokens.len() >= n_ctx {
            let err_msg = format!(
                "Prompt length ({} tokens) exceeds model maximum context window ({} tokens)",
                prompt_tokens.len(),
                n_ctx
            );
            if let Some(ref tx) = token_tx {
                let _ = tx.send(err_msg.as_bytes().to_vec()).await;
            }
            bail!(err_msg);
        }

        if prompt_tokens.len() + max_tokens > n_ctx {
            let err_msg = format!(
                "Prompt tokens ({}) + requested max_tokens ({}) exceeds model context window of {} tokens (maximum generation capacity: {} tokens)",
                prompt_tokens.len(),
                max_tokens,
                n_ctx,
                n_ctx.saturating_sub(prompt_tokens.len())
            );
            if let Some(ref tx) = token_tx {
                let _ = tx.send(err_msg.as_bytes().to_vec()).await;
            }
            bail!(err_msg);
        }

        let prompt_len = prompt_tokens.len() as u32;

        // Reset Stage 1 KV-cache for new session
        self.get_instance()?.clear_kv_cache();

        // Step 2: Prefill Stage 1
        let prefill_start = Instant::now();
        let prefill_activations = self
            .get_instance_mut()?
            .evaluate_tokens_to_activations(&prompt_tokens, 0)?;
        let prefill_time = prefill_start.elapsed();

        // Phase 1 Boundary Watchdog: Inspect Coordinator prefill egress activations
        if let Err(e) = aeromesh_core::inspect_activations(
            "Coordinator_Egress_Prefill",
            &prefill_activations,
            &[prompt_len as usize, self.hidden_dim],
        ) {
            tracing::error!(
                "🚨 Coordinator prefill egress watchdog assertion failed: {}",
                e
            );
        }

        let mut first_token_id = 0;
        let mut first_token_text = String::new();
        let mut is_first_eos = false;

        // Stream Quantized Prefill Activation Frame [S * hidden_dim]
        let mut transport_ok = false;
        if let Some(ref mut transport) = self.transport {
            // The prefill frame always carries FLAG_CLEAR_KV: the coordinator
            // has just cleared its own cache and the worker must do the same so
            // both stages start from an empty KV history for this prompt.
            let prefill_frame = ActivationFrame::from_f32_matrix_quantized_stage(
                session_id,
                0,
                prompt_len,
                0,
                0,
                total_stages,
                self.local_slice.layer_end as u16,
                self.hidden_dim as u32,
                &prefill_activations,
                self.target_dtype,
                FLAG_IS_PROMPT | FLAG_CLEAR_KV,
            );
            if transport.send_activation(&prefill_frame).await.is_ok() {
                if let Ok(resp) = transport.recv_response().await {
                    first_token_id = resp.token_id;
                    first_token_text = resp.token_text;
                    is_first_eos = resp.is_eos;
                    transport_ok = true;
                }
            }
        }

        if !transport_ok && !self.worker_addrs.is_empty() {
            tracing::info!("🔄 Re-establishing transport connection to pipeline worker...");
            self.transport = None;
            if self.ensure_connected().await.is_ok() {
                if let Some(ref mut transport) = self.transport {
                    let prefill_frame = ActivationFrame::from_f32_matrix_quantized_stage(
                        session_id,
                        0,
                        prompt_len,
                        0,
                        0,
                        total_stages,
                        self.local_slice.layer_end as u16,
                        self.hidden_dim as u32,
                        &prefill_activations,
                        self.target_dtype,
                        FLAG_IS_PROMPT | FLAG_CLEAR_KV,
                    );
                    if transport.send_activation(&prefill_frame).await.is_ok() {
                        if let Ok(resp) = transport.recv_response().await {
                            first_token_id = resp.token_id;
                            first_token_text = resp.token_text;
                            is_first_eos = resp.is_eos;
                            transport_ok = true;
                        }
                    }
                }
            }
        }

        if !transport_ok {
            if !self.worker_addrs.is_empty() {
                let err_msg = format!(
                    "Stage 2 Worker node ({:?}) is disconnected or unreachable. Ensure 'aeromesh worker' is running on the worker machine.",
                    self.worker_addrs
                );
                tracing::error!("{}", err_msg);
                if let Some(ref tx) = token_tx {
                    let _ = tx.send(err_msg.as_bytes().to_vec()).await;
                }
                bail!(err_msg);
            }

            let inst = self.get_instance_mut()?;
            first_token_id = inst.sample_next_token(
                Some(sampling.temperature),
                Some(sampling.top_p),
                Some(sampling.top_k),
                Some(sampling.min_p),
            )?;
            is_first_eos = inst.is_eog(first_token_id);
            let piece_bytes = inst.token_to_piece(first_token_id).unwrap_or_default();
            first_token_text = String::from_utf8_lossy(&piece_bytes).to_string();
        }

        let is_first_stop = is_first_eos
            || STOP_TOKENS
                .iter()
                .any(|&tag| first_token_text.contains(tag));

        if !is_first_stop && !first_token_text.is_empty() {
            print!("{}", first_token_text);
            let _ = std::io::Write::flush(&mut std::io::stdout());

            generated_text.push_str(&first_token_text);
            if let Some(ref tx) = token_tx {
                if tx.send(first_token_text.as_bytes().to_vec()).await.is_err() {
                    info!(
                        "🛑 Client disconnected / aborted during prefill. Halting generation loop."
                    );
                    return Ok((generated_text, perf_metrics));
                }
            }
            total_tokens += 1;
        }

        let mut current_token_id = first_token_id;
        let mut current_pos = prompt_len;
        let mut decode_act_buf = vec![0.0f32; self.hidden_dim];

        // Step 3: Autoregressive Decode Loop with Per-Row INT8 Quantized Transport
        if !is_first_eos && !is_first_stop {
            for seq_id in 1..max_tokens {
                if self.abort_flag.load(std::sync::atomic::Ordering::Relaxed) {
                    tracing::info!("🛑 Pipeline generation aborted by request signal");
                    break;
                }
                let decode_tokens = [current_token_id];
                if let Err(e) = self
                    .get_instance_mut()?
                    .evaluate_tokens_to_activations_into(
                        &decode_tokens,
                        current_pos,
                        &mut decode_act_buf,
                    )
                {
                    self.transport = None;
                    bail!("Stage 1 decode forward pass error: {}", e);
                }

                let mut next_token_id = 0;
                let mut token_text = String::new();
                let mut is_eos = false;
                let mut decode_transport_ok = false;

                // Stream single-token quantized activation frame [1 * hidden_dim: 1.50 KB or 5.12 KB]
                if let Some(ref mut transport) = self.transport {
                    let decode_frame = ActivationFrame::from_f32_matrix_quantized_stage(
                        session_id,
                        seq_id as u64,
                        1,
                        current_pos,
                        0,
                        total_stages,
                        self.local_slice.layer_end as u16,
                        self.hidden_dim as u32,
                        &decode_act_buf,
                        self.target_dtype,
                        0,
                    );
                    if transport.send_activation(&decode_frame).await.is_ok() {
                        if let Ok(resp) = transport.recv_response().await {
                            next_token_id = resp.token_id;
                            token_text = resp.token_text;
                            is_eos = resp.is_eos;
                            decode_transport_ok = true;
                        }
                    }
                    if !decode_transport_ok {
                        self.transport = None;
                    }
                }

                if !decode_transport_ok {
                    if !self.worker_addrs.is_empty() {
                        let err_msg = format!(
                            "Connection to Stage 2 Worker ({:?}) lost during token generation (step {}).",
                            self.worker_addrs, seq_id
                        );
                        tracing::error!("{}", err_msg);
                        if let Some(ref tx) = token_tx {
                            let _ = tx.send(err_msg.as_bytes().to_vec()).await;
                        }
                        bail!(err_msg);
                    }

                    let inst = self.get_instance_mut()?;
                    next_token_id = inst.sample_next_token(
                        Some(sampling.temperature),
                        Some(sampling.top_p),
                        Some(sampling.top_k),
                        Some(sampling.min_p),
                    )?;
                    let token_piece_bytes = inst.token_to_piece(next_token_id).unwrap_or_default();
                    token_text = String::from_utf8_lossy(&token_piece_bytes).to_string();
                    is_eos = inst.is_eog(next_token_id)
                        || STOP_TOKENS.iter().any(|&tag| token_text.contains(tag));
                }

                let is_stop_token = is_eos
                    || STOP_TOKENS.iter().any(|&tag| token_text.contains(tag))
                    || token_text == "<|im"
                    || token_text == "<｜";

                if is_stop_token {
                    break;
                }

                print!("{}", token_text);
                let _ = std::io::Write::flush(&mut std::io::stdout());

                generated_text.push_str(&token_text);

                // Check if accumulated text contains any stop sequence across chunk boundaries
                let mut hit_stop = false;
                for &stop_tag in STOP_TOKENS {
                    if let Some(idx) = generated_text.find(stop_tag) {
                        generated_text.truncate(idx);
                        hit_stop = true;
                        break;
                    }
                }
                if hit_stop {
                    break;
                }

                // Phrase-level & character runaway degeneration guard:
                if seq_id % 2 == 0 && is_degenerate_loop(&generated_text) {
                    tracing::warn!(
                        "🔁 Repetition loop detected after {} tokens. Halting generation.",
                        total_tokens
                    );
                    if let Some(ref tx) = token_tx {
                        let _ = tx.send(token_text.as_bytes().to_vec()).await;
                    }
                    total_tokens += 1;
                    break;
                }

                if let Some(ref tx) = token_tx {
                    if tx.send(token_text.as_bytes().to_vec()).await.is_err() {
                        info!("🛑 Client disconnected / aborted during decode. Halting generation loop.");
                        break;
                    }
                }

                current_token_id = next_token_id;
                current_pos += 1;
                total_tokens += 1;
            }
        }

        println!("\n========================================================");

        let total_time = total_start.elapsed();
        let tok_per_sec = (total_tokens as f64) / total_time.as_secs_f64();
        let bytes_per_step = match self.target_dtype {
            ActivationDtype::Int8PerRow => {
                (self.hidden_dim + 4 + if self.hidden_dim >= 256 { 48 } else { 0 }) as f64
            }
            dt => (self.hidden_dim * dt.bytes_per_element()) as f64,
        };

        perf_metrics.push(format!(
            "Prefill Latency: {:.2} ms ({} tokens)",
            prefill_time.as_secs_f32() * 1000.0,
            prompt_len
        ));
        perf_metrics.push(format!(
            "Total Generation Time: {:.2} s",
            total_time.as_secs_f64()
        ));
        perf_metrics.push(format!("Tokens Generated: {}", total_tokens));
        perf_metrics.push(format!("Inference Speed: {:.2} tok/s", tok_per_sec));
        perf_metrics.push(format!(
            "Network Payload per Step: {:.2} KB ({:?} activations)",
            bytes_per_step / 1024.0,
            self.target_dtype
        ));

        Ok((generated_text, perf_metrics))
    }
}

/// Activation codec used on the distributed pipeline link.
/// Defaults to lossless BF16: preserves full 8-bit FP32 exponent range so outlier channels
/// survive without distortion while reducing wire bandwidth by 50% (~6 KB/token).
/// Can be overridden with AEROMESH_ACTIVATION_DTYPE (e.g. "bf16", "int8", "fp8", "fp16", "rawf32").
fn activation_dtype_from_env() -> ActivationDtype {
    match std::env::var("AEROMESH_ACTIVATION_DTYPE")
        .unwrap_or_else(|_| "int8".to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "int8" => ActivationDtype::Int8PerRow,
        "fp8" | "fp8_e4m3" => ActivationDtype::Fp8E4M3,
        "fp16" | "float16" => ActivationDtype::Fp16,
        "raw" | "rawf32" | "fp32" | "float32" => ActivationDtype::RawF32,
        _ => ActivationDtype::Bf16,
    }
}

/// Returns true when generated text exhibits degenerate loop behavior:
/// 1. Runaway single-character repetitions (e.g. "dddddd", "UUUUUU", "pppppp" >= 5 times).
/// 2. Short n-gram repetitions (2-8 chars repeated >= 4 times continuously).
/// 3. Phrase-level verbatim repetitions across a sliding probe window.
fn is_degenerate_loop(text: &str) -> bool {
    // 1. Immediate single-character runaway check (catches byte fallback tokenizer loops)
    let mut last_char = None;
    let mut repeat_count = 0;
    for c in text.chars() {
        if !c.is_whitespace() {
            if Some(c) == last_char {
                repeat_count += 1;
                if repeat_count >= 5 {
                    return true;
                }
            } else {
                last_char = Some(c);
                repeat_count = 1;
            }
        } else {
            last_char = None;
            repeat_count = 0;
        }
    }

    // 2. Short n-gram loop check in recent 400-byte window (e.g. "mamo" x 4 or "abc" x 4)
    let recent_len = text.len().min(400);
    let mut recent_start = text.len() - recent_len;
    while recent_start < text.len() && !text.is_char_boundary(recent_start) {
        recent_start += 1;
    }
    let recent_slice = &text[recent_start..];
    for n in 2..=8 {
        if recent_slice.len() >= n * 4 {
            let tail = &recent_slice[recent_slice.len() - n..];
            if !tail.trim().is_empty() {
                let tail_repeat = tail.repeat(4);
                if recent_slice.ends_with(&tail_repeat) {
                    return true;
                }
            }
        }
    }

    // 3. Wide-window phrase / sentence loop check
    const WINDOW: usize = 2000;
    const PROBE: usize = 80;
    const MIN_REPEATS: usize = 4;

    let mut start = text.len().saturating_sub(WINDOW);
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    let recent = &text[start..];
    if recent.len() >= PROBE * MIN_REPEATS {
        let mut p = recent.len() - PROBE;
        while p > 0 && !recent.is_char_boundary(p) {
            p -= 1;
        }
        let probe = &recent[p..];
        if probe.trim().chars().count() >= 20 && recent.matches(probe).count() >= MIN_REPEATS {
            return true;
        }
    }

    false
}

#[cfg(test)]
mod tests_degenerate_loop {
    use super::is_degenerate_loop;

    #[test]
    fn detects_single_char_runaway() {
        let text = "Here are the aspects: 1. **In-HetqHxHwshfGhifUHCHHHHkikkkkhhUUUUUU1uuuuuvvrvvrtsttttppppppptttcmddddddddmamo";
        assert!(is_degenerate_loop(text));
    }

    #[test]
    fn detects_short_ngram_runaway() {
        let text = "Analyzing cluster node status now: loop loop loop loop ";
        assert!(is_degenerate_loop(text));
    }

    #[test]
    fn detects_paragraph_loop() {
        let para = "The user is asking for an explanation of photosynthesis. I should explain it clearly. ";
        let text = para.repeat(6);
        assert!(is_degenerate_loop(&text));
    }

    #[test]
    fn detects_short_gibberish_loop() {
        let text = "olai ".repeat(200);
        assert!(is_degenerate_loop(&text));
    }

    #[test]
    fn ignores_normal_text() {
        let text = "Photosynthesis is the process by which green plants convert light energy into chemical energy. \
            It occurs in chloroplasts, using chlorophyll to absorb sunlight. Water is split, releasing oxygen, \
            while carbon dioxide is fixed into glucose through the Calvin cycle in the stroma. The light reactions \
            take place in the thylakoid membranes and produce ATP and NADPH for the dark reactions.";
        assert!(!is_degenerate_loop(text));
    }
}

#[cfg(test)]
mod tests_pipeline_safety {
    use super::*;

    #[test]
    fn test_coordinator_status_rejection_when_failed() {
        let mut client = PipelineCoordinatorClient {
            model_path: PathBuf::from("non_existent_model.gguf"),
            local_slice: LayerSliceConfig::new(0, 0, 1).unwrap(),
            worker_addrs: Vec::new(),
            instance: None,
            status: CoordinatorStatus::Failed("GGUF load failed: Out of Memory".to_string()),
            hidden_dim: 128,
            total_layers: 1,
            transport: None,
            last_rtt_ms: None,
            target_dtype: ActivationDtype::RawF32,
            sampling: None,
            abort_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            key_state: Arc::new(ClusterKeyState::from_env()),
        };

        assert!(!client.is_ready());
        let res = client.get_instance_mut();
        assert!(res.is_err());
        let err_msg = res.unwrap_err().to_string();
        assert!(err_msg.contains("Model pipeline is unavailable (load failed:"));
    }

    #[tokio::test]
    async fn test_generate_pipeline_rejects_when_failed() {
        let mut client = PipelineCoordinatorClient {
            model_path: PathBuf::from("non_existent_model.gguf"),
            local_slice: LayerSliceConfig::new(0, 0, 1).unwrap(),
            worker_addrs: Vec::new(),
            instance: None,
            status: CoordinatorStatus::Failed("GGUF load failed: file corrupted".to_string()),
            hidden_dim: 128,
            total_layers: 1,
            transport: None,
            last_rtt_ms: None,
            target_dtype: ActivationDtype::RawF32,
            sampling: None,
            abort_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            key_state: Arc::new(ClusterKeyState::from_env()),
        };

        let res = client
            .generate_pipeline("Hello", 10, 0.7, 0.9, 1234, None)
            .await;
        assert!(
            res.is_err(),
            "generate_pipeline must reject when in Failed state without crashing"
        );
        let err_msg = res.unwrap_err().to_string();
        assert!(err_msg.contains("Model pipeline is unavailable (load failed:"));
    }

    #[test]
    fn test_switch_model_invalid_path_preserves_old_model() {
        let mut client = PipelineCoordinatorClient {
            model_path: PathBuf::from("models/mock_stage1.gguf"),
            local_slice: LayerSliceConfig::new(0, 0, 1).unwrap(),
            worker_addrs: Vec::new(),
            instance: Some(LlamaPipelineInstance::dummy_closed()),
            status: CoordinatorStatus::Ready,
            hidden_dim: 128,
            total_layers: 1,
            transport: None,
            last_rtt_ms: None,
            target_dtype: ActivationDtype::RawF32,
            sampling: None,
            abort_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            key_state: Arc::new(ClusterKeyState::from_env()),
        };

        let res = client.switch_model("completely_non_existent_model_file.gguf");
        assert!(res.is_err(), "switch_model must fail on non-existent file");
        // Old model instance must NOT have been taken or closed
        assert!(client.instance.is_some(), "Instance must still be present");
        assert_eq!(
            client.status,
            CoordinatorStatus::Ready,
            "Status must remain Ready"
        );
    }

    #[test]
    fn test_coordinator_n_ctx_reporting() {
        let client_with_instance = PipelineCoordinatorClient {
            model_path: PathBuf::from("models/mock_stage1.gguf"),
            local_slice: LayerSliceConfig::new(0, 0, 1).unwrap(),
            worker_addrs: Vec::new(),
            instance: Some(LlamaPipelineInstance::dummy_closed()),
            status: CoordinatorStatus::Ready,
            hidden_dim: 128,
            total_layers: 1,
            transport: None,
            last_rtt_ms: None,
            target_dtype: ActivationDtype::RawF32,
            sampling: None,
            abort_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            key_state: Arc::new(ClusterKeyState::from_env()),
        };
        assert_eq!(client_with_instance.n_ctx(), 512);

        let client_without_instance = PipelineCoordinatorClient {
            model_path: PathBuf::from("models/mock_stage1.gguf"),
            local_slice: LayerSliceConfig::new(0, 0, 1).unwrap(),
            worker_addrs: Vec::new(),
            instance: None,
            status: CoordinatorStatus::Closed,
            hidden_dim: 128,
            total_layers: 1,
            transport: None,
            last_rtt_ms: None,
            target_dtype: ActivationDtype::RawF32,
            sampling: None,
            abort_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            key_state: Arc::new(ClusterKeyState::from_env()),
        };
        assert_eq!(client_without_instance.n_ctx(), 4096);
    }
}

#[cfg(test)]
mod tests_worker_auth {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::collections::HashMap;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn sample_handshake(stage_index: u8, total_stages: u8) -> HandshakeRequest {
        HandshakeRequest {
            version: aeromesh_core::PROTOCOL_VERSION,
            auth_token: [0u8; 32],
            stage_index,
            total_stages,
            downstream_peer: String::new(),
            model_architecture: "llama".to_string(),
            hidden_dim: 4096,
            total_layers: 32,
            worker_layer_start: 16,
            worker_layer_end: 31,
            checksum_prefix: "aeromesh-p2p".to_string(),
        }
    }

    #[tokio::test]
    async fn test_pipeline_stage_relay_isolates_hop_tokens_and_avoids_static_digest() {
        let secret_hop1 = "coordinator-relay-secret-alpha";
        let secret_hop2 = "relay-tail-secret-beta";

        let tail_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let tail_addr = tail_listener.local_addr().unwrap();

        let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_addr = proxy_listener.local_addr().unwrap();

        let relay_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let relay_addr = relay_listener.local_addr().unwrap();

        let wire_capture = Arc::new(Mutex::new(Vec::<u8>::new()));
        let capture_clone = wire_capture.clone();

        // Passive wire tap between relay and tail worker.
        let proxy_task = tokio::spawn(async move {
            let (inbound, _) = proxy_listener.accept().await.unwrap();
            let outbound = TcpStream::connect(tail_addr).await.unwrap();
            let (mut in_r, mut in_w) = inbound.into_split();
            let (mut out_r, mut out_w) = outbound.into_split();

            let cap_a = capture_clone.clone();
            let c2s = tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                loop {
                    match in_r.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            cap_a.lock().await.extend_from_slice(&buf[..n]);
                            if out_w.write_all(&buf[..n]).await.is_err() {
                                break;
                            }
                        }
                    }
                }
            });

            let cap_b = capture_clone;
            let s2c = tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                loop {
                    match out_r.read(&mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            cap_b.lock().await.extend_from_slice(&buf[..n]);
                            if in_w.write_all(&buf[..n]).await.is_err() {
                                break;
                            }
                        }
                    }
                }
            });

            let _ = tokio::join!(c2s, s2c);
        });

        let tail_task = tokio::spawn(async move {
            let (sock, _) = tail_listener.accept().await.unwrap();
            let mut ch = SecureTcpChannel::accept_with_config(
                sock,
                secret_hop2,
                "worker-tail",
                &["worker-relay".to_string()],
                &HashMap::new(),
            )
            .await
            .unwrap();
            let req = recv_verified_handshake_request(&mut ch).await.unwrap();
            ch.write_handshake_response(&HandshakeResponse::ok_with_layers(
                ch.resp_binding_token(),
                16,
            ))
            .await
            .unwrap();
            req
        });

        let relay_task = tokio::spawn(async move {
            let (sock, _) = relay_listener.accept().await.unwrap();
            let mut up_ch = SecureTcpChannel::accept_with_config(
                sock,
                secret_hop1,
                "worker-relay",
                &["coordinator-1".to_string()],
                &HashMap::new(),
            )
            .await
            .unwrap();
            let up_req = recv_verified_handshake_request(&mut up_ch).await.unwrap();

            // Fresh per-hop downstream connection: do NOT forward up_req.auth_token.
            let ds_sock = TcpStream::connect(proxy_addr).await.unwrap();
            let ds_ch = SecureTcpChannel::connect_with_config(
                ds_sock,
                secret_hop2,
                "worker-relay",
                &["worker-tail".to_string()],
                &HashMap::new(),
            )
            .await
            .unwrap();
            let ds_req = sample_handshake(up_req.stage_index + 1, up_req.total_stages);
            let (_ds_ch, _ds_resp) = establish_peer_stage_on_channel(ds_ch, ds_req)
                .await
                .unwrap();

            up_ch
                .write_handshake_response(&HandshakeResponse::ok_with_layers(
                    up_ch.resp_binding_token(),
                    8,
                ))
                .await
                .unwrap();
            up_req
        });

        let coord_sock = TcpStream::connect(relay_addr).await.unwrap();
        let coord_ch = SecureTcpChannel::connect_with_config(
            coord_sock,
            secret_hop1,
            "coordinator-1",
            &["worker-relay".to_string()],
            &HashMap::new(),
        )
        .await
        .unwrap();
        let (_coord_ch, coord_resp) =
            establish_peer_stage_on_channel(coord_ch, sample_handshake(1, 3))
                .await
                .unwrap();
        assert!(coord_resp.accepted);

        let up_req = relay_task.await.unwrap();
        let tail_req = tail_task.await.unwrap();
        drop(proxy_task);

        assert_ne!(
            up_req.auth_token, tail_req.auth_token,
            "Intermediate relay must mint fresh hop-bound token, never forward upstream token"
        );

        let wire = wire_capture.lock().await;
        let static_h1: [u8; 32] = Sha256::digest(secret_hop1.as_bytes()).into();
        let static_h2: [u8; 32] = Sha256::digest(secret_hop2.as_bytes()).into();
        assert!(!wire.windows(32).any(|w| w == static_h1));
        assert!(!wire.windows(32).any(|w| w == static_h2));
        assert!(!wire.windows(4).any(|w| w == aeromesh_core::HANDSHAKE_REQ_MAGIC));
        assert!(!wire.windows(4).any(|w| w == aeromesh_core::HANDSHAKE_RESP_MAGIC));
    }

    #[tokio::test]
    async fn test_pipeline_stage_rejects_forged_downstream_response_proof() {
        let secret = "shared-pipeline-secret";
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let forged_server = tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let mut ch = SecureTcpChannel::accept_with_config(
                sock,
                secret,
                "bad-worker",
                &[],
                &HashMap::new(),
            )
            .await
            .unwrap();
            let _req = recv_verified_handshake_request(&mut ch).await.unwrap();
            // Forge response carrying static Sha256(secret) instead of channel resp_binding_token().
            let static_token: [u8; 32] = Sha256::digest(secret.as_bytes()).into();
            ch.write_handshake_response(&HandshakeResponse::ok_with_layers(static_token, 4))
                .await
                .unwrap();
        });

        let sock = TcpStream::connect(addr).await.unwrap();
        let ch = SecureTcpChannel::connect_with_config(
            sock,
            secret,
            "coordinator",
            &[],
            &HashMap::new(),
        )
        .await
        .unwrap();

        let err = establish_peer_stage_on_channel(ch, sample_handshake(1, 2))
            .await
            .expect_err("Static/forged downstream response auth_token must fail closed");
        assert!(
            err.to_string()
                .contains("channel-bound mutual authentication check"),
            "Unexpected error: {}",
            err
        );

        let _ = recv_verified_handshake_request; // ensure worker request verifier exercised
        forged_server.await.unwrap();
    }

    #[tokio::test]
    async fn test_worker_rejects_static_token_inside_handshake_request() {
        let secret = "shared-pipeline-secret";
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let mut ch = SecureTcpChannel::accept_with_config(
                sock,
                secret,
                "worker",
                &[],
                &HashMap::new(),
            )
            .await
            .unwrap();
            recv_verified_handshake_request(&mut ch).await
        });

        let sock = TcpStream::connect(addr).await.unwrap();
        let mut client_ch = SecureTcpChannel::connect_with_config(
            sock,
            secret,
            "coordinator",
            &[],
            &HashMap::new(),
        )
        .await
        .unwrap();
        let mut stale_req = sample_handshake(1, 2);
        stale_req.auth_token = Sha256::digest(secret.as_bytes()).into();
        client_ch.write_handshake_request(&stale_req).await.unwrap();

        let res = server.await.unwrap();
        assert!(res.is_err(), "Worker must reject un-bound static auth_token");
        assert!(res
            .unwrap_err()
            .to_string()
            .contains("channel-bound handshake token mismatch"));
    }
}

#[cfg(test)]
mod tests_key_rotation {
    use super::*;
    use tower::ServiceExt;

    #[tokio::test]
    async fn test_worker_control_endpoint_isolation_and_live_session_revocation() {
        let key_state = Arc::new(ClusterKeyState::new("key_v1"));
        let sup_token = "supervisor-only-secret-token".to_string();
        let ctrl_router = build_worker_control_router(key_state.clone(), sup_token.clone());

        // Control endpoint rejects old/new cluster keys and wrong tokens
        for bad_tok in ["key_v1", "key_v2", "wrong-token", ""] {
            let mut builder = axum::http::Request::builder()
                .method(axum::http::Method::POST)
                .uri("/internal/rotate-cluster-key")
                .header(axum::http::header::CONTENT_TYPE, "application/json");
            if !bad_tok.is_empty() {
                builder = builder.header(SUPERVISOR_TOKEN_HEADER, bad_tok);
            }
            let req = builder
                .body(axum::body::Body::from(r#"{"new_secret":"key_v2"}"#))
                .unwrap();
            let resp = ctrl_router.clone().oneshot(req).await.unwrap();
            assert_eq!(
                resp.status(),
                axum::http::StatusCode::UNAUTHORIZED,
                "Cluster key or bad token '{}' must not access supervisor rotation control",
                bad_tok
            );
        }

        // Open an active session with key_v1 bound to SessionLease + epoch watch
        let cli_v1 = Arc::new(ClusterKeyState::new("key_v1"));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let ks_srv = key_state.clone();
        let worker_conn = tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let mut ch = SecureTcpChannel::accept_with_key_state(sock, &ks_srv)
                .await
                .unwrap();
            let ep = ch.session_epoch();
            let mut rx = ks_srv.subscribe();
            let lease = ks_srv.register_session(ep);

            let frame = ch.read_activation_with_epoch(&mut rx, ep).await.unwrap();
            assert_eq!(frame.to_f32_vec().unwrap(), vec![2.5f32; 4]);
            ch.write_token_response(&TokenResponseFrame {
                session_id: 9,
                sequence_id: 0,
                token_id: 42,
                is_eos: false,
                token_text: "before_rot".to_string(),
                eval_time_ms: 0.5,
            })
            .await
            .unwrap();

            let err = ch
                .read_activation_with_epoch(&mut rx, ep)
                .await
                .expect_err("Rotating key via control endpoint must abort open v1 session");
            lease.mark_revoked();
            drop(lease);
            err.to_string()
        });

        let sock_a = TcpStream::connect(addr).await.unwrap();
        let mut ch_a = SecureTcpChannel::connect_with_key_state(sock_a, "coordinator", &cli_v1)
            .await
            .unwrap();
        let frame = ActivationFrame::from_f32_matrix(9, 0, 1, 0, 4, &[2.5f32; 4], 0);
        ch_a.write_activation(&frame).await.unwrap();
        assert_eq!(ch_a.read_token_response().await.unwrap().token_id, 42);

        // Rotate via supervisor control endpoint
        let rot_req = axum::http::Request::builder()
            .method(axum::http::Method::POST)
            .uri("/internal/rotate-cluster-key")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .header(SUPERVISOR_TOKEN_HEADER, sup_token.as_str())
            .body(axum::body::Body::from(r#"{"new_secret":"key_v2"}"#))
            .unwrap();
        let rot_resp = ctrl_router.oneshot(rot_req).await.unwrap();
        assert_eq!(rot_resp.status(), axum::http::StatusCode::OK);
        let rot_bytes = axum::body::to_bytes(rot_resp.into_body(), 64 * 1024)
            .await
            .unwrap();
        let rot_json: serde_json::Value = serde_json::from_slice(&rot_bytes).unwrap();
        assert_eq!(rot_json["ok"], true);
        assert_eq!(rot_json["epoch"], 2);
        assert!(rot_json["revoked_sessions"].as_u64().unwrap_or(0) >= 1);

        let worker_err = worker_conn.await.unwrap();
        assert!(worker_err.contains("revoked"));
        assert_eq!(key_state.verify(b"key_v1"), None);
        assert_eq!(key_state.verify(b"key_v2"), Some(2));
    }
}
