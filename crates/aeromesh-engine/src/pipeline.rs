use anyhow::{bail, ensure, Context, Result};
use std::net::{IpAddr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, Mutex, OwnedSemaphorePermit, Semaphore};
use tracing::{error, info, warn};

use aeromesh_core::{
    build_hop_transcript, compute_hop_resp_proof, constant_time_eq, fill_random_bytes,
    format_hop_spec, overlay_only_pipeline_enabled, parse_hop_spec, resolve_local_peer_id,
    verify_hop_init_proof, wait_for_epoch_advance, ActivationDtype, ActivationFrame,
    AuthenticatedHopChannel, ClusterKeyState, HandshakeRequest, HandshakeResponse, HopAuthContext,
    PipelineTransport, SecretBytes, SecureTcpChannel, SessionLease, TokenResponseFrame,
    FLAG_CLEAR_KV, FLAG_IS_PROMPT, HOP_PROTOCOL_VERSION,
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

/// Maximum number of unauthenticated peer connections a worker TCP listener
/// services at once. Additional connections are dropped before a task is spawned.
const MAX_PENDING_WORKER_HANDSHAKES: usize = 16;

/// One deadline for both inbound authentication phases: the AMSH handshake and
/// verification of the encrypted hop request.
const WORKER_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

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

/// An accepted socket that holds one pre-authentication admission slot.
///
/// The permit is released when this value is dropped, so every rejection,
/// timeout, disconnect, and task cancellation returns the slot by ownership.
struct PendingWorkerConnection {
    socket: TcpStream,
    peer_addr: SocketAddr,
    permit: OwnedSemaphorePermit,
    deadline: tokio::time::Instant,
}

impl PendingWorkerConnection {
    /// Attempts to reserve an admission slot without waiting.
    ///
    /// Returns `None` when the listener is already servicing the maximum number
    /// of pending handshakes; the caller drops the socket and keeps accepting.
    fn try_admit(
        socket: TcpStream,
        peer_addr: SocketAddr,
        semaphore: &Arc<Semaphore>,
        timeout: Duration,
    ) -> Option<Self> {
        let permit = semaphore.clone().try_acquire_owned().ok()?;
        Some(Self {
            socket,
            peer_addr,
            permit,
            deadline: tokio::time::Instant::now() + timeout,
        })
    }

    fn socket(&self) -> &TcpStream {
        &self.socket
    }

    fn peer_addr(&self) -> SocketAddr {
        self.peer_addr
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

        let instance =
            LlamaPipelineInstance::open(&target_model_path, slice_config.clone(), n_gpu_layers, 0)?;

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
            "⚡ AeroMesh Pipeline Worker listening for authenticated coordinator activations (TCP)"
        );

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

        let pending_admission = Arc::new(Semaphore::new(MAX_PENDING_WORKER_HANDSHAKES));

        loop {
            let (socket, peer_addr) = listener.accept().await?;
            let Some(pending) = PendingWorkerConnection::try_admit(
                socket,
                peer_addr,
                &pending_admission,
                WORKER_HANDSHAKE_TIMEOUT,
            ) else {
                warn!(
                    peer = %peer_addr,
                    limit = MAX_PENDING_WORKER_HANDSHAKES,
                    "🚨 Rejected pipeline peer: pending handshake admission limit reached"
                );
                continue;
            };

            aeromesh_core::TcpPipelineTransport::configure_low_latency_stream(pending.socket());
            let instance_clone = self.instance.clone();
            let slice_clone = self.slice_config.clone();
            let key_state_clone = self.key_state.clone();

            tokio::spawn(async move {
                if let Err(e) = handle_coordinator_connection(
                    pending,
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

async fn reject_and_close(channel: &mut SecureTcpChannel, msg: impl Into<String>) {
    let resp = HandshakeResponse::reject(msg);
    let _ = channel.write_handshake_response(&resp).await;
    channel.shutdown().await;
}

async fn recv_verified_hop_request(
    channel: &mut SecureTcpChannel,
    key_state: &ClusterKeyState,
    expected_local_peer_id: &str,
) -> Result<(HandshakeRequest, HopAuthContext, String)> {
    let req = channel.read_handshake_request().await?;
    ensure!(
        req.hop_protocol_version == HOP_PROTOCOL_VERSION,
        "unsupported_hop_protocol: expected hop_protocol_version {}, got {}",
        HOP_PROTOCOL_VERSION,
        req.hop_protocol_version
    );
    ensure!(
        !req.expected_responder_peer_id.trim().is_empty(),
        "Hop handshake rejected: expected_responder_peer_id must not be empty"
    );
    ensure!(
        req.expected_responder_peer_id == expected_local_peer_id,
        "Hop identity mismatch: request intended for peer '{}', local peer is '{}'",
        req.expected_responder_peer_id,
        expected_local_peer_id
    );
    ensure!(
        req.initiator_peer_id == channel.remote_peer_id(),
        "Hop initiator mismatch: request '{}' != AMSH '{}'",
        req.initiator_peer_id,
        channel.remote_peer_id()
    );

    let (active_secret, _) = key_state.resolve_secret_for_peer(channel.remote_peer_id())?;
    let ctx = HopAuthContext {
        session_id: req.session_id,
        hop_index: req.hop_index,
        initiator_peer_id: req.initiator_peer_id.clone(),
        expected_responder_peer_id: expected_local_peer_id.to_string(),
        canonical_target_addr: req.canonical_target_addr.clone(),
        layer_start: req.worker_layer_start,
        layer_end: req.worker_layer_end,
        key_epoch: channel.session_epoch(),
    };
    ensure!(
        verify_hop_init_proof(
            &active_secret,
            &ctx,
            &channel.req_binding_token(),
            &req.initiator_nonce,
            &req.auth_token,
        ),
        "Authentication failed: hop-bound handshake init proof mismatch"
    );
    Ok((req, ctx, active_secret))
}

async fn send_verified_hop_response_and_rekey(
    channel: &mut SecureTcpChannel,
    ctx: &HopAuthContext,
    active_secret: &str,
    local_peer_id: &str,
    initiator_nonce: [u8; 32],
    worker_layer_count: u32,
) -> Result<()> {
    let mut responder_nonce = [0u8; 32];
    fill_random_bytes(&mut responder_nonce)?;
    let resp_proof = compute_hop_resp_proof(
        active_secret,
        ctx,
        &channel.resp_binding_token(),
        &initiator_nonce,
        &responder_nonce,
    );
    let resp = HandshakeResponse::ok_hop(
        local_peer_id,
        initiator_nonce,
        responder_nonce,
        resp_proof,
        channel.resp_binding_token(),
        worker_layer_count,
    );
    channel.write_handshake_response(&resp).await?;

    let hop_tr = build_hop_transcript(
        ctx,
        &channel.resp_binding_token(),
        &initiator_nonce,
        &responder_nonce,
    );
    channel.rekey_for_hop(active_secret, &hop_tr);
    Ok(())
}

/// Shared outbound verified hop establishment helper used identically by both
/// the Coordinator (hop 0) and Intermediate Relays (hop k > 0).
async fn connect_authenticated_next_hop(
    target_addr: &str,
    expected_responder_peer_id: &str,
    req: HandshakeRequest,
    local_role: &str,
    key_state: &Arc<ClusterKeyState>,
    overlay_only: bool,
) -> Result<(AuthenticatedHopChannel, HandshakeResponse)> {
    let hop_idx = req.hop_index;
    let (hop_ch, resp) = AuthenticatedHopChannel::establish_verified(
        target_addr,
        expected_responder_peer_id,
        req,
        local_role,
        key_state,
        overlay_only,
    )
    .await?;
    info!(
        hop_index = hop_idx,
        downstream_peer_id = %hop_ch.responder_peer_id(),
        target = %hop_ch.hop_context().canonical_target_addr,
        transport_scope = hop_ch.transport_scope(),
        epoch = hop_ch.session_epoch(),
        "✅ Verified per-hop mutual authentication & identity binding"
    );
    Ok((hop_ch, resp))
}

/// Material produced by the inbound authentication phase, before any model or
/// downstream work begins. Holding this value keeps the authenticated channel
/// and its `SessionLease` alive.
struct VerifiedWorkerHandshake {
    channel: SecureTcpChannel,
    session_lease: SessionLease,
    epoch_rx: tokio::sync::watch::Receiver<u64>,
    session_epoch: u64,
    req: HandshakeRequest,
    hop_ctx: HopAuthContext,
    active_secret: String,
}

/// Runs the inbound authentication phase under the connection's single
/// admission deadline. The pending slot is released once the peer's hop proof
/// verifies, and by ownership on every rejection, timeout, or cancellation.
async fn verify_worker_preauth(
    pending: PendingWorkerConnection,
    key_state: &Arc<ClusterKeyState>,
    local_worker_id: &str,
) -> Result<VerifiedWorkerHandshake> {
    let PendingWorkerConnection {
        socket,
        peer_addr,
        permit,
        deadline,
    } = pending;

    // Phase 1: AMSH mutual authentication against live ClusterKeyState.
    let mut channel = match tokio::time::timeout_at(
        deadline,
        SecureTcpChannel::accept_with_key_state(socket, key_state),
    )
    .await
    {
        Ok(Ok(ch)) => ch,
        Ok(Err(e)) => bail!("AMSH mutual authentication failed: {e}"),
        Err(_) => bail!("AMSH mutual authentication timed out"),
    };

    let session_epoch = channel.session_epoch();
    let mut epoch_rx = key_state.subscribe();
    let session_lease: SessionLease = key_state.register_session(session_epoch);

    // Phase 2: verify the encrypted hop request against the same deadline.
    let hop = tokio::select! {
        biased;
        _ = wait_for_epoch_advance(&mut epoch_rx, session_epoch) => {
            session_lease.mark_revoked();
            let _ = tokio::time::timeout_at(deadline, channel.shutdown()).await;
            bail!("Session revoked by cluster key rotation during handshake");
        }
        res = tokio::time::timeout_at(
            deadline,
            recv_verified_hop_request(&mut channel, key_state, local_worker_id),
        ) => match res {
            Ok(Ok(v)) => Ok(v),
            Ok(Err(e)) => Err(e),
            Err(_) => Err(anyhow::anyhow!("Handshake request timeout")),
        },
    };

    let (req, hop_ctx, active_secret) = match hop {
        Ok(v) => v,
        Err(e) => {
            warn!(peer = %peer_addr, error = %e, "🚨 Rejected encrypted HandshakeRequest");
            // Keep the rejection write inside the admission deadline; if it
            // cannot complete in time the channel is dropped on return.
            let _ =
                tokio::time::timeout_at(deadline, reject_and_close(&mut channel, e.to_string()))
                    .await;
            return Err(e);
        }
    };

    // Hand off only a current epoch and an unexpired admission deadline.
    ensure!(
        *epoch_rx.borrow() == session_epoch,
        "Session revoked by cluster key rotation during handshake"
    );
    ensure!(
        tokio::time::Instant::now() < deadline,
        "Handshake deadline expired before verification completed"
    );

    // The peer is authenticated; the permit bounds pending handshakes only.
    drop(permit);

    Ok(VerifiedWorkerHandshake {
        channel,
        session_lease,
        epoch_rx,
        session_epoch,
        req,
        hop_ctx,
        active_secret,
    })
}

async fn handle_coordinator_connection(
    pending: PendingWorkerConnection,
    instance: Arc<Mutex<LlamaPipelineInstance>>,
    slice_config: LayerSliceConfig,
    key_state: Arc<ClusterKeyState>,
) -> Result<()> {
    let peer_addr = pending.peer_addr();
    let local_worker_id = resolve_local_peer_id("worker");

    // Step 1: Authenticate both inbound phases under one admission deadline.
    let VerifiedWorkerHandshake {
        mut channel,
        session_lease,
        mut epoch_rx,
        session_epoch,
        req,
        hop_ctx,
        active_secret,
    } = match verify_worker_preauth(pending, &key_state, &local_worker_id).await {
        Ok(verified) => verified,
        Err(e) => {
            warn!(peer = %peer_addr, error = %e, "🚨 Rejected pipeline peer during pre-authentication");
            return Ok(());
        }
    };

    let mut current_slice = slice_config.clone();
    let mut downstream_channel: Option<AuthenticatedHopChannel> = None;
    let mut downstream_peer_str = String::new();
    let current_stage_index: u8 = req.stage_index;
    let current_total_stages: u8 = req.total_stages;

    {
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
                    reject_and_close(
                        &mut channel,
                        format!("Worker failed to hot-swap model: {}", e),
                    )
                    .await;
                    return Ok(());
                }
            }
        }
        drop(inst);

        // Connect downstream over a fresh destination-bound mutually-authenticated hop channel.
        if !req.downstream_peer.is_empty() {
            let peer_parts: Vec<&str> = req
                .downstream_peer
                .split(',')
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .collect();
            if !peer_parts.is_empty() {
                let (expected_next_peer_id, next_peer_addr) = match parse_hop_spec(peer_parts[0]) {
                    Ok(v) => v,
                    Err(e) => {
                        warn!(raw_hop = peer_parts[0], error = %e, "Rejected unattributed downstream hop specification");
                        reject_and_close(
                            &mut channel,
                            format!("downstream_peer_auth_failed: {}", e),
                        )
                        .await;
                        return Ok(());
                    }
                };
                let remaining_peers = peer_parts[1..].join(",");
                let next_hop_index = req.hop_index.saturating_add(1);
                info!(
                    current_stage = req.stage_index,
                    hop_index = next_hop_index,
                    expected_peer = expected_next_peer_id,
                    next_peer = next_peer_addr,
                    remaining = %remaining_peers,
                    "🔗 Intermediate Stage Worker: Authenticating downstream hop..."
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
                    hop_protocol_version: HOP_PROTOCOL_VERSION,
                    session_id: req.session_id,
                    hop_index: next_hop_index,
                    initiator_peer_id: local_worker_id.clone(),
                    expected_responder_peer_id: expected_next_peer_id.to_string(),
                    canonical_target_addr: next_peer_addr.to_string(),
                    initiator_nonce: [0u8; 32],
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

                let overlay_only = overlay_only_pipeline_enabled();
                let relay_outcome = tokio::select! {
                    biased;
                    _ = wait_for_epoch_advance(&mut epoch_rx, session_epoch) => {
                        session_lease.mark_revoked();
                        channel.shutdown().await;
                        return Ok(());
                    }
                    res = connect_authenticated_next_hop(
                        next_peer_addr,
                        expected_next_peer_id,
                        downstream_req,
                        "worker",
                        &key_state,
                        overlay_only,
                    ) => res,
                };

                match relay_outcome {
                    Ok((ds_ch, _)) => {
                        downstream_peer_str =
                            format_hop_spec(ds_ch.responder_peer_id(), next_peer_addr);
                        downstream_channel = Some(ds_ch);
                    }
                    Err(e) => {
                        warn!(next_peer = next_peer_addr, expected_id = expected_next_peer_id, error = %e, "Downstream peer authentication failed");
                        let msg = if e.to_string().contains("downstream_peer_auth_failed") {
                            e.to_string()
                        } else {
                            format!("downstream_peer_auth_failed: {}", e)
                        };
                        reject_and_close(&mut channel, msg).await;
                        return Ok(());
                    }
                }
            }
        }

        if let Err(e) = send_verified_hop_response_and_rekey(
            &mut channel,
            &hop_ctx,
            &active_secret,
            &local_worker_id,
            req.initiator_nonce,
            current_slice.layer_count() as u32,
        )
        .await
        {
            warn!(peer = %peer_addr, error = %e, "Failed sending verified hop response");
            if let Some(ref mut ds) = downstream_channel {
                ds.shutdown().await;
            }
            channel.shutdown().await;
            return Ok(());
        }
        info!(peer = %peer_addr, "✅ Handshake accepted. Ready for per-hop AEAD activation stream.");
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
            ds.send_activation(&next_frame).await?;

            // Await encrypted TokenResponseFrame from downstream (aborts on rotation)
            let token_resp = tokio::select! {
                biased;
                _ = wait_for_epoch_advance(&mut epoch_rx, session_epoch) => {
                    session_lease.mark_revoked();
                    ds.shutdown().await;
                    channel.shutdown().await;
                    bail!("Session revoked by cluster key rotation");
                }
                res = ds.recv_token_response() => match res {
                    Ok(r) => r,
                    Err(e) => {
                        ds.shutdown().await;
                        channel.shutdown().await;
                        return Err(e);
                    }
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

/// Model operations the attached local worker needs. Implemented by the native
/// llama.cpp instance in production and by a recording fake in unit tests.
pub(crate) trait AttachedWorkerModel: Send {
    fn hidden_dim(&self) -> usize;
    fn hot_swap_for_frame(&mut self, frame: &ActivationFrame) -> Result<()>;
    fn clear_kv_cache(&self);
    fn evaluate_logits(&mut self, activations: &[f32], seq_len: u32, start_pos: u32) -> Result<()>;
    fn sample_token(&mut self) -> Result<i32>;
    fn token_piece(&self, token: i32) -> Result<Vec<u8>>;
    fn is_end_of_generation(&self, token: i32) -> bool;
}

impl AttachedWorkerModel for LlamaPipelineInstance {
    fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    fn hot_swap_for_frame(&mut self, frame: &ActivationFrame) -> Result<()> {
        let slice = self.slice_config.clone();
        hot_swap_worker_model_stage(
            self,
            frame.header.hidden_dim,
            slice.layer_start,
            slice.layer_end,
            1,
            2,
        )?;
        Ok(())
    }

    fn clear_kv_cache(&self) {
        LlamaPipelineInstance::clear_kv_cache(self);
    }

    fn evaluate_logits(&mut self, activations: &[f32], seq_len: u32, start_pos: u32) -> Result<()> {
        self.evaluate_activations_to_logits(activations, seq_len, start_pos)
    }

    fn sample_token(&mut self) -> Result<i32> {
        self.sample_next_token(None, None, None, None)
    }

    fn token_piece(&self, token: i32) -> Result<Vec<u8>> {
        self.token_to_piece(token)
    }

    fn is_end_of_generation(&self, token: i32) -> bool {
        self.is_eog(token)
    }
}

pub(crate) struct LocalMeshWorker<M: AttachedWorkerModel = LlamaPipelineInstance> {
    instance: Arc<Mutex<M>>,
    model_path: PathBuf,
    gpu_layers: i32,
    /// Session whose KV state is currently loaded in this worker. `None` forces
    /// the first frame to reset the cache even when it is session `0`.
    active_session_id: std::sync::Mutex<Option<u64>>,
}

impl LocalMeshWorker<LlamaPipelineInstance> {
    pub(crate) fn new(
        instance: Arc<Mutex<LlamaPipelineInstance>>,
        model_path: PathBuf,
        gpu_layers: i32,
    ) -> Self {
        Self {
            instance,
            model_path,
            gpu_layers,
            active_session_id: std::sync::Mutex::new(None),
        }
    }
}

impl<M: AttachedWorkerModel> LocalMeshWorker<M> {
    /// Evaluates one typed activation frame against the attached model under its
    /// existing lock and returns the terminal-stage token response.
    pub(crate) async fn evaluate_activation(
        &self,
        frame: &ActivationFrame,
    ) -> Result<TokenResponseFrame> {
        let seq_len = frame.header.sequence_length.max(1);
        let start_pos = frame.header.token_position;
        let seq_id = frame.header.sequence_id;
        let hidden_dim = frame.header.hidden_dim as usize;

        let total_elements = (seq_len as usize).checked_mul(hidden_dim).ok_or_else(|| {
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

        let start_time = Instant::now();
        let mut model = self.instance.lock().await;

        if hidden_dim != model.hidden_dim() {
            info!(
                worker_dim = model.hidden_dim(),
                incoming_dim = frame.header.hidden_dim,
                "🔄 Dynamic model dimension mismatch in attached local worker. Hot-swapping..."
            );
            model.hot_swap_for_frame(frame)?;
        }

        let mut active = self
            .active_session_id
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if *active != Some(frame.header.session_id) || frame.header.has_flag(FLAG_CLEAR_KV) {
            info!(
                session_id = frame.header.session_id,
                prev_session = ?*active,
                "🧹 Resetting attached worker KV-cache for new session"
            );
            model.clear_kv_cache();
            *active = Some(frame.header.session_id);
        }
        drop(active);

        let mut dequant_buf = vec![0.0f32; total_elements];
        frame.dequantize_into(&mut dequant_buf)?;

        if seq_id == 0 {
            if let Err(e) = aeromesh_core::inspect_activations(
                "Worker_Ingress_Prefill",
                &dequant_buf,
                &[seq_len as usize, hidden_dim],
            ) {
                error!(
                    "🚨 Attached worker ingress watchdog assertion failed: {}",
                    e
                );
            }
        }

        model.evaluate_logits(&dequant_buf, seq_len, start_pos)?;
        let eval_time_ms = start_time.elapsed().as_secs_f32() * 1000.0;

        // The attached terminal stage owns sampling with the defaults chosen at
        // model load; typed activation frames carry no per-request sampling.
        let next_token_id = model.sample_token()?;
        let piece_bytes = model.token_piece(next_token_id).unwrap_or_default();
        let token_text = String::from_utf8_lossy(&piece_bytes).to_string();
        let is_eos = model.is_end_of_generation(next_token_id)
            || STOP_TOKENS.iter().any(|&tag| token_text.contains(tag));

        Ok(TokenResponseFrame {
            session_id: frame.header.session_id,
            sequence_id: seq_id,
            token_id: next_token_id,
            is_eos,
            token_text,
            eval_time_ms,
        })
    }

    fn reset_session_tracking(&self) {
        match self.active_session_id.lock() {
            Ok(mut active) => *active = None,
            Err(poisoned) => *poisoned.into_inner() = None,
        }
    }
}

pub struct PipelineCoordinatorClient {
    pub model_path: PathBuf,
    pub local_slice: LayerSliceConfig,
    pub worker_addrs: Vec<SocketAddr>,
    pub worker_peer_ids: Vec<String>,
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
    pub(crate) local_worker: Option<LocalMeshWorker>,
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
        Self::new_with_hops_and_key_state(
            model_path,
            worker_addrs,
            Vec::new(),
            custom_slice,
            n_gpu_layers,
            key_state,
        )
    }

    pub fn new_with_hops_and_key_state<P: AsRef<Path>>(
        model_path: P,
        worker_addrs: Vec<SocketAddr>,
        worker_peer_ids: Vec<String>,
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

        let instance =
            LlamaPipelineInstance::open(&target_model_path, local_slice.clone(), n_gpu_layers, 0)?;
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
            worker_peer_ids,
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
            local_worker: None,
        })
    }

    pub fn attach_local_worker(&mut self, worker: &mut PipelineWorkerService, gpu_layers: i32) {
        self.local_worker = Some(LocalMeshWorker::new(
            worker.instance.clone(),
            worker.model_path.clone(),
            gpu_layers,
        ));
    }

    /// Gracefully shuts down and drops any cached remote worker connection (used on key rotation).
    pub async fn revoke_transport(&mut self) {
        if let Some(mut t) = self.transport.take() {
            t.shutdown().await;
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

    pub async fn switch_model<P: AsRef<Path>>(&mut self, new_model_path: P) -> Result<()> {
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

        if self.local_worker.is_some() {
            let worker_slice =
                LayerSliceConfig::new(local_slice.layer_end + 1, total_layers - 1, total_layers)?;
            let hidden_dim = self
                .switch_local_model(
                    &target_model_path,
                    path_ref,
                    &local_slice,
                    &worker_slice,
                    ngl,
                )
                .await?;
            self.model_path = target_model_path;
            self.local_slice = local_slice;
            self.hidden_dim = hidden_dim;
            self.total_layers = total_layers;
            self.status = CoordinatorStatus::Ready;
            info!(model = %self.model_path.display(), "Switched both local mesh stages");
            return Ok(());
        }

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

                match LlamaPipelineInstance::open(&target_model_path, local_slice.clone(), ngl, 0) {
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

    async fn switch_local_model(
        &mut self,
        coordinator_path: &Path,
        worker_path: &Path,
        coordinator_slice: &LayerSliceConfig,
        worker_slice: &LayerSliceConfig,
        ngl: i32,
    ) -> Result<usize> {
        let local = self
            .local_worker
            .as_mut()
            .context("Missing local mesh worker")?;
        let mut worker = local.instance.lock().await;
        let previous_worker_slice = worker.slice_config.clone();
        let was_ready =
            self.instance.as_ref().is_some_and(|inst| inst.is_ready()) && worker.is_ready();
        let n_ctx = self.instance.as_ref().map_or(0, |inst| inst.n_ctx as u32);

        // Free both old stages before allocating either new one. The worker
        // lock prevents activations from reaching a half-loaded mesh.
        self.status = CoordinatorStatus::Loading(coordinator_path.to_path_buf());
        self.transport = None;
        self.last_rtt_ms = None;
        drop(self.instance.take());
        worker.close();

        let load = |coord_path: &Path,
                    coord_slice: &LayerSliceConfig,
                    work_path: &Path,
                    work_slice: &LayerSliceConfig,
                    layers| {
            let coord = LlamaPipelineInstance::open(coord_path, coord_slice.clone(), layers, n_ctx)
                .context("Loading local coordinator stage")?;
            let work = LlamaPipelineInstance::open(work_path, work_slice.clone(), layers, n_ctx)
                .context("Loading local worker stage")?;
            Ok::<_, anyhow::Error>((coord, work))
        };
        let load_target = |layers| {
            load(
                coordinator_path,
                coordinator_slice,
                worker_path,
                worker_slice,
                layers,
            )
        };
        let result = load_target(ngl).map(|pair| (pair, ngl)).or_else(|error| {
            if ngl == 0 {
                return Err(error);
            }
            warn!(%error, "Local mesh GPU load failed; retrying with CPU layers");
            load_target(0).map(|pair| (pair, 0)).context(error)
        });
        match result {
            Ok(((coord, new_worker), loaded_ngl)) => {
                let hidden_dim = coord.hidden_dim;
                self.instance = Some(coord);
                *worker = new_worker;
                local.model_path = worker_path.to_path_buf();
                local.gpu_layers = loaded_ngl;
                // The replacement instance starts with an empty KV cache; make
                // the next frame reset it explicitly as well.
                local.reset_session_tracking();
                Ok(hidden_dim)
            }
            Err(error) => {
                if was_ready {
                    match load(
                        &self.model_path,
                        &self.local_slice,
                        &local.model_path,
                        &previous_worker_slice,
                        local.gpu_layers,
                    ) {
                        Ok((coord, restored_worker)) => {
                            self.instance = Some(coord);
                            *worker = restored_worker;
                            local.reset_session_tracking();
                            self.status = CoordinatorStatus::Ready;
                            return Err(error
                                .context("Could not switch models. Restored the previous model"));
                        }
                        Err(restore_error) => {
                            self.status = CoordinatorStatus::Failed(restore_error.to_string());
                            return Err(error.context(format!(
                                "Could not restore the previous model: {restore_error:#}"
                            )));
                        }
                    }
                }
                self.status = CoordinatorStatus::Failed(error.to_string());
                Err(error)
            }
        }
    }

    pub async fn ensure_connected(&mut self) -> Result<()> {
        // The attached local worker is reached in-process; no socket, key, or
        // peer identity is required. Keep the connection ready so status and
        // generation do not attempt network setup for this topology.
        if self.transport.is_some() || self.worker_addrs.is_empty() || self.local_worker.is_some() {
            return Ok(());
        }

        let target_worker = self.worker_addrs[0];
        info!(worker = %target_worker, "Connecting to Stage 2 Pipeline Worker");

        // Every separately launched worker, including a loopback worker, must
        // complete the destination-bound authenticated hop exchange.
        if self.key_state.epoch() == 0 {
            bail!("AEROMESH_WORKER_SECRET is not set; refusing unauthenticated remote worker handshake");
        }

        let resolve_hop_peer_id = |idx: usize, addr: &SocketAddr| -> Result<String> {
            if let Some(id) = self
                .worker_peer_ids
                .get(idx)
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
            {
                return Ok(id.to_string());
            }
            if addr.ip().is_loopback() {
                return Ok(resolve_local_peer_id("worker"));
            }
            bail!(
                "downstream_peer_auth_failed: missing paired peer_id for remote worker {}",
                addr
            )
        };

        let target_peer_id = resolve_hop_peer_id(0, &target_worker)?;
        let connect_start = Instant::now();
        let total_stages = (self.worker_addrs.len() + 1) as u8;
        let mut downstream_specs = Vec::new();
        for (offset, addr) in self.worker_addrs.iter().enumerate().skip(1) {
            let pid = resolve_hop_peer_id(offset, addr)?;
            downstream_specs.push(format_hop_spec(&pid, &addr.to_string()));
        }
        let downstream_peer = downstream_specs.join(",");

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

        let mut sid_bytes = [0u8; 8];
        fill_random_bytes(&mut sid_bytes)?;
        let hop_session_id = u64::from_be_bytes(sid_bytes);

        let req = HandshakeRequest {
            version: aeromesh_core::PROTOCOL_VERSION,
            hop_protocol_version: HOP_PROTOCOL_VERSION,
            session_id: hop_session_id,
            hop_index: 0,
            initiator_peer_id: resolve_local_peer_id("coordinator"),
            expected_responder_peer_id: target_peer_id.clone(),
            canonical_target_addr: target_worker.to_string(),
            initiator_nonce: [0u8; 32],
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

        let (hop_channel, _resp) = connect_authenticated_next_hop(
            &target_worker.to_string(),
            &target_peer_id,
            req,
            "coordinator",
            &self.key_state,
            overlay_only_pipeline_enabled(),
        )
        .await?;

        let measured_rtt = (connect_start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
        self.last_rtt_ms = Some(measured_rtt);
        info!(
            worker = %target_worker,
            remote_id = %hop_channel.responder_peer_id(),
            epoch = hop_channel.session_epoch(),
            transport_scope = hop_channel.transport_scope(),
            rtt_ms = measured_rtt,
            "✅ Handshake verified with destination-bound mutual hop authentication"
        );
        self.transport = Some(PipelineTransport::Hop(hop_channel));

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
        if let Err(err) = self.ensure_connected().await {
            let err_msg = format!(
                "Failed to establish verified connection to Stage 2 Worker ({:?}): {:#}",
                self.worker_addrs, err
            );
            tracing::error!("{}", err_msg);
            if let Some(ref tx) = token_tx {
                let _ = tx.send(err_msg.as_bytes().to_vec()).await;
            }
            bail!(err_msg);
        }

        let total_stages = (self.worker_addrs.len() + 1) as u8;
        let transport_tag = if self.local_worker.is_some() {
            "In-process local worker (typed activation handoff, no network)"
        } else if self.transport.is_some() {
            "Low-Latency Tuned TCP Socket"
        } else {
            "Local CPU/GPU Direct Execution"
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

        // The prefill frame always carries FLAG_CLEAR_KV: the coordinator has
        // just cleared its own cache and the downstream stage must do the same
        // so both start from an empty KV history for this prompt.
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

        if let Some(local) = self.local_worker.as_ref() {
            // Attached topology: hand the typed frame straight to the in-process
            // worker. Failures are local pipeline errors, never silent fallbacks.
            let resp = local
                .evaluate_activation(&prefill_frame)
                .await
                .context("Attached local pipeline worker failed during prefill")?;
            first_token_id = resp.token_id;
            first_token_text = resp.token_text;
            is_first_eos = resp.is_eos;
        } else {
            let mut transport_ok = false;
            if let Some(ref mut transport) = self.transport {
                if transport.send_activation(&prefill_frame).await.is_ok() {
                    if let Ok(resp) = transport.recv_response().await {
                        first_token_id = resp.token_id;
                        first_token_text = resp.token_text;
                        is_first_eos = resp.is_eos;
                        transport_ok = true;
                    }
                }
            }

            let mut reconnect_err: Option<anyhow::Error> = None;
            if !transport_ok && !self.worker_addrs.is_empty() {
                tracing::info!("🔄 Re-establishing transport connection to pipeline worker...");
                self.transport = None;
                match self.ensure_connected().await {
                    Ok(()) => {
                        if let Some(ref mut transport) = self.transport {
                            if let Err(e) = transport.send_activation(&prefill_frame).await {
                                reconnect_err = Some(e);
                            } else {
                                match transport.recv_response().await {
                                    Ok(resp) => {
                                        first_token_id = resp.token_id;
                                        first_token_text = resp.token_text;
                                        is_first_eos = resp.is_eos;
                                        transport_ok = true;
                                    }
                                    Err(e) => reconnect_err = Some(e),
                                }
                            }
                        }
                    }
                    Err(e) => reconnect_err = Some(e),
                }
            }

            if !transport_ok {
                if !self.worker_addrs.is_empty() {
                    let err_msg = match reconnect_err {
                        Some(err) => format!(
                            "Stage 2 Worker node ({:?}) connection failed: {:#}",
                            self.worker_addrs, err
                        ),
                        None => format!(
                            "Stage 2 Worker node ({:?}) is disconnected or unreachable. Ensure 'aeromesh worker' is running on the worker machine.",
                            self.worker_addrs
                        ),
                    };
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

                // Stream single-token quantized activation frame [1 * hidden_dim: 1.50 KB or 5.12 KB]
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

                if let Some(local) = self.local_worker.as_ref() {
                    let resp = local
                        .evaluate_activation(&decode_frame)
                        .await
                        .context("Attached local pipeline worker failed during decode")?;
                    next_token_id = resp.token_id;
                    token_text = resp.token_text;
                    is_eos = resp.is_eos;
                } else {
                    let mut decode_transport_ok = false;
                    if let Some(ref mut transport) = self.transport {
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
                        let token_piece_bytes =
                            inst.token_to_piece(next_token_id).unwrap_or_default();
                        token_text = String::from_utf8_lossy(&token_piece_bytes).to_string();
                        is_eos = inst.is_eog(next_token_id)
                            || STOP_TOKENS.iter().any(|&tag| token_text.contains(tag));
                    }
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
            worker_peer_ids: Vec::new(),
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
            local_worker: None,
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
            worker_peer_ids: Vec::new(),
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
            local_worker: None,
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

    #[tokio::test]
    async fn test_switch_model_invalid_path_preserves_old_model() {
        let mut client = PipelineCoordinatorClient {
            model_path: PathBuf::from("models/mock_stage1.gguf"),
            local_slice: LayerSliceConfig::new(0, 0, 1).unwrap(),
            worker_addrs: Vec::new(),
            worker_peer_ids: Vec::new(),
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
            local_worker: None,
        };

        let res = client
            .switch_model("completely_non_existent_model_file.gguf")
            .await;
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
            worker_peer_ids: Vec::new(),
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
            local_worker: None,
        };
        assert_eq!(client_with_instance.n_ctx(), 512);

        let client_without_instance = PipelineCoordinatorClient {
            model_path: PathBuf::from("models/mock_stage1.gguf"),
            local_slice: LayerSliceConfig::new(0, 0, 1).unwrap(),
            worker_addrs: Vec::new(),
            worker_peer_ids: Vec::new(),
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
            local_worker: None,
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
            hop_protocol_version: HOP_PROTOCOL_VERSION,
            session_id: 77,
            hop_index: 0,
            initiator_peer_id: "coordinator-1".to_string(),
            expected_responder_peer_id: "worker-relay".to_string(),
            canonical_target_addr: "127.0.0.1:50052".to_string(),
            initiator_nonce: [5u8; 32],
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

    async fn test_accept_verified_hop(
        sock: TcpStream,
        secret: &str,
        local_peer_id: &str,
        allowed_clients: &[String],
    ) -> Result<(SecureTcpChannel, HandshakeRequest, HopAuthContext, String)> {
        let mut ch = SecureTcpChannel::accept_with_config(
            sock,
            secret,
            local_peer_id,
            allowed_clients,
            &HashMap::new(),
        )
        .await?;
        let req = ch.read_handshake_request().await?;
        ensure!(
            req.hop_protocol_version == HOP_PROTOCOL_VERSION,
            "unsupported_hop_protocol"
        );
        ensure!(
            req.expected_responder_peer_id == local_peer_id,
            "Hop identity mismatch"
        );
        let ctx = HopAuthContext {
            session_id: req.session_id,
            hop_index: req.hop_index,
            initiator_peer_id: req.initiator_peer_id.clone(),
            expected_responder_peer_id: local_peer_id.to_string(),
            canonical_target_addr: req.canonical_target_addr.clone(),
            layer_start: req.worker_layer_start,
            layer_end: req.worker_layer_end,
            key_epoch: ch.session_epoch().max(1),
        };
        ensure!(
            verify_hop_init_proof(
                secret,
                &ctx,
                &ch.req_binding_token(),
                &req.initiator_nonce,
                &req.auth_token,
            ),
            "channel-bound handshake token mismatch"
        );
        Ok((ch, req, ctx, secret.to_string()))
    }

    pub(super) static WORKER_AUTH_ENV_LOCK: tokio::sync::Mutex<()> =
        tokio::sync::Mutex::const_new(());

    async fn accept_pending_for_test(
        listener: &TcpListener,
        semaphore: &Arc<Semaphore>,
        timeout: Duration,
    ) -> PendingWorkerConnection {
        let (socket, peer_addr) = listener.accept().await.unwrap();
        PendingWorkerConnection::try_admit(socket, peer_addr, semaphore, timeout)
            .expect("expected an available admission slot")
    }

    async fn next_admission_succeeds(listener: &TcpListener, semaphore: &Arc<Semaphore>) {
        let _client = TcpStream::connect(listener.local_addr().unwrap())
            .await
            .unwrap();
        let pending = accept_pending_for_test(listener, semaphore, Duration::from_secs(2)).await;
        drop(pending);
    }

    #[tokio::test]
    async fn test_worker_preauth_admission_is_bounded() {
        let semaphore = Arc::new(Semaphore::new(1));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let _first_client = TcpStream::connect(addr).await.unwrap();
        let pending = accept_pending_for_test(&listener, &semaphore, Duration::from_secs(5)).await;
        assert_eq!(
            semaphore.available_permits(),
            0,
            "the held pending connection must occupy the only slot"
        );

        let mut overflow_client = TcpStream::connect(addr).await.unwrap();
        let (overflow_socket, overflow_peer) = listener.accept().await.unwrap();
        assert!(
            PendingWorkerConnection::try_admit(
                overflow_socket,
                overflow_peer,
                &semaphore,
                Duration::from_secs(5),
            )
            .is_none(),
            "a full admission budget must reject without waiting"
        );

        // The rejected socket is dropped before any task is spawned, so the
        // peer observes an immediate close.
        let mut buf = [0u8; 1];
        let read =
            tokio::time::timeout(Duration::from_secs(2), overflow_client.read(&mut buf)).await;
        match read {
            Ok(Ok(0)) | Ok(Err(_)) => {}
            other => panic!("expected an immediately closed socket, got {other:?}"),
        }

        drop(pending);
        assert_eq!(semaphore.available_permits(), 1);
        next_admission_succeeds(&listener, &semaphore).await;
    }

    #[tokio::test]
    async fn test_worker_preauth_deadline_covers_both_phases() {
        for phase in ["amsh", "hop"] {
            let secret = "worker-preauth-deadline-secret";
            let key_state = Arc::new(ClusterKeyState::new(secret));
            let semaphore = Arc::new(Semaphore::new(1));
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let server_ks = key_state.clone();
            let server_sem = semaphore.clone();

            let server = tokio::spawn(async move {
                let pending =
                    accept_pending_for_test(&listener, &server_sem, Duration::from_millis(150))
                        .await;
                verify_worker_preauth(pending, &server_ks, "worker-preauth").await
            });

            let sock = TcpStream::connect(addr).await.unwrap();
            let _client = if phase == "hop" {
                // Finish AMSH, then leave the encrypted hop request pending.
                Some(
                    SecureTcpChannel::connect_with_config(
                        sock,
                        secret,
                        "coordinator-1",
                        &[],
                        &HashMap::new(),
                    )
                    .await
                    .unwrap(),
                )
            } else {
                // Leave the initial AMSH read pending.
                None
            };

            let result = tokio::time::timeout(Duration::from_secs(3), server)
                .await
                .expect("pre-auth must finish at the admission deadline")
                .expect("server task must not panic");
            let err = match result {
                Ok(_) => panic!("the pending phase must hit the deadline"),
                Err(e) => e,
            };
            let message = err.to_string();
            assert!(
                message.contains("timeout") || message.contains("timed out"),
                "phase {phase} produced unexpected error: {message}"
            );
            assert_eq!(
                semaphore.available_permits(),
                1,
                "phase {phase} must return the admission slot"
            );
        }
    }

    #[tokio::test]
    async fn test_worker_preauth_slot_returns_on_failure_or_cancel() {
        for mode in ["auth_failure", "disconnect", "cancel"] {
            let secret = "worker-preauth-failure-secret";
            let key_state = Arc::new(ClusterKeyState::new(secret));
            let semaphore = Arc::new(Semaphore::new(1));
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();

            match mode {
                "auth_failure" => {
                    let client = tokio::spawn(async move {
                        let sock = TcpStream::connect(addr).await.unwrap();
                        SecureTcpChannel::connect_with_config(
                            sock,
                            "wrong-secret",
                            "coordinator-1",
                            &[],
                            &HashMap::new(),
                        )
                        .await
                    });
                    let pending =
                        accept_pending_for_test(&listener, &semaphore, Duration::from_secs(5))
                            .await;
                    let result = tokio::time::timeout(
                        Duration::from_secs(3),
                        verify_worker_preauth(pending, &key_state, "worker-preauth"),
                    )
                    .await
                    .expect("authentication failure must not hang");
                    assert!(result.is_err());
                    let _ = client.await;
                }
                "disconnect" => {
                    let client = tokio::spawn(async move {
                        let sock = TcpStream::connect(addr).await.unwrap();
                        drop(sock);
                    });
                    let pending =
                        accept_pending_for_test(&listener, &semaphore, Duration::from_secs(5))
                            .await;
                    let result = tokio::time::timeout(
                        Duration::from_secs(3),
                        verify_worker_preauth(pending, &key_state, "worker-preauth"),
                    )
                    .await
                    .expect("disconnect must not hang");
                    assert!(result.is_err());
                    client.await.unwrap();
                }
                "cancel" => {
                    let client =
                        tokio::spawn(async move { TcpStream::connect(addr).await.unwrap() });
                    let pending =
                        accept_pending_for_test(&listener, &semaphore, Duration::from_secs(30))
                            .await;
                    let preauth = verify_worker_preauth(pending, &key_state, "worker-preauth");
                    tokio::select! {
                        _ = tokio::time::sleep(Duration::from_millis(50)) => {}
                        res = preauth => panic!(
                            "cancelled pre-auth completed unexpectedly: {}",
                            res.is_ok()
                        ),
                    }
                    let _client = client.await.unwrap();
                }
                _ => unreachable!(),
            }

            assert_eq!(
                semaphore.available_permits(),
                1,
                "mode {mode} must return the admission slot"
            );
            next_admission_succeeds(&listener, &semaphore).await;
        }
    }

    #[tokio::test]
    async fn test_worker_preauth_slot_returns_after_verification() {
        use aeromesh_core::compute_hop_init_proof;

        let secret = "worker-preauth-verified-secret";
        let key_state = Arc::new(ClusterKeyState::new(secret));
        let epoch = key_state.epoch();
        let semaphore = Arc::new(Semaphore::new(1));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_ks = key_state.clone();
        let server_sem = semaphore.clone();

        let server = tokio::spawn(async move {
            let pending =
                accept_pending_for_test(&listener, &server_sem, Duration::from_secs(5)).await;
            verify_worker_preauth(pending, &server_ks, "worker-preauth").await
        });

        let sock = TcpStream::connect(addr).await.unwrap();
        let mut client = SecureTcpChannel::connect_with_config(
            sock,
            secret,
            "coordinator-1",
            &[],
            &HashMap::new(),
        )
        .await
        .unwrap();

        let mut req = sample_handshake(1, 2);
        req.initiator_peer_id = "coordinator-1".to_string();
        req.expected_responder_peer_id = "worker-preauth".to_string();
        let ctx = HopAuthContext {
            session_id: req.session_id,
            hop_index: req.hop_index,
            initiator_peer_id: req.initiator_peer_id.clone(),
            expected_responder_peer_id: "worker-preauth".to_string(),
            canonical_target_addr: req.canonical_target_addr.clone(),
            layer_start: req.worker_layer_start,
            layer_end: req.worker_layer_end,
            key_epoch: epoch,
        };
        req.auth_token = compute_hop_init_proof(
            secret,
            &ctx,
            &client.req_binding_token(),
            &req.initiator_nonce,
        );
        client.write_handshake_request(&req).await.unwrap();

        let verified = tokio::time::timeout(Duration::from_secs(3), server)
            .await
            .expect("verified handshake must finish")
            .expect("server task must not panic")
            .expect("valid peer must pass pre-authentication");

        assert_eq!(verified.req.session_id, req.session_id);
        assert_eq!(verified.channel.remote_peer_id(), "coordinator-1");
        assert_eq!(verified.session_lease.session_epoch(), epoch);
        assert_eq!(
            semaphore.available_permits(),
            1,
            "the slot must return once the hop proof verifies"
        );
    }

    #[tokio::test]
    async fn test_pipeline_stage_relay_isolates_hop_tokens_and_avoids_static_digest() {
        let _env_guard = WORKER_AUTH_ENV_LOCK.lock().await;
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
            let (mut ch, req, ctx, sec) = test_accept_verified_hop(
                sock,
                secret_hop2,
                "worker-tail",
                &["worker-relay".to_string()],
            )
            .await
            .unwrap();
            send_verified_hop_response_and_rekey(
                &mut ch,
                &ctx,
                &sec,
                "worker-tail",
                req.initiator_nonce,
                16,
            )
            .await
            .unwrap();
            req
        });

        let relay_task = tokio::spawn(async move {
            let (sock, _) = relay_listener.accept().await.unwrap();
            let (mut up_ch, up_req, up_ctx, up_sec) = test_accept_verified_hop(
                sock,
                secret_hop1,
                "worker-relay",
                &["coordinator-1".to_string()],
            )
            .await
            .unwrap();

            // Fresh per-hop downstream connection via connect_authenticated_next_hop:
            // never forwards up_req.auth_token or skips expected_responder_peer_id.
            let ks_hop2 = Arc::new(ClusterKeyState::new(secret_hop2));
            let mut ds_req = sample_handshake(up_req.stage_index + 1, up_req.total_stages);
            ds_req.hop_index = up_req.hop_index + 1;
            std::env::set_var("AEROMESH_PEER_ID", "worker-relay");
            let (_ds_ch, _ds_resp) = connect_authenticated_next_hop(
                &proxy_addr.to_string(),
                "worker-tail",
                ds_req,
                "worker",
                &ks_hop2,
                false,
            )
            .await
            .unwrap();
            std::env::remove_var("AEROMESH_PEER_ID");

            send_verified_hop_response_and_rekey(
                &mut up_ch,
                &up_ctx,
                &up_sec,
                "worker-relay",
                up_req.initiator_nonce,
                8,
            )
            .await
            .unwrap();
            up_req
        });

        let ks_hop1 = Arc::new(ClusterKeyState::new(secret_hop1));
        std::env::set_var("AEROMESH_PEER_ID", "coordinator-1");
        let (_coord_ch, coord_resp) = connect_authenticated_next_hop(
            &relay_addr.to_string(),
            "worker-relay",
            sample_handshake(1, 3),
            "coordinator",
            &ks_hop1,
            false,
        )
        .await
        .unwrap();
        std::env::remove_var("AEROMESH_PEER_ID");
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
        assert!(!wire
            .windows(4)
            .any(|w| w == aeromesh_core::HANDSHAKE_REQ_MAGIC));
        assert!(!wire
            .windows(4)
            .any(|w| w == aeromesh_core::HANDSHAKE_RESP_MAGIC));
    }

    #[tokio::test]
    async fn test_pipeline_stage_rejects_forged_downstream_response_proof() {
        let secret = "shared-pipeline-secret";
        let ks = Arc::new(ClusterKeyState::new(secret));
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
            let req = ch.read_handshake_request().await.unwrap();
            // Forge response carrying accepted=true with empty/static responder_proof.
            let static_token: [u8; 32] = Sha256::digest(secret.as_bytes()).into();
            let forged_resp = HandshakeResponse::ok_hop(
                "bad-worker",
                req.initiator_nonce,
                [9u8; 32],
                static_token,
                ch.resp_binding_token(),
                4,
            );
            ch.write_handshake_response(&forged_resp).await.unwrap();
        });

        let err = connect_authenticated_next_hop(
            &addr.to_string(),
            "bad-worker",
            sample_handshake(1, 2),
            "coordinator",
            &ks,
            false,
        )
        .await
        .expect_err("Static/forged downstream response proof must fail closed");
        assert!(
            err.to_string().contains("downstream_peer_auth_failed"),
            "Unexpected error: {}",
            err
        );

        forged_server.await.unwrap();
    }

    #[tokio::test]
    async fn test_worker_rejects_static_token_inside_handshake_request() {
        let secret = "shared-pipeline-secret";
        let ks = ClusterKeyState::new(secret);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let mut ch =
                SecureTcpChannel::accept_with_config(sock, secret, "worker", &[], &HashMap::new())
                    .await
                    .unwrap();
            recv_verified_hop_request(&mut ch, &ks, "worker").await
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
        stale_req.initiator_peer_id = "coordinator".to_string();
        stale_req.expected_responder_peer_id = "worker".to_string();
        stale_req.auth_token = Sha256::digest(secret.as_bytes()).into();
        client_ch.write_handshake_request(&stale_req).await.unwrap();

        let res = server.await.unwrap();
        assert!(
            res.is_err(),
            "Worker must reject un-bound static auth_token"
        );
        assert!(res
            .unwrap_err()
            .to_string()
            .contains("hop-bound handshake init proof mismatch"));
    }

    #[tokio::test]
    async fn test_relay_rejects_spoofed_reflection_misrouted_and_stale_key_zero_bytes_forwarded() {
        let _env_guard = WORKER_AUTH_ENV_LOCK.lock().await;
        let secret_v2 = "cluster-key-v2-strong";
        let secret_v1 = "cluster-key-v1-stale";

        // 1. Spoofed downstream replies accepted=true with empty/bogus proof -> 0 activation bytes forwarded
        let spoof_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let spoof_addr = spoof_listener.local_addr().unwrap();
        let activation_bytes_seen = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen_clone = activation_bytes_seen.clone();

        let spoof_srv = tokio::spawn(async move {
            let (sock, _) = spoof_listener.accept().await.unwrap();
            let mut ch = SecureTcpChannel::accept_with_config(
                sock,
                secret_v2,
                "peer-C",
                &[],
                &HashMap::new(),
            )
            .await
            .unwrap();
            let req = ch.read_handshake_request().await.unwrap();
            // Even with accepted=true and empty/bogus responder_proof, initiator must abort!
            let bogus = HandshakeResponse::ok_hop(
                "peer-C",
                req.initiator_nonce,
                [1u8; 32],
                [0u8; 32],
                ch.resp_binding_token(),
                8,
            );
            let _ = ch.write_handshake_response(&bogus).await;
            // Record whether any post-handshake activation record arrives
            if let Ok(rec) =
                tokio::time::timeout(Duration::from_millis(120), ch.read_record()).await
            {
                if let Ok(bytes) = rec {
                    seen_clone.fetch_add(bytes.len(), std::sync::atomic::Ordering::SeqCst);
                }
            }
        });

        let ks_v2 = Arc::new(ClusterKeyState::new(secret_v2));
        let mut req_hop1 = sample_handshake(2, 3);
        req_hop1.hop_index = 1;
        let err_spoof = connect_authenticated_next_hop(
            &spoof_addr.to_string(),
            "peer-C",
            req_hop1.clone(),
            "worker",
            &ks_v2,
            false,
        )
        .await
        .expect_err("Spoofed downstream with empty responder_proof must fail");
        assert!(err_spoof
            .to_string()
            .contains("downstream_peer_auth_failed"));
        spoof_srv.await.unwrap();
        assert_eq!(
            activation_bytes_seen.load(std::sync::atomic::Ordering::SeqCst),
            0
        );

        // 2. Reflection attack: attacker echoes initiator's init proof back as responder_proof
        let refl_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let refl_addr = refl_listener.local_addr().unwrap();
        let refl_srv = tokio::spawn(async move {
            let (sock, _) = refl_listener.accept().await.unwrap();
            let mut ch = SecureTcpChannel::accept_with_config(
                sock,
                secret_v2,
                "peer-C",
                &[],
                &HashMap::new(),
            )
            .await
            .unwrap();
            let req = ch.read_handshake_request().await.unwrap();
            let echoed = HandshakeResponse::ok_hop(
                "peer-C",
                req.initiator_nonce,
                [2u8; 32],
                req.auth_token, // reflected initiator proof!
                ch.resp_binding_token(),
                8,
            );
            let _ = ch.write_handshake_response(&echoed).await;
        });

        let err_refl = connect_authenticated_next_hop(
            &refl_addr.to_string(),
            "peer-C",
            req_hop1.clone(),
            "worker",
            &ks_v2,
            false,
        )
        .await
        .expect_err("Reflected responder_proof must be rejected");
        assert!(
            err_refl.to_string().contains("reflection attack")
                || err_refl.to_string().contains("downstream_peer_auth_failed")
        );
        refl_srv.await.unwrap();

        // 3. Misrouting to another legitimate cluster worker ("peer-D" while expecting "peer-C")
        let misroute_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let misroute_addr = misroute_listener.local_addr().unwrap();
        let misroute_srv = tokio::spawn(async move {
            let (sock, _) = misroute_listener.accept().await.unwrap();
            // Worker is a legitimate cluster member with identity "peer-D"
            SecureTcpChannel::accept_with_config(sock, secret_v2, "peer-D", &[], &HashMap::new())
                .await
        });
        let err_misroute = connect_authenticated_next_hop(
            &misroute_addr.to_string(),
            "peer-C",
            req_hop1.clone(),
            "worker",
            &ks_v2,
            false,
        )
        .await
        .expect_err("Misrouted legitimate worker peer-D must be rejected when expecting peer-C");
        assert!(err_misroute
            .to_string()
            .contains("downstream_peer_auth_failed"));
        assert!(misroute_srv.await.unwrap().is_err());

        // 4. Stale key_v1 on downstream worker -> rejected
        let stale_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let stale_addr = stale_listener.local_addr().unwrap();
        let stale_srv = tokio::spawn(async move {
            let (sock, _) = stale_listener.accept().await.unwrap();
            SecureTcpChannel::accept_with_config(sock, secret_v1, "peer-C", &[], &HashMap::new())
                .await
        });
        let err_stale = connect_authenticated_next_hop(
            &stale_addr.to_string(),
            "peer-C",
            req_hop1.clone(),
            "worker",
            &ks_v2,
            false,
        )
        .await
        .expect_err("Stale key_v1 downstream must fail authentication");
        assert!(err_stale
            .to_string()
            .contains("downstream_peer_auth_failed"));
        assert!(stale_srv.await.unwrap().is_err());

        // 5. Overlay-only mode rejects loopback / LAN non-Tailscale hop address before dial
        let err_overlay = connect_authenticated_next_hop(
            &spoof_addr.to_string(),
            "peer-C",
            req_hop1,
            "worker",
            &ks_v2,
            true,
        )
        .await
        .expect_err("Overlay-only mode must block non-Tailscale hop");
        assert!(err_overlay.to_string().contains("overlay_policy_violation"));
    }

    #[tokio::test]
    async fn test_valid_3hop_authenticated_relay_and_mid_relay_key_rotation_teardown() {
        let _env_guard = WORKER_AUTH_ENV_LOCK.lock().await;
        let secret = "three-hop-shared-cluster-secret";
        let ks_coord = Arc::new(ClusterKeyState::new(secret));
        let ks_mid = Arc::new(ClusterKeyState::new(secret));
        let _ks_tail = Arc::new(ClusterKeyState::new(secret));

        let tail_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let tail_addr = tail_listener.local_addr().unwrap();
        let mid_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mid_addr = mid_listener.local_addr().unwrap();

        let tail_task = tokio::spawn(async move {
            let (sock, _) = tail_listener.accept().await.unwrap();
            let (mut ch, req, ctx, sec) =
                test_accept_verified_hop(sock, secret, "peer-tail", &["peer-mid".to_string()])
                    .await
                    .unwrap();
            send_verified_hop_response_and_rekey(
                &mut ch,
                &ctx,
                &sec,
                "peer-tail",
                req.initiator_nonce,
                16,
            )
            .await
            .unwrap();

            let act = ch.read_activation().await.unwrap();
            assert_eq!(act.to_f32_vec().unwrap(), vec![3.0f32; 4]);
            ch.write_token_response(&TokenResponseFrame {
                session_id: act.header.session_id,
                sequence_id: act.header.sequence_id,
                token_id: 77,
                is_eos: true,
                token_text: "ok".to_string(),
                eval_time_ms: 1.0,
            })
            .await
            .unwrap();
        });

        let ks_mid_clone = ks_mid.clone();
        let mid_task = tokio::spawn(async move {
            let (sock, _) = mid_listener.accept().await.unwrap();
            let (mut up_ch, up_req, up_ctx, up_sec) = test_accept_verified_hop(
                sock,
                secret,
                "peer-mid",
                &["coordinator-node".to_string()],
            )
            .await
            .unwrap();

            let (expected_next, next_addr) = parse_hop_spec(&up_req.downstream_peer).unwrap();
            let mut ds_req = sample_handshake(2, 3);
            ds_req.session_id = up_req.session_id;
            ds_req.hop_index = 1;
            std::env::set_var("AEROMESH_PEER_ID", "peer-mid");
            let (mut ds_hop, _ds_resp) = connect_authenticated_next_hop(
                next_addr,
                expected_next,
                ds_req,
                "worker",
                &ks_mid_clone,
                false,
            )
            .await
            .unwrap();
            std::env::remove_var("AEROMESH_PEER_ID");

            send_verified_hop_response_and_rekey(
                &mut up_ch,
                &up_ctx,
                &up_sec,
                "peer-mid",
                up_req.initiator_nonce,
                8,
            )
            .await
            .unwrap();

            // Forward 1st activation frame over AEAD AuthenticatedHopChannel
            let frame1 = up_ch.read_activation().await.unwrap();
            ds_hop.send_activation(&frame1).await.unwrap();
            let tok1 = ds_hop.recv_token_response().await.unwrap();
            up_ch.write_token_response(&tok1).await.unwrap();

            // Mid-relay rotation invalidates outbound AuthenticatedHopChannel BEFORE 2nd write
            let rot = ks_mid_clone
                .rotate_and_drain(
                    SecretBytes::from_str_trimmed("rotated-key-v2"),
                    Duration::from_millis(50),
                )
                .await
                .unwrap();
            assert_eq!(rot.epoch, 2);
            let frame2 = ActivationFrame::from_f32_matrix(7, 1, 1, 1, 0, 4, &[9.0f32; 4]);
            let send_err = ds_hop.send_activation(&frame2).await.expect_err(
                "Rotated AuthenticatedHopChannel must refuse subsequent activation writes",
            );
            assert!(send_err.to_string().contains("revoked"));
        });

        let mut req0 = sample_handshake(1, 3);
        req0.session_id = 7;
        req0.downstream_peer = format_hop_spec("peer-tail", &tail_addr.to_string());
        std::env::set_var("AEROMESH_PEER_ID", "coordinator-node");
        let (mut hop0, resp0) = connect_authenticated_next_hop(
            &mid_addr.to_string(),
            "peer-mid",
            req0,
            "coordinator",
            &ks_coord,
            false,
        )
        .await
        .unwrap();
        std::env::remove_var("AEROMESH_PEER_ID");
        assert!(resp0.accepted);

        let f1 = ActivationFrame::from_f32_matrix(7, 0, 1, 0, 0, 4, &[3.0f32; 4]);
        hop0.send_activation(&f1).await.unwrap();
        let out_tok = hop0.recv_token_response().await.unwrap();
        assert_eq!(out_tok.token_id, 77);
        assert_eq!(out_tok.token_text, "ok");

        let _ = tokio::join!(mid_task, tail_task);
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
        let frame = ActivationFrame::from_f32_matrix(9, 0, 1, 0, 0, 4, &[2.5f32; 4]);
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

#[cfg(test)]
mod tests_local_worker_ipc {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct EnvVarGuard {
        key: &'static str,
        prev: Option<String>,
    }

    impl EnvVarGuard {
        fn set(key: &'static str, val: &str) -> Self {
            let prev = std::env::var(key).ok();
            std::env::set_var(key, val);
            Self { key, prev }
        }
    }

    impl Drop for EnvVarGuard {
        fn drop(&mut self) {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }

    struct FakeAttachedWorkerModel {
        hidden_dim: usize,
        clear_kv_calls: Arc<AtomicUsize>,
        evaluated: Arc<std::sync::Mutex<Vec<(Vec<f32>, u32, u32)>>>,
        queued_tokens: VecDeque<(i32, String, bool)>,
        last_sampled: Option<(i32, String, bool)>,
    }

    impl FakeAttachedWorkerModel {
        fn new(
            hidden_dim: usize,
            tokens: Vec<(i32, &str, bool)>,
            clear_kv_calls: Arc<AtomicUsize>,
            evaluated: Arc<std::sync::Mutex<Vec<(Vec<f32>, u32, u32)>>>,
        ) -> Self {
            Self {
                hidden_dim,
                clear_kv_calls,
                evaluated,
                queued_tokens: tokens
                    .into_iter()
                    .map(|(id, txt, eos)| (id, txt.to_string(), eos))
                    .collect(),
                last_sampled: None,
            }
        }
    }

    impl AttachedWorkerModel for FakeAttachedWorkerModel {
        fn hidden_dim(&self) -> usize {
            self.hidden_dim
        }

        fn hot_swap_for_frame(&mut self, _frame: &ActivationFrame) -> Result<()> {
            Ok(())
        }

        fn clear_kv_cache(&self) {
            self.clear_kv_calls.fetch_add(1, Ordering::SeqCst);
        }

        fn evaluate_logits(
            &mut self,
            activations: &[f32],
            seq_len: u32,
            start_pos: u32,
        ) -> Result<()> {
            self.evaluated
                .lock()
                .unwrap()
                .push((activations.to_vec(), seq_len, start_pos));
            Ok(())
        }

        fn sample_token(&mut self) -> Result<i32> {
            let next = self
                .queued_tokens
                .pop_front()
                .unwrap_or((999, "eos".to_string(), true));
            let id = next.0;
            self.last_sampled = Some(next);
            Ok(id)
        }

        fn token_piece(&self, token: i32) -> Result<Vec<u8>> {
            if let Some((id, ref txt, _)) = self.last_sampled {
                if id == token {
                    return Ok(txt.as_bytes().to_vec());
                }
            }
            Ok(Vec::new())
        }

        fn is_end_of_generation(&self, token: i32) -> bool {
            self.last_sampled
                .as_ref()
                .is_some_and(|(id, _, eos)| *id == token && *eos)
        }
    }

    fn make_test_client(
        worker_addrs: Vec<SocketAddr>,
        worker_peer_ids: Vec<String>,
        key_state: Arc<ClusterKeyState>,
    ) -> PipelineCoordinatorClient {
        PipelineCoordinatorClient {
            model_path: PathBuf::from("mock.gguf"),
            local_slice: LayerSliceConfig::new(0, 15, 32).unwrap(),
            worker_addrs,
            worker_peer_ids,
            instance: None,
            status: CoordinatorStatus::Ready,
            hidden_dim: 4,
            total_layers: 32,
            transport: None,
            last_rtt_ms: None,
            target_dtype: aeromesh_core::ActivationDtype::RawF32,
            sampling: None,
            abort_flag: Arc::new(AtomicBool::new(false)),
            key_state,
            local_worker: None,
        }
    }

    fn shm_temp_entries() -> std::collections::BTreeSet<String> {
        let mut names = std::collections::BTreeSet::new();
        if let Ok(entries) = std::fs::read_dir(std::env::temp_dir()) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if name.starts_with("aeromesh_shm") {
                    names.insert(name);
                }
            }
        }
        names
    }

    #[tokio::test]
    async fn test_local_worker_ipc_attached_stage() {
        let _lock = super::tests_worker_auth::WORKER_AUTH_ENV_LOCK.lock().await;
        let _secret_guard = EnvVarGuard::set("AEROMESH_WORKER_SECRET", "");
        let shm_before = shm_temp_entries();

        let clear_kv_calls = Arc::new(AtomicUsize::new(0));
        let evaluated = Arc::new(std::sync::Mutex::new(Vec::new()));
        let fake = FakeAttachedWorkerModel::new(
            4,
            vec![(101, "hel", false), (102, "lo", true)],
            clear_kv_calls.clone(),
            evaluated.clone(),
        );
        let worker = LocalMeshWorker {
            instance: Arc::new(Mutex::new(fake)),
            model_path: PathBuf::from("local-stage2.gguf"),
            gpu_layers: 0,
            active_session_id: std::sync::Mutex::new(None),
        };

        let prefill_acts = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let prefill = ActivationFrame::from_f32_matrix_quantized_stage(
            10,
            0,
            2,
            0,
            0,
            2,
            15,
            4,
            &prefill_acts,
            aeromesh_core::ActivationDtype::RawF32,
            FLAG_IS_PROMPT | FLAG_CLEAR_KV,
        );
        let r1 = worker.evaluate_activation(&prefill).await.unwrap();
        assert_eq!(r1.token_id, 101);
        assert_eq!(r1.token_text, "hel");
        assert!(!r1.is_eos);
        assert_eq!(clear_kv_calls.load(Ordering::SeqCst), 1);

        let decode_acts = vec![0.5f32, 1.5, 2.5, 3.5];
        let decode = ActivationFrame::from_f32_matrix_quantized_stage(
            10,
            1,
            1,
            2,
            0,
            2,
            15,
            4,
            &decode_acts,
            aeromesh_core::ActivationDtype::RawF32,
            0,
        );
        let r2 = worker.evaluate_activation(&decode).await.unwrap();
        assert_eq!(r2.token_id, 102);
        assert_eq!(r2.token_text, "lo");
        assert!(r2.is_eos);
        assert_eq!(clear_kv_calls.load(Ordering::SeqCst), 1);
        assert_eq!(evaluated.lock().unwrap().len(), 2);

        let next_prefill = ActivationFrame::from_f32_matrix_quantized_stage(
            11,
            0,
            1,
            0,
            0,
            2,
            15,
            4,
            &decode_acts,
            aeromesh_core::ActivationDtype::RawF32,
            FLAG_IS_PROMPT | FLAG_CLEAR_KV,
        );
        let _ = worker.evaluate_activation(&next_prefill).await.unwrap();
        assert_eq!(clear_kv_calls.load(Ordering::SeqCst), 2);
        assert_eq!(shm_temp_entries(), shm_before);
    }

    #[tokio::test]
    async fn test_local_worker_ipc_separate_loopback() {
        let _lock = super::tests_worker_auth::WORKER_AUTH_ENV_LOCK.lock().await;
        let _secret_guard = EnvVarGuard::set("AEROMESH_WORKER_SECRET", "");
        let _allow_guard = EnvVarGuard::set("AEROMESH_ALLOWED_PEER_IDS", "");

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        // 1. Missing secret on a separate loopback worker must fail in generate_pipeline
        // before sending any activation bytes.
        let mut client_no_key = make_test_client(
            vec![addr],
            vec!["worker-b".to_string()],
            Arc::new(ClusterKeyState::new("")),
        );
        let err = client_no_key
            .generate_pipeline("hello", 4, 0.7, 0.9, 1, None)
            .await
            .expect_err("Missing worker secret must fail cleanly");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("AEROMESH_WORKER_SECRET"),
            "expected missing secret error, got: {msg}"
        );

        // 2. Peer identity mismatch on loopback worker must abort before activations.
        let ks = Arc::new(ClusterKeyState::new("loopback-shared-secret"));
        let ks_srv = ks.clone();
        let wrong_srv = tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let _ = SecureTcpChannel::accept_with_config(
                sock,
                "loopback-shared-secret",
                "wrong-worker-a",
                &[],
                &std::collections::HashMap::new(),
            )
            .await;
            ks_srv.epoch()
        });
        let mut client_bad_peer = make_test_client(
            vec![addr],
            vec!["expected-worker-b".to_string()],
            ks.clone(),
        );
        let peer_err = client_bad_peer
            .generate_pipeline("hello", 4, 0.7, 0.9, 2, None)
            .await
            .expect_err("Peer identity mismatch must abort before sending activations");
        let peer_msg = format!("{peer_err:#}");
        assert!(
            peer_msg.contains("expected-worker-b")
                || peer_msg.contains("peer")
                || peer_msg.contains("mismatch")
                || peer_msg.contains("identity"),
            "expected peer auth error, got: {peer_msg}"
        );
        let _ = wrong_srv.await;

        // 3. Matching shared key + peer ID over loopback establishes Verified Hop TCP.
        let expected_local_worker_id = resolve_local_peer_id("worker");
        let valid_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let valid_addr = valid_listener.local_addr().unwrap();
        let adm = Arc::new(Semaphore::new(4));
        let ks_valid = ks.clone();
        let adm_srv = adm.clone();
        let srv_worker_id = expected_local_worker_id.clone();
        let srv_task = tokio::spawn(async move {
            let (sock, peer) = valid_listener.accept().await.unwrap();
            let pending =
                PendingWorkerConnection::try_admit(sock, peer, &adm_srv, Duration::from_secs(5))
                    .unwrap();
            let mut verified = verify_worker_preauth(pending, &ks_valid, &srv_worker_id)
                .await
                .unwrap();
            send_verified_hop_response_and_rekey(
                &mut verified.channel,
                &verified.hop_ctx,
                &verified.active_secret,
                &srv_worker_id,
                verified.req.initiator_nonce,
                16,
            )
            .await
            .unwrap();
        });

        let mut client_ok = make_test_client(vec![valid_addr], Vec::new(), ks.clone());
        client_ok.ensure_connected().await.unwrap();
        assert!(matches!(
            client_ok.transport,
            Some(PipelineTransport::Hop(_))
        ));
        srv_task.await.unwrap();
    }

    #[tokio::test]
    async fn test_local_worker_ipc_model_switch() {
        let clear_a = Arc::new(AtomicUsize::new(0));
        let eval_a = Arc::new(std::sync::Mutex::new(Vec::new()));
        let model_a =
            FakeAttachedWorkerModel::new(4, vec![(1, "a", false)], clear_a.clone(), eval_a.clone());
        let mut worker_a = LocalMeshWorker {
            instance: Arc::new(Mutex::new(model_a)),
            model_path: PathBuf::from("model-a.gguf"),
            gpu_layers: 0,
            active_session_id: std::sync::Mutex::new(None),
        };

        let clear_b = Arc::new(AtomicUsize::new(0));
        let eval_b = Arc::new(std::sync::Mutex::new(Vec::new()));
        let model_b =
            FakeAttachedWorkerModel::new(4, vec![(2, "b", false)], clear_b.clone(), eval_b.clone());
        let worker_b = LocalMeshWorker {
            instance: Arc::new(Mutex::new(model_b)),
            model_path: PathBuf::from("model-b.gguf"),
            gpu_layers: 0,
            active_session_id: std::sync::Mutex::new(None),
        };

        let frame_a1 = ActivationFrame::from_f32_matrix_quantized_stage(
            42,
            0,
            1,
            0,
            0,
            2,
            15,
            4,
            &[1.0f32; 4],
            aeromesh_core::ActivationDtype::RawF32,
            FLAG_IS_PROMPT | FLAG_CLEAR_KV,
        );
        let _ = worker_a.evaluate_activation(&frame_a1).await.unwrap();
        assert_eq!(clear_a.load(Ordering::SeqCst), 1);
        assert_eq!(clear_b.load(Ordering::SeqCst), 0);

        // Simulate switching model inside worker_a while leaving worker_b untouched.
        let clear_a2 = Arc::new(AtomicUsize::new(0));
        let eval_a2 = Arc::new(std::sync::Mutex::new(Vec::new()));
        {
            let mut guard = worker_a.instance.lock().await;
            *guard = FakeAttachedWorkerModel::new(
                8,
                vec![(3, "switched", true)],
                clear_a2.clone(),
                eval_a2.clone(),
            );
        }
        worker_a.model_path = PathBuf::from("model-switched.gguf");
        worker_a.reset_session_tracking();

        // Next frame uses the same session_id (42) without FLAG_CLEAR_KV and
        // must still clear the new instance's KV cache because tracking reset.
        let frame_a2 = ActivationFrame::from_f32_matrix_quantized_stage(
            42,
            1,
            1,
            1,
            0,
            2,
            15,
            8,
            &[2.0f32; 8],
            aeromesh_core::ActivationDtype::RawF32,
            0,
        );
        let r2 = worker_a.evaluate_activation(&frame_a2).await.unwrap();
        assert_eq!(r2.token_id, 3);
        assert_eq!(r2.token_text, "switched");
        assert_eq!(clear_a2.load(Ordering::SeqCst), 1);
        assert_eq!(clear_b.load(Ordering::SeqCst), 0);
        assert_eq!(eval_b.lock().unwrap().len(), 0);

        // Evaluating on worker_b keeps its own model/session state isolated.
        let rb = worker_b.evaluate_activation(&frame_a1).await.unwrap();
        assert_eq!(rb.token_id, 2);
        assert_eq!(clear_b.load(Ordering::SeqCst), 1);
        assert_eq!(eval_b.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn test_local_worker_ipc_status() {
        let loopback_addr: SocketAddr = "127.0.0.1:50052".parse().unwrap();

        // 1. Attached local worker reports in-process status even while busy.
        let ks = Arc::new(ClusterKeyState::new(""));
        let client_attached = make_test_client(vec![loopback_addr], Vec::new(), ks.clone());
        let attached_state = Arc::new(crate::server::AppState {
            coordinator: Mutex::new(client_attached),
            model_name: Mutex::new("mock.gguf".to_string()),
            cluster_meta: std::sync::RwLock::new(crate::server::ClusterMeta {
                model_path: "mock.gguf".to_string(),
                local_layer_start: 0,
                local_layer_end: 15,
                total_layers: 32,
                hidden_dim: 4,
                workers: vec![loopback_addr.to_string()],
                attached_worker: true,
            }),
            abort_flag: Arc::new(AtomicBool::new(false)),
            key_state: ks.clone(),
            supervisor_control_token: String::new(),
        });

        let idle_json =
            crate::server::handle_cluster_status(axum::extract::State(attached_state.clone()))
                .await
                .0;
        assert_eq!(idle_json["transport"], "In-process local worker");
        assert_eq!(idle_json["connected"], true);
        assert_eq!(idle_json["cluster_status"], "ONLINE");
        assert_eq!(idle_json["rtt_ms"], 0.0);
        assert_eq!(idle_json["state"], "online_idle");

        {
            let _busy = attached_state.coordinator.lock().await;
            let busy_json =
                crate::server::handle_cluster_status(axum::extract::State(attached_state.clone()))
                    .await
                    .0;
            assert_eq!(busy_json["transport"], "In-process local worker");
            assert_eq!(busy_json["connected"], true);
            assert_eq!(busy_json["cluster_status"], "ONLINE");
            assert_eq!(busy_json["rtt_ms"], 0.0);
            assert_eq!(busy_json["state"], "online_generating");
        }

        // 2. Separate loopback worker connected reports Authenticated TCP (loopback).
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let bound = listener.local_addr().unwrap();
        let srv_handle = tokio::spawn(async move {
            let (sock, _) = listener.accept().await.unwrap();
            let _ch = SecureTcpChannel::accept_with_config(
                sock,
                "k",
                "worker-1",
                &[],
                &std::collections::HashMap::new(),
            )
            .await
            .unwrap();
        });
        let raw_stream = TcpStream::connect(bound).await.unwrap();
        let ch = SecureTcpChannel::connect_with_config(
            raw_stream,
            "k",
            "coordinator",
            &[],
            &std::collections::HashMap::new(),
        )
        .await
        .unwrap();
        let _ = srv_handle.await;
        let mut client_loopback = make_test_client(
            vec![bound],
            vec!["worker-1".to_string()],
            Arc::new(ClusterKeyState::new("k")),
        );
        client_loopback.transport = Some(PipelineTransport::Tcp(
            aeromesh_core::TcpPipelineTransport::new(ch),
        ));
        client_loopback.last_rtt_ms = Some(0.25);

        let separate_state = Arc::new(crate::server::AppState {
            coordinator: Mutex::new(client_loopback),
            model_name: Mutex::new("mock.gguf".to_string()),
            cluster_meta: std::sync::RwLock::new(crate::server::ClusterMeta {
                model_path: "mock.gguf".to_string(),
                local_layer_start: 0,
                local_layer_end: 15,
                total_layers: 32,
                hidden_dim: 4,
                workers: vec![bound.to_string()],
                attached_worker: false,
            }),
            abort_flag: Arc::new(AtomicBool::new(false)),
            key_state: ks,
            supervisor_control_token: String::new(),
        });
        let sep_json =
            crate::server::handle_cluster_status(axum::extract::State(separate_state.clone()))
                .await
                .0;
        assert_eq!(sep_json["transport"], "Authenticated TCP (loopback)");
        assert_eq!(sep_json["connected"], true);
        assert_eq!(sep_json["cluster_status"], "ONLINE");

        // 3. Disconnected separate loopback worker reports disconnected.
        separate_state.coordinator.lock().await.transport = None;
        let disc_json = crate::server::handle_cluster_status(axum::extract::State(separate_state))
            .await
            .0;
        assert_eq!(disc_json["transport"], "Worker Disconnected");
        assert_eq!(disc_json["connected"], false);
        assert_eq!(disc_json["cluster_status"], "WORKER_DISCONNECTED");
    }
}
