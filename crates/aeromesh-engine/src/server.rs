//! AeroMESH Secure Control Surface & API Server
//!
//! Threat Model (SEC-01):
//! - Browser -> Web Gateway (7860): Binds 127.0.0.1 by default. Remote exposure requires Tailscale with ACLs.
//! - Gateway -> Coordinator Axum (8080): Binds 127.0.0.1 by default. Authenticated via Bearer token matching AEROMESH_API_KEY.
//! - Coordinator -> Worker TCP (50052): Authenticated via mutual SHA-256 handshake secret (AEROMESH_WORKER_SECRET) over Tailscale Direct WireGuard.
//! - /health endpoint is explicitly exempted from auth for cluster health probes and liveness checks.

use anyhow::Result;
use axum::{
    error_handling::HandleErrorLayer,
    extract::{rejection::JsonRejection, State},
    http::{HeaderValue, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio::sync::Mutex;
use tokio_stream::wrappers::ReceiverStream;
use tower::{buffer::BufferLayer, limit::RateLimitLayer, ServiceBuilder};
use tower_http::cors::{Any, CorsLayer};
use tracing::{error, info};

use crate::pipeline::{
    build_worker_control_router, execute_supervisor_rotation, CoordinatorStatus,
    PipelineCoordinatorClient, RotateClusterKeyRequest,
};
use crate::slice_loader::ChatTemplateFormat;

// ---------------------------------------------------------------------------
// Standard OpenAI Error Envelope (FIX-06 & FIX-07)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ApiErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub param: Option<String>,
    pub code: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ApiErrorResponse {
    pub error: ApiErrorDetail,
}

impl ApiErrorResponse {
    pub fn new(
        message: impl Into<String>,
        error_type: impl Into<String>,
        code: Option<&str>,
    ) -> Self {
        Self {
            error: ApiErrorDetail {
                message: message.into(),
                error_type: error_type.into(),
                param: None,
                code: code.map(|c| c.to_string()),
            },
        }
    }

    pub fn with_param(
        message: impl Into<String>,
        error_type: impl Into<String>,
        param: Option<&str>,
        code: Option<&str>,
    ) -> Self {
        Self {
            error: ApiErrorDetail {
                message: message.into(),
                error_type: error_type.into(),
                param: param.map(|p| p.to_string()),
                code: code.map(|c| c.to_string()),
            },
        }
    }

    pub fn unauthorized(msg: &str) -> (StatusCode, Json<Self>) {
        (
            StatusCode::UNAUTHORIZED,
            Json(Self::new(
                msg,
                "authentication_error",
                Some("invalid_api_key"),
            )),
        )
    }

    pub fn bad_request(msg: &str) -> (StatusCode, Json<Self>) {
        (
            StatusCode::BAD_REQUEST,
            Json(Self::new(msg, "invalid_request_error", None)),
        )
    }

    pub fn bad_request_with_param(
        msg: impl Into<String>,
        param: Option<&str>,
        code: Option<&str>,
    ) -> (StatusCode, Json<Self>) {
        (
            StatusCode::BAD_REQUEST,
            Json(Self::with_param(msg, "invalid_request_error", param, code)),
        )
    }

    pub fn unprocessable(
        msg: impl Into<String>,
        param: Option<&str>,
        code: Option<&str>,
    ) -> (StatusCode, Json<Self>) {
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(Self::with_param(msg, "invalid_request_error", param, code)),
        )
    }

    pub fn service_unavailable(
        msg: impl Into<String>,
        code: Option<&str>,
    ) -> (StatusCode, Json<Self>) {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(Self::with_param(msg, "model_unavailable", None, code)),
        )
    }

    pub fn not_found(msg: impl Into<String>, param: Option<&str>) -> (StatusCode, Json<Self>) {
        (
            StatusCode::NOT_FOUND,
            Json(Self::with_param(
                msg,
                "invalid_request_error",
                param,
                Some("not_found"),
            )),
        )
    }

    pub fn internal(msg: impl Into<String>) -> (StatusCode, Json<Self>) {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(Self::new(msg, "api_error", None)),
        )
    }
}

/// Constant-time string comparison using SHA-256 digests to prevent timing leaks.
pub fn constant_time_eq_str(a: &str, b: &str) -> bool {
    let hash_a = Sha256::digest(a.as_bytes());
    let hash_b = Sha256::digest(b.as_bytes());
    let mut diff = 0u8;
    for (x, y) in hash_a.iter().zip(hash_b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Automatically loads `.env` variables from writable data_dir, CWD, or install_dir.
pub fn load_dotenv_if_present() {
    for path in aeromesh_core::env_search_paths() {
        if let Ok(content) = std::fs::read_to_string(&path) {
            for line in content.lines() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                if let Some((k, v)) = line.split_once('=') {
                    let k = k.trim();
                    let v = v.trim().trim_matches('"').trim_matches('\'');
                    if std::env::var(k).is_err() {
                        std::env::set_var(k, v);
                    }
                }
            }
            break;
        }
    }
}

/// Accumulates raw byte chunks to guarantee multi-byte UTF-8 character boundaries are never split across SSE chunks.
#[derive(Debug, Default)]
pub struct Utf8StreamAccumulator {
    buffer: Vec<u8>,
}

impl Utf8StreamAccumulator {
    pub fn new() -> Self {
        Self {
            buffer: Vec::with_capacity(256),
        }
    }

    pub fn push_bytes(&mut self, incoming: &[u8]) -> String {
        self.buffer.extend_from_slice(incoming);

        // Find the longest valid UTF-8 prefix
        let valid_len = match std::str::from_utf8(&self.buffer) {
            Ok(_) => self.buffer.len(),
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                if let Some(err_len) = e.error_len() {
                    if valid_up_to == 0 {
                        // Drop the invalid byte(s) at the buffer head so stream is not permanently muted
                        self.buffer.drain(..err_len);
                        return self.push_bytes(&[]);
                    }
                }
                valid_up_to
            }
        };

        if valid_len > 0 {
            let valid_str =
                unsafe { std::str::from_utf8_unchecked(&self.buffer[..valid_len]) }.to_string();
            self.buffer.drain(..valid_len);
            valid_str
        } else {
            String::new()
        }
    }

    pub fn flush_remaining(&mut self) -> String {
        if self.buffer.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.buffer).to_string();
        self.buffer.clear();
        out
    }
}

// ---------------------------------------------------------------------------
// OpenAI API Compatible DTOs
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    /// Extracts flattened text content from string or multimodal OpenAI content-part arrays.
    pub fn text_content(&self) -> String {
        match &self.content {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Array(parts)) => {
                let mut chunks = Vec::new();
                for p in parts {
                    if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                        if !t.is_empty() {
                            chunks.push(t.to_string());
                        }
                    } else if let Some(s) = p.as_str() {
                        if !s.is_empty() {
                            chunks.push(s.to_string());
                        }
                    }
                }
                chunks.join("\n")
            }
            Some(serde_json::Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub session_id: Option<u64>,
    #[serde(default)]
    pub reasoning: Option<bool>,
    #[serde(default)]
    pub tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    pub response_format: Option<serde_json::Value>,
}

impl ChatCompletionRequest {
    /// Validates the request according to OpenAI API constraints and AeroMESH engine limits.
    /// Returns HTTP 422 Unprocessable Entity with standard ApiErrorResponse on failure.
    pub fn validate(&self) -> Result<(), (StatusCode, Json<ApiErrorResponse>)> {
        // 1. messages array cannot be empty
        if self.messages.is_empty() {
            return Err(ApiErrorResponse::unprocessable(
                "'messages' array cannot be empty. At least one message is required.",
                Some("messages"),
                Some("missing_required_field"),
            ));
        }

        // 2. Validate each message in the array
        for (i, msg) in self.messages.iter().enumerate() {
            let role = msg.role.trim().to_lowercase();
            if role.is_empty() {
                return Err(ApiErrorResponse::unprocessable(
                    format!("Message at index {} has an empty 'role'. Expected 'system', 'user', or 'assistant'.", i),
                    Some("messages.role"),
                    Some("invalid_value"),
                ));
            }
            if !matches!(
                role.as_str(),
                "system" | "user" | "assistant" | "tool" | "function"
            ) {
                return Err(ApiErrorResponse::unprocessable(
                    format!("Message at index {} has an invalid role '{}'. Allowed roles: 'system', 'user', 'assistant', 'tool', 'function'.", i, msg.role),
                    Some("messages.role"),
                    Some("invalid_value"),
                ));
            }
            let has_tool_calls = msg
                .tool_calls
                .as_ref()
                .map(|tc| !tc.is_empty())
                .unwrap_or(false);
            if msg.text_content().trim().is_empty() && !(role == "assistant" && has_tool_calls) {
                return Err(ApiErrorResponse::unprocessable(
                    format!("Message at index {} has empty 'content'.", i),
                    Some("messages.content"),
                    Some("empty_content"),
                ));
            }
        }

        // 3. Validate temperature (must be finite and 0.0 <= t <= 2.0)
        if let Some(t) = self.temperature {
            if t.is_nan() || t.is_infinite() || !(0.0..=2.0).contains(&t) {
                return Err(ApiErrorResponse::unprocessable(
                    format!(
                        "'temperature' must be a finite number between 0.0 and 2.0, got {}",
                        t
                    ),
                    Some("temperature"),
                    Some("invalid_value"),
                ));
            }
        }

        // 4. Validate top_p (must be finite and 0.0 <= p <= 1.0)
        if let Some(p) = self.top_p {
            if p.is_nan() || p.is_infinite() || !(0.0..=1.0).contains(&p) {
                return Err(ApiErrorResponse::unprocessable(
                    format!(
                        "'top_p' must be a finite number between 0.0 and 1.0, got {}",
                        p
                    ),
                    Some("top_p"),
                    Some("invalid_value"),
                ));
            }
        }

        // 5. Validate max_tokens (1 <= m <= 32768)
        if let Some(m) = self.max_tokens {
            if m == 0 || m > 32768 {
                return Err(ApiErrorResponse::unprocessable(
                    format!(
                        "'max_tokens' must be an integer between 1 and 32768, got {}",
                        m
                    ),
                    Some("max_tokens"),
                    Some("invalid_value"),
                ));
            }
        }

        // 6. Validate model if provided
        if let Some(ref m) = self.model {
            if m.trim().is_empty() {
                return Err(ApiErrorResponse::unprocessable(
                    "'model' parameter cannot be empty when specified.",
                    Some("model"),
                    Some("invalid_value"),
                ));
            }
        }

        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatMessage,
    pub finish_reason: String,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<serde_json::Value>>,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionChunkChoice {
    pub index: usize,
    pub delta: ChatCompletionChunkDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChunkChoice>,
}

// ---------------------------------------------------------------------------
// Pipeline HTTP Server
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterMeta {
    pub model_path: String,
    pub local_layer_start: usize,
    pub local_layer_end: usize,
    pub total_layers: usize,
    pub hidden_dim: usize,
    pub workers: Vec<String>,
    /// True when the coordinator owns an in-process Stage 2 worker. Captured in
    /// the same snapshot as the rest of the cluster metadata so status labels
    /// remain stable while generation holds the coordinator lock.
    pub attached_worker: bool,
}

pub struct AppState {
    pub coordinator: Mutex<PipelineCoordinatorClient>,
    pub model_name: Mutex<String>,
    pub cluster_meta: std::sync::RwLock<ClusterMeta>,
    pub abort_flag: Arc<std::sync::atomic::AtomicBool>,
    pub key_state: Arc<aeromesh_core::ClusterKeyState>,
    pub supervisor_control_token: String,
}

pub struct PipelineHttpServer {
    state: Arc<AppState>,
}

impl PipelineHttpServer {
    pub fn new(coordinator: PipelineCoordinatorClient, model_name: String) -> Self {
        let token = std::env::var("AEROMESH_SUPERVISOR_TOKEN").unwrap_or_default();
        Self::new_with_supervisor_token(coordinator, model_name, token)
    }

    pub fn new_with_supervisor_token(
        coordinator: PipelineCoordinatorClient,
        model_name: String,
        supervisor_control_token: String,
    ) -> Self {
        let meta = ClusterMeta {
            model_path: coordinator.model_path.to_string_lossy().to_string(),
            local_layer_start: coordinator.local_slice.layer_start,
            local_layer_end: coordinator.local_slice.layer_end,
            total_layers: coordinator.total_layers,
            hidden_dim: coordinator.hidden_dim,
            workers: coordinator
                .worker_addrs
                .iter()
                .map(|w| w.to_string())
                .collect(),
            attached_worker: coordinator.local_worker.is_some(),
        };

        let abort_flag = coordinator.abort_flag.clone();
        let key_state = coordinator.key_state.clone();
        Self {
            state: Arc::new(AppState {
                coordinator: Mutex::new(coordinator),
                model_name: Mutex::new(model_name),
                cluster_meta: std::sync::RwLock::new(meta),
                abort_flag,
                key_state,
                supervisor_control_token,
            }),
        }
    }

    pub fn build_internal_control_router(state: Arc<AppState>) -> Router {
        Router::new()
            .route(
                "/internal/rotate-cluster-key",
                post(handle_internal_rotate_cluster_key),
            )
            .with_state(state)
    }

    pub async fn run(&self, host: &str, port: u16) -> Result<()> {
        load_dotenv_if_present();

        let cors = build_cors_layer();

        // 1. Define Rate Limit Error Handler (Maps Tower BoxError to Axum 429 Response)
        let map_rate_limit_error = |msg: &'static str| {
            HandleErrorLayer::new(move |err: tower::BoxError| async move {
                (
                    StatusCode::TOO_MANY_REQUESTS,
                    Json(ApiErrorResponse::new(
                        format!("{}: {}", msg, err),
                        "rate_limit_error",
                        Some("rate_limit_exceeded"),
                    )),
                )
            })
        };

        // 2. Build Health Limiter (60 requests per 60 seconds)
        let health_rate_limiter = ServiceBuilder::new()
            .layer(map_rate_limit_error("Health probe rate limit exceeded"))
            .layer(BufferLayer::new(1024))
            .layer(RateLimitLayer::new(60, Duration::from_secs(60)));

        // 3. Build Completions Limiter (15 requests per 60 seconds)
        let completions_rate_limiter = ServiceBuilder::new()
            .layer(map_rate_limit_error("Chat completions rate limit exceeded"))
            .layer(BufferLayer::new(128))
            .layer(RateLimitLayer::new(15, Duration::from_secs(60)));

        // 4. Create Sub-Routers to isolate rate limit pools
        let health_router = Router::new()
            .route("/health", get(handle_health))
            .layer(health_rate_limiter);

        let completions_router = Router::new()
            .route("/v1/chat/completions", post(handle_chat_completions))
            .route("/api/chat", post(handle_chat_completions))
            .route("/api/chat/stream", post(handle_chat_completions))
            .layer(completions_rate_limiter);

        let api_router = Router::new()
            .merge(health_router)
            .merge(completions_router)
            .route("/v1/models", get(handle_models))
            .route("/api/model/switch", post(handle_switch_model))
            .route("/v1/models/load", post(handle_switch_model))
            .route("/api/cluster/status", get(handle_cluster_status))
            .route("/api/chat/abort", post(handle_chat_abort))
            .layer(axum::middleware::from_fn(auth_middleware))
            .layer(cors)
            .with_state(self.state.clone());

        // 5. Assemble Final Router (internal control route uses supervisor token, isolated from API Bearer middleware)
        let control_router = Self::build_internal_control_router(self.state.clone());
        let app = api_router.merge(control_router);

        let addr: SocketAddr = format!("{}:{}", host, port).parse()?;
        info!(addr = %addr, "🌐 AeroMesh OpenAI-Compatible SSE API Server Listening");

        let listener = tokio::net::TcpListener::bind(addr).await?;
        // Supervisor-owned launches announce the *bound* listener (which may differ
        // from the requested address, e.g. a wildcard bind) so the gateway can prove
        // this exact child owns the configured backend port before rotating its key.
        // The marker carries no credential material.
        if !self.state.supervisor_control_token.trim().is_empty() {
            let bound_addr = listener.local_addr()?;
            println!("AEROMESH_LISTENER_READY addr={bound_addr}");
        }
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await?;

        Ok(())
    }
}

async fn handle_internal_rotate_cluster_key(
    State(state): State<Arc<AppState>>,
    peer_info: Option<axum::extract::ConnectInfo<SocketAddr>>,
    headers: axum::http::HeaderMap,
    Json(req): Json<RotateClusterKeyRequest>,
) -> (StatusCode, Json<serde_json::Value>) {
    let peer_ip = peer_info.map(|c| c.0.ip());
    match execute_supervisor_rotation(
        &state.key_state,
        &headers,
        peer_ip,
        &state.supervisor_control_token,
        &req,
    )
    .await
    {
        Ok((epoch, revoked_sessions)) => {
            if let Ok(mut coord) = state.coordinator.try_lock() {
                coord.revoke_transport().await;
            }
            let _ = build_worker_control_router;
            (
                StatusCode::OK,
                Json(serde_json::json!({
                    "ok": true,
                    "epoch": epoch,
                    "revoked_sessions": revoked_sessions,
                })),
            )
        }
        Err((status, payload)) => (status, Json(payload)),
    }
}

/// Builds strict CORS policy allowing only local web UI origins (127.0.0.1:7860 & localhost:7860)
/// with optional AEROMESH_ALLOWED_ORIGIN environment variable extension.
pub fn build_cors_layer() -> CorsLayer {
    let mut allowed_origins = vec![
        "http://127.0.0.1:7860"
            .parse::<HeaderValue>()
            .expect("valid origin"),
        "http://localhost:7860"
            .parse::<HeaderValue>()
            .expect("valid origin"),
    ];

    if let Ok(custom_origins) = std::env::var("AEROMESH_ALLOWED_ORIGIN") {
        for origin in custom_origins.split(',') {
            let trimmed = origin.trim();
            if !trimmed.is_empty() {
                if let Ok(val) = trimmed.parse::<HeaderValue>() {
                    allowed_origins.push(val);
                }
            }
        }
    }

    CorsLayer::new()
        .allow_origin(allowed_origins)
        .allow_methods(Any) // Allow GET, POST, OPTIONS for SSE compatibility
        .allow_headers(Any) // Allow Authorization, Content-Type, etc.
}

async fn auth_middleware(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Result<Response, (StatusCode, Json<ApiErrorResponse>)> {
    let path = req.uri().path();
    // Exempt OPTIONS preflight requests and /health endpoint for cluster probes and heartbeat
    if req.method() == axum::http::Method::OPTIONS || path == "/health" {
        return Ok(next.run(req).await);
    }

    let expected_key = std::env::var("AEROMESH_API_KEY").unwrap_or_default();
    if expected_key.trim().is_empty() {
        error!("🚨 AEROMESH_API_KEY environment variable is not configured on coordinator");
        return Err(ApiErrorResponse::unauthorized(
            "AEROMESH_API_KEY is not configured on coordinator",
        ));
    }

    let auth_header = req
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|val| val.to_str().ok());

    let token = match auth_header {
        Some(h) if h.starts_with("Bearer ") => h.trim_start_matches("Bearer ").trim(),
        _ => {
            return Err(ApiErrorResponse::unauthorized(
                "Missing or malformed Authorization header. Expected 'Bearer <AEROMESH_API_KEY>'",
            ));
        }
    };

    if !constant_time_eq_str(token, expected_key.trim()) {
        return Err(ApiErrorResponse::unauthorized(
            "Invalid API key provided in Bearer token",
        ));
    }

    Ok(next.run(req).await)
}

async fn handle_health(
    State(state): State<Arc<AppState>>,
) -> (StatusCode, Json<serde_json::Value>) {
    let (status_code, state_str) = match state.coordinator.try_lock() {
        Ok(coord) => match coord.status {
            CoordinatorStatus::Ready => (StatusCode::OK, "online_idle"),
            CoordinatorStatus::Loading(_) => (StatusCode::SERVICE_UNAVAILABLE, "model_loading"),
            CoordinatorStatus::Failed(_) => (StatusCode::SERVICE_UNAVAILABLE, "model_failed"),
            CoordinatorStatus::Closed => (StatusCode::SERVICE_UNAVAILABLE, "model_closed"),
        },
        Err(_) => (StatusCode::OK, "online_generating"),
    };

    (
        status_code,
        Json(serde_json::json!({
            "status": if status_code == StatusCode::OK { "ok" } else { "unavailable" },
            "state": state_str,
            "service": "aeromesh-coordinator"
        })),
    )
}

#[derive(Debug, Deserialize)]
pub struct SwitchModelRequest {
    pub model: String,
}

async fn handle_switch_model(
    State(state): State<Arc<AppState>>,
    Json(req): Json<SwitchModelRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<serde_json::Value>)> {
    let model_req = req.model.trim().to_string();
    let model_path = match aeromesh_core::resolve_confined_model_path(&model_req) {
        Ok(p) => p,
        Err(e) => {
            return Err((
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({
                    "status": "error",
                    "message": e.to_string()
                })),
            ));
        }
    };

    info!(target = %model_path.display(), "Switching coordinator active model...");
    let mut coord = state.coordinator.lock().await;
    if let Err(e) = coord.switch_model(&model_path).await {
        error!(error = %e, "Failed to switch model");
        return Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({
                "status": "error",
                "message": format!("Failed to switch model: {e:#}")
            })),
        ));
    }

    if let Ok(mut meta) = state.cluster_meta.write() {
        meta.model_path = coord.model_path.to_string_lossy().to_string();
        meta.local_layer_start = coord.local_slice.layer_start;
        meta.local_layer_end = coord.local_slice.layer_end;
        meta.total_layers = coord.total_layers;
        meta.hidden_dim = coord.hidden_dim;
        meta.workers = coord.worker_addrs.iter().map(|w| w.to_string()).collect();
        meta.attached_worker = coord.local_worker.is_some();
    }

    let actual_name = model_path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or(model_req);

    let mut mn = state.model_name.lock().await;
    *mn = actual_name.clone();

    Ok(Json(serde_json::json!({
        "status": "ok",
        "active_model": actual_name,
        "total_layers": coord.total_layers,
        "hidden_dim": coord.hidden_dim
    })))
}

async fn handle_models(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let mut model_list = Vec::new();
    let current_model = state.model_name.lock().await.clone();
    let ready = state
        .coordinator
        .try_lock()
        .map_or(true, |coord| coord.is_ready());

    // Check configured models directories (%LOCALAPPDATA%\AeroMesh\models, ./models, etc.)
    let mut seen = std::collections::HashSet::new();
    for dir in aeromesh_core::model_search_dirs() {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("gguf") {
                    let name = path
                        .file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .to_string();
                    if crate::gguf_slicer::is_stage_slice_name(&name)
                        || name.starts_with(".aeromesh_")
                        || !seen.insert(name.clone())
                    {
                        continue;
                    }
                    model_list.push(serde_json::json!({
                        "id": name,
                        "object": "model",
                        "created": SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs(),
                        "owned_by": "local_disk",
                        "is_active": ready && name == current_model
                    }));
                }
            }
        }
    }

    if model_list.is_empty() {
        model_list.push(serde_json::json!({
            "id": current_model,
            "object": "model",
            "created": SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs(),
            "owned_by": "aeromesh-cluster",
            "is_active": ready
        }));
    }

    Json(serde_json::json!({
        "object": "list",
        "data": model_list
    }))
}

pub(crate) async fn handle_cluster_status(
    State(state): State<Arc<AppState>>,
) -> Json<serde_json::Value> {
    let is_busy = state.coordinator.try_lock().is_err();
    let state_str = if is_busy {
        "online_generating"
    } else {
        "online_idle"
    };

    let current_model = state.model_name.lock().await.clone();
    let meta = match state.cluster_meta.read() {
        Ok(m) => m.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };

    let has_workers = !meta.workers.is_empty();
    let is_attached = meta.attached_worker;
    let (is_connected, measured_rtt_ms) = if is_attached {
        (true, Some(0.0))
    } else if has_workers {
        if let Ok(coord) = state.coordinator.try_lock() {
            (coord.transport.is_some(), coord.last_rtt_ms)
        } else {
            (true, None)
        }
    } else {
        (true, Some(0.0))
    };

    let primary_worker_ip = meta
        .workers
        .first()
        .and_then(|w| w.parse::<SocketAddr>().ok())
        .map(|a| a.ip());
    let is_loopback_worker = primary_worker_ip.is_some_and(|ip| ip.is_loopback());
    let is_tailscale_worker = match primary_worker_ip {
        Some(std::net::IpAddr::V4(v4)) => {
            let o = v4.octets();
            o[0] == 100 && (o[1] & 0xC0) == 64
        }
        _ => false,
    };

    let (transport, link_badge, is_direct_wireguard) = if is_attached {
        ("In-process local worker", "In-Process Local Mesh", false)
    } else if !has_workers {
        (
            "Local Single-Node GPU/CPU Execution",
            "Standalone Node",
            false,
        )
    } else if !is_connected {
        ("Worker Disconnected", "Worker Offline", false)
    } else if is_loopback_worker {
        (
            "Authenticated TCP (loopback)",
            "Authenticated Loopback TCP",
            false,
        )
    } else if is_tailscale_worker {
        (
            "Tailscale Direct WireGuard",
            "Direct WireGuard (P2P Mesh)",
            true,
        )
    } else {
        ("Wi-Fi / LAN Direct TCP", "LAN Direct TCP", false)
    };
    let (codec_name, bytes_per_elem) = match std::env::var("AEROMESH_ACTIVATION_DTYPE")
        .unwrap_or_else(|_| "int8".to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "bf16" | "bfloat16" => ("BFloat16 Lossless Range (50% Wire Reduction)", 2.0),
        "fp16" | "float16" => ("FP16 Half Precision (50% Wire Reduction)", 2.0),
        "fp8" | "fp8_e4m3" => ("FP8-E4M3 Dynamic Range (75% Wire Reduction)", 1.0),
        "int8" => ("Per-Row INT8 Dynamic Scaling (75% Wire Reduction)", 1.0),
        _ => ("Raw FP32 Uncompressed", 4.0),
    };
    let extra_overhead = if bytes_per_elem == 1.0 && meta.hidden_dim >= 256 {
        52.0
    } else {
        0.0
    };
    let per_token_kb = if is_attached || !has_workers {
        0.0
    } else {
        (meta.hidden_dim as f64 * bytes_per_elem + extra_overhead + 44.0) / 1024.0
    };

    let cluster_status = if is_attached || (has_workers && is_connected) {
        "ONLINE"
    } else if !has_workers {
        "STANDALONE"
    } else {
        "WORKER_DISCONNECTED"
    };

    Json(serde_json::json!({
        "state": if !is_attached && !is_connected && has_workers { "worker_unreachable" } else { state_str },
        "status": "ok",
        "connected": is_connected,
        "attached_worker": is_attached,
        "cluster_status": cluster_status,
        "active_model": current_model,
        "transport": transport,
        "is_direct_wireguard": is_direct_wireguard,
        "rtt_ms": measured_rtt_ms.unwrap_or(0.0),
        "link_badge": link_badge,
        "per_token_kb": format!("{:.2} KB/tok", per_token_kb),
        "quantization": codec_name,
        "coordinator": {
            "model": meta.model_path,
            "local_layers": format!("{}..={}", meta.local_layer_start, meta.local_layer_end),
            "total_layers": meta.total_layers,
            "hidden_dim": meta.hidden_dim,
            "transport": transport
        },
        "local_stage": {
            "layer_start": meta.local_layer_start,
            "layer_end": meta.local_layer_end
        },
        "total_layers": meta.total_layers,
        "hidden_dim": meta.hidden_dim,
        "workers": meta.workers,
        "worker_nodes": meta.workers,
        "nodes_count": meta.workers.len() + 1
    }))
}

async fn handle_chat_abort(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    info!("🛑 Received explicit generation abort request via /api/chat/abort");
    state
        .abort_flag
        .store(true, std::sync::atomic::Ordering::SeqCst);
    Json(serde_json::json!({
        "status": "aborted",
        "message": "Generation abort signal acknowledged"
    }))
}

fn sanitize_chat_content(content: &str) -> String {
    let mut clean = content.trim().to_string();
    for tag in &[
        "<|im_start|>",
        "<|im_end|>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<｜begin of sentence｜>",
        "<｜end of sentence｜>",
        "<|endoftext|>",
        "<|eot_id|>",
        "</s>",
    ] {
        clean = clean.replace(tag, "");
    }
    clean.trim().to_string()
}

fn build_tool_and_json_system_directive(
    tools: Option<&[serde_json::Value]>,
    tool_choice: Option<&serde_json::Value>,
    response_format: Option<&serde_json::Value>,
) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();

    let tool_choice_is_none = tool_choice
        .and_then(|v| v.as_str())
        .map(|s| s.eq_ignore_ascii_case("none"))
        .unwrap_or(false);

    if let Some(tool_list) = tools {
        if !tool_list.is_empty() && !tool_choice_is_none {
            let tools_json = serde_json::to_string_pretty(tool_list).unwrap_or_default();
            let mut directive = format!(
                "# Tools\nYou may call one or more functions to assist with the user query.\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{}\n</tools>\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{{\"name\": \"<function-name>\", \"arguments\": {{<args-json-object>}}}}\n</tool_call>",
                tools_json
            );
            if let Some(tc) = tool_choice {
                if tc
                    .as_str()
                    .map(|s| s.eq_ignore_ascii_case("required"))
                    .unwrap_or(false)
                {
                    directive.push_str("\nYou MUST call at least one of the provided tools using <tool_call></tool_call>.");
                } else if let Some(forced_name) = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                {
                    if !forced_name.trim().is_empty() {
                        directive.push_str(&format!(
                            "\nYou MUST call the function \"{}\" using <tool_call></tool_call>.",
                            forced_name.trim()
                        ));
                    }
                }
            }
            parts.push(directive);
        }
    }

    if let Some(rf) = response_format {
        let rf_type = rf.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if rf_type == "json_object" {
            parts.push(
                "# Output Format\nYou MUST respond with a single valid JSON object only. Do not include markdown fences or explanatory prose outside the JSON object."
                    .to_string(),
            );
        } else if rf_type == "json_schema" {
            let schema_str = rf
                .get("json_schema")
                .map(|s| serde_json::to_string(s).unwrap_or_default())
                .unwrap_or_default();
            parts.push(format!(
                "# Output Format\nYou MUST respond with a single valid JSON object matching this schema: {}. Do not include markdown fences or prose.",
                schema_str
            ));
        }
    }

    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n\n"))
    }
}

fn strip_json_code_fence(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.starts_with("```") {
        if let Some(first_nl) = trimmed.find('\n') {
            let inner = &trimmed[first_nl + 1..];
            if let Some(close_idx) = inner.rfind("```") {
                let candidate = inner[..close_idx].trim();
                if serde_json::from_str::<serde_json::Value>(candidate).is_ok() {
                    return candidate.to_string();
                }
            }
        }
    }
    if serde_json::from_str::<serde_json::Value>(trimmed).is_ok() {
        return trimmed.to_string();
    }
    text.to_string()
}

fn extract_tool_calls_from_text(
    text: &str,
    session_id: u64,
    allowed_names: Option<&std::collections::HashSet<String>>,
) -> Option<Vec<serde_json::Value>> {
    let mut calls = Vec::new();
    let mut rest = text;
    let mut idx = 0usize;
    while let Some(start) = rest.find("<tool_call>") {
        let after_start = &rest[start + "<tool_call>".len()..];
        let Some(end) = after_start.find("</tool_call>") else {
            break;
        };
        let raw = after_start[..end].trim();
        if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(raw) {
            if let Some(name) = parsed.get("name").and_then(|v| v.as_str()) {
                let is_allowed = allowed_names
                    .map(|set| set.is_empty() || set.contains(name))
                    .unwrap_or(true);
                if is_allowed {
                    let args_val = parsed
                        .get("arguments")
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({}));
                    let args_str = match args_val {
                        serde_json::Value::String(s) => s,
                        other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".to_string()),
                    };
                    calls.push(serde_json::json!({
                        "id": format!("call_{}_{}", session_id, idx),
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": args_str
                        }
                    }));
                    idx += 1;
                }
            }
        }
        rest = &after_start[end + "</tool_call>".len()..];
    }
    if calls.is_empty() {
        None
    } else {
        Some(calls)
    }
}

fn format_message_body(msg: &ChatMessage) -> String {
    let role = msg.role.trim().to_lowercase();
    let base = sanitize_chat_content(&msg.text_content());
    if role == "tool" || role == "function" {
        let label = msg
            .name
            .as_deref()
            .or(msg.tool_call_id.as_deref())
            .unwrap_or("tool");
        return format!(
            "<tool_response name=\"{}\">\n{}\n</tool_response>",
            label, base
        );
    }
    if role == "assistant" {
        if let Some(ref tc) = msg.tool_calls {
            if !tc.is_empty() {
                let serialized = serde_json::to_string(tc).unwrap_or_default();
                if base.is_empty() {
                    return format!("<tool_call>\n{}\n</tool_call>", serialized);
                }
                return format!("{}\n<tool_call>\n{}\n</tool_call>", base, serialized);
            }
        }
    }
    base
}

fn format_chat_prompt(
    messages: &[ChatMessage],
    format: ChatTemplateFormat,
    is_reasoning: bool,
    extra_system: Option<&str>,
) -> String {
    if messages.is_empty() {
        return String::new();
    }

    match format {
        ChatTemplateFormat::DeepSeek => {
            let mut prompt = String::new();
            let mut system_text = String::new();
            if let Some(extra) = extra_system {
                system_text.push_str(extra);
            }

            for msg in messages {
                let role = msg.role.trim().to_lowercase();
                let clean = format_message_body(msg);
                if clean.is_empty() {
                    continue;
                }
                if role == "system" {
                    if !system_text.is_empty() {
                        system_text.push('\n');
                    }
                    system_text.push_str(&clean);
                }
            }

            let mut is_first_user = true;
            for msg in messages {
                let role = msg.role.trim().to_lowercase();
                let clean = format_message_body(msg);
                if clean.is_empty() || role == "system" {
                    continue;
                }

                if role == "user" || role == "tool" || role == "function" {
                    prompt.push_str("<｜User｜>");
                    if is_first_user && !system_text.is_empty() {
                        prompt.push_str(&system_text);
                        prompt.push_str("\n\n");
                    }
                    prompt.push_str(&clean);
                    is_first_user = false;
                } else if role == "assistant" {
                    prompt.push_str("<｜Assistant｜>");
                    prompt.push_str(&clean);
                    prompt.push_str("<｜end of sentence｜>");
                }
            }

            prompt.push_str("<｜Assistant｜>");
            if is_reasoning {
                prompt.push_str("<think>\n");
            }
            prompt
        }
        ChatTemplateFormat::ChatML => {
            let mut prompt = String::new();
            let has_system = messages
                .iter()
                .any(|m| m.role.eq_ignore_ascii_case("system"));
            if !has_system {
                if let Some(extra) = extra_system {
                    prompt.push_str(&format!("<|im_start|>system\n{}<|im_end|>\n", extra));
                } else if !is_reasoning {
                    prompt.push_str(
                        "<|im_start|>system\nYou are a helpful, intelligent AI assistant.<|im_end|>\n",
                    );
                }
            }

            let mut appended_extra = !has_system;
            for msg in messages {
                let role = msg.role.trim().to_lowercase();
                let mut clean = format_message_body(msg);
                if clean.is_empty() {
                    continue;
                }
                if role == "system" && !appended_extra {
                    if let Some(extra) = extra_system {
                        clean.push_str("\n\n");
                        clean.push_str(extra);
                    }
                    appended_extra = true;
                }
                let mapped_role = if role == "tool" || role == "function" {
                    "user"
                } else {
                    role.as_str()
                };
                prompt.push_str(&format!(
                    "<|im_start|>{}\n{}<|im_end|>\n",
                    mapped_role, clean
                ));
            }

            prompt.push_str("<|im_start|>assistant\n");
            if is_reasoning {
                prompt.push_str("<think>\n");
            }
            prompt
        }
        ChatTemplateFormat::Llama3 => {
            let mut prompt = String::new();
            prompt.push_str("<|begin_of_text|>");
            if let Some(extra) = extra_system {
                prompt.push_str(&format!(
                    "<|start_header_id|>system<|end_header_id|>\n\n{}<|eot_id|>",
                    extra
                ));
            }
            for msg in messages {
                let role = msg.role.trim().to_lowercase();
                let clean = format_message_body(msg);
                if clean.is_empty() {
                    continue;
                }
                prompt.push_str(&format!(
                    "<|start_header_id|>{role}<|end_header_id|>\n\n{clean}<|eot_id|>"
                ));
            }
            prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            prompt
        }
        ChatTemplateFormat::Raw => {
            let mut prompt = String::new();
            if let Some(extra) = extra_system {
                prompt.push_str(&format!("system: {}\n", extra));
            }
            for msg in messages {
                let role = msg.role.trim().to_lowercase();
                let clean = format_message_body(msg);
                if !clean.is_empty() {
                    prompt.push_str(&format!("{}: {}\n", role, clean));
                }
            }
            prompt.push_str("assistant: ");
            prompt
        }
    }
}

async fn handle_chat_completions(
    State(state): State<Arc<AppState>>,
    req_res: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match req_res {
        Ok(r) => r,
        Err(rejection) => {
            return ApiErrorResponse::bad_request_with_param(
                format!("Invalid JSON payload: {}", rejection.body_text()),
                Some("body"),
                Some("invalid_json"),
            )
            .into_response();
        }
    };

    // FIX-06 & FIX-07: Validate parameters and return standard HTTP 422 on failure
    if let Err(err_resp) = req.validate() {
        return err_resp.into_response();
    }

    // Auto-switch model if request specifies a different confined model
    if let Some(ref target_model) = req.model {
        let current_mn = state.model_name.lock().await.clone();
        if target_model != &current_mn {
            if let Ok(model_path) = aeromesh_core::resolve_confined_model_path(target_model) {
                let mut coord = state.coordinator.lock().await;
                if let Err(e) = coord.switch_model(&model_path).await {
                    error!(error = %e, target_model = %target_model, "Failed to switch model on chat request");
                    return ApiErrorResponse::internal(format!(
                        "Failed to switch to requested model '{}': {}",
                        target_model, e
                    ))
                    .into_response();
                } else {
                    let actual_name = model_path
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| target_model.clone());
                    let mut mn = state.model_name.lock().await;
                    *mn = actual_name;
                    if let Ok(mut meta) = state.cluster_meta.write() {
                        meta.model_path = coord.model_path.to_string_lossy().to_string();
                        meta.local_layer_start = coord.local_slice.layer_start;
                        meta.local_layer_end = coord.local_slice.layer_end;
                        meta.total_layers = coord.total_layers;
                        meta.hidden_dim = coord.hidden_dim;
                        meta.workers = coord.worker_addrs.iter().map(|w| w.to_string()).collect();
                        meta.attached_worker = coord.local_worker.is_some();
                    }
                }
            }
        }
    }

    // Readiness check: ensure model is fully loaded and query format & context window
    let (chat_format, n_ctx) = {
        let coord = state.coordinator.lock().await;
        if !coord.is_ready() {
            let err_msg = match coord.status() {
                CoordinatorStatus::Loading(p) => {
                    format!("Model pipeline is currently loading: {}", p.display())
                }
                CoordinatorStatus::Failed(e) => {
                    format!("Model pipeline is unavailable (load failed: {})", e)
                }
                CoordinatorStatus::Closed => "Model pipeline is closed".to_string(),
                CoordinatorStatus::Ready => "Model pipeline instance is not ready".to_string(),
            };

            return ApiErrorResponse::service_unavailable(err_msg, Some("model_not_ready"))
                .into_response();
        }
        (coord.detect_chat_format(), coord.n_ctx())
    };

    let active_model = state.model_name.lock().await.clone();
    let is_reasoning_default = active_model.to_lowercase().contains("ds")
        || active_model.to_lowercase().contains("deepseek")
        || active_model.to_lowercase().contains("r1")
        || chat_format == ChatTemplateFormat::DeepSeek;

    let is_reasoning = req.reasoning.unwrap_or(is_reasoning_default) && is_reasoning_default;
    let is_streaming = req.stream.unwrap_or(true);
    let extra_system = build_tool_and_json_system_directive(
        req.tools.as_deref(),
        req.tool_choice.as_ref(),
        req.response_format.as_ref(),
    );
    let prompt = format_chat_prompt(
        &req.messages,
        chat_format,
        is_reasoning,
        extra_system.as_deref(),
    );

    let max_tokens = req
        .max_tokens
        .unwrap_or(if is_reasoning { 2048 } else { 512 });
    let temp = req
        .temperature
        .unwrap_or(if is_reasoning { 0.6 } else { 0.7 });
    let top_p = req.top_p.unwrap_or(if is_reasoning { 0.95 } else { 0.9 });
    let session_id = req.session_id.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64
    });

    // FIX-24: Validate max_tokens against active model context window
    if max_tokens > n_ctx {
        return ApiErrorResponse::unprocessable(
            format!(
                "'max_tokens' ({}) exceeds active model context window ({} tokens)",
                max_tokens, n_ctx
            ),
            Some("max_tokens"),
            Some("context_window_exceeded"),
        )
        .into_response();
    }

    if is_streaming {
        let (token_tx, token_rx) = mpsc::channel::<Vec<u8>>(128);
        let state_clone = state.clone();

        tokio::spawn(async move {
            if is_reasoning {
                let _ = token_tx.send(b"<think>\n".to_vec()).await;
            }
            let mut client = state_clone.coordinator.lock().await;
            if let Err(e) = client
                .generate_pipeline(&prompt, max_tokens, temp, top_p, session_id, Some(token_tx))
                .await
            {
                error!(error = %e, "Pipeline generation error during streaming");
            }
        });

        let model_name = active_model.clone();
        let stream = ReceiverStream::new(token_rx);

        let mut accumulator = Utf8StreamAccumulator::new();
        let mut is_first = true;
        let sse_stream = tokio_stream::StreamExt::map(stream, move |bytes| {
            let text = accumulator.push_bytes(&bytes);
            let role = if is_first {
                is_first = false;
                Some("assistant".to_string())
            } else {
                None
            };
            let chunk = ChatCompletionChunk {
                id: format!("chatcmpl-{}", session_id),
                object: "chat.completion.chunk".to_string(),
                created: SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
                model: model_name.clone(),
                choices: vec![ChatCompletionChunkChoice {
                    index: 0,
                    delta: ChatCompletionChunkDelta {
                        role,
                        content: if text.is_empty() { None } else { Some(text) },
                        tool_calls: None,
                    },
                    finish_reason: None,
                }],
            };

            let json_str = serde_json::to_string(&chunk).unwrap_or_default();
            Ok::<Event, axum::Error>(Event::default().data(json_str))
        });

        let term_model = active_model.clone();
        let term_chunk = ChatCompletionChunk {
            id: format!("chatcmpl-{}", session_id),
            object: "chat.completion.chunk".to_string(),
            created: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            model: term_model,
            choices: vec![ChatCompletionChunkChoice {
                index: 0,
                delta: ChatCompletionChunkDelta {
                    role: None,
                    content: None,
                    tool_calls: None,
                },
                finish_reason: Some("stop".to_string()),
            }],
        };
        let term_json = serde_json::to_string(&term_chunk).unwrap_or_default();
        let terminal_events = vec![
            Ok::<Event, axum::Error>(Event::default().data(term_json)),
            Ok::<Event, axum::Error>(Event::default().data("[DONE]")),
        ];
        let terminal_stream = tokio_stream::iter(terminal_events);
        let combined_stream = tokio_stream::StreamExt::chain(sse_stream, terminal_stream);

        Sse::new(combined_stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let current_model = active_model.clone();
        let tool_choice_is_none = req
            .tool_choice
            .as_ref()
            .and_then(|v| v.as_str())
            .map(|s| s.eq_ignore_ascii_case("none"))
            .unwrap_or(false);
        let allowed_tool_names: std::collections::HashSet<String> = req
            .tools
            .as_deref()
            .unwrap_or(&[])
            .iter()
            .filter_map(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .or_else(|| t.get("name"))
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string())
            })
            .collect();
        let has_tools =
            req.tools.as_ref().map(|t| !t.is_empty()).unwrap_or(false) && !tool_choice_is_none;
        let json_mode = req
            .response_format
            .as_ref()
            .and_then(|rf| rf.get("type"))
            .and_then(|v| v.as_str())
            .map(|t| t == "json_object" || t == "json_schema")
            .unwrap_or(false);
        let mut client = state.coordinator.lock().await;
        match client
            .generate_pipeline(&prompt, max_tokens, temp, top_p, session_id, None)
            .await
        {
            Ok((mut generated_text, _metrics)) => {
                if is_reasoning && !generated_text.starts_with("<think>") {
                    generated_text = format!("<think>\n{}", generated_text);
                }
                let parsed_tools = if has_tools {
                    extract_tool_calls_from_text(
                        &generated_text,
                        session_id,
                        Some(&allowed_tool_names),
                    )
                } else {
                    None
                };
                let (message, finish_reason) = if let Some(tool_calls) = parsed_tools {
                    (
                        ChatMessage {
                            role: "assistant".to_string(),
                            content: None,
                            tool_calls: Some(tool_calls),
                            tool_call_id: None,
                            name: None,
                        },
                        "tool_calls".to_string(),
                    )
                } else {
                    let final_text = if json_mode {
                        strip_json_code_fence(&generated_text)
                    } else {
                        generated_text
                    };
                    (
                        ChatMessage {
                            role: "assistant".to_string(),
                            content: Some(serde_json::Value::String(final_text)),
                            tool_calls: None,
                            tool_call_id: None,
                            name: None,
                        },
                        "stop".to_string(),
                    )
                };
                let resp = ChatCompletionResponse {
                    id: format!("chatcmpl-{}", session_id),
                    object: "chat.completion".to_string(),
                    created: SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_secs(),
                    model: current_model,
                    choices: vec![ChatChoice {
                        index: 0,
                        message,
                        finish_reason,
                    }],
                };
                Json(resp).into_response()
            }
            Err(e) => ApiErrorResponse::internal(e.to_string()).into_response(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constant_time_eq_str() {
        assert!(constant_time_eq_str(
            "secret-token-12345",
            "secret-token-12345"
        ));
        assert!(!constant_time_eq_str(
            "secret-token-12345",
            "secret-token-12346"
        ));
        assert!(!constant_time_eq_str("secret-token-12345", "secret-token"));
        assert!(!constant_time_eq_str("", "secret-token"));
        assert!(constant_time_eq_str("", ""));
    }

    #[test]
    fn test_api_error_response_fix06_envelope() {
        let (status, Json(body)) = ApiErrorResponse::unauthorized("Invalid API key provided");
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let json_val = serde_json::to_value(&body).unwrap();
        assert_eq!(json_val["error"]["message"], "Invalid API key provided");
        assert_eq!(json_val["error"]["type"], "authentication_error");
        assert_eq!(json_val["error"]["code"], "invalid_api_key");
        assert!(json_val["error"]["param"].is_null());
    }

    #[test]
    fn test_openai_422_envelope_schema_conformance() {
        let (status, Json(body)) = ApiErrorResponse::unprocessable(
            "'temperature' must be a finite number between 0.0 and 2.0, got 3.5",
            Some("temperature"),
            Some("invalid_value"),
        );
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        let json_val = serde_json::to_value(&body).unwrap();
        assert_eq!(
            json_val["error"]["message"],
            "'temperature' must be a finite number between 0.0 and 2.0, got 3.5"
        );
        assert_eq!(json_val["error"]["type"], "invalid_request_error");
        assert_eq!(json_val["error"]["param"], "temperature");
        assert_eq!(json_val["error"]["code"], "invalid_value");
    }

    fn sample_valid_request() -> ChatCompletionRequest {
        ChatCompletionRequest {
            model: Some("qwen2.5-0.5b-instruct.gguf".to_string()),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: Some(serde_json::Value::String("Hello AeroMESH".to_string())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            max_tokens: Some(256),
            temperature: Some(0.7),
            top_p: Some(0.9),
            stream: Some(true),
            session_id: Some(12345),
            reasoning: None,
            tools: None,
            tool_choice: None,
            response_format: None,
        }
    }

    #[test]
    fn test_chat_completion_validation_valid_request_passes() {
        let req = sample_valid_request();
        assert!(req.validate().is_ok());
    }

    #[test]
    fn test_chat_completion_validation_empty_messages_returns_422() {
        let mut req = sample_valid_request();
        req.messages.clear();
        let (status, Json(err)) = req.validate().unwrap_err();
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(err.error.param, Some("messages".to_string()));
        assert_eq!(err.error.code, Some("missing_required_field".to_string()));
    }

    #[test]
    fn test_chat_completion_validation_invalid_role_returns_422() {
        let mut req = sample_valid_request();
        req.messages[0].role = "bad_role".to_string();
        let (status, Json(err)) = req.validate().unwrap_err();
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(err.error.param, Some("messages.role".to_string()));
        assert_eq!(err.error.code, Some("invalid_value".to_string()));
    }

    #[test]
    fn test_chat_completion_validation_empty_content_returns_422() {
        let mut req = sample_valid_request();
        req.messages[0].content = Some(serde_json::Value::String("   \n\t  ".to_string()));
        let (status, Json(err)) = req.validate().unwrap_err();
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(err.error.param, Some("messages.content".to_string()));
        assert_eq!(err.error.code, Some("empty_content".to_string()));
    }

    #[test]
    fn test_chat_completion_validation_temperature_bounds_returns_422() {
        for bad_temp in [
            -1.0f32,
            -0.01,
            2.01,
            100.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            let mut req = sample_valid_request();
            req.temperature = Some(bad_temp);
            let (status, Json(err)) = req.validate().unwrap_err();
            assert_eq!(
                status,
                StatusCode::UNPROCESSABLE_ENTITY,
                "Testing temp {}",
                bad_temp
            );
            assert_eq!(err.error.param, Some("temperature".to_string()));
            assert_eq!(err.error.code, Some("invalid_value".to_string()));
        }

        // Test boundary valid values
        for good_temp in [0.0f32, 0.7, 1.0, 1.99, 2.0] {
            let mut req = sample_valid_request();
            req.temperature = Some(good_temp);
            assert!(req.validate().is_ok(), "Testing temp {}", good_temp);
        }
    }

    #[test]
    fn test_chat_completion_validation_top_p_bounds_returns_422() {
        for bad_p in [-0.01f32, 1.01, 10.0, f32::NAN, f32::INFINITY] {
            let mut req = sample_valid_request();
            req.top_p = Some(bad_p);
            let (status, Json(err)) = req.validate().unwrap_err();
            assert_eq!(
                status,
                StatusCode::UNPROCESSABLE_ENTITY,
                "Testing top_p {}",
                bad_p
            );
            assert_eq!(err.error.param, Some("top_p".to_string()));
            assert_eq!(err.error.code, Some("invalid_value".to_string()));
        }

        for good_p in [0.0f32, 0.5, 0.9, 1.0] {
            let mut req = sample_valid_request();
            req.top_p = Some(good_p);
            assert!(req.validate().is_ok(), "Testing top_p {}", good_p);
        }
    }

    #[test]
    fn test_chat_completion_validation_max_tokens_bounds_returns_422() {
        for bad_max in [0usize, 32769, 100_000] {
            let mut req = sample_valid_request();
            req.max_tokens = Some(bad_max);
            let (status, Json(err)) = req.validate().unwrap_err();
            assert_eq!(
                status,
                StatusCode::UNPROCESSABLE_ENTITY,
                "Testing max_tokens {}",
                bad_max
            );
            assert_eq!(err.error.param, Some("max_tokens".to_string()));
            assert_eq!(err.error.code, Some("invalid_value".to_string()));
        }

        for good_max in [1usize, 256, 4096, 32768] {
            let mut req = sample_valid_request();
            req.max_tokens = Some(good_max);
            assert!(req.validate().is_ok(), "Testing max_tokens {}", good_max);
        }
    }

    #[test]
    fn test_chat_completion_validation_empty_model_returns_422() {
        let mut req = sample_valid_request();
        req.model = Some("   ".to_string());
        let (status, Json(err)) = req.validate().unwrap_err();
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(err.error.param, Some("model".to_string()));
        assert_eq!(err.error.code, Some("invalid_value".to_string()));
    }

    #[tokio::test]
    async fn test_cors_preflight_allowed_origin_returns_header() {
        use tower::ServiceExt;

        let app = Router::new()
            .route("/v1/models", get(|| async { "ok" }))
            .layer(build_cors_layer());

        let req = axum::http::Request::builder()
            .method(axum::http::Method::OPTIONS)
            .uri("/v1/models")
            .header("Origin", "http://127.0.0.1:7860")
            .header("Access-Control-Request-Method", "GET")
            .body(axum::body::Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let origin_header = resp.headers().get("access-control-allow-origin");
        assert_eq!(origin_header.unwrap(), "http://127.0.0.1:7860");
    }

    #[tokio::test]
    async fn test_cors_preflight_unauthorized_origin_omits_header() {
        use tower::ServiceExt;

        let app = Router::new()
            .route("/v1/models", get(|| async { "ok" }))
            .layer(build_cors_layer());

        let req = axum::http::Request::builder()
            .method(axum::http::Method::OPTIONS)
            .uri("/v1/models")
            .header("Origin", "http://evil.com")
            .header("Access-Control-Request-Method", "GET")
            .body(axum::body::Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();

        let origin_header = resp.headers().get("access-control-allow-origin");
        assert!(origin_header.is_none());
    }

    #[test]
    fn test_build_cors_layer_with_custom_env_origin() {
        std::env::set_var(
            "AEROMESH_ALLOWED_ORIGIN",
            "http://192.168.1.100:7860, http://lan-host:7860",
        );
        let _cors = build_cors_layer();
        std::env::remove_var("AEROMESH_ALLOWED_ORIGIN");
    }

    #[tokio::test]
    async fn test_handle_chat_abort_endpoint() {
        let dummy_client = PipelineCoordinatorClient {
            model_path: std::path::PathBuf::from("mock.gguf"),
            local_slice: crate::LayerSliceConfig::new(0, 0, 1).unwrap(),
            worker_addrs: Vec::new(),
            worker_peer_ids: Vec::new(),
            instance: None,
            status: CoordinatorStatus::Closed,
            hidden_dim: 128,
            total_layers: 1,
            transport: None,
            last_rtt_ms: None,
            target_dtype: aeromesh_core::ActivationDtype::RawF32,
            sampling: None,
            abort_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            key_state: Arc::new(aeromesh_core::ClusterKeyState::from_env()),
            local_worker: None,
        };
        let server = PipelineHttpServer::new(dummy_client, "mock".to_string());
        let Json(res) = handle_chat_abort(State(server.state.clone())).await;
        assert_eq!(res["status"], "aborted");
        assert_eq!(res["message"], "Generation abort signal acknowledged");
        assert!(server
            .state
            .abort_flag
            .load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn test_rate_limit_error_mapping_produces_openai_envelope() {
        let (status, Json(body)) = (
            StatusCode::TOO_MANY_REQUESTS,
            Json(ApiErrorResponse::new(
                "Chat completions rate limit exceeded: request limit reached",
                "rate_limit_error",
                Some("rate_limit_exceeded"),
            )),
        );
        assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(body.error.error_type, "rate_limit_error");
        assert_eq!(body.error.code, Some("rate_limit_exceeded".to_string()));
        assert!(body.error.message.contains("rate limit exceeded"));
    }

    #[tokio::test]
    async fn test_rate_limit_error_envelope_format() {
        let msg = "Chat completions rate limit exceeded";
        let mock_err: tower::BoxError = "rate limit exceeded".into();
        let err_response = ApiErrorResponse::new(
            format!("{}: {}", msg, mock_err),
            "rate_limit_error",
            Some("rate_limit_exceeded"),
        );
        let val = serde_json::to_value(&err_response).unwrap();
        assert_eq!(val["error"]["type"], "rate_limit_error");
        assert_eq!(val["error"]["code"], "rate_limit_exceeded");
        assert_eq!(val["error"]["param"], serde_json::Value::Null);
        assert_eq!(
            val["error"]["message"],
            "Chat completions rate limit exceeded: rate limit exceeded"
        );
    }

    #[tokio::test]
    async fn test_rate_limiter_sub_router_integration() {
        let map_err = |msg: &'static str| {
            HandleErrorLayer::new(move |err: tower::BoxError| async move {
                (
                    StatusCode::TOO_MANY_REQUESTS,
                    Json(ApiErrorResponse::new(
                        format!("{}: {}", msg, err),
                        "rate_limit_error",
                        Some("rate_limit_exceeded"),
                    )),
                )
            })
        };

        let health_limiter = ServiceBuilder::new()
            .layer(map_err("Health probe rate limit exceeded"))
            .layer(BufferLayer::new(1024))
            .layer(RateLimitLayer::new(60, Duration::from_secs(60)));

        let completions_limiter = ServiceBuilder::new()
            .layer(map_err("Chat completions rate limit exceeded"))
            .layer(BufferLayer::new(128))
            .layer(RateLimitLayer::new(15, Duration::from_secs(60)));

        let health_router = Router::new()
            .route("/health", get(|| async { (StatusCode::OK, "health_ok") }))
            .layer(health_limiter);

        let completions_router = Router::new()
            .route(
                "/v1/chat/completions",
                post(|| async { (StatusCode::OK, "chat_ok") }),
            )
            .layer(completions_limiter);

        let app = Router::new().merge(health_router).merge(completions_router);

        use tower::ServiceExt;

        let req1 = axum::http::Request::builder()
            .method(axum::http::Method::GET)
            .uri("/health")
            .body(axum::body::Body::empty())
            .unwrap();

        let r1 = app.clone().oneshot(req1).await.unwrap();
        assert_eq!(r1.status(), StatusCode::OK);
        let body_bytes1 = axum::body::to_bytes(r1.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(&body_bytes1[..], b"health_ok");

        let req2 = axum::http::Request::builder()
            .method(axum::http::Method::POST)
            .uri("/v1/chat/completions")
            .body(axum::body::Body::empty())
            .unwrap();

        let r2 = app.oneshot(req2).await.unwrap();
        assert_eq!(r2.status(), StatusCode::OK);
        let body_bytes2 = axum::body::to_bytes(r2.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(&body_bytes2[..], b"chat_ok");
    }

    #[tokio::test]
    async fn test_internal_rotate_cluster_key_requires_supervisor_token_and_updates_epoch() {
        use tower::ServiceExt;

        let ks = Arc::new(aeromesh_core::ClusterKeyState::new("initial-key-v1"));
        let dummy_client = PipelineCoordinatorClient {
            model_path: std::path::PathBuf::from("mock.gguf"),
            local_slice: crate::LayerSliceConfig::new(0, 0, 1).unwrap(),
            worker_addrs: Vec::new(),
            worker_peer_ids: Vec::new(),
            instance: None,
            status: CoordinatorStatus::Closed,
            hidden_dim: 128,
            total_layers: 1,
            transport: None,
            last_rtt_ms: None,
            target_dtype: aeromesh_core::ActivationDtype::RawF32,
            sampling: None,
            abort_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            key_state: ks.clone(),
            local_worker: None,
        };
        let server = PipelineHttpServer::new_with_supervisor_token(
            dummy_client,
            "mock".to_string(),
            "sup-secret-123".to_string(),
        );
        let router = PipelineHttpServer::build_internal_control_router(server.state.clone());

        // Cluster key cannot trigger control endpoint
        let bad_req = axum::http::Request::builder()
            .method(axum::http::Method::POST)
            .uri("/internal/rotate-cluster-key")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .header(crate::pipeline::SUPERVISOR_TOKEN_HEADER, "initial-key-v1")
            .body(axum::body::Body::from(r#"{"new_secret":"rotated-key-v2"}"#))
            .unwrap();
        assert_eq!(
            router.clone().oneshot(bad_req).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );

        let lease = ks.register_session(1);
        drop(lease);

        let ok_req = axum::http::Request::builder()
            .method(axum::http::Method::POST)
            .uri("/internal/rotate-cluster-key")
            .header(axum::http::header::CONTENT_TYPE, "application/json")
            .header(crate::pipeline::SUPERVISOR_TOKEN_HEADER, "sup-secret-123")
            .body(axum::body::Body::from(r#"{"new_secret":"rotated-key-v2"}"#))
            .unwrap();
        let ok_resp = router.oneshot(ok_req).await.unwrap();
        assert_eq!(ok_resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(ok_resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let val: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(val["ok"], true);
        assert_eq!(val["epoch"], 2);
        assert_eq!(ks.verify(b"initial-key-v1"), None);
        assert_eq!(ks.verify(b"rotated-key-v2"), Some(2));
    }
}
