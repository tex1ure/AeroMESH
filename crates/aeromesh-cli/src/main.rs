#[allow(dead_code)]
mod pairing;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;
use tracing::{info, warn};
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

use aeromesh_core::tailscale::TailscaleInspector;
use aeromesh_engine::{
    inspect_gguf_file, resolve_model_path, validate_stock_rpc_bind, EngineSupervisor,
    GgufSliceLoader, LayerSliceConfig, PipelineCoordinatorClient, PipelineHttpServer,
    PipelineWorkerService, StockRpcBindPolicy,
};

/// GPU layers to request when the caller does not specify `--ngl`.
///
/// A large finite number means "offload everything" without relying on the
/// `-1` sentinel, which was previously passed through `ngl.max(0)` and silently
/// became **zero** GPU layers for `coordinator --serve` — the coordinator then
/// ran entirely on CPU while its workers used the GPU.
const DEFAULT_GPU_OFFLOAD_LAYERS: i32 = 999;

/// Normalises a user-supplied `--ngl`.
///
/// `-1` is llama.cpp's "all layers" sentinel and maps to
/// [`DEFAULT_GPU_OFFLOAD_LAYERS`]; negative values other than `-1` are treated
/// as `0` (CPU only), matching llama.cpp's own clamping.
fn resolve_ngl(requested: i32) -> i32 {
    match requested {
        n if n < 0 => DEFAULT_GPU_OFFLOAD_LAYERS,
        0 => 0,
        n => n,
    }
}

#[derive(Parser, Debug)]
#[command(name = "aeromesh")]
#[command(about = "AeroMesh: Distributed Fault-Tolerant LLM Cluster Engine in Rust", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// View real-time cluster connectivity and node status over Tailscale
    Status {
        /// RPC Port to check on worker nodes
        #[arg(long, default_value_t = 50052)]
        port: u16,
    },

    /// Verify GGUF model headers, layer count, and cross-node hash integrity
    ModelCheck {
        /// Path to the .gguf model file (optional, auto-discovers if omitted)
        #[arg(value_name = "FILE")]
        path: Option<PathBuf>,
    },

    /// Inspect GGUF layer ranges, tensor boundaries, and VRAM memory-mapping footprint
    SliceInfo {
        /// Path to the .gguf model file
        #[arg(long)]
        model: Option<PathBuf>,

        /// Specific layer range (e.g. "0..24" or "25..48")
        #[arg(long)]
        layers: Option<String>,
    },

    /// Probe Tailscale link quality (Direct WireGuard vs DERP, RTT latency)
    Probe {
        /// Target Tailscale address (e.g. 100.122.125.95:50052)
        #[arg(value_name = "TARGET")]
        target: String,
    },

    /// Pre-populate local RPC disk cache from GGUF on SSD (0.0 MB network transfer guarantee)
    PrimeCache {
        /// Path to the .gguf model file (via --model or --path)
        #[arg(short, long, alias = "path", value_name = "FILE")]
        model: Option<PathBuf>,

        /// Positional path to the .gguf model file
        #[arg(value_name = "MODEL_FILE")]
        file: Option<PathBuf>,
    },

    /// Start a worker node (Zero-Weight Pipeline or Supervised CUDA RPC)
    Worker {
        /// Host IP to bind (defaults to 0.0.0.0 in authenticated --model pipeline mode, 127.0.0.1 in stock RPC mode)
        #[arg(long)]
        host: Option<String>,

        /// Port to bind
        #[arg(long, default_value_t = 50052)]
        port: u16,

        /// Listen address alias (e.g. "0.0.0.0:50052" or ":50052")
        #[arg(long)]
        listen: Option<String>,

        /// Path to local GGUF model file for Zero-Weight Pipeline mode
        #[arg(long)]
        model: Option<PathBuf>,

        /// Layer range for this worker stage (e.g. "25..48" or "16..32" or "auto")
        #[arg(long)]
        layers: Option<String>,

        /// Enable local tensor disk caching (RPC backend mode only).
        /// Defaults to true; pass `--cache false` to disable.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        cache: bool,

        /// Explicitly opt in to non-loopback unauthenticated stock RPC (requires verified restricted network policy)
        #[arg(long, default_value_t = false)]
        allow_insecure_stock_rpc: bool,

        /// Comma-separated allowed peer IPs/CIDRs for stock RPC network policy (no wildcards)
        #[arg(long)]
        rpc_allowed_peers: Option<String>,
    },

    /// Run the multi-node cluster coordinator (CLI prompt or persistent HTTP server)
    Coordinator {
        /// Path to GGUF model file (e.g. models/DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf)
        #[arg(long)]
        model: Option<PathBuf>,

        /// Specific layer range for the coordinator (e.g. "0..24")
        #[arg(long)]
        layers: Option<String>,

        /// Comma-separated list of remote worker peer addresses (e.g. 100.101.147.24:50052)
        #[arg(long, alias = "workers")]
        peers: Option<String>,

        /// Execution mode: "pipeline" (0.0 MB wire transfer) or "rpc" (CUDA RPC backend)
        #[arg(long, default_value = "pipeline")]
        mode: String,

        /// Number of layers to offload to GPU (-1 for all, RPC mode)
        #[arg(long, default_value_t = -1, allow_hyphen_values = true)]
        ngl: i32,

        /// Prompt text to execute (when not running in --serve mode)
        #[arg(
            long,
            default_value = "Write a short sentence about distributed GPU clusters."
        )]
        prompt: String,

        /// Maximum tokens to generate
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,

        /// Run as a persistent OpenAI-compatible HTTP API server on specified port (e.g. 8080)
        #[arg(long)]
        serve: Option<u16>,

        /// Host IP to bind HTTP API server when using --serve (defaults to 127.0.0.1 for security)
        #[arg(long, default_value = "127.0.0.1")]
        bind: String,
    },

    /// Launch persistent OpenAI-compatible HTTP API server for Gradio & Web Clients (Zero-Weight Pipeline)
    Serve {
        /// Path to GGUF model file
        #[arg(long)]
        model: Option<PathBuf>,

        /// Specific layer range for the coordinator (e.g. "0..24")
        #[arg(long)]
        layers: Option<String>,

        /// Comma-separated list of remote worker peer addresses (e.g. 100.101.147.24:50052)
        #[arg(long, alias = "workers")]
        peers: Option<String>,

        /// Host to bind HTTP API server
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Port to bind HTTP API server
        #[arg(long, default_value_t = 8080)]
        port: u16,

        /// Context length in tokens (e.g. 4096, 8192, 16384, 32768)
        #[arg(long = "ctx")]
        n_ctx: Option<u32>,

        /// Number of layers to offload to GPU (-1 for all layers, 0 for CPU only)
        #[arg(long, default_value_t = -1, allow_hyphen_values = true)]
        ngl: i32,
    },

    /// Unified 1-Click Cluster Launcher (Worker, Coordinator API, or Full Local Mesh)
    Start {
        /// Cluster role: "worker", "coordinator", or "all" (local demo mesh)
        #[arg(long, default_value = "coordinator")]
        role: String,

        /// Path to GGUF model file (auto-discovers in models/ if omitted)
        #[arg(long)]
        model: Option<PathBuf>,

        /// Layer range (e.g. "0..24" for coordinator, "25..48" for worker, or "auto")
        #[arg(long)]
        layers: Option<String>,

        /// Comma-separated peer addresses for coordinator (e.g. 100.101.147.24:50052)
        #[arg(long)]
        peers: Option<String>,

        /// Port to bind (50052 for worker, 8080 for coordinator API)
        #[arg(long)]
        port: Option<u16>,

        /// Host IP to bind coordinator API (defaults to 127.0.0.1; pass 0.0.0.0 to expose on LAN/Tailscale)
        #[arg(long, default_value = "127.0.0.1")]
        bind: String,

        /// Context length in tokens (e.g. 4096, 8192, 16384, 32768)
        #[arg(long = "ctx")]
        n_ctx: Option<u32>,

        /// Number of layers to offload to GPU (-1 for all layers, 0 for CPU only)
        #[arg(long, default_value_t = -1, allow_hyphen_values = true)]
        ngl: i32,
    },

    /// Slice a monolithic GGUF into Stage 1 (0..N) and Stage 2 (N..end) partition files
    Slice {
        /// Path to GGUF model file
        #[arg(long)]
        model: Option<PathBuf>,

        /// Split layer index (e.g. 14)
        #[arg(long, default_value_t = 14)]
        split: usize,

        /// Output directory for slice GGUFs
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
}

impl Commands {
    /// True when the subcommand needs `.env` secrets loaded (i.e. it will talk to
    /// a coordinator or worker over an authenticated channel).
    ///
    /// Kept explicit so read-only commands such as `--help`, `status`,
    /// `model-check` and `slice-info` do not depend on a secrets file existing.
    fn needs_secrets(&self) -> bool {
        matches!(
            self,
            Commands::Worker { .. }
                | Commands::Coordinator { .. }
                | Commands::Serve { .. }
                | Commands::Start { .. }
        )
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::registry()
        .with(tracing_subscriber::fmt::layer())
        .with(tracing_subscriber::EnvFilter::from_default_env().add_directive("info".parse()?))
        .init();

    // Parse first, then initialise only what the chosen subcommand needs.
    //
    // Previously `.env` loading and native-backend initialisation both ran before
    // `Cli::parse()`, so `--help`, `status` and `probe` paid for CUDA/DLL setup
    // and failed outright on a machine without the native runtime. The FFI layer
    // now resolves lazily, and `LlamaPipelineInstance::open` triggers backend
    // initialisation when a model is actually loaded.
    let cli = Cli::parse();

    // Secrets are only relevant to commands that talk to the cluster.
    if cli.command.needs_secrets() {
        aeromesh_engine::load_dotenv_if_present();
    }

    let current_dir = std::env::current_dir()?;

    match cli.command {
        Commands::Status { port } => {
            info!("🛰️ Scanning Tailscale cluster mesh on port {}...", port);
            let nodes = TailscaleInspector::discover_cluster_nodes(port).await?;

            println!("\n==========================================================================================");
            println!("                           AEROMESH CLUSTER NODE STATUS                                   ");
            println!("==========================================================================================");
            println!(
                "{:<24} {:<16} {:<12} {:<18} {:<12} {:<16}",
                "NODE / HOSTNAME",
                "TAILSCALE IP",
                "TS STATUS",
                "LINK TYPE",
                "LATENCY",
                "RPC DAEMON"
            );
            println!("------------------------------------------------------------------------------------------");

            let mut ready_count = 0;
            for node in &nodes {
                let ts_status = if node.is_tailscale_active {
                    "ONLINE"
                } else {
                    "OFFLINE"
                };
                let link_type = if node.is_self {
                    "Local Host"
                } else if node.is_direct_wireguard {
                    "Direct WireGuard"
                } else if let Some(relay) = &node.relay_region {
                    &format!("DERP ({})", relay)
                } else {
                    "DERP Relay"
                };

                let latency_str = if let Some(rtt) = node.rtt_ms {
                    format!("{:.1} ms", rtt)
                } else {
                    "N/A".into()
                };

                let rpc_status = if node.is_self {
                    "Coordinator"
                } else if node.rpc_online {
                    if node.cluster_ready {
                        "✅ READY"
                    } else {
                        "⚠️ HIGH PING"
                    }
                } else {
                    "❌ STOPPED"
                };

                if node.is_self || node.cluster_ready {
                    ready_count += 1;
                }

                println!(
                    "{:<24} {:<16} {:<12} {:<18} {:<12} {:<16}",
                    node.host_name, node.ip, ts_status, link_type, latency_str, rpc_status
                );
            }

            println!("==========================================================================================");
            println!(
                "  Total Nodes Discovered: {} | Active Compute Nodes Ready: {}",
                nodes.len(),
                ready_count
            );
            println!("==========================================================================================\n");
        }

        Commands::ModelCheck { path } => {
            let model_path = resolve_model_path(path.as_ref())?;
            info!("🔍 Inspecting GGUF model integrity at {:?}", model_path);
            let meta = inspect_gguf_file(&model_path)?;
            println!("\n========================================================");
            println!("   AEROMESH GGUF MODEL INTEGRITY REPORT");
            println!("========================================================");
            println!("  File Path:      {}", meta.file_path);
            println!("  GGUF Version:   v{}", meta.version);
            println!("  Tensor Count:   {}", meta.tensor_count);
            println!("  KV Metadata:    {}", meta.kv_count);
            println!(
                "  File Size:      {:.2} GB",
                (meta.file_size_bytes as f64) / 1024.0 / 1024.0 / 1024.0
            );
            println!("  Fast Checksum:  {}", meta.fast_checksum);
            println!("  Status:         ✅ VALID (Ready for Zero-Copy mmap)");
            println!("========================================================\n");
        }

        Commands::SliceInfo { model, layers } => {
            let model_path = resolve_model_path(model.as_ref())?;
            let loader = GgufSliceLoader::open(&model_path)?;

            let slice_config = if let Some(l_str) = layers {
                parse_layer_range(&l_str, loader.total_layers)?
            } else {
                LayerSliceConfig::new(
                    0,
                    loader.total_layers.saturating_sub(1) / 2,
                    loader.total_layers,
                )?
            };

            let report = loader.get_slice_report(&slice_config);

            println!("\n========================================================");
            println!("   AEROMESH GGUF ZERO-COPY SLICE INSPECTOR");
            println!("========================================================");
            println!("  Model Path:          {}", report.model_path.display());
            println!("  Architecture:        {}", report.architecture);
            println!("  Total Model Layers:  {}", report.total_layers);
            println!(
                "  Assigned Slice:      Layers {}..={} ({} layers)",
                slice_config.layer_start,
                slice_config.layer_end,
                slice_config.layer_count()
            );
            println!(
                "  Stage Type:          {}",
                if slice_config.is_first_stage {
                    "Stage 1 (Embeddings + Lower Layers)"
                } else if slice_config.is_last_stage {
                    "Final Stage (Upper Layers + LM Head)"
                } else {
                    "Intermediate Transformer Block"
                }
            );
            println!("  Slice Tensors:       {} tensors", report.tensor_count);
            println!(
                "  Slice VRAM Required: {:.2} MB ({:.2} GB)",
                (report.slice_bytes as f64) / 1024.0 / 1024.0,
                (report.slice_bytes as f64) / 1024.0 / 1024.0 / 1024.0
            );
            println!(
                "  Full Model Size:     {:.2} GB",
                (report.total_model_bytes as f64) / 1024.0 / 1024.0 / 1024.0
            );
            println!(
                "  VRAM Savings:        {:.1}% less VRAM than full model",
                report.memory_reduction_ratio * 100.0
            );
            println!("========================================================\n");
        }

        Commands::Probe { target } => {
            info!("🛰️ Probing Tailscale target: {}", target);
            let addr: SocketAddr = target.parse().context("Invalid target socket address")?;
            let report = TailscaleInspector::probe_socket_link(addr).await?;
            println!("\n========================================================");
            println!("   AEROMESH TAILSCALE LINK QUALITY REPORT");
            println!("========================================================");
            println!("  Target Host:    {}", report.host_name);
            println!("  IP Address:     {}", report.ip);
            println!(
                "  Direct WireGuard: {}",
                if report.is_direct_wireguard {
                    "✅ YES"
                } else {
                    "❌ NO (DERP Relay)"
                }
            );
            if let Some(relay) = report.relay_region {
                println!("  Relay Region:   {}", relay);
            }
            println!("  TCP RTT Ping:   {:.2} ms", report.tcp_rtt_ms);
            println!(
                "  Cluster Status: {}",
                if report.is_acceptable {
                    "✅ ELIGIBLE (Direct / Low Latency)"
                } else {
                    "❌ REJECTED (DERP Relay / RTT > 150ms)"
                }
            );
            println!("========================================================\n");
        }

        Commands::PrimeCache { model, file } => {
            let target = model.or(file);
            let model_path = resolve_model_path(target.as_ref())?;
            println!("\n========================================================");
            println!("   AEROMESH RPC DISK CACHE PRE-PRIMER");
            println!("========================================================");
            println!("  Source Model:    {}", model_path.display());
            info!("🚀 Pre-populating RPC cache directly from NVMe SSD...");
            let (count, bytes) = aeromesh_engine::prime_rpc_cache(&model_path)?;
            println!("  Cached Blocks:   {} tensor blocks", count);
            println!(
                "  Total Primed:    {:.2} GB",
                (bytes as f64) / 1024.0 / 1024.0 / 1024.0
            );
            println!(
                "  Cache Directory: {}",
                aeromesh_engine::get_rpc_cache_dir().display()
            );
            println!("  Status:          ✅ READY (Zero-Network weight transfers guaranteed)");
            println!("========================================================\n");
        }

        Commands::Worker {
            host,
            port,
            listen,
            model,
            layers,
            cache,
            allow_insecure_stock_rpc,
            rpc_allowed_peers,
        } => {
            let (final_host, final_port) =
                resolve_worker_bind_addr(host, listen.as_deref(), port, model.is_some());

            if let Some(m_path) = model {
                // Native Zero-Weight Pipeline Worker Mode
                let resolved_path = resolve_model_path(Some(&m_path))?;
                let loader = GgufSliceLoader::open(&resolved_path)?;
                let total_layers = loader.total_layers;

                let is_pre_sliced = resolved_path.to_string_lossy().contains("_stage2");

                let slice_config = if is_pre_sliced {
                    info!(
                        model = %resolved_path.display(),
                        layers = total_layers,
                        "⚡ Pre-sliced Stage 2 GGUF detected. Automatically mapping to all local slice layers (0..={})",
                        total_layers.saturating_sub(1)
                    );
                    LayerSliceConfig::new(0, total_layers.saturating_sub(1), total_layers)?
                } else if let Some(l_str) = layers {
                    parse_layer_range(&l_str, total_layers)?
                } else {
                    // Default to second half
                    let mid = total_layers / 2;
                    LayerSliceConfig::new(mid, total_layers.saturating_sub(1), total_layers)?
                };

                let service = PipelineWorkerService::new(
                    &resolved_path,
                    slice_config,
                    DEFAULT_GPU_OFFLOAD_LAYERS,
                )?;
                service.run_server(&final_host, final_port).await?;
            } else {
                // Stock ggml-rpc-server has no authentication; validate trusted bind & policy BEFORE priming or spawning.
                let rpc_policy = StockRpcBindPolicy::from_system(
                    final_port,
                    allow_insecure_stock_rpc,
                    rpc_allowed_peers.as_deref(),
                )?;
                let validated_ip = validate_stock_rpc_bind(&final_host, final_port, &rpc_policy)?;
                let safe_bind_host = validated_ip.to_string();

                warn!(
                    bind = %format!("{}:{}", safe_bind_host, final_port),
                    "Running unauthenticated stock CUDA RPC worker mode. Prefer authenticated Zero-Weight Pipeline mode (`aeromesh worker --model <model.gguf>`) for remote workers."
                );

                // Auto-prime local disk cache from SSD if model is present on disk
                if cache {
                    if let Ok(m_path) = resolve_model_path::<&str>(None) {
                        info!(
                            "⚡ Pre-populating local RPC disk cache from {:?}...",
                            m_path
                        );
                        if let Ok((count, bytes)) = aeromesh_engine::prime_rpc_cache(&m_path) {
                            info!("✅ Pre-primed {} tensor blocks ({:.2} GB) into local RPC cache directly from SSD", count, (bytes as f64) / 1024.0 / 1024.0 / 1024.0);
                        }
                    }
                }

                // Supervised CUDA RPC Backend Worker
                info!(
                    "🛡️ Starting AeroMesh Worker Daemon on {}:{} (cache: {})",
                    safe_bind_host, final_port, cache
                );
                let mut supervisor = EngineSupervisor::new(&current_dir)?;
                supervisor.spawn_rpc_worker_with_policy(
                    &safe_bind_host,
                    final_port,
                    cache,
                    &rpc_policy,
                )?;

                println!("\n========================================================");
                println!("   AEROMESH CUDA RPC WORKER RUNNING");
                println!("========================================================");
                println!("  Bound Address:  {}:{}", safe_bind_host, final_port);
                println!("  Protection:     Windows Job Object Active (Leak-Proof VRAM)");
                println!(
                    "  Tensor Caching: {}",
                    if cache {
                        "✅ ENABLED (Zero-Network reloads from disk cache)"
                    } else {
                        "❌ DISABLED"
                    }
                );
                println!("  Status:         Listening for Coordinator Tensor Offloads...");
                println!("  Press Ctrl+C to terminate worker safely.");
                println!("========================================================\n");

                tokio::signal::ctrl_c().await?;
                info!("Received shutdown signal. Reclaiming all resources...");
                supervisor.shutdown_all();
            }
        }

        Commands::Serve {
            model,
            layers,
            peers,
            host,
            port,
            n_ctx,
            ngl,
        } => {
            if let Some(ctx_val) = n_ctx {
                std::env::set_var("AEROMESH_N_CTX", ctx_val.clamp(512, 131_072).to_string());
            }
            let resolved_ngl = resolve_ngl(ngl);
            std::env::set_var("AEROMESH_NGL", resolved_ngl.to_string());
            let model_path = resolve_model_path(model.as_ref())?;
            let loader = GgufSliceLoader::open(&model_path)?;
            let total_layers = loader.total_layers;

            let custom_slice = if let Some(l_str) = layers {
                Some(parse_layer_range(&l_str, total_layers)?)
            } else {
                None
            };

            let (worker_addrs, worker_peer_ids) = parse_cli_peer_hops(peers.as_ref())?;

            let model_name = model_path
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_else(|| "aeromesh-model".to_string());

            let client = PipelineCoordinatorClient::new_with_hops_and_key_state(
                &model_path,
                worker_addrs,
                worker_peer_ids,
                custom_slice,
                resolved_ngl,
                std::sync::Arc::new(aeromesh_core::ClusterKeyState::from_env()),
            )?;
            let server = PipelineHttpServer::new(client, model_name);
            server.run(&host, port).await?;
        }

        Commands::Start {
            role,
            model,
            layers,
            peers,
            port,
            bind,
            n_ctx,
            ngl,
        } => {
            if let Some(ctx_val) = n_ctx {
                std::env::set_var("AEROMESH_N_CTX", ctx_val.clamp(512, 131_072).to_string());
            }
            let resolved_ngl = resolve_ngl(ngl);
            std::env::set_var("AEROMESH_NGL", resolved_ngl.to_string());
            let role_clean = role.trim().to_lowercase();
            let model_path = resolve_model_path(model.as_ref())?;
            let loader = GgufSliceLoader::open(&model_path)?;
            let total_layers = loader.total_layers;
            let mid = total_layers / 2;

            match role_clean.as_str() {
                "worker" => {
                    let bind_port = port.unwrap_or(50052);
                    let slice_config = if let Some(l_str) = layers {
                        parse_layer_range(&l_str, total_layers)?
                    } else {
                        LayerSliceConfig::new(mid, total_layers.saturating_sub(1), total_layers)?
                    };

                    info!(
                        "🚀 Starting AeroMesh Zero-Weight Worker Node on port {} (ngl={})...",
                        bind_port, resolved_ngl
                    );
                    let service =
                        PipelineWorkerService::new(&model_path, slice_config, resolved_ngl)?;
                    service.run_server("0.0.0.0", bind_port).await?;
                }
                "coordinator" => {
                    let api_port = port.unwrap_or(8080);
                    let slice_config = if let Some(l_str) = layers {
                        Some(parse_layer_range(&l_str, total_layers)?)
                    } else {
                        None
                    };

                    let (worker_addrs, worker_peer_ids) = parse_cli_peer_hops(peers.as_ref())?;

                    let model_name = model_path
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| "aeromesh-model".to_string());

                    info!(
                        "🚀 Starting AeroMesh Zero-Weight Coordinator & API Server on {}:{} (ngl={})...",
                        bind, api_port, resolved_ngl
                    );
                    let client = PipelineCoordinatorClient::new_with_hops_and_key_state(
                        &model_path,
                        worker_addrs,
                        worker_peer_ids,
                        slice_config,
                        resolved_ngl,
                        std::sync::Arc::new(aeromesh_core::ClusterKeyState::from_env()),
                    )?;
                    let server = PipelineHttpServer::new(client, model_name);
                    server.run(&bind, api_port).await?;
                }
                "all" => {
                    let worker_port = 50052;
                    let api_port = port.unwrap_or(8080);
                    let worker_slice =
                        LayerSliceConfig::new(mid, total_layers.saturating_sub(1), total_layers)?;
                    let coord_slice =
                        LayerSliceConfig::new(0, mid.saturating_sub(1), total_layers)?;

                    let file_size_mb = std::fs::metadata(&model_path)
                        .map(|m| m.len() / (1024 * 1024))
                        .unwrap_or(0);

                    let (coord_ngl, worker_ngl) = (resolved_ngl, resolved_ngl);

                    println!("\n========================================================");
                    println!("   AEROMESH FULL LOCAL MESH INITIALIZING");
                    println!("========================================================");
                    println!(
                        "  Model:            {} ({:.1} GB)",
                        model_path.display(),
                        file_size_mb as f32 / 1024.0
                    );
                    println!("  Stage 1 (Coord):  Layers 0..{} (API: http://127.0.0.1:{}) [GPU Offload: {}]", mid.saturating_sub(1), api_port, coord_ngl);
                    println!(
                        "  Stage 2 (Worker): Layers {}..{} (Port: {}) [GPU Offload: {}]",
                        mid,
                        total_layers.saturating_sub(1),
                        worker_port,
                        worker_ngl
                    );
                    println!("  Zero-Weight wire: 0.0 MB transferred (Local Loopback)");
                    println!("========================================================\n");

                    let shared_key_state =
                        std::sync::Arc::new(aeromesh_core::ClusterKeyState::from_env());
                    let worker_key_state = shared_key_state.clone();

                    // Spawn worker in background task sharing the live ClusterKeyState
                    let worker_model = model_path.clone();
                    tokio::spawn(async move {
                        match PipelineWorkerService::new_with_key_state(
                            &worker_model,
                            worker_slice,
                            worker_ngl,
                            worker_key_state,
                        ) {
                            Ok(service) => {
                                if let Err(e) = service.run_server("127.0.0.1", worker_port).await {
                                    warn!(error = %e, "Local worker server exited with error");
                                }
                            }
                            Err(e) => {
                                warn!(error = %e, "Failed to initialize local worker stage");
                            }
                        }
                    });

                    // Wait for worker TCP listener readiness instead of a hardcoded 500ms sleep
                    // (large models can take 5-25s to load into VRAM).
                    let worker_addr: SocketAddr =
                        format!("127.0.0.1:{}", worker_port).parse().unwrap();
                    let wait_start = std::time::Instant::now();
                    let max_wait = Duration::from_secs(60);
                    let mut worker_ready = false;
                    while wait_start.elapsed() < max_wait {
                        if tokio::time::timeout(
                            Duration::from_millis(250),
                            tokio::net::TcpStream::connect(worker_addr),
                        )
                        .await
                        .is_ok_and(|res| res.is_ok())
                        {
                            worker_ready = true;
                            break;
                        }
                        tokio::time::sleep(Duration::from_millis(250)).await;
                    }
                    if worker_ready {
                        info!(
                            elapsed_ms = wait_start.elapsed().as_millis(),
                            "Local Stage 2 worker is listening on {}", worker_addr
                        );
                    } else {
                        warn!(
                            "Timed out waiting for local Stage 2 worker on {}; continuing with lazy reconnect",
                            worker_addr
                        );
                    }

                    let model_name = model_path
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| "aeromesh-model".to_string());

                    let local_worker_id = aeromesh_core::resolve_local_peer_id("worker");
                    let client = PipelineCoordinatorClient::new_with_hops_and_key_state(
                        &model_path,
                        vec![worker_addr],
                        vec![local_worker_id],
                        Some(coord_slice),
                        coord_ngl,
                        shared_key_state,
                    )?;
                    let server = PipelineHttpServer::new(client, model_name);
                    server.run(&bind, api_port).await?;
                }
                _ => {
                    anyhow::bail!(
                        "Invalid start role: '{}'. Expected 'worker', 'coordinator', or 'all'",
                        role
                    );
                }
            }
        }

        Commands::Slice {
            model,
            split,
            out_dir,
        } => {
            let model_path = resolve_model_path(model.as_ref())?;
            let output_directory = out_dir.unwrap_or_else(|| {
                model_path
                    .parent()
                    .map(|p| p.to_path_buf())
                    .unwrap_or_else(|| PathBuf::from("models"))
            });

            info!(
                "🔪 Partitioning GGUF model {:?} at layer boundary {}...",
                model_path, split
            );
            let (stage1, stage2) =
                aeromesh_engine::slice_gguf_for_pipeline(&model_path, &output_directory, split)?;

            println!("\n========================================================");
            println!("   AEROMESH GGUF PARTITION SLICING COMPLETE");
            println!("========================================================");
            println!("  Source Model:    {}", model_path.display());
            println!(
                "  Stage 1 Model:   {} (Layers 0..{})",
                stage1.display(),
                split
            );
            println!(
                "  Stage 2 Model:   {} (Layers {}..end, Re-Indexed)",
                stage2.display(),
                split
            );
            println!("  Identity RMSNorm: ENABLED on Stage 1 (Resolves Double Normalization)");
            println!("  32-Byte Aligned:  YES");
            println!("========================================================\n");
        }

        Commands::Coordinator {
            model,
            layers,
            peers,
            mode,
            ngl,
            prompt,
            max_tokens,
            serve,
            bind,
        } => {
            println!("\n========================================================");
            println!("   AEROMESH DISTRIBUTED COORDINATOR INITIALIZING");
            println!("========================================================");

            // Step 1: Check model
            info!("Step 1/3: Verifying model file...");
            let model_path = resolve_model_path(model.as_ref())?;
            let meta = inspect_gguf_file(&model_path)?;
            let model_loader = GgufSliceLoader::open(&model_path)?;
            let total_layers = model_loader.total_layers;

            let custom_slice = if let Some(l_str) = layers {
                Some(parse_layer_range(&l_str, total_layers)?)
            } else {
                None
            };

            info!(
                model = %model_path.display(),
                tensors = meta.tensor_count,
                checksum = %meta.fast_checksum,
                "Model integrity confirmed"
            );

            // Step 2: Probe Tailscale peers
            let peer_list: Vec<String> = peers
                .as_ref()
                .map(|p| {
                    p.split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect()
                })
                .unwrap_or_default();

            let mut approved_peers = Vec::new();
            if !peer_list.is_empty() {
                info!(
                    "Step 2/3: Probing Tailscale peer quality for {} nodes...",
                    peer_list.len()
                );
                for peer in &peer_list {
                    if let Ok(addr) = peer.parse::<SocketAddr>() {
                        match TailscaleInspector::probe_socket_link(addr).await {
                            Ok(quality) => {
                                if quality.is_acceptable {
                                    approved_peers.push((peer.clone(), quality.tcp_rtt_ms, addr));
                                    info!(peer = %peer, rtt_ms = quality.tcp_rtt_ms, "Peer approved for cluster");
                                } else {
                                    warn!(
                                        peer = %peer,
                                        rtt_ms = quality.tcp_rtt_ms,
                                        is_direct = quality.is_direct_wireguard,
                                        "Peer rejected: violates RTT <= 150ms or DERP rule"
                                    );
                                }
                            }
                            Err(e) => {
                                warn!(peer = %peer, error = %e, "Peer unreachable; skipping");
                            }
                        }
                    } else {
                        warn!(peer = %peer, "Invalid socket address format");
                    }
                }
            } else {
                info!("No remote peers configured. Running on local node.");
            }

            println!("\n========================================================");
            println!("   CLUSTER TOPOLOGY & PIPELINE ASSIGNMENT");
            println!("========================================================");
            println!("  [Node 1] Local Machine (Coordinator GPU): ACTIVE");
            if approved_peers.is_empty() {
                println!("  [Remote] No approved remote workers active (running standalone)");
            } else {
                for (idx, (peer_str, rtt, _)) in approved_peers.iter().enumerate() {
                    println!(
                        "  [Node {}] Remote Worker ({}) - RTT: {:.1}ms [OFFLOAD ACTIVE]",
                        idx + 2,
                        peer_str,
                        rtt
                    );
                }
            }
            println!("========================================================\n");

            // Step 3: Check if --serve was requested
            if let Some(serve_port) = serve {
                let worker_sock_addrs: Vec<SocketAddr> =
                    approved_peers.iter().map(|(_, _, addr)| *addr).collect();
                let model_name = model_path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| "aeromesh-model".to_string());

                let client = PipelineCoordinatorClient::new(
                    &model_path,
                    worker_sock_addrs,
                    custom_slice,
                    resolve_ngl(ngl),
                )?;
                let server = PipelineHttpServer::new(client, model_name);
                server.run(&bind, serve_port).await?;
                return Ok(());
            }

            // Step 4: CLI Single prompt execution
            if mode.eq_ignore_ascii_case("pipeline") && !approved_peers.is_empty() {
                // Native Zero-Weight P2P Activation Streaming Mode
                info!("Step 3/3: Dispatching via Native Zero-Weight Pipeline Engine...");
                let worker_sock_addrs: Vec<SocketAddr> =
                    approved_peers.iter().map(|(_, _, addr)| *addr).collect();
                let mut client = PipelineCoordinatorClient::new(
                    &model_path,
                    worker_sock_addrs,
                    custom_slice,
                    resolve_ngl(ngl),
                )?;
                let (_output_text, perf_metrics) = client
                    .generate_pipeline(&prompt, max_tokens, 0.7, 0.9, 1, None)
                    .await?;

                println!("\n--- CLUSTER PERFORMANCE METRICS ---");
                for metric in &perf_metrics {
                    println!("  {}", metric);
                }
                println!("------------------------------------\n");

                info!("🎉 Zero-Weight P2P Pipeline generation completed successfully!");
            } else {
                // Supervised CUDA RPC Backend Mode
                info!("Step 3/3: Dispatching prompt across active RPC cluster backend...");
                let active_peer_addrs: Vec<String> =
                    approved_peers.iter().map(|(p, _, _)| p.clone()).collect();
                let mut supervisor = EngineSupervisor::new(&current_dir)?;
                let result =
                    supervisor.run_completion(&model_path, &active_peer_addrs, ngl, &prompt)?;

                println!("\n========================================================");
                println!("   AEROMESH INFERENCE GENERATION OUTPUT");
                println!("========================================================");
                println!("{}", result.output_text.trim());
                println!("========================================================");

                if !result.performance_summary.is_empty() {
                    println!("\n--- CLUSTER PERFORMANCE METRICS ---");
                    for metric in &result.performance_summary {
                        println!("  {}", metric);
                    }
                    println!("------------------------------------\n");
                }

                info!("🎉 Multi-node token generation completed successfully!");
            }
        }
    }

    Ok(())
}

fn parse_layer_range(s: &str, total_layers: usize) -> Result<LayerSliceConfig> {
    let s = s.trim();
    if s.eq_ignore_ascii_case("auto") {
        let mid = total_layers / 2;
        return LayerSliceConfig::new(mid, total_layers.saturating_sub(1), total_layers);
    }

    let (start, end) = if let Some((start_str, end_str)) = s.split_once("..=") {
        let start: usize = start_str.trim().parse()?;
        let end: usize = end_str.trim().parse()?;
        (start, end)
    } else if let Some((start_str, end_str)) = s.split_once("..") {
        let start: usize = start_str.trim().parse()?;
        let end: usize = end_str.trim().parse()?;
        let inclusive_end = if end > start { end - 1 } else { start };
        (start, inclusive_end)
    } else if let Ok(single) = s.parse::<usize>() {
        (single, single)
    } else {
        anyhow::bail!(
            "Invalid layer range format: '{}'. Expected e.g. '16..32' or '16..=31'",
            s
        );
    };

    // A range that starts beyond this file's layer count cannot be honoured.
    // Silently returning "all layers" here used to hide a very common mistake:
    // passing global coordinates (e.g. "25..48") while pointing at an
    // already-sliced stage file, which quietly loaded the wrong partition.
    if start >= total_layers {
        anyhow::bail!(
            "Layer range '{}' starts at layer {}, but the loaded model has only {} layer(s). \
             If you are pointing at an already-sliced stage file, use local coordinates \
             (e.g. \"0..{}\") — the slicer re-indexes blocks per stage, so global coordinates \
             do not apply. Pass --layers auto to take the default split.",
            s,
            start,
            total_layers,
            total_layers.saturating_sub(1)
        );
    }
    if end < start {
        anyhow::bail!(
            "Layer range '{}' is inverted: start {} is greater than end {}",
            s,
            start,
            end
        );
    }

    let clamped_end = end.min(total_layers.saturating_sub(1));
    if clamped_end != end {
        tracing::warn!(
            requested_end = end,
            clamped_to = clamped_end,
            total_layers,
            "Layer range end exceeds this file's layer count and was clamped"
        );
    }
    LayerSliceConfig::new(start, clamped_end, total_layers)
}

/// Resolves worker bind `(host, port)`: authenticated `--model` pipeline mode defaults
/// omitted hosts to `0.0.0.0`, while unauthenticated stock RPC defaults to `127.0.0.1`.
fn resolve_worker_bind_addr(
    host: Option<String>,
    listen: Option<&str>,
    port: u16,
    has_model: bool,
) -> (String, u16) {
    let default_host = if has_model { "0.0.0.0" } else { "127.0.0.1" };
    let base_host = host.unwrap_or_else(|| default_host.to_string());
    if let Some(l) = listen {
        if let Ok(addr) = l.parse::<SocketAddr>() {
            return (addr.ip().to_string(), addr.port());
        } else if let Some((h, p)) = l.split_once(':') {
            let p_num = p.parse::<u16>().unwrap_or(port);
            let h_str = if h.trim().is_empty() {
                default_host
            } else {
                h.trim()
            };
            return (h_str.to_string(), p_num);
        } else if let Ok(p_num) = l.parse::<u16>() {
            return (default_host.to_string(), p_num);
        }
    }
    (base_host, port)
}

fn parse_cli_peer_hops(peers: Option<&String>) -> Result<(Vec<SocketAddr>, Vec<String>)> {
    let raw = match peers {
        Some(p) if !p.trim().is_empty() => p.trim(),
        _ => return Ok((Vec::new(), Vec::new())),
    };
    let paired = pairing::load_paired_peers();
    let overlay_only = aeromesh_core::overlay_only_pipeline_enabled();
    let mut addrs = Vec::new();
    let mut ids = Vec::new();

    for entry in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (explicit_id, addr_str) = match entry.split_once('@') {
            Some((pid, a)) => (Some(pid.trim()), a.trim()),
            None => (None, entry),
        };
        let addr: SocketAddr = addr_str.parse().with_context(|| {
            format!(
                "Invalid peer address '{}' (expected <ip:port> or <peer_id>@<ip:port>)",
                entry
            )
        })?;
        if overlay_only && !aeromesh_core::is_tailscale_overlay_ip(addr.ip()) {
            anyhow::bail!(
                "overlay_policy_violation: peer {} is outside Tailscale overlay while AEROMESH_PIPELINE_OVERLAY_ONLY is enabled",
                addr
            );
        }

        let matched = paired
            .iter()
            .find(|p| p.worker_endpoint.eq_ignore_ascii_case(&addr.to_string()));
        let resolved_id = if addr.ip().is_loopback() {
            let local_id = aeromesh_core::resolve_local_peer_id("worker");
            if let Some(pid) = explicit_id {
                anyhow::ensure!(
                    pid == local_id,
                    "unpaired_peer_mismatch: explicit peer_id '{}' does not match loopback identity '{}'",
                    pid,
                    local_id
                );
            }
            local_id
        } else if let Some(p) = matched {
            let reg_id = p.node_name.trim();
            anyhow::ensure!(
                !reg_id.is_empty(),
                "unpaired_peer_address: paired peer {} has empty node_name",
                addr
            );
            if let Some(pid) = explicit_id {
                anyhow::ensure!(
                    pid == reg_id || pid == p.id,
                    "unpaired_peer_mismatch: explicit peer_id '{}' does not match paired identity '{}' for {}",
                    pid,
                    reg_id,
                    addr
                );
            }
            reg_id.to_string()
        } else if let Some(pid) = explicit_id {
            anyhow::ensure!(
                !pid.is_empty(),
                "unpaired_peer_address: empty peer_id for {}",
                addr
            );
            pid.to_string()
        } else {
            anyhow::bail!(
                "unpaired_peer_address: peer {} is not in the paired cluster registry (pair first or pass explicit <peer_id>@<ip:port>)",
                addr
            );
        };

        addrs.push(addr);
        ids.push(resolved_id);
    }
    Ok((addrs, ids))
}

#[cfg(test)]
mod worker_bind_tests {
    use super::*;
    use aeromesh_engine::{validate_stock_rpc_bind, StockRpcBindPolicy};

    #[test]
    fn omitted_worker_host_defaults_to_loopback_for_stock_rpc() {
        let (h_stock, p_stock) = resolve_worker_bind_addr(None, None, 50052, false);
        assert_eq!(h_stock, "127.0.0.1");
        assert_eq!(p_stock, 50052);
        assert!(validate_stock_rpc_bind(&h_stock, p_stock, &StockRpcBindPolicy::default()).is_ok());

        let (h_listen, p_listen) = resolve_worker_bind_addr(None, Some(":50099"), 50052, false);
        assert_eq!(h_listen, "127.0.0.1");
        assert_eq!(p_listen, 50099);

        let (h_pipe, p_pipe) = resolve_worker_bind_addr(None, None, 50052, true);
        assert_eq!(h_pipe, "0.0.0.0");
        assert_eq!(p_pipe, 50052);
    }

    #[test]
    fn explicit_wildcard_host_rejected_for_stock_rpc() {
        let (h_explicit, p_explicit) =
            resolve_worker_bind_addr(Some("0.0.0.0".to_string()), None, 50052, false);
        assert_eq!(h_explicit, "0.0.0.0");
        assert!(
            validate_stock_rpc_bind(&h_explicit, p_explicit, &StockRpcBindPolicy::default())
                .is_err()
        );
    }
}
