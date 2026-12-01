use crate::job_object::SafeProcessJob;
use anyhow::{bail, Context, Result};
use std::net::{IpAddr, Ipv4Addr};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use tracing::{error, info, warn};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FirewallPolicyStatus {
    Unknown,
    BroadAllowExposed,
    NoBroadAllow,
    RestrictedScopedAllow,
}

#[derive(Debug, Clone)]
pub struct StockRpcBindPolicy {
    pub allow_unauthenticated_remote: bool,
    pub allowed_peers: Vec<String>,
    pub verified_tailscale_ips: Vec<IpAddr>,
    pub firewall_status: FirewallPolicyStatus,
}

impl Default for StockRpcBindPolicy {
    fn default() -> Self {
        Self {
            allow_unauthenticated_remote: false,
            allowed_peers: Vec::new(),
            verified_tailscale_ips: Vec::new(),
            firewall_status: FirewallPolicyStatus::Unknown,
        }
    }
}

pub fn is_tailscale_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            o[0] == 100 && (o[1] & 0xC0) == 64
        }
        IpAddr::V6(v6) => {
            let s = v6.segments();
            s[0] == 0xfd7a && s[1] == 0x115c && s[2] == 0xa1e0
        }
    }
}

fn is_private_or_overlay_ip(ip: IpAddr) -> bool {
    if is_tailscale_ip(ip) {
        return true;
    }
    match ip {
        IpAddr::V4(v4) => v4.is_private(),
        IpAddr::V6(v6) => (v6.segments()[0] & 0xfe00) == 0xfc00,
    }
}

/// Parses `AEROMESH_STOCK_RPC_ALLOWED_PEERS` / `--rpc-allowed-peers`, rejecting wildcards.
pub fn parse_stock_rpc_allowed_peers(raw: &str) -> Result<Vec<String>> {
    let mut peers = Vec::new();
    for token in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let lower = token.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "*" | "any"
                | "internet"
                | "localsubnet"
                | "local"
                | "0.0.0.0"
                | "0.0.0.0/0"
                | "::"
                | "::/0"
        ) {
            bail!(
                "Stock RPC allowed peer entry '{}' is a wildcard; specify concrete peer IPs or CIDRs",
                token
            );
        }
        if let Some((ip_part, prefix_part)) = token.split_once('/') {
            let ip: IpAddr = ip_part.trim().parse().map_err(|_| {
                anyhow::anyhow!("Invalid IP in stock RPC allowed peer '{}'", token)
            })?;
            let prefix: u8 = prefix_part.trim().parse().map_err(|_| {
                anyhow::anyhow!("Invalid CIDR prefix in stock RPC allowed peer '{}'", token)
            })?;
            let max_prefix = match ip {
                IpAddr::V4(_) => 32,
                IpAddr::V6(_) => 128,
            };
            if prefix == 0 || prefix > max_prefix || ip.is_unspecified() {
                bail!("Disallowed broad or unspecified CIDR '{}'", token);
            }
        } else {
            let ip: IpAddr = token.parse().map_err(|_| {
                anyhow::anyhow!(
                    "Invalid peer address '{}' (expected concrete IP or CIDR)",
                    token
                )
            })?;
            if ip.is_unspecified() {
                bail!("Unspecified IP '{}' cannot be used as an allowed peer", token);
            }
        }
        peers.push(token.to_string());
    }
    Ok(peers)
}

fn port_spec_covers_port(spec: &str, target_port: u16) -> bool {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("any") {
        return true;
    }
    for part in trimmed.split(',').map(str::trim) {
        if let Some((start_s, end_s)) = part.split_once('-') {
            if let (Ok(start), Ok(end)) = (start_s.trim().parse::<u16>(), end_s.trim().parse::<u16>()) {
                if start <= target_port && target_port <= end {
                    return true;
                }
            }
        } else if let Ok(p) = part.parse::<u16>() {
            if p == target_port {
                return true;
            }
        }
    }
    false
}

fn remote_ip_is_broad(remote_ip: &str) -> bool {
    let trimmed = remote_ip.trim();
    if trimmed.is_empty() {
        return true;
    }
    trimmed.split(',').map(str::trim).any(|tok| {
        let lower = tok.to_ascii_lowercase();
        matches!(
            lower.as_str(),
            "any" | "*" | "internet" | "localsubnet" | "0.0.0.0/0" | "::/0" | "0.0.0.0-255.255.255.255"
        )
    })
}

/// Audits `netsh advfirewall firewall show rule name=all dir=in verbose` output for exposure of `port`.
pub fn evaluate_netsh_firewall_rules(netsh_output: &str, port: u16) -> FirewallPolicyStatus {
    #[derive(Default)]
    struct Rule {
        seen: bool,
        enabled: bool,
        inbound: bool,
        allow: bool,
        proto_matches: bool,
        local_port_raw: String,
        remote_ip_raw: String,
        program_raw: String,
    }

    let mut rules: Vec<Rule> = Vec::new();
    let mut cur = Rule::default();

    let flush_rule = |cur: &mut Rule, rules: &mut Vec<Rule>| {
        if cur.seen {
            rules.push(std::mem::take(cur));
        }
    };

    for line in netsh_output.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            flush_rule(&mut cur, &mut rules);
            continue;
        }
        let Some((k, v)) = trimmed.split_once(':') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        match key {
            "Rule Name" => {
                flush_rule(&mut cur, &mut rules);
                cur.seen = true;
            }
            "Enabled" => cur.enabled = val.eq_ignore_ascii_case("yes"),
            "Direction" => cur.inbound = val.eq_ignore_ascii_case("in"),
            "Action" => cur.allow = val.eq_ignore_ascii_case("allow"),
            "Protocol" => {
                cur.proto_matches = val.eq_ignore_ascii_case("tcp")
                    || val.eq_ignore_ascii_case("any")
                    || val == "6";
            }
            "LocalPort" => cur.local_port_raw = val.to_string(),
            "RemoteIP" => cur.remote_ip_raw = val.to_string(),
            "Program" => cur.program_raw = val.to_ascii_lowercase(),
            _ => {}
        }
    }
    flush_rule(&mut cur, &mut rules);

    if rules.is_empty() {
        return FirewallPolicyStatus::Unknown;
    }

    let mut has_scoped_allow = false;
    for r in rules {
        if !(r.enabled && r.inbound && r.allow && r.proto_matches) {
            continue;
        }
        let is_rpc_binary = r.program_raw.contains("ggml-rpc-server")
            || r.program_raw.contains("aeromesh");
        let port_any = r.local_port_raw.trim().is_empty()
            || r.local_port_raw.trim().eq_ignore_ascii_case("any");
        let covers_port = if port_any {
            is_rpc_binary
        } else {
            port_spec_covers_port(&r.local_port_raw, port)
        };
        if !covers_port {
            continue;
        }
        if remote_ip_is_broad(&r.remote_ip_raw) {
            return FirewallPolicyStatus::BroadAllowExposed;
        }
        has_scoped_allow = true;
    }

    if has_scoped_allow {
        FirewallPolicyStatus::RestrictedScopedAllow
    } else {
        FirewallPolicyStatus::NoBroadAllow
    }
}

#[cfg(windows)]
pub fn probe_windows_firewall_policy(port: u16) -> FirewallPolicyStatus {
    match Command::new("netsh")
        .args(["advfirewall", "firewall", "show", "rule", "name=all", "dir=in", "verbose"])
        .output()
    {
        Ok(out) if out.status.success() => {
            evaluate_netsh_firewall_rules(&String::from_utf8_lossy(&out.stdout), port)
        }
        _ => FirewallPolicyStatus::Unknown,
    }
}

#[cfg(not(windows))]
pub fn probe_windows_firewall_policy(_port: u16) -> FirewallPolicyStatus {
    FirewallPolicyStatus::Unknown
}

fn env_truthy(name: &str) -> bool {
    matches!(
        std::env::var(name)
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes"
    )
}

impl StockRpcBindPolicy {
    pub fn from_system(
        port: u16,
        allow_remote_override: bool,
        allowed_peers_override: Option<&str>,
    ) -> Result<Self> {
        let raw_peers = allowed_peers_override
            .map(str::to_string)
            .unwrap_or_else(|| {
                std::env::var("AEROMESH_STOCK_RPC_ALLOWED_PEERS").unwrap_or_default()
            });
        let allowed_peers = parse_stock_rpc_allowed_peers(&raw_peers)?;

        let mut verified_tailscale_ips = Vec::new();
        if let Ok(status) = aeromesh_core::TailscaleInspector::get_status() {
            if let Some(self_node) = status.self_node {
                for raw in self_node.tailscale_ips {
                    if let Ok(ip) = raw.trim().parse::<IpAddr>() {
                        if is_tailscale_ip(ip) {
                            verified_tailscale_ips.push(ip);
                        }
                    }
                }
            }
        }

        Ok(Self {
            allow_unauthenticated_remote: allow_remote_override
                || env_truthy("AEROMESH_ALLOW_UNAUTHENTICATED_STOCK_RPC"),
            allowed_peers,
            verified_tailscale_ips,
            firewall_status: probe_windows_firewall_policy(port),
        })
    }
}

/// Validates that unauthenticated stock `ggml-rpc-server` binds only to an
/// explicit loopback IP, or to an explicitly authorized & firewall/overlay-scoped address.
pub fn validate_stock_rpc_bind(
    host: &str,
    port: u16,
    policy: &StockRpcBindPolicy,
) -> Result<IpAddr> {
    let trimmed = host.trim();
    if trimmed.is_empty() {
        bail!(
            "Refusing to start unauthenticated stock ggml-rpc-server without an explicit bind IP. \
             Prefer authenticated pipeline mode (`aeromesh worker --model <model.gguf>`) or bind `127.0.0.1`."
        );
    }

    let ip: IpAddr = if trimmed.eq_ignore_ascii_case("localhost") {
        IpAddr::V4(Ipv4Addr::LOCALHOST)
    } else {
        let stripped = trimmed
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .unwrap_or(trimmed);
        stripped.parse::<IpAddr>().map_err(|_| {
            anyhow::anyhow!(
                "Stock ggml-rpc-server bind '{}' is not an explicit IP address. \
                 Use `127.0.0.1` or an authenticated `aeromesh worker --model <model.gguf>` worker.",
                trimmed
            )
        })?
    };

    if ip.is_unspecified() {
        bail!(
            "Refusing to bind unauthenticated stock ggml-rpc-server to wildcard address '{}'. \
             Upstream ggml-rpc-server has no authentication. Use authenticated Zero-Weight Pipeline mode \
             (`aeromesh worker --model <model.gguf>`) for remote workers, or bind explicitly to `127.0.0.1`.",
            trimmed
        );
    }

    if ip.is_loopback() {
        return Ok(ip);
    }

    if !policy.allow_unauthenticated_remote {
        bail!(
            "Refusing remote unauthenticated stock ggml-rpc-server bind to '{}:{}'. \
             Prefer authenticated pipeline mode (`aeromesh worker --model <model.gguf>`), \
             or opt in explicitly with `--allow-insecure-stock-rpc` / `AEROMESH_ALLOW_UNAUTHENTICATED_STOCK_RPC=1` \
             plus a verified restricted peer/firewall policy.",
            ip,
            port
        );
    }

    if policy.allowed_peers.is_empty() {
        bail!(
            "Refusing remote stock ggml-rpc-server bind to '{}:{}': no restricted peer list configured. \
             Specify concrete peer IPs/CIDRs via `--rpc-allowed-peers` or `AEROMESH_STOCK_RPC_ALLOWED_PEERS`.",
            ip,
            port
        );
    }

    if policy.firewall_status == FirewallPolicyStatus::BroadAllowExposed {
        bail!(
            "Refusing remote stock ggml-rpc-server bind to '{}:{}': host firewall has a broad `RemoteIP=Any` inbound Allow rule.",
            ip,
            port
        );
    }

    if is_tailscale_ip(ip) {
        if !policy.verified_tailscale_ips.contains(&ip) {
            bail!(
                "Refusing remote stock ggml-rpc-server bind: '{}' is not an active local Tailscale IP verified on this node.",
                ip
            );
        }
        if !matches!(
            policy.firewall_status,
            FirewallPolicyStatus::NoBroadAllow | FirewallPolicyStatus::RestrictedScopedAllow
        ) {
            bail!(
                "Refusing remote stock ggml-rpc-server bind to '{}:{}': host firewall policy could not be verified restricted.",
                ip,
                port
            );
        }
        return Ok(ip);
    }

    if !is_private_or_overlay_ip(ip) {
        bail!(
            "Refusing unauthenticated stock ggml-rpc-server bind to public/routable address '{}'.",
            ip
        );
    }

    if policy.firewall_status != FirewallPolicyStatus::RestrictedScopedAllow {
        bail!(
            "Refusing remote stock ggml-rpc-server bind on LAN IP '{}:{}': \
             an enabled Windows Firewall inbound Allow rule on port {} scoped to specific RemoteIPs is required.",
            ip,
            port,
            port
        );
    }

    Ok(ip)
}

#[derive(Debug, Clone)]
pub struct InferenceResult {
    pub output_text: String,
    pub rpc_devices_detected: Vec<String>,
    pub performance_summary: Vec<String>,
}

pub struct EngineSupervisor {
    bin_dir: PathBuf,
    job: SafeProcessJob,
    active_children: Vec<Child>,
}

impl EngineSupervisor {
    pub fn new<P: AsRef<Path>>(workspace_root: P) -> Result<Self> {
        let ws = workspace_root.as_ref();
        let candidates = [
            ws.join("bin"),
            ws.join("llama.cpp")
                .join("build")
                .join("bin")
                .join("Release"),
            ws.join("..").join("bin"),
            ws.join("..")
                .join("llama.cpp")
                .join("build")
                .join("bin")
                .join("Release"),
            ws.join("..").join("..").join("bin"),
            ws.join("..")
                .join("..")
                .join("llama.cpp")
                .join("build")
                .join("bin")
                .join("Release"),
        ];

        let mut found_dir = None;
        for c in &candidates {
            if c.join("ggml-rpc-server.exe").exists() || c.join("llama-cli.exe").exists() {
                found_dir = Some(c.canonicalize().unwrap_or_else(|_| c.clone()));
                break;
            }
        }

        let bin_dir = match found_dir {
            Some(d) => d,
            None => bail!(
                "Could not find llama.cpp binary directory in {:?} or parent directories",
                ws
            ),
        };

        info!(bin_dir = %bin_dir.display(), "Engine supervisor initialized with binary directory");
        let job = SafeProcessJob::new()?;

        Ok(Self {
            bin_dir,
            job,
            active_children: Vec::new(),
        })
    }

    pub fn spawn_rpc_worker(&mut self, host: &str, port: u16, use_cache: bool) -> Result<()> {
        let policy = StockRpcBindPolicy::from_system(port, false, None)?;
        self.spawn_rpc_worker_with_policy(host, port, use_cache, &policy)
    }

    pub fn spawn_rpc_worker_with_policy(
        &mut self,
        host: &str,
        port: u16,
        use_cache: bool,
        policy: &StockRpcBindPolicy,
    ) -> Result<()> {
        let validated_ip = validate_stock_rpc_bind(host, port, policy)?;
        let validated_host = validated_ip.to_string();
        if !validated_ip.is_loopback() {
            warn!(
                host = %validated_host,
                port = port,
                allowed_peers = ?policy.allowed_peers,
                "⚠️ Starting unauthenticated stock ggml-rpc-server under explicit opt-in and verified restricted policy. \
                 Prefer authenticated Zero-Weight Pipeline mode (`aeromesh worker --model <model.gguf>`)."
            );
        }

        let exe = self.bin_dir.join("ggml-rpc-server.exe");
        if !exe.exists() {
            bail!("ggml-rpc-server.exe not found at {:?}", exe);
        }

        info!(host = %validated_host, port = port, cache = use_cache, "🚀 Spawning CUDA RPC backend worker");
        let mut cmd = Command::new(&exe);
        cmd.args(["--host", &validated_host, "--port", &port.to_string()]);
        if use_cache {
            cmd.arg("--cache");
        }

        let child = cmd.current_dir(&self.bin_dir).spawn().context(format!(
            "Failed to start ggml-rpc-server at {}:{}",
            validated_host, port
        ))?;

        self.job.assign_child(&child)?;
        self.active_children.push(child);
        info!("✅ RPC Worker process running in Windows Job Object");
        Ok(())
    }

    pub fn run_completion(
        &mut self,
        model_path: &Path,
        peers: &[String],
        n_gpu_layers: i32,
        prompt: &str,
    ) -> Result<InferenceResult> {
        // Resolve absolute model path so working directory does not break file access
        let abs_model_path = if model_path.is_absolute() {
            model_path.to_path_buf()
        } else {
            std::env::current_dir()?.join(model_path)
        };

        if !abs_model_path.exists() {
            bail!("Model file does not exist at {:?}", abs_model_path);
        }

        let exe_completion = self.bin_dir.join("llama-completion.exe");
        let exe_cli = self.bin_dir.join("llama-cli.exe");

        let exe = if exe_completion.exists() {
            exe_completion
        } else if exe_cli.exists() {
            exe_cli
        } else {
            bail!(
                "llama-completion.exe / llama-cli.exe not found in {:?}",
                self.bin_dir
            );
        };

        let mut cmd = Command::new(&exe);
        cmd.args([
            "-m",
            &abs_model_path.to_string_lossy(),
            "-ngl",
            &n_gpu_layers.to_string(),
            "-p",
            prompt,
            "-n",
            "128",
            "--no-warmup",
            "--simple-io",
            "-no-cnv",
            "--single-turn",
        ]);

        if !peers.is_empty() {
            let rpc_arg = peers.join(",");
            info!(rpc_peers = %rpc_arg, "Configuring multi-node RPC pipeline distribution");
            cmd.args(["--rpc", &rpc_arg]);
        }

        cmd.current_dir(&self.bin_dir);
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());

        info!(model = %abs_model_path.display(), "🚀 Launching inference run");
        let output = cmd.output().context("Failed to execute llama binary")?;

        let stdout_str = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr_str = String::from_utf8_lossy(&output.stderr).to_string();

        if !output.status.success() {
            error!(stderr = %stderr_str, "llama execution failed");
            bail!("llama execution failed with status: {}", output.status);
        }

        // Parse stderr to extract cluster offloading breakdown and performance metrics
        let mut rpc_devices = Vec::new();
        let mut perf_metrics = Vec::new();

        for line in stderr_str.lines() {
            let trimmed = line.trim();
            if (trimmed.contains("RPC")
                || trimmed.contains("CUDA")
                || trimmed.contains("offload")
                || trimmed.contains("device")
                || trimmed.contains("remote")
                || trimmed.contains("backend"))
                && !trimmed.contains("DEBUG")
                && !trimmed.is_empty()
            {
                rpc_devices.push(trimmed.to_string());
            }
            if trimmed.contains("eval time")
                || trimmed.contains("prompt eval time")
                || trimmed.contains("total time")
                || trimmed.contains("tokens per second")
            {
                perf_metrics.push(trimmed.to_string());
            }
        }

        Ok(InferenceResult {
            output_text: stdout_str,
            rpc_devices_detected: rpc_devices,
            performance_summary: perf_metrics,
        })
    }

    pub fn shutdown_all(&mut self) {
        info!("Tearing down all active worker child processes");
        for mut child in self.active_children.drain(..) {
            terminate_child_process(&mut child);
        }
    }
}

/// Terminates a child process (and its process tree on Windows) and waits for exit so
/// listening sockets and old secrets cannot outlive rotation/shutdown.
pub fn terminate_child_process(child: &mut Child) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        let _ = Command::new("taskkill")
            .creation_flags(CREATE_NO_WINDOW)
            .args(["/F", "/T", "/PID", &child.id().to_string()])
            .output();
    }
    let _ = child.kill();
    child.wait().is_ok()
}

impl Drop for EngineSupervisor {
    fn drop(&mut self) {
        self.shutdown_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stock_rpc_rejects_wildcards_and_allows_loopback() {
        let strict = StockRpcBindPolicy::default();
        for bad in ["0.0.0.0", "::", "[::]", "*", "worker.local", ""] {
            assert!(
                validate_stock_rpc_bind(bad, 50052, &strict).is_err(),
                "Expected '{}' to be rejected",
                bad
            );
        }
        assert_eq!(
            validate_stock_rpc_bind("127.0.0.1", 50052, &strict).unwrap(),
            IpAddr::V4(Ipv4Addr::LOCALHOST)
        );
        assert_eq!(
            validate_stock_rpc_bind("localhost", 50052, &strict).unwrap(),
            IpAddr::V4(Ipv4Addr::LOCALHOST)
        );
        assert_eq!(
            validate_stock_rpc_bind("::1", 50052, &strict).unwrap(),
            IpAddr::V6(std::net::Ipv6Addr::LOCALHOST)
        );
    }

    #[test]
    fn stock_rpc_remote_requires_opt_in_peers_and_verified_policy() {
        let ts_ip: IpAddr = "100.88.10.5".parse().unwrap();
        let lan_ip = "192.168.1.20";

        // Missing opt-in
        let p1 = StockRpcBindPolicy {
            allow_unauthenticated_remote: false,
            allowed_peers: vec!["100.88.10.2".to_string()],
            verified_tailscale_ips: vec![ts_ip],
            firewall_status: FirewallPolicyStatus::NoBroadAllow,
        };
        assert!(validate_stock_rpc_bind("100.88.10.5", 50052, &p1).is_err());

        // Missing restricted peers
        let p2 = StockRpcBindPolicy {
            allow_unauthenticated_remote: true,
            allowed_peers: vec![],
            verified_tailscale_ips: vec![ts_ip],
            firewall_status: FirewallPolicyStatus::NoBroadAllow,
        };
        assert!(validate_stock_rpc_bind("100.88.10.5", 50052, &p2).is_err());

        // Broad firewall rule always rejects even on Tailscale
        let p3 = StockRpcBindPolicy {
            allow_unauthenticated_remote: true,
            allowed_peers: vec!["100.88.10.2".to_string()],
            verified_tailscale_ips: vec![ts_ip],
            firewall_status: FirewallPolicyStatus::BroadAllowExposed,
        };
        assert!(validate_stock_rpc_bind("100.88.10.5", 50052, &p3).is_err());

        // Verified Tailscale overlay + NoBroadAllow + peers + opt-in succeeds
        let p4 = StockRpcBindPolicy {
            allow_unauthenticated_remote: true,
            allowed_peers: vec!["100.88.10.2".to_string()],
            verified_tailscale_ips: vec![ts_ip],
            firewall_status: FirewallPolicyStatus::NoBroadAllow,
        };
        assert_eq!(
            validate_stock_rpc_bind("100.88.10.5", 50052, &p4).unwrap(),
            ts_ip
        );

        // Private LAN without explicit scoped firewall rule fails closed; succeeds only with RestrictedScopedAllow
        assert!(validate_stock_rpc_bind(lan_ip, 50052, &p4).is_err());
        let p5 = StockRpcBindPolicy {
            allow_unauthenticated_remote: true,
            allowed_peers: vec!["192.168.1.50".to_string()],
            verified_tailscale_ips: vec![],
            firewall_status: FirewallPolicyStatus::RestrictedScopedAllow,
        };
        assert_eq!(
            validate_stock_rpc_bind(lan_ip, 50052, &p5)
                .unwrap()
                .to_string(),
            lan_ip
        );

        // Public IP always rejected
        assert!(validate_stock_rpc_bind("8.8.8.8", 50052, &p5).is_err());
    }

    #[test]
    fn allowed_peers_parser_rejects_wildcards() {
        for bad in ["*", "any", "0.0.0.0/0", "::/0", "LocalSubnet", "10.0.0.0/0"] {
            assert!(
                parse_stock_rpc_allowed_peers(bad).is_err(),
                "Expected '{}' to fail",
                bad
            );
        }
        assert_eq!(
            parse_stock_rpc_allowed_peers("100.64.0.10, 192.168.1.0/24").unwrap(),
            vec!["100.64.0.10", "192.168.1.0/24"]
        );
    }

    #[test]
    fn netsh_firewall_parser_detects_broad_vs_scoped_rules() {
        let broad = "\
Rule Name: Broad RPC
Enabled: Yes
Direction: In
RemoteIP: Any
Protocol: TCP
LocalPort: 50052
Action: Allow
";
        assert_eq!(
            evaluate_netsh_firewall_rules(broad, 50052),
            FirewallPolicyStatus::BroadAllowExposed
        );

        let scoped = "\
Rule Name: Scoped RPC
Enabled: Yes
Direction: In
RemoteIP: 100.64.0.10/32
Protocol: TCP
LocalPort: 50052
Action: Allow
";
        assert_eq!(
            evaluate_netsh_firewall_rules(scoped, 50052),
            FirewallPolicyStatus::RestrictedScopedAllow
        );

        let other_port = "\
Rule Name: HTTP
Enabled: Yes
Direction: In
RemoteIP: Any
Protocol: TCP
LocalPort: 80
Action: Allow
";
        assert_eq!(
            evaluate_netsh_firewall_rules(other_port, 50052),
            FirewallPolicyStatus::NoBroadAllow
        );
    }
}
