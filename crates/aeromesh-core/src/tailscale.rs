use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::process::Command;
use std::time::{Duration, Instant};
use tokio::net::TcpStream;
use tracing::{info, warn};

/// Returns `true` when `ip` belongs to the Tailscale CGNAT IPv4 (`100.64.0.0/10`)
/// or Tailscale IPv6 ULA (`fd7a:115c:a1e0::/48`) overlay range.
pub fn is_tailscale_overlay_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            o[0] == 100 && (64..=127).contains(&o[1])
        }
        IpAddr::V6(v6) => {
            let s = v6.segments();
            s[0] == 0xfd7a && s[1] == 0x115c && s[2] == 0xa1e0
        }
    }
}

/// Classifies a validated socket address as `"loopback"`, `"tailscale"`, or `"lan"`.
pub fn classify_transport_scope(addr: &SocketAddr) -> &'static str {
    if addr.ip().is_loopback() {
        "loopback"
    } else if is_tailscale_overlay_ip(addr.ip()) {
        "tailscale"
    } else {
        "lan"
    }
}

/// Checks whether strict Tailscale overlay routing is enforced for pipeline hops.
pub fn overlay_only_pipeline_enabled() -> bool {
    std::env::var("AEROMESH_PIPELINE_OVERLAY_ONLY")
        .ok()
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Resolves and validates a downstream hop address once into a concrete `SocketAddr`,
/// preventing DNS rebinding between validation and dial and enforcing optional overlay policy.
pub async fn resolve_and_validate_hop_addr(
    raw_addr: &str,
    overlay_only: bool,
) -> Result<SocketAddr> {
    let trimmed = raw_addr.trim();
    ensure!(
        !trimmed.is_empty() && !trimmed.contains('/') && !trimmed.contains(char::is_whitespace),
        "Invalid downstream hop address '{}'",
        raw_addr
    );

    let resolved = if let Ok(lit) = trimmed.parse::<SocketAddr>() {
        lit
    } else {
        tokio::net::lookup_host(trimmed)
            .await
            .with_context(|| format!("Failed to resolve downstream hop address '{}'", trimmed))?
            .next()
            .ok_or_else(|| anyhow::anyhow!("No addresses resolved for '{}'", trimmed))?
    };

    ensure!(
        resolved.port() > 0,
        "Invalid port 0 on downstream hop '{}'",
        trimmed
    );
    let ip = resolved.ip();
    ensure!(
        !ip.is_unspecified() && !ip.is_multicast(),
        "Blocked unspecified/multicast downstream hop address '{}'",
        resolved
    );
    let is_link_local = match ip {
        IpAddr::V4(v4) => v4.is_link_local(),
        IpAddr::V6(v6) => (v6.segments()[0] & 0xffc0) == 0xfe80,
    };
    ensure!(
        !is_link_local,
        "Blocked link-local downstream hop address '{}'",
        resolved
    );

    if overlay_only {
        ensure!(
            is_tailscale_overlay_ip(ip),
            "overlay_policy_violation: downstream hop {} is outside the Tailscale overlay while AEROMESH_PIPELINE_OVERLAY_ONLY is enabled",
            resolved
        );
    }

    Ok(resolved)
}

/// Deserialises a field that Tailscale may emit as `null`, omits entirely, or
/// populates with a list — treating both of the former as an empty list.
///
/// `tailscale status --json` sets `TailscaleIPs: null` for peers that have not
/// been assigned an address yet (and while the daemon is in `NoState`). Without
/// this, the whole status payload fails to parse and every cluster command dies
/// with "invalid type: null, expected a sequence".
fn de_string_vec_or_empty<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<Vec<String>>::deserialize(deserializer)?;
    Ok(value.unwrap_or_default())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TailscalePeerInfo {
    #[serde(rename = "HostName", default = "unknown_host_name")]
    pub host_name: String,
    #[serde(
        rename = "TailscaleIPs",
        default,
        deserialize_with = "de_string_vec_or_empty"
    )]
    pub tailscale_ips: Vec<String>,
    #[serde(rename = "Relay", default)]
    pub relay: Option<String>,
    #[serde(rename = "CurAddr", default)]
    pub cur_addr: Option<String>,
    #[serde(rename = "Active", default)]
    pub active: Option<bool>,
    #[serde(rename = "RxBytes", default)]
    pub rx_bytes: Option<u64>,
    #[serde(rename = "TxBytes", default)]
    pub tx_bytes: Option<u64>,
}

fn unknown_host_name() -> String {
    "unknown".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TailscaleStatusOutput {
    #[serde(rename = "Self", default)]
    pub self_node: Option<TailscalePeerInfo>,
    #[serde(rename = "Peer", default)]
    pub peer: Option<HashMap<String, TailscalePeerInfo>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerLinkQuality {
    pub host_name: String,
    pub ip: String,
    pub is_direct_wireguard: bool,
    pub relay_region: Option<String>,
    pub tcp_rtt_ms: f64,
    pub is_acceptable: bool, // true if direct or RTT <= 150ms
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredNodeStatus {
    pub host_name: String,
    pub ip: String,
    pub is_self: bool,
    pub is_tailscale_active: bool,
    pub is_direct_wireguard: bool,
    pub relay_region: Option<String>,
    pub rpc_online: bool,
    pub rtt_ms: Option<f64>,
    pub cluster_ready: bool,
}

pub struct TailscaleInspector;

impl TailscaleInspector {
    pub fn get_status() -> Result<TailscaleStatusOutput> {
        let output = Command::new("tailscale")
            .args(["status", "--json"])
            .output()
            .context("Failed to execute 'tailscale status --json'")?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            anyhow::bail!("tailscale status failed: {}", stderr);
        }

        let parsed: TailscaleStatusOutput = serde_json::from_slice(&output.stdout)
            .context("Failed to parse tailscale JSON output")?;
        Ok(parsed)
    }

    pub async fn probe_socket_link(target: SocketAddr) -> Result<PeerLinkQuality> {
        let start = Instant::now();
        let stream = tokio::time::timeout(Duration::from_millis(3000), TcpStream::connect(target))
            .await
            .context(format!("Timeout connecting to Tailscale target {}", target))??;

        // Ensure TCP_NODELAY is active for minimum latency
        stream.set_nodelay(true)?;
        let rtt = start.elapsed();
        let rtt_ms = (rtt.as_micros() as f64) / 1000.0;

        // Cross-reference with tailscale status to detect DERP
        let mut is_direct = true;
        let mut relay_region = None;
        let ip_str = target.ip().to_string();
        let mut host_name = target.to_string();

        if let Ok(status) = Self::get_status() {
            if let Some(peers) = status.peer {
                for (_key, p) in peers {
                    if p.tailscale_ips.iter().any(|ip| ip == &ip_str) {
                        host_name = p.host_name;
                        if let Some(relay) = &p.relay {
                            if p.cur_addr.is_none() {
                                is_direct = false;
                                relay_region = Some(relay.clone());
                            }
                        }
                        break;
                    }
                }
            }
        }

        // CRUCIAL RULE: Must not route via DERP or exceed 150ms RTT
        let is_acceptable = is_direct && (rtt_ms <= 150.0);

        if !is_acceptable {
            warn!(
                target = %target,
                rtt_ms = rtt_ms,
                is_direct = is_direct,
                relay = ?relay_region,
                "⚠️ Tailscale link degraded: high latency or DERP relay active"
            );
        } else {
            info!(
                target = %target,
                rtt_ms = rtt_ms,
                is_direct = is_direct,
                "✅ Tailscale Direct WireGuard link established"
            );
        }

        Ok(PeerLinkQuality {
            host_name,
            ip: ip_str,
            is_direct_wireguard: is_direct,
            relay_region,
            tcp_rtt_ms: rtt_ms,
            is_acceptable,
        })
    }

    pub async fn discover_cluster_nodes(port: u16) -> Result<Vec<DiscoveredNodeStatus>> {
        // Tailscale being absent or logged out is a normal configuration (LAN-only
        // clusters, CI, a first run before `tailscale up`). Report it and return an
        // empty mesh rather than failing the whole command.
        let status = match Self::get_status() {
            Ok(s) => s,
            Err(err) => {
                warn!(
                    error = %err,
                    "Tailscale status unavailable; reporting an empty cluster mesh. \
                     LAN/loopback clusters do not require Tailscale."
                );
                return Ok(Vec::new());
            }
        };
        let mut nodes = Vec::new();

        // 1. This node. RTT is measured rather than assumed, and a loopback /
        //    local address is explicitly *not* reported as a WireGuard link:
        //    claiming a direct tunnel for the local node misleads the HUD.
        if let Some(self_node) = status.self_node {
            let self_ip = self_node
                .tailscale_ips
                .first()
                .cloned()
                .unwrap_or_else(|| "127.0.0.1".into());
            let socket: SocketAddr = format!("{}:{}", self_ip, port)
                .parse()
                .unwrap_or_else(|_| SocketAddr::from(([127, 0, 0, 1], port)));

            let start = Instant::now();
            let rpc_online =
                match tokio::time::timeout(Duration::from_millis(500), TcpStream::connect(socket))
                    .await
                {
                    Ok(Ok(stream)) => {
                        let _ = stream.set_nodelay(true);
                        true
                    }
                    _ => false,
                };
            let measured_rtt = if rpc_online {
                Some((start.elapsed().as_micros() as f64) / 1000.0)
            } else {
                None
            };

            let is_loopback = socket.ip().is_loopback();
            nodes.push(DiscoveredNodeStatus {
                host_name: format!("{} (this node)", self_node.host_name),
                ip: self_ip,
                is_self: true,
                is_tailscale_active: !is_loopback,
                // A local socket is not traversing WireGuard.
                is_direct_wireguard: !is_loopback,
                relay_region: None,
                rpc_online,
                rtt_ms: measured_rtt,
                cluster_ready: rpc_online,
            });
        }

        // 2. Check peer nodes
        if let Some(peers) = status.peer {
            for (_id, peer) in peers {
                if let Some(ip) = peer.tailscale_ips.first() {
                    let addr_str = format!("{}:{}", ip, port);
                    let mut is_direct = true;
                    let mut relay_region = None;

                    if let Some(relay) = &peer.relay {
                        if peer.cur_addr.is_none() {
                            is_direct = false;
                            relay_region = Some(relay.clone());
                        }
                    }

                    let active = peer.active.unwrap_or(false);
                    let mut rpc_online = false;
                    let mut rtt_ms = None;

                    if let Ok(addr) = addr_str.parse::<SocketAddr>() {
                        let start = Instant::now();
                        if let Ok(Ok(stream)) = tokio::time::timeout(
                            Duration::from_millis(1500),
                            TcpStream::connect(addr),
                        )
                        .await
                        {
                            let _ = stream.set_nodelay(true);
                            rpc_online = true;
                            rtt_ms = Some((start.elapsed().as_micros() as f64) / 1000.0);
                        }
                    }

                    let cluster_ready =
                        rpc_online && is_direct && rtt_ms.is_some_and(|r| r <= 150.0);

                    nodes.push(DiscoveredNodeStatus {
                        host_name: peer.host_name,
                        ip: ip.clone(),
                        is_self: false,
                        is_tailscale_active: active,
                        is_direct_wireguard: is_direct,
                        relay_region,
                        rpc_online,
                        rtt_ms,
                        cluster_ready,
                    });
                }
            }
        }

        Ok(nodes)
    }
}
