use anyhow::{bail, ensure, Result};
use std::io::Cursor;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpStream;
use tokio::sync::watch;

use crate::activation::{
    ActivationFrame, HandshakeRequest, HandshakeResponse, TokenResponseFrame, HOP_PROTOCOL_VERSION,
    PROTOCOL_VERSION,
};
use crate::secure_channel::{
    build_hop_transcript, compute_hop_init_proof, constant_time_eq, resolve_local_peer_id,
    verify_hop_resp_proof, ClusterKeyState, HopAuthContext, SecureTcpChannel, SessionLease,
};
use crate::shm::{SharedMemoryRingBuffer, DEFAULT_SHM_BUFFER_SIZE};
use crate::tailscale::{classify_transport_scope, resolve_and_validate_hop_addr};

// ---------------------------------------------------------------------------
// TCP Transport (Low-Latency Tuned Sockets for Cross-Node Clusters)
// ---------------------------------------------------------------------------

pub struct TcpPipelineTransport {
    channel: SecureTcpChannel,
    epoch_rx: Option<watch::Receiver<u64>>,
    session_epoch: u64,
    lease: Option<SessionLease>,
}

impl TcpPipelineTransport {
    /// Wraps an already mutually-authenticated encrypted worker TCP channel.
    pub fn new(channel: SecureTcpChannel) -> Self {
        let session_epoch = channel.session_epoch();
        Self {
            channel,
            epoch_rx: None,
            session_epoch,
            lease: None,
        }
    }

    /// Wraps an authenticated channel bound to `key_state` so rotation immediately aborts I/O.
    pub fn new_with_key_state(channel: SecureTcpChannel, key_state: &Arc<ClusterKeyState>) -> Self {
        let session_epoch = channel.session_epoch();
        let epoch_rx = Some(key_state.subscribe());
        let lease = if session_epoch > 0 {
            Some(key_state.register_session(session_epoch))
        } else {
            None
        };
        Self {
            channel,
            epoch_rx,
            session_epoch,
            lease,
        }
    }

    async fn check_epoch_active(&mut self) -> Result<()> {
        if let Some(ref rx) = self.epoch_rx {
            if self.session_epoch > 0 && *rx.borrow() > self.session_epoch {
                if let Some(ref lease) = self.lease {
                    lease.mark_revoked();
                }
                self.channel.shutdown().await;
                bail!("Coordinator session revoked due to cluster key rotation");
            }
        }
        Ok(())
    }

    pub async fn shutdown(&mut self) {
        self.channel.shutdown().await;
    }

    pub async fn connect(addr: SocketAddr) -> Result<Self> {
        let stream =
            tokio::time::timeout(Duration::from_secs(10), TcpStream::connect(addr)).await??;
        stream.set_nodelay(true)?;
        Self::configure_low_latency_stream(&stream);
        let channel = tokio::time::timeout(
            Duration::from_secs(10),
            SecureTcpChannel::connect(stream, "coordinator"),
        )
        .await
        .map_err(|_| anyhow::anyhow!("Secure worker channel handshake timed out"))??;
        Ok(Self::new(channel))
    }

    #[cfg(windows)]
    pub fn configure_low_latency_stream(stream: &TcpStream) {
        use std::os::windows::io::AsRawSocket;
        const SIO_TCP_SET_ACK_FREQUENCY: u32 = 0x98000017;
        const SIO_LOOPBACK_FAST_PATH: u32 = 0x98000010;
        const SOL_SOCKET: i32 = 0xffff;
        const SO_SNDBUF: i32 = 0x1001;
        const SO_RCVBUF: i32 = 0x1002;
        #[link(name = "ws2_32")]
        extern "system" {
            fn WSAIoctl(
                s: usize,
                io_control_code: u32,
                in_buf: *const std::ffi::c_void,
                in_buf_len: u32,
                out_buf: *mut std::ffi::c_void,
                out_buf_len: u32,
                bytes_returned: *mut u32,
                overlapped: *mut std::ffi::c_void,
                completion_routine: *mut std::ffi::c_void,
            ) -> i32;
            fn setsockopt(
                s: usize,
                level: i32,
                optname: i32,
                optval: *const std::ffi::c_void,
                optlen: i32,
            ) -> i32;
        }
        let _ = stream.set_nodelay(true);
        let raw = stream.as_raw_socket() as usize;
        let enable: u32 = 1;
        let mut bytes_returned: u32 = 0;
        let buf_size: i32 = 512 * 1024;
        unsafe {
            let _ = WSAIoctl(
                raw,
                SIO_TCP_SET_ACK_FREQUENCY,
                (&enable as *const u32).cast::<std::ffi::c_void>(),
                std::mem::size_of::<u32>() as u32,
                std::ptr::null_mut(),
                0,
                &mut bytes_returned,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            let _ = WSAIoctl(
                raw,
                SIO_LOOPBACK_FAST_PATH,
                (&enable as *const u32).cast::<std::ffi::c_void>(),
                std::mem::size_of::<u32>() as u32,
                std::ptr::null_mut(),
                0,
                &mut bytes_returned,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            );
            let _ = setsockopt(
                raw,
                SOL_SOCKET,
                SO_SNDBUF,
                (&buf_size as *const i32).cast::<std::ffi::c_void>(),
                std::mem::size_of::<i32>() as i32,
            );
            let _ = setsockopt(
                raw,
                SOL_SOCKET,
                SO_RCVBUF,
                (&buf_size as *const i32).cast::<std::ffi::c_void>(),
                std::mem::size_of::<i32>() as i32,
            );
        }
    }

    #[cfg(not(windows))]
    pub fn configure_low_latency_stream(stream: &TcpStream) {
        let _ = stream.set_nodelay(true);
    }

    pub async fn send_activation(&mut self, frame: &ActivationFrame) -> Result<()> {
        self.check_epoch_active().await?;
        self.channel.write_activation(frame).await
    }

    pub async fn recv_activation(&mut self) -> Result<ActivationFrame> {
        self.check_epoch_active().await?;
        if let Some(ref mut rx) = self.epoch_rx {
            let res = self
                .channel
                .read_activation_with_epoch(rx, self.session_epoch)
                .await;
            if res.is_err() {
                if let Some(ref lease) = self.lease {
                    lease.mark_revoked();
                }
            }
            return res;
        }
        self.channel.read_activation().await
    }

    pub async fn send_response(&mut self, frame: &TokenResponseFrame) -> Result<()> {
        self.check_epoch_active().await?;
        self.channel.write_token_response(frame).await
    }

    pub async fn recv_response(&mut self) -> Result<TokenResponseFrame> {
        self.check_epoch_active().await?;
        if let Some(ref mut rx) = self.epoch_rx {
            let res = self
                .channel
                .read_token_response_with_epoch(rx, self.session_epoch)
                .await;
            if res.is_err() {
                if let Some(ref lease) = self.lease {
                    lease.mark_revoked();
                }
            }
            return res;
        }
        self.channel.read_token_response().await
    }
}

// ---------------------------------------------------------------------------
// SHM Transport (Intra-Host Zero-Kernel-Copy Shared Memory)
// ---------------------------------------------------------------------------

pub struct ShmPipelineTransport {
    pub send_rb: SharedMemoryRingBuffer,
    pub recv_rb: SharedMemoryRingBuffer,
}

impl ShmPipelineTransport {
    pub fn new_coordinator(channel_id: u16) -> Result<Self> {
        let base_dir = std::env::temp_dir().join("aeromesh_shm");
        let forward_path = base_dir.join(format!("channel_{}_fwd.bin", channel_id));
        let backward_path = base_dir.join(format!("channel_{}_bwd.bin", channel_id));

        let send_rb =
            SharedMemoryRingBuffer::create_or_open(&forward_path, DEFAULT_SHM_BUFFER_SIZE)?;
        let recv_rb =
            SharedMemoryRingBuffer::create_or_open(&backward_path, DEFAULT_SHM_BUFFER_SIZE)?;

        Ok(Self { send_rb, recv_rb })
    }

    pub fn open_worker(channel_id: u16) -> Result<Self> {
        let base_dir = std::env::temp_dir().join("aeromesh_shm");
        let forward_path = base_dir.join(format!("channel_{}_fwd.bin", channel_id));
        let backward_path = base_dir.join(format!("channel_{}_bwd.bin", channel_id));

        let recv_rb =
            SharedMemoryRingBuffer::create_or_open(&forward_path, DEFAULT_SHM_BUFFER_SIZE)?;
        let send_rb =
            SharedMemoryRingBuffer::create_or_open(&backward_path, DEFAULT_SHM_BUFFER_SIZE)?;

        Ok(Self { send_rb, recv_rb })
    }

    pub async fn send_activation(&mut self, frame: &ActivationFrame) -> Result<()> {
        let bytes = frame.encode();
        self.send_rb.write_slice(&bytes)?;
        Ok(())
    }

    pub async fn recv_activation(&mut self) -> Result<ActivationFrame> {
        let start = std::time::Instant::now();
        let mut spins = 0u32;
        loop {
            if let Some(bytes) = self.recv_rb.read_slice()? {
                let mut cursor = Cursor::new(bytes);
                return ActivationFrame::decode_sync(&mut cursor);
            }
            if spins < 64 {
                spins += 1;
                tokio::task::yield_now().await;
                continue;
            }
            if start.elapsed() > Duration::from_secs(60) {
                bail!("SHM activation receive timeout");
            }
            tokio::time::sleep(Duration::from_micros(200)).await;
        }
    }

    pub async fn send_response(&mut self, frame: &TokenResponseFrame) -> Result<()> {
        let bytes = frame.encode();
        self.send_rb.write_slice(&bytes)?;
        Ok(())
    }

    pub async fn recv_response(&mut self) -> Result<TokenResponseFrame> {
        let start = std::time::Instant::now();
        let mut spins = 0u32;
        loop {
            if let Some(bytes) = self.recv_rb.read_slice()? {
                let mut cursor = Cursor::new(bytes);
                return TokenResponseFrame::decode_sync(&mut cursor);
            }
            if spins < 64 {
                spins += 1;
                tokio::task::yield_now().await;
                continue;
            }
            if start.elapsed() > Duration::from_secs(60) {
                bail!("SHM response receive timeout");
            }
            tokio::time::sleep(Duration::from_micros(200)).await;
        }
    }
}

// ---------------------------------------------------------------------------
// Sealed Per-Hop Authenticated & Destination-Bound Channel (`aeromesh-hop-v2`)
// ---------------------------------------------------------------------------

/// Sealed outbound pipeline hop channel. Only constructible via
/// [`AuthenticatedHopChannel::establish_verified`], guaranteeing mutual
/// `aeromesh-hop-v2` proof verification, destination identity binding, per-hop
/// AEAD rekeying, and live `ClusterKeyState` epoch revocation before any
/// activation bytes can be transmitted.
pub struct AuthenticatedHopChannel {
    inner: TcpPipelineTransport,
    hop_ctx: HopAuthContext,
    responder_peer_id: String,
    transport_scope: &'static str,
}

impl std::fmt::Debug for AuthenticatedHopChannel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AuthenticatedHopChannel")
            .field("hop_index", &self.hop_ctx.hop_index)
            .field("responder_peer_id", &self.responder_peer_id)
            .field("canonical_target_addr", &self.hop_ctx.canonical_target_addr)
            .field("transport_scope", &self.transport_scope)
            .finish()
    }
}

impl AuthenticatedHopChannel {
    pub async fn establish_verified(
        target_addr: &str,
        expected_responder_peer_id: &str,
        mut req: HandshakeRequest,
        local_role: &str,
        key_state: &Arc<ClusterKeyState>,
        overlay_only: bool,
    ) -> Result<(Self, HandshakeResponse)> {
        let expected_id = expected_responder_peer_id.trim();
        ensure!(
            !expected_id.is_empty(),
            "downstream_peer_auth_failed: expected_responder_peer_id must not be empty"
        );
        ensure!(
            req.hop_protocol_version == HOP_PROTOCOL_VERSION,
            "unsupported_hop_protocol: expected hop_protocol_version {}, got {}",
            HOP_PROTOCOL_VERSION,
            req.hop_protocol_version
        );

        let resolved_addr = resolve_and_validate_hop_addr(target_addr, overlay_only)
            .await
            .map_err(|e| anyhow::anyhow!("downstream_peer_auth_failed: {}", e))?;
        let transport_scope = classify_transport_scope(&resolved_addr);

        let stream =
            tokio::time::timeout(Duration::from_secs(10), TcpStream::connect(resolved_addr))
                .await
                .map_err(|_| {
                    anyhow::anyhow!(
                        "downstream_peer_auth_failed: TCP connect to {} timed out",
                        resolved_addr
                    )
                })?
                .map_err(|e| {
                    anyhow::anyhow!(
                        "downstream_peer_auth_failed: TCP connect to {} failed: {}",
                        resolved_addr,
                        e
                    )
                })?;
        TcpPipelineTransport::configure_low_latency_stream(&stream);

        let allowed = vec![expected_id.to_string()];
        let mut channel = tokio::time::timeout(
            Duration::from_secs(10),
            SecureTcpChannel::connect_with_key_state_and_allowed(
                stream, local_role, key_state, &allowed,
            ),
        )
        .await
        .map_err(|_| anyhow::anyhow!("downstream_peer_auth_failed: AMSH handshake timed out"))?
        .map_err(|e| anyhow::anyhow!("downstream_peer_auth_failed: {}", e))?;

        let (active_secret, _) = match key_state.resolve_secret_for_peer(expected_id) {
            Ok(v) => v,
            Err(e) => {
                channel.shutdown().await;
                bail!("downstream_peer_auth_failed: {}", e);
            }
        };

        let mut initiator_nonce = [0u8; 32];
        if let Err(e) = getrandom::getrandom(&mut initiator_nonce) {
            channel.shutdown().await;
            bail!("downstream_peer_auth_failed: CSPRNG failure: {}", e);
        }

        let ctx = HopAuthContext {
            session_id: req.session_id,
            hop_index: req.hop_index,
            initiator_peer_id: resolve_local_peer_id(local_role),
            expected_responder_peer_id: expected_id.to_string(),
            canonical_target_addr: resolved_addr.to_string(),
            layer_start: req.worker_layer_start,
            layer_end: req.worker_layer_end,
            key_epoch: channel.session_epoch(),
        };

        let init_proof = compute_hop_init_proof(
            &active_secret,
            &ctx,
            &channel.req_binding_token(),
            &initiator_nonce,
        );

        req.version = PROTOCOL_VERSION;
        req.hop_protocol_version = HOP_PROTOCOL_VERSION;
        req.initiator_peer_id = ctx.initiator_peer_id.clone();
        req.expected_responder_peer_id = ctx.expected_responder_peer_id.clone();
        req.canonical_target_addr = ctx.canonical_target_addr.clone();
        req.initiator_nonce = initiator_nonce;
        req.auth_token = init_proof;

        if let Err(e) = channel.write_handshake_request(&req).await {
            channel.shutdown().await;
            bail!(
                "downstream_peer_auth_failed: failed writing hop handshake: {}",
                e
            );
        }

        let resp =
            match tokio::time::timeout(Duration::from_secs(10), channel.read_handshake_response())
                .await
            {
                Ok(Ok(r)) => r,
                Ok(Err(e)) => {
                    channel.shutdown().await;
                    bail!(
                        "downstream_peer_auth_failed: failed reading hop handshake response: {}",
                        e
                    );
                }
                Err(_) => {
                    channel.shutdown().await;
                    bail!("downstream_peer_auth_failed: hop handshake response timed out");
                }
            };

        if resp.hop_protocol_version != HOP_PROTOCOL_VERSION {
            channel.shutdown().await;
            bail!(
                "unsupported_hop_protocol: expected hop_protocol_version {}, got {}",
                HOP_PROTOCOL_VERSION,
                resp.hop_protocol_version
            );
        }
        if !resp.accepted {
            channel.shutdown().await;
            bail!(
                "downstream_peer_auth_failed: peer rejected hop handshake: {}",
                resp.error_message
            );
        }
        if resp.responder_peer_id != expected_id {
            channel.shutdown().await;
            bail!(
                "downstream_peer_auth_failed: responder identity '{}' != expected '{}'",
                resp.responder_peer_id,
                expected_id
            );
        }
        if !constant_time_eq(&resp.initiator_nonce, &initiator_nonce) {
            channel.shutdown().await;
            bail!("downstream_peer_auth_failed: echoed initiator_nonce mismatch");
        }
        if constant_time_eq(&resp.responder_proof, &init_proof) {
            channel.shutdown().await;
            bail!("downstream_peer_auth_failed: reflection attack detected (responder echoed init proof)");
        }
        if !verify_hop_resp_proof(
            &active_secret,
            &ctx,
            &channel.resp_binding_token(),
            &initiator_nonce,
            &resp.responder_nonce,
            &resp.responder_proof,
        ) {
            channel.shutdown().await;
            bail!("downstream_peer_auth_failed: responder_proof verification failed");
        }
        if key_state.epoch() > ctx.key_epoch {
            channel.shutdown().await;
            bail!("downstream_peer_auth_failed: cluster key rotated during hop handshake");
        }

        let hop_transcript = build_hop_transcript(
            &ctx,
            &channel.resp_binding_token(),
            &initiator_nonce,
            &resp.responder_nonce,
        );
        channel.rekey_for_hop(&active_secret, &hop_transcript);

        let inner = TcpPipelineTransport::new_with_key_state(channel, key_state);
        Ok((
            Self {
                inner,
                hop_ctx: ctx,
                responder_peer_id: expected_id.to_string(),
                transport_scope,
            },
            resp,
        ))
    }

    pub async fn send_activation(&mut self, frame: &ActivationFrame) -> Result<()> {
        self.inner.send_activation(frame).await
    }

    pub async fn recv_response(&mut self) -> Result<TokenResponseFrame> {
        self.inner.recv_response().await
    }

    pub async fn recv_token_response(&mut self) -> Result<TokenResponseFrame> {
        self.inner.recv_response().await
    }

    pub async fn shutdown(&mut self) {
        self.inner.shutdown().await;
    }

    pub fn hop_context(&self) -> &HopAuthContext {
        &self.hop_ctx
    }

    pub fn responder_peer_id(&self) -> &str {
        &self.responder_peer_id
    }

    pub fn session_epoch(&self) -> u64 {
        self.hop_ctx.key_epoch
    }

    pub fn transport_scope(&self) -> &'static str {
        self.transport_scope
    }
}

// ---------------------------------------------------------------------------
// Unified PipelineTransport Enum (Zero Vtable Overhead & High Speed)
// ---------------------------------------------------------------------------

pub enum PipelineTransport {
    Tcp(TcpPipelineTransport),
    Hop(AuthenticatedHopChannel),
    Shm(ShmPipelineTransport),
}

impl PipelineTransport {
    pub async fn send_activation(&mut self, frame: &ActivationFrame) -> Result<()> {
        match self {
            Self::Tcp(t) => t.send_activation(frame).await,
            Self::Hop(h) => h.send_activation(frame).await,
            Self::Shm(s) => s.send_activation(frame).await,
        }
    }

    pub async fn recv_activation(&mut self) -> Result<ActivationFrame> {
        match self {
            Self::Tcp(t) => t.recv_activation().await,
            Self::Hop(_) => {
                bail!("Outbound AuthenticatedHopChannel does not receive upstream activations")
            }
            Self::Shm(s) => s.recv_activation().await,
        }
    }

    pub async fn send_response(&mut self, frame: &TokenResponseFrame) -> Result<()> {
        match self {
            Self::Tcp(t) => t.send_response(frame).await,
            Self::Hop(_) => {
                bail!("Outbound AuthenticatedHopChannel does not send token responses upstream")
            }
            Self::Shm(s) => s.send_response(frame).await,
        }
    }

    pub async fn recv_response(&mut self) -> Result<TokenResponseFrame> {
        match self {
            Self::Tcp(t) => t.recv_response().await,
            Self::Hop(h) => h.recv_response().await,
            Self::Shm(s) => s.recv_response().await,
        }
    }

    pub async fn shutdown(&mut self) {
        match self {
            Self::Tcp(t) => t.shutdown().await,
            Self::Hop(h) => h.shutdown().await,
            Self::Shm(_) => {}
        }
    }

    pub fn is_shm(&self) -> bool {
        matches!(self, Self::Shm(_))
    }
}

// ---------------------------------------------------------------------------
// Factory for Automatic Transport Selection
// ---------------------------------------------------------------------------

pub struct PipelineTransportFactory;

impl PipelineTransportFactory {
    pub fn is_local_address(addr: &SocketAddr) -> bool {
        let ip = addr.ip();
        ip.is_loopback() || ip.is_unspecified()
    }

    pub async fn connect_auto(target: SocketAddr) -> Result<PipelineTransport> {
        if Self::is_local_address(&target) {
            let channel_id = target.port();
            if let Ok(shm_transport) = ShmPipelineTransport::new_coordinator(channel_id) {
                return Ok(PipelineTransport::Shm(shm_transport));
            }
        }
        let tcp_transport = TcpPipelineTransport::connect(target).await?;
        Ok(PipelineTransport::Tcp(tcp_transport))
    }
}
