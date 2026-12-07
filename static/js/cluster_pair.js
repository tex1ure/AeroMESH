/**
 * AeroMESH Cluster Pairing & Secret Sync Controller
 *
 * Manages one-click LAN / Tailscale cluster pairing (`aeromesh-pair-v1`),
 * live 6-digit PIN + invite token hosting, nearby pairing host discovery,
 * encrypted secret sync, cluster key rotation, and paired peer management.
 */
(function initClusterPairing() {
  'use strict';

  const state = {
    status: null,
    nearbyHosts: [],
    modelReport: null,
    syncJobs: [],
    checkingModels: false,
    pollTimer: null,
    syncPollTimer: null,
    countdownTimer: null,
    localExpiresIn: 0,
    confirmRotate: false,
    confirmUnpairId: null,
    joining: false,
    peerSort: { key: 'name', dir: 'asc' },
    peerFilter: '',
  };

  function getApiUrl(path) {
    if (typeof window.getApiUrl === 'function') return window.getApiUrl(path);
    return path;
  }

  function esc(v) {
    if (typeof window.escapeHtml === 'function') return window.escapeHtml(v);
    return String(v ?? '').replace(/[&<>"']/g, (c) => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;',
    }[c]));
  }

  const dom = {};

  function cacheDom() {
    dom.navCluster = document.getElementById('nav-tab-cluster');
    dom.navPairCount = document.getElementById('nav-cluster-pair-count');
    dom.view = document.getElementById('cluster-pair-view');

    dom.keyFingerprint = document.getElementById('cp-key-fingerprint');
    dom.statusBadge = document.getElementById('cp-status-badge');
    dom.primaryPairBtn = document.getElementById('cp-primary-pair-btn');
    dom.moreBtn = document.getElementById('cp-more-btn');
    dom.moreMenu = document.getElementById('cp-more-menu');
    dom.healthMenuBtn = document.getElementById('cp-health-menu-btn');
    dom.copyJoinCmdBtn = document.getElementById('cp-copy-join-cmd-btn');
    dom.localIps = document.getElementById('cp-local-ips');
    dom.peersFilterInput = document.getElementById('cp-peers-filter-input');
    dom.peersTableWrap = document.getElementById('cp-peers-table-wrap');
    dom.peersTable = document.getElementById('cp-peers-table');
    dom.peersTbody = document.getElementById('cp-peers-tbody');
    dom.peersEmpty = document.getElementById('cp-peers-empty');
    dom.transportBadge = document.getElementById('cp-transport-badge');
    dom.rotateBtn = document.getElementById('cp-rotate-btn');
    dom.refreshBtn = document.getElementById('cp-refresh-btn');
    dom.feedback = document.getElementById('cp-feedback');

    dom.hostStatusLabel = document.getElementById('cp-host-status-label');
    dom.hostIdle = document.getElementById('cp-host-idle');
    dom.hostActive = document.getElementById('cp-host-active');
    dom.startHostBtn = document.getElementById('cp-start-host-btn');
    dom.regenHostBtn = document.getElementById('cp-regen-host-btn');
    dom.stopHostBtn = document.getElementById('cp-stop-host-btn');
    dom.pinDisplay = document.getElementById('cp-pin-display');
    dom.countdown = document.getElementById('cp-countdown');
    dom.pairedCounter = document.getElementById('cp-paired-counter');
    dom.attemptsCounter = document.getElementById('cp-attempts-counter');
    dom.inviteReadonly = document.getElementById('cp-invite-readonly');
    dom.copyInviteBtn = document.getElementById('cp-copy-invite-btn');
    dom.inviteLanRow = document.getElementById('cp-invite-lan-row');
    dom.inviteLanText = document.getElementById('cp-invite-lan-text');
    dom.copyLanBtn = document.getElementById('cp-copy-lan-btn');

    dom.scanHostsBtn = document.getElementById('cp-scan-hosts-btn');
    dom.nearbyList = document.getElementById('cp-nearby-list');
    dom.joinInviteInput = document.getElementById('cp-join-invite-input');
    dom.joinHostInput = document.getElementById('cp-join-host-input');
    dom.joinPinInput = document.getElementById('cp-join-pin-input');
    dom.joinSubmitBtn = document.getElementById('cp-join-submit-btn');

    dom.peersCount = document.getElementById('cp-peers-count');
    dom.peersList = document.getElementById('cp-peers-list');

    dom.syncJobsPanel = document.getElementById('cp-sync-jobs-panel');
    dom.syncJobsList = document.getElementById('cp-sync-jobs-list');
    dom.checkModelsBtn = document.getElementById('cp-check-models-btn');
    dom.modelCheckSummary = document.getElementById('cp-model-check-summary');
    dom.modelMatrixList = document.getElementById('cp-model-matrix-list');
  }

  let feedbackTimer = null;
  function showFeedback(message, kind) {
    if (!dom.feedback) return;
    dom.feedback.textContent = message;
    dom.feedback.className = `mh-feedback ${kind || 'info'}`;
    dom.feedback.style.display = 'block';
    if (feedbackTimer) clearTimeout(feedbackTimer);
    if (kind !== 'error') {
      feedbackTimer = setTimeout(() => {
        if (dom.feedback) dom.feedback.style.display = 'none';
      }, 6500);
    }
  }

  function formatCountdown(secs) {
    const s = Math.max(0, Math.floor(secs || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')} remaining`;
  }

  async function copyText(text, btn, labelAfter) {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
    } catch (_) {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand('copy'); } catch (_) {}
      document.body.removeChild(ta);
    }
    if (btn) {
      if (!btn.dataset.origHtml) {
        btn.dataset.origHtml = btn.innerHTML;
      }
      btn.textContent = labelAfter || 'Copied!';
      if (btn._copyTimer) clearTimeout(btn._copyTimer);
      btn._copyTimer = setTimeout(() => {
        btn.innerHTML = btn.dataset.origHtml;
        if (window.lucide) lucide.createIcons();
      }, 1500);
    }
  }

  function parseInviteString(raw) {
    const trimmed = String(raw || '').trim();
    if (!trimmed) return null;
    const stripped = trimmed.replace(/^AERO-/i, '');
    const dashIdx = stripped.lastIndexOf('-');
    if (dashIdx <= 0) return null;
    const hostPart = stripped.slice(0, dashIdx).trim();
    const pinDigits = stripped.slice(dashIdx + 1).replace(/\D/g, '');
    if (!hostPart || pinDigits.length !== 6) return null;
    return {
      host: hostPart,
      pin: `${pinDigits.slice(0, 3)}-${pinDigits.slice(3)}`,
    };
  }

  function formatPinInput(val) {
    const digits = String(val || '').replace(/\D/g, '').slice(0, 6);
    if (digits.length > 3) return `${digits.slice(0, 3)}-${digits.slice(3)}`;
    return digits;
  }

  // ---------------------------------------------------------------------------
  // RENDERING
  // ---------------------------------------------------------------------------
  function renderStatus() {
    const st = state.status;
    if (!st) return;

    if (dom.keyFingerprint) {
      dom.keyFingerprint.textContent = st.cluster_fingerprint || 'UNSET';
    }
    if (dom.localIps) {
      const parts = [];
      if (st.wifi_ip && st.wifi_ip !== '127.0.0.1') parts.push(`Wi-Fi ${st.wifi_ip}`);
      if (st.tailscale_ip && st.tailscale_ip !== 'Not Connected' && st.tailscale_ip !== 'Local') {
        parts.push(`Tailscale ${st.tailscale_ip}`);
      }
      dom.localIps.textContent = parts.length > 0 ? parts.join(' · ') : 'Localhost only';
    }

    const sess = st.session;
    const isActive = !!(sess && sess.active);
    const scope = (sess && sess.transport_scope) || st.transport_scope || 'lan';
    const scopeLabel = scope === 'tailscale' ? 'Tailscale' : (scope === 'loopback' ? 'Loopback' : 'LAN');
    if (dom.transportBadge) {
      dom.transportBadge.textContent = `PAKE v${st.protocol_version || 2} · ${scopeLabel}${st.overlay_only ? ' (Overlay Only)' : ''}`;
    }

    if (dom.hostStatusLabel) {
      if (isActive) {
        dom.hostStatusLabel.textContent = `Listening on :${sess.port} (${scopeLabel})`;
      } else if (st.pin_exhausted) {
        dom.hostStatusLabel.textContent = 'Locked (5/5 failed)';
      } else {
        dom.hostStatusLabel.textContent = 'Idle';
      }
      dom.hostStatusLabel.className = isActive ? 'cp-status-text active' : 'cp-status-text';
    }
    if (dom.hostIdle) dom.hostIdle.style.display = isActive ? 'none' : 'flex';
    if (dom.hostActive) dom.hostActive.style.display = isActive ? 'flex' : 'none';

    if (isActive) {
      state.localExpiresIn = Number(sess.expires_in || 0);
      if (dom.pinDisplay) dom.pinDisplay.textContent = sess.pin_formatted || sess.pin || '--- ---';
      if (dom.countdown) dom.countdown.textContent = formatCountdown(state.localExpiresIn);
      if (dom.pairedCounter) {
        const cnt = Number(sess.paired_count || 0);
        dom.pairedCounter.textContent = `${cnt} ${cnt === 1 ? 'node' : 'nodes'} paired`;
      }
      if (dom.attemptsCounter) {
        dom.attemptsCounter.textContent = `${sess.failed_attempts || 0}/${sess.max_attempts || 5} failed`;
      }
      if (dom.inviteReadonly) dom.inviteReadonly.value = sess.invite_code || '';

      if (dom.inviteLanRow && dom.inviteLanText) {
        if (sess.invite_lan && sess.invite_lan !== sess.invite_code) {
          dom.inviteLanText.textContent = sess.invite_lan;
          dom.inviteLanRow.style.display = 'flex';
        } else {
          dom.inviteLanRow.style.display = 'none';
        }
      }
    }

    renderPairedPeers(Array.isArray(st.paired_peers) ? st.paired_peers : [], Array.isArray(st.local_models) ? st.local_models : []);
    updateClusterHeaderBadge(st);
    syncTimers(isActive);
  }

  function resolvePeerInfo(p) {
    const peerCheck = (state.modelReport && Array.isArray(state.modelReport.peers))
      ? state.modelReport.peers.find((pc) => pc.id === p.id || pc.worker_endpoint === p.worker_endpoint)
      : null;
    const activeJob = (state.syncJobs || []).find(
      (j) => (j.peer_id === p.id || j.peer_host === p.wifi_ip || j.peer_host === p.tailscale_ip) &&
             (j.status === 'syncing' || j.status === 'queued')
    );
    const synced = p.secret_synced !== false;
    let rawState = 'offline';
    let statusDetail = 'Status not polled yet — click Run health check';

    if (activeJob) {
      rawState = 'loading';
      statusDetail = `Syncing ${activeJob.filename || 'model'} (${Number(activeJob.percent || 0).toFixed(0)}%)`;
    } else if (peerCheck) {
      if (peerCheck.status === 'online') {
        rawState = synced ? 'ready' : 'failed';
        statusDetail = synced
          ? `Online on :${peerCheck.sync_port || 50054}${peerCheck.rtt_ms != null ? ` · ${peerCheck.rtt_ms} ms` : ''}`
          : 'Cluster key changed — re-pair worker';
      } else if (peerCheck.status === 'auth_mismatch' || peerCheck.status === 'integrity_error' || peerCheck.status === 'unsupported_sync_protocol') {
        rawState = 'failed';
        statusDetail = peerCheck.error || 'Authentication or protocol error';
      } else {
        rawState = 'offline';
        statusDetail = peerCheck.error || 'Worker is offline';
      }
    } else if (!synced) {
      rawState = 'failed';
      statusDetail = 'Cluster key changed — re-pair worker';
    }

    const vramTotalMb = Number((peerCheck && peerCheck.vram_total_mb) || p.vram_total_mb || 0);
    const vramFreeMb = Number((peerCheck && peerCheck.vram_free_mb) || p.vram_free_mb || 0);
    const vramUsedMb = vramTotalMb > 0 && vramFreeMb >= 0 ? Math.max(0, vramTotalMb - vramFreeMb) : 0;
    const rttMs = peerCheck && peerCheck.rtt_ms != null && Number.isFinite(Number(peerCheck.rtt_ms))
      ? Number(peerCheck.rtt_ms)
      : null;

    return {
      peerCheck,
      activeJob,
      synced,
      rawState,
      statusDetail,
      vramTotalMb,
      vramFreeMb,
      vramUsedMb,
      rttMs,
    };
  }

  function updateClusterHeaderBadge(st) {
    if (!window.AeroUI || !dom.statusBadge || !st) return;
    const peers = Array.isArray(st.paired_peers) ? st.paired_peers : [];
    const sess = st.session;
    const activeTransfer = (state.syncJobs || []).some((j) => j.status === 'syncing' || j.status === 'queued');
    if (state.checkingModels || activeTransfer || (sess && sess.active)) {
      window.AeroUI.patchStatusBadge(dom.statusBadge, 'loading', {
        tooltip: activeTransfer ? 'Model sync in progress' : (state.checkingModels ? 'Checking cluster peers…' : 'Pairing session active'),
      });
      return;
    }
    const checks = state.modelReport && Array.isArray(state.modelReport.peers) ? state.modelReport.peers : [];
    const hasFailed = checks.some((c) => c.status === 'auth_mismatch' || c.status === 'integrity_error' || c.status === 'unsupported_sync_protocol');
    const hasOnline = checks.some((c) => c.status === 'online');
    if (hasFailed) {
      window.AeroUI.patchStatusBadge(dom.statusBadge, 'failed', { tooltip: 'One or more peers failed key/integrity check' });
    } else if (hasOnline || peers.some((p) => p.secret_synced !== false)) {
      window.AeroUI.patchStatusBadge(dom.statusBadge, hasOnline ? 'ready' : 'offline', {
        tooltip: hasOnline ? `${checks.filter((c) => c.status === 'online').length} paired worker(s) online` : `${peers.length} paired peer(s) saved`,
      });
    } else {
      window.AeroUI.patchStatusBadge(dom.statusBadge, 'offline', { tooltip: 'No paired workers online yet' });
    }
  }

  function buildWorkerDrawerContent(p, info) {
    const peerModels = Array.isArray(p.models) ? p.models : [];
    const events = (info.peerCheck && Array.isArray(info.peerCheck.connection_events) && info.peerCheck.connection_events.length)
      ? info.peerCheck.connection_events
      : (Array.isArray(p.connection_events) ? p.connection_events : []);

    const vramStr = info.vramTotalMb > 0
      ? (info.vramUsedMb > 0
        ? `${(info.vramUsedMb / 1024).toFixed(1)} / ${(info.vramTotalMb / 1024).toFixed(1)} GB`
        : `${(info.vramTotalMb / 1024).toFixed(1)} GB total`)
      : 'Not reported';

    const eventsHtml = events.length > 0
      ? `<ul class="aero-event-list">${events.map((ev) => {
          const tsStr = ev.ts ? new Date(Number(ev.ts) * 1000).toLocaleTimeString([], { hour12: false }) : '--:--:--';
          return `<li class="aero-event-item"><span class="aero-event-time">${esc(tsStr)}</span><span>${esc(ev.detail || ev.kind || 'event')}</span></li>`;
        }).join('')}</ul>`
      : '<div class="aero-field-hint">No recent connection events recorded in this gateway session yet. Click Run health check to probe live heartbeat.</div>';

    const modelsHtml = peerModels.length > 0
      ? `<div class="aero-field-hint">${peerModels.slice(0, 8).map((m) => `<code>${esc(m)}</code>`).join(' · ')}</div>`
      : '<div class="aero-field-hint">No GGUF models reported yet.</div>';

    return `
      <div class="aero-drawer-section">
        <div class="aero-drawer-sec-title">Worker Hardware &amp; Endpoint</div>
        <div class="aero-kv-list">
          <span class="aero-kv-key">Endpoint</span><span class="aero-kv-val" style="font-family:monospace;">${esc(p.worker_endpoint || '—')}</span>
          <span class="aero-kv-key">GPU</span><span class="aero-kv-val">${esc(p.gpu || 'GPU / CPU')}</span>
          <span class="aero-kv-key">Live VRAM</span><span class="aero-kv-val">${esc(vramStr)}</span>
          <span class="aero-kv-key">Latency (RTT)</span><span class="aero-kv-val">${info.rttMs != null ? `${info.rttMs.toFixed(1)} ms` : '—'}</span>
          <span class="aero-kv-key">Cluster Key</span><span class="aero-kv-val" style="font-family:monospace;">${esc(p.cluster_fingerprint || 'UNSET')}</span>
          <span class="aero-kv-key">Disk Free</span><span class="aero-kv-val">${esc((info.peerCheck && info.peerCheck.disk_free_label) || p.disk_free_label || '—')}</span>
        </div>
      </div>
      <div class="aero-drawer-section">
        <div class="aero-drawer-sec-title">Assigned Layers &amp; Models</div>
        <div class="aero-kv-list" style="margin-bottom:6px;">
          <span class="aero-kv-key">Assigned Layers</span><span class="aero-kv-val">${esc(p.assigned_layers || 'Dynamic stage split on coordinator start')}</span>
        </div>
        ${modelsHtml}
      </div>
      <div class="aero-drawer-section">
        <div class="aero-drawer-sec-title">Recent Connection Events</div>
        ${eventsHtml}
      </div>
    `;
  }

  function openWorkerDetailsDrawer(p, triggerEl) {
    if (!window.AeroUI || !window.AeroUI.drawer || !p) return;
    const info = resolvePeerInfo(p);
    window.AeroUI.drawer.open({
      id: p.id,
      scope: 'worker',
      title: p.node_name || 'Cluster Node',
      subtitle: p.worker_endpoint || '',
      badgeHtml: window.AeroUI.renderStatusBadge(info.rawState, { tooltip: info.statusDetail }),
      sectionsHtml: buildWorkerDrawerContent(p, info),
      footerHtml: `<button type="button" class="mh-btn mh-btn-primary mh-btn-sm" data-worker-use>Use as Worker</button>`,
      triggerEl,
      onMount: (panel) => {
        const useBtn = panel.querySelector('[data-worker-use]');
        if (useBtn) {
          useBtn.onclick = () => {
            if (typeof window.openRoleModalWithPeer === 'function') {
              window.openRoleModalWithPeer(p.worker_endpoint || '');
            }
          };
        }
      },
    });
  }

  function renderPairedPeers(peers, localModels) {
    if (dom.peersCount) dom.peersCount.textContent = String(peers.length);
    if (dom.navPairCount) {
      if (peers.length > 0) {
        dom.navPairCount.textContent = `(${peers.length})`;
        dom.navPairCount.style.display = 'inline';
      } else {
        dom.navPairCount.style.display = 'none';
      }
    }
    if (!dom.peersTableWrap || !dom.peersTbody || !dom.peersEmpty || !window.AeroUI) return;

    if (peers.length === 0) {
      dom.peersTableWrap.hidden = true;
      dom.peersEmpty.hidden = false;
      dom.peersEmpty.innerHTML = '';
      dom.peersEmpty.appendChild(window.AeroUI.renderEmptyState({
        icon: 'link-2',
        title: 'No cluster workers paired yet',
        description: 'Pair another PC over Wi-Fi LAN or Tailscale to pool GPU VRAM and run multi-node layer inference.',
        primaryAction: {
          label: 'Pair a worker',
          onClick: () => {
            if (dom.startHostBtn && dom.hostIdle && dom.hostIdle.style.display !== 'none') {
              dom.startHostBtn.scrollIntoView({ behavior: 'smooth', block: 'center' });
              dom.startHostBtn.focus();
            }
          },
        },
      }));
      return;
    }

    const q = String(state.peerFilter || '').trim().toLowerCase();
    const filtered = q
      ? peers.filter((p) => `${p.node_name || ''} ${p.gpu || ''} ${p.worker_endpoint || ''}`.toLowerCase().includes(q))
      : peers;

    if (filtered.length === 0) {
      dom.peersTableWrap.hidden = true;
      dom.peersEmpty.hidden = false;
      dom.peersEmpty.innerHTML = '';
      dom.peersEmpty.appendChild(window.AeroUI.renderEmptyState({
        icon: 'search-x',
        title: 'No workers match your filter',
        description: `No paired workers matched "${state.peerFilter}".`,
        primaryAction: {
          label: 'Clear filters',
          onClick: () => {
            state.peerFilter = '';
            if (dom.peersFilterInput) {
              dom.peersFilterInput.value = '';
              dom.peersFilterInput.focus();
            }
            renderPairedPeers(peers, localModels);
          },
        },
      }));
      return;
    }

    dom.peersEmpty.hidden = true;
    dom.peersEmpty.innerHTML = '';
    dom.peersTableWrap.hidden = false;

    const enriched = filtered.map((p) => ({ p, info: resolvePeerInfo(p) }));
    const getters = {
      name: (item) => item.p.node_name || item.p.worker_endpoint || '',
      status: (item) => item.info.rawState,
      vram: (item) => item.info.vramTotalMb,
      latency: (item) => (item.info.rttMs != null ? item.info.rttMs : 999999),
    };
    const sorted = window.AeroUI.sortItems(enriched, state.peerSort, getters, (item) => item.p.id || item.p.worker_endpoint);

    const findSyncCandidate = (p) => {
      if (!state.modelReport || !Array.isArray(state.modelReport.models)) return null;
      for (const m of state.modelReport.models) {
        if (!m.local_present || !Array.isArray(m.nodes)) continue;
        const target = m.nodes.find((n) => (n.peer_id === p.id || n.host === (p.wifi_ip || '')) && (n.state === 'missing_on_peer' || n.state === 'mismatch'));
        if (target) return { model: m.name, target };
      }
      return null;
    };

    const createWorkerRow = () => {
      const tr = document.createElement('tr');
      tr.className = 'aero-row-clickable';
      tr.tabIndex = 0;
      tr.innerHTML = `
        <td class="aero-col-name">
          <div class="aero-cell-primary">
            <span class="aero-ellipsis" data-field="name" tabindex="0"></span>
            <span class="aero-subcell" data-field="sub"></span>
          </div>
        </td>
        <td class="aero-col-status"><span data-field="badge"></span></td>
        <td class="aero-col-vram aero-num"><span class="aero-metric-pill" data-field="vram"></span></td>
        <td class="aero-col-latency aero-num"><span class="aero-metric-pill" data-field="latency"></span></td>
        <td class="aero-col-actions"><div class="aero-table-actions" data-field="actions"></div></td>
      `;
      tr.addEventListener('click', (e) => {
        if (e.target.closest('button, a, input, [role="button"], .aero-tooltip-wrap')) return;
        openWorkerDetailsDrawer(tr._peerItem, tr);
      });
      tr.addEventListener('keydown', (e) => {
        if ((e.key === 'Enter' || e.key === ' ') && e.target === tr) {
          e.preventDefault();
          openWorkerDetailsDrawer(tr._peerItem, tr);
        }
      });
      return tr;
    };

    const patchWorkerRow = (tr, item) => {
      const { p, info } = item;
      tr._peerItem = p;
      const set = window.AeroUI.setTextIfChanged;
      const nameEl = tr.querySelector('[data-field="name"]');
      const titleText = p.node_name || 'Cluster Node';
      set(nameEl, titleText);
      if (nameEl && nameEl.getAttribute('data-tooltip') !== `${titleText} (${p.worker_endpoint || ''})`) {
        nameEl.setAttribute('data-tooltip', `${titleText} (${p.worker_endpoint || ''})`);
        nameEl.setAttribute('title', `${titleText} (${p.worker_endpoint || ''})`);
      }
      set(tr.querySelector('[data-field="sub"]'), `${p.gpu || 'GPU / CPU'} · ${p.worker_endpoint || ''}`);

      window.AeroUI.patchStatusBadge(tr.querySelector('[data-field="badge"]'), info.rawState, {
        tooltip: info.statusDetail,
      });

      const vramLabel = info.vramTotalMb > 0 ? `${(info.vramTotalMb / 1024).toFixed(1)} GB` : '—';
      set(tr.querySelector('[data-field="vram"]'), vramLabel);
      const latLabel = info.rttMs != null ? `${info.rttMs.toFixed(1)} ms` : '—';
      set(tr.querySelector('[data-field="latency"]'), latLabel);

      const actionsEl = tr.querySelector('[data-field="actions"]');
      if (actionsEl) {
        const canSync = (info.rawState === 'ready') && info.synced;
        const candidate = canSync ? findSyncCandidate(p) : null;
        const disabledReason = info.rawState === 'loading'
          ? 'Sync already in progress for this worker'
          : (!info.synced || info.rawState === 'failed'
            ? 'Cluster key mismatch — re-pair worker to sync models'
            : (info.rawState === 'offline' ? 'Worker is offline — reconnect to sync models' : ''));
        const isConfirm = state.confirmUnpairId === p.id;
        const sig = `${canSync}|${Boolean(candidate)}|${disabledReason}|${isConfirm}|${p.worker_endpoint}`;
        if (actionsEl.dataset.sig !== sig) {
          actionsEl.dataset.sig = sig;
          actionsEl.innerHTML = '';

          if (disabledReason) {
            const wrap = document.createElement('span');
            wrap.className = 'aero-tooltip-wrap';
            wrap.tabIndex = 0;
            wrap.setAttribute('data-tooltip', disabledReason);
            wrap.setAttribute('aria-label', `Sync disabled: ${disabledReason}`);
            const syncBtn = document.createElement('button');
            syncBtn.type = 'button';
            syncBtn.className = 'mh-btn mh-btn-ghost mh-btn-sm cp-sync-worker-btn';
            syncBtn.disabled = true;
            syncBtn.setAttribute('aria-disabled', 'true');
            syncBtn.textContent = 'Sync';
            wrap.appendChild(syncBtn);
            actionsEl.appendChild(wrap);
          } else {
            const syncBtn = document.createElement('button');
            syncBtn.type = 'button';
            syncBtn.className = 'mh-btn mh-btn-ghost mh-btn-sm cp-sync-worker-btn';
            syncBtn.dataset.focusId = 'sync';
            syncBtn.textContent = 'Sync';
            syncBtn.setAttribute('data-tooltip', candidate ? `Push ${candidate.model} to ${p.node_name}` : 'Verify GGUF sync matrix for this worker');
            syncBtn.onclick = async (e) => {
              e.stopPropagation();
              if (candidate) {
                await triggerPeerModelSync({
                  direction: 'push',
                  model: candidate.model,
                  peerId: candidate.target.peer_id,
                  peerHost: candidate.target.host,
                  syncPort: candidate.target.sync_port || 50054,
                  peerName: candidate.target.node_name,
                });
              } else {
                await runClusterModelCheck(false);
              }
            };
            actionsEl.appendChild(syncBtn);
          }

          const useBtn = document.createElement('button');
          useBtn.type = 'button';
          useBtn.className = 'mh-btn mh-btn-primary mh-btn-sm cp-use-worker-btn';
          useBtn.dataset.focusId = 'use';
          useBtn.setAttribute('data-endpoint', p.worker_endpoint || '');
          useBtn.textContent = 'Use';
          useBtn.setAttribute('data-tooltip', 'Use as active cluster worker');
          actionsEl.appendChild(useBtn);

          const unpairBtn = document.createElement('button');
          unpairBtn.type = 'button';
          unpairBtn.className = 'mh-btn mh-btn-danger-ghost mh-btn-sm cp-unpair-btn';
          unpairBtn.dataset.focusId = 'unpair';
          unpairBtn.setAttribute('data-peer-id', p.id || '');
          unpairBtn.setAttribute('data-peer-name', p.node_name || '');
          unpairBtn.textContent = isConfirm ? 'Confirm?' : 'Unpair';
          actionsEl.appendChild(unpairBtn);
        }
      }

      if (window.AeroUI.drawer.isOpenFor('worker', p.id)) {
        tr.classList.add('is-selected');
        tr.setAttribute('aria-selected', 'true');
        window.AeroUI.drawer.patch({
          badgeHtml: window.AeroUI.renderStatusBadge(info.rawState, { tooltip: info.statusDetail }),
          sectionsHtml: buildWorkerDrawerContent(p, info),
        });
      } else {
        tr.classList.remove('is-selected');
        tr.removeAttribute('aria-selected');
      }
    };

    window.AeroUI.bindSortableHeaders(
      dom.peersTable.querySelector('thead'),
      state.peerSort,
      () => renderPairedPeers(peers, localModels)
    );
    window.AeroUI.reconcileRows(
      dom.peersTbody,
      sorted,
      (item) => item.p.id || item.p.worker_endpoint,
      createWorkerRow,
      patchWorkerRow,
      { scrollContainer: dom.peersTableWrap }
    );
  }

  function formatEta(secs) {
    if (secs == null || !Number.isFinite(Number(secs))) return '';
    const s = Math.max(0, Math.floor(Number(secs)));
    if (s < 60) return `${s}s left`;
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${m}m ${String(r).padStart(2, '0')}s left`;
  }

  function renderSyncJobs() {
    if (!dom.syncJobsPanel || !dom.syncJobsList) return;
    const jobs = Array.isArray(state.syncJobs) ? state.syncJobs : [];
    const visible = jobs.filter((j) => j.status === 'queued' || j.status === 'syncing' || j.status === 'error' || (j.status === 'completed' && (Date.now() / 1000 - (j.finished_at || 0)) < 45));
    if (visible.length === 0) {
      dom.syncJobsPanel.style.display = 'none';
      dom.syncJobsList.innerHTML = '';
      return;
    }

    dom.syncJobsPanel.style.display = 'flex';
    dom.syncJobsList.innerHTML = visible.map((j) => {
      const dirLabel = j.direction === 'pull'
        ? `Pull from ${j.peer_name || j.peer_host}`
        : `Push to ${j.peer_name || j.peer_host}`;
      const rawPct = Number(j.percent);
      const pct = Number.isFinite(rawPct) ? Math.max(0, Math.min(100, rawPct)) : 0;
      const isDone = j.status === 'completed';
      const isErr = j.status === 'error' || j.status === 'cancelled';
      const fillClass = isDone ? 'is-done' : (isErr ? 'is-err' : '');
      const metaParts = [dirLabel];
      if (j.status === 'syncing') {
        metaParts.push(`${pct.toFixed(1)}%`);
        if (j.transferred_label && j.total_label) metaParts.push(`${j.transferred_label} / ${j.total_label}`);
        if (j.speed_mbps > 0) metaParts.push(`${j.speed_mbps} MB/s`);
        const eta = formatEta(j.eta_seconds);
        if (eta) metaParts.push(eta);
        if (j.resumed_from_bytes > 0) metaParts.push('Resumed');
      } else if (isDone) {
        metaParts.push(`Verified & Synced (${j.total_label || ''})`);
      } else if (j.status === 'queued') {
        metaParts.push('Connecting...');
      } else if (j.error_code === 'unsupported_sync_protocol') {
        metaParts.push('Peer is running incompatible v1 sync protocol — upgrade peer node');
      } else if (j.error_code === 'sync_integrity_failed') {
        metaParts.push(j.error || 'AEAD / SHA-256 verification failed — partial file discarded');
      } else if (j.error_code === 'sync_auth_failed') {
        metaParts.push('Cluster key authentication failed — rotate or re-pair nodes');
      } else {
        metaParts.push(j.error || j.status);
      }
      const canCancel = j.status === 'queued' || j.status === 'syncing';
      return `
        <div class="mh-dl-row">
          <div class="mh-dl-top">
            <div class="mh-dl-name">${esc(j.filename)}</div>
            <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
              <span class="mh-dl-meta">${esc(metaParts.join(' · '))}</span>
              ${canCancel ? `<button type="button" class="mh-btn mh-btn-danger-ghost mh-btn-sm cp-cancel-sync-btn" data-job-id="${esc(j.id)}">Cancel</button>` : ''}
            </div>
          </div>
          <div class="mh-progress-track">
            <div class="mh-progress-fill ${fillClass}" style="width:${pct}%"></div>
          </div>
        </div>
      `;
    }).join('');
  }

  function renderModelMatrix() {
    if (!dom.modelMatrixList) return;
    const report = state.modelReport;
    if (!report) {
      return;
    }

    const peers = Array.isArray(report.peers) ? report.peers : [];
    const models = Array.isArray(report.models) ? report.models : [];
    const onlinePeers = peers.filter((p) => p.status === 'online').length;
    const readyModels = models.filter((m) => m.overall_status === 'ready').length;

    if (dom.modelCheckSummary) {
      if (peers.length === 0) {
        dom.modelCheckSummary.textContent = `${report.local_count || 0} local GGUF model(s) indexed. Pair a second PC to enable automatic cross-node verification and LAN/Tailscale sync.`;
      } else {
        dom.modelCheckSummary.textContent = `${onlinePeers}/${peers.length} paired node(s) reachable on :50054 · ${readyModels}/${models.length} model(s) hash-verified across cluster.`;
      }
    }

    if (models.length === 0) {
      dom.modelMatrixList.innerHTML = `
        <div class="mh-empty-state">
          No <code>.gguf</code> models found locally or on paired peers. Download or add a model in the <strong>Models</strong> tab first.
        </div>
      `;
      return;
    }

    const statusBadge = (overall, readyCount, onlineCount) => {
      const rNum = Number.isFinite(Number(readyCount)) ? Number(readyCount) : 0;
      const oNum = Number.isFinite(Number(onlineCount)) ? Number(onlineCount) : 0;
      if (overall === 'ready') return `<span class="cp-status-tag is-ready">Verified Match (${rNum}/${oNum})</span>`;
      if (overall === 'needs_sync') return `<span class="cp-status-tag is-warn">Missing on Peer</span>`;
      if (overall === 'missing_locally') return `<span class="cp-status-tag is-info">Available on Peer</span>`;
      if (overall === 'mismatch') return `<span class="cp-status-tag is-err">GGUF Hash Mismatch</span>`;
      if (overall === 'peers_offline') return `<span class="cp-status-tag is-muted">Peers Offline</span>`;
      return `<span class="cp-status-tag is-muted">Local Only</span>`;
    };

    dom.modelMatrixList.innerHTML = models.map((m) => {
      const nodes = Array.isArray(m.nodes) ? m.nodes : [];
      const missingOrMismatchNodes = nodes.filter((n) => n.state === 'missing_on_peer' || n.state === 'mismatch');
      const pullSources = Array.isArray(m.pull_sources) ? m.pull_sources : [];

      let primaryActions = '';
      if (m.local_present && missingOrMismatchNodes.length > 1) {
        primaryActions += `
          <button type="button" class="mh-btn mh-btn-primary mh-btn-sm cp-push-all-btn" data-model="${esc(m.name)}">
            Push to All Missing (${missingOrMismatchNodes.length})
          </button>
        `;
      } else if (m.local_present && missingOrMismatchNodes.length === 1) {
        const target = missingOrMismatchNodes[0];
        const label = target.state === 'mismatch'
          ? `Overwrite & Sync to ${target.node_name}`
          : `Push to ${target.node_name}`;
        primaryActions += `
          <button type="button" class="mh-btn mh-btn-primary mh-btn-sm cp-sync-action-btn"
            data-direction="push" data-model="${esc(m.name)}"
            data-peer-id="${esc(target.peer_id)}" data-peer-host="${esc(target.host)}"
            data-sync-port="${esc(target.sync_port || 50054)}" data-peer-name="${esc(target.node_name)}">
            ${esc(label)}
          </button>
        `;
      } else if (!m.local_present && pullSources.length > 0) {
        const src = pullSources[0];
        primaryActions += `
          <button type="button" class="mh-btn mh-btn-primary mh-btn-sm cp-sync-action-btn"
            data-direction="pull" data-model="${esc(m.name)}"
            data-peer-id="${esc(src.peer_id)}" data-peer-host="${esc(src.host)}"
            data-sync-port="${esc(src.sync_port || 50054)}" data-peer-name="${esc(src.node_name)}">
            Pull from ${esc(src.node_name)}
          </button>
        `;
      }

      const localChip = `
        <div class="cp-node-chip ${m.local_present ? 'is-verified' : 'is-missing'}">
          <span class="cp-node-chip-name">This PC</span>
          <span class="cp-node-chip-state">${m.local_present ? 'Installed' : 'Missing'}</span>
        </div>
      `;

      const showInlineChipBtn = nodes.length > 1;
      const peerChips = nodes.map((n) => {
        let cls = '';
        let stLabel = n.state;
        let inlineBtn = '';
        if (n.state === 'verified') {
          cls = 'is-verified';
          stLabel = 'Hash Verified';
        } else if (n.state === 'missing_on_peer') {
          cls = 'is-missing';
          stLabel = 'Missing';
          if (showInlineChipBtn) {
            inlineBtn = `<button type="button" class="cp-node-chip-btn cp-sync-action-btn" data-direction="push" data-model="${esc(m.name)}" data-peer-id="${esc(n.peer_id)}" data-peer-host="${esc(n.host)}" data-sync-port="${esc(n.sync_port || 50054)}" data-peer-name="${esc(n.node_name)}">Push</button>`;
          }
        } else if (n.state === 'mismatch') {
          cls = 'is-mismatch';
          stLabel = `Hash Mismatch (${n.fingerprint_short || '?'})`;
          if (showInlineChipBtn) {
            inlineBtn = `<button type="button" class="cp-node-chip-btn cp-sync-action-btn" data-direction="push" data-model="${esc(m.name)}" data-peer-id="${esc(n.peer_id)}" data-peer-host="${esc(n.host)}" data-sync-port="${esc(n.sync_port || 50054)}" data-peer-name="${esc(n.node_name)}">Sync Over</button>`;
          }
        } else if (n.state === 'available_on_peer') {
          cls = 'is-available';
          stLabel = `Has Copy (${n.size_label || ''})`;
          if (showInlineChipBtn) {
            inlineBtn = `<button type="button" class="cp-node-chip-btn cp-sync-action-btn" data-direction="pull" data-model="${esc(m.name)}" data-peer-id="${esc(n.peer_id)}" data-peer-host="${esc(n.host)}" data-sync-port="${esc(n.sync_port || 50054)}" data-peer-name="${esc(n.node_name)}">Pull</button>`;
          }
        } else if (n.state === 'unsupported_sync_protocol') {
          cls = 'is-mismatch';
          stLabel = 'Protocol v1 Incompatible';
        } else if (n.state === 'integrity_error') {
          cls = 'is-mismatch';
          stLabel = 'Integrity Failed';
        } else if (n.state === 'auth_mismatch') {
          cls = 'is-mismatch';
          stLabel = 'Key Mismatch';
        } else {
          stLabel = 'Offline';
        }
        return `
          <div class="cp-node-chip ${cls}" title="${esc(n.detail || '')}">
            <span class="cp-node-chip-name">${esc(n.node_name)}</span>
            <span class="cp-node-chip-state">${esc(stLabel)}</span>
            ${inlineBtn}
          </div>
        `;
      }).join('');

      return `
        <div class="cp-model-row">
          <div class="cp-model-row-top">
            <div class="cp-model-row-info">
              <div class="cp-model-row-title-line">
                <span class="mh-row-title">${esc(m.name)}</span>
                ${statusBadge(m.overall_status, m.ready_peers, m.online_peers)}
              </div>
              <div class="mh-row-meta">
                <span>${esc(m.quant || 'GGUF')}</span>
                ${m.size_label ? `<span>&middot;</span><span>${esc(m.size_label)}</span>` : ''}
                ${m.fingerprint_short ? `<span>&middot;</span><span>Hash <code>${esc(m.fingerprint_short)}</code></span>` : ''}
              </div>
            </div>
            <div class="cp-model-row-actions">${primaryActions}</div>
          </div>
          <div class="cp-node-grid">
            ${localChip}
            ${peerChips}
          </div>
        </div>
      `;
    }).join('');
  }

  function renderNearbyHosts() {
    if (!dom.nearbyList) return;
    if (!state.nearbyHosts || state.nearbyHosts.length === 0) {
      dom.nearbyList.innerHTML = '<div class="cp-nearby-empty">No active pairing hosts found on Wi-Fi/Tailscale (:50053). Start a session on the host PC or paste an Invite Token below.</div>';
      return;
    }

    dom.nearbyList.innerHTML = state.nearbyHosts.map((h) => `
      <button type="button" class="cp-nearby-item" data-host="${esc(h.host)}:${esc(h.port || 50053)}">
        <div class="cp-nearby-item-main">
          <span class="cp-nearby-name">${esc(h.node_name || h.host)}</span>
          <span class="cp-nearby-meta">${esc(h.host)}:${esc(h.port || 50053)} &middot; ${esc(h.network || 'LAN')} &middot; ${esc(h.gpu || 'GPU')}</span>
        </div>
        <span class="cp-nearby-select">Select</span>
      </button>
    `).join('');
  }

  // ---------------------------------------------------------------------------
  // TIMERS & API CALLS
  // ---------------------------------------------------------------------------
  function syncTimers(sessionActive) {
    if (sessionActive) {
      if (!state.countdownTimer) {
        state.countdownTimer = setInterval(() => {
          if (state.localExpiresIn > 0) {
            state.localExpiresIn -= 1;
            if (dom.countdown) dom.countdown.textContent = formatCountdown(state.localExpiresIn);
          } else {
            refreshStatus();
          }
        }, 1000);
      }
      if (!state.pollTimer) {
        state.pollTimer = setInterval(() => {
          if (dom.view && dom.view.style.display !== 'none') {
            refreshStatus(true);
          }
        }, 2500);
      }
    } else {
      if (state.countdownTimer) {
        clearInterval(state.countdownTimer);
        state.countdownTimer = null;
      }
      if (state.pollTimer) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
      }
    }
  }

  async function refreshStatus(silent) {
    try {
      const resp = await fetch(getApiUrl('/api/cluster/pair/status'));
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const prevPairedCount = state.status && state.status.session ? Number(state.status.session.paired_count || 0) : 0;
      const data = await resp.json();
      state.status = data;
      renderStatus();
      if (data.session && Number(data.session.paired_count || 0) > prevPairedCount) {
        showFeedback('New cluster node paired and synced its secret!', 'success');
      }
    } catch (err) {
      if (!silent) showFeedback(`Could not load pairing status: ${err.message || err}`, 'error');
    }
  }

  async function startPairingSession() {
    try {
      if (dom.startHostBtn) dom.startHostBtn.disabled = true;
      const resp = await fetch(getApiUrl('/api/cluster/pair/start'), { method: 'POST' });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      state.status = data.pair_status || state.status;
      renderStatus();
      showFeedback('Pairing session live on TCP 50053 for 3 minutes (single-use SPAKE2 v2). Share the 6-digit code or invite token with your second PC.', 'success');
    } catch (err) {
      showFeedback(`Could not start pairing session: ${err.message || err}`, 'error');
    } finally {
      if (dom.startHostBtn) dom.startHostBtn.disabled = false;
    }
  }

  async function stopPairingSession() {
    try {
      const resp = await fetch(getApiUrl('/api/cluster/pair/stop'), { method: 'POST' });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      state.status = data.pair_status || state.status;
      renderStatus();
      showFeedback('Pairing session closed.', 'info');
    } catch (err) {
      showFeedback(`Could not stop pairing session: ${err.message || err}`, 'error');
    }
  }

  async function scanNearbyHosts() {
    if (dom.scanHostsBtn) dom.scanHostsBtn.disabled = true;
    if (dom.nearbyList) {
      dom.nearbyList.innerHTML = '<div class="cp-nearby-empty">Scanning Wi-Fi LAN &amp; Tailscale peers on :50053...</div>';
    }
    try {
      const resp = await fetch(getApiUrl('/api/cluster/pair/discover'));
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      state.nearbyHosts = Array.isArray(data.pairing_hosts) ? data.pairing_hosts : [];
      renderNearbyHosts();
    } catch (err) {
      if (dom.nearbyList) {
        dom.nearbyList.innerHTML = `<div class="cp-nearby-empty">Scan error: ${esc(err.message || err)}</div>`;
      }
    } finally {
      if (dom.scanHostsBtn) dom.scanHostsBtn.disabled = false;
    }
  }

  async function joinCluster() {
    if (state.joining) return;
    const inviteCode = dom.joinInviteInput ? dom.joinInviteInput.value.trim() : '';
    const host = dom.joinHostInput ? dom.joinHostInput.value.trim() : '';
    const pin = dom.joinPinInput ? dom.joinPinInput.value.trim() : '';

    if (!inviteCode && (!host || pin.replace(/\D/g, '').length !== 6)) {
      showFeedback('Paste an AERO-... invite token, or enter both the Host IP and the 6-digit pairing code.', 'error');
      return;
    }

    state.joining = true;
    if (dom.joinSubmitBtn) {
      dom.joinSubmitBtn.disabled = true;
      dom.joinSubmitBtn.textContent = 'Verifying & Syncing Secret...';
    }

    try {
      const resp = await fetch(getApiUrl('/api/cluster/pair/join'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ invite_code: inviteCode, host, pin }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);

      state.status = data.pair_status || state.status;
      if (dom.joinInviteInput) dom.joinInviteInput.value = '';
      if (dom.joinPinInput) dom.joinPinInput.value = '';
      renderStatus();
      showFeedback(
        `Paired with ${data.paired_with || host}! Cluster secret synced (${data.cluster_fingerprint || ''}) and saved to .env. If a worker/coordinator is already running, restart it from Node Role to apply.`,
        'success'
      );
    } catch (err) {
      const msg = String(err && err.message ? err.message : err);
      if (msg.includes('unsupported_pairing_protocol')) {
        showFeedback('Peer is running an older incompatible pairing protocol; update the peer node before pairing.', 'error');
      } else if (msg.includes('pin_exhausted')) {
        showFeedback('Too many invalid attempts — host locked out the pairing PIN. Start a new pairing session on the host PC.', 'error');
      } else {
        showFeedback(msg || 'Pairing failed.', 'error');
      }
    } finally {
      state.joining = false;
      if (dom.joinSubmitBtn) {
        dom.joinSubmitBtn.disabled = false;
        dom.joinSubmitBtn.innerHTML = '<i data-lucide="link-2" style="width: 15px; height: 15px;"></i><span>Pair &amp; Sync Cluster Secret</span>';
        if (window.lucide) lucide.createIcons();
      }
    }
  }

  async function rotateClusterKey() {
    if (!state.confirmRotate) {
      state.confirmRotate = true;
      if (dom.rotateBtn) dom.rotateBtn.textContent = 'Confirm Rotate Key?';
      setTimeout(() => {
        if (state.confirmRotate) {
          state.confirmRotate = false;
          if (dom.rotateBtn) {
            dom.rotateBtn.innerHTML = '<i data-lucide="key-round" style="width: 14px; height: 14px;"></i><span>Rotate Cluster Key</span>';
            if (window.lucide) lucide.createIcons();
          }
        }
      }, 4500);
      return;
    }

    state.confirmRotate = false;
    if (dom.rotateBtn) {
      dom.rotateBtn.disabled = true;
      dom.rotateBtn.textContent = 'Rotating Key & Revoking Sessions...';
    }
    showFeedback('Rotating cluster key and revoking active sessions across managed workers...', 'info');
    try {
      const resp = await fetch(getApiUrl('/api/cluster/pair/rotate'), { method: 'POST' });
      const data = await resp.json().catch(() => ({}));
      const managed = Array.isArray(data.managed_workers) ? data.managed_workers : [];
      const unmanaged = Array.isArray(data.unmanaged_peers_requiring_rejoin)
        ? data.unmanaged_peers_requiring_rejoin
        : [];
      const revokedCount = managed.reduce((acc, w) => acc + (Number(w.revoked_sessions) || 0), 0);

      if (!resp.ok || data.status === 'failed') {
        const failedIds = managed
          .filter((w) => !w.verified)
          .map((w) => w.worker_id || w.role || 'managed-worker');
        const reason = failedIds.length > 0
          ? `Managed worker revocation failed for: ${failedIds.join(', ')}. Restart those nodes manually to apply the new key.`
          : (data.detail || `HTTP ${resp.status}`);
        throw new Error(reason);
      }

      state.status = data.pair_status || state.status;
      renderStatus();

      const fp = data.cluster_fingerprint || '';
      if (data.status === 'partial_manual_action_required' || unmanaged.length > 0) {
        showFeedback(
          `Rotated managed workers to ${fp} (revoked ${revokedCount} active local session(s)). ` +
          `External/remote nodes (${unmanaged.join(', ')}) run outside this supervisor and must be rotated or re-paired individually to fully revoke peer access.`,
          'info'
        );
      } else {
        showFeedback(
          `Rotated managed worker credentials to ${fp} and revoked ${revokedCount} active session(s).`,
          'success'
        );
      }
    } catch (err) {
      showFeedback(`Key rotation incomplete: ${err.message || err}`, 'error');
    } finally {
      if (dom.rotateBtn) {
        dom.rotateBtn.disabled = false;
        dom.rotateBtn.innerHTML = '<i data-lucide="key-round" style="width: 14px; height: 14px;"></i><span>Rotate Cluster Key</span>';
        if (window.lucide) lucide.createIcons();
      }
    }
  }

  async function unpairPeer(peerId, peerName) {
    if (state.confirmUnpairId !== peerId) {
      state.confirmUnpairId = peerId;
      renderStatus();
      setTimeout(() => {
        if (state.confirmUnpairId === peerId) {
          state.confirmUnpairId = null;
          renderStatus();
        }
      }, 4500);
      return;
    }
    state.confirmUnpairId = null;
    try {
      const resp = await fetch(getApiUrl('/api/cluster/pair/remove'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: peerId }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      state.status = data.pair_status || state.status;
      renderStatus();
      showFeedback(`Removed ${peerName || 'peer'} from paired cluster list. Rotate Cluster Key if you want to revoke its access.`, 'info');
    } catch (err) {
      showFeedback(`Unpair failed: ${err.message || err}`, 'error');
    }
  }

  // ---------------------------------------------------------------------------
  // MULTI-NODE MODEL CHECK & PEER MODEL SYNC
  // ---------------------------------------------------------------------------
  async function runClusterModelCheck(silent) {
    if (state.checkingModels) return null;
    state.checkingModels = true;
    updateClusterHeaderBadge(state.status);
    if (dom.checkModelsBtn) {
      dom.checkModelsBtn.disabled = true;
      dom.checkModelsBtn.textContent = 'Checking Nodes...';
    }
    try {
      const resp = await fetch(getApiUrl('/api/cluster/models/check'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      state.modelReport = data;
      renderModelMatrix();
      if (state.status) {
        renderPairedPeers(
          Array.isArray(state.status.paired_peers) ? state.status.paired_peers : [],
          Array.isArray(state.status.local_models) ? state.status.local_models : []
        );
      }
      return data;
    } catch (err) {
      if (!silent) showFeedback(`Multi-node model check failed: ${err.message || err}`, 'error');
      return null;
    } finally {
      state.checkingModels = false;
      updateClusterHeaderBadge(state.status);
      if (dom.checkModelsBtn) {
        dom.checkModelsBtn.disabled = false;
        dom.checkModelsBtn.innerHTML = '<i data-lucide="shield-check" style="width: 14px; height: 14px;"></i><span>Check All Nodes</span>';
        if (window.lucide) lucide.createIcons();
      }
    }
  }

  async function refreshSyncJobs() {
    try {
      const prevActive = state.syncJobs.some((j) => j.status === 'queued' || j.status === 'syncing');
      const resp = await fetch(getApiUrl('/api/cluster/models/sync/jobs'));
      if (!resp.ok) return;
      const data = await resp.json();
      state.syncJobs = Array.isArray(data.jobs) ? data.jobs : [];
      renderSyncJobs();

      const nowActive = state.syncJobs.some((j) => j.status === 'queued' || j.status === 'syncing');
      if (nowActive && !state.syncPollTimer) {
        state.syncPollTimer = setInterval(() => { refreshSyncJobs(); }, 1100);
      } else if (!nowActive && state.syncPollTimer) {
        clearInterval(state.syncPollTimer);
        state.syncPollTimer = null;
      }

      if (prevActive && !nowActive) {
        await runClusterModelCheck(true);
        await refreshStatus(true);
        if (typeof window.fetchModels === 'function') window.fetchModels();
        if (typeof window.refreshModelHub === 'function') window.refreshModelHub();
      }
    } catch (_) {}
  }

  async function triggerPeerModelSync(opts) {
    try {
      const resp = await fetch(getApiUrl('/api/cluster/models/sync'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          direction: opts.direction,
          model: opts.model,
          peer_id: opts.peerId || '',
          peer_host: opts.peerHost || '',
          sync_port: Number(opts.syncPort || 50054),
          peer_name: opts.peerName || '',
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      const verb = opts.direction === 'pull' ? 'Pulling' : 'Pushing';
      showFeedback(`${verb} ${opts.model} (${opts.peerName || opts.peerHost}) over encrypted LAN/Tailscale sync...`, 'info');
      await refreshSyncJobs();
    } catch (err) {
      showFeedback(`Model sync could not start: ${err.message || err}`, 'error');
    }
  }

  async function cancelPeerSyncJob(jobId) {
    try {
      const resp = await fetch(getApiUrl('/api/cluster/models/sync/cancel'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id: jobId }),
      });
      if (resp.ok) {
        showFeedback('Peer model transfer cancelled and staging file cleaned up.', 'info');
        await refreshSyncJobs();
      }
    } catch (_) {}
  }

  // ---------------------------------------------------------------------------
  // EVENT BINDINGS
  // ---------------------------------------------------------------------------
  function bindEvents() {
    if (dom.navCluster) {
      dom.navCluster.addEventListener('click', () => {
        if (typeof window.openClusterPairing === 'function') {
          window.openClusterPairing();
        }
      });
    }
    if (dom.refreshBtn) dom.refreshBtn.addEventListener('click', () => refreshStatus());
    if (dom.rotateBtn) dom.rotateBtn.addEventListener('click', rotateClusterKey);
    if (window.AeroUI && dom.moreBtn && dom.moreMenu) {
      window.AeroUI.initActionMenu(dom.moreBtn, dom.moreMenu);
    }
    if (dom.primaryPairBtn) {
      dom.primaryPairBtn.addEventListener('click', () => {
        if (dom.hostIdle && dom.hostIdle.style.display !== 'none') {
          startPairingSession();
        } else if (dom.joinInviteInput) {
          dom.joinInviteInput.focus();
        }
      });
    }
    if (dom.healthMenuBtn) dom.healthMenuBtn.addEventListener('click', () => runClusterModelCheck(false));
    if (dom.copyJoinCmdBtn) {
      dom.copyJoinCmdBtn.addEventListener('click', () => {
        const st = state.status || {};
        const cmd = (st.session && st.session.invite_code)
          ? st.session.invite_code
          : `aeromesh worker --port 50052`;
        copyText(cmd, null, 'Copied');
        showFeedback(`Copied join command: ${cmd}`, 'info');
      });
    }
    if (dom.peersFilterInput) {
      dom.peersFilterInput.addEventListener('input', (e) => {
        state.peerFilter = e.target.value || '';
        const st = state.status || {};
        renderPairedPeers(
          Array.isArray(st.paired_peers) ? st.paired_peers : [],
          Array.isArray(st.local_models) ? st.local_models : []
        );
      });
    }
    if (dom.startHostBtn) dom.startHostBtn.addEventListener('click', startPairingSession);
    if (dom.regenHostBtn) dom.regenHostBtn.addEventListener('click', startPairingSession);
    if (dom.stopHostBtn) dom.stopHostBtn.addEventListener('click', stopPairingSession);

    if (dom.copyInviteBtn) {
      dom.copyInviteBtn.addEventListener('click', () => {
        copyText(dom.inviteReadonly ? dom.inviteReadonly.value : '', dom.copyInviteBtn, 'Copied!');
      });
    }
    if (dom.copyLanBtn) {
      dom.copyLanBtn.addEventListener('click', () => {
        copyText(dom.inviteLanText ? dom.inviteLanText.textContent : '', dom.copyLanBtn, 'Copied!');
      });
    }

    if (dom.scanHostsBtn) dom.scanHostsBtn.addEventListener('click', scanNearbyHosts);

    if (dom.joinInviteInput) {
      dom.joinInviteInput.addEventListener('input', () => {
        const parsed = parseInviteString(dom.joinInviteInput.value);
        if (parsed) {
          if (dom.joinHostInput) dom.joinHostInput.value = parsed.host;
          if (dom.joinPinInput) dom.joinPinInput.value = parsed.pin;
        }
      });
      dom.joinInviteInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') joinCluster();
      });
    }

    if (dom.joinHostInput) {
      dom.joinHostInput.addEventListener('input', () => {
        const parsed = parseInviteString(dom.joinHostInput.value);
        if (parsed) {
          if (dom.joinInviteInput) dom.joinInviteInput.value = dom.joinHostInput.value.trim();
          dom.joinHostInput.value = parsed.host;
          if (dom.joinPinInput) dom.joinPinInput.value = parsed.pin;
        }
      });
    }

    if (dom.joinPinInput) {
      dom.joinPinInput.addEventListener('input', () => {
        dom.joinPinInput.value = formatPinInput(dom.joinPinInput.value);
      });
      dom.joinPinInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') joinCluster();
      });
    }

    if (dom.joinSubmitBtn) dom.joinSubmitBtn.addEventListener('click', joinCluster);

    if (dom.nearbyList) {
      dom.nearbyList.addEventListener('click', (e) => {
        const btn = e.target.closest('.cp-nearby-item');
        if (!btn) return;
        const host = btn.getAttribute('data-host') || '';
        if (dom.joinHostInput) dom.joinHostInput.value = host;
        if (dom.joinInviteInput) dom.joinInviteInput.value = '';
        if (dom.joinPinInput) dom.joinPinInput.focus();
      });
    }

    if (dom.peersList) {
      dom.peersList.addEventListener('click', (e) => {
        const useBtn = e.target.closest('.cp-use-worker-btn');
        if (useBtn) {
          const ep = useBtn.getAttribute('data-endpoint') || '';
          if (typeof window.openRoleModalWithPeer === 'function') {
            window.openRoleModalWithPeer(ep);
          } else {
            showFeedback(`Copy worker endpoint ${ep} into Node Role -> Worker Peers.`, 'info');
          }
          return;
        }
        const unpairBtn = e.target.closest('.cp-unpair-btn');
        if (unpairBtn) {
          unpairPeer(unpairBtn.getAttribute('data-peer-id'), unpairBtn.getAttribute('data-peer-name'));
        }
      });
    }
    if (dom.checkModelsBtn) {
      dom.checkModelsBtn.addEventListener('click', () => runClusterModelCheck(false));
    }

    if (dom.syncJobsList) {
      dom.syncJobsList.addEventListener('click', (e) => {
        const cancelBtn = e.target.closest('.cp-cancel-sync-btn');
        if (cancelBtn) {
          cancelPeerSyncJob(cancelBtn.getAttribute('data-job-id'));
        }
      });
    }

    if (dom.modelMatrixList) {
      dom.modelMatrixList.addEventListener('click', async (e) => {
        const pushAllBtn = e.target.closest('.cp-push-all-btn');
        if (pushAllBtn) {
          const modelName = pushAllBtn.getAttribute('data-model') || '';
          const row = (state.modelReport && Array.isArray(state.modelReport.models))
            ? state.modelReport.models.find((m) => m.name === modelName)
            : null;
          if (!row) return;
          const targets = (row.nodes || []).filter((n) => n.state === 'missing_on_peer' || n.state === 'mismatch');
          for (const t of targets) {
            await triggerPeerModelSync({
              direction: 'push',
              model: modelName,
              peerId: t.peer_id,
              peerHost: t.host,
              syncPort: t.sync_port || 50054,
              peerName: t.node_name,
            });
          }
          return;
        }

        const actBtn = e.target.closest('.cp-sync-action-btn');
        if (actBtn) {
          await triggerPeerModelSync({
            direction: actBtn.getAttribute('data-direction') || 'push',
            model: actBtn.getAttribute('data-model') || '',
            peerId: actBtn.getAttribute('data-peer-id') || '',
            peerHost: actBtn.getAttribute('data-peer-host') || '',
            syncPort: actBtn.getAttribute('data-sync-port') || 50054,
            peerName: actBtn.getAttribute('data-peer-name') || '',
          });
        }
      });
    }
  }

  window.refreshClusterPairing = async function () {
    await refreshStatus();
    await refreshSyncJobs();
    await runClusterModelCheck(true);
  };

  function boot() {
    cacheDom();
    bindEvents();
    refreshStatus(true);
    refreshSyncJobs();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
