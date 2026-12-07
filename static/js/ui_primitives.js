/**
 * AeroUI Shared Primitives
 *
 * Single source of truth for:
 *  - Canonical status badges (Ready / Loading / Offline / Failed)
 *  - Keyboard & hover tooltips (including disabled/aria-disabled controls)
 *  - Accessible overflow action menus
 *  - Sortable tables + keyed in-place row reconciler (zero polling jitter)
 *  - Reusable empty states
 *  - Slide-in / docked Details Drawer controller
 */
(function (global) {
  'use strict';

  function esc(v) {
    if (typeof global.escapeHtml === 'function') return global.escapeHtml(v);
    return String(v ?? '').replace(/[&<>"']/g, (c) => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;',
    }[c]));
  }

  function refreshIcons(root) {
    if (!global.lucide || typeof global.lucide.createIcons !== 'function') return;
    if (root) {
      try {
        global.lucide.createIcons({ root });
        return;
      } catch (_) {}
    }
    global.lucide.createIcons();
  }

  // -------------------------------------------------------------------------
  // 1. Canonical Status Badges
  // -------------------------------------------------------------------------
  const STATUS_CONFIG = {
    ready: {
      state: 'ready',
      label: 'Ready',
      icon: 'check-circle-2',
      token: '--status-ready',
      spin: false,
    },
    loading: {
      state: 'loading',
      label: 'Loading',
      icon: 'loader-2',
      token: '--status-loading',
      spin: true,
    },
    offline: {
      state: 'offline',
      label: 'Offline',
      icon: 'wifi-off',
      token: '--status-offline',
      spin: false,
    },
    failed: {
      state: 'failed',
      label: 'Failed',
      icon: 'alert-triangle',
      token: '--status-failed',
      spin: false,
    },
  };

  const STATUS_ALIASES = {
    ready: 'ready',
    online: 'ready',
    online_idle: 'ready',
    connected: 'ready',
    synced: 'ready',
    verified: 'ready',
    ok: 'ready',
    active: 'ready',
    running: 'ready',
    local: 'ready',
    healthy: 'ready',
    completed: 'ready',
    available_on_peer: 'ready',

    loading: 'loading',
    online_generating: 'loading',
    generating: 'loading',
    starting: 'loading',
    pulling: 'loading',
    syncing: 'loading',
    downloading: 'loading',
    uploading: 'loading',
    queued: 'loading',
    checking: 'loading',
    connecting: 'loading',

    offline: 'offline',
    disconnected: 'offline',
    worker_unreachable: 'offline',
    not_running: 'offline',
    peers_offline: 'offline',
    idle: 'offline',
    stopped: 'offline',
    unavailable: 'offline',
    missing_locally: 'offline',
    needs_sync: 'offline',
    local_only: 'offline',
    cancelled: 'offline',

    failed: 'failed',
    error: 'failed',
    auth_mismatch: 'failed',
    mismatch: 'failed',
    integrity_error: 'failed',
    unsupported_sync_protocol: 'failed',
    pin_exhausted: 'failed',
    oob: 'failed',
    oom: 'failed',
  };

  function normalizeStatus(rawState) {
    const key = String(rawState || 'offline')
      .trim()
      .toLowerCase()
      .replace(/[\s-]+/g, '_');
    const canonical = STATUS_ALIASES[key] || 'offline';
    return STATUS_CONFIG[canonical];
  }

  function renderStatusBadge(rawState, opts = {}) {
    const cfg = normalizeStatus(rawState);
    const idAttr = opts.id ? ` id="${esc(opts.id)}"` : '';
    const extraClass = opts.className ? ` ${esc(opts.className)}` : '';
    const tooltip = opts.tooltip ? ` data-tooltip="${esc(opts.tooltip)}" aria-label="${esc(opts.tooltip)}"` : '';
    return (
      `<span${idAttr} class="aero-badge is-${cfg.state}${extraClass}" data-status="${cfg.state}"${tooltip}>` +
      `<i data-lucide="${cfg.icon}" class="aero-badge-icon" aria-hidden="true"></i>` +
      `<span class="aero-badge-label">${esc(cfg.label)}</span>` +
      `</span>`
    );
  }

  function patchStatusBadge(el, rawState, opts = {}) {
    if (!el) return null;
    const cfg = normalizeStatus(rawState);
    const prevState = el.getAttribute('data-status');

    if (opts.tooltip) {
      if (el.getAttribute('data-tooltip') !== opts.tooltip) {
        el.setAttribute('data-tooltip', opts.tooltip);
        el.setAttribute('aria-label', opts.tooltip);
      }
    } else if (el.hasAttribute('data-tooltip') && opts.clearTooltip) {
      el.removeAttribute('data-tooltip');
      el.removeAttribute('aria-label');
    }

    if (prevState === cfg.state && el.querySelector('.aero-badge-label')) {
      return cfg;
    }

    el.setAttribute('data-status', cfg.state);
    el.classList.add('aero-badge');
    el.classList.remove('is-ready', 'is-loading', 'is-offline', 'is-failed');
    el.classList.add(`is-${cfg.state}`);
    el.innerHTML =
      `<i data-lucide="${cfg.icon}" class="aero-badge-icon" aria-hidden="true"></i>` +
      `<span class="aero-badge-label">${esc(cfg.label)}</span>`;
    refreshIcons(el);
    return cfg;
  }

  // -------------------------------------------------------------------------
  // 2. Viewport-Safe Tooltips (Hover + Keyboard Focus + Disabled Controls)
  // -------------------------------------------------------------------------
  let tooltipEl = null;
  let tooltipTarget = null;
  let tooltipsInitialized = false;

  function ensureTooltipEl() {
    if (tooltipEl) return tooltipEl;
    tooltipEl = document.getElementById('aero-tooltip');
    if (!tooltipEl) {
      tooltipEl = document.createElement('div');
      tooltipEl.id = 'aero-tooltip';
      tooltipEl.className = 'aero-tooltip';
      tooltipEl.setAttribute('role', 'tooltip');
      tooltipEl.setAttribute('aria-hidden', 'true');
      document.body.appendChild(tooltipEl);
    }
    return tooltipEl;
  }

  function positionTooltip(target) {
    if (!target || !tooltipEl) return;
    const rect = target.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) {
      hideTooltip();
      return;
    }
    tooltipEl.style.left = '-9999px';
    tooltipEl.style.top = '-9999px';
    tooltipEl.classList.add('is-visible');
    tooltipEl.setAttribute('aria-hidden', 'false');

    const tipRect = tooltipEl.getBoundingClientRect();
    const margin = 8;
    let top = rect.top - tipRect.height - margin;
    if (top < margin) {
      top = rect.bottom + margin;
    }
    if (top + tipRect.height > window.innerHeight - margin) {
      top = Math.max(margin, window.innerHeight - tipRect.height - margin);
    }

    let left = rect.left + rect.width / 2 - tipRect.width / 2;
    left = Math.max(margin, Math.min(window.innerWidth - tipRect.width - margin, left));

    tooltipEl.style.left = `${Math.round(left)}px`;
    tooltipEl.style.top = `${Math.round(top)}px`;
  }

  function showTooltip(target) {
    if (!target) return;
    const text = target.getAttribute('data-tooltip');
    if (!text) return;
    const tip = ensureTooltipEl();
    tooltipTarget = target;
    tip.textContent = text;
    if (!target.getAttribute('aria-describedby')) {
      target.setAttribute('aria-describedby', 'aero-tooltip');
      target.dataset.aeroTempDescribed = '1';
    }
    positionTooltip(target);
  }

  function hideTooltip(forTarget) {
    if (forTarget && tooltipTarget && forTarget !== tooltipTarget) return;
    if (tooltipTarget && tooltipTarget.dataset.aeroTempDescribed === '1') {
      tooltipTarget.removeAttribute('aria-describedby');
      delete tooltipTarget.dataset.aeroTempDescribed;
    }
    tooltipTarget = null;
    if (tooltipEl) {
      tooltipEl.classList.remove('is-visible');
      tooltipEl.setAttribute('aria-hidden', 'true');
    }
  }

  function findTooltipHost(node) {
    if (!node || typeof node.closest !== 'function') return null;
    return node.closest('[data-tooltip]');
  }

  function initTooltips() {
    if (tooltipsInitialized) return;
    tooltipsInitialized = true;
    ensureTooltipEl();

    document.addEventListener('mouseover', (e) => {
      const host = findTooltipHost(e.target);
      if (!host) {
        hideTooltip();
        return;
      }
      if (host !== tooltipTarget) showTooltip(host);
    });

    document.addEventListener('mouseout', (e) => {
      const host = findTooltipHost(e.target);
      if (!host) return;
      const related = e.relatedTarget;
      if (related && host.contains(related)) return;
      hideTooltip(host);
    });

    document.addEventListener('focusin', (e) => {
      const host = findTooltipHost(e.target);
      if (host) showTooltip(host);
    });

    document.addEventListener('focusout', (e) => {
      const host = findTooltipHost(e.target);
      if (host) hideTooltip(host);
    });

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') hideTooltip();
    });

    window.addEventListener('scroll', () => hideTooltip(), true);
    window.addEventListener('resize', () => hideTooltip());
  }

  // -------------------------------------------------------------------------
  // 3. Overflow Action Menus
  // -------------------------------------------------------------------------
  const openMenus = new Set();

  function closeAllMenus(exceptMenu) {
    openMenus.forEach((entry) => {
      if (exceptMenu && entry.menuEl === exceptMenu) return;
      entry.close(false);
    });
  }

  function initActionMenu(triggerEl, menuEl, opts = {}) {
    if (!triggerEl || !menuEl) return null;
    if (triggerEl._aeroMenuCtrl) return triggerEl._aeroMenuCtrl;

    triggerEl.setAttribute('aria-haspopup', 'menu');
    triggerEl.setAttribute('aria-expanded', 'false');
    menuEl.setAttribute('role', 'menu');
    menuEl.hidden = true;

    const getItems = () =>
      Array.from(menuEl.querySelectorAll('[role="menuitem"]')).filter(
        (el) => !el.hidden && el.style.display !== 'none'
      );

    function open(focusFirst) {
      closeAllMenus(menuEl);
      if (typeof opts.onBeforeOpen === 'function') {
        opts.onBeforeOpen(menuEl);
      }
      menuEl.hidden = false;
      menuEl.classList.add('is-open');
      triggerEl.setAttribute('aria-expanded', 'true');
      refreshIcons(menuEl);
      if (focusFirst) {
        const items = getItems();
        const enabled = items.find((i) => !i.disabled && i.getAttribute('aria-disabled') !== 'true');
        if (enabled) enabled.focus();
      }
    }

    function close(returnFocus) {
      if (menuEl.hidden && !menuEl.classList.contains('is-open')) return;
      menuEl.classList.remove('is-open');
      menuEl.hidden = true;
      triggerEl.setAttribute('aria-expanded', 'false');
      if (returnFocus) triggerEl.focus();
    }

    const entry = { triggerEl, menuEl, open, close };
    openMenus.add(entry);

    triggerEl.addEventListener('click', (e) => {
      e.stopPropagation();
      const isOpen = !menuEl.hidden && menuEl.classList.contains('is-open');
      if (isOpen) close(false);
      else open(false);
    });

    triggerEl.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowDown' || e.key === 'Enter' || e.key === ' ') {
        if (menuEl.hidden) {
          e.preventDefault();
          open(true);
        }
      }
    });

    menuEl.addEventListener('keydown', (e) => {
      const items = getItems();
      if (items.length === 0) return;
      const idx = items.indexOf(document.activeElement);
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        items[(idx + 1 + items.length) % items.length].focus();
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        items[(idx - 1 + items.length) % items.length].focus();
      } else if (e.key === 'Home') {
        e.preventDefault();
        items[0].focus();
      } else if (e.key === 'End') {
        e.preventDefault();
        items[items.length - 1].focus();
      } else if (e.key === 'Escape') {
        e.preventDefault();
        close(true);
      } else if (e.key === 'Tab') {
        close(false);
      }
    });

    menuEl.addEventListener('click', (e) => {
      const item = e.target.closest('[role="menuitem"]');
      if (!item) return;
      if (item.getAttribute('aria-disabled') === 'true' || item.disabled) {
        e.preventDefault();
        return;
      }
      if (item.getAttribute('data-keep-open') !== 'true') {
        close(false);
      }
    });

    triggerEl._aeroMenuCtrl = entry;
    return entry;
  }

  document.addEventListener('click', (e) => {
    openMenus.forEach((entry) => {
      if (!entry.menuEl.hidden && !entry.menuEl.contains(e.target) && !entry.triggerEl.contains(e.target)) {
        entry.close(false);
      }
    });
  });

  // -------------------------------------------------------------------------
  // 4. Empty State Renderer
  // -------------------------------------------------------------------------
  function renderEmptyState(opts = {}) {
    const box = document.createElement('div');
    box.className = `aero-empty-state${opts.className ? ` ${opts.className}` : ''}`;

    const iconWrap = document.createElement('div');
    iconWrap.className = 'aero-empty-icon';
    iconWrap.innerHTML = `<i data-lucide="${esc(opts.icon || 'inbox')}" aria-hidden="true"></i>`;
    box.appendChild(iconWrap);

    const title = document.createElement('div');
    title.className = 'aero-empty-title';
    title.textContent = opts.title || 'Nothing to show yet';
    box.appendChild(title);

    if (opts.description) {
      const desc = document.createElement('p');
      desc.className = 'aero-empty-desc';
      desc.textContent = opts.description;
      box.appendChild(desc);
    }

    if (opts.primaryAction || opts.secondaryAction) {
      const actions = document.createElement('div');
      actions.className = 'aero-empty-actions';

      if (opts.primaryAction && opts.primaryAction.label) {
        const primaryBtn = document.createElement('button');
        primaryBtn.type = 'button';
        primaryBtn.className = 'mh-btn mh-btn-primary mh-btn-sm';
        primaryBtn.textContent = opts.primaryAction.label;
        if (typeof opts.primaryAction.onClick === 'function') {
          primaryBtn.addEventListener('click', opts.primaryAction.onClick);
        }
        actions.appendChild(primaryBtn);
      }

      if (opts.secondaryAction && opts.secondaryAction.label) {
        const secBtn = document.createElement('button');
        secBtn.type = 'button';
        secBtn.className = 'mh-btn mh-btn-ghost mh-btn-sm';
        secBtn.textContent = opts.secondaryAction.label;
        if (typeof opts.secondaryAction.onClick === 'function') {
          secBtn.addEventListener('click', opts.secondaryAction.onClick);
        }
        actions.appendChild(secBtn);
      }

      box.appendChild(actions);
    }

    refreshIcons(box);
    return box;
  }

  // -------------------------------------------------------------------------
  // 5. Keyed Table Sorting & In-Place Row Reconciler
  // -------------------------------------------------------------------------
  function setTextIfChanged(el, nextText) {
    if (!el) return;
    const str = nextText == null ? '' : String(nextText);
    if (el.textContent !== str) el.textContent = str;
  }

  function sortItems(items, sortState, getters, getKey) {
    const list = Array.isArray(items) ? items.slice() : [];
    const col = sortState && sortState.key ? sortState.key : '';
    const dir = sortState && sortState.dir === 'desc' ? -1 : 1;
    const getter = col && getters && getters[col];

    list.sort((a, b) => {
      if (getter) {
        const va = getter(a);
        const vb = getter(b);
        if (typeof va === 'number' && typeof vb === 'number') {
          const cmp = (va || 0) - (vb || 0);
          if (cmp !== 0) return cmp * dir;
        } else {
          const sa = String(va ?? '').toLowerCase();
          const sb = String(vb ?? '').toLowerCase();
          if (sa !== sb) return sa.localeCompare(sb) * dir;
        }
      }
      const ka = String(getKey ? getKey(a) : '');
      const kb = String(getKey ? getKey(b) : '');
      return ka.localeCompare(kb);
    });
    return list;
  }

  function updateSortHeaders(thead, sortState) {
    if (!thead) return;
    thead.querySelectorAll('th[data-sort]').forEach((th) => {
      const key = th.getAttribute('data-sort');
      const active = sortState && sortState.key === key;
      const ariaSort = active ? (sortState.dir === 'desc' ? 'descending' : 'ascending') : 'none';
      th.setAttribute('aria-sort', ariaSort);
      const ind = th.querySelector('.aero-sort-indicator');
      if (ind) {
        ind.textContent = active ? (sortState.dir === 'desc' ? '▼' : '▲') : '↕';
      }
    });
  }

  function bindSortableHeaders(thead, sortState, onSortChange) {
    if (!thead) return;
    updateSortHeaders(thead, sortState);
    if (thead._aeroSortBound) return;
    thead._aeroSortBound = true;
    thead.addEventListener('click', (e) => {
      const btn = e.target.closest('th[data-sort] button, th[data-sort]');
      if (!btn) return;
      const th = btn.closest('th[data-sort]');
      if (!th) return;
      const key = th.getAttribute('data-sort');
      if (!key) return;
      if (sortState.key === key) {
        sortState.dir = sortState.dir === 'asc' ? 'desc' : 'asc';
      } else {
        sortState.key = key;
        sortState.dir = th.getAttribute('data-sort-default') === 'desc' ? 'desc' : 'asc';
      }
      updateSortHeaders(thead, sortState);
      if (typeof onSortChange === 'function') onSortChange(sortState);
    });
  }

  function reconcileRows(tbody, items, getKey, createRow, patchRow, opts = {}) {
    if (!tbody) return;
    const scrollEl = opts.scrollContainer || tbody.closest('.aero-table-wrap');
    const prevScrollTop = scrollEl ? scrollEl.scrollTop : 0;

    let activeFocusMeta = null;
    const active = document.activeElement;
    if (active && tbody.contains(active)) {
      const focusRow = active.closest('tr[data-row-key]');
      if (focusRow) {
        activeFocusMeta = {
          rowKey: focusRow.getAttribute('data-row-key'),
          roleAttr: active.getAttribute('data-focus-id') || (active === focusRow ? '__row__' : ''),
        };
      }
    }

    const existingMap = new Map();
    Array.from(tbody.children).forEach((child) => {
      if (child.tagName === 'TR' && child.hasAttribute('data-row-key')) {
        existingMap.set(child.getAttribute('data-row-key'), child);
      } else {
        child.remove();
      }
    });

    const wantedKeys = new Set();
    const desiredRows = [];
    items.forEach((item, index) => {
      const key = String(getKey(item));
      wantedKeys.add(key);
      let tr = existingMap.get(key);
      if (!tr) {
        tr = createRow(item, index);
        tr.setAttribute('data-row-key', key);
      }
      patchRow(tr, item, index);
      desiredRows.push(tr);
    });

    existingMap.forEach((tr, key) => {
      if (!wantedKeys.has(key)) tr.remove();
    });

    desiredRows.forEach((tr, idx) => {
      const currentAtIdx = tbody.children[idx];
      if (currentAtIdx !== tr) {
        tbody.insertBefore(tr, currentAtIdx || null);
      }
    });

    if (scrollEl && scrollEl.scrollTop !== prevScrollTop) {
      scrollEl.scrollTop = prevScrollTop;
    }

    if (activeFocusMeta && document.activeElement !== active) {
      const selector = activeFocusMeta.roleAttr === '__row__'
        ? `tr[data-row-key="${CSS.escape(activeFocusMeta.rowKey)}"]`
        : `tr[data-row-key="${CSS.escape(activeFocusMeta.rowKey)}"] [data-focus-id="${CSS.escape(activeFocusMeta.roleAttr)}"]`;
      const target = tbody.querySelector(selector);
      if (target && typeof target.focus === 'function') {
        target.focus({ preventScroll: true });
      }
    }
  }

  // -------------------------------------------------------------------------
  // 6. Reusable Details Drawer Controller
  // -------------------------------------------------------------------------
  const drawerState = {
    open: false,
    id: null,
    scope: null,
    triggerEl: null,
    onClose: null,
  };

  function getDrawerEls() {
    return {
      panel: document.getElementById('aero-details-drawer'),
      backdrop: document.getElementById('aero-details-backdrop'),
      title: document.getElementById('aero-drawer-title'),
      subtitle: document.getElementById('aero-drawer-subtitle'),
      badge: document.getElementById('aero-drawer-badge'),
      body: document.getElementById('aero-drawer-body'),
      footer: document.getElementById('aero-drawer-footer'),
      closeBtn: document.getElementById('aero-drawer-close'),
    };
  }

  function clearSelectedRows() {
    document.querySelectorAll('tr[aria-selected="true"]').forEach((r) => {
      r.removeAttribute('aria-selected');
      r.classList.remove('is-selected');
    });
  }

  function highlightSelectedRow(id) {
    clearSelectedRows();
    if (!id) return;
    document.querySelectorAll('tr[data-row-key]').forEach((r) => {
      if (r.getAttribute('data-row-key') === String(id)) {
        r.setAttribute('aria-selected', 'true');
        r.classList.add('is-selected');
      }
    });
  }

  function wireDrawerChrome() {
    const els = getDrawerEls();
    if (!els.panel || els.panel._aeroBound) return;
    els.panel._aeroBound = true;
    if (els.closeBtn) {
      els.closeBtn.addEventListener('click', () => drawer.close());
    }
    if (els.backdrop) {
      els.backdrop.addEventListener('click', () => drawer.close());
    }
  }

  const drawer = {
    isOpen() {
      return drawerState.open;
    },
    isOpenFor(scope, id) {
      return drawerState.open && drawerState.scope === scope && String(drawerState.id) === String(id);
    },
    open(cfg = {}) {
      wireDrawerChrome();
      const els = getDrawerEls();
      if (!els.panel) return;

      drawerState.open = true;
      drawerState.id = cfg.id ?? null;
      drawerState.scope = cfg.scope || null;
      drawerState.triggerEl = cfg.triggerEl || document.activeElement;
      drawerState.onClose = typeof cfg.onClose === 'function' ? cfg.onClose : null;

      if (els.title) setTextIfChanged(els.title, cfg.title || 'Details');
      if (els.subtitle) setTextIfChanged(els.subtitle, cfg.subtitle || '');
      if (els.badge) els.badge.innerHTML = cfg.badgeHtml || '';
      if (els.body) {
        els.body.innerHTML = cfg.sectionsHtml || '';
        els.body.scrollTop = 0;
      }
      if (els.footer) {
        els.footer.innerHTML = cfg.footerHtml || '';
        els.footer.hidden = !cfg.footerHtml;
      }

      document.body.classList.add('aero-drawer-open');
      els.panel.classList.add('is-open');
      els.panel.setAttribute('aria-hidden', 'false');
      if (els.backdrop) {
        els.backdrop.classList.add('is-open');
        els.backdrop.setAttribute('aria-hidden', 'false');
      }

      highlightSelectedRow(cfg.id);
      refreshIcons(els.panel);
      if (typeof cfg.onMount === 'function') cfg.onMount(els.panel);
      if (els.closeBtn && cfg.focusClose !== false) {
        els.closeBtn.focus({ preventScroll: true });
      }
    },
    patch(cfg = {}) {
      if (!drawerState.open) return;
      const els = getDrawerEls();
      if (!els.panel) return;
      const prevScroll = els.body ? els.body.scrollTop : 0;
      if (cfg.title && els.title) setTextIfChanged(els.title, cfg.title);
      if (cfg.subtitle !== undefined && els.subtitle) setTextIfChanged(els.subtitle, cfg.subtitle || '');
      if (cfg.badgeHtml !== undefined && els.badge) els.badge.innerHTML = cfg.badgeHtml || '';
      if (cfg.sectionsHtml !== undefined && els.body) {
        els.body.innerHTML = cfg.sectionsHtml;
        els.body.scrollTop = prevScroll;
      }
      if (cfg.footerHtml !== undefined && els.footer) {
        els.footer.innerHTML = cfg.footerHtml || '';
        els.footer.hidden = !cfg.footerHtml;
      }
      refreshIcons(els.panel);
      if (typeof cfg.onMount === 'function') cfg.onMount(els.panel);
    },
    close() {
      if (!drawerState.open) return;
      const els = getDrawerEls();
      const prevTrigger = drawerState.triggerEl;
      const onCloseCb = drawerState.onClose;

      drawerState.open = false;
      drawerState.id = null;
      drawerState.scope = null;
      drawerState.triggerEl = null;
      drawerState.onClose = null;

      document.body.classList.remove('aero-drawer-open');
      if (els.panel) {
        els.panel.classList.remove('is-open');
        els.panel.setAttribute('aria-hidden', 'true');
      }
      if (els.backdrop) {
        els.backdrop.classList.remove('is-open');
        els.backdrop.setAttribute('aria-hidden', 'true');
      }
      clearSelectedRows();
      if (typeof onCloseCb === 'function') onCloseCb();
      if (prevTrigger && typeof prevTrigger.focus === 'function' && document.contains(prevTrigger)) {
        prevTrigger.focus({ preventScroll: true });
      }
    },
  };

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && drawerState.open) {
      e.preventDefault();
      drawer.close();
    }
  });

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => {
      initTooltips();
      wireDrawerChrome();
    });
  } else {
    initTooltips();
    wireDrawerChrome();
  }

  global.AeroUI = {
    STATUS_CONFIG,
    normalizeStatus,
    renderStatusBadge,
    patchStatusBadge,
    renderEmptyState,
    initTooltips,
    initActionMenu,
    sortItems,
    updateSortHeaders,
    bindSortableHeaders,
    reconcileRows,
    setTextIfChanged,
    refreshIcons,
    drawer,
  };
})(window);
