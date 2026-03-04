/* SwiftFix — admin-ops.js  (H1: extracted from admin-ops.html) */
// ── State ──────────────────────────────────────────────────────────────────────
const state = {
  apiUrl:    localStorage.getItem('sf_url')  || (window.location.origin + '/api'),  // L-01 FIX: was 'http://localhost:5000'
  adminUser: localStorage.getItem('sf_user') || 'admin',
  adminPass: '',
  jwt:       sessionStorage.getItem('sf_jwt') || null,
  connected: false,
};

// ── Utilities ──────────────────────────────────────────────────────────────────
function ts() {
  const d = new Date();
  return `${String(d.getHours()).padStart(2,'0')}:${String(d.getMinutes()).padStart(2,'0')}:${String(d.getSeconds()).padStart(2,'0')}`;
}

function log(msg, type = 'line') {
  const el = document.getElementById('activityLog');
  const div = document.createElement('div');
  div.className = `log-${type}`;
  div.innerHTML = `<span class="log-ts">${ts()}</span>${h(msg)}`;
  el.appendChild(div);
  el.scrollTop = el.scrollHeight;
}

function toast(msg, type = 'success') {
  const c = document.getElementById('toasts');
  const t = document.createElement('div');
  const icon = { success: 'check', error: 'close', warn: '!' }[type] || '●';
  t.className = `toast ${type}`;
  t.innerHTML = `<span>${icon}</span> ${h(msg)}`;
  c.appendChild(t);
  setTimeout(() => t.remove(), 4000);
}

function clearLog() {
  document.getElementById('activityLog').innerHTML = '';
  log('Log cleared.', 'line');
}

async function apiFetch(path, opts = {}) {
  const url = state.apiUrl + path;
  const headers = { 'Content-Type': 'application/json' };
  if (state.jwt) headers['Authorization'] = `Bearer ${state.jwt}`;
  let res;
  try {
    res = await fetch(url, { ...opts, headers: { ...headers, ...(opts.headers || {}) } });
  } catch (e) {
    throw Object.assign(new Error('Network error — check your connection'), { status: 0, data: {} });
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw Object.assign(new Error(data.error || data.message || `HTTP ${res.status}`), { status: res.status, data });
  return data;
}

// ── Navigation ─────────────────────────────────────────────────────────────────
function showPage(id) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  document.getElementById(`page-${id}`)?.classList.add('active');
  document.querySelectorAll('.nav-item').forEach(n => {
    if (n.getAttribute('onclick')?.includes(`'${id}'`)) n.classList.add('active');
  });
}

// ── Settings / Connection ──────────────────────────────────────────────────────
function openSettings() {
  document.getElementById('settingsUrl').value  = state.apiUrl;
  document.getElementById('settingsUser').value = state.adminUser;
  document.getElementById('settingsModal').classList.add('open');
}
function closeSettings() { document.getElementById('settingsModal').classList.remove('open'); }

async function connectApi() {
  const url  = document.getElementById('settingsUrl').value.trim().replace(/\/$/, '');
  const user = document.getElementById('settingsUser').value.trim();
  const pass = document.getElementById('settingsPass').value;
  closeSettings();
  log(`Connecting to ${url} as ${user}...`, 'line');

  try {
    // Try to get JWT
    const res = await fetch(`${url}/api/admin/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username: user, password: pass }),
    });
    const data = await res.json().catch(() => ({}));
    const jwt = data.token || data.access_token;

    if (!res.ok || !jwt) throw new Error(data.error || data.message || `HTTP ${res.status}`);

    state.apiUrl = url;
    state.adminUser = user;
    state.jwt = jwt;
    state.connected = true;

    localStorage.setItem('sf_url', url);
    localStorage.setItem('sf_user', user);
    sessionStorage.setItem('sf_jwt', jwt);

    setConnected(true);
    log(`check Authenticated as ${user}`, 'ok');
    toast(`Connected to ${url}`, 'success');
    refreshAll();
  } catch (e) {
    log(`close Connection failed: ${e.message}`, 'err');
    toast(`Connection failed: ${e.message}`, 'error');
  }
}

function setConnected(ok) {
  const banner = document.getElementById('apiBanner');
  banner.className = `api-banner ${ok ? 'connected' : 'disconnected'}`;
  banner.innerHTML = ok
    ? `<span style="color:var(--accent)">●</span> Connected to <span class="api-url">${h(state.apiUrl)}</span> as <strong>${h(state.adminUser)}</strong> <button class="btn btn-sm" onclick="openSettings()" style="margin-left:auto">settings Reconnect</button>`
    : `<span style="color:var(--danger)">●</span> <span style="color:var(--text2)">Not connected.</span> <button class="btn btn-sm" onclick="openSettings()" style="margin-left:auto">Configure</button>`;

  document.getElementById('sidebarStatus').textContent = ok ? `${state.adminUser}` : 'Not connected';
  document.getElementById('sidebarUrl').textContent    = ok ? state.apiUrl.replace(/https?:\/\//, '') : '—';
}

// ── Health Check ──────────────────────────────────────────────────────────────
async function checkHealth() {
  const list = document.getElementById('health-list');
  list.innerHTML = '<div style="text-align:center"><div class="spinner"></div></div>';
  try {
    const data = await apiFetch('/api/health');
    const checks = [
      ['API',      data.status === 'ok' || data.status === 'healthy', data.status],
      ['Database', data.database !== 'error', data.database || 'ok'],
      ['Redis',    data.redis !== 'error', data.redis || 'ok'],
      ['Version',  true, data.version || data.app_version || '—'],
    ];
    list.innerHTML = checks.map(([label, ok, val]) => `
      <div style="display:flex;align-items:center;justify-content:space-between;padding:6px 0;border-bottom:1px solid var(--border)">
        <span style="font-size:12px">${h(label)}</span>
        <span class="badge ${ok ? 'badge-green' : 'badge-red'}">${h(val)}</span>
      </div>`).join('');
    log('Health check complete.', 'ok');
  } catch(e) {
    list.innerHTML = `<div style="color:var(--danger);font-size:12px">close ${h(e.message)}</div>`;
    log(`Health check failed: ${e.message}`, 'err');
  }
}

// ── Audit Chain ────────────────────────────────────────────────────────────────
async function verifyChain() {
  log('Verifying audit chain...', 'line');
  try {
    const data = await apiFetch('/api/v1/admin/audit/verify');
    const v = data.verification || data;
    const valid   = v.valid !== false;
    const checked = v.entries_checked ?? v.checked ?? '—';
    const tampered= v.tampered ?? 0;

    document.getElementById('audit-valid-val').textContent   = valid ? 'VALID' : 'TAMPERED';
    document.getElementById('audit-valid-meta').textContent  = `Verified ${checked} entries`;
    document.getElementById('audit-entries-val').textContent = checked;
    document.getElementById('audit-tampered-val').textContent= tampered;

    // Dashboard widget
    document.getElementById('stat-chain').textContent = valid ? 'VALID' : 'WARN';
    document.getElementById('stat-chain-meta').textContent = `${checked} entries verified`;

    // Chain visualizer (mock blocks based on data)
    renderChainViz(v);

    // Dashboard chain widget
    document.getElementById('chain-status-widget').innerHTML = `
      <div class="badge ${valid ? 'badge-green' : 'badge-red'}" style="margin-bottom:8px">
        <span class="badge-dot"></span> ${valid ? 'Chain intact' : 'Tamper detected'}
      </div>
      <div style="font-size:11px;color:var(--text2);margin-top:6px">${checked} entries checked · ${tampered} tampered</div>
    `;

    log(`Audit chain ${valid ? 'check VALID' : 'close TAMPERED'}: ${checked} entries, ${tampered} issues`, valid ? 'ok' : 'err');
    toast(`Audit chain ${valid ? 'valid' : 'TAMPERED!'}`, valid ? 'success' : 'error');
  } catch(e) {
    log(`Audit verify failed: ${e.message}`, 'err');
    toast(`Audit verify failed: ${e.message}`, 'error');
  }
}

function renderChainViz(v) {
  const viz = document.getElementById('chainViz');
  // Show placeholder blocks representing the chain
  const blocks = v.recent_entries || [];
  if (!blocks.length) {
    viz.innerHTML = `<div style="color:var(--text3);font-size:12px">Chain verified — no recent entries to display</div>`;
    return;
  }
  viz.innerHTML = blocks.slice(0, 8).map((b, i) => `
    ${i > 0 ? '<span class="chain-arrow">→</span>' : ''}
    <div class="chain-block valid" title="${b.id || ''}">
      <div class="cb-hash">${(b.hmac_sig || '????').slice(0,8)}…</div>
      <div class="cb-action">${b.action || 'action'}</div>
      <div class="cb-time">${b.created_at ? new Date(b.created_at).toLocaleTimeString() : '—'}</div>
    </div>`).join('');
}

async function verifyRange() {
  const start = document.getElementById('auditStart').value;
  const end   = document.getElementById('auditEnd').value;
  if (!start || !end) { toast('Select start and end dates', 'warn'); return; }
  log(`Verifying audit range ${start} → ${end}...`, 'line');
  const result = document.getElementById('rangeResult');
  try {
    const data = await apiFetch(`/api/v1/admin/audit/verify/range?start=${start}&end=${end}`);
    const v = data.verification || data;
    result.innerHTML = `<div class="badge ${v.valid !== false ? 'badge-green' : 'badge-red'}" style="margin-right:8px">${v.valid !== false ? 'check Valid' : 'close Tampered'}</div>
      <span style="font-size:11px;color:var(--text2)">${v.entries_checked ?? '—'} entries · ${v.tampered ?? 0} issues</span>`;
    log(`Range verify: ${v.valid !== false ? 'valid' : 'TAMPERED'}`, v.valid !== false ? 'ok' : 'err');
  } catch(e) {
    result.innerHTML = `<span style="color:var(--danger);font-size:12px">close ${h(e.message)}</span>`;
    log(`Range verify failed: ${e.message}`, 'err');
  }
}

async function exportAudit() {
  log('Exporting signed audit bundle...', 'line');
  try {
    const data = await apiFetch('/api/v1/admin/audit/export');
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `swiftfix-audit-${new Date().toISOString().slice(0,10)}.json`;
    a.click();
    log(`Signed audit export downloaded (${(blob.size/1024).toFixed(1)} KB)`, 'ok');
    toast('Audit export downloaded', 'success');
  } catch(e) {
    log(`Export failed: ${e.message}`, 'err');
    toast(`Export failed: ${e.message}`, 'error');
  }
}

function confirmBackfill() {
  showConfirm(
    'Run Audit Backfill',
    'This will re-sign all pre-v25.0.0 audit entries with the current AUDIT_HMAC_KEY. This is a one-time operation. Proceed?',
    'Run Backfill',
    async () => {
      log('Running audit backfill...', 'warn');
      try {
        const data = await apiFetch('/api/v1/admin/audit/backfill', { method: 'POST', body: JSON.stringify({ batch_size: 500 }) });
        log(`Backfill complete: ${data.signed ?? '—'} entries signed`, 'ok');
        toast('Backfill complete', 'success');
      } catch(e) {
        log(`Backfill failed: ${e.message}`, 'err');
        toast(`Backfill failed: ${e.message}`, 'error');
      }
    }
  );
}

// ── Retention ─────────────────────────────────────────────────────────────────
async function loadRetentionPolicies() {
  log('Loading retention policies...', 'line');
  const tbody = document.getElementById('retention-table-body');
  tbody.innerHTML = '<tr class="loading-row"><td colspan="7"><div class="spinner"></div></td></tr>';
  try {
    const data = await apiFetch('/api/v1/admin/retention/policies');
    const policies = data.policies || [];
    document.getElementById('policies-count').textContent = `${policies.length} policies`;
    document.getElementById('stat-policies').textContent = policies.length;
    document.getElementById('stat-policies-meta').textContent = `${policies.filter(p => p.is_active).length} active`;

    const actionBadge = { purge: 'badge-red', anonymize: 'badge-amber', archive: 'badge-blue', retain: 'badge-green' };
    tbody.innerHTML = policies.map(p => `
      <tr>
        <td>${h(p.resource_type)}</td>
        <td><span class="badge ${actionBadge[p.action] || 'badge-gray'}">${h(p.action)}</span></td>
        <td>${h(String(p.retention_days))}d</td>
        <td><span class="badge ${p.is_active ? 'badge-green' : 'badge-gray'}">${p.is_active ? 'active' : 'inactive'}</span></td>
        <td style="font-family:var(--font-mono);font-size:10px;color:var(--text3)">${p.last_run_at ? h(new Date(p.last_run_at).toLocaleString()) : '—'}</td>
        <td style="font-family:var(--font-mono)">${p.last_run_affected ?? '—'}</td>
        <td><button class="btn btn-sm" onclick="runSinglePolicy(${parseInt(p.id) || 0})">▶</button></td>
      </tr>`).join('');
    log(`Loaded ${policies.length} retention policies`, 'ok');
  } catch(e) {
    tbody.innerHTML = `<tr class="loading-row"><td colspan="7" style="color:var(--danger)">close ${h(e.message)}</td></tr>`;
    log(`Load policies failed: ${e.message}`, 'err');
  }
}

async function previewRetention() {
  log('Running retention dry-run...', 'line');
  try {
    const data = await apiFetch('/api/v1/admin/retention/preview', { method: 'POST', body: '{}' });
    const preview = data.preview || data;
    const result = document.getElementById('retention-preview-body');
    const policies = preview.policies || [];
    result.innerHTML = policies.length
      ? `<table>${policies.map(p => `<tr><td style="font-size:12px">${p.resource_type}</td><td><span class="badge ${p.action === 'retain' ? 'badge-gray' : 'badge-amber'}">${p.action}</span></td><td style="font-family:var(--font-mono)">${p.would_affect ?? 0} rows</td></tr>`).join('')}</table>`
      : '<div style="color:var(--text2);font-size:12px">No policies would affect data at this time.</div>';
    document.getElementById('retention-preview-result').style.display = 'block';
    log('Dry-run complete — no data changed', 'ok');
    toast('Preview complete (dry run)', 'success');
  } catch(e) {
    log(`Preview failed: ${e.message}`, 'err');
    toast(`Preview failed: ${e.message}`, 'error');
  }
}

function confirmRunRetention() {
  showConfirm(
    'Run All Retention Policies',
    'This will permanently delete, anonymize, or archive data according to all active policies. This cannot be undone. Run dry-run preview first to see what will be affected.',
    'Run All Policies',
    async () => {
      log('Running all retention policies...', 'warn');
      try {
        const data = await apiFetch('/api/v1/admin/retention/run', { method: 'POST', body: '{}' });
        const results = data.results || [];
        const total = results.reduce((s, r) => s + (r.affected ?? 0), 0);
        log(`Retention run complete: ${total} total rows affected across ${results.length} policies`, 'ok');
        toast(`Retention run complete: ${total} rows affected`, 'success');
        loadRetentionPolicies();
      } catch(e) {
        log(`Retention run failed: ${e.message}`, 'err');
        toast(`Run failed: ${e.message}`, 'error');
      }
    }
  );
}

async function runSinglePolicy(id) {
  log(`Running policy #${id}...`, 'line');
  try {
    const data = await apiFetch(`/api/v1/admin/retention/run/${id}`, { method: 'POST', body: '{}' });
    log(`Policy #${id} complete: ${data.affected ?? '—'} rows affected`, 'ok');
    toast(`Policy #${id} complete`, 'success');
    loadRetentionPolicies();
  } catch(e) {
    log(`Policy #${id} failed: ${e.message}`, 'err');
    toast(`Failed: ${e.message}`, 'error');
  }
}

// ── RBAC ──────────────────────────────────────────────────────────────────────
async function loadRbacMatrix() {
  log('Loading RBAC matrix...', 'line');
  const tbody = document.getElementById('rbac-table-body');
  tbody.innerHTML = '<tr class="loading-row"><td colspan="7"><div class="spinner"></div></td></tr>';
  try {
    // Load whoami
    const me = await apiFetch('/api/v1/admin/rbac/whoami');
    document.getElementById('whoami-panel').innerHTML = `
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:12px">
        <span class="badge badge-green">${me.role || '—'}</span>
        <span style="font-size:12px;color:var(--text2)">User #${me.user_id || '—'}</span>
      </div>
      <div style="font-size:11px;color:var(--text3);font-family:var(--font-mono)">${(me.permissions || []).slice(0,6).join(' · ')}${(me.permissions || []).length > 6 ? ` +${(me.permissions||[]).length-6} more` : ''}</div>
    `;

    // Load matrix
    const data = await apiFetch('/api/v1/admin/rbac/matrix');
    const matrix  = data.matrix || {};
    const roles   = data.roles || ['guest','user','provider','ops','admin','super_admin'];
    const perms   = data.permissions || Object.keys(matrix);

    if (!perms.length) {
      tbody.innerHTML = `<tr class="loading-row"><td colspan="7" style="color:var(--text3)">No permissions in matrix</td></tr>`;
      return;
    }
    tbody.innerHTML = perms.map(perm => `
      <tr>
        <td style="font-family:var(--font-mono);font-size:10px;color:var(--accent2)">${perm}</td>
        ${roles.map(role => {
          const has = matrix[perm]?.[role] ?? (matrix[role]?.includes?.(perm));
          return `<td class="${has ? 'rbac-check' : 'rbac-dash'}">${has ? 'check' : '—'}</td>`;
        }).join('')}
      </tr>`).join('');
    log(`RBAC matrix loaded: ${perms.length} permissions × ${roles.length} roles`, 'ok');
  } catch(e) {
    tbody.innerHTML = `<tr class="loading-row"><td colspan="7" style="color:var(--danger)">close ${h(e.message)}</td></tr>`;
    log(`RBAC matrix failed: ${e.message}`, 'err');
  }
}

// ── Confirm modal ──────────────────────────────────────────────────────────────
let _confirmCallback = null;
function showConfirm(title, desc, btnLabel, cb) {
  document.getElementById('confirmTitle').textContent = title;
  document.getElementById('confirmDesc').textContent  = desc;
  document.getElementById('confirmBtn').textContent   = btnLabel;
  _confirmCallback = cb;
  document.getElementById('confirmModal').classList.add('open');
}
function closeModal() { document.getElementById('confirmModal').classList.remove('open'); _confirmCallback = null; }
document.getElementById('confirmBtn').onclick = () => { closeModal(); _confirmCallback?.(); };

// ── Refresh all ────────────────────────────────────────────────────────────────
async function refreshAll() {
  if (!state.connected && !state.jwt) { toast('Not connected', 'warn'); return; }
  state.connected = true;
  setConnected(true);
  await Promise.allSettled([checkHealth(), verifyChain(), loadRetentionPolicies()]);
  // Update pending provider badge without navigating away
  try {
    const pending = await apiFetch('/api/admin/providers/pending?per_page=1');
    const count = pending?.total ?? 0;
    const badge = document.getElementById('pendingProvidersBadge');
    if (badge) {
      badge.textContent  = count;
      badge.style.display = count > 0 ? 'inline-block' : 'none';
    }
  } catch (_) {}

  // Update open disputes badge
  try {
    const disputes = await apiFetch('/api/disputes/admin/disputes?status=open&per_page=1');
    const dCount = disputes?.total ?? 0;
    const dBadge = document.getElementById('openDisputesBadge');
    if (dBadge) {
      dBadge.textContent  = dCount;
      dBadge.style.display = dCount > 0 ? 'inline-block' : 'none';
    }
  } catch (_) {}
}

// ─── FIX-01: Event handler bindings (CSP-compliant, replaces all TODO comments) ─────
document.addEventListener('DOMContentLoaded', function() {
  // ── Modals ──────────────────────────────────────────────────────────────────
  const confirmModal  = document.getElementById('confirmModal');
  const settingsModal = document.getElementById('settingsModal');

  document.getElementById('btn-confirm-cancel')?.addEventListener('click', closeModal);
  document.getElementById('btn-settings-cancel')?.addEventListener('click', closeSettings);
  document.getElementById('btn-settings-connect')?.addEventListener('click', connectApi);

  // ── Header buttons ──────────────────────────────────────────────────────────
  document.getElementById('btn-refresh')?.addEventListener('click', refreshAll);
  document.getElementById('btn-connect-header')?.addEventListener('click', openSettings);
  document.getElementById('btn-configure-api')?.addEventListener('click', openSettings);

  // ── Navigation ───────────────────────────────────────────────────────────────
  document.getElementById('nav-dashboard')?.addEventListener('click', () => showPage('dashboard'));
  document.getElementById('nav-rbac')?.addEventListener('click',      () => showPage('rbac'));
  document.getElementById('nav-audit')?.addEventListener('click',     () => showPage('audit'));
  document.getElementById('nav-retention')?.addEventListener('click', () => showPage('retention'));
  document.getElementById('nav-jobs')?.addEventListener('click',      () => showPage('jobs'));
  document.getElementById('nav-secrets')?.addEventListener('click',   () => showPage('secrets'));
  document.getElementById('nav-migrations')?.addEventListener('click',() => showPage('migrations'));

  // ── Provider Approval Queue ──────────────────────────────────────────────────
  document.getElementById('nav-providers')?.addEventListener('click', () => {
    showPage('providers');
    loadProviderQueue();
  });
  document.getElementById('btn-load-providers')?.addEventListener('click', loadProviderQueue);

  // ── Dispute Queue ─────────────────────────────────────────────────────────
  document.getElementById('nav-disputes')?.addEventListener('click', () => {
    showPage('disputes');
    loadDisputeQueue();
  });
  document.getElementById('nav-bgc')?.addEventListener('click', () => {
    showPage('bgc');
    loadBgcQueue();
  });
  document.getElementById('btn-load-bgc')?.addEventListener('click', loadBgcQueue);
  document.getElementById('bgc-status-filter')?.addEventListener('change', loadBgcQueue);
  document.getElementById('bgc-provider-filter')?.addEventListener('change', loadBgcQueue);
  document.getElementById('btn-load-disputes')?.addEventListener('click', loadDisputeQueue);
  document.getElementById('dispute-status-filter')?.addEventListener('change', loadDisputeQueue);

  // ── Dashboard ────────────────────────────────────────────────────────────────
  document.getElementById('btn-health-check')?.addEventListener('click', checkHealth);
  document.getElementById('btn-chain-verify')?.addEventListener('click', verifyChain);
  document.getElementById('btn-clear-log')?.addEventListener('click', clearLog);

  // ── RBAC ─────────────────────────────────────────────────────────────────────
  document.getElementById('btn-load-matrix')?.addEventListener('click', loadRbacMatrix);

  // ── Audit Chain ──────────────────────────────────────────────────────────────
  document.getElementById('btn-verify-chain')?.addEventListener('click', verifyChain);
  document.getElementById('btn-export-audit')?.addEventListener('click', exportAudit);
  document.getElementById('btn-backfill-audit')?.addEventListener('click', confirmBackfill);
  document.getElementById('btn-verify-range')?.addEventListener('click', verifyRange);

  // ── Retention ────────────────────────────────────────────────────────────────
  document.getElementById('btn-load-retention')?.addEventListener('click', loadRetentionPolicies);
  document.getElementById('btn-preview-retention')?.addEventListener('click', previewRetention);
  document.getElementById('btn-run-retention')?.addEventListener('click', confirmRunRetention);
  document.getElementById('btn-close-retention-preview')?.addEventListener('click', () => {
    document.getElementById('retention-preview-result').style.display = 'none';
  });

  // ── Set today's date as default for audit range ──────────────────────────────
  const today = new Date().toISOString().slice(0,10);
  const week  = new Date(Date.now() - 7 * 86400000).toISOString().slice(0,10);
  const auditEnd   = document.getElementById('auditEnd');
  const auditStart = document.getElementById('auditStart');
  if (auditEnd)   auditEnd.value   = today;
  if (auditStart) auditStart.value = week;

  // ── Restore connection if JWT exists ────────────────────────────────────────
  if (state.jwt) {
    setConnected(true);
    state.connected = true;
    log(`Session restored for ${state.adminUser}`, 'ok');
  }
});

// ─── FIX-03: Provider Approval Queue ──────────────────────────────────────────

async function loadProviderQueue() {
  try {
    const [pending, stats] = await Promise.all([
      apiFetch('/api/admin/providers/pending?per_page=100'),
      apiFetch('/api/admin/stats/overview'),
    ]);

    const pendingProviders = pending?.providers || [];
    const activeCount      = stats?.activity?.active_providers ?? '—';
    const pendingCount     = pending?.total ?? pendingProviders.length;

    // Update stat cards
    const pendingEl  = document.getElementById('stat-pending-count');
    const activeEl   = document.getElementById('stat-active-providers');
    if (pendingEl) pendingEl.textContent = pendingCount;
    if (activeEl)  activeEl.textContent  = activeCount;

    // Update sidebar badge
    const badge = document.getElementById('pendingProvidersBadge');
    if (badge) {
      badge.textContent     = pendingCount;
      badge.style.display   = pendingCount > 0 ? 'inline-block' : 'none';
      badge.style.background = pendingCount > 0 ? 'var(--danger)' : '';
    }

    // Render table
    const tbody = document.getElementById('providers-queue-body');
    if (!tbody) return;

    if (!pendingProviders.length) {
      tbody.innerHTML = `<tr><td colspan="5" style="padding:24px;text-align:center;color:var(--text3);font-size:12px">No pending applications</td></tr>`;
      return;
    }

    tbody.innerHTML = pendingProviders.map(p => `
      <tr style="border-bottom:1px solid var(--border)">
        <td style="padding:10px 16px">
          <div style="font-weight:600;color:var(--text)">${h(p.company_name || p.email)}</div>
          <div style="font-size:11px;color:var(--text3)">${h(p.email)}</div>
        </td>
        <td style="padding:10px 16px;color:var(--text2);font-size:12px">${h(p.location || '—')}</td>
        <td style="padding:10px 16px;color:var(--text2);font-size:12px">${Array.isArray(p.services) ? p.services.slice(0,3).map(s => `<span style="background:var(--surface3);padding:2px 6px;border-radius:4px;font-size:10px;margin-right:4px">${h(s)}</span>`).join('') : '—'}</td>
        <td style="padding:10px 16px;color:var(--text2);font-size:12px;white-space:nowrap">${p.created_at ? new Date(p.created_at).toLocaleDateString() : '—'}</td>
        <td style="padding:10px 16px">
          <button class="btn" style="background:var(--accent);color:#000;font-size:11px;padding:4px 10px;margin-right:6px" onclick="approveProvider(${p.id}, '${h(p.company_name || p.email)}')">check Approve</button>
          <button class="btn btn-danger" style="font-size:11px;padding:4px 10px" onclick="rejectProvider(${p.id}, '${h(p.company_name || p.email)}')">close Reject</button>
        </td>
      </tr>
    `).join('');

    log(`Loaded ${pendingCount} pending provider(s)`, 'ok');
  } catch (err) {
    toast(`Failed to load provider queue: ${err.message}`, 'error');
    log(`Provider queue error: ${err.message}`, 'error');
  }
}

function h(str) {
  // XSS escape helper (also used in other pages — safe to redefine here)
  return String(str || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');
}

async function approveProvider(id, name) {
  if (!confirm(`Approve provider "${name}"?`)) return;
  try {
    await apiFetch(`/api/admin/providers/${id}/approve`, { method: 'POST' });
    toast(`check ${name} approved`, 'success');
    log(`Provider #${id} (${name}) approved`, 'ok');
    loadProviderQueue();
  } catch (err) {
    toast(`Approval failed: ${err.message}`, 'error');
  }
}

async function rejectProvider(id, name) {
  const reason = prompt(`Rejection reason for "${name}" (optional):`);
  if (reason === null) return; // cancelled
  try {
    await apiFetch(`/api/admin/providers/${id}/reject`, {
      method: 'POST',
      body: JSON.stringify({ reason: reason || 'Application did not meet requirements.' })
    });
    toast(`Provider ${name} rejected`, 'warn');
    log(`Provider #${id} (${name}) rejected`, 'warn');
    loadProviderQueue();
  } catch (err) {
    toast(`Rejection failed: ${err.message}`, 'error');
  }
}

// ─── FIX-14: Dispute Queue ───────────────────────────────────────────────────

async function loadDisputeQueue() {
  try {
    const statusFilter = document.getElementById('dispute-status-filter')?.value || 'open';
    const url = statusFilter ? `/api/disputes/admin/disputes?status=${statusFilter}` : '/api/disputes/admin/disputes';
    const data = await apiFetch(url);
    const disputes = data?.disputes || [];

    // Update badge
    const badge = document.getElementById('openDisputesBadge');
    const openCount = data?.open_count ?? 0;
    if (badge) {
      badge.textContent  = openCount;
      badge.style.display = openCount > 0 ? 'inline-block' : 'none';
      badge.style.background = openCount > 0 ? 'var(--danger)' : '';
    }

    const tbody = document.getElementById('disputes-table-body');
    if (!tbody) return;

    if (!disputes.length) {
      tbody.innerHTML = `<tr><td colspan="6" style="padding:24px;text-align:center;color:var(--text3);font-size:12px">No disputes found for selected filter</td></tr>`;
      return;
    }

    const statusColor = {open:'var(--accent,#F55C1C)', under_review:'var(--accent2,#2563EB)', resolved:'var(--success,#1DB87A)', dismissed:'var(--text3)'};
    tbody.innerHTML = disputes.map(d => `
      <tr style="border-bottom:1px solid var(--border)">
        <td style="padding:10px 16px;font-family:var(--font-mono);font-size:11px;color:var(--text3)">#${d.id}</td>
        <td style="padding:10px 16px">
          <div style="font-weight:600;color:var(--text)">Booking #${d.service_request_id}</div>
          <div style="font-size:11px;color:var(--text3)">User #${d.raised_by_user_id || '—'}</div>
        </td>
        <td style="padding:10px 16px;color:var(--text2);font-size:12px;text-transform:capitalize">${h(d.category)}</td>
        <td style="padding:10px 16px">
          <span style="background:${statusColor[d.status]||'var(--surface3)'};color:#fff;padding:2px 8px;border-radius:4px;font-size:10px;font-weight:700;text-transform:uppercase">${d.status}</span>
        </td>
        <td style="padding:10px 16px;font-family:var(--font-mono);font-size:11px;color:var(--text3)">${d.created_at ? new Date(d.created_at).toLocaleDateString() : '—'}</td>
        <td style="padding:10px 16px;display:flex;gap:6px;flex-wrap:wrap">
          ${d.status === 'open' ? `<button class="btn" style="font-size:10px;padding:3px 8px" onclick="reviewDispute(${d.id})">Review</button>` : ''}
          ${['open','under_review'].includes(d.status) ? `<button class="btn btn-primary" style="font-size:10px;padding:3px 8px" onclick="resolveDisputePrompt(${d.id})">Resolve</button>` : ''}
          ${d.status === 'open' ? `<button class="btn" style="font-size:10px;padding:3px 8px;color:var(--text3)" onclick="dismissDisputePrompt(${d.id})">Dismiss</button>` : ''}
          ${d.description ? `<button class="btn" style="font-size:10px;padding:3px 8px" onclick="alert('${h(d.description.replace(/'/g,'\\'+''))}')">View</button>` : ''}
        </td>
      </tr>`).join('');

    log(`Loaded ${disputes.length} dispute(s)`, 'ok');
  } catch (err) {
    toast(`Failed to load disputes: ${err.message}`, 'error');
  }
}

async function reviewDispute(id) {
  try {
    await apiFetch(`/api/disputes/admin/disputes/${id}/review`, { method: 'POST' });
    toast('Dispute marked under review', 'ok');
    loadDisputeQueue();
  } catch (err) { toast(`Error: ${err.message}`, 'error'); }
}

async function resolveDisputePrompt(id) {
  const resolution = prompt('Resolution notes (required):');
  if (!resolution) return;
  const refundAmt  = prompt('Refund amount in PHP (optional, leave blank for no refund):');
  try {
    const body = { resolution };
    if (refundAmt && !isNaN(parseFloat(refundAmt))) body.refund_amount = parseFloat(refundAmt);
    await apiFetch(`/api/disputes/admin/disputes/${id}/resolve`, {
      method: 'POST',
      body: JSON.stringify(body)
    });
    const _sym = (window.SFLocale && window.SFLocale.symbol) || '₱';
    toast(`Dispute #${id} resolved` + (refundAmt ? ` — ${_sym}${refundAmt} refund issued` : ''), 'ok');
    loadDisputeQueue();
  } catch (err) { toast(`Resolve failed: ${err.message}`, 'error'); }
}

async function dismissDisputePrompt(id) {
  const reason = prompt('Dismissal reason (optional):');
  if (reason === null) return;
  try {
    await apiFetch(`/api/disputes/admin/disputes/${id}/dismiss`, {
      method: 'POST',
      body: JSON.stringify({ reason: reason || 'Dismissed by admin.' })
    });
    toast(`Dispute #${id} dismissed`, 'warn');
    loadDisputeQueue();
  } catch (err) { toast(`Dismiss failed: ${err.message}`, 'error'); }
}


// ── Background Check Admin ────────────────────────────────────────────────────

let _bgcReviewId = null;

async function loadBgcQueue() {
  const status   = document.getElementById('bgc-status-filter')?.value  || 'in_progress';
  const provider = document.getElementById('bgc-provider-filter')?.value || '';
  const listEl   = document.getElementById('bgc-queue-list');
  const countEl  = document.getElementById('bgc-count-label');
  if (!listEl) return;

  listEl.innerHTML = '<div style="padding:20px;text-align:center;color:var(--text3)">Loading…</div>';

  try {
    const params = new URLSearchParams({ per_page: 50 });
    if (status)   params.set('status', status);
    if (provider) params.set('provider', provider);

    const data = await api(`/v1/background-checks/admin/pending?${params}`);
    const checks = data.checks || [];

    // Load expiring stats
    const expData = await api('/v1/background-checks/admin/expiring').catch(() => ({ expiring: [] }));

    // Update stat badges
    document.getElementById('bgc-stat-pending')?.textContent = checks.filter(c => c.status === 'in_progress').length;
    document.getElementById('bgc-stat-clear')?.textContent   = '—';
    document.getElementById('bgc-stat-suspended')?.textContent = '—';
    document.getElementById('bgc-stat-expiring')?.textContent = expData.count ?? (expData.expiring || []).length;
    document.getElementById('bgcPendingBadge') && (() => {
      const b = document.getElementById('bgcPendingBadge');
      const n = checks.filter(c => c.status === 'in_progress').length;
      b.textContent = n; b.style.display = n ? '' : 'none';
    })();

    countEl && (countEl.textContent = `${checks.length} checks`);

    if (!checks.length) {
      listEl.innerHTML = '<div style="padding:32px;text-align:center;color:var(--text3)">No background checks match the current filter.</div>';
      return;
    }

    const statusColor = { clear:'#16A34A', consider:'#f59e0b', suspended:'#ef4444',
                          pending:'#6b7280', in_progress:'#60a5fa', disputed:'#a78bfa', expired:'#ef4444' };

    listEl.innerHTML = `<table style="width:100%;border-collapse:collapse;font-size:13px">
      <thead><tr style="border-bottom:1px solid var(--border)">
        <th style="padding:10px 16px;text-align:left;color:var(--text3);font-weight:600;font-size:11px">PROVIDER</th>
        <th style="padding:10px 16px;text-align:left;color:var(--text3);font-weight:600;font-size:11px">CANDIDATE</th>
        <th style="padding:10px 16px;text-align:left;color:var(--text3);font-weight:600;font-size:11px">CHECK TYPE</th>
        <th style="padding:10px 16px;text-align:left;color:var(--text3);font-weight:600;font-size:11px">STATUS</th>
        <th style="padding:10px 16px;text-align:left;color:var(--text3);font-weight:600;font-size:11px">DOCS</th>
        <th style="padding:10px 16px;text-align:left;color:var(--text3);font-weight:600;font-size:11px">SUBMITTED</th>
        <th style="padding:10px 16px;text-align:left;color:var(--text3);font-weight:600;font-size:11px">ACTION</th>
      </tr></thead>
      <tbody>
        ${checks.map(c => `<tr style="border-bottom:1px solid var(--border)">
          <td style="padding:10px 16px;color:var(--text2)">${h(c.provider_id)}</td>
          <td style="padding:10px 16px">${h(c.candidate_name || '—')}<br>
            <span style="font-size:11px;color:var(--text3)">${h(c.candidate_email || '')}</span></td>
          <td style="padding:10px 16px">
            <span style="background:rgba(96,165,250,0.1);color:#60a5fa;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:600;text-transform:uppercase">${h(c.check_provider || 'nbi')}</span>
            <span style="font-size:11px;color:var(--text3);margin-left:4px">${h(c.package || '')}</span>
          </td>
          <td style="padding:10px 16px">
            <span style="color:${statusColor[c.status]||'var(--text)'};font-weight:600;font-size:12px">● ${(c.status||'').replace(/_/g,' ').toUpperCase()}</span>
          </td>
          <td style="padding:10px 16px;text-align:center">
            ${c.document_count > 0
              ? `<span style="color:var(--accent);font-weight:600">${c.document_count} description</span>`
              : `<span style="color:var(--text3)">—</span>`}
          </td>
          <td style="padding:10px 16px;color:var(--text3);font-size:12px">${c.initiated_at ? new Date(c.initiated_at).toLocaleDateString() : '—'}</td>
          <td style="padding:10px 16px">
            <button class="btn btn-primary btn-sm" onclick="openBgcReview('${h(c.id)}')">Review</button>
          </td>
        </tr>`).join('')}
      </tbody>
    </table>`;

  } catch (e) {
    listEl.innerHTML = `<div style="padding:20px;color:var(--danger)">Error loading checks: ${h(e.message)}</div>`;
    log('BGC load error: ' + e.message, 'err');
  }
}

async function openBgcReview(checkId) {
  _bgcReviewId = checkId;
  const modal   = document.getElementById('bgc-review-modal');
  const details = document.getElementById('bgc-modal-details');
  if (!modal) return;

  details.innerHTML = '<div style="color:var(--text3)">Loading check details…</div>';
  modal.style.display = 'flex';

  try {
    const data = await api(`/v1/background-checks/status/${checkId}`);
    const c    = data;
    const docs = (c.documents || []).map((d, i) =>
      `<a href="#" style="color:var(--accent);font-size:12px;display:block;margin-top:4px"
         onclick="event.preventDefault();window.open('${d.path||'#'}','_blank')" >
         description Document ${i+1}: ${h(d.type || 'unknown')} (${h(d.filename || '')})</a>`
    ).join('') || '<span style="color:var(--text3);font-size:12px">No documents uploaded yet</span>';

    details.innerHTML = `
      <div style="background:var(--surface2);border-radius:8px;padding:14px;font-size:13px">
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
          <div><span style="color:var(--text3)">Check ID:</span> <code style="font-size:11px">${h(c.id)}</code></div>
          <div><span style="color:var(--text3)">Provider:</span> ${h(c.check_provider||'—')}</div>
          <div><span style="color:var(--text3)">Candidate:</span> ${h(c.candidate_name||'—')}</div>
          <div><span style="color:var(--text3)">Email:</span> ${h(c.candidate_email||'—')}</div>
          <div><span style="color:var(--text3)">Package:</span> ${h(c.package||'—')}</div>
          <div><span style="color:var(--text3)">Status:</span> <strong>${h(c.status||'—')}</strong></div>
          <div><span style="color:var(--text3)">Submitted:</span> ${c.initiated_at ? new Date(c.initiated_at).toLocaleString() : '—'}</div>
          <div><span style="color:var(--text3)">Expires:</span> ${c.expires_at ? new Date(c.expires_at).toLocaleDateString() : 'N/A'}</div>
        </div>
        <div style="margin-top:12px"><span style="color:var(--text3)">Uploaded Documents:</span><div style="margin-top:4px">${docs}</div></div>
      </div>`;
  } catch(e) {
    details.innerHTML = `<div style="color:var(--danger)">Error: ${h(e.message)}</div>`;
  }
}

function closeBgcModal() {
  document.getElementById('bgc-review-modal').style.display = 'none';
  _bgcReviewId = null;
}

async function submitBgcReview(decision) {
  if (!_bgcReviewId) return;
  const notes = document.getElementById('bgc-review-notes')?.value || '';
  try {
    await api(`/v1/background-checks/admin/review/${_bgcReviewId}`, {
      method: 'POST', body: JSON.stringify({ decision, notes }),
    });
    toast(`Check marked as ${decision}`, 'success');
    log(`BGC ${_bgcReviewId} → ${decision}`, 'ok');
    closeBgcModal();
    loadBgcQueue();
  } catch(e) {
    toast('Review failed: ' + e.message, 'error');
    log('BGC review error: ' + e.message, 'err');
  }
}