
// ── v25.7.0 locale-aware price formatter ──────────────────────────────────
function sfFmt(amount) {
  if (window.SFLocale && window.SFLocale.fmt) return window.SFLocale.fmt(amount);
  var sym = (window.SFLocale && window.SFLocale.symbol) || '₱';
  return sym + Math.round(amount).toLocaleString();
}
function sfSym() { return (window.SFLocale && window.SFLocale.symbol) || '₱'; }
// ────────────────────────────────────────────────────────────────────────────
/* SwiftFix — recurring.js  (H2)
   Recurring bookings management.
   API base: /api/v1/recurring  (v24_bp)
   Auth: customer JWT in sessionStorage 'sf_token'
*/

/** SEC: HTML-escape untrusted strings before innerHTML interpolation. */
function h(s) { var d = document.createElement('div'); d.textContent = s; return d.innerHTML; }

const API = '/api/v1/recurring';

/* ── Base prices per service (PHP) ─────────────────────── */
const BASE_PRICES = {
  cleaning: 750, plumbing: 1100, electrical: 950, hvac: 1400,
  landscaping: 1300, 'pest-control': 850, 'appliance-repair': 800,
  'home-automation': 1200,
};

/* ── Discount by frequency ──────────────────────────────── */
const DISCOUNTS = { weekly: 0.20, biweekly: 0.15, monthly: 0.10, quarterly: 0.08 };

/* ── Service display data ─────────────────────────────── */
const SVC_META = {
  cleaning:         { icon:'cleaning_services', label:'Home Cleaning' },
  plumbing:         { icon:'build', label:'Plumbing' },
  electrical:       { icon:'bolt', label:'Electrical' },
  hvac:             { icon:'ac_unit', label:'HVAC' },
  landscaping:      { icon:'park', label:'Landscaping' },
  'pest-control':   { icon:'shield', label:'Pest Control' },
  'appliance-repair':{ icon:'power', label:'Appliance Service' },
  'home-automation': { icon:'roofing', label:'Smart Home' },
};

/* ── Suggested plans ─────────────────────────────────── */
const SUGGESTIONS = [
  { service:'cleaning',   frequency:'biweekly', label:'Bi-weekly Clean', price:638, saving_amt:112, saving_unit:'mo' },
  { service:'hvac',       frequency:'monthly',  label:'Monthly HVAC',    price:1260, saving_amt:140, saving_unit:'mo' },
  { service:'landscaping',frequency:'weekly',   label:'Weekly Garden',   price:1040, saving_amt:260, saving_unit:'mo' },
  { service:'pest-control',frequency:'monthly', label:'Monthly Pest',    price:765,  saving_amt:85, saving_unit:'mo' },
  { service:'plumbing',   frequency:'quarterly',label:'Quarterly Check', price:1012, saving_amt:88, saving_unit:'qtr' },
];

/* ── State ─────────────────────────────────────────────── */
const state = {
  token:     null,
  schedules: [],
  selFreq:   'weekly',
  selSvc:    '',
};

/* ═══════════════════════════════════════════════════════
   BOOT
═══════════════════════════════════════════════════════ */
document.addEventListener('DOMContentLoaded', async () => {
  state.token = sessionStorage.getItem('sf_token') || localStorage.getItem('sf_token');

  // Set default date to tomorrow
  const tom = new Date(); tom.setDate(tom.getDate() + 1);
  const dateEl = document.getElementById('drawerDate');
  if (dateEl) dateEl.value = tom.toISOString().slice(0, 10);

  // Wire service select for price estimate
  document.getElementById('drawerService')?.addEventListener('change', updateEstimate);

  renderSuggestions();
  await loadSchedules();
  updateEstimate();
});

/* ═══════════════════════════════════════════════════════
   API
═══════════════════════════════════════════════════════ */
async function apiFetch(path, opts = {}) {
  if (!state.token) return null;
  try {
    const res = await fetch(`${API}${path}`, {
      ...opts,
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${state.token}`,
        ...(opts.headers || {}),
      },
    });
    if (!res.ok) return null;
    return res.json();
  } catch (_) { return null; }
}

/* ═══════════════════════════════════════════════════════
   LOAD SCHEDULES
═══════════════════════════════════════════════════════ */
async function loadSchedules() {
  if (!state.token) {
    loadDemoSchedules();
    return;
  }
  try {
    const data = await apiFetch('/schedules');
    if (data?.schedules) {
      state.schedules = data.schedules;
    } else {
      loadDemoSchedules();
    }
  } catch (_) {
    loadDemoSchedules();
  }
  renderSchedules();
  updateStrip();
}

function loadDemoSchedules() {
  const now = new Date();
  const next = (daysAhead) => {
    const d = new Date(now); d.setDate(d.getDate() + daysAhead);
    return d.toISOString();
  };
  state.schedules = [
    {
      id: 1, service_type: 'cleaning', frequency: 'biweekly',
      status: 'active', location: 'Makati CBD',
      next_booking_date: next(5), total_saved: 2240,
      estimated_price: 638, notes: '',
    },
    {
      id: 2, service_type: 'hvac', frequency: 'monthly',
      status: 'paused', location: 'BGC, Taguig',
      next_booking_date: next(18), total_saved: 560,
      estimated_price: 1260, notes: 'Check outdoor unit too',
    },
  ];
}

/* ═══════════════════════════════════════════════════════
   RENDER SCHEDULES
═══════════════════════════════════════════════════════ */
function renderSchedules() {
  const el = document.getElementById('schedList');
  if (!el) return;

  if (!state.schedules.length) {
    el.innerHTML = `
      <div class="empty">
        <div class="empty-icon">sync</div>
        <div class="empty-title">No recurring plans yet</div>
        <div class="empty-sub">Set up a plan and save up to 20% on every visit</div>
      </div>`;
    return;
  }

  el.innerHTML = state.schedules.map(s => schedCard(s)).join('');
}

function schedCard(s) {
  const meta    = SVC_META[s.service_type] || { icon:'settings', label: s.service_type };
  const isActive = s.status === 'active';
  const statusCls = isActive ? 'active' : 'paused';
  const discount  = DISCOUNTS[s.frequency] || 0;
  const pct       = Math.round(discount * 100);
  const basePrice = BASE_PRICES[s.service_type] || 1000;
  const price     = s.estimated_price || Math.round(basePrice * (1 - discount));
  const saved     = s.total_saved || 0;

  const nextDate = s.next_booking_date
    ? new Date(s.next_booking_date).toLocaleDateString('en-PH', { month: 'short', day: 'numeric', year: 'numeric' })
    : '—';

  const freqLabel = { weekly:'Weekly', biweekly:'Every 2 weeks', monthly:'Monthly', quarterly:'Every 3 months' }[s.frequency] || s.frequency;

  // Savings progress (of ₱5000 milestone)
  const milestone = 5000;
  const progPct   = Math.min(100, Math.round((saved / milestone) * 100));

  const pauseResumeBtn = isActive
    ? `<button class="sbtn pause" onclick="pauseSchedule(${parseInt(s.id) || 0})">Pause</button>`
    : `<button class="sbtn resume" onclick="resumeSchedule(${parseInt(s.id) || 0})">Resume</button>`;

  return `
    <div class="sched-card ${statusCls}" id="sched-${parseInt(s.id) || 0}">
      <div class="sched-top">
        <div class="sched-icon ${statusCls}">${h(meta.icon)}</div>
        <div class="sched-meta">
          <div class="sched-name">${h(meta.label)}</div>
          <div class="sched-freq">${h(freqLabel)} · Save ${pct}% per visit</div>
        </div>
        <div class="sched-status">
          <div class="status-pill ${statusCls}">${isActive ? 'Active' : 'Paused'}</div>
          <div style="font-family:var(--fd);font-weight:700;font-size:.9rem;color:var(--primary-d);margin-top:4px;text-align:right">${sfFmt(price.toLocaleString())}</div>
        </div>
      </div>
      <div class="sched-details">
        <div class="sched-detail">
          <svg viewBox="0 0 24 24"><path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/></svg>
          ${h(s.location || 'Address not set')}
        </div>
        <div class="sched-detail">
          <svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>
          ${freqLabel}
        </div>
        ${saved > 0 ? `<div class="sched-detail" style="color:var(--green);font-weight:700">payments Saved ${sfFmt(saved.toLocaleString())}</div>` : ''}
      </div>
      ${saved > 0 ? `
      <div style="padding:0 14px 10px">
        <div class="savings-bar-wrap">
          <div class="savings-bar"><div class="savings-bar-fill" style="width:${progPct}%"></div></div>
          <div class="savings-pct">${progPct}% to ${sfFmt(5000)}</div>
        </div>
      </div>` : ''}
      <div class="sched-footer">
        <div>
          <div class="next-label">${isActive ? 'Next service' : 'Paused — would have been'}</div>
          <div class="next-date">${nextDate}</div>
        </div>
        <div class="sched-btns">
          ${pauseResumeBtn}
          <button class="sbtn cancel" onclick="cancelSchedule(${s.id})">Cancel</button>
        </div>
      </div>
    </div>`;
}

/* ═══════════════════════════════════════════════════════
   STRIP STATS
═══════════════════════════════════════════════════════ */
function updateStrip() {
  const active    = state.schedules.filter(s => s.status === 'active');
  const totalSaved = state.schedules.reduce((a, s) => a + (s.total_saved || 0), 0);

  const upcoming  = active
    .filter(s => s.next_booking_date)
    .sort((a, b) => new Date(a.next_booking_date) - new Date(b.next_booking_date))[0];

  document.getElementById('totalSaved').textContent  = sfFmt(totalSaved.toLocaleString());
  document.getElementById('activeCount').textContent = active.length;
  document.getElementById('nextBilling').textContent = upcoming
    ? new Date(upcoming.next_booking_date).toLocaleDateString('en-PH', { month: 'short', day: 'numeric' })
    : '—';
}

/* ═══════════════════════════════════════════════════════
   SUGGESTIONS
═══════════════════════════════════════════════════════ */
function renderSuggestions() {
  const el = document.getElementById('suggestScroll');
  if (!el) return;
  el.innerHTML = SUGGESTIONS.map(s => `
    <div class="suggest-card" onclick="quickAdd('${s.service}','${s.frequency}')">
      <div class="suggest-icon">${SVC_META[s.service]?.icon || 'settings'}</div>
      <div class="suggest-name">${s.label}</div>
      <div class="suggest-price">${sfFmt(s.price.toLocaleString())}/visit</div>
      <div class="suggest-freq">Save ${(s.saving_amt ? sfFmt(s.saving_amt)+'/'+s.saving_unit : s.saving || '')}</div>
    </div>`).join('');
}

function quickAdd(service, frequency) {
  document.getElementById('drawerService').value = service;
  selectFreqByVal(frequency);
  updateEstimate();
  openDrawer();
}

/* ═══════════════════════════════════════════════════════
   FREQUENCY SELECTION
═══════════════════════════════════════════════════════ */
function selectFreq(el, freq) {
  document.querySelectorAll('.freq-card').forEach(c => c.classList.remove('selected'));
  el.classList.add('selected');
  state.selFreq = freq;
  updateEstimate();
}

function selectFreqByVal(freq) {
  state.selFreq = freq;
  document.querySelectorAll('.freq-card').forEach(c => {
    c.classList.toggle('selected', c.dataset.freq === freq);
  });
}

/* ═══════════════════════════════════════════════════════
   PRICE ESTIMATE
═══════════════════════════════════════════════════════ */
function updateEstimate() {
  const svc = document.getElementById('drawerService')?.value;
  if (!svc) {
    document.getElementById('estPrice').textContent  = '—';
    document.getElementById('estSaving').textContent = '—';
    return;
  }
  const base     = BASE_PRICES[svc] || 1000;
  const discount = DISCOUNTS[state.selFreq] || 0;
  const price    = Math.round(base * (1 - discount));
  const saving   = Math.round(base * discount);
  document.getElementById('estPrice').textContent  = sfFmt(price.toLocaleString());
  document.getElementById('estSaving').textContent = `-${sfFmt(saving.toLocaleString())} saved vs one-time`;
}

/* ═══════════════════════════════════════════════════════
   CREATE SCHEDULE
═══════════════════════════════════════════════════════ */
async function createSchedule() {
  const svc     = document.getElementById('drawerService')?.value;
  const date    = document.getElementById('drawerDate')?.value;
  const address = document.getElementById('drawerAddress')?.value;
  const notes   = document.getElementById('drawerNotes')?.value;

  if (!svc)     { showToast('Please select a service'); return; }
  if (!date)    { showToast('Please select a start date'); return; }
  if (!address) { showToast('Please enter your address'); return; }

  const btn = document.querySelector('#drawer .btn-primary');
  if (btn) { btn.disabled = true; btn.textContent = 'Creating…'; }

  const payload = {
    service_type: svc,
    frequency:    state.selFreq,
    start_date:   date,
    location:     address,
    notes:        notes || '',
    address:      address,
  };

  let created = false;
  try {
    const data = await apiFetch('/create', { method: 'POST', body: JSON.stringify(payload) });
    if (data?.schedule) {
      state.schedules.unshift(data.schedule);
      created = true;
    }
  } catch (_) {}

  if (!created) {
    // Demo fallback
    const meta = SVC_META[svc] || {};
    const discount = DISCOUNTS[state.selFreq] || 0;
    const base     = BASE_PRICES[svc] || 1000;
    const next = new Date(date);
    state.schedules.unshift({
      id: Date.now(), service_type: svc, frequency: state.selFreq,
      status: 'active', location: address, notes,
      next_booking_date: next.toISOString(),
      estimated_price: Math.round(base * (1 - discount)),
      total_saved: 0,
    });
  }

  renderSchedules();
  updateStrip();
  closeDrawer();
  showToast('sync Recurring plan started!');

  if (btn) { btn.disabled = false; btn.textContent = 'Start My Plan sync'; }
  // Clear form
  document.getElementById('drawerService').value = '';
  document.getElementById('drawerAddress').value = '';
  document.getElementById('drawerNotes').value   = '';
  updateEstimate();
}

/* ═══════════════════════════════════════════════════════
   PAUSE / RESUME / CANCEL
═══════════════════════════════════════════════════════ */
async function pauseSchedule(id) {
  await apiFetch('/pause', { method: 'POST', body: JSON.stringify({ schedule_id: id }) });
  updateLocal(id, { status: 'paused' });
  renderSchedules(); updateStrip();
  showToast('Plan paused');
}

async function resumeSchedule(id) {
  await apiFetch('/resume', { method: 'POST', body: JSON.stringify({ schedule_id: id }) });
  updateLocal(id, { status: 'active' });
  renderSchedules(); updateStrip();
  showToast('▶ Plan resumed');
}

async function cancelSchedule(id) {
  if (!confirm('Cancel this recurring plan? This cannot be undone.')) return;
  await apiFetch('/cancel', { method: 'POST', body: JSON.stringify({ schedule_id: id }) });
  state.schedules = state.schedules.filter(s => s.id !== id);
  renderSchedules(); updateStrip();
  showToast('check_circle Plan cancelled');
}

function updateLocal(id, patch) {
  const idx = state.schedules.findIndex(s => s.id === id);
  if (idx >= 0) state.schedules[idx] = { ...state.schedules[idx], ...patch };
}

/* ═══════════════════════════════════════════════════════
   DRAWER
═══════════════════════════════════════════════════════ */
function openDrawer() {
  document.getElementById('drawer').classList.add('open');
  document.getElementById('drawerOverlay').classList.add('open');
  document.body.style.overflow = 'hidden';
}

function closeDrawer() {
  document.getElementById('drawer').classList.remove('open');
  document.getElementById('drawerOverlay').classList.remove('open');
  document.body.style.overflow = '';
}

/* ═══════════════════════════════════════════════════════
   HELPERS
═══════════════════════════════════════════════════════ */
let _toastTimer;
function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => t.classList.remove('show'), 3000);
}


// ─── H-07: Inline handler bindings (moved from HTML for CSP compliance) ──────
// Event handlers previously written as onclick="..." in HTML are bound here
// so that script-src 'unsafe-inline' can be removed from CSP.

function elById(id) { return document.getElementById(id); }

document.addEventListener('DOMContentLoaded', function() {
  // Header buttons
  elById('backBtn') && elById('backBtn').addEventListener('click', function() { window.location.href = '/customer-dashboard.html'; });
  elById('addBtn') && elById('addBtn').addEventListener('click', function() { openDrawer(); });

  // Drawer overlay close
  elById('drawerOverlay') && elById('drawerOverlay').addEventListener('click', function(e) { closeDrawer(); });

  // Frequency cards — delegate via data-freq
  document.querySelectorAll('.freq-card[data-freq]').forEach(function(card) {
    card.addEventListener('click', function() { selectFreq(this, this.dataset.freq); });
  });

  // Drawer action buttons
  elById('createBtn') && elById('createBtn').addEventListener('click', function() { createSchedule(); });
  elById('cancelBtn') && elById('cancelBtn').addEventListener('click', function() { closeDrawer(); });
});
