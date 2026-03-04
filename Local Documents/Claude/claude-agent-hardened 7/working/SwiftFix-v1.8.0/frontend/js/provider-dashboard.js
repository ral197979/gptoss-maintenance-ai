
// ── v25.7.0 locale-aware price formatter ──────────────────────────────────
function sfFmt(amount) {
  if (window.SFLocale && window.SFLocale.fmt) return window.SFLocale.fmt(amount);
  var sym = (window.SFLocale && window.SFLocale.symbol) || '₱';
  return sym + Math.round(amount).toLocaleString();
}
function sfSym() { return (window.SFLocale && window.SFLocale.symbol) || '₱'; }
// ────────────────────────────────────────────────────────────────────────────
/* SwiftFix — provider-dashboard.js
   Full provider dashboard logic.
   API base: /api/providers  (providers_enhanced_bp)
   Auth: provider JWT stored in sessionStorage as 'sf_provider_token'
*/

/** h(str) — HTML-escape user/API-supplied strings before innerHTML injection. */
function h(str) {
  return String(str == null ? '' : str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

const API = '/api/providers';
const SVC_ICONS = {
  plumbing:'build', electrical:'bolt', cleaning:'cleaning_services', hvac:'ac_unit', painting:'palette',
  'pest-control':'shield', 'appliance-repair':'power', landscaping:'park',
  'car-maintenance':'directions_car', 'home-automation':'roofing', 'restaurant-staff':'restaurant',
  'event-staff':'festival', 'hotel-staff':'hotel', 'childcare':'child_care',
  'elderly-care':'handshake', 'healthcare-support':'local_hospital',
};

/* ── State ───────────────────────────────────────────────── */
const state = {
  token:      null,
  provider:   null,
  available:  false,
  jobs:       [],          // all fetched jobs (pending + active + done)
  stats:      {},
  activeTab:  'home',
  pollTimer:  null,
  selectedDay: null,       // for schedule tab
};

/* ══════════════════════════════════════════════════════════
   BOOT
══════════════════════════════════════════════════════════ */
document.addEventListener('DOMContentLoaded', async () => {
  // Greeting
  const h = new Date().getHours();
  document.getElementById('greetingText').textContent =
    h < 12 ? 'Good morning,' : h < 17 ? 'Good afternoon,' : 'Good evening,';

  // Auth
  state.token = sessionStorage.getItem('sf_provider_token') ||
                localStorage.getItem('sf_provider_token');
  if (!state.token) {
    // No token — load demo data so the UI is visible
    loadDemoData();
    return;
  }

  // G2: initialise push notifications
  if (window.SwiftPush) window.SwiftPush.init(state.token, 'provider');

  await loadDashboard();
  buildWeekStrip();
  startPolling();
});

/* ══════════════════════════════════════════════════════════
   API HELPERS
══════════════════════════════════════════════════════════ */
async function apiFetch(path, opts = {}) {
  let res;
  try {
    res = await fetch(`${API}${path}`, {
      ...opts,
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${state.token}`,
        ...(opts.headers || {}),
      },
    });
  } catch (_) { return null; }
  if (res.status === 401) { logout(); return null; }
  return res.json();
}

/* ══════════════════════════════════════════════════════════
   DASHBOARD LOAD
══════════════════════════════════════════════════════════ */
async function loadDashboard() {
  try {
    const [dashData, availData, myJobs, newJobs] = await Promise.all([
      apiFetch('/dashboard'),
      apiFetch('/availability'),
      apiFetch('/requests/my-jobs'),
      apiFetch('/requests/available'),
    ]);

    if (dashData) applyDashboard(dashData);
    if (myJobs?.requests)  mergeJobs(myJobs.requests,  'mine');
    if (newJobs?.requests) mergeJobs(newJobs.requests, 'available');

    renderAll();
  } catch (e) {
    loadDemoData();
  }
}

function applyDashboard(data) {
  const p    = data.provider || {};
  const s    = data.statistics || {};
  state.provider  = p;
  state.stats     = s;
  state.available = p.is_available || false;

  // Header
  const name = p.name || p.full_name || 'Provider';
  document.getElementById('providerName').textContent = name;
  document.getElementById('ratingVal').textContent =
    s.rating ? s.rating.toFixed(1) : '—';

  // Availability toggle
  updateAvailUI(state.available);

  // Stat strip
  const fmt = sfFmt;
  document.getElementById('statEarnings').textContent = fmt(s.total_earnings || 0);
  document.getElementById('statActive').textContent   = s.active_requests  || 0;
  document.getElementById('statPending').textContent  = s.pending_requests || 0;
  document.getElementById('statDone').textContent     = s.completed_requests || 0;

  // Earnings panel
  document.getElementById('earnTotal').textContent   = sfFmt(Math.round(s.total_earnings || 0).toLocaleString());
  document.getElementById('earnJobs').textContent    = s.completed_requests || 0;
  document.getElementById('earnRating').textContent  = s.rating ? `${s.rating.toFixed(1)} ⭐` : '—';
  const avg = s.completed_requests > 0 ? Math.round((s.total_earnings||0) / s.completed_requests) : 0;
  document.getElementById('earnAvg').textContent     = avg ? sfFmt(avg.toLocaleString()) : '—';
  document.getElementById('pendingPayout').textContent = sfFmt(Math.round((s.total_earnings||0)*0.1).toLocaleString());

  const now = new Date();
  document.getElementById('earnPeriod').textContent =
    `${now.toLocaleString('default',{month:'long'})} ${now.getFullYear()} · Week ${Math.ceil(now.getDate()/7)}`;

  // Profile panel
  document.getElementById('profileAvatar').textContent = (name[0]||'P').toUpperCase();
  document.getElementById('profileName').textContent   = name;
  document.getElementById('profileServices').textContent =
    (p.services || []).join(' · ') || 'General Services';
  document.getElementById('providerRate').textContent  =
    p.hourly_rate ? sfFmt(p.hourly_rate)+'/hr' : sfFmt(500)+' – '+sfFmt(2500)+'/job';

  const skills = document.getElementById('skillsList');
  skills.innerHTML = (p.services || []).map(s =>
    `<span class="skill-chip">${SVC_ICONS[s]||'settings'} ${h(capFirst(s.replace(/-/g,' ')))}</span>`
  ).join('');
}

/* ══════════════════════════════════════════════════════════
   JOBS
══════════════════════════════════════════════════════════ */
function mergeJobs(incoming, source) {
  incoming.forEach(j => {
    j._source = source;
    const idx = state.jobs.findIndex(x => x.id === j.id);
    if (idx >= 0) state.jobs[idx] = j;
    else state.jobs.push(j);
  });
}

function renderAll() {
  renderHomeJobs();
  renderAllJobs();
  renderEarningsHistory();
  renderScheduleSlots(state.selectedDay || new Date());
  updateBadges();
}

function jobCard(job, context) {
  const icon      = SVC_ICONS[job.service_type] || 'settings';
  const isPending = job.status === 'pending' && job._source === 'available';
  const isActive  = job.status === 'in_progress' || job.status === 'accepted';
  const isDone    = job.status === 'completed';
  const isUrgent  = job.urgency === 'urgent' || job.urgency === 'emergency';

  const cardCls = `job-card${isActive?' in-progress':''}${isUrgent&&!isActive?' urgent':''}`;

  const dt    = job.scheduled_time ? new Date(job.scheduled_time) : null;
  const dtStr = dt ? dt.toLocaleDateString('en-PH',{month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'}) : 'Flexible';

  const statusLabel = {
    pending:'New Request', accepted:'Accepted', in_progress:'In Progress',
    completed:'Completed', cancelled:'Cancelled',
  }[job.status] || job.status;

  const statusCls = {
    pending:'s-new', accepted:'s-active', in_progress:'s-active',
    completed:'s-done', cancelled:'s-urgent',
  }[job.status] || 's-new';

  let progressBar = '';
  if (isActive) {
    progressBar = `<div class="job-progress"><div class="job-progress-fill" style="width:40%"></div></div>`;
  }

  let btns = '';
  if (isPending) {
    btns = `
      <button class="jbtn decline" onclick="declineJob(${job.id},this)">Decline</button>
      <button class="jbtn accept"  onclick="acceptJob(${job.id},this)">Accept</button>`;
  } else if (job.status === 'accepted') {
    btns = `
      <button class="jbtn call" onclick="callCustomer('${h(job.customer_phone||'')}')">
        <svg viewBox="0 0 24 24"><path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07A19.5 19.5 0 0 1 4.69 12 19.79 19.79 0 0 1 1.61 3.41 2 2 0 0 1 3.6 1.22h3a2 2 0 0 1 2 1.72c.127.96.361 1.903.7 2.81a2 2 0 0 1-.45 2.11L7.91 8.1a16 16 0 0 0 6 6l.91-.91a2 2 0 0 1 2.11-.45c.907.339 1.85.573 2.81.7A2 2 0 0 1 21.73 16h.19z"/></svg>
        Call
      </button>
      <button class="jbtn start" onclick="startJob(${job.id},this)">Start Job</button>`;
  } else if (job.status === 'in_progress') {
    btns = `
      <button class="jbtn call" onclick="callCustomer('${h(job.customer_phone||'')}')">
        <svg viewBox="0 0 24 24"><path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07A19.5 19.5 0 0 1 4.69 12 19.79 19.79 0 0 1 1.61 3.41 2 2 0 0 1 3.6 1.22h3a2 2 0 0 1 2 1.72c.127.96.361 1.903.7 2.81a2 2 0 0 1-.45 2.11L7.91 8.1a16 16 0 0 0 6 6l.91-.91a2 2 0 0 1 2.11-.45c.907.339 1.85.573 2.81.7A2 2 0 0 1 21.73 16h.19z"/></svg>
        Call
      </button>
      <button class="jbtn complete" onclick="completeJob(${job.id},this)">Mark Done check</button>`;
  }

  return `
    <div class="${cardCls}" id="job-${job.id}">
      <div class="job-top">
        <div class="job-svc-icon">${icon}</div>
        <div class="job-meta">
          <div class="job-title">${h(job.service_type ? capFirst(job.service_type.replace(/-/g,' ')) : 'Service')}</div>
          <div class="job-sub">${h(job.customer_name || 'Customer')} · ${h(job.location || 'Location TBD')}</div>
        </div>
        <div class="job-price">${sfFmt(Math.round(job.total_price||job.price||0))}</div>
      </div>
      <div class="job-details">
        <div class="job-detail"><svg viewBox="0 0 24 24"><path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/></svg>${h(job.location||'TBD')}</div>
        <div class="job-detail"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>${dtStr}</div>
        ${isUrgent ? `<div class="job-detail" style="color:var(--amber);font-weight:700">bolt Urgent</div>` : ''}
      </div>
      ${progressBar}
      <div class="job-footer">
        <div class="job-status ${statusCls}">
          <span class="status-pip"></span>${statusLabel}
        </div>
        <div class="job-btns">${btns}</div>
      </div>
    </div>`;
}

function renderHomeJobs() {
  const available = state.jobs.filter(j => j.status === 'pending' && j._source === 'available');
  const active    = state.jobs.filter(j => ['accepted','in_progress'].includes(j.status));

  const newEl  = document.getElementById('newJobsList');
  const actEl  = document.getElementById('activeJobsList');

  newEl.innerHTML = available.length
    ? available.slice(0,3).map(j => jobCard(j,'home')).join('')
    : `<div class="empty"><div class="empty-icon">mail</div><div class="empty-title">No new requests</div><div class="empty-sub">New jobs for your skills will appear here</div></div>`;

  actEl.innerHTML = active.length
    ? active.map(j => jobCard(j,'home')).join('')
    : `<div class="empty"><div class="empty-icon">bolt</div><div class="empty-title">No active jobs</div><div class="empty-sub">Accept a request to get started</div></div>`;
}

function renderAllJobs() {
  const el = document.getElementById('allJobsList');
  if (!state.jobs.length) {
    el.innerHTML = `<div class="empty"><div class="empty-icon">assignment</div><div class="empty-title">No jobs yet</div><div class="empty-sub">Your job history will appear here</div></div>`;
    return;
  }
  const sorted = [...state.jobs].sort((a,b) => {
    const ord = {in_progress:0,accepted:1,pending:2,completed:3,cancelled:4};
    return (ord[a.status]||5) - (ord[b.status]||5);
  });
  el.innerHTML = sorted.map(j => jobCard(j,'all')).join('');
}

function updateBadges() {
  const n = state.jobs.filter(j => j.status === 'pending' && j._source === 'available').length;
  const badge1 = document.getElementById('pendingBadge');
  const badge2 = document.getElementById('navBadge');
  const notif  = document.getElementById('notifDot');
  if (n > 0) {
    badge1.textContent = n; badge1.style.display = 'inline-block';
    badge2.textContent = n; badge2.style.display = 'flex';
    notif.style.display = 'block';
  } else {
    badge1.style.display = 'none';
    badge2.style.display = 'none';
    notif.style.display  = 'none';
  }
}

/* ══════════════════════════════════════════════════════════
   JOB ACTIONS
══════════════════════════════════════════════════════════ */
async function acceptJob(id, btn) {
  btn.disabled = true; btn.textContent = '…';
  const data = await apiFetch(`/requests/${id}/accept`, { method: 'POST' });
  if (data?.request) {
    updateJobInState(data.request);
    renderAll();
    showToast('check_circle Job accepted! Customer notified.');
  } else {
    showToast('Failed to accept — try again');
    btn.disabled = false; btn.textContent = 'Accept';
  }
}

async function declineJob(id, btn) {
  btn.disabled = true; btn.textContent = '…';
  const data = await apiFetch(`/requests/${id}/decline`, { method: 'POST' });
  if (data) {
    state.jobs = state.jobs.filter(j => j.id !== id);
    renderAll();
    showToast('Job declined');
  } else {
    btn.disabled = false; btn.textContent = 'Decline';
  }
}

async function startJob(id, btn) {
  btn.disabled = true; btn.textContent = '…';
  const data = await apiFetch(`/requests/${id}/start`, { method: 'POST' });
  if (data?.request) {
    updateJobInState(data.request);
    renderAll();
    showToast('rocket_launch Job started! Timer running.');
  } else {
    // Demo fallback
    const job = state.jobs.find(j => j.id === id);
    if (job) { job.status = 'in_progress'; renderAll(); }
    showToast('rocket_launch Job started!');
  }
}

async function completeJob(id, btn) {
  btn.disabled = true; btn.textContent = '…';
  const data = await apiFetch(`/requests/${id}/complete`, { method: 'POST' });
  if (data?.request) {
    updateJobInState(data.request);
    renderAll();
    showToast('Job completed! Payment processing.');
  } else {
    const job = state.jobs.find(j => j.id === id);
    if (job) { job.status = 'completed'; renderAll(); }
    showToast('Job marked complete!');
  }
}

function updateJobInState(updated) {
  const idx = state.jobs.findIndex(j => j.id === updated.id);
  if (idx >= 0) state.jobs[idx] = { ...state.jobs[idx], ...updated };
}

function callCustomer(phone) {
  if (phone) window.location.href = `tel:${phone}`;
  else showToast('Customer phone not available');
}

/* ══════════════════════════════════════════════════════════
   AVAILABILITY TOGGLE
══════════════════════════════════════════════════════════ */
async function toggleAvailability() {
  const next = !state.available;
  updateAvailUI(next); // optimistic
  try {
    const data = await apiFetch('/availability', {
      method: 'POST',
      body: JSON.stringify({ is_available: next }),
    });
    if (data) {
      state.available = next;
      showToast(next ? 'check_circle You are now online' : 'pause_circle You are now offline');
    } else {
      updateAvailUI(state.available); // revert
    }
  } catch (_) {
    state.available = next; // demo
    showToast(next ? 'check_circle Online' : 'pause_circle Offline');
  }
}

function updateAvailUI(online) {
  const pip   = document.getElementById('availPip');
  const label = document.getElementById('availLabel');
  const ring  = document.getElementById('onlineRing');
  pip.classList.toggle('on', online);
  label.textContent = online ? 'Online ·  Tap to go offline' : 'Offline · Tap to go online';
  if (ring) ring.style.display = online ? 'block' : 'none';
}

/* ══════════════════════════════════════════════════════════
   EARNINGS HISTORY
══════════════════════════════════════════════════════════ */
function renderEarningsHistory() {
  const completed = state.jobs.filter(j => j.status === 'completed');
  const el = document.getElementById('earningsHistory');
  if (!completed.length) {
    el.innerHTML = `<div class="empty"><div class="empty-icon">credit_card</div><div class="empty-title">No completed jobs yet</div><div class="empty-sub">Completed job payments appear here</div></div>`;
    return;
  }
  el.innerHTML = completed.slice(0,10).map(j => {
    const icon = SVC_ICONS[j.service_type] || 'settings';
    const dt   = j.updated_at ? new Date(j.updated_at).toLocaleDateString('en-PH',{month:'short',day:'numeric'}) : 'Recent';
    const amt  = Math.round((j.total_price||j.price||0) * 0.87); // after 13% commission
    return `
      <div class="history-row">
        <div class="hist-icon">${icon}</div>
        <div class="hist-info">
          <div class="hist-title">${h(capFirst((j.service_type||'service').replace(/-/g,' ')))} — ${h(j.customer_name||'Customer')}</div>
          <div class="hist-date">${dt} · after 13% platform fee</div>
        </div>
        <div class="hist-amt">+${sfFmt(amt)}</div>
      </div>`;
  }).join('');
}

/* ══════════════════════════════════════════════════════════
   SCHEDULE
══════════════════════════════════════════════════════════ */
function buildWeekStrip() {
  const strip = document.getElementById('weekStrip');
  const today = new Date();
  const days  = ['Sun','Mon','Tue','Wed','Thu','Fri','Sat'];
  let html    = '';

  // Show today ± 3 days (7 days total)
  for (let i = -1; i <= 5; i++) {
    const d = new Date(today);
    d.setDate(today.getDate() + i);
    const isToday   = i === 0;
    const hasJob    = state.jobs.some(j => {
      if (!j.scheduled_time) return false;
      const jd = new Date(j.scheduled_time);
      return jd.toDateString() === d.toDateString();
    });
    const cls = `day-btn${isToday?' today':''}${hasJob&&!isToday?' has-job':''}${isToday?' selected':''}`;
    html += `<div class="${cls}" onclick="selectDay(this, ${d.getTime()})">
      <span class="day-name">${days[d.getDay()]}</span>
      <span class="day-num">${d.getDate()}</span>
      ${hasJob ? '<span class="day-dot"></span>' : ''}
    </div>`;
  }
  strip.innerHTML = html;
  state.selectedDay = today;
}

function selectDay(el, ts) {
  document.querySelectorAll('.day-btn').forEach(b => b.classList.remove('selected'));
  el.classList.add('selected');
  const d = new Date(ts);
  state.selectedDay = d;
  renderScheduleSlots(d);
}

function renderScheduleSlots(day) {
  const el   = document.getElementById('scheduleSlots');
  const jobs = state.jobs.filter(j => {
    if (!j.scheduled_time) return false;
    return new Date(j.scheduled_time).toDateString() === day.toDateString();
  });

  if (!jobs.length) {
    el.innerHTML = `<div class="empty"><div class="empty-icon">event</div><div class="empty-title">No jobs scheduled</div><div class="empty-sub">You're free on ${day.toLocaleDateString('en-PH',{weekday:'long',month:'long',day:'numeric'})}</div></div>`;
    return;
  }

  const sorted = [...jobs].sort((a,b) => new Date(a.scheduled_time) - new Date(b.scheduled_time));
  el.innerHTML = sorted.map(j => {
    const t    = new Date(j.scheduled_time);
    const time = t.toLocaleTimeString('en-PH',{hour:'2-digit',minute:'2-digit',hour12:true});
    const barCls = j.status === 'in_progress' ? 'active' : j.status === 'pending' ? 'pending' : 'active';
    return `
      <div class="sched-slot">
        <div class="sched-time">${time}</div>
        <div class="sched-bar ${barCls}"></div>
        <div class="sched-info">
          <div class="sched-job">${capFirst((j.service_type||'Service').replace(/-/g,' '))} · ${h(j.customer_name||'Customer')}</div>
          <div class="sched-loc">location_on ${h(j.location||'Location TBD')} · ${sfFmt(Math.round(j.total_price||0))}</div>
        </div>
      </div>`;
  }).join('');
}

/* ══════════════════════════════════════════════════════════
   TAB SWITCHING
══════════════════════════════════════════════════════════ */
function switchTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === tab));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.toggle('active', n.dataset.nav === tab));

  const panels = ['home','jobs','earnings','schedule','profile'];
  panels.forEach(p => {
    const el = document.getElementById(`panel-${p}`);
    if (el) el.style.display = p === tab ? 'block' : 'none';
  });

  // Re-render active panel
  if (tab === 'schedule') buildWeekStrip();
  if (tab === 'earnings') renderEarningsHistory();

  // Scroll to top
  document.getElementById('scrollBody')?.scrollTo({ top: 0, behavior: 'smooth' });
}

/* ══════════════════════════════════════════════════════════
   NEW JOB BANNER
══════════════════════════════════════════════════════════ */
function showNewJobBanner(job) {
  const icon = SVC_ICONS[job.service_type] || 'settings';
  document.getElementById('bannerTitle').textContent = `${icon} New ${capFirst((job.service_type||'').replace(/-/g,' '))} request!`;
  document.getElementById('bannerSub').textContent   = `${sfFmt(Math.round(job.total_price||0))} · ${job.location||''}`;
  document.getElementById('newJobBanner').classList.add('show');
  setTimeout(hideBanner, 6000);
}
function hideBanner() {
  document.getElementById('newJobBanner').classList.remove('show');
}

function showNotifications() {
  const n = state.jobs.filter(j => j.status === 'pending' && j._source === 'available').length;
  showToast(n > 0 ? `${n} new job request${n>1?'s':''} waiting` : 'No new notifications');
}

/* ══════════════════════════════════════════════════════════
   POLLING — check for new jobs every 30s
══════════════════════════════════════════════════════════ */
function startPolling() {
  state.pollTimer = setInterval(async () => {
    if (!state.token) return;
    try {
      const data = await apiFetch('/requests/available');
      if (!data?.requests) return;
      const prevIds = new Set(state.jobs.filter(j=>j._source==='available').map(j=>j.id));
      let hasNew = false;
      data.requests.forEach(j => {
        if (!prevIds.has(j.id)) { hasNew = true; showNewJobBanner(j); }
      });
      mergeJobs(data.requests, 'available');
      if (hasNew) renderAll();
    } catch (_) {}
  }, 30_000);
}

/* ══════════════════════════════════════════════════════════
   DEMO DATA (shown when no auth token)
══════════════════════════════════════════════════════════ */
function loadDemoData() {
  const now = new Date();
  const soon = new Date(now.getTime() + 2*3600000);

  state.provider = { name: 'Juan dela Cruz', services: ['plumbing','electrical'], rating: 4.8, is_available: true };
  state.available = true;
  state.stats = { total_earnings: 28450, active_requests: 2, pending_requests: 3, completed_requests: 47, rating: 4.8 };
  state.jobs = [
    { id:1, service_type:'plumbing',   status:'pending',     _source:'available', customer_name:'Maria Santos', location:'BGC, Taguig',      total_price:1200, scheduled_time: soon.toISOString(),           urgency:'standard', customer_phone:'+639171234567' },
    { id:2, service_type:'electrical',  status:'pending',     _source:'available', customer_name:'Jose Reyes',   location:'Makati CBD',        total_price:850,  scheduled_time: null,                          urgency:'urgent',   customer_phone:'+639181234567' },
    { id:3, service_type:'plumbing',   status:'in_progress', _source:'mine',      customer_name:'Ana Gonzalez', location:'Quezon City',       total_price:1500, scheduled_time: now.toISOString(),            urgency:'standard', customer_phone:'+639191234567' },
    { id:4, service_type:'electrical',  status:'completed',   _source:'mine',      customer_name:'Pedro Cruz',   location:'Pasig City',        total_price:950,  scheduled_time: new Date(now-86400000).toISOString(), urgency:'standard', updated_at: new Date(now-82800000).toISOString() },
    { id:5, service_type:'plumbing',   status:'completed',   _source:'mine',      customer_name:'Rosa Mendoza', location:'Mandaluyong',       total_price:780,  scheduled_time: new Date(now-172800000).toISOString(), urgency:'standard', updated_at: new Date(now-169200000).toISOString() },
  ];

  document.getElementById('providerName').textContent = 'Juan dela Cruz';
  document.getElementById('ratingVal').textContent    = '4.8';
  document.getElementById('statEarnings').textContent = sfFmt(28500);
  document.getElementById('statActive').textContent   = '2';
  document.getElementById('statPending').textContent  = '3';
  document.getElementById('statDone').textContent     = '47';
  document.getElementById('earnTotal').textContent    = sfFmt(28450);
  document.getElementById('earnJobs').textContent     = '47';
  document.getElementById('earnAvg').textContent      = sfFmt(605);
  document.getElementById('earnRating').textContent   = '4.8 ⭐';
  document.getElementById('pendingPayout').textContent= sfFmt(3700);
  document.getElementById('earnPeriod').textContent   = `${now.toLocaleString('default',{month:'long'})} ${now.getFullYear()} · Demo Mode`;
  document.getElementById('profileAvatar').textContent = 'J';
  document.getElementById('profileName').textContent  = 'Juan dela Cruz';
  document.getElementById('profileServices').textContent = 'Plumbing · Electrical';
  document.getElementById('skillsList').innerHTML     = '<span class="skill-chip">build Plumbing</span><span class="skill-chip">bolt Electrical</span>';
  document.getElementById('providerRate').textContent = sfFmt(600)+' – '+sfFmt(1500)+'/job';

  updateAvailUI(true);
  renderAll();
  buildWeekStrip();
  setTimeout(() => showToast(' Demo mode — login to see live data'), 800);
}

/* ══════════════════════════════════════════════════════════
   AUTH
══════════════════════════════════════════════════════════ */
function logout() {
  sessionStorage.removeItem('sf_provider_token');
  localStorage.removeItem('sf_provider_token');
  clearInterval(state.pollTimer);
  window.location.href = '/provider-login.html';
}

/* ══════════════════════════════════════════════════════════
   HELPERS
══════════════════════════════════════════════════════════ */
function capFirst(s) { return s ? s[0].toUpperCase() + s.slice(1) : ''; }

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
  elById('notifBtn') && elById('notifBtn').addEventListener('click', function() { showNotifications(); });
  elById('profileHdrBtn') && elById('profileHdrBtn').addEventListener('click', function() { switchTab('profile'); });
  elById('availToggle') && elById('availToggle').addEventListener('click', function(e) { toggleAvailability(); });

  // Tab bar — delegate via data-tab
  document.querySelectorAll('.tab[data-tab]').forEach(function(t) {
    t.addEventListener('click', function() { switchTab(this.dataset.tab); });
  });

  // Bottom nav bar — delegate via data-nav
  document.querySelectorAll('.nav-item[data-nav]').forEach(function(n) {
    n.addEventListener('click', function() { switchTab(this.dataset.nav); });
  });

  // Stat cells navigate to tabs
  document.querySelectorAll('.stat-cell[data-nav-tab]').forEach(function(s) {
    s.addEventListener('click', function() { switchTab(this.dataset.navTab); });
  });

  // Payout cards
  document.querySelectorAll('.payout-card[data-action]').forEach(function(c) {
    c.addEventListener('click', function() {
      var msgs = { 'payout-settings': 'Payout settings coming soon', 'instant-withdrawal': 'Instant withdrawal coming soon' };
      showToast(msgs[this.dataset.action] || 'Coming soon');
    });
  });
  elById('payoutEditBtn') && elById('payoutEditBtn').addEventListener('click', function() { showToast('Payout settings coming soon'); });

  // Schedule
  elById('monthViewBtn') && elById('monthViewBtn').addEventListener('click', function() { showToast('Month view coming soon'); });

  // Profile rows
  document.querySelectorAll('.profile-row[data-action]').forEach(function(r) {
    r.addEventListener('click', function() {
      var action = this.dataset.action;
      if (action === 'logout') { logout(); return; }
      var msgs = { 'edit-profile': 'Edit profile coming soon', 'verification': 'Verification coming soon', 'service-area': 'Service area coming soon', 'rate-settings': 'Rate settings coming soon' };
      showToast(msgs[action] || 'Coming soon');
    });
  });

  // Banner CTA
  elById('bannerCta') && elById('bannerCta').addEventListener('click', function() { switchTab('jobs'); hideBanner(); });
});
