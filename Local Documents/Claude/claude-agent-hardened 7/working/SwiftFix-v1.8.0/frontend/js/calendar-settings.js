/* SwiftFix — calendar-settings.js  (H1: extracted from calendar-settings.html) */
/* ════════════════════════════════════════════════════════════════════════
   STATE
════════════════════════════════════════════════════════════════════════ */
const API = '/api';
let state = {
  token: null,
  user: null,
  google: null,   // CalendarToken object or null
  outlook: null,
  prefs: {
    autoSync: true, reminder1h: true, reminder15m: true, providerContact: false,
  },
};

/** SEC: HTML-escape untrusted strings before innerHTML interpolation. */
function h(s) { var d = document.createElement('div'); d.textContent = s; return d.innerHTML; }

/* ════════════════════════════════════════════════════════════════════════
   BOOT
════════════════════════════════════════════════════════════════════════ */
document.addEventListener('DOMContentLoaded', async () => {
  state.token = sessionStorage.getItem('sf_token');
  try { state.user = JSON.parse(sessionStorage.getItem('sf_user')); } catch(_) {}
  if (!state.token) { window.location.href = '/?auth=1'; return; }

  loadPrefs();
  handleOAuthReturn();   // check ?calendar=connected|error in URL
  await loadCalendarStatus();
  await loadSyncedEvents();
});

/* ════════════════════════════════════════════════════════════════════════
   HANDLE OAUTH RETURN (Google redirects back here after auth)
════════════════════════════════════════════════════════════════════════ */
function handleOAuthReturn() {
  const params = new URLSearchParams(window.location.search);
  const result   = params.get('calendar');
  const provider = params.get('provider');
  const reason   = params.get('reason');

  if (result === 'connected') {
    const name = provider === 'google' ? 'Google Calendar' : 'Outlook Calendar';
    document.getElementById('connectSuccessMsg').textContent = `check_circle ${name} connected successfully!`;
    document.getElementById('connectSuccessBanner').style.display = 'flex';
    setTimeout(() => { document.getElementById('connectSuccessBanner').style.display = 'none'; }, 6000);
    // Clean up URL
    window.history.replaceState({}, '', window.location.pathname);
  } else if (result === 'error') {
    const msg = reason === 'state_mismatch'
      ? 'Security check failed. Please try connecting again.'
      : reason === 'token_exchange'
      ? 'Could not exchange the auth code. Please try again.'
      : `Connection failed: ${reason || 'unknown error'}`;
    document.getElementById('connectErrorMsg').textContent = msg;
    document.getElementById('connectErrorBanner').style.display = 'flex';
    window.history.replaceState({}, '', window.location.pathname);
  }
}

/* ════════════════════════════════════════════════════════════════════════
   LOAD STATUS
════════════════════════════════════════════════════════════════════════ */
async function loadCalendarStatus() {
  try {
    const res = await fetch(`${API}/calendar/status`, {
      headers: { 'Authorization': `Bearer ${state.token}` }
    });
    if (!res.ok) throw new Error();
    const data = await res.json();
    const cals = data.calendars || [];
    state.google  = cals.find(c => c.provider === 'google')  || null;
    state.outlook = cals.find(c => c.provider === 'outlook') || null;
  } catch(_) {
    // Not connected or API unavailable — default to not connected
    state.google = null;
    state.outlook = null;
  }
  renderGoogleCard();
  renderOutlookCard();
  updateSyncSection();
}

/* ════════════════════════════════════════════════════════════════════════
   RENDER CARDS
════════════════════════════════════════════════════════════════════════ */
function renderGoogleCard() {
  const g = state.google;
  const card    = document.getElementById('googleCard');
  const badge   = document.getElementById('googleBadge');
  const actions = document.getElementById('googleActions');

  if (g && g.is_active) {
    card.classList.add('connected');
    badge.textContent = 'Connected';
    badge.className = 'cal-status-badge on';
    setTxt('googleEmail', g.calendar_email || '—');
    setTxt('googleLastSync', g.last_synced_at ? relTime(g.last_synced_at) : 'Never');

    if (g.sync_error) {
      document.getElementById('googleErrorRow').style.display = 'flex';
      setTxt('googleError', g.sync_error);
    }

    actions.innerHTML = `
      <button class="btn-connect sync" onclick="syncAllBookings()">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><polyline points="23 4 23 10 17 10"/><polyline points="1 20 1 14 7 14"/><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/></svg>
        Sync Now
      </button>
      <button class="btn-connect disconnect" onclick="disconnectGoogle()">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
        Disconnect
      </button>`;
  } else {
    card.classList.remove('connected');
    badge.textContent = 'Not connected';
    badge.className = 'cal-status-badge off';
    actions.innerHTML = `
      <button class="btn-connect google" onclick="connectGoogle()">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>
        Connect Google Calendar
      </button>`;
  }
}

function renderOutlookCard() {
  const o = state.outlook;
  const card    = document.getElementById('outlookCard');
  const badge   = document.getElementById('outlookBadge');
  const actions = document.getElementById('outlookActions');

  if (o && o.is_active) {
    card.classList.add('connected');
    badge.textContent = 'Connected';
    badge.className = 'cal-status-badge on';
    setTxt('outlookEmail', o.calendar_email || '—');
    setTxt('outlookLastSync', o.last_synced_at ? relTime(o.last_synced_at) : 'Never');
    actions.innerHTML = `
      <button class="btn-connect sync" onclick="syncAllBookings()">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><polyline points="23 4 23 10 17 10"/><polyline points="1 20 1 14 7 14"/><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/></svg>
        Sync Now
      </button>
      <button class="btn-connect disconnect" onclick="disconnectOutlook()">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
        Disconnect
      </button>`;
  } else {
    card.classList.remove('connected');
    badge.textContent = 'Coming in D2';
    badge.className = 'cal-status-badge off';
    actions.innerHTML = `
      <button class="btn-connect outlook" onclick="connectOutlook()">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>
        Connect Outlook Calendar
      </button>`;
  }
}

function updateSyncSection() {
  const hasAny = (state.google && state.google.is_active) || (state.outlook && state.outlook.is_active);
  document.getElementById('syncSection').style.display = hasAny ? 'block' : 'none';
}

/* ════════════════════════════════════════════════════════════════════════
   CONNECT / DISCONNECT
════════════════════════════════════════════════════════════════════════ */
async function connectGoogle() {
  const btn = document.querySelector('#googleCard .btn-connect.google');
  if (btn) { btn.disabled = true; btn.textContent = 'Redirecting…'; }

  try {
    // Check if backend has Google configured
    const res = await fetch(`${API}/calendar/google/auth`, {
      headers: { 'Authorization': `Bearer ${state.token}` },
      redirect: 'manual'   // don't follow — just check the response
    });

    if (res.type === 'opaqueredirect' || res.status === 302 || res.url) {
      // Backend is configured → follow the real redirect
      window.location.href = `${API}/calendar/google/auth`;
      return;
    }

    // Check if demo_mode (no GOOGLE_CLIENT_ID configured)
    const data = await res.json().catch(() => ({}));
    if (data.demo_mode) {
      // Show demo mode message and simulate a connection
      showToast('Demo mode: Google OAuth not configured yet.');
      simulateDemoConnect('google');
      return;
    }

    window.location.href = `${API}/calendar/google/auth`;
  } catch(_) {
    // Fallback — try direct redirect (browser will handle OAuth normally)
    window.location.href = `${API}/calendar/google/auth`;
  }
}

function connectOutlook() {
  showToast('Outlook Calendar integration coming in the next update! calendar_today');
}

async function disconnectGoogle() {
  if (!confirm('Disconnect Google Calendar? Existing events in your calendar will not be deleted.')) return;
  try {
    const res = await fetch(`${API}/calendar/google/disconnect`, {
      method: 'DELETE',
      headers: { 'Authorization': `Bearer ${state.token}` }
    });
    if (!res.ok) throw new Error();
  } catch(_) {}

  state.google = null;
  renderGoogleCard();
  updateSyncSection();
  showToast('Google Calendar disconnected.');
}

function disconnectOutlook() {
  showToast('Outlook not connected yet.');
}

/* Demo mode: simulate a connected calendar for staging */
function simulateDemoConnect(provider) {
  const demo = {
    provider,
    is_active: true,
    calendar_email: state.user?.email || 'demo@gmail.com',
    last_synced_at: null,
    sync_error: null,
  };
  if (provider === 'google') {
    state.google = demo;
    renderGoogleCard();
    document.getElementById('connectSuccessMsg').textContent = 'check_circle Google Calendar connected (demo mode)';
    document.getElementById('connectSuccessBanner').style.display = 'flex';
  }
  updateSyncSection();
}

/* ════════════════════════════════════════════════════════════════════════
   SYNC
════════════════════════════════════════════════════════════════════════ */
async function syncAllBookings() {
  const btn = document.getElementById('syncAllBtn');
  if (btn) { btn.disabled = true; btn.textContent = 'Syncing…'; }

  try {
    const res = await fetch(`${API}/calendar/sync/all`, {
      method: 'POST',
      headers: { 'Authorization': `Bearer ${state.token}`, 'Content-Type': 'application/json' }
    });
    const data = await res.json();
    const count = data.synced_count || 0;

    document.getElementById('syncBannerText').textContent =
      count > 0 ? `Synced ${count} booking${count !== 1 ? 's' : ''} to your calendar` : 'Calendar is up to date';
    document.getElementById('syncBanner').classList.add('show');

    if (state.google) {
      state.google.last_synced_at = new Date().toISOString();
      renderGoogleCard();
    }
    await loadSyncedEvents();
    showToast('Sync complete! check_circle');
  } catch(_) {
    showToast('Sync failed — please try again.');
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Sync All Active Bookings'; }
  }
}

/* ════════════════════════════════════════════════════════════════════════
   SYNCED EVENTS
════════════════════════════════════════════════════════════════════════ */
async function loadSyncedEvents() {
  const el = document.getElementById('eventsList');
  el.innerHTML = '<div class="skeleton" style="height:56px;margin-bottom:8px"></div>'.repeat(2);

  let events = [];
  try {
    const res = await fetch(`${API}/calendar/events`, {
      headers: { 'Authorization': `Bearer ${state.token}` }
    });
    if (res.ok) {
      const data = await res.json();
      events = data.events || [];
    }
  } catch(_) {}

  if (!events.length) {
    el.innerHTML = `<div class="empty-events">
      <svg viewBox="0 0 24 24"><rect x="3" y="4" width="18" height="18" rx="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>
      <p>No events synced yet.<br>Connect a calendar to get started.</p>
    </div>`;
    return;
  }

  el.innerHTML = `<div class="event-list">${events.map(e => `
    <div class="event-item">
      <div class="event-cal-dot ${h(e.provider)}"></div>
      <div style="flex:1;min-width:0">
        <div class="event-name">Booking #${h(String(e.booking_id))}</div>
        <div class="event-date">${e.created_at ? relTime(e.created_at) : '—'} · ${h(capFirst(e.provider))}</div>
      </div>
      ${e.event_link ? `<a class="event-open" href="${h(e.event_link)}" target="_blank">Open ↗</a>` : ''}
    </div>`).join('')}</div>`;
}

/* ════════════════════════════════════════════════════════════════════════
   PREFERENCES
════════════════════════════════════════════════════════════════════════ */
const PREF_KEYS = { autoSync:'prefAutoSync', reminder1h:'prefReminder1h', reminder15m:'prefReminder15m', providerContact:'prefProviderContact' };

function loadPrefs() {
  try {
    const saved = JSON.parse(localStorage.getItem('sf_cal_prefs') || '{}');
    Object.assign(state.prefs, saved);
  } catch(_) {}
  Object.entries(PREF_KEYS).forEach(([key, elId]) => {
    document.getElementById(elId).classList.toggle('on', !!state.prefs[key]);
  });
}

function togglePref(key) {
  state.prefs[key] = !state.prefs[key];
  document.getElementById(PREF_KEYS[key]).classList.toggle('on', state.prefs[key]);
  try { localStorage.setItem('sf_cal_prefs', JSON.stringify(state.prefs)); } catch(_) {}
  showToast(state.prefs[key] ? 'Preference enabled' : 'Preference disabled');
}

/* ════════════════════════════════════════════════════════════════════════
   HELPERS
════════════════════════════════════════════════════════════════════════ */
function setTxt(id, val) { const el = document.getElementById(id); if (el) el.textContent = val; }
function capFirst(s) { return s ? s[0].toUpperCase() + s.slice(1) : ''; }
function goBack() { window.location.href = '/customer-dashboard.html'; }

function relTime(iso) {
  try {
    const diff = Date.now() - new Date(iso).getTime();
    const mins  = Math.floor(diff / 60000);
    const hours = Math.floor(mins / 60);
    const days  = Math.floor(hours / 24);
    if (mins < 2)   return 'just now';
    if (mins < 60)  return `${mins}m ago`;
    if (hours < 24) return `${hours}h ago`;
    return `${days}d ago`;
  } catch(_) { return iso; }
}

let toastTimer;
function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove('show'), 3000);
}


// ─── H-07: Inline handler bindings (moved from HTML for CSP compliance) ──────
// Event handlers previously written as onclick="..." in HTML are bound here
// so that script-src 'unsafe-inline' can be removed from CSP.

function elById(id) { return document.getElementById(id); }

document.addEventListener('DOMContentLoaded', function() {
  elById('backBtn') && elById('backBtn').addEventListener('click', function() { goBack(); });
  elById('googleConnectBtn') && elById('googleConnectBtn').addEventListener('click', function(e) { connectGoogle(); });
  elById('outlookConnectBtn') && elById('outlookConnectBtn').addEventListener('click', function(e) { connectOutlook(); });
  elById('syncAllBtn') && elById('syncAllBtn').addEventListener('click', function(e) { syncAllBookings(); });
  elById('prefAutoSync') && elById('prefAutoSync').addEventListener('click', function(e) { togglePref('autoSync'); });
  elById('prefReminder1h') && elById('prefReminder1h').addEventListener('click', function(e) { togglePref('reminder1h'); });
  elById('prefReminder15m') && elById('prefReminder15m').addEventListener('click', function(e) { togglePref('reminder15m'); });
  elById('prefProviderContact') && elById('prefProviderContact').addEventListener('click', function(e) { togglePref('providerContact'); });
});
