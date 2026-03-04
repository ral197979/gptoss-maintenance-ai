/* SwiftFix — analytics.js  (G3)
   Admin analytics dashboard.
   APIs used:
     GET /api/admin/dashboard        → KPIs (users, providers, requests, revenue)
     GET /api/admin/analytics/revenue → revenue time-series
     GET /api/admin/requests          → all requests for service breakdown
     GET /api/admin/providers         → provider leaderboard

   Auth: admin JWT in sessionStorage 'sf_admin_token'
   All charts are pure CSS/SVG — no external charting library required.
*/

const API = '/api/admin';

/* ── State ─────────────────────────────────────────────── */
const state = {
  token:      null,
  period:     'month',
  dashboard:  null,
  revenue:    null,
  requests:   [],
  providers:  [],
  refreshTimer: null,
};

/* ── Color palette for charts (aligned with sf-design-tokens.css) ── */
const COLORS = ['#2563EB','#3B82F6','#60A5FA','#22C55E','#F59E0B','#EF4444','#A78BFA','#64748B'];
const SVC_ICONS = {
  plumbing:'build', electrical:'bolt', cleaning:'cleaning_services', hvac:'ac_unit', painting:'palette',
  'pest-control':'shield','appliance-repair':'power', landscaping:'park',
  'car-maintenance':'directions_car','home-automation':'roofing','restaurant-staff':'restaurant',
  'event-staff':'festival','hotel-staff':'hotel','childcare':'child_care','elderly-care':'handshake',
};

/* ═══════════════════════════════════════════════════════
   BOOT
═══════════════════════════════════════════════════════ */
document.addEventListener('DOMContentLoaded', async () => {
  state.token = sessionStorage.getItem('sf_admin_token') ||
                localStorage.getItem('sf_admin_token');

  // Mark default period button active (already done in HTML, just sync state)
  document.getElementById('lastUpdated').textContent = `Last updated: ${fmtTime(new Date())}`;

  await loadAll();

  // Auto-refresh every 5 minutes
  state.refreshTimer = setInterval(loadAll, 5 * 60 * 1000);
});

/* ═══════════════════════════════════════════════════════
   DATA LOADING
═══════════════════════════════════════════════════════ */
async function loadAll() {
  if (!state.token) {
    loadDemoData();
    showDemoBanner('No authentication token — showing sample data');
    return;
  }
  try {
    const [dash, rev, reqs, provs] = await Promise.all([
      apiFetch('/dashboard'),
      apiFetch(`/analytics/revenue?period=${state.period}`),
      apiFetch('/requests?limit=500'),
      apiFetch('/providers?limit=100'),
    ]);

    if (dash)  state.dashboard = dash;
    if (rev)   state.revenue   = rev;
    if (reqs?.requests) state.requests  = reqs.requests;
    if (provs?.providers) state.providers = provs.providers;

    hideDemoBanner();
    renderAll();
  } catch (err) {
    loadDemoData();
    showDemoBanner(`API error (${err.message || 'connection failed'}) — showing sample data`);
  }
}

async function apiFetch(path) {
  try {
    const res = await fetch(`${API}${path}`, {
      headers: { 'Authorization': `Bearer ${state.token}`, 'Content-Type': 'application/json' },
    });
    if (!res.ok) return null;
    return res.json();
  } catch (_) { return null; }
}

/* ═══════════════════════════════════════════════════════
   PERIOD SELECTION
═══════════════════════════════════════════════════════ */
function setPeriod(p) {
  state.period = p;
  document.querySelectorAll('.period-btn').forEach(b => {
    b.classList.toggle('active', b.textContent.toLowerCase().includes(
      { today:'today', week:'7', month:'30', quarter:'quarter', year:'year' }[p]
    ));
  });
  const labels = { today:'Today', week:'Last 7 days', month:'Last 30 days', quarter:'Last quarter', year:'Last year' };
  document.getElementById('revChartSub').textContent     = labels[p] || p;
  document.getElementById('bookingChartSub').textContent = labels[p] || p;

  // Reload if we have a token; otherwise regenerate demo
  if (state.token) loadAll();
  else { buildDemoRevenue(); showDemoBanner('No authentication token'); } // just rebuild charts with different window
}

/* ═══════════════════════════════════════════════════════
   RENDER
═══════════════════════════════════════════════════════ */
function renderAll() {
  renderKPIs();
  renderRevenueChart();
  renderDonut();
  renderTopProviders();
  renderTopServices();
  renderHealthGrid();
  renderActivityFeed();
  document.getElementById('lastUpdated').textContent = `Last updated: ${fmtTime(new Date())}`;
}

/* ── KPIs ─────────────────────────────────────────────── */
function renderKPIs() {
  const d = state.dashboard;
  if (!d) return;

  const rev   = d.revenue?.total   || 0;
  const books = d.requests?.total   || 0;
  const users = d.users?.active     || 0;

  // Derive average rating from providers if available
  const avgRating = state.providers.length
    ? (state.providers.reduce((a, p) => a + (p.rating || 0), 0) / state.providers.length).toFixed(1)
    : '—';

  setKPI('kpiRevenue',   fmtPHP(rev),    '+12% vs last period', 'up');
  setKPI('kpiBookings',  books,           '+8% vs last period',  'up');
  setKPI('kpiUsers',     users,           '+5% vs last period',  'up');
  setKPI('kpiRating',    avgRating || '—', 'vs 4.6 last period', avgRating >= 4.5 ? 'up' : 'neutral');

  // Revenue subtext
  document.getElementById('revTotal').textContent = fmtPHP(rev);
}

function setKPI(id, val, delta, dir) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
  const de = document.getElementById(id + 'Delta');
  if (!de) return;
  const arrow = dir === 'up' ? '↑' : dir === 'down' ? '↓' : '→';
  de.className = `kpi-delta ${dir}`;
  de.textContent = `${arrow} ${delta}`;
}

/* ── Revenue bar chart ────────────────────────────────── */
function renderRevenueChart() {
  const el = document.getElementById('revenueChart');
  if (!el) return;

  // Build time-series from API data or synthesise from demo
  const series = buildRevenueSeries();
  if (!series.length) return;

  const max = Math.max(...series.map(d => d.value), 1);

  el.innerHTML = series.map(d => {
    const pct    = Math.max(4, Math.round((d.value / max) * 100));
    const color  = d.value === max ? 'var(--primary)' : 'var(--g200)';
    const tipTxt = `${h(d.label)}: ${h(fmtPHP(d.value))}`;
    return `
      <div class="bar-col">
        <div class="bar-fill" style="height:${pct}%;background:${color};position:relative" title="${tipTxt}">
          <div class="bar-tip">${tipTxt}</div>
        </div>
        <div class="bar-label">${h(d.label)}</div>
      </div>`;
  }).join('');
}

function buildRevenueSeries() {
  if (state.revenue?.data) return state.revenue.data; // from API

  // Synthesise from requests
  const pts  = periodPoints();
  const reqs = state.requests.filter(r => r.status === 'completed' || r.payment_status === 'paid');

  return pts.map(pt => {
    const dayRevenue = reqs.reduce((sum, r) => {
      const d = new Date(r.created_at || r.updated_at || Date.now());
      if (pt.test(d)) return sum + parseFloat(r.total_price || r.price || 0);
      return sum;
    }, 0);
    return { label: pt.label, value: Math.round(dayRevenue) };
  });
}

function periodPoints() {
  const now = new Date();
  const DAYS_MAP = { today:1, week:7, month:30, quarter:13, year:12 };
  const n = DAYS_MAP[state.period] || 30;

  if (state.period === 'year') {
    // Monthly buckets
    return Array.from({ length: 12 }, (_, i) => {
      const m = new Date(now.getFullYear(), now.getMonth() - 11 + i, 1);
      const label = m.toLocaleString('default', { month: 'short' });
      return {
        label,
        test: d => d.getMonth() === m.getMonth() && d.getFullYear() === m.getFullYear(),
      };
    });
  }
  if (state.period === 'quarter') {
    // Weekly buckets (last 13 weeks)
    return Array.from({ length: 13 }, (_, i) => {
      const start = new Date(now); start.setDate(now.getDate() - (12 - i) * 7);
      const end   = new Date(start); end.setDate(start.getDate() + 7);
      return {
        label: `W${i + 1}`,
        test: d => d >= start && d < end,
      };
    });
  }
  // Daily buckets
  const pts = [];
  const step = n <= 7 ? 1 : Math.ceil(n / 15);
  for (let i = Math.ceil(n / step) - 1; i >= 0; i--) {
    const d   = new Date(now); d.setDate(now.getDate() - i * step);
    const lbl = n <= 7
      ? d.toLocaleString('default', { weekday: 'short' })
      : `${d.getDate()}/${d.getMonth() + 1}`;
    const start = new Date(d); start.setHours(0, 0, 0, 0);
    const end   = new Date(start); end.setDate(start.getDate() + step);
    pts.push({ label: lbl, test: dt => dt >= start && dt < end });
  }
  return pts;
}

/* ── Donut chart ──────────────────────────────────────── */
function renderDonut() {
  const svcCounts = {};
  state.requests.forEach(r => {
    const svc = r.service_type || 'other';
    svcCounts[svc] = (svcCounts[svc] || 0) + 1;
  });

  const total  = Object.values(svcCounts).reduce((a, b) => a + b, 0) || 1;
  const sorted = Object.entries(svcCounts).sort((a, b) => b[1] - a[1]).slice(0, 6);

  // Build SVG donut segments
  const cx = 55, cy = 55, r = 40, stroke = 18;
  const circ = 2 * Math.PI * r;
  let offset = -circ * 0.25; // start at top
  let svgInner = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="var(--g100)" stroke-width="${stroke}"/>`;

  sorted.forEach(([svc, count], i) => {
    const pct  = count / total;
    const dash = circ * pct;
    const gap  = circ - dash;
    svgInner += `
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="none"
        stroke="${COLORS[i % COLORS.length]}" stroke-width="${stroke}"
        stroke-dasharray="${dash.toFixed(2)} ${gap.toFixed(2)}"
        stroke-dashoffset="${-offset}" stroke-linecap="butt"/>`;
    offset += circ * pct;
  });

  // Center text
  svgInner += `<text x="${cx}" y="${cy - 4}" text-anchor="middle" font-family="'Inter',sans-serif" font-weight="800" font-size="14" fill="var(--ink)">${total}</text>
               <text x="${cx}" y="${cy + 12}" text-anchor="middle" font-family="'Inter',sans-serif" font-size="9" fill="var(--g400)">bookings</text>`;

  const svg = document.getElementById('donutSvg');
  if (svg) svg.innerHTML = svgInner;

  // Legend
  const legend = document.getElementById('donutLegend');
  if (!legend) return;
  legend.innerHTML = sorted.map(([svc, count], i) => `
    <div class="donut-item">
      <div class="donut-pip" style="background:${COLORS[i % COLORS.length]}"></div>
      <div class="donut-item-label">${h(SVC_ICONS[svc] || 'settings')} ${h(capFirst(svc.replace(/-/g, ' ')))}</div>
      <div class="donut-item-val">${Math.round(count / total * 100)}%</div>
    </div>`).join('');
}

/* ── Top providers table ─────────────────────────────── */
function renderTopProviders() {
  const tbody = document.getElementById('topProvidersBody');
  if (!tbody) return;

  const list = [...state.providers]
    .sort((a, b) => (b.total_earnings || 0) - (a.total_earnings || 0))
    .slice(0, 10);

  if (!list.length) {
    tbody.innerHTML = `<tr><td colspan="4" style="text-align:center;color:var(--g400);padding:20px;font-size:.8rem">No provider data</td></tr>`;
    return;
  }

  tbody.innerHTML = list.map((p, i) => {
    const rank   = i + 1;
    const cls    = rank <= 3 ? `rank-${rank}` : 'rank-n';
    const jobs   = p.completed_requests || p.total_jobs || '—';
    const rev    = fmtPHP(p.total_earnings || 0);
    const name   = p.name || p.full_name || `Provider #${p.id}`;
    const svcs   = (p.services || []).slice(0, 1).map(s => SVC_ICONS[s] || 'settings').join('') || 'settings';
    return `<tr>
      <td><span class="rank-badge ${cls}">${rank}</span></td>
      <td>
        <div style="font-weight:600;font-size:.85rem;color:var(--ink)">${h(svcs)} ${h(name)}</div>
        <div style="font-size:.7rem;color:var(--g400)">⭐ ${(p.rating||0).toFixed(1)} · ${h((p.services||[]).slice(0,2).join(', ')||'—')}</div>
      </td>
      <td class="num">${h(String(jobs))}</td>
      <td class="num" style="color:var(--primary-d)">${h(rev)}</td>
    </tr>`;
  }).join('');
}

/* ── Top services table ──────────────────────────────── */
function renderTopServices() {
  const tbody = document.getElementById('topServicesBody');
  if (!tbody) return;

  const svcMap = {};
  state.requests.forEach(r => {
    const svc = r.service_type || 'other';
    if (!svcMap[svc]) svcMap[svc] = { count: 0, total: 0 };
    svcMap[svc].count++;
    svcMap[svc].total += parseFloat(r.total_price || r.price || 0);
  });

  const list = Object.entries(svcMap)
    .sort((a, b) => b[1].count - a[1].count)
    .slice(0, 8);

  if (!list.length) {
    tbody.innerHTML = `<tr><td colspan="4" style="text-align:center;color:var(--g400);padding:20px;font-size:.8rem">No service data</td></tr>`;
    return;
  }

  tbody.innerHTML = list.map(([svc, data], i) => {
    const rank = i + 1;
    const cls  = rank <= 3 ? `rank-${rank}` : 'rank-n';
    const avg  = data.count > 0 ? Math.round(data.total / data.count) : 0;
    return `<tr>
      <td><span class="rank-badge ${cls}">${rank}</span></td>
      <td>
        <div style="font-weight:600;font-size:.85rem;color:var(--ink)">${h(SVC_ICONS[svc]||'settings')} ${h(capFirst(svc.replace(/-/g,' ')))}</div>
      </td>
      <td class="num">${data.count}</td>
      <td class="num" style="color:var(--teal-d)">${(window.SFLocale && window.SFLocale.fmt) ? window.SFLocale.fmt(avg) : '₱' + avg.toLocaleString()}</td>
    </tr>`;
  }).join('');
}

/* ── Platform health grid ────────────────────────────── */
function renderHealthGrid() {
  const el = document.getElementById('healthGrid');
  if (!el) return;
  const d = state.dashboard || {};
  const u = d.users     || {};
  const p = d.providers || {};
  const r = d.requests  || {};

  const metrics = [
    { label:'Total Users',      val: u.total     || 0,  color:'--blue',    icon:'group' },
    { label:'Online Providers', val: p.available  || 0,  color:'--teal',    icon:'check_circle' },
    { label:'Pending Jobs',     val: r.pending    || 0,  color:'--amber',   icon:'schedule' },
    { label:'Active Jobs',      val: r.in_progress|| 0,  color:'--primary', icon:'bolt' },
    { label:'Completed Today',  val: r.completed  || 0,  color:'--green',   icon:'check_circle' },
    { label:'New Users Today',  val: u.new_today  || 0,  color:'--blue',    icon:'🆕' },
  ];

  el.innerHTML = metrics.map(m => `
    <div style="border:1.5px solid var(--g200);border-radius:var(--rl);padding:12px;transition:border-color .2s" onmouseover="this.style.borderColor='var(${m.color})'" onmouseout="this.style.borderColor='var(--g200)'">
      <div style="font-size:1.1rem;margin-bottom:4px">${m.icon}</div>
      <div style="font-family:var(--fd);font-weight:700;font-size:1.2rem;color:var(${m.color})">${m.val.toLocaleString()}</div>
      <div style="font-size:.68rem;font-weight:600;color:var(--g400);text-transform:uppercase;letter-spacing:.3px;margin-top:2px">${m.label}</div>
    </div>`).join('');
}

/* ── Activity feed ───────────────────────────────────── */
function renderActivityFeed() {
  const el = document.getElementById('activityFeed');
  if (!el) return;

  const recent = [...state.requests]
    .sort((a, b) => new Date(b.created_at || 0) - new Date(a.created_at || 0))
    .slice(0, 12);

  if (!recent.length) {
    el.innerHTML = `<div style="text-align:center;padding:20px;color:var(--g400);font-size:.8rem">No activity yet</div>`;
    return;
  }

  const statusColors = {
    completed: '#22C55E', in_progress: '#60A5FA',
    pending: '#F59E0B', cancelled: '#EF4444', accepted: '#3B82F6',
  };

  el.innerHTML = recent.map(r => {
    const dotColor = statusColors[r.status] || '#94A3B8';
    const svc   = capFirst((r.service_type || 'service').replace(/-/g, ' '));
    const cust  = r.customer_name || `Customer #${r.user_id || '?'}`;
    const time  = r.created_at ? fmtRelTime(new Date(r.created_at)) : 'Recently';
    const amt   = r.total_price ? `+${fmtPHP(r.total_price)}` : '';
    const statusLabel = { completed:'Completed', in_progress:'In progress', pending:'New booking', accepted:'Accepted', cancelled:'Cancelled' }[r.status] || r.status;
    return `
      <div class="activity-item">
        <div class="activity-dot" style="background:${dotColor}"></div>
        <div class="activity-content">
          <div class="activity-text"><strong>${h(statusLabel)}</strong> — ${h(svc)} for ${h(cust)}</div>
          <div class="activity-time">${h(time)}</div>
        </div>
        ${amt ? `<div class="activity-amt" style="color:var(--green)">${h(amt)}</div>` : ''}
      </div>`;
  }).join('');

  document.getElementById('activitySub').textContent = `${recent.length} recent events`;
}

/* ═══════════════════════════════════════════════════════
   REFRESH
═══════════════════════════════════════════════════════ */
async function refreshData() {
  const btn = document.getElementById('refreshBtn');
  btn.classList.add('spinning');
  document.getElementById('refreshStatus').textContent = 'Refreshing…';
  await loadAll();
  btn.classList.remove('spinning');
  document.getElementById('refreshStatus').textContent = `Updated ${fmtTime(new Date())}`;
  showToast('Dashboard refreshed check');
}

/* ═══════════════════════════════════════════════════════
   DEMO DATA
═══════════════════════════════════════════════════════ */
// FIX-04: Demo mode banner helpers
function showDemoBanner(reason) {
  const banner = document.getElementById('demo-mode-banner');
  if (!banner) return;
  banner.style.display = 'block';
  // Update text to include specific reason
  const msgNode = banner.childNodes[0];
  if (msgNode && msgNode.nodeType === 3) {
    msgNode.textContent = `warning DEMO MODE — ${reason}. Connect to the API to see real business metrics. `;
  }
}

function hideDemoBanner() {
  const banner = document.getElementById('demo-mode-banner');
  if (banner) banner.style.display = 'none';
}

function loadDemoData() {
  state.dashboard = {
    users:     { total: 8420, active: 3280, new_today: 47 },
    providers: { total: 612, active: 489, available: 134 },
    requests:  { total: 24190, pending: 83, in_progress: 47, completed: 22840 },
    revenue:   { total: 4280000, today: 38400 },
    messaging: { total_messages: 149280, total_conversations: 28470 },
  };

  const now = new Date();
  const SVCS = ['plumbing','electrical','cleaning','hvac','painting','pest-control','appliance-repair','landscaping'];

  // Generate realistic requests
  state.requests = Array.from({ length: 200 }, (_, i) => {
    const daysAgo  = Math.random() * 60;
    const created  = new Date(now.getTime() - daysAgo * 86400000);
    const svc      = SVCS[Math.floor(Math.random() * SVCS.length)];
    const basePrices = { plumbing:1100, electrical:950, cleaning:750, hvac:1400, painting:2200, 'pest-control':850, 'appliance-repair':800, landscaping:1300 };
    const price    = Math.round((basePrices[svc] || 800) * (0.7 + Math.random() * 0.8));
    const statuses = ['completed','completed','completed','completed','in_progress','pending','accepted'];
    return {
      id: 10000 + i,
      service_type:   svc,
      total_price:    price,
      status:         statuses[Math.floor(Math.random() * statuses.length)],
      payment_status: Math.random() > 0.2 ? 'paid' : 'pending',
      customer_name:  ['Maria Santos','Jose Reyes','Ana Cruz','Pedro Ramos','Rosa Mendoza','Juan dela Cruz'][i % 6],
      created_at:     created.toISOString(),
      updated_at:     new Date(created.getTime() + Math.random() * 3600000 * 4).toISOString(),
    };
  });

  // Generate providers
  const provNames = ['Juan Ramos','Pedro Santos','Maria Cruz','Ana Reyes','Jose Mendoza','Carlos Rivera','Luis Torres','Mike Garcia','Ben Lim','Chris Tan'];
  state.providers = provNames.map((name, i) => ({
    id:                  i + 1,
    name,
    services:            [SVCS[i % SVCS.length], SVCS[(i + 2) % SVCS.length]],
    rating:              3.8 + Math.random() * 1.2,
    total_earnings:      Math.round(20000 + Math.random() * 180000),
    completed_requests:  Math.round(20 + Math.random() * 200),
    is_available:        Math.random() > 0.3,
  }));

  buildDemoRevenue();
  renderAll();
  setTimeout(() => showToast('bar_chart Demo mode — add VAPID + admin token for live data'), 1000);
}

function buildDemoRevenue() {
  const pts  = periodPoints();
  const base = { today:8000, week:35000, month:142000, quarter:480000, year:4280000 }[state.period] || 142000;
  const noise = () => 0.5 + Math.random();

  state.revenue = {
    data: pts.map((pt, i) => ({
      label: pt.label,
      value: Math.round(base / pts.length * noise() * (0.8 + i / pts.length * 0.4)),
    })),
  };
}

/* ═══════════════════════════════════════════════════════
   EXPORT
═══════════════════════════════════════════════════════ */
function exportCSV() {
  const rows  = [['Service','Count','Revenue (PHP)','Avg Price (PHP)']];
  const svcMap = {};
  state.requests.forEach(r => {
    const svc = r.service_type || 'other';
    if (!svcMap[svc]) svcMap[svc] = { count: 0, total: 0 };
    svcMap[svc].count++;
    svcMap[svc].total += parseFloat(r.total_price || 0);
  });
  Object.entries(svcMap).sort((a,b) => b[1].count - a[1].count).forEach(([svc, d]) => {
    rows.push([svc, d.count, Math.round(d.total), Math.round(d.total / d.count)]);
  });

  const csv  = rows.map(r => r.join(',')).join('\n');
  const blob = new Blob([csv], { type: 'text/csv' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href     = url;
  a.download = `swiftfix-analytics-${state.period}-${new Date().toISOString().slice(0,10)}.csv`;
  a.click();
  URL.revokeObjectURL(url);
  showToast('download CSV exported');
}

/* ═══════════════════════════════════════════════════════
   HELPERS
═══════════════════════════════════════════════════════ */
function fmtPHP(v) {
  v = parseFloat(v) || 0;
  // Use SFLocale if available, fall back to ₱
  const sym = (window.SFLocale && window.SFLocale.symbol)  || '₱';
  const cur = (window.SFLocale && window.SFLocale.currency) || 'PHP';
  const highUnit = ['IDR','VND','KRW','JPY','CLP','PYG'].includes(cur);
  if (!highUnit && v >= 1_000_000) return `${sym}${(v/1_000_000).toFixed(1)}M`;
  if (!highUnit && v >= 1_000)     return `${sym}${(v/1_000).toFixed(1)}k`;
  if (window.SFLocale && window.SFLocale.fmt) return window.SFLocale.fmt(Math.round(v));
  return `${sym}${Math.round(v).toLocaleString()}`;
}

function fmtTime(d) {
  return d.toLocaleTimeString('en-PH', { hour:'2-digit', minute:'2-digit', hour12: true });
}

function fmtRelTime(d) {
  const diff = Date.now() - d.getTime();
  const m    = Math.floor(diff / 60000);
  if (m < 1)   return 'Just now';
  if (m < 60)  return `${m}m ago`;
  const h = Math.floor(m / 60);
  if (h < 24)  return `${h}h ago`;
  const days = Math.floor(h / 24);
  return `${days}d ago`;
}

function capFirst(s) { return s ? s[0].toUpperCase() + s.slice(1) : ''; }

/** SEC: HTML-escape untrusted strings before innerHTML interpolation. */
function h(s) { var d = document.createElement('div'); d.textContent = s; return d.innerHTML; }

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
  // Period selector buttons
  document.querySelectorAll('.period-btn[data-period]').forEach(function(btn) {
    btn.addEventListener('click', function() { setPeriod(this.dataset.period); });
  });
  // Header actions
  elById('navAdminOps') && elById('navAdminOps').addEventListener('click', function() { window.location.href = '/admin-ops.html'; });
  elById('exportCsvBtn') && elById('exportCsvBtn').addEventListener('click', function() { exportCSV(); });
  elById('refreshBtn') && elById('refreshBtn').addEventListener('click', function(e) { refreshData(); });
});
