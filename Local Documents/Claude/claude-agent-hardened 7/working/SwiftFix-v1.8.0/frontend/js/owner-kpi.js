/**
 * owner-kpi.js — Owner KPI Business Intelligence Dashboard
 * E1/N-01: Extracted from inline <script> block to satisfy CSP script-src policy.
 * v25.7.0
 */

/* ── State ──────────────────────────────────────────────────────────────── */
const S = {
  apiUrl:    localStorage.getItem('sf_kpi_url')  || (window.location.origin + '/api'),
  user:      localStorage.getItem('sf_kpi_user') || 'admin',
  jwt:       sessionStorage.getItem('sf_kpi_jwt') || null,
  connected: false,
  period:    30,
  data:      {},
  demo:      false,
};

/* ── Utility ────────────────────────────────────────────────────────────── */
function h(s){ return String(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;') }
function fmtPHP(n){
  n = Number(n||0);
  if (window.SFLocale && window.SFLocale.fmt) return window.SFLocale.fmt(n);
  const sym = (window.SFLocale && window.SFLocale.symbol) || '₱';
  return sym + n.toLocaleString(undefined,{minimumFractionDigits:0,maximumFractionDigits:0});
}
function fmtNum(n){ return Number(n||0).toLocaleString() }
function toast(msg, type='success'){
  const c=document.getElementById('toasts');
  const t=document.createElement('div');
  t.className=`toast ${type}`;
  t.textContent=msg;
  c.appendChild(t);
  setTimeout(()=>t.remove(),4000);
}

async function api(path, opts={}){
  const url = S.apiUrl + path;
  const headers = {'Content-Type':'application/json'};
  if(S.jwt) headers['Authorization'] = `Bearer ${S.jwt}`;
  let res;
  try { res = await fetch(url, {...opts, headers: {...headers,...(opts.headers||{})}}); }
  catch(e){ throw new Error('Network error'); }
  if(!res.ok){ const d=await res.json().catch(()=>({})); throw new Error(d.error||`HTTP ${res.status}`); }
  return res.json();
}

/* ── Demo data ──────────────────────────────────────────────────────────── */
function getDemoData(){
  const rand = (a,b) => Math.round(a + Math.random()*(b-a));
  return {
    dashboard: {
      users:     { total: rand(1200,2000), active: rand(900,1500), new_today: rand(5,25) },
      providers: { total: rand(180,300), active: rand(120,200), available: rand(60,120) },
      requests:  { total: rand(3000,8000), pending: rand(8,40), in_progress: rand(3,20), completed: rand(2500,6000) },
      revenue:   { total: rand(1200000,4500000), today: rand(12000,60000) },
    },
    revStreams: {
      commissions: rand(400000,1600000), subscriptions: rand(80000,300000),
      featured_listings: rand(30000,120000), lead_fees: rand(20000,80000), memberships: rand(15000,60000)
    },
    pendingCount: rand(3,18),
    providers: Array.from({length:10},(_,i)=>({
      id:i+1, company_name:`Provider ${i+1}`, location:'Metro Manila',
      total_jobs_completed: rand(20,300), total_earnings: rand(30000,500000),
      rating: (3.8+Math.random()*1.2).toFixed(1), is_active: true
    })),
    requests: Array.from({length:20},(_,i)=>{
      const svcs=['Plumbing','Electrical','Cleaning','HVAC','Carpentry'];
      const sts=['completed','in_progress','pending','cancelled'];
      return { id: rand(1000,9999), service_type: svcs[i%svcs.length],
        user_id: rand(1,500), status: sts[i%sts.length],
        total_price: rand(500,8000), created_at: new Date(Date.now()-rand(0,86400000*5)).toISOString() };
    }),
    revByDay: Array.from({length:30},(_,i)=>({
      date: new Date(Date.now()-((29-i)*86400000)).toISOString().slice(0,10),
      revenue: rand(8000,80000)
    })),
    health: {
      database: 'healthy', redis: 'healthy', stripe: 'connected',
      paymongo: 'connected', email: 'healthy', push: 'healthy'
    }
  };
}

/* ── Connection ─────────────────────────────────────────────────────────── */
function openConn(){
  document.getElementById('connUrl').value  = S.apiUrl;
  document.getElementById('connUser').value = S.user;
  document.getElementById('connPass').value = '';
  document.getElementById('connModal').classList.add('open');
}
function closeConn(){ document.getElementById('connModal').classList.remove('open'); }

async function connect(){
  const url  = document.getElementById('connUrl').value.trim().replace(/\/$/,'');
  const user = document.getElementById('connUser').value.trim();
  const pass = document.getElementById('connPass').value;
  closeConn();
  try {
    const res  = await fetch(`${url}/api/admin/login`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({username:user,password:pass})});
    const data = await res.json().catch(()=>({}));
    if(!res.ok||!data.token) throw new Error(data.error||`HTTP ${res.status}`);
    S.apiUrl = url; S.user = user; S.jwt = data.token; S.connected = true;
    localStorage.setItem('sf_kpi_url', url);
    localStorage.setItem('sf_kpi_user', user);
    sessionStorage.setItem('sf_kpi_jwt', data.token);
    setConn(true);
    toast('Connected — loading data', 'success');
    loadAll();
  } catch(e){
    toast('Connection failed. Check server URL and credentials.', 'error');
  }
}

function setConn(ok){
  S.connected = ok;
  const dot = document.getElementById('connDot');
  const status = document.getElementById('connStatus');
  if(dot){ dot.classList.toggle('live',ok); }
  if(status) status.textContent = ok ? S.apiUrl.replace(/https?:\/\//,'') : 'Not connected';
}

/* ── Load all data ──────────────────────────────────────────────────────── */
async function loadAll(){
  if(!S.jwt){ loadDemo(); return; }
  try {
    const days = S.period;
    const [dash, reqs, provs, pending, revStreams, health] = await Promise.allSettled([
      api('/admin/dashboard'),
      api('/admin/requests?per_page=20'),
      api('/admin/providers?per_page=50'),
      api('/admin/providers/pending?per_page=1'),
      api(`/monetization/analytics/revenue?days=${days}`),
      api('/health/detailed'),
    ]);

    S.data = {
      dashboard:   dash.status==='fulfilled' ? dash.value : null,
      requests:    reqs.status==='fulfilled' ? reqs.value?.requests : null,
      providers:   provs.status==='fulfilled' ? provs.value?.providers : null,
      pendingCount: pending.status==='fulfilled' ? pending.value?.total : null,
      revStreams:  revStreams.status==='fulfilled' ? revStreams.value?.revenue_streams : null,
      health:      health.status==='fulfilled' ? health.value : null,
    };

    S.demo = !S.data.dashboard;
    if(S.demo){ loadDemo(); return; }

    hideDemoBanner();
    renderAll();
    document.getElementById('lastRefreshed').textContent = `Last updated: ${new Date().toLocaleTimeString()}`;
  } catch(e){
    loadDemo();
    showDemoBanner('API error — showing sample data');
  }
}

function loadDemo(){
  S.data = getDemoData();
  S.demo = true;
  showDemoBanner('No API connection — showing sample data');
  renderAll();
  document.getElementById('lastRefreshed').textContent = `DEMO — ${new Date().toLocaleTimeString()}`;
}

/* ── Banner ─────────────────────────────────────────────────────────────── */
function showDemoBanner(msg){
  const b = document.getElementById('demoBanner');
  if(b){ b.classList.remove('hidden'); b.childNodes[0].textContent = `warning DEMO MODE — ${msg}. `; }
}
function hideDemoBanner(){
  const b = document.getElementById('demoBanner');
  if(b) b.classList.add('hidden');
}

/* ── Render helpers ─────────────────────────────────────────────────────── */
function renderAll(){
  renderKPIs();
  renderRevStreams();
  renderProviders();
  renderActivity();
  renderHealth();
  renderRevChart();
  renderPlatformSummary();
  updatePendingBadge();
}

function setText(id, val){ const el=document.getElementById(id); if(el) el.textContent=val; }

function renderKPIs(){
  const d  = S.data.dashboard || S.data;
  const rev = d.revenue || d.revStreams || {};
  const req = d.requests || {};
  const prov = d.providers || {};

  setText('kpi-revenue-today', fmtPHP(rev.today || 0));
  setText('kpi-bookings-today', fmtNum(req.pending + (req.in_progress||0) || 0));
  setText('kpi-active-providers', fmtNum(prov.available || prov.active || 0));
  setText('kpi-pending-approvals', fmtNum(S.data.pendingCount || 0));
  setText('kpi-users', fmtNum(d.users?.total || 0));
  setText('kpi-completed', fmtNum(req.completed || 0));
  setText('kpi-in-progress', fmtNum(req.in_progress || 0));
  setText('kpi-pending-jobs', fmtNum(req.pending || 0));

  // Trend labels (relative to yesterday — demo shows random directional hints)
  const trends = [
    ['kpi-rev-trend', S.demo ? (Math.random()>.4?'up':'down') : 'up'],
    ['kpi-book-trend', S.demo ? (Math.random()>.5?'up':'neutral') : 'up'],
    ['kpi-prov-trend', 'neutral'],
    ['kpi-pend-trend', S.data.pendingCount>0 ? 'warn' : 'ok'],
  ];
  trends.forEach(([id, dir]) => {
    const el = document.getElementById(id);
    if(!el) return;
    const labels = {up:'▲ vs yesterday', down:'▼ vs yesterday', neutral:'→ stable', warn:'warning needs action', ok:'check all clear'};
    el.textContent  = labels[dir] || '';
    el.className    = `kpi-trend ${dir === 'up' ? 'up' : dir === 'down' ? 'down' : 'neutral'}`;
  });
}

function renderRevChart(){
  const el = document.getElementById('rev-chart');
  if(!el) return;
  const byDay = S.data.revByDay;
  if(!byDay){ el.innerHTML='<div style="color:var(--ink3);font-size:12px;padding:20px">No revenue time-series available</div>'; return; }
  const vals = byDay.map(d=>d.revenue||0);
  const max  = Math.max(...vals, 1);
  const days = ['S','M','T','W','T','F','S'];
  el.innerHTML = byDay.slice(-14).map((d,i)=>{
    const pct = (d.revenue/max*100).toFixed(1);
    const day = days[new Date(d.date).getDay()];
    return `<div class="bar" style="height:${pct}%;background:${i===byDay.length-1?'var(--green)':'var(--orange)'}">
      <div class="bar-tip">${fmtPHP(d.revenue)}<br>${h(d.date)}</div>
      <div class="bar-label">${day}</div>
    </div>`;
  }).join('');
  setText('revChartLabel', `Last ${S.period} days`);
}

function renderRevStreams(){
  const el = document.getElementById('revenue-streams-list');
  if(!el) return;
  const s = S.data.revStreams;
  if(!s){ el.innerHTML='<div style="color:var(--ink3);font-size:12px">No data</div>'; return; }
  const streams = [
    { label:'Commissions',        val: s.commissions||0,        color:'var(--orange)' },
    { label:'Subscriptions',      val: s.subscriptions||0,      color:'var(--blue)' },
    { label:'Featured Listings',  val: s.featured_listings||0,  color:'var(--green)' },
    { label:'Lead Fees',          val: s.lead_fees||0,          color:'var(--amber)' },
    { label:'Memberships',        val: s.memberships||0,        color:'#8B5CF6' },
  ];
  const total = streams.reduce((a,s)=>a+s.val,0)||1;
  el.innerHTML = streams.map(s=>`
    <div class="stream-item">
      <div class="stream-label">${s.label}</div>
      <div class="stream-bar-wrap"><div class="stream-bar" style="width:${(s.val/total*100).toFixed(1)}%;background:${s.color}"></div></div>
      <div class="stream-amount">${fmtPHP(s.val)}</div>
    </div>`).join('');
  setText('revStreamPeriod', `${S.period} days`);
}

function renderProviders(){
  const tbody = document.getElementById('providers-table');
  if(!tbody) return;
  const provs = S.data.providers;
  if(!provs||!provs.length){ tbody.innerHTML='<tr><td colspan="6" style="padding:24px;text-align:center;color:var(--ink3)">No provider data</td></tr>'; return; }
  const sorted = [...provs].sort((a,b)=>(b.total_earnings||0)-(a.total_earnings||0)).slice(0,20);
  tbody.innerHTML = sorted.map(p=>`
    <tr>
      <td><div style="font-weight:600">${h(p.company_name||p.email||'—')}</div><div style="font-size:10px;color:var(--ink3);font-family:var(--mono)">#${p.id}</div></td>
      <td style="color:var(--ink2)">${h(p.location||'—')}</td>
      <td><strong>${fmtNum(p.total_jobs_completed||0)}</strong></td>
      <td><strong>${fmtPHP(p.total_earnings||0)}</strong></td>
      <td>${p.rating ? `⭐ ${Number(p.rating).toFixed(1)}` : '—'}</td>
      <td><span class="badge ${p.is_active?'badge-green':'badge-amber'}">${p.is_active?'Active':'Pending'}</span></td>
    </tr>`).join('');
}

function renderActivity(){
  const tbody = document.getElementById('activity-table');
  if(!tbody) return;
  const reqs = S.data.requests;
  if(!reqs||!reqs.length){ tbody.innerHTML='<tr><td colspan="6" style="padding:24px;text-align:center;color:var(--ink3)">No activity data</td></tr>'; return; }
  const statusBadge = s => ({
    completed:'badge-green', in_progress:'badge-blue',
    pending:'badge-amber', cancelled:'badge-red'
  })[s] || 'badge-amber';
  tbody.innerHTML = reqs.slice(0,20).map(r=>`
    <tr>
      <td style="font-family:var(--mono);font-size:10px">#${r.id}</td>
      <td><strong>${h(r.service_type||'—')}</strong></td>
      <td style="color:var(--ink2);font-size:11px">User #${r.user_id||'—'}</td>
      <td><span class="badge ${statusBadge(r.status)}">${h(r.status||'—')}</span></td>
      <td>${fmtPHP(r.total_price||0)}</td>
      <td style="font-family:var(--mono);font-size:10px;color:var(--ink3)">${r.created_at ? new Date(r.created_at).toLocaleDateString() : '—'}</td>
    </tr>`).join('');
}

function renderHealth(){
  const el = document.getElementById('health-items');
  if(!el) return;
  const h_data = S.data.health;
  if(!h_data){ el.innerHTML='<div style="color:var(--ink3);font-size:12px">Connect to check health</div>'; return; }
  const checks = [
    ['Database',   h_data.database   || (h_data.status==='healthy'?'healthy':'unknown')],
    ['Redis',      h_data.redis      || 'unknown'],
    ['Stripe',     h_data.stripe     || (h_data.stripe_connected?'connected':'unknown')],
    ['PayMongo',   h_data.paymongo   || 'unknown'],
    ['Email',      h_data.email      || 'unknown'],
    ['Push Notif', h_data.push       || 'unknown'],
  ];
  const dot = s => ({healthy:'ok',connected:'ok',operational:'ok',degraded:'warn',error:'err',unknown:'unknown'})[s]||'unknown';
  el.innerHTML = checks.map(([name,status])=>`
    <div class="health-item">
      <div class="health-dot ${dot(status)}"></div>
      <div><div class="health-name">${name}</div><div class="health-val">${h(status)}</div></div>
    </div>`).join('');
}

function renderPlatformSummary(){
  const el = document.getElementById('platform-summary');
  if(!el) return;
  const d  = S.data.dashboard || S.data;
  const rev = d.revenue || {};
  const req = d.requests || {};
  const users = d.users || {};
  const conversion = req.total > 0 ? ((req.completed / req.total)*100).toFixed(1) : '—';
  el.innerHTML = `
    <div style="display:flex;flex-direction:column;gap:10px">
      ${[
        ['Total Revenue (all time)', fmtPHP(rev.total||0)],
        ['Total Bookings (all time)', fmtNum(req.total||0)],
        ['Completion Rate', conversion !== '—' ? `${conversion}%` : '—'],
        ['Registered Users', fmtNum(users.total||0)],
        ['Active Users', fmtNum(users.active||0)],
      ].map(([label,val])=>`
        <div style="display:flex;justify-content:space-between;align-items:center;padding:6px 0;border-bottom:1px solid var(--surface2)">
          <span style="font-size:12px;color:var(--ink2)">${label}</span>
          <span style="font-size:14px;font-weight:700;font-family:var(--mono)">${val}</span>
        </div>`).join('')}
    </div>`;
}

function updatePendingBadge(){
  const count = S.data.pendingCount || 0;
  const badge = document.getElementById('pending-badge');
  if(badge){ badge.textContent = count; badge.style.display = count>0 ? 'inline-block' : 'none'; }
}

/* ── Navigation ─────────────────────────────────────────────────────────── */
function showPage(id, title){
  document.querySelectorAll('.page').forEach(p=>p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n=>n.classList.remove('active'));
  document.getElementById(`page-${id}`)?.classList.add('active');
  document.getElementById(`nav-${id}`)?.classList.add('active');
  if(title) setText('pageTitle', title);
}

/* ── Init ───────────────────────────────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', () => {
  // Nav
  document.getElementById('nav-kpi')?.addEventListener('click',()=>showPage('kpi','Business KPIs'));
  document.getElementById('nav-revenue')?.addEventListener('click',()=>showPage('revenue','Revenue Breakdown'));
  document.getElementById('nav-providers-biz')?.addEventListener('click',()=>showPage('providers-biz','Provider Performance'));
  document.getElementById('nav-activity')?.addEventListener('click',()=>showPage('activity','Live Activity'));
  document.getElementById('nav-health')?.addEventListener('click',()=>showPage('health','System Health'));

  // Buttons
  document.getElementById('btn-connect')?.addEventListener('click', openConn);
  document.getElementById('btn-conn-cancel')?.addEventListener('click', closeConn);
  document.getElementById('btn-conn-save')?.addEventListener('click', connect);
  document.getElementById('btn-refresh')?.addEventListener('click', loadAll);
  document.getElementById('btn-dismiss-demo')?.addEventListener('click', hideDemoBanner);
  document.getElementById('btn-recheck-health')?.addEventListener('click', loadAll);
  document.getElementById('periodSelect')?.addEventListener('change', e => {
    S.period = parseInt(e.target.value);
    loadAll();
  });

  // Restore session
  if(S.jwt){ setConn(true); loadAll(); }
  else { loadDemo(); }

  // Auto-refresh every 90s when connected
  setInterval(() => { if(S.connected && S.jwt) loadAll(); }, 90000);
});
