
// ── v25.7.0 locale-aware price formatter ──────────────────────────────────
function sfFmt(amount) {
  if (window.SFLocale && window.SFLocale.fmt) return window.SFLocale.fmt(amount);
  var sym = (window.SFLocale && window.SFLocale.symbol) || '₱';
  return sym + Math.round(amount).toLocaleString();
}
function sfSym() { return (window.SFLocale && window.SFLocale.symbol) || '₱'; }
// ────────────────────────────────────────────────────────────────────────────
/* SwiftFix — index.js (extracted from index.html for CSP compliance) */

/** h(str) — HTML-escape user/API-supplied strings before innerHTML injection. */
function h(str) {
  return String(str == null ? '' : str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}
/* ── State ─────────────────────────────────────────────────────────────── */
const API = '/api';
let state = {
  user: null,
  token: null,
  services: [],
  currentCat: 'all',
  currentSub: null,
  viewMode: 'grid',   // 'grid' | 'list'
  searchQuery: '',
  promoIndex: 0,
};

const PROMOS = [
  { badge:'LIMITED OFFER', title:'20% off your first booking', sub:'Use code SWIFT20 at checkout', emoji:'celebration' },
  { badge:'NEW FEATURE',   title:'Video consultation now live', sub:'Consult before you book', emoji:'videocam' },
  { badge:'REFER & EARN',  title:'Earn big per referral',      sub:'Share your code with friends', emoji:'payments' },
];

const SUBCATS = {
  home:     ['All','repair','cleaning','outdoor','renovation','auto'],
  personal: ['All','beauty','wellness','household','tutoring'],
  staffing: ['All','restaurant','hotel','catering','events','retail','office','healthcare','security'],
};

const POPULAR_IDS = [
  'cleaning','plumbing','electrical','massage-swedish','haircut-home',
  'pest-control','appliance-repair','manicure-pedicure','tutoring-academic','car-maintenance'
];

/* ── Boot ──────────────────────────────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', async () => {
  restoreSession();
  updateGreeting();
  renderQuickScroll([]);    // skeletons first
  renderServicesGrid([]);   // skeletons first
  renderProviders();
  startPromoRotation();
  await loadServices();
});

function restoreSession() {
  try {
    const t = sessionStorage.getItem('sf_token');
    const u = sessionStorage.getItem('sf_user');
    if (t && u) { state.token = t; state.user = JSON.parse(u); }
  } catch(_) {}
  updateAvatar();
}

function updateGreeting() {
  const h = new Date().getHours();
  const tod = h < 12 ? 'morning' : h < 17 ? 'afternoon' : 'evening';
  document.getElementById('greetingTime').textContent = `Good ${tod}`;
  if (state.user) {
    const first = state.user.full_name?.split(' ')[0] || 'there';
    document.getElementById('greetingName').textContent = `Hi ${first}, what do you need today?`;
  }
}

function updateAvatar() {
  const el = document.getElementById('avatarText');
  const dot = document.getElementById('notifDot');
  if (state.user) {
    el.textContent = (state.user.full_name || 'U')[0].toUpperCase();
    dot.style.display = 'block';
  } else {
    el.textContent = '?';
    dot.style.display = 'none';
  }
}

/* ── API ───────────────────────────────────────────────────────────────── */
async function loadServices() {
  try {
    const res = await fetch(`${API}/services/`);
    if (!res.ok) throw new Error('API error');
    const data = await res.json();
    const s = data.services;
    state.services = [
      ...(s.home_services     || []),
      ...(s.personal_services || []),
      ...(s.staffing_services || []),
    ];
  } catch(_) {
    // Fallback catalog — mirrors the backend catalog exactly
    state.services = FALLBACK_CATALOG;
  }
  renderQuickScroll(state.services);
  renderServicesGrid(state.services);
}

async function searchServices(q) {
  if (!q) { closeSearchResults(); return; }
  try {
    const res = await fetch(`${API}/services/catalog/search?q=${encodeURIComponent(q)}`);
    const data = await res.json();
    showSearchResults(data.results || []);
  } catch(_) {
    // Fallback: filter local
    const hits = state.services.filter(s => s.name.toLowerCase().includes(q.toLowerCase()));
    showSearchResults(hits);
  }
}

/* ── Renders ───────────────────────────────────────────────────────────── */
function renderQuickScroll(all) {
  const el = document.getElementById('quickScroll');
  const popular = POPULAR_IDS.map(id => all.find(s => s.id === id)).filter(Boolean);
  // Service-to-image mapping
  const svcImg = {
    'cleaning':'/img/svc-cleaning.jpg','plumbing':'/img/svc-plumbing.jpg',
    'electrical':'/img/svc-electrical.jpg','massage-swedish':'/img/svc-massage.jpg',
    'haircut-home':'/img/svc-haircut.jpg','pest-control':'/img/svc-pest.jpg',
    'appliance-repair':'/img/svc-appliance.jpg','manicure-pedicure':'/img/svc-manicure.jpg',
    'tutoring-academic':'/img/svc-tutoring.jpg','car-maintenance':'/img/svc-car.jpg'
  };
  if (!popular.length) {
    // Skeleton
    el.innerHTML = Array(6).fill(0).map(()=>`
      <div class="min-w-[170px] bg-white rounded-lg border border-slate-100 shadow-sm overflow-hidden">
        <div class="skeleton w-full h-28"></div>
        <div class="p-3">
          <div class="skeleton h-3 w-3/4 mb-2"></div>
          <div class="skeleton h-3 w-1/2"></div>
        </div>
      </div>`).join('');
    return;
  }
  el.innerHTML = popular.map(s => `
    <div class="min-w-[170px] bg-white rounded-lg border border-slate-100 shadow-sm overflow-hidden cursor-pointer hover:shadow-md transition-shadow" onclick="openService('${h(s.id)}')">
      <div class="w-full h-28 overflow-hidden">
        <img src="${svcImg[s.id] || '/img/svc-cleaning.jpg'}" alt="${h(s.name)}" class="w-full h-full object-cover" loading="lazy">
      </div>
      <div class="p-3">
        <h4 class="font-semibold text-sm text-slate-900 mb-0.5">${h(s.name)}</h4>
        <div class="flex items-center justify-between">
          <span class="text-primary font-semibold text-sm">${sfFmt(priceLabel(s))}</span>
          <span class="material-symbols-outlined text-slate-400 text-base">chevron_right</span>
        </div>
      </div>
    </div>`).join('');
}

function renderServicesGrid(all) {
  let services = filterServices(all);
  const el = document.getElementById('servicesContainer');
  const title = document.getElementById('servicesSectionTitle');
  const countBtn = document.getElementById('servicesCountBtn');

  const catName = state.currentCat === 'all' ? 'All' :
    state.currentCat.charAt(0).toUpperCase() + state.currentCat.slice(1);
  title.textContent = state.currentSub && state.currentSub !== 'All'
    ? `${catName} › ${state.currentSub}`
    : `${catName} Services`;
  countBtn.textContent = `${services.length} services`;

  if (!services.length) {
    el.innerHTML = `<div class="text-center py-10 px-5 text-slate-400">
      <div class="text-4xl mb-3">search</div>
      <div class="font-semibold text-slate-600">No services found</div>
      <div class="text-sm mt-1">Try a different filter</div>
    </div>`;
    return;
  }

  if (!all.length) {
    // Skeletons
    el.innerHTML = state.viewMode === 'grid'
      ? `<div class="grid grid-cols-2 gap-3">${Array(6).fill(0).map(()=>`
          <div class="bg-white rounded-lg border border-slate-100 shadow-sm overflow-hidden">
            <div class="skeleton h-20"></div>
            <div class="p-3">
              <div class="skeleton h-3 mb-1.5 rounded"></div>
              <div class="skeleton h-2.5 w-3/5 rounded"></div>
            </div>
          </div>`).join('')}</div>`
      : Array(4).fill(0).map(()=>`<div class="skeleton h-[72px] mb-2.5 rounded-lg"></div>`).join('');
    return;
  }

  if (state.viewMode === 'grid') {
    el.innerHTML = `<div class="grid grid-cols-2 gap-3">${services.map(s => `
      <div class="bg-white rounded-lg border border-slate-100 shadow-sm overflow-hidden cursor-pointer hover:shadow-md transition-shadow" onclick="openService('${h(s.id)}')">
        <div class="h-20 bg-slate-50 flex items-center justify-center relative">
          <span class="material-symbols-outlined text-slate-300" style="font-size:32px">${h(s.icon)}</span>
          ${s.category === 'personal' ? '<span class="absolute top-2 right-2 text-[10px] px-1.5 py-0.5 bg-primary text-white rounded font-bold">New</span>' : ''}
        </div>
        <div class="p-3">
          <div class="font-semibold text-sm mb-0.5 truncate">${h(s.name)}</div>
          <div class="text-primary font-semibold text-xs mb-0.5">${sfFmt(priceLabel(s))}</div>
          <div class="text-[10px] text-slate-400">${h(capFirst(s.subcategory || s.category))}</div>
        </div>
      </div>`).join('')}</div>`;
  } else {
    el.innerHTML = `<div class="space-y-2">${services.map(s => `
      <div class="flex items-center gap-3 bg-white p-3 rounded-lg border border-slate-100 shadow-sm cursor-pointer hover:shadow-md transition-shadow" onclick="openService('${h(s.id)}')">
        <div class="size-12 bg-slate-50 rounded-lg flex items-center justify-center flex-shrink-0"><span class="material-symbols-outlined text-slate-400" style="font-size:24px">${h(s.icon)}</span></div>
        <div class="flex-1 min-w-0">
          <div class="font-semibold text-sm truncate">${h(s.name)}</div>
          <div class="text-xs text-slate-400">${h(capFirst(s.subcategory || s.category))}</div>
        </div>
        <div class="text-primary font-semibold text-sm whitespace-nowrap">${sfFmt(priceLabel(s))}</div>
      </div>`).join('')}</div>`;
  }
}

function filterServices(all) {
  let s = all;
  if (state.currentCat !== 'all') s = s.filter(x => x.category === state.currentCat);
  if (state.currentSub && state.currentSub !== 'All')
    s = s.filter(x => x.subcategory === state.currentSub || x.category === state.currentSub);
  if (state.searchQuery)
    s = s.filter(x => x.name.toLowerCase().includes(state.searchQuery.toLowerCase()));
  return s;
}

function renderProviders() {
  const DEMO_PROVIDERS = [
    { name:'Maria Santos', role:'House Cleaner', emoji:'person', rating:4.9, rate_base:450, jobs:120 },
    { name:'Jose Reyes',   role:'Electrician',  emoji:'person', rating:4.8, rate_base:550, jobs:95 },
    { name:'Anna Cruz',    role:'Massage Therapist', emoji:'person', rating:5.0, rate_base:500, jobs:210 },
    { name:'Carlo Bautista', role:'Plumber',    emoji:'person', rating:4.7, rate_base:480, jobs:78 },
    { name:'Liza Flores',  role:'Hair Stylist', emoji:'person', rating:4.9, rate_base:350, jobs:150 },
    { name:'Mark Dela Cruz', role:'AV Tech',   emoji:'person', rating:4.6, rate_base:700, jobs:60 },
  ];
  const el = document.getElementById('providersScroll');
  el.innerHTML = DEMO_PROVIDERS.map(p => `
    <div class="flex items-center gap-4 bg-white p-4 rounded-lg border border-slate-100 shadow-sm cursor-pointer hover:shadow-md transition-shadow" onclick="goToProvider()">
      <div class="size-16 rounded-full bg-slate-200 flex items-center justify-center flex-shrink-0"><span class="material-symbols-outlined text-slate-400" style="font-size:28px">${p.emoji}</span></div>
      <div class="flex-1">
        <div class="flex items-center justify-between">
          <h4 class="font-bold">${h(p.name)}</h4>
          <div class="flex items-center gap-1">
            <span class="material-symbols-outlined text-primary text-sm fill-1">star</span>
            <span class="text-sm font-bold">${p.rating}</span>
          </div>
        </div>
        <p class="text-xs text-slate-500 mb-2">${h(p.role)}</p>
        <div class="flex gap-2">
          <span class="text-[10px] px-2 py-0.5 bg-primary/10 text-primary rounded-full font-bold">VERIFIED</span>
          <span class="text-[10px] px-2 py-0.5 bg-slate-100 text-slate-500 rounded-full">${p.jobs}+ Jobs</span>
        </div>
      </div>
    </div>`).join('');
}

/* ── Tab + Chips ───────────────────────────────────────────────────────── */
function switchTab(cat) {
  state.currentCat = cat;
  state.currentSub = null;
  // Highlight selected category icon in the grid
  document.querySelectorAll('#catTabs [data-cat]').forEach(t => {
    const isActive = t.dataset.cat === cat;
    t.classList.toggle('ring-2', isActive);
    t.classList.toggle('ring-primary', isActive);
    t.classList.toggle('rounded-lg', isActive);
  });
  renderSubChips(cat);
  renderServicesGrid(state.services);
}

function renderSubChips(cat) {
  const wrap = document.getElementById('subChipsWrap');
  const subs = SUBCATS[cat];
  if (!subs) { wrap.style.display = 'none'; return; }
  wrap.style.display = 'flex';
  wrap.innerHTML = subs.map(s => {
    const isActive = s === 'All' && !state.currentSub || state.currentSub === s;
    return `<div class="px-4 py-1.5 rounded-lg text-sm font-semibold whitespace-nowrap cursor-pointer transition-colors ${isActive ? 'bg-primary text-white' : 'bg-slate-100 text-slate-600 hover:bg-slate-200'}"
         onclick="switchSub('${s}')">${capFirst(s)}</div>`;
  }).join('');
}

function switchSub(sub) {
  state.currentSub = sub === 'All' ? null : sub;
  renderSubChips(state.currentCat);
  renderServicesGrid(state.services);
}

function toggleView() {
  state.viewMode = state.viewMode === 'grid' ? 'list' : 'grid';
  const icon = document.getElementById('viewIcon');
  if (state.viewMode === 'list') {
    icon.innerHTML = '<line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><line x1="3" y1="6" x2="3.01" y2="6"/><line x1="3" y1="12" x2="3.01" y2="12"/><line x1="3" y1="18" x2="3.01" y2="18"/>';
  } else {
    icon.innerHTML = '<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/>';
  }
  renderServicesGrid(state.services);
}

/* ── Search ─────────────────────────────────────────────────────────────── */
let searchTimer;
function onSearchInput(q) {
  state.searchQuery = q;
  clearTimeout(searchTimer);
  if (!q) { closeSearchResults(); return; }
  searchTimer = setTimeout(() => searchServices(q), 280);
}
function onSearchFocus() { if (state.searchQuery) searchServices(state.searchQuery); }
function onSearchBlur()  { setTimeout(closeSearchResults, 200); }

function showSearchResults(results) {
  const el = document.getElementById('searchResults');
  if (!results.length) {
    el.innerHTML = `<div class="p-4 text-center text-slate-400 text-sm">No results for &ldquo;${h(state.searchQuery)}&rdquo;</div>`;
  } else {
    el.innerHTML = results.slice(0,8).map(s => `
      <div class="flex items-center gap-3 px-4 py-3 hover:bg-slate-50 cursor-pointer transition-colors border-b border-slate-100 last:border-0" onmousedown="openService('${h(s.id)}')">
        <div class="size-10 bg-slate-100 rounded-lg flex items-center justify-center text-xl flex-shrink-0">${h(s.icon)}</div>
        <div class="flex-1 min-w-0">
          <div class="font-semibold text-sm truncate">${h(s.name)}</div>
          <div class="text-xs text-slate-400">${h(capFirst(s.category))}${s.subcategory ? ' › '+h(capFirst(s.subcategory)) : ''}</div>
        </div>
        <div class="text-primary font-bold text-sm whitespace-nowrap">${sfFmt(priceLabel(s))}</div>
      </div>`).join('');
  }
  el.classList.add('open');
}
function closeSearchResults() { document.getElementById('searchResults').classList.remove('open'); }

/* ── Promo Rotation ────────────────────────────────────────────────────── */
function startPromoRotation() {
  setInterval(() => {
    state.promoIndex = (state.promoIndex + 1) % PROMOS.length;
    const p = PROMOS[state.promoIndex];
    document.getElementById('promoBadge').textContent = p.badge;
    document.getElementById('promoTitle').textContent = p.title;
    document.getElementById('promoSub').textContent   = p.sub;
    // promoEmoji hidden in new design
    for (let i=0;i<3;i++) {
      document.getElementById(`dot${i}`).classList.toggle('active', i===state.promoIndex);
    }
  }, 4000);
}

/* ── Auth ───────────────────────────────────────────────────────────────── */
function handleAvatarTap() {
  if (state.user) { navTo('profile'); } else { openAuth(); }
}
function openAuth()   { document.getElementById('authModal').classList.add('open'); }
function closeAuth()  { document.getElementById('authModal').classList.remove('open'); }
function closeAuthOnOverlay(e) { if (e.target === e.currentTarget) closeAuth(); }
function switchToRegister() {
  document.getElementById('loginView').style.display='none';
  document.getElementById('registerView').style.display='block';
}
function switchToLogin() {
  document.getElementById('registerView').style.display='none';
  document.getElementById('loginView').style.display='block';
}

async function doLogin() {
  const email = document.getElementById('loginEmail').value.trim();
  const pass  = document.getElementById('loginPass').value;
  let ok = true;
  if (!email || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
    document.getElementById('loginEmailErr').classList.add('show'); ok = false;
  } else { document.getElementById('loginEmailErr').classList.remove('show'); }
  if (!pass) {
    document.getElementById('loginPassErr').classList.add('show'); ok = false;
  } else { document.getElementById('loginPassErr').classList.remove('show'); }
  if (!ok) return;

  const btn = document.getElementById('loginBtn');
  btn.disabled = true; btn.textContent = 'Signing in…';
  try {
    const res = await fetch(`${API}/auth/login`, {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ email, password: pass })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Login failed');
    state.token = data.access_token;
    state.user  = data.user;
    sessionStorage.setItem('sf_token', state.token);
    sessionStorage.setItem('sf_user', JSON.stringify(state.user));
    closeAuth();
    updateAvatar();
    updateGreeting();
    showToast(`Welcome back, ${state.user.full_name?.split(' ')[0] || 'there'}! `);
  } catch(e) {
    showToast('Login failed. Please check your credentials and try again.');
  } finally {
    btn.disabled = false; btn.textContent = 'Sign In';
  }
}

async function doRegister() {
  const name  = document.getElementById('regName').value.trim();
  const email = document.getElementById('regEmail').value.trim();
  const pass  = document.getElementById('regPass').value;
  const phone = document.getElementById('regPhone').value.trim();
  if (!name||!email||!pass) { showToast('Please fill in all required fields.'); return; }
  if (pass.length < 8)      { showToast('Password must be at least 8 characters.'); return; }

  const btn = document.getElementById('regBtn');
  btn.disabled = true; btn.textContent = 'Creating account…';
  try {
    const res = await fetch(`${API}/auth/register`, {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({ full_name:name, email, password:pass, phone: phone||undefined })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Registration failed');
    state.token = data.access_token;
    state.user  = data.user;
    sessionStorage.setItem('sf_token', state.token);
    sessionStorage.setItem('sf_user', JSON.stringify(state.user));
    closeAuth();
    updateAvatar();
    updateGreeting();
    showToast(`Welcome to SwiftFix, ${name.split(' ')[0]}!`);
  } catch(e) {
    showToast('Registration failed. Please try again.');
  } finally {
    btn.disabled = false; btn.textContent = 'Create Account';
  }
}

function continueAsGuest() {
  closeAuth();
  showToast('Browsing as guest. Sign in to book services.');
}

/* ── Navigation ─────────────────────────────────────────────────────────── */
function navTo(page) {
  // Update bottom nav active states
  const navLinks = document.querySelectorAll('nav a[href="#"]');
  const pages = ['home','search','bookings','profile'];
  navLinks.forEach((el,i) => {
    if (pages[i] === page) {
      el.classList.remove('text-slate-400');
      el.classList.add('text-primary');
    } else {
      el.classList.remove('text-primary');
      el.classList.add('text-slate-400');
    }
  });
  if (page === 'bookings' || page === 'profile') {
    if (!state.user) { openAuth(); return; }
  }
  if (page === 'search') { document.getElementById('searchInput').focus(); return; }
  if (page === 'bookings') { window.location.href = '/customer-dashboard.html'; return; }
  if (page === 'profile') { window.location.href = '/customer-dashboard.html'; return; }
}

function openService(id) {
  if (!state.user) { openAuth(); return; }
  window.location.href = `/booking.html?service=${id}`;
}

function openBookingFlow() {
  if (!state.user) { openAuth(); return; }
  window.location.href = '/booking.html';
}

function openNotifications() { showToast('Notifications coming soon.'); }
function openLocationPicker() { showToast('Location picker coming soon.'); }
function openFilters()        { showToast('Advanced filters coming soon.'); }
function handlePromoTap()     { if (!state.user) openAuth(); else showToast('Promo applied!'); }
function goToProviders()      { showToast('Provider directory coming soon.'); }
function goToProvider()       { if (!state.user) { openAuth(); return; } showToast('Provider profile coming soon.'); }

/* ── Toast ──────────────────────────────────────────────────────────────── */
let toastTimer;
function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove('show'), 3000);
}

/* ── Helpers ─────────────────────────────────────────────────────────────── */
function priceLabel(s) {
  if (s.rate_range) return s.rate_range + '/hr';
  if (s.price_range) return s.price_range;
  return '—';
}
function capFirst(str) {
  if (!str) return '';
  return str.charAt(0).toUpperCase() + str.slice(1);
}

/* ── Fallback catalog (mirrors backend exactly) ──────────────────────── */
const FALLBACK_CATALOG = [
  {id:'plumbing',name:'Plumbing',icon:'build',category:'home',subcategory:'repair',price_range:'500-2500'},
  {id:'electrical',name:'Electrical',icon:'bolt',category:'home',subcategory:'repair',price_range:'450-3000'},
  {id:'appliance-repair',name:'Appliance Repair',icon:'power',category:'home',subcategory:'repair',price_range:'500-2300'},
  {id:'hvac',name:'HVAC / Aircon',icon:'ac_unit',category:'home',subcategory:'repair',price_range:'650-4000'},
  {id:'roofing',name:'Roofing',icon:'roofing',category:'home',subcategory:'repair',price_range:'950-6500'},
  {id:'welding',name:'Welding & Metalwork',icon:'settings',category:'home',subcategory:'repair',price_range:'650-3500'},
  {id:'carpentry',name:'Carpentry',icon:'carpenter',category:'home',subcategory:'repair',price_range:'750-4500'},
  {id:'glass-repair',name:'Glass & Window Repair',icon:'window',category:'home',subcategory:'repair',price_range:'450-2500'},
  {id:'cleaning',name:'House Cleaning',icon:'cleaning_services',category:'home',subcategory:'cleaning',price_range:'400-2500'},
  {id:'deep-cleaning',name:'Deep Cleaning',icon:'water_drop',category:'home',subcategory:'cleaning',price_range:'800-4000'},
  {id:'carpet-cleaning',name:'Carpet Cleaning',icon:'cleaning_services',category:'home',subcategory:'cleaning',price_range:'500-2000'},
  {id:'sofa-cleaning',name:'Sofa & Upholstery',icon:'weekend',category:'home',subcategory:'cleaning',price_range:'500-2500'},
  {id:'post-construction',name:'Post-Construction Cleaning',icon:'apartment',category:'home',subcategory:'cleaning',price_range:'1200-5000'},
  {id:'disinfection',name:'Disinfection Service',icon:'coronavirus',category:'home',subcategory:'cleaning',price_range:'800-3500'},
  {id:'landscaping',name:'Landscaping',icon:'park',category:'home',subcategory:'outdoor',price_range:'650-4000'},
  {id:'pest-control',name:'Pest Control',icon:'shield',category:'home',subcategory:'outdoor',price_range:'650-2000'},
  {id:'pool-maintenance',name:'Pool Maintenance',icon:'pool',category:'home',subcategory:'outdoor',price_range:'650-3000'},
  {id:'gutter-services',name:'Gutter Services',icon:'roofing',category:'home',subcategory:'outdoor',price_range:'650-2500'},
  {id:'tree-trimming',name:'Tree Trimming',icon:'yard',category:'home',subcategory:'outdoor',price_range:'800-4000'},
  {id:'painting',name:'Painting',icon:'palette',category:'home',subcategory:'renovation',price_range:'950-4500'},
  {id:'flooring',name:'Flooring',icon:'forest',category:'home',subcategory:'renovation',price_range:'1500-6000'},
  {id:'hardscaping',name:'Hardscaping',icon:'landscape',category:'home',subcategory:'renovation',price_range:'3000-11500'},
  {id:'garage-renovation',name:'Garage Renovation',icon:'door_front',category:'home',subcategory:'renovation',price_range:'2000-7500'},
  {id:'tiling',name:'Tiling',icon:'square',category:'home',subcategory:'renovation',price_range:'1200-5500'},
  {id:'ceiling-work',name:'Ceiling / Drywall',icon:'construction',category:'home',subcategory:'renovation',price_range:'1000-5000'},
  {id:'solar-installation',name:'Solar Installation',icon:'solar_power',category:'home',subcategory:'renovation',price_range:'3000-12500'},
  {id:'home-automation',name:'Home Automation',icon:'smartphone',category:'home',subcategory:'renovation',price_range:'950-5000'},
  {id:'cctv-installation',name:'CCTV Installation',icon:'photo_camera',category:'home',subcategory:'renovation',price_range:'2500-8000'},
  {id:'car-maintenance',name:'Car Maintenance',icon:'directions_car',category:'home',subcategory:'auto',price_range:'450-2500'},
  {id:'car-wash',name:'Car Wash (At-Home)',icon:'shower',category:'home',subcategory:'auto',price_range:'250-800'},
  {id:'haircut-home',name:'Haircut (Home Visit)',icon:'content_cut',category:'personal',subcategory:'beauty',price_range:'200-600'},
  {id:'hair-color',name:'Hair Coloring',icon:'content_cut',category:'personal',subcategory:'beauty',price_range:'500-2500'},
  {id:'hair-treatment',name:'Hair Treatment',icon:'spa',category:'personal',subcategory:'beauty',price_range:'400-1800'},
  {id:'manicure-pedicure',name:'Manicure & Pedicure',icon:'brush',category:'personal',subcategory:'beauty',price_range:'300-900'},
  {id:'facial',name:'Facial Treatment',icon:'hot_tub',category:'personal',subcategory:'beauty',price_range:'400-1500'},
  {id:'makeup',name:'Makeup Artist',icon:'face_retouching_natural',category:'personal',subcategory:'beauty',price_range:'800-3500'},
  {id:'eyebrow-lash',name:'Eyebrow & Lash',icon:'visibility',category:'personal',subcategory:'beauty',price_range:'350-1200'},
  {id:'waxing',name:'Waxing',icon:'face',category:'personal',subcategory:'beauty',price_range:'300-1000'},
  {id:'massage-swedish',name:'Swedish Massage',icon:'spa',category:'personal',subcategory:'wellness',price_range:'450-1200'},
  {id:'massage-shiatsu',name:'Shiatsu Massage',icon:'volunteer_activism',category:'personal',subcategory:'wellness',price_range:'450-1200'},
  {id:'massage-hilot',name:'Hilot (Traditional)',icon:'yard',category:'personal',subcategory:'wellness',price_range:'350-900'},
  {id:'massage-sports',name:'Sports Massage',icon:'directions_run',category:'personal',subcategory:'wellness',price_range:'500-1500'},
  {id:'foot-reflexology',name:'Foot Reflexology',icon:'self_improvement',category:'personal',subcategory:'wellness',price_range:'300-800'},
  {id:'personal-training',name:'Personal Training',icon:'fitness_center',category:'personal',subcategory:'wellness',price_range:'400-1200'},
  {id:'yoga-instructor',name:'Yoga Instructor',icon:'self_improvement',category:'personal',subcategory:'wellness',price_range:'400-1000'},
  {id:'diet-consultation',name:'Nutrition Consultation',icon:'restaurant',category:'personal',subcategory:'wellness',price_range:'500-1500'},
  {id:'laundry-service',name:'Laundry Service',icon:'checkroom',category:'personal',subcategory:'household',price_range:'150-600'},
  {id:'ironing',name:'Ironing',icon:'local_laundry_service',category:'personal',subcategory:'household',price_range:'100-400'},
  {id:'cooking',name:'Personal Cook',icon:'restaurant',category:'personal',subcategory:'household',price_range:'500-2000'},
  {id:'grocery-shopping',name:'Grocery Shopping',icon:'shopping_cart',category:'personal',subcategory:'household',price_range:'150-500'},
  {id:'errand-running',name:'Errand Running',icon:'inventory_2',category:'personal',subcategory:'household',price_range:'150-500'},
  {id:'pet-grooming',name:'Pet Grooming',icon:'pets',category:'personal',subcategory:'household',price_range:'350-1500'},
  {id:'pet-sitting',name:'Pet Sitting',icon:'pets',category:'personal',subcategory:'household',price_range:'300-800'},
  {id:'tutoring-academic',name:'Academic Tutoring',icon:'school',category:'personal',subcategory:'tutoring',price_range:'300-800'},
  {id:'music-lessons',name:'Music Lessons',icon:'music_note',category:'personal',subcategory:'tutoring',price_range:'350-900'},
  {id:'language-tutoring',name:'Language Tutoring',icon:'record_voice_over',category:'personal',subcategory:'tutoring',price_range:'300-800'},
  {id:'computer-lessons',name:'Computer Lessons',icon:'computer',category:'personal',subcategory:'tutoring',price_range:'300-700'},
  {id:'restaurant-staff',name:'Restaurant Staff',icon:'restaurant',category:'staffing',rate_range:'80-250'},
  {id:'event-staff',name:'Event Staff',icon:'celebration',category:'staffing',rate_range:'100-400'},
  {id:'healthcare-support',name:'Healthcare Support',icon:'local_hospital',category:'staffing',rate_range:'100-280'},
  {id:'elderly-care',name:'Elderly Care',icon:'elderly',category:'staffing',rate_range:'80-220'},
  {id:'hotel-staff',name:'Hotel Staff',icon:'hotel',category:'staffing',rate_range:'80-220'},
  {id:'office-support',name:'Office Support',icon:'work',category:'staffing',rate_range:'80-220'},
  {id:'childcare',name:'Childcare',icon:'child_care',category:'staffing',rate_range:'70-200'},
  {id:'retail-staff',name:'Retail Staff',icon:'shopping_bag',category:'staffing',rate_range:'70-180'},
];


// ─── H-07: Inline handler bindings (moved from HTML for CSP compliance) ──────
// Event handlers previously written as onclick="..." in HTML are bound here
// so that script-src 'unsafe-inline' can be removed from CSP.

function elById(id) { return document.getElementById(id); }

document.addEventListener('DOMContentLoaded', function() {
  // ── Header buttons ──────────────────────────────────────────────────────────
  var notifBtn = document.querySelector('button[aria-label="Notifications"]');
  if (notifBtn) notifBtn.addEventListener('click', function() { openNotifications(); });
  elById('avatarBtn') && elById('avatarBtn').addEventListener('click', function() { handleAvatarTap(); });

  // ── Search ──────────────────────────────────────────────────────────────────
  elById('searchInput') && elById('searchInput').addEventListener('input', function() { onSearchInput(this.value); });
  elById('searchInput') && elById('searchInput').addEventListener('focus', function() { onSearchFocus(); });
  elById('searchInput') && elById('searchInput').addEventListener('blur', function() { onSearchBlur(); });

  // ── Category tabs (delegated via data-cat) ──────────────────────────────────
  document.querySelectorAll('[data-cat]').forEach(function(el) {
    el.addEventListener('click', function() { switchTab(this.dataset.cat); });
  });

  elById('promoBanner') && elById('promoBanner').addEventListener('click', function() { handlePromoTap(); });
  elById('viewToggleBtn') && elById('viewToggleBtn').addEventListener('click', function() { toggleView(); });

  // ── Auth modal ──────────────────────────────────────────────────────────────
  elById('authModal') && elById('authModal').addEventListener('click', function(e) { closeAuthOnOverlay(e); });
  elById('loginBtn') && elById('loginBtn').addEventListener('click', function() { doLogin(); });
  elById('regBtn') && elById('regBtn').addEventListener('click', function() { doRegister(); });
  // Auth modal switch links (delegated — these have inline onclick but adding JS bindings for CSP)
  document.querySelectorAll('#authModal button').forEach(function(btn) {
    var text = btn.textContent.trim();
    if (text === 'Sign up') btn.addEventListener('click', function() { switchToRegister(); });
    if (text === 'Sign in') btn.addEventListener('click', function() { switchToLogin(); });
  });
});
