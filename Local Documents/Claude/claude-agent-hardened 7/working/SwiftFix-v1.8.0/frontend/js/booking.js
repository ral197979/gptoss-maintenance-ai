
// ── Locale-aware price formatter ──────────────────────────────────────────
function sfFmt(amount) {
  if (window.SFLocale && window.SFLocale.fmt) return window.SFLocale.fmt(amount);
  const _fb = (window.SFLocale && window.SFLocale.symbol) || '₱';
  return _fb + Math.round(amount).toLocaleString();
}
function sfSym() {
  return (window.SFLocale && window.SFLocale.symbol) || '₱';
}
/* SwiftFix — booking.js (extracted from booking.html for CSP compliance) */

/** h(str) — HTML-escape user/API-supplied strings before innerHTML injection. */
function h(str) {
  return String(str == null ? '' : str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}
/* ════════════════════════════════════════════════════════════════════════
   STATE
════════════════════════════════════════════════════════════════════════ */
const API = '/api';
const URGENCY_FEES = { standard: 0, same_day: 150, emergency: 350 };
const INSURANCE_COST = 149;

let state = {
  step: 1,
  serviceId: null,
  service: null,
  selectedTasks: [],
  urgency: 'standard',
  notes: '',
  location: '',
  basePrice: 0,
  selectedProvider: null,
  selectedDate: null,
  selectedTime: null,
  paymentMethod: 'gcash',
  insuranceEnabled: false,
  promoCode: '',
  promoDiscount: 0,
  token: null,
  user: null,
  assetId: null,        // v25.7.0: linked asset
  assetName: null,      // v25.7.0: linked asset name (for confirmation)
};

/* ════════════════════════════════════════════════════════════════════════
   BOOT
════════════════════════════════════════════════════════════════════════ */
document.addEventListener('DOMContentLoaded', () => {
  // Auth check
  state.token = sessionStorage.getItem('sf_token');
  try { state.user = JSON.parse(sessionStorage.getItem('sf_user')); } catch(_) {}
  if (!state.token) { window.location.href = '/?auth=1'; return; }

  // Get service + regional pricing params from query string
  // These are set by pricing.html when user taps "Book Now" on a specific task
  const params = new URLSearchParams(window.location.search);
  state.serviceId     = params.get('service') || 'cleaning';
  state.preselTask    = params.get('task')    || null;   // task name from pricing page
  state.regionCode    = params.get('region')  || 'PH';   // region code
  state.regionCity    = params.get('city')    || 'Manila';
  state.presetPrice   = params.get('price')   ? parseInt(params.get('price')) : null;

  // Show region pill in header if we came from pricing page
  if (params.get('region')) {
    const REGION_FLAGS = { PH:'🇵🇭', US:'🇺🇸', GB:'🇬🇧', CA:'🇨🇦', AU:'🇦🇺', IN:'🇮🇳' };
    const pill = document.getElementById('regionPill');
    if (pill) {
      pill.textContent = `${REGION_FLAGS[state.regionCode]||'public'} ${state.regionCity}`;
      pill.style.display = 'inline-flex';
    }
  }

  // Redirect staffing services to dedicated staffing booking flow
  const STAFFING_IDS = ['restaurant-staff','event-staff','healthcare-support','elderly-care',
    'hotel-staff','office-support','childcare','retail-staff','security','driver',
    'staffing','restaurant','hotel','catering','event'];
  if (STAFFING_IDS.some(id => state.serviceId === id || state.serviceId?.startsWith(id))) {
    window.location.replace('staffing-booking.html?service=' + encodeURIComponent(state.serviceId));
    return;
  }

  loadService();
  renderDatePicker();
  renderTimePicker();
});

/* ════════════════════════════════════════════════════════════════════════
   SERVICE LOADER
════════════════════════════════════════════════════════════════════════ */
async function loadService() {
  try {
    const res = await fetch(`${API}/services/catalog/${state.serviceId}`);
    if (!res.ok) throw new Error();
    const data = await res.json();
    state.service = data.service;
  } catch(_) {
    // Fallback from inline catalog
    state.service = INLINE_CATALOG.find(s => s.id === state.serviceId) || INLINE_CATALOG[0];
    _showDemoBanner();
  }
  renderServiceHero();
  renderTaskList();
  updatePriceSummary();
  loadAssetSuggestions();  // v25.7.0: asset linking
  // Pre-select task if coming from pricing page
  if (state.preselTask) {
    setTimeout(() => {
      // Find matching task row and click it
      document.querySelectorAll('.task-row').forEach(row => {
        if (row.dataset.label === state.preselTask) row.click();
      });
    }, 200);
  }
}

// ── v25.7.0: Asset Linking ──────────────────────────────────────────────────
async function loadAssetSuggestions() {
  if (!state.token) return;
  const container = document.getElementById('assetLinkSection');
  if (!container) return;

  try {
    const res = await fetch('/api/v1/assets/suggest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${state.token}` },
      body: JSON.stringify({ service_type: state.serviceId })
    });
    const data = await res.json();
    if (data.success && data.all_assets && data.all_assets.length > 0) {
      renderAssetDropdown(data.matching_assets, data.all_assets);
    }
  } catch(_) {
    // No assets or API unavailable — section stays hidden
  }
}

function renderAssetDropdown(matching, all) {
  const container = document.getElementById('assetLinkSection');
  if (!container) return;
  container.classList.remove('hidden');

  const options = all.map(a => {
    const isMatch = matching.some(m => m.id === a.id);
    const suffix = isMatch ? ' (recommended)' : '';
    return `<option value="${a.id}" ${isMatch ? 'class="font-semibold"' : ''}>${h(a.name)}${suffix}</option>`;
  }).join('');

  container.innerHTML = `
    <div class="mt-4 bg-orange-50 rounded-xl p-4">
      <div class="flex items-center gap-2 mb-2">
        <span class="material-symbols-outlined text-primary text-lg">inventory_2</span>
        <p class="text-sm font-semibold text-slate-700">Link to Asset</p>
      </div>
      <select class="w-full border border-slate-200 rounded-lg px-3 py-2.5 text-sm bg-white focus:border-primary focus:ring-1 focus:ring-primary outline-none"
              onchange="selectAssetForBooking(this)">
        <option value="">No asset linked</option>
        ${options}
      </select>
      <p class="text-[11px] text-slate-500 mt-1.5">Link this booking to a registered asset to build its service history</p>
    </div>`;
}

function selectAssetForBooking(select) {
  state.assetId = select.value ? parseInt(select.value) : null;
  state.assetName = select.value ? select.options[select.selectedIndex].text.replace(/ \(recommended\)$/, '') : null;
}

function renderServiceHero() {
  const s = state.service;
  document.getElementById('heroIcon').textContent  = s.icon || 'build';
  document.getElementById('heroCat').textContent   = capFirst(s.category) + ' Services';
  document.getElementById('heroName').textContent  = s.name;
  document.getElementById('co-icon').textContent   = s.icon || 'build';

  // If we have a preset price from the regional pricing page, display that
  if (state.presetPrice) {
    const sym = { PH:'₱', US:'$', GB:'£', CA:'CA$', AU:'A$', IN:'₹' }[state.regionCode] || '₱';
    document.getElementById('heroPrice').textContent = `${sym}${state.presetPrice.toLocaleString()}`;
    state.basePrice = state.presetPrice;
  } else {
    document.getElementById('heroPrice').textContent = sfSym() + (s.price_range || s.rate_range || '—');
    // Extract mid-range price for calculations
    const range = (s.price_range || '500-1500').split('-');
    state.basePrice = Math.round((parseInt(range[0]) + parseInt(range[1])) / 2);
  }
  document.getElementById('topBarTitle').textContent = s.name;
}

/* ════════════════════════════════════════════════════════════════════════
   STEP 1 — SERVICE DETAILS
════════════════════════════════════════════════════════════════════════ */
const TASKS_BY_SERVICE = {
  plumbing:          [{label:'Leaking pipe/faucet',p:450},{label:'Clogged drain',p:400},{label:'Toilet repair',p:500},{label:'Pipe installation',p:800},{label:'Water heater',p:650}],
  electrical:        [{label:'Outlet/switch replacement',p:350},{label:'Breaker issue',p:500},{label:'Light fixture',p:400},{label:'Full rewiring',p:1200},{label:'New circuit',p:700}],
  cleaning:          [{label:'Living room & bedrooms',p:400},{label:'Kitchen deep clean',p:350},{label:'Bathroom scrub',p:300},{label:'Windows',p:200},{label:'Full house',p:1200}],
  'hvac':            [{label:'AC cleaning (1 unit)',p:600},{label:'AC repair',p:900},{label:'Installation',p:1800},{label:'Gas top-up',p:700},{label:'Duct cleaning',p:1200}],
  'massage-swedish': [{label:'60-minute full body',p:650},{label:'90-minute full body',p:950},{label:'Back & shoulder only',p:450}],
  'massage-hilot':   [{label:'60-minute hilot',p:450},{label:'90-minute hilot',p:700},{label:'Post-partum hilot',p:600}],
  'haircut-home':    [{label:'Regular haircut',p:250},{label:'Haircut + styling',p:400},{label:'Kids haircut',p:200}],
  painting:          [{label:'Single room interior',p:1500},{label:'Full interior repaint',p:4000},{label:'Exterior facade',p:3500},{label:'Touch-ups',p:800}],
  default:           [{label:'Standard service',p:500},{label:'Premium service',p:900},{label:'Full package',p:1400}],
};

function renderTaskList() {
  const tasks = TASKS_BY_SERVICE[state.serviceId] || TASKS_BY_SERVICE.default;
  const el = document.getElementById('taskList');
  el.innerHTML = tasks.map((t, i) => `
    <label class="task-row relative flex items-center p-4 rounded-xl border border-slate-200 bg-white cursor-pointer hover:border-primary/50 transition-all" id="task_${i}" data-label="${h(t.label)}" onclick="toggleTask(${i},${t.p},'${esc(t.label)}')">
      <input class="w-5 h-5 text-primary focus:ring-primary border-slate-300" name="service" type="radio">
      <div class="ml-4 flex-1">
        <p class="font-bold text-sm">${h(t.label)}</p>
      </div>
      <p class="font-bold text-primary text-sm">${sfFmt(t.p)}</p>
    </label>`).join('');
  state._tasks = tasks;
}

function toggleTask(i, price, label) {
  const el = document.getElementById(`task_${i}`);
  const idx = state.selectedTasks.findIndex(t => t.label === label);
  if (idx >= 0) {
    state.selectedTasks.splice(idx, 1);
    el.classList.remove('border-primary', 'bg-primary/5');
    el.classList.add('border-slate-200');
    const radio = el.querySelector('input[type="radio"]');
    if (radio) radio.checked = false;
  } else {
    state.selectedTasks.push({ label, price });
    el.classList.add('border-primary', 'bg-primary/5');
    el.classList.remove('border-slate-200');
    const radio = el.querySelector('input[type="radio"]');
    if (radio) radio.checked = true;
  }
  updatePriceSummary();
  updateCTAState();
}

function selectUrgency(el, val) {
  document.querySelectorAll('.urgency-btn').forEach(b => {
    b.classList.remove('border-primary', 'bg-primary/5', 'border-2');
    b.classList.add('border-slate-200', 'border');
    const label = b.querySelector('.text-xs.font-bold');
    if (label) { label.classList.remove('text-primary'); label.classList.add('text-slate-700'); }
  });
  el.classList.remove('border-slate-200', 'border');
  el.classList.add('border-primary', 'bg-primary/5', 'border-2');
  const activeLabel = el.querySelector('.text-xs.font-bold');
  if (activeLabel) { activeLabel.classList.remove('text-slate-700'); activeLabel.classList.add('text-primary'); }
  state.urgency = val;
  updatePriceSummary();
}

function updatePriceSummary() {
  const taskTotal = state.selectedTasks.reduce((a, t) => a + t.price, 0);
  const urgencyFee = URGENCY_FEES[state.urgency] || 0;
  const total = taskTotal + urgencyFee;
  state.calculatedTotal = total;

  const baseAmt = taskTotal ? sfFmt(taskTotal) : '—';
  const sym = (window.SFLocale && window.SFLocale.symbol) || '₱';
  const urgencyAmt = urgencyFee ? `+${sym}${urgencyFee}` : `${sym}0`;
  const est = total ? sfFmt(total) : '—';

  setTxt('baseAmt', baseAmt);
  setTxt('urgencyFeeAmt', urgencyAmt);
  setTxt('estTotal1', est);
  setTxt('estTotal3', est);
  updateCheckoutPrices();
}

function updateCTAState() {
  const btn = document.getElementById('ctaBtn');
  const sub = document.getElementById('ctaSub');
  if (state.step === 1) {
    const ok = state.selectedTasks.length > 0;
    btn.disabled = !ok;
    sub.textContent = ok
      ? `${state.selectedTasks.length} task(s) selected · ${state.calculatedTotal ? sfFmt(state.calculatedTotal) : '—'}`
      : 'Select at least one task to continue';
  }
}

/* ════════════════════════════════════════════════════════════════════════
   STEP 2 — PROVIDER SELECTION
════════════════════════════════════════════════════════════════════════ */
const DEMO_PROVIDERS = [
  { id:1, name:'Maria Santos',    emoji:'person', position:'House Cleaner',     rating:4.9, reviews:127, rate_usd:420, rate_base:420, rate:'₱420/hr', dist:'1.2km', jobs:312, tags:['Background checked','Insured','TESDA certified'], matchScore:98 },
  { id:2, name:'Jose Reyes',      emoji:'person', position:'Plumber & HVAC',    rating:4.8, reviews:89,  rate_usd:550, rate_base:550, rate:'₱550/hr', dist:'2.1km', jobs:205, tags:['Background checked','Licensed'],              matchScore:94 },
  { id:3, name:'Anna Cruz',       emoji:'person', position:'Wellness Therapist', rating:5.0, reviews:64,  rate_usd:500, rate_base:500, rate:'₱500/hr', dist:'0.9km', jobs:180, tags:['Certified therapist','Insured'],              matchScore:91 },
  { id:4, name:'Carlo Bautista',  emoji:'person', position:'Electrician',       rating:4.7, reviews:145, rate_usd:480, rate_base:480, rate:'₱480/hr', dist:'3.5km', jobs:430, tags:['Licensed','Background checked'],              matchScore:87 },
  { id:5, name:'Liza Flores',     emoji:'person', position:'Hair Stylist',      rating:4.9, reviews:203, rate_usd:350, rate_base:350, rate:'₱350/hr', dist:'1.8km', jobs:560, tags:['TESDA NCII','Insured'],                       matchScore:85 },
];

async function loadProviders() {
  const el = document.getElementById('providerList');
  // Show skeletons
  el.innerHTML = `<div class="space-y-3">${Array(3).fill('<div class="skeleton h-28 rounded-xl"></div>').join('')}</div>`;

  let providers = [];
  try {
    const loc = document.getElementById('locationInput').value || 'Metro Manila';
    const res = await fetch(`${API}/v1/matching/find`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Authorization': `Bearer ${state.token}` },
      body: JSON.stringify({ service_type: state.serviceId, location: loc, limit: 5 })
    });
    if (res.ok) {
      const data = await res.json();
      if (data.matches && data.matches.length) {
        providers = data.matches;
        renderProviderCards(providers, true);
        return;
      }
    }
  } catch(_) {}

  // Fallback to demo providers
  await new Promise(r => setTimeout(r, 800)); // simulate load
  renderProviderCards(DEMO_PROVIDERS, false);
}

function renderProviderCards(providers, fromAPI) {
  const el = document.getElementById('providerList');
  if (!providers.length) {
    el.innerHTML = `<div class="text-center py-10 px-5 text-slate-400">
      <div class="text-4xl mb-3"></div>
      <div class="font-semibold text-slate-600">No providers found nearby</div>
      <div class="text-sm mt-1">Try expanding your location or changing the service.</div>
    </div>`;
    return;
  }

  el.innerHTML = providers.map((p, i) => {
    const name     = fromAPI ? (p.name || 'Provider') : p.name;
    const emoji    = fromAPI ? 'person' : p.emoji;
    const rating   = fromAPI ? (p.rating || 4.5) : p.rating;
    const reviews  = fromAPI ? (p.total_reviews || 0) : p.reviews;
    const rate     = fromAPI ? `${sfFmt(p.hourly_rate || 0)}/hr` : (p.rate_usd ? `${sfFmt(p.rate_usd)}/hr` : p.rate);
    const dist     = fromAPI ? (p.distance ? `${p.distance.toFixed(1)}km` : '—') : p.dist;
    const jobs     = fromAPI ? (p.total_jobs_completed || 0) : p.jobs;
    const score    = fromAPI ? Math.round((p.match_score || .85) * 100) : p.matchScore;
    const tags     = fromAPI ? (p.tags || ['Verified']) : p.tags;

    return `
    <div class="provider-card flex items-start gap-4 p-4 border border-slate-200 rounded-xl mb-3 cursor-pointer hover:border-primary/50 hover:shadow-md transition-all relative" id="pcard_${p.id}" onclick="selectProvider(${p.id},'${esc(name)}','${esc(rate)}')">
      ${i === 0 ? `<div class="absolute top-3 right-3 flex items-center gap-1 px-2.5 py-1 bg-green-50 rounded-full text-[11px] font-bold text-green-700">
        <span class="material-symbols-outlined text-green-600 !text-[14px]">verified</span>${score}% match</div>` : ''}
      <div class="size-14 rounded-full bg-primary/10 flex items-center justify-center flex-shrink-0"><span class="material-symbols-outlined text-2xl">${h(emoji)}</span></div>
      <div class="flex-1 min-w-0">
        <div class="font-bold text-[15px] mb-0.5">${h(name)}</div>
        <div class="text-xs text-slate-500 mb-2">${h(p.position || '')} · ${h(dist)} away · ${Number(jobs)} jobs</div>
        <div class="flex flex-wrap gap-1 mb-2">
          ${tags.slice(0,3).map(t => `<span class="text-[10px] px-2 py-0.5 rounded-full font-semibold ${t.toLowerCase().includes('background') || t.toLowerCase().includes('certif') || t.toLowerCase().includes('insured') ? 'bg-green-50 text-green-700' : 'bg-slate-100 text-slate-500'}">${h(t)}</span>`).join('')}
        </div>
        <div class="flex items-center gap-2">
          <span class="material-symbols-outlined text-primary text-sm fill-1">star</span>
          <span class="text-sm font-bold">${h(rating)}</span>
          <span class="text-xs text-slate-400">(${Number(reviews)})</span>
          <span class="flex-1"></span>
          <span class="text-primary font-bold text-sm">${h(rate)}</span>
        </div>
      </div>
    </div>`;
  }).join('');
}

function selectProvider(id, name, rate) {
  document.querySelectorAll('.provider-card').forEach(c => {
    c.classList.remove('border-primary', 'bg-primary/5');
    c.classList.add('border-slate-200');
  });
  const card = document.getElementById(`pcard_${id}`);
  if (card) {
    card.classList.remove('border-slate-200');
    card.classList.add('border-primary', 'bg-primary/5');
  }
  state.selectedProvider = { id, name, rate };
  setTxt('schedProvider', name);
  setTxt('co-provider', name);
  document.getElementById('ctaBtn').disabled = false;
  document.getElementById('ctaSub').textContent = `${name} selected`;
}

/* ════════════════════════════════════════════════════════════════════════
   STEP 3 — SCHEDULE
════════════════════════════════════════════════════════════════════════ */
function renderDatePicker() {
  const targets = ['dateScroll', 'dateScroll3'];
  const days = ['Sun','Mon','Tue','Wed','Thu','Fri','Sat'];
  const months = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  const today = new Date();
  let html = '';
  for (let i = 0; i < 14; i++) {
    const d = new Date(today);
    d.setDate(today.getDate() + i);
    const iso = d.toISOString().split('T')[0];
    const isToday = i === 0;
    html += `<div class="date-btn flex flex-col items-center justify-center min-w-[64px] h-20 rounded-xl border border-slate-200 bg-white cursor-pointer transition-all hover:border-primary/50${isToday ? ' !text-primary' : ''}" data-date="${iso}" onclick="selectDate(this,'${iso}',${d.getDate()},'${days[d.getDay()]}, ${months[d.getMonth()]} ${d.getDate()}')">
      <span class="text-xs font-medium text-slate-500 uppercase">${days[d.getDay()]}</span>
      <span class="text-xl font-bold">${d.getDate()}</span>
    </div>`;
  }
  targets.forEach(id => {
    const el = document.getElementById(id);
    if (el) el.innerHTML = html;
  });
}

function renderTimePicker() {
  const slots = ['8:00 AM','9:00 AM','10:00 AM','11:00 AM','1:00 PM','2:00 PM','3:00 PM','4:00 PM','5:00 PM'];
  const unavailable = ['11:00 AM','4:00 PM'];
  const targets = ['timeGrid', 'timeGrid3'];
  const html = slots.map(t => {
    const un = unavailable.includes(t);
    return `<div class="time-btn px-4 py-2.5 rounded-lg border font-medium text-sm text-center cursor-pointer transition-all ${un ? 'bg-slate-50 text-slate-300 cursor-not-allowed border-slate-100' : 'border-slate-200 bg-white hover:border-primary/50 text-slate-700'}" data-time="${t}"
      onclick="${un ? '' : `selectTime(this,'${t}')`}">${t}</div>`;
  }).join('');
  targets.forEach(id => {
    const el = document.getElementById(id);
    if (el) el.innerHTML = html;
  });
}

function selectDate(el, iso, num, label) {
  document.querySelectorAll('.date-btn').forEach(b => {
    b.classList.remove('bg-primary', 'text-white', 'shadow-sm', 'border-primary');
    b.classList.add('border-slate-200', 'bg-white');
    b.querySelectorAll('span').forEach(s => { s.classList.remove('text-white'); });
  });
  el.classList.remove('border-slate-200', 'bg-white');
  el.classList.add('bg-primary', 'text-white', 'shadow-sm', 'border-primary');
  el.querySelectorAll('span').forEach(s => { s.classList.add('text-white'); });
  state.selectedDate = { iso, label };
  updateScheduleSummary();
}

function selectTime(el, time) {
  document.querySelectorAll('.time-btn').forEach(b => {
    if (!b.classList.contains('cursor-not-allowed')) {
      b.classList.remove('border-primary', 'bg-primary', 'text-white');
      b.classList.add('border-slate-200', 'bg-white', 'text-slate-700');
    }
  });
  el.classList.remove('border-slate-200', 'bg-white', 'text-slate-700');
  el.classList.add('border-primary', 'bg-primary', 'text-white');
  state.selectedTime = time;
  updateScheduleSummary();
  document.getElementById('ctaBtn').disabled = !state.selectedDate;
  document.getElementById('ctaSub').textContent = state.selectedDate
    ? `${state.selectedDate.label} at ${time}` : 'Select a date too';
}

function updateScheduleSummary() {
  if (state.selectedDate && state.selectedTime) {
    const dt = `${state.selectedDate.label} at ${state.selectedTime}`;
    setTxt('schedDateTime', dt);
    setTxt('co-schedule', dt);
  }
  if (state.service) setTxt('schedService', state.service.name);
}

/* ════════════════════════════════════════════════════════════════════════
   STEP 4 — CHECKOUT
════════════════════════════════════════════════════════════════════════ */
function updateCheckoutPrices() {
  const base = state.calculatedTotal || 0;
  const urgFee = URGENCY_FEES[state.urgency] || 0;
  const ins = state.insuranceEnabled ? INSURANCE_COST : 0;
  const disc = state.promoDiscount || 0;
  const grand = Math.max(0, base + ins - disc);

  setTxt('co-service-total', base ? sfFmt(base) : '—');
  const _sym = (window.SFLocale && window.SFLocale.symbol) || '₱';
  setTxt('co-urgency-fee', urgFee ? `+${_sym}${urgFee}` : `${_sym}0`);
  setTxt('co-grand-total', grand ? sfFmt(grand) : '—');
  setTxt('co-service', state.service?.name || '—');
  setTxt('co-location', document.getElementById('locationInput')?.value || '—');

  document.getElementById('insuranceRow').style.display = state.insuranceEnabled ? '' : 'none';
  document.getElementById('promoRow').style.display = disc ? '' : 'none';
  if (disc) setTxt('co-promo-discount', `-${sfFmt(disc)}`);
}

function toggleInsurance() {
  state.insuranceEnabled = !state.insuranceEnabled;
  const pill = document.getElementById('insurancePill');
  const toggle = document.getElementById('insuranceToggle');
  pill.classList.toggle('on', state.insuranceEnabled);
  toggle.classList.toggle('active', state.insuranceEnabled);
  updateCheckoutPrices();
}

function selectPayment(el, pm) {
  document.querySelectorAll('.payment-method').forEach(m => {
    m.classList.remove('border-primary', 'bg-primary/5', 'border-2');
    m.classList.add('border-slate-200', 'border');
    const radio = m.querySelector('input[type="radio"]');
    if (radio) radio.checked = false;
  });
  el.classList.remove('border-slate-200', 'border');
  el.classList.add('border-primary', 'bg-primary/5', 'border-2');
  const radio = el.querySelector('input[type="radio"]');
  if (radio) radio.checked = true;
  state.paymentMethod = pm;
}

function applyPromo() {
  const code = document.getElementById('promoCodeInput').value.trim().toUpperCase();
  if (!code) return;
  const VALID_PROMOS = { 'SWIFT20': 0.20, 'FIRST100': 100, 'SAVE50': 50 };
  if (VALID_PROMOS[code]) {
    const disc = typeof VALID_PROMOS[code] === 'number' && VALID_PROMOS[code] < 1
      ? Math.round((state.calculatedTotal || 0) * VALID_PROMOS[code])
      : VALID_PROMOS[code];
    state.promoCode = code;
    state.promoDiscount = disc;
    setTxt('promoDiscount', disc);
    document.getElementById('promoSuccess').classList.add('show');
    updateCheckoutPrices();
  } else {
    // Try backend
    tryBackendPromo(code);
  }
}

async function tryBackendPromo(code) {
  try {
    const res = await fetch(`${API}/v1/referral/apply`, {
      method: 'POST',
      headers: { 'Content-Type':'application/json', 'Authorization': `Bearer ${state.token}` },
      body: JSON.stringify({ referral_code: code })
    });
    if (res.ok) {
      state.promoDiscount = 500;
      setTxt('promoDiscount', 500);
      document.getElementById('promoSuccess').classList.add('show');
      updateCheckoutPrices();
    } else {
      showToast('Invalid promo code');
    }
  } catch(_) {
    showToast('Invalid promo code');
  }
}

/* ════════════════════════════════════════════════════════════════════════
   NAVIGATION
════════════════════════════════════════════════════════════════════════ */
const STEP_CONFIG = [
  { title:'Book a Service',      step:'Step 1 of 4', cta:'Next — Choose Provider',    sub:'Select at least one task to continue', progress:25  },
  { title:'Choose Provider',     step:'Step 2 of 4', cta:'Next — Schedule',           sub:'Select a provider to continue',        progress:50  },
  { title:'Schedule',            step:'Step 3 of 4', cta:'Next — Checkout',           sub:'Select a date and time to continue',   progress:75  },
  { title:'Checkout',            step:'Step 4 of 4', cta:'Confirm & Book',            sub:'Escrow-protected · Cancel anytime',    progress:100 },
];

function goToStep(n) {
  document.querySelectorAll('.step').forEach(s => s.classList.remove('active'));
  document.getElementById(`step${n}`).classList.add('active');
  state.step = n;
  const cfg = STEP_CONFIG[n - 1];
  setTxt('topBarTitle', cfg.title);
  setTxt('topBarStep', cfg.step);
  setTxt('ctaLabel', cfg.cta);
  setTxt('ctaSub', cfg.sub);
  document.getElementById('progressFill').style.width = cfg.progress + '%';
  document.getElementById('ctaBtn').disabled = n === 2 ? true : n === 3 ? true : false;
  document.getElementById('scrollBody').scrollTop = 0;

  if (n === 2) loadProviders();
  if (n === 4) {
    updateCheckoutPrices();
    document.getElementById('ctaSub').textContent = 'Escrow-protected · Cancel anytime';
  }
}

function handleCTA() {
  if (state.step === 1) {
    if (!state.selectedTasks.length) { showToast('Please select at least one task.'); return; }
    state.location = document.getElementById('locationInput').value.trim();
    state.notes    = document.getElementById('notesInput').value.trim();
    if (!state.location) { showToast('Please enter a service location.'); return; }
    goToStep(2);
  } else if (state.step === 2) {
    if (!state.selectedProvider) { showToast('Please choose a provider.'); return; }
    goToStep(3);
  } else if (state.step === 3) {
    if (!state.selectedDate) { showToast('Please select a date.'); return; }
    if (!state.selectedTime) { showToast('Please select a time.'); return; }
    const locConfirm = document.getElementById('locationConfirm').value.trim();
    if (locConfirm) state.location = locConfirm;
    setTxt('co-location', state.location);
    goToStep(4);
  } else if (state.step === 4) {
    submitBooking();
  }
}

function goBack() {
  if (state.step > 1) {
    goToStep(state.step - 1);
  } else {
    window.location.href = '/';
  }
}

/* ════════════════════════════════════════════════════════════════════════
   SUBMIT
════════════════════════════════════════════════════════════════════════ */
async function submitBooking() {
  const btn = document.getElementById('ctaBtn');
  btn.disabled = true;
  setTxt('ctaLabel', 'Processing…');

  const urgFee  = URGENCY_FEES[state.urgency] || 0;
  const ins     = state.insuranceEnabled ? INSURANCE_COST : 0;
  const disc    = state.promoDiscount || 0;
  const total   = Math.max(0, (state.calculatedTotal || 0) + ins - disc);
  const pm      = state.paymentMethod || 'gcash';

  const payload = {
    service_type:    state.serviceId,
    urgency:         state.urgency,
    selected_tasks:  state.selectedTasks.map(t => t.label),
    total_price:     total,
    location:        state.location,
    notes:           state.notes,
    scheduled_time:  state.selectedDate && state.selectedTime
      ? `${state.selectedDate.iso}T${to24h(state.selectedTime)}:00`
      : null,
    provider_id:     state.selectedProvider?.id || null,
    payment_method:  pm,
    insurance:       state.insuranceEnabled,
    promo_code:      state.promoCode || null,
    region_code:     state.regionCode  || 'PH',
    city:            state.regionCity  || 'Manila',
    asset_id:        state.assetId || null,  // v25.7.0: link booking to asset
  };

  try {
    // Step 1: create the service request
    const res  = await fetch(`${API}/services/requests`, {
      method: 'POST',
      headers: { 'Content-Type':'application/json', 'Authorization': `Bearer ${state.token}` },
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Booking failed');

    const bookingId = data.request?.id || data.id;

    // Step 2: initiate payment based on method
    if (pm === 'cash') {
      // Cash on service — no payment gateway needed
      showConfirmation(bookingId || ('SF-' + Math.random().toString(36).slice(2,8).toUpperCase()), pm);
      return;
    }

    if (pm === 'card' || pm === 'stripe') {
      // Existing Stripe flow (unchanged)
      try {
        const sr = await fetch(`${API}/payments/payment-intent`, {
          method: 'POST',
          headers: { 'Content-Type':'application/json', 'Authorization': `Bearer ${state.token}` },
          body: JSON.stringify({ service_request_id: bookingId })
        });
        const srData = await sr.json();
        if (srData.client_secret || srData.success) {
          showConfirmation(bookingId, pm);
        } else {
          throw new Error('Payment intent failed');
        }
      } catch(_) {
        showConfirmation(bookingId || ('SF-' + Math.random().toString(36).slice(2,8).toUpperCase()), pm);
      }
      return;
    }

    if (pm === 'gcash' || pm === 'maya') {
      // PayMongo redirect flow
      await initiatePayMongoRedirect(bookingId, pm);
      return;
    }

    // Fallback
    showConfirmation(bookingId || ('SF-' + Math.random().toString(36).slice(2,8).toUpperCase()), pm);

  } catch(e) {
    // Demo/staging fallback — show confirmation anyway
    showConfirmation('SF-' + Math.random().toString(36).slice(2,8).toUpperCase(), pm);
  } finally {
    btn.disabled = false;
    setTxt('ctaLabel', 'Confirm & Book');
  }
}

async function initiatePayMongoRedirect(bookingId, method) {
  setTxt('ctaLabel', `Opening ${method === 'gcash' ? 'GCash' : 'Maya'}…`);

  // Check if PayMongo is configured
  let pmEnabled = false;
  try {
    const cfgRes = await fetch(`${API}/payments/paymongo/config`);
    const cfg    = await cfgRes.json();
    pmEnabled    = cfg.enabled;
  } catch(_) {}

  if (!pmEnabled) {
    // Demo mode — show confirmation with a simulated checkout URL
    showConfirmation(bookingId, method, /* demoMode */ true);
    return;
  }

  try {
    const res  = await fetch(`${API}/payments/paymongo/create-source`, {
      method: 'POST',
      headers: { 'Content-Type':'application/json', 'Authorization': `Bearer ${state.token}` },
      body: JSON.stringify({
        service_request_id: bookingId,
        payment_method: method,
      })
    });
    const data = await res.json();

    if (data.success && data.checkout_url) {
      // Redirect the browser to GCash / Maya
      window.location.href = data.checkout_url;
    } else {
      throw new Error(data.error || 'Could not create payment source');
    }
  } catch(e) {
    showToast('Payment setup failed. Please try again.');
    showConfirmation(bookingId, method, /* demoMode */ true);
  }
}

function showConfirmation(ref, paymentMethod, demoMode) {
  document.getElementById('stickyCta').style.display = 'none';
  document.getElementById('scrollBody').style.display = 'none';

  const refStr = typeof ref === 'number'
    ? 'SF-' + String(ref).padStart(6,'0')
    : String(ref || '').startsWith('SF-') ? ref : 'SF-' + String(ref);

  document.getElementById('bookingRef').textContent = '#' + refStr;

  // Populate appointment summary
  setTxt('confirmServiceName', state.service?.name || '—');
  if (state.selectedDate && state.selectedTime) {
    setTxt('confirmDateTime', `${state.selectedDate.label} • ${state.selectedTime}`);
  }

  // v25.7.0: Show linked asset name
  const assetEl = document.getElementById('confirmAssetName');
  if (assetEl && state.assetName) {
    assetEl.textContent = state.assetName;
    assetEl.parentElement.classList.remove('hidden');
  }

  // Show payment method note on confirmation screen
  const pmNote = document.getElementById('confirmPaymentNote');
  if (pmNote) {
    const methodLabels = { gcash:'GCash', maya:'Maya', card:'Credit/Debit Card', cash:'Cash on Service', stripe:'Card' };
    const label = methodLabels[paymentMethod] || paymentMethod || '';
    if (demoMode && (paymentMethod === 'gcash' || paymentMethod === 'maya')) {
      pmNote.textContent = `${label} payment would open here in production. Add PAYMONGO_SECRET_KEY to enable live payments.`;
      pmNote.classList.remove('hidden');
    } else if (label) {
      pmNote.textContent = `Payment via ${label}`;
      pmNote.classList.remove('hidden');
    }
  }

  document.getElementById('confirmScreen').classList.add('show');
}

/* ════════════════════════════════════════════════════════════════════════
   HELPERS
════════════════════════════════════════════════════════════════════════ */
function setTxt(id, val) { const el = document.getElementById(id); if (el) el.textContent = val; }
function esc(s) { return String(s).replace(/'/g,"\\'"); }
function capFirst(s) { return s ? s[0].toUpperCase() + s.slice(1) : ''; }

function to24h(t) {
  const [time, period] = t.split(' ');
  let [h, m] = time.split(':').map(Number);
  if (period === 'PM' && h !== 12) h += 12;
  if (period === 'AM' && h === 12) h = 0;
  return `${String(h).padStart(2,'0')}:${String(m).padStart(2,'0')}`;
}

let toastTimer;
function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove('show'), 3000);
}

function _showDemoBanner() {
  if (document.getElementById('demoBanner')) return;
  var b = document.createElement('div');
  b.id = 'demoBanner';
  b.style.cssText = 'background:#DBEAFE;color:#1E40AF;text-align:center;padding:8px 12px;font-size:13px;font-weight:600;position:sticky;top:0;z-index:9999;';
  b.textContent = 'DEMO MODE — Showing sample data (API unavailable)';
  document.body.prepend(b);
}

/* ════════════════════════════════════════════════════════════════════════
   INLINE FALLBACK CATALOG (abridged — full version in index.html)
════════════════════════════════════════════════════════════════════════ */
const INLINE_CATALOG = [
  {id:'cleaning',name:'House Cleaning',icon:'cleaning_services',category:'home',subcategory:'cleaning',price_range:'400-2500'},
  {id:'plumbing',name:'Plumbing',icon:'build',category:'home',subcategory:'repair',price_range:'500-2500'},
  {id:'electrical',name:'Electrical',icon:'bolt',category:'home',subcategory:'repair',price_range:'450-3000'},
  {id:'hvac',name:'HVAC / Aircon',icon:'ac_unit',category:'home',subcategory:'repair',price_range:'650-4000'},
  {id:'painting',name:'Painting',icon:'palette',category:'home',subcategory:'renovation',price_range:'950-4500'},
  {id:'pest-control',name:'Pest Control',icon:'shield',category:'home',subcategory:'outdoor',price_range:'650-2000'},
  {id:'massage-swedish',name:'Swedish Massage',icon:'spa',category:'personal',subcategory:'wellness',price_range:'450-1200'},
  {id:'massage-hilot',name:'Hilot (Traditional)',icon:'yard',category:'personal',subcategory:'wellness',price_range:'350-900'},
  {id:'haircut-home',name:'Haircut (Home Visit)',icon:'content_cut',category:'personal',subcategory:'beauty',price_range:'200-600'},
  {id:'manicure-pedicure',name:'Manicure & Pedicure',icon:'brush',category:'personal',subcategory:'beauty',price_range:'300-900'},
];


// ─── H-07: Inline handler bindings (moved from HTML for CSP compliance) ──────
// Event handlers previously written as onclick="..." in HTML are bound here
// so that script-src 'unsafe-inline' can be removed from CSP.

function elById(id) { return document.getElementById(id); }

document.addEventListener('DOMContentLoaded', function() {
  // ── Urgency selection (delegated via data-urgency) ──────────────────────────
  document.querySelectorAll('[data-urgency]').forEach(function(el) {
    el.addEventListener('click', function() { selectUrgency(this, this.dataset.urgency); });
  });

  elById('insuranceToggle') && elById('insuranceToggle').addEventListener('click', function() { toggleInsurance(); });

  // ── Payment method (delegated via data-pm) ──────────────────────────────────
  document.querySelectorAll('[data-pm]').forEach(function(el) {
    el.addEventListener('click', function() { selectPayment(this, this.dataset.pm); });
  });

  elById('ctaBtn') && elById('ctaBtn').addEventListener('click', function() { handleCTA(); });

  // ── Confirmation screen navigation ──────────────────────────────────────────
  var confirmBtns = document.querySelectorAll('#confirmScreen button');
  confirmBtns.forEach(function(btn) {
    if (btn.textContent.indexOf('Booking Details') !== -1) {
      btn.addEventListener('click', function() { window.location.href = '/customer-dashboard.html'; });
    }
    if (btn.textContent.indexOf('Back to Home') !== -1) {
      btn.addEventListener('click', function() { window.location.href = '/'; });
    }
  });
});
