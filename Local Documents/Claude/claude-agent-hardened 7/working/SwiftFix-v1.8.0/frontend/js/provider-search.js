/* SwiftFix — provider-search.js */
function sfFmt(a){if(window.SFLocale&&window.SFLocale.fmt)return window.SFLocale.fmt(a);return((window.SFLocale&&window.SFLocale.symbol)||'₱')+Math.round(a).toLocaleString();}
function h(s){return String(s==null?'':s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');}

const API = '/api';
let state = { service: null, providers: [], sort: 'match', token: null };

const DEMO_PROVIDERS = [
  {id:1,name:'Arturo de la Cruz',role:'Master Technician',emoji:'person',rating:4.9,reviews:120,dist:'2.5 km',price:450,badge:'Top Pro',badgeColor:'primary',desc:'Master technician with 10+ years experience in central AC units.'},
  {id:2,name:'Swift Cooling Services',role:'AC Team',emoji:'ac_unit',rating:4.7,reviews:85,dist:'3.1 km',price:500,badge:'Verified',badgeColor:'blue',desc:'Team of 5 certified experts. Specializing in split-type cleaning.'},
  {id:3,name:'CoolFlow Repairs',role:'HVAC Specialist',emoji:'build',rating:4.5,reviews:42,dist:'1.2 km',price:399,badge:null,desc:'Fast response times and emergency weekend services available.'},
  {id:4,name:'Maria Santos',role:'House Cleaner',emoji:'person',rating:4.9,reviews:127,dist:'1.8 km',price:420,badge:'Top Pro',badgeColor:'primary',desc:'Background checked and insured. Meticulous cleaning specialist.'},
  {id:5,name:'Jose Reyes',role:'Electrician',emoji:'person',rating:4.8,reviews:89,dist:'2.1 km',price:550,badge:'Verified',badgeColor:'blue',desc:'Licensed electrician. Specializing in residential wiring and panel upgrades.'},
];

document.addEventListener('DOMContentLoaded', () => {
  state.token = sessionStorage.getItem('sf_token');
  const params = new URLSearchParams(window.location.search);
  state.service = params.get('service') || 'all';

  const title = state.service === 'all' ? 'All Services' : state.service.replace(/-/g,' ').replace(/\b\w/g,c=>c.toUpperCase());
  document.getElementById('searchTitle').textContent = title;

  loadProviders();
});

async function loadProviders() {
  const el = document.getElementById('resultsList');
  el.innerHTML = Array(3).fill('<div class="skeleton h-44 rounded-xl"></div>').join('');

  try {
    const res = await fetch(`${API}/v1/matching/find`, {
      method:'POST',
      headers:{'Content-Type':'application/json','Authorization':`Bearer ${state.token}`},
      body:JSON.stringify({service_type:state.service,location:'Metro Manila',limit:10})
    });
    if (res.ok) {
      const data = await res.json();
      if (data.matches && data.matches.length) {
        state.providers = data.matches.map(m=>({
          id:m.id,name:m.name||'Provider',role:m.position||'',emoji:'person',
          rating:m.rating||4.5,reviews:m.total_reviews||0,
          dist:m.distance?`${m.distance.toFixed(1)} km`:'—',
          price:m.hourly_rate||0,badge:null,desc:''
        }));
        renderResults();
        return;
      }
    }
  } catch(_){}

  // Fallback
  await new Promise(r=>setTimeout(r,600));
  state.providers = DEMO_PROVIDERS;
  _showDemoBanner();
  renderResults();
}

function _showDemoBanner() {
  if (document.getElementById('demoBanner')) return;
  var b = document.createElement('div');
  b.id = 'demoBanner';
  b.style.cssText = 'background:#DBEAFE;color:#1E40AF;text-align:center;padding:8px 12px;font-size:13px;font-weight:600;position:sticky;top:0;z-index:9999;';
  b.textContent = 'DEMO MODE — Showing sample data (API unavailable)';
  document.body.prepend(b);
}

function renderResults() {
  const el = document.getElementById('resultsList');
  document.getElementById('searchCount').textContent = `${state.providers.length} pros near you`;

  if (!state.providers.length) {
    el.innerHTML = `<div class="flex flex-col items-center justify-center py-16 text-center">
      <span class="material-symbols-outlined text-4xl text-slate-300 mb-3">search_off</span>
      <div class="font-bold text-slate-700 mb-1">No providers found</div>
      <p class="text-sm text-slate-500">Try a different service or expand your search area.</p>
    </div>`;
    return;
  }

  el.innerHTML = state.providers.map(p => `
    <div class="flex flex-col gap-3 rounded-xl bg-white p-4 border border-slate-100 shadow-sm hover:shadow-md transition-shadow">
      <div class="flex items-start justify-between gap-4">
        <div class="flex flex-col gap-2 flex-1">
          <div class="flex items-center gap-2">
            ${p.badge ? `<span class="inline-flex items-center px-2 py-0.5 rounded text-[10px] font-bold uppercase tracking-wider ${p.badgeColor==='primary'?'bg-primary/20 text-primary':'bg-blue-100 text-blue-600'}">${h(p.badge)}</span>` : ''}
            <div class="flex items-center gap-0.5 text-amber-500">
              <span class="material-symbols-outlined !text-sm fill-1">star</span>
              <span class="text-sm font-bold text-slate-900">${p.rating}</span>
              <span class="text-xs text-slate-500 ml-1">(${p.reviews})</span>
            </div>
          </div>
          <div>
            <h3 class="text-base font-bold">${h(p.name)}</h3>
            <p class="text-sm text-slate-500">${h(p.desc)}</p>
          </div>
          <div class="flex items-center gap-1 text-sm text-slate-600">
            <span class="material-symbols-outlined text-sm">location_on</span>
            <span>${h(p.dist)} away</span>
          </div>
        </div>
        <div class="size-20 bg-slate-200 rounded-lg flex items-center justify-center flex-shrink-0"><span class="material-symbols-outlined text-3xl text-slate-500">${h(p.emoji)}</span></div>
      </div>
      <div class="flex items-center justify-between pt-3 border-t border-slate-50">
        <div>
          <p class="text-[10px] uppercase text-slate-400 font-bold tracking-widest">Starting from</p>
          <p class="text-lg font-bold">${sfFmt(p.price)}</p>
        </div>
        <button class="bg-primary text-white font-bold px-6 py-2 rounded-lg hover:brightness-110 transition-all" onclick="bookProvider(${p.id},'${h(p.name).replace(/'/g,"\\'")}')">Book Now</button>
      </div>
    </div>`).join('');
}

function bookProvider(id, name) {
  if (!state.token) { window.location.href='/?auth=1'; return; }
  window.location.href = `/provider-profile.html?id=${id}`;
}

let toastTimer;
function showToast(msg){const t=document.getElementById('toast');t.textContent=msg;t.classList.add('show');clearTimeout(toastTimer);toastTimer=setTimeout(()=>t.classList.remove('show'),3000);}
