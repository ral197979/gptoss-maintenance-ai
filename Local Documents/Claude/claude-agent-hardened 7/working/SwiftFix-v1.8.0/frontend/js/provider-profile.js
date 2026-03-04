/* SwiftFix — provider-profile.js */
function sfFmt(a){if(window.SFLocale&&window.SFLocale.fmt)return window.SFLocale.fmt(a);return((window.SFLocale&&window.SFLocale.symbol)||'₱')+Math.round(a).toLocaleString();}
function h(s){return String(s==null?'':s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');}

const API = '/api';
let provider = null;

const DEMO_PROVIDERS = {
  1:{id:1,name:'Arturo de la Cruz',role:'Master Technician',emoji:'person',rating:4.9,review_count:120,jobs:350,exp:'12 years',
     about:'Dedicated Master Technician with over 12 years of experience in residential HVAC, plumbing, and electrical systems. I pride myself on punctuality, transparent pricing, and high-quality workmanship. Certified by the National Maintenance Board and dedicated to fixing it right the first time.',
     services:[{name:'General Repair Consultation',sub:'Basic diagnostic and plan',price:450},{name:'HVAC Maintenance',sub:'Full inspection and cleaning',price:1200},{name:'Emergency Plumbing',sub:'Rapid response leak repair',price:850}],
     reviews_data:[{name:'John Doe',init:'JD',ago:'2 days ago',stars:5,text:'Arturo was incredibly professional. He fixed my leaking faucet in under 30 minutes and even checked my water heater for free. Highly recommended!'},{name:'Sarah Miller',init:'SM',ago:'1 week ago',stars:4,text:'Great service on the HVAC tune-up. Punctual and very tidy. The pricing was exactly as quoted on SwiftFix.'}]},
  2:{id:2,name:'Swift Cooling Services',role:'AC Team',emoji:'ac_unit',rating:4.7,review_count:85,jobs:210,exp:'8 years',
     about:'Team of 5 certified experts specializing in split-type cleaning, installation and maintenance for residential and commercial AC units across Metro Manila.',
     services:[{name:'AC General Cleaning',sub:'1 unit',price:600},{name:'AC Deep Clean',sub:'Chemical wash included',price:1200},{name:'AC Installation',sub:'Split-type, window type',price:2500}],
     reviews_data:[{name:'Ana Reyes',init:'AR',ago:'3 days ago',stars:5,text:'Very efficient team. They cleaned 3 units in under 2 hours. Will book again!'},{name:'Mark L.',init:'ML',ago:'2 weeks ago',stars:4,text:'Good service but arrived 20 minutes late. Quality of work was excellent though.'}]},
};

document.addEventListener('DOMContentLoaded', () => {
  const token = sessionStorage.getItem('sf_token');
  const params = new URLSearchParams(window.location.search);
  const id = parseInt(params.get('id')) || 1;

  loadProvider(id, token);
});

async function loadProvider(id, token) {
  try {
    const res = await fetch(`${API}/v1/providers/${id}`, {
      headers: token ? {'Authorization':`Bearer ${token}`} : {}
    });
    if (res.ok) {
      provider = await res.json();
      renderProfile();
      return;
    }
  } catch(_){}

  // Fallback
  provider = DEMO_PROVIDERS[id] || DEMO_PROVIDERS[1];
  _showDemoBanner();
  renderProfile();
}

function _showDemoBanner() {
  if (document.getElementById('demoBanner')) return;
  var b = document.createElement('div');
  b.id = 'demoBanner';
  b.style.cssText = 'background:#DBEAFE;color:#1E40AF;text-align:center;padding:8px 12px;font-size:13px;font-weight:600;position:sticky;top:0;z-index:9999;';
  b.textContent = 'DEMO MODE — Showing sample data (API unavailable)';
  document.body.prepend(b);
}

function renderProfile() {
  const p = provider;
  document.getElementById('provAvatar').textContent = p.emoji || 'person';
  document.getElementById('provName').textContent = p.name;
  document.getElementById('provRole').textContent = p.role;
  document.getElementById('provExp').textContent = `${p.exp || '5+ years'} of expert experience`;
  document.getElementById('provRating').textContent = p.rating;
  document.getElementById('provReviews').textContent = p.review_count || (Array.isArray(p.reviews_data) ? p.reviews_data.length : (typeof p.reviews === 'number' ? p.reviews : 0));
  document.getElementById('provJobs').textContent = (p.jobs||0) + '+';
  document.getElementById('provAbout').textContent = p.about || 'No description available.';
  document.getElementById('bookCTA').textContent = `Book ${p.name.split(' ')[0]} Now`;

  // Services
  const svcEl = document.getElementById('provServices');
  if (p.services && p.services.length) {
    svcEl.innerHTML = p.services.map(s => `
      <div class="flex items-center justify-between p-4 rounded-xl bg-white border border-slate-200">
        <div>
          <p class="font-bold">${h(s.name)}</p>
          <p class="text-sm text-slate-500">${h(s.sub)}</p>
        </div>
        <p class="text-primary font-bold">${sfFmt(s.price)}</p>
      </div>`).join('');
  }

  // Reviews
  const revEl = document.getElementById('provReviewsList');
  if (p.reviews_list || p.reviews_data || p.reviews) {
    const revs = p.reviews_list || p.reviews_data || (Array.isArray(p.reviews) ? p.reviews : DEMO_PROVIDERS[1].reviews_data);
    if (Array.isArray(revs)) {
      revEl.innerHTML = revs.map(r => `
        <div class="p-4 rounded-xl bg-white border border-slate-200">
          <div class="flex justify-between items-start mb-2">
            <div class="flex items-center gap-2">
              <div class="size-8 rounded-full bg-primary/20 flex items-center justify-center text-primary font-bold text-xs">${h(r.init)}</div>
              <div>
                <p class="text-sm font-bold">${h(r.name)}</p>
                <p class="text-[10px] text-slate-500 uppercase font-semibold">${h(r.ago)}</p>
              </div>
            </div>
            <div class="flex text-primary">
              ${Array(5).fill(0).map((_,i)=>`<span class="material-symbols-outlined text-sm ${i<r.stars?'fill-1 text-primary':'text-slate-300'}">star</span>`).join('')}
            </div>
          </div>
          <p class="text-sm text-slate-600">${h(r.text)}</p>
        </div>`).join('');
    }
  }
}

function bookProvider() {
  const token = sessionStorage.getItem('sf_token');
  if (!token) { window.location.href='/?auth=1'; return; }
  if (provider) {
    window.location.href = `/booking.html?service=${provider.services?.[0]?.name?.toLowerCase().replace(/\s+/g,'-') || 'cleaning'}`;
  }
}

let toastTimer;
function showToast(msg){const t=document.getElementById('toast');t.textContent=msg;t.classList.add('show');clearTimeout(toastTimer);toastTimer=setTimeout(()=>t.classList.remove('show'),3000);}
