/**
 * My Assets — SwiftFix v25.7.0
 * Lists customer-registered assets with category filtering.
 */
'use strict';

const API_BASE = '/api/v1/assets';
let allAssets = [];
let activeCategory = 'all';

// ── Material Symbols icon map per category ─────────────────────────────────
const CAT_ICONS = {
  hvac:       'ac_unit',
  plumbing:   'plumbing',
  electrical: 'electrical_services',
  appliance:  'kitchen',
  vehicle:    'directions_car',
  structure:  'home',
  other:      'build',
};

const CAT_COLORS = {
  hvac:       'bg-sky-50 text-sky-600',
  plumbing:   'bg-blue-50 text-blue-600',
  electrical: 'bg-amber-50 text-amber-600',
  appliance:  'bg-blue-50 text-slate-700',
  vehicle:    'bg-emerald-50 text-emerald-600',
  structure:  'bg-orange-50 text-orange-600',
  other:      'bg-slate-50 text-slate-600',
};

const STATUS_BADGE = {
  active:         'bg-green-100 text-green-700',
  inactive:       'bg-slate-100 text-slate-600',
  decommissioned: 'bg-red-100 text-red-600',
};

/** SEC: HTML-escape untrusted strings before innerHTML interpolation. */
function h(s) { var d = document.createElement('div'); d.textContent = s; return d.innerHTML; }

// ── Auth check ──────────────────────────────────────────────────────────────
function checkAuth() {
  const token = sessionStorage.getItem('sf_token');
  if (!token) {
    window.location.href = 'index.html';
    return null;
  }
  return token;
}

// ── Fetch assets ────────────────────────────────────────────────────────────
async function loadAssets() {
  const token = checkAuth();
  if (!token) return;

  try {
    const res = await fetch(`${API_BASE}/?status=all`, {
      headers: { 'Authorization': `Bearer ${token}` }
    });
    const data = await res.json();
    if (data.success) {
      allAssets = data.assets || [];
    }
  } catch (err) {
    console.warn('[MyAssets] API unavailable, using demo data');
    allAssets = DEMO_ASSETS;
    _showDemoBanner();
  }

  renderAssets();
}

// ── Render ───────────────────────────────────────────────────────────────────
function renderAssets() {
  const filtered = activeCategory === 'all'
    ? allAssets
    : allAssets.filter(a => a.category === activeCategory);

  const listEl = document.getElementById('assetList');
  const emptyEl = document.getElementById('emptyState');
  const countEl = document.getElementById('assetCount');
  const skelEl  = document.getElementById('skeletons');

  if (skelEl) skelEl.remove();

  if (filtered.length === 0) {
    listEl.innerHTML = '';
    emptyEl.classList.remove('hidden');
    emptyEl.classList.add('flex');
    countEl.textContent = '0 assets';
    return;
  }

  emptyEl.classList.add('hidden');
  emptyEl.classList.remove('flex');
  countEl.textContent = `${filtered.length} asset${filtered.length !== 1 ? 's' : ''}`;

  listEl.innerHTML = filtered.map(asset => renderAssetCard(asset)).join('');
}

function renderAssetCard(a) {
  const icon = CAT_ICONS[a.category] || 'build';
  const colors = CAT_COLORS[a.category] || 'bg-slate-50 text-slate-600';
  const statusClass = STATUS_BADGE[a.status] || 'bg-slate-100 text-slate-600';
  const lastServiced = a.total_records > 0 ? `${a.total_records} service record${a.total_records !== 1 ? 's' : ''}` : 'No service history';
  const serial = a.serial_number ? `S/N: ${h(a.serial_number)}` : '';
  const brandModel = [a.brand, a.model_number].filter(Boolean).join(' ');

  return `
  <button class="w-full bg-white rounded-xl border border-slate-100 p-4 shadow-sm hover:shadow-md transition-shadow text-left"
          onclick="window.location.href='asset-passport.html?id=${encodeURIComponent(a.id)}'">
    <div class="flex gap-3">
      <!-- Icon -->
      <div class="flex-shrink-0 w-12 h-12 rounded-xl ${colors} flex items-center justify-center">
        <span class="material-symbols-outlined text-2xl">${icon}</span>
      </div>
      <!-- Info -->
      <div class="flex-1 min-w-0">
        <div class="flex items-start justify-between gap-2">
          <h3 class="text-sm font-bold text-slate-800 truncate">${h(a.name)}</h3>
          <span class="shrink-0 text-[10px] font-bold px-2 py-0.5 rounded-full ${statusClass}">${h(a.status)}</span>
        </div>
        ${brandModel ? `<p class="text-xs text-slate-500 mt-0.5 truncate">${h(brandModel)}</p>` : ''}
        ${serial ? `<p class="text-[11px] text-slate-400 font-mono mt-0.5">${serial}</p>` : ''}
        <div class="flex items-center gap-3 mt-2">
          <span class="flex items-center gap-1 text-[11px] text-slate-400">
            <span class="material-symbols-outlined text-[14px]">history</span>
            ${lastServiced}
          </span>
          ${a.location_in_home ? `
          <span class="flex items-center gap-1 text-[11px] text-slate-400">
            <span class="material-symbols-outlined text-[14px]">location_on</span>
            ${h(a.location_in_home)}
          </span>` : ''}
        </div>
      </div>
      <!-- Arrow -->
      <span class="material-symbols-outlined text-slate-300 self-center text-lg">chevron_right</span>
    </div>
  </button>`;
}

// ── Filter ───────────────────────────────────────────────────────────────────
function filterCategory(cat) {
  activeCategory = cat;

  document.querySelectorAll('.filter-chip').forEach(btn => {
    if (btn.dataset.cat === cat) {
      btn.classList.add('bg-primary', 'text-white', 'border-primary');
      btn.classList.remove('bg-white', 'text-slate-600', 'border-slate-200');
    } else {
      btn.classList.remove('bg-primary', 'text-white', 'border-primary');
      btn.classList.add('bg-white', 'text-slate-600', 'border-slate-200');
    }
  });

  renderAssets();
}

// ── Toast ────────────────────────────────────────────────────────────────────
function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2500);
}

function _showDemoBanner() {
  if (document.getElementById('demoBanner')) return;
  var b = document.createElement('div');
  b.id = 'demoBanner';
  b.style.cssText = 'background:#DBEAFE;color:#1E40AF;text-align:center;padding:8px 12px;font-size:13px;font-weight:600;position:sticky;top:0;z-index:9999;';
  b.textContent = 'DEMO MODE — Showing sample data (API unavailable)';
  document.body.prepend(b);
}

// ── Demo data ────────────────────────────────────────────────────────────────
const DEMO_ASSETS = [
  {
    id: 1, name: 'LG Split-Type Inverter AC', category: 'hvac',
    brand: 'LG', model_number: 'HS-18ISY', serial_number: 'AC2024-LG-7291',
    location_in_home: 'Master Bedroom', status: 'active',
    purchase_date: '2023-06-15', warranty_expiry: '2026-06-15',
    total_records: 5, photo_url: null, notes: null,
  },
  {
    id: 2, name: 'Rheem Water Heater', category: 'plumbing',
    brand: 'Rheem', model_number: 'RTE-13', serial_number: 'WH-RH-441',
    location_in_home: '2nd Floor Bathroom', status: 'active',
    purchase_date: '2022-01-10', warranty_expiry: '2025-01-10',
    total_records: 3, photo_url: null, notes: null,
  },
  {
    id: 3, name: 'Samsung Inverter Refrigerator', category: 'appliance',
    brand: 'Samsung', model_number: 'RT38K5982SL', serial_number: 'RF-SAM-0918',
    location_in_home: 'Kitchen', status: 'active',
    purchase_date: '2021-11-20', warranty_expiry: '2024-11-20',
    total_records: 2, photo_url: null, notes: null,
  },
  {
    id: 4, name: 'Panasonic Circuit Breaker Panel', category: 'electrical',
    brand: 'Panasonic', model_number: 'BJ-30A', serial_number: 'CB-PAN-1204',
    location_in_home: 'Utility Room', status: 'active',
    purchase_date: '2020-03-05', warranty_expiry: '2030-03-05',
    total_records: 1, photo_url: null, notes: null,
  },
  {
    id: 5, name: 'Honda Civic 2022', category: 'vehicle',
    brand: 'Honda', model_number: 'Civic RS Turbo', serial_number: 'VIN-HC22-7788',
    location_in_home: 'Garage', status: 'active',
    purchase_date: '2022-08-01', warranty_expiry: '2025-08-01',
    total_records: 8, photo_url: null, notes: null,
  },
  {
    id: 6, name: 'Old Window AC Unit', category: 'hvac',
    brand: 'Carrier', model_number: 'FP-53C', serial_number: null,
    location_in_home: 'Guest Room', status: 'decommissioned',
    purchase_date: '2015-05-01', warranty_expiry: '2018-05-01',
    total_records: 12, photo_url: null, notes: 'Replaced with split-type',
  },
];

// Make filterCategory global
window.filterCategory = filterCategory;

// ── Init ─────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', loadAssets);
