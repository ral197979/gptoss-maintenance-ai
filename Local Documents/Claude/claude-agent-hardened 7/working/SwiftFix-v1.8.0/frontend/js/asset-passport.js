/**
 * Asset Passport — SwiftFix v25.7.0
 * Single-asset deep-dive: timeline, documents, compliance.
 */
'use strict';

const API_BASE = '/api/v1/assets';
let assetId = null;
let assetData = null;
let passportRecords = [];
let passportDocs = [];
let activeTab = 'timeline';

// ── Record type config ──────────────────────────────────────────────────────
const RECORD_ICONS = {
  installation: { icon: 'construction',       color: 'bg-emerald-100 text-emerald-600' },
  repair:       { icon: 'build',              color: 'bg-red-100 text-red-600' },
  maintenance:  { icon: 'cleaning_services',  color: 'bg-sky-100 text-sky-600' },
  inspection:   { icon: 'checklist',           color: 'bg-amber-100 text-amber-600' },
  failure:      { icon: 'warning',             color: 'bg-red-100 text-red-700' },
  decommission: { icon: 'power_off',           color: 'bg-slate-200 text-slate-600' },
};

const DOC_ICONS = {
  manual:      'menu_book',
  warranty:    'verified_user',
  certificate: 'workspace_premium',
  invoice:     'receipt_long',
  photo:       'photo_camera',
  compliance:  'gavel',
  other:       'description',
};

const DOC_COLORS = {
  manual:      'bg-blue-100 text-blue-600',
  warranty:    'bg-green-100 text-green-600',
  certificate: 'bg-amber-100 text-amber-600',
  invoice:     'bg-blue-100 text-slate-700',
  photo:       'bg-pink-100 text-pink-600',
  compliance:  'bg-red-100 text-red-600',
  other:       'bg-slate-100 text-slate-600',
};

const CAT_ICONS = {
  hvac: 'ac_unit', plumbing: 'plumbing', electrical: 'electrical_services',
  appliance: 'kitchen', vehicle: 'directions_car', structure: 'home', other: 'build',
};

/** SEC: HTML-escape untrusted strings before innerHTML interpolation. */
function h(s) { var d = document.createElement('div'); d.textContent = s; return d.innerHTML; }

// ── Auth ─────────────────────────────────────────────────────────────────────
function checkAuth() {
  const token = sessionStorage.getItem('sf_token');
  if (!token) { window.location.href = 'index.html'; return null; }
  return token;
}

// ── Load ─────────────────────────────────────────────────────────────────────
async function loadPassport() {
  const token = checkAuth();
  if (!token) return;

  assetId = new URLSearchParams(window.location.search).get('id');
  if (!assetId) { window.location.href = 'my-assets.html'; return; }

  try {
    const res = await fetch(`${API_BASE}/${assetId}/passport`, {
      headers: { 'Authorization': `Bearer ${token}` }
    });
    const data = await res.json();
    if (data.success) {
      assetData = data.asset;
      passportRecords = data.records || [];
      passportDocs = data.documents || [];
    }
  } catch (err) {
    console.warn('[Passport] API unavailable, using demo data');
    assetData = DEMO_ASSET;
    passportRecords = DEMO_RECORDS;
    passportDocs = DEMO_DOCS;
    _showDemoBanner();
  }

  renderAssetInfo();
  renderStats();
  renderTab();
}

// ── Render Asset Info ────────────────────────────────────────────────────────
function renderAssetInfo() {
  if (!assetData) return;

  document.getElementById('assetName').textContent = assetData.name;
  const catLabel = assetData.category.charAt(0).toUpperCase() + assetData.category.slice(1);
  document.getElementById('assetSubtitle').textContent = catLabel;

  const badge = document.getElementById('statusBadge');
  const statusColors = { active: 'bg-green-100 text-green-700', inactive: 'bg-slate-100 text-slate-600', decommissioned: 'bg-red-100 text-red-600' };
  badge.className = `text-[10px] font-bold px-2.5 py-1 rounded-full ${statusColors[assetData.status] || 'bg-slate-100 text-slate-600'}`;
  badge.textContent = assetData.status;

  const icon = CAT_ICONS[assetData.category] || 'build';
  const brandModel = [assetData.brand, assetData.model_number].filter(Boolean).join(' ');
  const warrantyStatus = getWarrantyStatus(assetData.warranty_expiry);

  document.getElementById('assetInfoCard').innerHTML = `
    <div class="flex gap-4 items-start">
      <div class="w-16 h-16 rounded-xl bg-orange-50 flex items-center justify-center shrink-0">
        <span class="material-symbols-outlined text-3xl text-primary">${icon}</span>
      </div>
      <div class="flex-1 min-w-0">
        <h3 class="text-base font-bold text-slate-800">${h(assetData.name)}</h3>
        ${brandModel ? `<p class="text-sm text-slate-500 mt-0.5">${h(brandModel)}</p>` : ''}
        ${assetData.serial_number ? `<p class="text-xs text-slate-400 font-mono mt-1">S/N: ${h(assetData.serial_number)}</p>` : ''}
        <div class="flex flex-wrap gap-2 mt-2">
          ${assetData.location_in_home ? `
          <span class="flex items-center gap-1 text-[11px] text-slate-500 bg-slate-50 px-2 py-1 rounded-md">
            <span class="material-symbols-outlined text-[12px]">location_on</span>
            ${h(assetData.location_in_home)}
          </span>` : ''}
          ${warrantyStatus.html}
        </div>
      </div>
    </div>`;
}

function getWarrantyStatus(expiry) {
  if (!expiry) return { html: '' };
  const exp = new Date(expiry);
  const now = new Date();
  const daysLeft = Math.floor((exp - now) / 86400000);
  if (daysLeft < 0) {
    return { html: `<span class="flex items-center gap-1 text-[11px] text-red-600 bg-red-50 px-2 py-1 rounded-md"><span class="material-symbols-outlined text-[12px]">error</span>Warranty expired</span>` };
  } else if (daysLeft < 90) {
    return { html: `<span class="flex items-center gap-1 text-[11px] text-amber-600 bg-amber-50 px-2 py-1 rounded-md"><span class="material-symbols-outlined text-[12px]">schedule</span>Warranty: ${daysLeft}d left</span>` };
  }
  return { html: `<span class="flex items-center gap-1 text-[11px] text-green-600 bg-green-50 px-2 py-1 rounded-md"><span class="material-symbols-outlined text-[12px]">verified_user</span>Under warranty</span>` };
}

// ── Stats ────────────────────────────────────────────────────────────────────
function renderStats() {
  const stats = assetData?.stats || {};
  document.getElementById('statTotal').textContent = stats.total_services ?? passportRecords.length;
  document.getElementById('statLast').textContent = stats.last_service_date
    ? new Date(stats.last_service_date).toLocaleDateString('en-PH', { month: 'short', day: 'numeric', year: '2-digit' })
    : 'None';
  document.getElementById('statNext').textContent = stats.next_due
    ? new Date(stats.next_due).toLocaleDateString('en-PH', { month: 'short', day: 'numeric', year: '2-digit' })
    : 'Not set';
}

// ── Tabs ─────────────────────────────────────────────────────────────────────
function switchPassportTab(tab) {
  activeTab = tab;
  document.querySelectorAll('.passport-tab').forEach(btn => {
    if (btn.dataset.tab === tab) {
      btn.classList.add('border-primary', 'text-primary');
      btn.classList.remove('border-transparent', 'text-slate-500');
    } else {
      btn.classList.remove('border-primary', 'text-primary');
      btn.classList.add('border-transparent', 'text-slate-500');
    }
  });
  renderTab();
}

function renderTab() {
  const el = document.getElementById('tabContent');
  if (activeTab === 'timeline') renderTimeline(el);
  else if (activeTab === 'documents') renderDocuments(el);
  else renderCompliance(el);
}

// ── Timeline ─────────────────────────────────────────────────────────────────
function renderTimeline(el) {
  if (passportRecords.length === 0) {
    el.innerHTML = `
      <div class="flex flex-col items-center py-12 text-center">
        <span class="material-symbols-outlined text-4xl text-slate-300 mb-3">timeline</span>
        <p class="text-sm text-slate-500">No service records yet</p>
        <p class="text-xs text-slate-400 mt-1">Add your first record using the + button</p>
      </div>`;
    return;
  }

  el.innerHTML = passportRecords.map((r, i) => {
    const cfg = RECORD_ICONS[r.record_type] || { icon: 'description', color: 'bg-slate-100 text-slate-600' };
    const date = r.record_date ? new Date(r.record_date).toLocaleDateString('en-PH', { month: 'short', day: 'numeric', year: 'numeric' }) : '';
    const parts = (r.parts_used && r.parts_used.length > 0) ? r.parts_used.join(', ') : '';
    const isLast = i === passportRecords.length - 1;

    return `
    <div class="flex gap-3">
      <!-- Timeline line + icon -->
      <div class="flex flex-col items-center">
        <div class="w-9 h-9 rounded-full ${cfg.color} flex items-center justify-center shrink-0">
          <span class="material-symbols-outlined text-lg">${cfg.icon}</span>
        </div>
        ${!isLast ? '<div class="w-0.5 flex-1 bg-slate-200 mt-1"></div>' : ''}
      </div>
      <!-- Content -->
      <div class="flex-1 pb-5">
        <div class="flex items-start justify-between">
          <div>
            <h4 class="text-sm font-bold text-slate-800">${h(r.title)}</h4>
            <span class="text-[10px] font-medium px-2 py-0.5 rounded-full ${cfg.color} mt-1 inline-block">${h(r.record_type)}</span>
          </div>
          <span class="text-[11px] text-slate-400 shrink-0">${date}</span>
        </div>
        ${r.description ? `<p class="text-xs text-slate-500 mt-1.5">${h(r.description)}</p>` : ''}
        ${r.findings ? `<div class="mt-2 bg-amber-50 rounded-lg px-3 py-2"><p class="text-[11px] text-amber-700"><span class="font-semibold">Findings:</span> ${h(r.findings)}</p></div>` : ''}
        ${parts ? `<div class="mt-2 flex flex-wrap gap-1">${r.parts_used.map(p => `<span class="text-[10px] bg-slate-100 text-slate-600 px-2 py-0.5 rounded-full">${h(p)}</span>`).join('')}</div>` : ''}
        ${r.performed_by_name ? `<p class="text-[11px] text-slate-400 mt-1.5 flex items-center gap-1"><span class="material-symbols-outlined text-[12px]">person</span>${h(r.performed_by_name)}</p>` : ''}
        ${r.next_service_due ? `<p class="text-[11px] text-primary font-medium mt-1 flex items-center gap-1"><span class="material-symbols-outlined text-[12px]">event</span>Next due: ${new Date(r.next_service_due).toLocaleDateString('en-PH', {month:'short',day:'numeric',year:'numeric'})}</p>` : ''}
      </div>
    </div>`;
  }).join('');
}

// ── Documents ────────────────────────────────────────────────────────────────
function renderDocuments(el) {
  if (passportDocs.length === 0) {
    el.innerHTML = `
      <div class="flex flex-col items-center py-12 text-center">
        <span class="material-symbols-outlined text-4xl text-slate-300 mb-3">folder_open</span>
        <p class="text-sm text-slate-500">No documents uploaded</p>
      </div>`;
    return;
  }

  el.innerHTML = passportDocs.map(d => {
    const icon = DOC_ICONS[d.doc_type] || 'description';
    const color = DOC_COLORS[d.doc_type] || 'bg-slate-100 text-slate-600';
    const date = d.uploaded_at ? new Date(d.uploaded_at).toLocaleDateString('en-PH', { month: 'short', day: 'numeric', year: 'numeric' }) : '';

    return `
    <a href="${h(d.file_url)}" target="_blank" class="flex items-center gap-3 bg-white rounded-xl border border-slate-100 p-3.5 shadow-sm hover:shadow-md transition-shadow">
      <div class="w-10 h-10 rounded-lg ${color} flex items-center justify-center shrink-0">
        <span class="material-symbols-outlined text-xl">${icon}</span>
      </div>
      <div class="flex-1 min-w-0">
        <p class="text-sm font-semibold text-slate-800 truncate">${h(d.title)}</p>
        <p class="text-[11px] text-slate-400 mt-0.5">${h(d.doc_type)} &middot; ${date}</p>
      </div>
      <span class="material-symbols-outlined text-slate-300">open_in_new</span>
    </a>`;
  }).join('');
}

// ── Compliance ───────────────────────────────────────────────────────────────
function renderCompliance(el) {
  const complianceRecords = passportRecords.filter(r => r.compliance_standard);

  if (complianceRecords.length === 0) {
    el.innerHTML = `
      <div class="flex flex-col items-center py-12 text-center">
        <span class="material-symbols-outlined text-4xl text-slate-300 mb-3">gavel</span>
        <p class="text-sm text-slate-500">No compliance records</p>
        <p class="text-xs text-slate-400 mt-1">Add compliance info when creating service records</p>
      </div>`;
    return;
  }

  el.innerHTML = complianceRecords.map(r => {
    const date = r.record_date ? new Date(r.record_date).toLocaleDateString('en-PH', { month: 'short', day: 'numeric', year: 'numeric' }) : '';
    return `
    <div class="bg-white rounded-xl border border-slate-100 p-4 shadow-sm">
      <div class="flex items-start justify-between">
        <div class="flex items-center gap-2">
          <span class="material-symbols-outlined text-lg text-red-500">gavel</span>
          <h4 class="text-sm font-bold text-slate-800">${h(r.compliance_standard)}</h4>
        </div>
        <span class="text-[11px] text-slate-400">${date}</span>
      </div>
      <p class="text-sm text-slate-700 mt-1">${h(r.title)}</p>
      ${r.compliance_notes ? `<p class="text-xs text-slate-500 mt-1.5 bg-slate-50 rounded-lg px-3 py-2">${h(r.compliance_notes)}</p>` : ''}
      ${r.performed_by_name ? `<p class="text-[11px] text-slate-400 mt-2 flex items-center gap-1"><span class="material-symbols-outlined text-[12px]">person</span>${h(r.performed_by_name)}</p>` : ''}
    </div>`;
  }).join('');
}

// ── Add Record Modal ─────────────────────────────────────────────────────────
function openAddRecordModal() {
  document.getElementById('addRecordModal').classList.remove('hidden');
}

function closeAddRecordModal() {
  document.getElementById('addRecordModal').classList.add('hidden');
}

async function submitRecord(e) {
  e.preventDefault();
  const token = checkAuth();
  if (!token) return;

  const form = e.target;
  const fd = new FormData(form);

  const payload = {
    record_type: fd.get('record_type'),
    title: fd.get('title'),
    description: fd.get('description') || null,
    findings: fd.get('findings') || null,
    performed_by_name: fd.get('performed_by_name') || null,
    next_service_due: fd.get('next_service_due') || null,
    compliance_standard: fd.get('compliance_standard') || null,
    compliance_notes: fd.get('compliance_notes') || null,
    parts_used: fd.get('parts_used') ? fd.get('parts_used').split(',').map(s => s.trim()).filter(Boolean) : null,
  };

  try {
    const res = await fetch(`${API_BASE}/${assetId}/records`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${token}`,
      },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (data.success) {
      showToast('Record added successfully');
      closeAddRecordModal();
      form.reset();
      loadPassport(); // Reload
    } else {
      showToast('Failed to add record');
    }
  } catch (err) {
    // Demo mode — add locally
    passportRecords.unshift({
      ...payload,
      id: Date.now(),
      asset_id: parseInt(assetId),
      record_date: new Date().toISOString(),
      parts_used: payload.parts_used || [],
      attachments: [],
      created_at: new Date().toISOString(),
    });
    showToast('Record saved (demo mode)');
    closeAddRecordModal();
    form.reset();
    renderStats();
    renderTab();
  }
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
const DEMO_ASSET = {
  id: 1, name: 'LG Split-Type Inverter AC', category: 'hvac',
  brand: 'LG', model_number: 'HS-18ISY', serial_number: 'AC2024-LG-7291',
  location_in_home: 'Master Bedroom', status: 'active',
  purchase_date: '2023-06-15', warranty_expiry: '2026-06-15',
  total_records: 5,
  stats: { total_services: 5, last_service_date: '2025-12-10', last_service_type: 'maintenance', next_due: '2026-06-10' },
};

const DEMO_RECORDS = [
  {
    id: 1, record_type: 'maintenance', title: 'Bi-Annual AC Cleaning',
    description: 'Full cleaning of indoor and outdoor units, filter replacement, gas check.',
    findings: 'Refrigerant levels normal. Filter heavily clogged — replaced.',
    parts_used: ['Air Filter', 'Drain Pan Tablet'],
    performed_by_name: 'CoolTech HVAC Services',
    record_date: '2025-12-10T10:00:00', next_service_due: '2026-06-10',
    compliance_standard: null, compliance_notes: null,
  },
  {
    id: 2, record_type: 'repair', title: 'Compressor Fan Motor Replacement',
    description: 'Outdoor unit fan motor seized. Replaced with OEM part.',
    findings: 'Fan motor bearing failure due to dust accumulation. Recommend quarterly cleaning.',
    parts_used: ['Fan Motor LG-FM18', 'Capacitor 35uF'],
    performed_by_name: 'LG Authorized Service',
    record_date: '2025-06-22T14:00:00', next_service_due: '2025-12-22',
    compliance_standard: null, compliance_notes: null,
  },
  {
    id: 3, record_type: 'inspection', title: 'Annual Warranty Inspection',
    description: 'Required annual inspection for extended warranty compliance.',
    findings: 'All components operating within spec. Warranty remains valid.',
    parts_used: [],
    performed_by_name: 'LG Philippines - Warranty Dept',
    record_date: '2025-01-15T09:00:00', next_service_due: '2026-01-15',
    compliance_standard: 'PNS ISO 5149-1:2014',
    compliance_notes: 'Refrigerant system integrity verified per Philippine National Standard for refrigerating systems.',
  },
  {
    id: 4, record_type: 'maintenance', title: 'Initial Cleaning & Gas Top-up',
    description: 'First preventive maintenance after 6 months of operation.',
    findings: 'Minor low on refrigerant — topped up 200g R32.',
    parts_used: ['R32 Refrigerant 200g'],
    performed_by_name: 'CoolTech HVAC Services',
    record_date: '2024-01-10T10:30:00', next_service_due: '2024-07-10',
    compliance_standard: null, compliance_notes: null,
  },
  {
    id: 5, record_type: 'installation', title: 'Unit Installation & Commissioning',
    description: 'New split-type inverter AC installed in master bedroom. Includes mounting, piping, electrical connection, and vacuum/charge.',
    findings: 'Installation completed. Vacuum hold test passed. Initial cooling verified.',
    parts_used: ['Copper Piping 5m', 'Wall Bracket', 'Drain Hose 3m', 'Cable 3x2.5mm'],
    performed_by_name: 'LG Authorized Installer',
    record_date: '2023-06-15T08:00:00', next_service_due: '2024-01-15',
    compliance_standard: 'PEC 2017 Art. 4.40',
    compliance_notes: 'Electrical installation compliant with Philippine Electrical Code 2017 — dedicated 20A circuit with ELCB.',
  },
];

const DEMO_DOCS = [
  { id: 1, doc_type: 'warranty', title: 'LG Extended Warranty Certificate', file_url: '#', uploaded_at: '2023-06-15T12:00:00' },
  { id: 2, doc_type: 'manual', title: 'HS-18ISY Owner Manual (PDF)', file_url: '#', uploaded_at: '2023-06-15T12:00:00' },
  { id: 3, doc_type: 'invoice', title: 'Installation Invoice — LG Auth.', file_url: '#', uploaded_at: '2023-06-16T09:00:00' },
  { id: 4, doc_type: 'compliance', title: 'PEC 2017 Compliance Certificate', file_url: '#', uploaded_at: '2023-06-20T14:00:00' },
];

// Make functions global
window.switchPassportTab = switchPassportTab;
window.openAddRecordModal = openAddRecordModal;
window.closeAddRecordModal = closeAddRecordModal;
window.submitRecord = submitRecord;

// ── Init ─────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', loadPassport);
