import { useState, useEffect } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Plus, Edit, Trash2, Eye, Download, List, LayoutGrid,
  Building2, AlertTriangle, CheckCircle, ChevronUp, ChevronDown,
  Search, X, Sliders, RefreshCw, Upload
} from 'lucide-react';
import { assetsApi, buildingsApi } from '../../api/client';
import CsvImportModal from '../../components/shared/CsvImportModal.jsx';
import {
  Badge, Modal, ConfirmDialog, FormField,
  Pagination, StatCard, ProgressBar
} from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';

// ── Constants ────────────────────────────────────────────────
const CATEGORIES = ['HVAC','Elevator','Pump','Generator','Chiller','Boiler','Transformer',
  'Fire Panel','Access Control','Lighting','Plumbing','Electrical','IT Equipment','Other'];
const STATUSES   = ['operational','needs-maintenance','under-repair','decommissioned'];
const CONDITIONS = ['excellent','good','fair','poor','critical'];
const EMPTY = {
  asset_tag:'', name:'', category:'', manufacturer:'', model:'', serial_number:'',
  building_id:'', location:'', status:'operational', condition:'good',
  purchase_date:'', purchase_cost:'', installation_date:'', warranty_expiry:'',
  next_pm_date:'', notes:'',
};

const statusVariant = s => ({
  operational:'success', 'needs-maintenance':'warning',
  'under-repair':'info', decommissioned:'default'
})[s] || 'default';

const conditionColor = c => ({
  excellent:'emerald', good:'blue', fair:'amber', poor:'orange', critical:'red'
})[c] || 'gray';

const SortIcon = ({ field, sort, dir }) =>
  sort === field
    ? dir === 'asc' ? <ChevronUp className="w-3 h-3 ml-0.5" /> : <ChevronDown className="w-3 h-3 ml-0.5" />
    : <ChevronUp className="w-3 h-3 ml-0.5 opacity-20" />;

// ── Tab panel inside detail modal ────────────────────────────
const DetailTabs = ({ asset }) => {
  const [tab, setTab] = useState('info');
  const { data: woHistory } = useQuery({
    queryKey: ['asset-wo', asset.id],
    queryFn: () => import('../../api/client').then(m =>
      m.workOrdersApi.list({ asset_id: asset.id, page: 1, limit: 10 }).then(r => r.data)
    ),
    enabled: tab === 'history',
  });

  const tabs = [
    { id: 'info',    label: 'Details' },
    { id: 'history', label: 'WO History' },
    { id: 'docs',    label: 'Documents' },
  ];

  return (
    <div>
      <div className="flex border-b border-gray-200 dark:border-slate-700 mb-4">
        {tabs.map(t => (
          <button key={t.id} onClick={() => setTab(t.id)}
            className={`px-4 py-2.5 text-sm font-medium border-b-2 transition-colors ${
              tab === t.id
                ? 'border-blue-500 text-blue-600 dark:text-blue-400'
                : 'border-transparent text-gray-500 hover:text-gray-700 dark:hover:text-slate-300'
            }`}>
            {t.label}
          </button>
        ))}
      </div>

      {tab === 'info' && (
        <div className="grid grid-cols-2 gap-x-8 gap-y-0 text-sm">
          {[
            ['Asset Tag',       asset.asset_tag],
            ['Category',        asset.category],
            ['Manufacturer',    asset.manufacturer],
            ['Model',           asset.model],
            ['Serial Number',   asset.serial_number],
            ['Building',        asset.building_name],
            ['Location',        asset.location],
            ['Status',          asset.status?.replace('-', ' ')],
            ['Condition',       asset.condition],
            ['Purchase Date',   asset.purchase_date],
            ['Purchase Cost',   asset.purchase_cost ? `$${Number(asset.purchase_cost).toLocaleString()}` : '—'],
            ['Install Date',    asset.installation_date],
            ['Warranty Expiry', asset.warranty_expiry],
            ['Next PM Date',    asset.next_pm_date],
            ['Health Score',    asset.health_score ? `${asset.health_score}%` : '—'],
            ['Failure Prob.',   asset.failure_probability ? `${asset.failure_probability}%` : '—'],
          ].map(([k, v]) => (
            <div key={k} className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
              <span className="text-gray-500 dark:text-slate-400">{k}</span>
              <span className="font-medium text-gray-900 dark:text-white text-right">{v || '—'}</span>
            </div>
          ))}
          {asset.notes && (
            <div className="col-span-2 mt-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg text-xs text-gray-600 dark:text-slate-300">
              <h3 className="font-semibold mb-1 text-gray-700 dark:text-slate-200 text-sm">Notes</h3>
              {asset.notes}
            </div>
          )}
        </div>
      )}

      {tab === 'history' && (
        <div>
          {!woHistory?.data?.length ? (
            <p className="text-sm text-gray-400 text-center py-6">No work orders for this asset yet</p>
          ) : (
            <ul className="divide-y divide-gray-100 dark:divide-slate-700">
              {woHistory.data.map(wo => (
                <li key={wo.id} className="py-2.5 flex items-center justify-between gap-3">
                  <div>
                    <p className="text-xs font-mono font-bold text-blue-600">{wo.wo_number}</p>
                    <p className="text-sm text-gray-800 dark:text-white truncate max-w-xs">{wo.title}</p>
                  </div>
                  <div className="flex items-center gap-2 flex-shrink-0">
                    <span className="text-xs text-gray-400">{wo.created_at?.slice(0,10)}</span>
                    <Badge variant={({completed:'success','in-progress':'primary',open:'default'})[wo.status]||'default'} size="sm">{wo.status}</Badge>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}

      {tab === 'docs' && (
        <AssetDocuments asset={asset} />
      )}
    </div>

  );
};

// ── Asset Documents ────────────────────────────────────────────
const ALLOWED_TYPES = ['application/pdf','image/png','image/jpeg','image/gif','application/msword',
  'application/vnd.openxmlformats-officedocument.wordprocessingml.document'];
const MAX_SIZE_MB = 10;

const AssetDocuments = ({ asset }) => {
  const storageKey = `fhp_asset_docs_${asset?.id}`;
  const [docs, setDocs] = useState(() => {
    try { return JSON.parse(localStorage.getItem(storageKey) || '[]'); } catch { return []; }
  });
  const [dragOver, setDragOver] = useState(false);
  const toast = useToast();

  const saveDocs = (next) => {
    setDocs(next);
    try { localStorage.setItem(storageKey, JSON.stringify(next)); } catch { /* intentionally empty */ }
  };

  const handleFiles = (files) => {
    const arr = Array.from(files);
    const valid = arr.filter(f => {
      if (!ALLOWED_TYPES.includes(f.type)) { toast(`${f.name}: unsupported file type`, 'error'); return false; }
      if (f.size > MAX_SIZE_MB * 1024 * 1024) { toast(`${f.name}: exceeds ${MAX_SIZE_MB}MB limit`, 'error'); return false; }
      return true;
    });
    if (!valid.length) return;
    const newDocs = valid.map(f => ({
      id: `${Date.now()}-${Math.random()}`,
      name: f.name,
      size: f.size,
      type: f.type,
      uploadedAt: new Date().toISOString(),
    }));
    saveDocs([...docs, ...newDocs]);
    toast(`${newDocs.length} document${newDocs.length !== 1 ? 's' : ''} attached`, 'success');
  };

  const removeDoc = (id) => { saveDocs(docs.filter(d => d.id !== id)); toast('Document removed', 'info'); };

  const fmtSize = (bytes) => bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(0)} KB` : `${(bytes / (1024*1024)).toFixed(1)} MB`;
  const fmtType = (t) => t.includes('pdf') ? 'PDF' : t.includes('image') ? 'Image' : 'Document';

  return (
    <div className="space-y-3">
      {/* Drop zone */}
      <label
        onDragOver={e => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onDrop={e => { e.preventDefault(); setDragOver(false); handleFiles(e.dataTransfer.files); }}
        className={`flex flex-col items-center justify-center gap-2 p-6 rounded-xl border-2 border-dashed cursor-pointer transition-colors ${
          dragOver ? 'border-blue-400 bg-blue-50 dark:bg-blue-900/20' : 'border-gray-200 dark:border-slate-600 hover:border-blue-300 hover:bg-gray-50 dark:hover:bg-slate-700/40'
        }`}>
        <Upload className="w-7 h-7 text-gray-400" />
        <p className="text-sm font-medium text-gray-600 dark:text-slate-400">Drop files here or <span className="text-blue-600">browse</span></p>
        <p className="text-xs text-gray-400">PDF, images, Word documents · max {MAX_SIZE_MB}MB each</p>
        <input type="file" multiple accept=".pdf,.png,.jpg,.jpeg,.gif,.doc,.docx"
          className="hidden" onChange={e => handleFiles(e.target.files)} />
      </label>

      {/* Document list */}
      {docs.length === 0 ? (
        <div className="text-center py-4 text-sm text-gray-400">No documents attached yet</div>
      ) : (
        <ul className="space-y-2">
          {docs.map(doc => (
            <li key={doc.id} className="flex items-center gap-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg group">
              <Download className="w-4 h-4 text-blue-500 flex-shrink-0" />
              <div className="flex-1 min-w-0">
                <p className="text-sm font-medium text-gray-900 dark:text-white truncate">{doc.name}</p>
                <p className="text-xs text-gray-400">{fmtType(doc.type)} · {fmtSize(doc.size)} · {new Date(doc.uploadedAt).toLocaleDateString()}</p>
              </div>
              <button onClick={() => removeDoc(doc.id)} aria-label={`Remove ${doc.name}`}
                className="opacity-0 group-hover:opacity-100 p-1 text-gray-300 hover:text-red-500 transition-all">
                <X className="w-4 h-4" />
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
};

// ── Main page ─────────────────────────────────────────────────
export default function AssetsPage() {
  const qc     = useQueryClient();
  const toast  = useToast();

  // State
  const [page,     setPage]     = useState(1);
  const [search,   setSearch]   = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [category, setCategory] = useState('');
  const [status,   setStatus]   = useState('');
  const [building, setBuilding] = useState('');
  const [sort,     setSort]     = useState('created_at');
  const [dir,      setDir]      = useState('desc');
  const [view,     setView]     = useState('table');

  const [selected,    setSelected]    = useState(null);
  const [showCreate,  setShowCreate]  = useState(false);
  const [editItem,    setEditItem]    = useState(null);
  const [deleteItem,  setDeleteItem]  = useState(null);
  const [bulkSelected,setBulkSelected]= useState(new Set());
  const [showImport, setShowImport] = useState(false);
  const [bulkStatusPicker, setBulkStatusPicker] = useState(false);
  const [bulkDeleteConfirm, setBulkDeleteConfirm] = useState(false);
  const [bulkPending, setBulkPending] = useState(false);
  const [form,        setForm]        = useState(EMPTY);

  // Debounce search
  useEffect(() => {
    const t = setTimeout(() => setDebouncedSearch(search), 350);
    return () => clearTimeout(t);
  }, [search]);
  useEffect(() => setPage(1), [debouncedSearch, category, status, building]);

  // Data
  const { data, isLoading } = useQuery({
    queryKey: ['assets', { page, search: debouncedSearch, category, status, building, sort, dir }],
    queryFn: () => assetsApi.list({ page, limit: 25, search: debouncedSearch, category, status, building, sort, dir }).then(r => r.data),
    keepPreviousData: true,
  });
  const { data: buildings = [] } = useQuery({
    queryKey: ['buildings'],
    queryFn:  () => buildingsApi.list().then(r => r.data),
  });

  // Mutations
  const createM = useMutation({
    mutationFn: assetsApi.create,
    onSuccess: () => { qc.invalidateQueries(['assets']); toast('Asset created', 'success'); setShowCreate(false); setForm(EMPTY); },
    onError:   e => toast(e.response?.data?.error || 'Failed to create asset', 'error'),
  });
  const editM = useMutation({
    mutationFn: ({ id, data }) => assetsApi.update(id, data),
    onSuccess: () => { qc.invalidateQueries(['assets']); toast('Asset updated', 'success'); setEditItem(null); },
    onError:   e => toast(e.response?.data?.error || 'Failed to update', 'error'),
  });
  const deleteM = useMutation({
    mutationFn: assetsApi.delete,
    onSuccess: () => {
      qc.invalidateQueries(['assets']);
      toast('Asset deleted', 'info');
      setDeleteItem(null); setSelected(null);
    },
    onError: () => toast('Failed to delete', 'error'),
  });

  const openEdit  = a => { setForm({ ...EMPTY, ...a, building_id: a.building_id || '' }); setEditItem(a); };
  const handleSave = () => {
    if (!form.asset_tag.trim() || !form.name.trim()) return toast('Asset tag and name are required', 'error');
    if (editItem) editM.mutate({ id: editItem.id, data: form });
    else          createM.mutate(form);
  };

  // Sort handler
  const handleSort = field => {
    if (sort === field) setDir(d => d === 'asc' ? 'desc' : 'asc');
    else { setSort(field); setDir('asc'); }
    setPage(1);
  };

  // Bulk select
  const toggleBulk = id => setBulkSelected(s => {
    const next = new Set(s);
    next.has(id) ? next.delete(id) : next.add(id);
    return next;
  });
  const toggleAll = () => {
    if (bulkSelected.size === assets.length) setBulkSelected(new Set());
    else setBulkSelected(new Set(assets.map(a => a.id)));
  };

  // CSV export
  const exportCSV = () => {
    const rows = assets.filter(a => bulkSelected.size === 0 || bulkSelected.has(a.id));
    if (!rows.length) return toast('No assets to export', 'warning');
    const keys = ['asset_tag','name','category','status','condition','building_name','location','health_score','next_pm_date','manufacturer','model'];
    const csv  = [keys.join(','), ...rows.map(r => keys.map(k => JSON.stringify(r[k] ?? '')).join(','))].join('\n');
    const url  = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
    Object.assign(document.createElement('a'), { href: url, download: 'assets.csv' }).click();
    URL.revokeObjectURL(url);
    toast(`Exported ${rows.length} assets`, 'success');
  };

  // ── Bulk operations ─────────────────────────────────────────
  const runBulkStatus = async (newStatus) => {
    setBulkStatusPicker(false);
    setBulkPending(true);
    const ids = [...bulkSelected];
    const results = await Promise.allSettled(
      ids.map(id => assetsApi.update(id, { status: newStatus }))
    );
    const ok  = results.filter(r => r.status === 'fulfilled').length;
    const bad = results.filter(r => r.status === 'rejected').length;
    qc.invalidateQueries({ queryKey: ['assets'] });
    setBulkSelected(new Set());
    setBulkPending(false);
    if (bad === 0) toast(`${ok} asset${ok !== 1 ? 's' : ''} set to "${newStatus}"`, 'success');
    else toast(`${ok} updated, ${bad} failed`, 'warning');
  };

  const runBulkDelete = async () => {
    setBulkDeleteConfirm(false);
    setBulkPending(true);
    const ids = [...bulkSelected];
    const results = await Promise.allSettled(ids.map(id => assetsApi.delete(id)));
    const ok  = results.filter(r => r.status === 'fulfilled').length;
    const bad = results.filter(r => r.status === 'rejected').length;
    qc.invalidateQueries({ queryKey: ['assets'] });
    setBulkSelected(new Set());
    setBulkPending(false);
    if (bad === 0) toast(`${ok} asset${ok !== 1 ? 's' : ''} deleted`, 'info');
    else toast(`${ok} deleted, ${bad} failed (may lack permission)`, 'warning');
  };


  const clearFilters = () => { setSearch(''); setCategory(''); setStatus(''); setBuilding(''); };
  const hasFilters   = search || category || status || building;

  const assets = data?.data  || [];
  const total  = data?.total || 0;

  // KPI calcs
  const operational = assets.filter(a => a.status === 'operational').length;
  const needsAttn   = assets.filter(a => ['needs-maintenance','under-repair'].includes(a.status)).length;
  const avgHealth   = assets.length ? Math.round(assets.reduce((s, a) => s + Number(a.health_score || 0), 0) / assets.length) : 0;
  const critCount   = assets.filter(a => a.condition === 'critical' || a.condition === 'poor').length;

  return (
    <div className="space-y-5">

      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-white">Asset Management</h1>
          <p className="text-sm text-gray-500 dark:text-slate-400">
            {total.toLocaleString()} assets · AI-powered health scoring and predictive maintenance
          </p>
        </div>
        <div className="flex gap-2">
          <button onClick={exportCSV}
            className="px-3 py-2 text-sm bg-white dark:bg-slate-700 border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-600 flex items-center gap-1.5 text-gray-700 dark:text-slate-300">
            <Download className="w-4 h-4" />
            {bulkSelected.size > 0 ? `Export (${bulkSelected.size})` : 'Export CSV'}
          </button>
          <button onClick={() => { setForm(EMPTY); setShowCreate(true); }}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 flex items-center gap-1.5">
            <Plus className="w-4 h-4" />New Asset
          </button>
        </div>
      </div>

      {/* KPIs */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatCard label="Operational"    value={operational} icon={CheckCircle} color="emerald" loading={isLoading} />
        <StatCard label="Needs Attention" value={needsAttn}  icon={AlertTriangle} color="amber" loading={isLoading} />
        <StatCard label="Avg Health"     value={`${avgHealth}%`} icon={Building2} color="blue"   loading={isLoading} />
        <StatCard label="Critical / Poor" value={critCount}  icon={AlertTriangle} color="red"   loading={isLoading} />
      </div>

      {/* Filters */}
      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 p-3">
        <div className="flex flex-wrap gap-2 items-center">
          <div className="relative">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-gray-400" />
            <input
              value={search} onChange={e => setSearch(e.target.value)}
              placeholder="Search tag, name, serial…"
              className="pl-9 pr-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500 w-52"
            />
            {search && <button onClick={() => setSearch('')} aria-label="Clear search" className="absolute right-2 top-1/2 -translate-y-1/2"><X className="w-3.5 h-3.5 text-gray-400" /></button>}
          </div>

          {[
            ['All Categories', CATEGORIES, category, setCategory],
            ['All Statuses',   STATUSES,   status,   setStatus],
          ].map(([ph, opts, val, setter], i) => (
            <select key={i} value={val} onChange={e => setter(e.target.value)} aria-label={ph}
              className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
              <option value="">{ph}</option>
              {opts.map(o => <option key={o} value={o}>{o.replace('-', ' ')}</option>)}
            </select>
          ))}

          <select value={building} onChange={e => setBuilding(e.target.value)} aria-label="Filter by building"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Buildings</option>
            {buildings.map(b => <option key={b.id} value={b.id}>{b.name}</option>)}
          </select>

          {hasFilters && (
            <button onClick={clearFilters} className="px-3 py-1.5 text-xs text-gray-500 hover:text-red-500 flex items-center gap-1 border border-gray-200 dark:border-slate-600 rounded-lg hover:border-red-300">
              <X className="w-3.5 h-3.5" />Clear
            </button>
          )}

          <span className="text-sm text-gray-500 ml-auto">{total.toLocaleString()} results</span>

          <div className="flex gap-1 ml-2">
            <button onClick={() => setView('table')} aria-label="Table view" aria-pressed={view === 'table'}
              className={`p-1.5 rounded-lg ${view === 'table' ? 'bg-blue-100 text-blue-600 dark:bg-blue-900/40 dark:text-blue-400' : 'text-gray-400 hover:bg-gray-100 dark:hover:bg-slate-700'}`}>
              <List className="w-4 h-4" />
            </button>
            <button onClick={() => setView('grid')} aria-label="Grid view" aria-pressed={view === 'grid'}
              className={`p-1.5 rounded-lg ${view === 'grid' ? 'bg-blue-100 text-blue-600 dark:bg-blue-900/40 dark:text-blue-400' : 'text-gray-400 hover:bg-gray-100 dark:hover:bg-slate-700'}`}>
              <LayoutGrid className="w-4 h-4" />
            </button>
          </div>
        </div>

        {bulkSelected.size > 0 && (
          <div className="mt-2 pt-2 border-t border-gray-100 dark:border-slate-700 flex items-center gap-2 flex-wrap">
            <span className="text-xs font-medium text-blue-600 mr-1">
              {bulkSelected.size} selected
            </span>
            <div className="flex items-center gap-2 flex-wrap">
              {/* Status change */}
              <div className="relative">
                <button
                  onClick={() => setBulkStatusPicker(p => !p)}
                  disabled={bulkPending}
                  className="text-xs px-2.5 py-1.5 bg-blue-50 dark:bg-blue-900/20 text-blue-700 dark:text-blue-300 hover:bg-blue-100 dark:hover:bg-blue-900/40 rounded-lg border border-blue-200 dark:border-blue-800 flex items-center gap-1.5 disabled:opacity-50">
                  <Sliders className="w-3 h-3"/>Set Status
                </button>
                {bulkStatusPicker && (
                  <div className="absolute top-full left-0 mt-1 z-20 bg-white dark:bg-slate-800 border border-gray-200 dark:border-slate-700 rounded-xl shadow-xl overflow-hidden min-w-[160px]">
                    {['operational','maintenance','out-of-service'].map(s => (
                      <button key={s} onClick={() => runBulkStatus(s)}
                        className="w-full text-left px-3 py-2.5 text-xs hover:bg-gray-50 dark:hover:bg-slate-700 capitalize text-gray-700 dark:text-slate-300">
                        {s.replace(/-/g,' ')}
                      </button>
                    ))}
                  </div>
                )}
              </div>
              {/* Export */}
              <button
                onClick={exportCSV}
                disabled={bulkPending}
                className="text-xs px-2.5 py-1.5 bg-gray-50 dark:bg-slate-700 text-gray-600 dark:text-slate-300 hover:bg-gray-100 dark:hover:bg-slate-600 rounded-lg border border-gray-200 dark:border-slate-600 flex items-center gap-1.5 disabled:opacity-50">
                <Download className="w-3 h-3"/>Export CSV
              </button>
              {/* Bulk delete */}
              <button
                onClick={() => setBulkDeleteConfirm(true)}
                disabled={bulkPending}
                className="text-xs px-2.5 py-1.5 bg-red-50 dark:bg-red-900/20 text-red-600 dark:text-red-400 hover:bg-red-100 dark:hover:bg-red-900/30 rounded-lg border border-red-200 dark:border-red-800 flex items-center gap-1.5 disabled:opacity-50">
                <Trash2 className="w-3 h-3"/>Delete Selected
              </button>
              {bulkPending && <RefreshCw className="w-3.5 h-3.5 text-blue-500 animate-spin"/>}
              <button
                onClick={() => setBulkSelected(new Set())}
                className="text-xs text-gray-400 hover:text-gray-600 ml-1">
                ✕ Clear
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Table */}
      {view === 'table' && (
        <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 overflow-hidden">
          <div className="overflow-x-auto" role="region" aria-live="polite" aria-label="Table results">
            <table className="w-full">
              <thead className="bg-gray-50 dark:bg-slate-700 border-b border-gray-200 dark:border-slate-700">
                <tr>
                  <th className="w-10 px-3 py-3">
                    <input type="checkbox" checked={bulkSelected.size === assets.length && assets.length > 0}
                      onChange={toggleAll} className="rounded border-gray-300" />
                  </th>
                  {[
                    ['asset_tag',  'Asset Tag'],
                    ['name',       'Name'],
                    ['category',   'Category'],
                    ['building',   'Building'],
                    ['status',     'Status'],
                    ['health_score','Health'],
                    ['condition',  'Condition'],
                    ['next_pm_date','Next PM'],
                  ].map(([field, label]) => (
                    <th key={field} scope="col"
                      onClick={() => handleSort(field)}
                      aria-sort={sort === field ? (dir === 'asc' ? 'ascending' : 'descending') : 'none'}
                      className="px-4 py-3 text-left text-xs font-semibold text-gray-500 dark:text-slate-400 uppercase tracking-wider cursor-pointer hover:text-gray-700 dark:hover:text-slate-200 select-none whitespace-nowrap">
                      <span className="flex items-center gap-0.5">
                        {label}<SortIcon field={field} sort={sort} dir={dir} />
                      </span>
                    </th>
                  ))}
                  <th scope="col" className="px-4 py-3 text-left text-xs font-semibold text-gray-500 dark:text-slate-400 uppercase tracking-wider">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-100 dark:divide-slate-700">
                {isLoading ? (
                  Array.from({ length: 8 }, (_, i) => (
                    <tr key={i}>{Array.from({ length: 10 }, (_, j) => (
                      <td key={j} className="px-4 py-3"><div className="h-4 bg-gray-200 dark:bg-slate-700 rounded animate-pulse" /></td>
                    ))}</tr>
                  ))
                ) : assets.length === 0 ? (
                  <tr><td colSpan={10} className="py-16 text-center">
                    <Building2 className="w-10 h-10 text-gray-300 mx-auto mb-3" />
                    <p className="text-gray-500 font-medium">No assets found</p>
                    <p className="text-xs text-gray-400 mt-1">{hasFilters ? 'Try adjusting your filters' : 'Create your first asset to get started'}</p>
                    {!hasFilters && <button onClick={()=>{setForm({...EMPTY});setShowCreate(true);}} className="mt-3 px-4 py-1.5 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700">Add First Asset</button>}
                  </td></tr>
                ) : assets.map(a => (
                  <tr key={a.id}
                    className={`hover:bg-gray-50 dark:hover:bg-slate-700/40 transition-colors ${bulkSelected.has(a.id) ? 'bg-blue-50 dark:bg-blue-900/20' : ''}`}>
                    <td className="px-3 py-3" onClick={e => e.stopPropagation()}>
                      <input type="checkbox" checked={bulkSelected.has(a.id)}
                        onChange={() => toggleBulk(a.id)} className="rounded border-gray-300" />
                    </td>
                    <td className="px-4 py-3 cursor-pointer" role="button" tabIndex={0} aria-label={`View asset ${a.asset_tag}`}
                      onClick={() => setSelected(a)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();setSelected(a);}}}>
                      <span className="font-mono text-xs font-bold text-blue-600 dark:text-blue-400">{a.asset_tag}</span>
                    </td>
                    <td className="px-4 py-3 cursor-pointer" onClick={() => setSelected(a)}>
                      <span className="text-sm font-medium text-gray-900 dark:text-white">{a.name}</span>
                      {a.manufacturer && <p className="text-xs text-gray-400">{a.manufacturer}</p>}
                    </td>
                    <td className="px-4 py-3 text-xs text-gray-500 dark:text-slate-400">{a.category}</td>
                    <td className="px-4 py-3 text-xs text-gray-500 dark:text-slate-400 max-w-[100px] truncate">{a.building_name || '—'}</td>
                    <td className="px-4 py-3"><Badge variant={statusVariant(a.status)} size="sm">{a.status?.replace('-', ' ')}</Badge></td>
                    <td className="px-4 py-3 w-28">
                      <div className="flex items-center gap-2">
                        <div className="flex-1">
                          <ProgressBar value={a.health_score || 0}
                            color={a.health_score > 70 ? 'emerald' : a.health_score > 40 ? 'amber' : 'red'}
                            size="sm" showLabel={false} />
                        </div>
                        <span className="text-xs font-bold text-gray-700 dark:text-slate-300 w-8 text-right">{a.health_score || 0}%</span>
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <Badge variant={conditionColor(a.condition)} size="sm">{a.condition}</Badge>
                    </td>
                    <td className={`px-4 py-3 text-xs font-medium whitespace-nowrap ${a.next_pm_date && new Date(a.next_pm_date) < new Date() ? 'text-red-600' : 'text-gray-500 dark:text-slate-400'}`}>
                      {a.next_pm_date || '—'}
                    </td>
                    <td className="px-4 py-3" onClick={e => e.stopPropagation()}>
                      <div className="flex gap-1">
                        <button onClick={() => setSelected(a)} className="p-1.5 hover:bg-blue-50 dark:hover:bg-blue-900/30 rounded text-blue-500" aria-label="View asset" title="View detail"><Eye className="w-3.5 h-3.5" /></button>
                        <button onClick={() => openEdit(a)} className="p-1.5 hover:bg-gray-100 dark:hover:bg-slate-600 rounded text-gray-500" aria-label="Edit asset" title="Edit"><Edit className="w-3.5 h-3.5" /></button>
                        <button onClick={() => setDeleteItem(a)} className="p-1.5 hover:bg-red-50 dark:hover:bg-red-900/30 rounded text-red-500" aria-label="Delete asset" title="Delete"><Trash2 className="w-3.5 h-3.5" /></button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Pagination total={total} page={page} perPage={25} onPageChange={setPage} />
        </div>
      )}

      {/* Grid */}
      {view === 'grid' && (
        <div>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
            {isLoading
              ? Array.from({ length: 8 }, (_, i) => <div key={i} className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 h-48 animate-pulse" />)
              : assets.map(a => (
                <div key={a.id} role="button" tabIndex={0} aria-label={`View asset: ${a.name} (${a.asset_tag})`}
                  onClick={() => setSelected(a)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();setSelected(a);}}}
                  className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 p-4 hover:shadow-lg hover:border-blue-300 dark:hover:border-blue-600 transition-all cursor-pointer">
                  <div className="flex items-start justify-between mb-2">
                    <div>
                      <span className="font-mono text-xs font-bold text-blue-600 dark:text-blue-400">{a.asset_tag}</span>
                      <p className="text-sm font-semibold text-gray-900 dark:text-white mt-0.5 leading-tight">{a.name}</p>
                    </div>
                    <Badge variant={statusVariant(a.status)} size="sm">{a.status?.replace('-',' ')}</Badge>
                  </div>
                  <p className="text-xs text-gray-500 dark:text-slate-400 mb-3">{a.category} · {a.building_name || '—'}</p>
                  <div className="mb-2">
                    <div className="flex justify-between text-xs text-gray-500 mb-1">
                      <span>Health</span>
                      <span className="font-bold">{a.health_score || 0}%</span>
                    </div>
                    <ProgressBar value={a.health_score || 0} color={a.health_score > 70 ? 'emerald' : a.health_score > 40 ? 'amber' : 'red'} size="sm" showLabel={false} />
                  </div>
                  <div className="flex justify-between items-center">
                    <Badge variant={conditionColor(a.condition)} size="sm">{a.condition}</Badge>
                    <span className="text-xs text-gray-400">{a.next_pm_date ? `PM: ${a.next_pm_date}` : ''}</span>
                  </div>
                </div>
              ))
            }
          </div>
          <div className="mt-4"><Pagination total={total} page={page} perPage={25} onPageChange={setPage} /></div>
        </div>
      )}

      {/* ── Detail Modal ─────────────────────────────────────────── */}
      <Modal isOpen={!!selected} onClose={() => setSelected(null)} title={selected ? `${selected.asset_tag} — ${selected.name}` : ''} size="xl">
        {selected && (
          <div className="space-y-4">
            {/* Health strip */}
            <div className="grid grid-cols-3 gap-3">
              {[
                ['Health Score',       `${selected.health_score || 0}%`,          selected.health_score > 70 ? 'text-emerald-600' : selected.health_score > 40 ? 'text-amber-600' : 'text-red-600'],
                ['Failure Probability',`${selected.failure_probability || 0}%`,    selected.failure_probability > 50 ? 'text-red-600' : 'text-gray-900 dark:text-white'],
                ['Remaining Useful Life', selected.remaining_useful_life ? `${selected.remaining_useful_life}mo` : '—', 'text-gray-900 dark:text-white'],
              ].map(([label, value, cls]) => (
                <div key={label} className="bg-gray-50 dark:bg-slate-700 rounded-lg p-3 text-center">
                  <p className="text-xs text-gray-500 dark:text-slate-400">{label}</p>
                  <p className={`text-xl font-bold mt-1 ${cls}`}>{value}</p>
                </div>
              ))}
            </div>

            <DetailTabs asset={selected} />

            <div className="flex gap-2 pt-3 border-t border-gray-200 dark:border-slate-700">
              <button onClick={() => { openEdit(selected); setSelected(null); }}
                className="px-3 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 flex items-center gap-1.5">
                <Edit className="w-4 h-4" />Edit
              </button>
              <button onClick={() => { setDeleteItem(selected); setSelected(null); }}
                className="px-3 py-2 text-sm border border-red-300 text-red-600 rounded-lg hover:bg-red-50 flex items-center gap-1.5">
                <Trash2 className="w-4 h-4" />Delete
              </button>
            </div>
          </div>
        )}
      </Modal>

      {/* ── Create / Edit Modal ──────────────────────────────────── */}
      <Modal isOpen={showCreate || !!editItem} onClose={() => { setShowCreate(false); setEditItem(null); setForm({...EMPTY}); }}
        title={editItem ? `Edit: ${editItem.name}` : 'New Asset'} size="xl">
        <div className="grid grid-cols-2 gap-4">
          <FormField label="Asset Tag"    value={form.asset_tag}    onChange={v => setForm(p => ({ ...p, asset_tag: v }))}    required name="at"  placeholder="HVAC-001" />
          <FormField label="Name"         value={form.name}         onChange={v => setForm(p => ({ ...p, name: v }))}         required name="an"  placeholder="Roof-Top HVAC Unit 1" />
          <FormField label="Category"     value={form.category}     onChange={v => setForm(p => ({ ...p, category: v }))}     type="select" options={CATEGORIES} name="ac" />
          <FormField label="Status"       value={form.status}       onChange={v => setForm(p => ({ ...p, status: v }))}       type="select" options={STATUSES.map(s => ({ value: s, label: s.replace('-', ' ') }))} name="as" />
          <FormField label="Condition"    value={form.condition}    onChange={v => setForm(p => ({ ...p, condition: v }))}    type="select" options={CONDITIONS} name="acon" />
          <FormField label="Building"     value={form.building_id}  onChange={v => setForm(p => ({ ...p, building_id: v }))}  type="select" options={buildings.map(b => ({ value: b.id, label: b.name }))} name="ab" />
          <FormField label="Location"     value={form.location}     onChange={v => setForm(p => ({ ...p, location: v }))}     placeholder="Roof Level 3" name="aloc" />
          <FormField label="Manufacturer" value={form.manufacturer} onChange={v => setForm(p => ({ ...p, manufacturer: v }))} placeholder="Carrier" name="amfr" />
          <FormField label="Model"        value={form.model}        onChange={v => setForm(p => ({ ...p, model: v }))}        placeholder="50XC-060" name="amod" />
          <FormField label="Serial #"     value={form.serial_number} onChange={v => setForm(p => ({ ...p, serial_number: v }))} name="aser" />
          <FormField label="Purchase Date"  value={form.purchase_date}   onChange={v => setForm(p => ({ ...p, purchase_date: v }))}   type="date" name="apd" />
          <FormField label="Purchase Cost"  value={form.purchase_cost}   onChange={v => setForm(p => ({ ...p, purchase_cost: v }))}   type="number" placeholder="12500" name="apc" />
          <FormField label="Install Date"   value={form.installation_date} onChange={v => setForm(p => ({ ...p, installation_date: v }))} type="date" name="aid" />
          <FormField label="Warranty Expiry" value={form.warranty_expiry} onChange={v => setForm(p => ({ ...p, warranty_expiry: v }))}  type="date" name="awe" />
          <FormField label="Next PM Date"   value={form.next_pm_date}    onChange={v => setForm(p => ({ ...p, next_pm_date: v }))}    type="date" name="anpm" />
          <div className="col-span-2">
            <FormField label="Notes" value={form.notes} onChange={v => setForm(p => ({ ...p, notes: v }))} type="textarea" name="anotes" />
          </div>
        </div>
        <div className="flex justify-end gap-3 pt-5 mt-2 border-t border-gray-200 dark:border-slate-700">
          <button onClick={() => { setShowCreate(false); setEditItem(null); }}
            className="px-4 py-2 text-sm border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700">
            Cancel
          </button>
          <button onClick={handleSave} disabled={!form.asset_tag || !form.name || createM.isPending || editM.isPending}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50">
            {editItem ? 'Save Changes' : 'Create Asset'}
          </button>
        </div>
      </Modal>

      <ConfirmDialog
        isOpen={!!deleteItem} onClose={() => setDeleteItem(null)}
        onConfirm={() => deleteM.mutate(deleteItem?.id)}
        title="Delete Asset"
        message={`Permanently delete ${deleteItem?.asset_tag} — ${deleteItem?.name}? All associated PM schedules will also be removed. This cannot be undone.`}
      />
      <CsvImportModal
        isOpen={showImport}
        onClose={() => setShowImport(false)}
        type="assets"
        onSuccess={() => { qc.invalidateQueries({ queryKey: ['assets'] }); }}
      />
      <ConfirmDialog
        isOpen={bulkDeleteConfirm} onClose={() => setBulkDeleteConfirm(false)}
        onConfirm={runBulkDelete}
        title={`Delete ${bulkSelected.size} Asset${bulkSelected.size !== 1 ? 's' : ''}?`}
        message={`Permanently delete ${bulkSelected.size} selected asset${bulkSelected.size !== 1 ? 's' : ''}? This cannot be undone. Assets with active work orders may fail to delete.`}
      />
    </div>
  );
}
