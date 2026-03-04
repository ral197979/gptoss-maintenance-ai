import { useState, useEffect } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Plus, Edit, Trash2, Eye, Download, Wrench, Clock,
  AlertTriangle, CheckCircle, ChevronUp, ChevronDown,
  Search, X, User,
  Sliders, RefreshCw, Upload, FileText
} from 'lucide-react';
import { workOrdersApi, buildingsApi, assetsApi, reportsApi, downloadBlob } from '../../api/client';
import CsvImportModal from '../../components/shared/CsvImportModal.jsx';
import {
  Badge, Modal, ConfirmDialog, FormField, Pagination, StatCard
} from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';
import { useAuthStore } from '../../context/authStore';

// ── Constants ─────────────────────────────────────────────────
const TYPES      = ['corrective','preventive','inspection','emergency','project'];
const PRIORITIES = ['low','medium','high','emergency'];
const STATUSES   = ['open','assigned','in-progress','on-hold','completed','closed'];

const priorityColor = p => ({ emergency:'danger', high:'warning', medium:'info', low:'default' })[p] || 'default';
const statusColor   = s => ({
  completed:'success', closed:'success', 'in-progress':'primary',
  assigned:'info', open:'default', 'on-hold':'warning'
})[s] || 'default';

const STATUS_TRANSITIONS = {
  open:         ['assigned','in-progress','on-hold','closed'],
  assigned:     ['in-progress','on-hold','open'],
  'in-progress':['completed','on-hold','assigned'],
  'on-hold':    ['in-progress','open','closed'],
  completed:    ['closed'],
  closed:       [],
};

const EMPTY = {
  title:'', description:'', type:'corrective', priority:'medium',
  asset_id:'', building_id:'', location:'', assigned_to_id:'',
  due_date:'', estimated_hours:'', notes:''
};

const SortIcon = ({ field, sort, dir }) =>
  sort === field
    ? dir === 'asc' ? <ChevronUp className="w-3 h-3 ml-0.5"/> : <ChevronDown className="w-3 h-3 ml-0.5"/>
    : <ChevronUp className="w-3 h-3 ml-0.5 opacity-20"/>;

// ── WO Checklist ──────────────────────────────────────────────

const DEFAULT_STEPS = [
  'Review work order details and safety requirements',
  'Gather required tools and parts',
  'Isolate / lock out equipment if required',
  'Perform work as described',
  'Test operation after work completion',
  'Clean up work area',
  'Update actual hours and parts used',
];

const WOChecklist = ({ wo }) => {
  const storageKey = `fhp_wo_checklist_${wo.id}`;
  const [items, setItems] = useState(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(storageKey) || 'null');
      return saved || DEFAULT_STEPS.map((label, i) => ({ id: i + 1, label, done: false }));
    } catch { return DEFAULT_STEPS.map((label, i) => ({ id: i + 1, label, done: false })); }
  });
  const [newItem, setNewItem] = useState('');

  const save = (next) => {
    setItems(next);
    try { localStorage.setItem(storageKey, JSON.stringify(next)); } catch { /* intentionally empty */ }
  };
  const toggle = (id) => save(items.map(i => i.id === id ? { ...i, done: !i.done } : i));
  const addItem = () => {
    if (!newItem.trim()) return;
    save([...items, { id: Date.now(), label: newItem.trim(), done: false }]);
    setNewItem('');
  };
  const removeItem = (id) => save(items.filter(i => i.id !== id));

  const doneCount = items.filter(i => i.done).length;
  const pct = items.length ? Math.round((doneCount / items.length) * 100) : 0;

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <span className="text-sm font-medium text-gray-700 dark:text-slate-300">{doneCount}/{items.length} steps complete</span>
        <span className={`text-xs font-bold px-2 py-0.5 rounded-full ${pct === 100 ? 'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/30 dark:text-emerald-400' : 'bg-blue-100 text-blue-700 dark:bg-blue-900/30 dark:text-blue-400'}`}>{pct}%</span>
      </div>
      <div className="h-1.5 bg-gray-200 dark:bg-slate-700 rounded-full overflow-hidden">
        <div className="h-full bg-emerald-500 rounded-full transition-all duration-300" style={{ width: `${pct}%` }} />
      </div>
      <ul className="space-y-2 pt-1">
        {items.map(item => (
          <li key={item.id} className="flex items-center gap-3 group">
            <input type="checkbox" checked={item.done} onChange={() => toggle(item.id)}
              className="w-4 h-4 rounded border-gray-300 text-emerald-600 flex-shrink-0 cursor-pointer" />
            <span className={`flex-1 text-sm ${item.done ? 'line-through text-gray-400 dark:text-slate-500' : 'text-gray-800 dark:text-slate-200'}`}>
              {item.label}
            </span>
            <button onClick={() => removeItem(item.id)} aria-label={`Remove step: ${item.label}`}
              className="opacity-0 group-hover:opacity-100 p-0.5 text-gray-300 hover:text-red-500 transition-all">
              <X className="w-3.5 h-3.5" />
            </button>
          </li>
        ))}
      </ul>
      <div className="flex gap-2 pt-2 border-t border-gray-100 dark:border-slate-700">
        <input value={newItem} onChange={e => setNewItem(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && addItem()}
          placeholder="Add a checklist step…"
          aria-label="New checklist step"
          className="flex-1 px-3 py-1.5 text-sm border border-gray-200 dark:border-slate-600 rounded-lg bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500" />
        <button onClick={addItem} disabled={!newItem.trim()}
          className="px-3 py-1.5 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50">
          Add
        </button>
      </div>
    </div>
  );
};

// ── WO Detail tabs ────────────────────────────────────────────
const WODetail = ({ wo, onEdit, onDelete, onStatusChange, statusM }) => {
  const [tab, setTab] = useState('details');

  const totalCost = Number(wo.labor_cost||0) + Number(wo.parts_cost||0);
  const isOverdue = !['completed','closed'].includes(wo.status) && wo.due_date && new Date(wo.due_date) < new Date();
  const nextStatuses = STATUS_TRANSITIONS[wo.status] || [];

  return (
    <div className="space-y-4">
      {/* Status strip */}
      <div className="flex flex-wrap gap-2 items-center">
        <Badge variant={statusColor(wo.status)}>{wo.status.replace('-',' ')}</Badge>
        <Badge variant={priorityColor(wo.priority)}>{wo.priority} priority</Badge>
        <Badge variant="default">{wo.type}</Badge>
        {isOverdue && <Badge variant="danger">OVERDUE</Badge>}
      </div>

      {/* Cost cards */}
      <div className="grid grid-cols-3 gap-3">
        {[
          ['Labor Cost',   wo.labor_cost  ? `$${Number(wo.labor_cost).toLocaleString()}`  : '—'],
          ['Parts Cost',   wo.parts_cost  ? `$${Number(wo.parts_cost).toLocaleString()}`  : '—'],
          ['Total Cost',   totalCost > 0  ? `$${totalCost.toLocaleString()}`              : '—'],
        ].map(([k,v]) => (
          <div key={k} className="bg-gray-50 dark:bg-slate-700 rounded-lg p-3 text-center">
            <p className="text-xs text-gray-500 dark:text-slate-400">{k}</p>
            <p className="text-lg font-bold text-gray-900 dark:text-white mt-0.5">{v}</p>
          </div>
        ))}
      </div>

      {/* Tabs */}
      <div className="flex border-b border-gray-200 dark:border-slate-700">
        {['details','timeline','checklist'].map(t => (
          <button key={t} onClick={() => setTab(t)}
            className={`px-4 py-2.5 text-sm font-medium border-b-2 capitalize transition-colors ${
              tab === t
                ? 'border-blue-500 text-blue-600 dark:text-blue-400'
                : 'border-transparent text-gray-500 hover:text-gray-700 dark:hover:text-slate-300'
            }`}>{t}</button>
        ))}
      </div>

      {tab === 'details' && (
        <div className="grid grid-cols-2 gap-x-8 text-sm">
          {[
            ['WO Number',   wo.wo_number],
            ['Asset',       wo.asset_tag  || '—'],
            ['Building',    wo.building_name || '—'],
            ['Location',    wo.location   || '—'],
            ['Assigned To', wo.assigned_to_name || 'Unassigned'],
            ['Due Date',    wo.due_date   || '—'],
            ['Est. Hours',  wo.estimated_hours || '—'],
            ['Actual Hours',wo.actual_hours || '—'],
            ['Created',     wo.created_at ? new Date(wo.created_at).toLocaleDateString() : '—'],
            ['Updated',     wo.updated_at ? new Date(wo.updated_at).toLocaleDateString() : '—'],
          ].map(([k,v]) => (
            <div key={k} className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
              <span className="text-gray-500">{k}</span>
              <span className="font-medium text-gray-900 dark:text-white text-right">{v}</span>
            </div>
          ))}
          {wo.description && (
            <div className="col-span-2 mt-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg text-xs">
              <h3 className="font-semibold text-gray-700 dark:text-slate-200 mb-1 text-sm">Description</h3>
              <p className="text-gray-600 dark:text-slate-300">{wo.description}</p>
            </div>
          )}
          {wo.notes && (
            <div className="col-span-2 mt-2 p-3 bg-amber-50 dark:bg-amber-900/20 border border-amber-200 dark:border-amber-800 rounded-lg text-xs">
              <h3 className="font-semibold text-amber-700 dark:text-amber-300 mb-1 text-sm">Notes</h3>
              <p className="text-amber-800 dark:text-amber-200">{wo.notes}</p>
            </div>
          )}
        </div>
      )}

      {tab === 'timeline' && (
        <div className="space-y-3 py-1">
          {[
            { label: 'Created',     time: wo.created_at, icon: Plus,         color: 'bg-blue-100 text-blue-600' },
            wo.assigned_to_name && { label: `Assigned to ${wo.assigned_to_name}`, time: wo.updated_at, icon: User, color: 'bg-violet-100 text-violet-600' },
            wo.status === 'completed' && { label: 'Completed', time: wo.completed_date, icon: CheckCircle, color: 'bg-emerald-100 text-emerald-600' },
          ].filter(Boolean).map((e, i) => {
            const Icon = e.icon;
            return (
              <div key={i} className="flex items-start gap-3">
                <div className={`w-7 h-7 rounded-full flex items-center justify-center flex-shrink-0 ${e.color}`}>
                  <Icon className="w-3.5 h-3.5" />
                </div>
                <div>
                  <p className="text-sm font-medium text-gray-800 dark:text-white">{e.label}</p>
                  <p className="text-xs text-gray-400">{e.time ? new Date(e.time).toLocaleString() : '—'}</p>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {tab === 'checklist' && (
        <WOChecklist wo={wo} />
      )}

      {/* Status transitions */}
      {nextStatuses.length > 0 && (
        <div className="border-t border-gray-200 dark:border-slate-700 pt-4">
          <p className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-2">Move to Status</p>
          <div className="flex flex-wrap gap-2">
            {nextStatuses.map(s => (
              <button key={s} onClick={() => onStatusChange(wo.id, s)} disabled={statusM.isPending}
                className="px-3 py-1.5 text-xs border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700 font-medium disabled:opacity-50 capitalize">
                → {s.replace('-',' ')}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Actions */}
      <div className="flex gap-2 border-t border-gray-200 dark:border-slate-700 pt-4">
        <button onClick={onEdit} className="px-3 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 flex items-center gap-1.5">
          <Edit className="w-4 h-4"/>Edit
        </button>
        <button onClick={onDelete} className="px-3 py-2 text-sm border border-red-300 text-red-600 rounded-lg hover:bg-red-50 flex items-center gap-1.5">
          <Trash2 className="w-4 h-4"/>Delete
        </button>
      </div>
    </div>
  );
};

// ── Main page ─────────────────────────────────────────────────
export default function WorkOrdersPage() {
  const qc    = useQueryClient();
  const toast = useToast();
  const { user } = useAuthStore();

  const [page,   setPage]   = useState(1);
  const [search, setSearch] = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [status,   setStatus]   = useState('');
  const [priority, setPriority] = useState('');
  const [type,     setType]     = useState('');
  const [building, setBuilding] = useState('');
  const [sort,     setSort]     = useState('created_at');
  const [dir,      setDir]      = useState('desc');
  const [myWOs,    setMyWOs]    = useState(false);

  const [selected,   setSelected]   = useState(null);
  const [showCreate, setShowCreate] = useState(false);
  const [editItem,   setEditItem]   = useState(null);
  const [deleteItem, setDeleteItem] = useState(null);
  const [showImport, setShowImport] = useState(false);
  const [pdfLoading, setPdfLoading] = useState(null);
  const [bulkSelected, setBulkSelected] = useState(new Set());
  const [bulkStatusPicker, setBulkStatusPicker] = useState(false);
  const [bulkDeleteConfirm, setBulkDeleteConfirm] = useState(false);
  const [bulkPending, setBulkPending] = useState(false);
  const [form, setForm] = useState(EMPTY);

  // Debounce
  useEffect(() => {
    const t = setTimeout(() => setDebouncedSearch(search), 350);
    return () => clearTimeout(t);
  }, [search]);
  useEffect(() => setPage(1), [debouncedSearch, status, priority, type, building, myWOs]);

  const { data, isLoading } = useQuery({
    queryKey: ['workorders', { page, search: debouncedSearch, status, priority, type, building, sort, dir, myWOs }],
    queryFn: () => workOrdersApi.list({
      page, limit: 25, search: debouncedSearch,
      status, priority, type, building,
      sort, dir,
      ...(myWOs ? { assigned_to: user?.id } : {}),
    }).then(r => r.data),
    keepPreviousData: true,
  });
  const { data: buildings = [] } = useQuery({
    queryKey: ['buildings'],
    queryFn: () => buildingsApi.list().then(r => r.data),
  });
  const { data: assetsData } = useQuery({
    queryKey: ['assets-list'],
    queryFn: () => assetsApi.list({ page: 1, limit: 200 }).then(r => r.data),
  });
  const assets = assetsData?.data || [];

  // Mutations
  const createM = useMutation({
    mutationFn: workOrdersApi.create,
    onSuccess: r => {
      qc.invalidateQueries(['workorders']);
      toast(`${r.data.wo_number} created`, 'success');
      setShowCreate(false); setForm(EMPTY);
    },
    onError: e => toast(e.response?.data?.error || 'Failed to create', 'error'),
  });
  const editM = useMutation({
    mutationFn: ({ id, data }) => workOrdersApi.update(id, data),
    onSuccess: () => { qc.invalidateQueries(['workorders']); toast('Updated', 'success'); setEditItem(null); },
    onError: e => toast(e.response?.data?.error || 'Failed to update', 'error'),
  });
  const deleteM = useMutation({
    mutationFn: workOrdersApi.delete,
    onSuccess: () => {
      qc.invalidateQueries(['workorders']);
      toast('Deleted', 'info');
      setDeleteItem(null); setSelected(null);
    },
    onError: () => toast('Failed to delete', 'error'),
  });
  const statusM = useMutation({
    mutationFn: ({ id, status }) => workOrdersApi.update(id, { status }),
    onSuccess: (_, vars) => {
      qc.invalidateQueries(['workorders']);
      toast(`→ ${vars.status.replace('-',' ')}`, 'success');
      setSelected(null);
    },
    onError: e => toast(e.response?.data?.error || 'Failed to update status', 'error'),
  });

  const openEdit = wo => {
    setForm({ ...EMPTY, ...wo, asset_id: wo.asset_id || '', building_id: wo.building_id || '' });
    setEditItem(wo);
  };
  const handleSave = () => {
    if (!form.title.trim()) return toast('Title is required', 'error');
    if (editItem) editM.mutate({ id: editItem.id, data: form });
    else          createM.mutate(form);
  };

  const handleSort = field => {
    if (sort === field) setDir(d => d === 'asc' ? 'desc' : 'asc');
    else { setSort(field); setDir('asc'); }
    setPage(1);
  };

  const toggleBulk = id => setBulkSelected(s => {
    const next = new Set(s); next.has(id) ? next.delete(id) : next.add(id); return next;
  });
  const toggleAll = () => {
    if (bulkSelected.size === wos.length) setBulkSelected(new Set());
    else setBulkSelected(new Set(wos.map(w => w.id)));
  };

  const exportCSV = () => {
    const rows = wos.filter(w => bulkSelected.size === 0 || bulkSelected.has(w.id));
    if (!rows.length) return;
    const keys = ['wo_number','title','type','priority','status','asset_tag','building_name','assigned_to_name','due_date','labor_cost','parts_cost'];
    const csv  = [keys.join(','), ...rows.map(r => keys.map(k => JSON.stringify(r[k] ?? '')).join(','))].join('\n');
    const url  = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
    Object.assign(document.createElement('a'), { href: url, download: 'work-orders.csv' }).click();
    URL.revokeObjectURL(url);
    toast(`Exported ${rows.length} work orders`, 'success');
  };
  // ── Bulk operations ─────────────────────────────────────────
  const runBulkStatus = async (newStatus) => {
    setBulkStatusPicker(false);
    setBulkPending(true);
    const ids = [...bulkSelected];
    const results = await Promise.allSettled(
      ids.map(id => workOrdersApi.update(id, { status: newStatus }))
    );
    const ok  = results.filter(r => r.status === 'fulfilled').length;
    const bad = results.filter(r => r.status === 'rejected').length;
    qc.invalidateQueries({ queryKey: ['workorders'] });
    setBulkSelected(new Set());
    setBulkPending(false);
    if (bad === 0) toast(`${ok} work order${ok !== 1 ? 's' : ''} set to "${newStatus}"`, 'success');
    else toast(`${ok} updated, ${bad} failed`, 'warning');
  };

  const runBulkDelete = async () => {
    setBulkDeleteConfirm(false);
    setBulkPending(true);
    const ids = [...bulkSelected];
    const results = await Promise.allSettled(ids.map(id => workOrdersApi.delete(id)));
    const ok  = results.filter(r => r.status === 'fulfilled').length;
    const bad = results.filter(r => r.status === 'rejected').length;
    qc.invalidateQueries({ queryKey: ['workorders'] });
    setBulkSelected(new Set());
    setBulkPending(false);
    if (bad === 0) toast(`${ok} work order${ok !== 1 ? 's' : ''} deleted`, 'info');
    else toast(`${ok} deleted, ${bad} failed`, 'warning');
  };


  const downloadWOPdf = async (wo) => {
    setPdfLoading(wo.id);
    try {
      const res = await reportsApi.workOrder(wo.id);
      downloadBlob(new Blob([res.data], { type: 'application/pdf' }), `${wo.wo_number}.pdf`);
    } catch { /* toast handled globally */ }
    finally { setPdfLoading(null); }
  };

  const clearFilters = () => {
    setSearch(''); setStatus(''); setPriority(''); setType(''); setBuilding(''); setMyWOs(false);
  };
  const hasFilters = search || status || priority || type || building || myWOs;

  const wos   = data?.data  || [];
  const total = data?.total || 0;

  // Mini KPIs from visible page
  const openCount     = wos.filter(w => w.status === 'open').length;
  const inProgCount   = wos.filter(w => w.status === 'in-progress').length;
  const overdueCount  = wos.filter(w => !['completed','closed'].includes(w.status) && w.due_date && new Date(w.due_date) < new Date()).length;
  const completedCount= wos.filter(w => ['completed','closed'].includes(w.status)).length;

  return (
    <div className="space-y-5">

      {/* Header */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-white">Work Orders</h1>
          <p className="text-sm text-gray-500 dark:text-slate-400">{total.toLocaleString()} total work orders</p>
        </div>
        <div className="flex gap-2">
          <button onClick={exportCSV}
            className="px-3 py-2 text-sm bg-white dark:bg-slate-700 border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 flex items-center gap-1.5 text-gray-700 dark:text-slate-300">
            <Download className="w-4 h-4"/>
            {bulkSelected.size > 0 ? `Export (${bulkSelected.size})` : 'Export'}
          </button>
          <button onClick={() => setShowImport(true)}
            className="flex items-center gap-2 px-3 py-2 text-sm border border-gray-300 dark:border-slate-600 text-gray-700 dark:text-slate-300 rounded-xl hover:bg-gray-50 dark:hover:bg-slate-700 transition-colors">
            <Upload className="w-4 h-4"/>Import CSV
          </button>
          <button onClick={() => { setForm(EMPTY); setShowCreate(true); }}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 flex items-center gap-1.5">
            <Plus className="w-4 h-4"/>New Work Order
          </button>
        </div>
      </div>

      {/* Mini KPIs */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatCard label="Open"       value={openCount}     icon={AlertTriangle} color="amber"   loading={isLoading}/>
        <StatCard label="In Progress" value={inProgCount}  icon={Wrench}        color="blue"    loading={isLoading}/>
        <StatCard label="Overdue"    value={overdueCount}  icon={Clock}         color={overdueCount > 0 ? 'red' : 'emerald'} loading={isLoading}/>
        <StatCard label="Completed"  value={completedCount} icon={CheckCircle}  color="emerald" loading={isLoading}/>
      </div>

      {/* Filters */}
      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 p-3">
        <div className="flex flex-wrap gap-2 items-center">
          <div className="relative">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-gray-400"/>
            <input value={search} onChange={e => setSearch(e.target.value)}
              placeholder="Search WO# or title…"
              className="pl-9 pr-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500 w-48"/>
            {search && <button onClick={() => setSearch('')} aria-label="Clear search" className="absolute right-2 top-1/2 -translate-y-1/2"><X className="w-3.5 h-3.5 text-gray-400"/></button>}
          </div>

          {[
            ['All Statuses',   STATUSES,   status,   setStatus,   s => s.replace('-',' ')],
            ['All Priorities', PRIORITIES, priority, setPriority, p => p],
            ['All Types',      TYPES,      type,     setType,     t => t],
          ].map(([ph, opts, val, setter, fmt], i) => (
            <select key={i} value={val} onChange={e => setter(e.target.value)} aria-label={ph}
              className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
              <option value="">{ph}</option>
              {opts.map(o => <option key={o} value={o}>{fmt(o)}</option>)}
            </select>
          ))}

          <select value={building} onChange={e => setBuilding(e.target.value)} aria-label="Filter by building"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Buildings</option>
            {buildings.map(b => <option key={b.id} value={b.id}>{b.name}</option>)}
          </select>

          <label className="flex items-center gap-1.5 text-sm cursor-pointer text-gray-600 dark:text-slate-400 select-none">
            <input type="checkbox" checked={myWOs} onChange={e => setMyWOs(e.target.checked)} className="rounded border-gray-300"/>
            My WOs
          </label>

          {hasFilters && (
            <button onClick={clearFilters} className="px-2.5 py-1.5 text-xs text-gray-500 hover:text-red-500 flex items-center gap-1 border border-gray-200 dark:border-slate-600 rounded-lg">
              <X className="w-3.5 h-3.5"/>Clear
            </button>
          )}
          <span className="text-sm text-gray-500 ml-auto">{total.toLocaleString()} results</span>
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
                  onKeyDown={e => e.key === 'Escape' && setBulkStatusPicker(false)}
                  aria-haspopup="listbox"
                  aria-expanded={bulkStatusPicker}
                  disabled={bulkPending}
                  className="text-xs px-2.5 py-1.5 bg-blue-50 dark:bg-blue-900/20 text-blue-700 dark:text-blue-300 hover:bg-blue-100 dark:hover:bg-blue-900/40 rounded-lg border border-blue-200 dark:border-blue-800 flex items-center gap-1.5 disabled:opacity-50">
                  <Sliders className="w-3 h-3"/>Set Status
                </button>
                {bulkStatusPicker && (
                  <div
                    role="listbox"
                    aria-label="Set status for selected work orders"
                    onKeyDown={e => e.key === 'Escape' && setBulkStatusPicker(false)}
                    className="absolute top-full left-0 mt-1 z-20 bg-white dark:bg-slate-800 border border-gray-200 dark:border-slate-700 rounded-xl shadow-xl overflow-hidden min-w-[160px]">
                    {['open','in-progress','on-hold','completed','cancelled'].map(s => (
                      <button key={s} onClick={() => runBulkStatus(s)}
                        role="option"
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
      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 overflow-hidden">
        <div className="overflow-x-auto" role="region" aria-live="polite" aria-label="Table results">
          <table className="w-full">
            <thead className="bg-gray-50 dark:bg-slate-700 border-b border-gray-200 dark:border-slate-700">
              <tr>
                <th className="w-10 px-3 py-3">
                  <input type="checkbox"
                    checked={bulkSelected.size === wos.length && wos.length > 0}
                    onChange={toggleAll} className="rounded border-gray-300"/>
                </th>
                {[
                  ['wo_number',  'WO #'],
                  ['title',      'Title'],
                  ['type',       'Type'],
                  ['priority',   'Priority'],
                  ['status',     'Status'],
                  ['asset_tag',  'Asset'],
                  ['building',   'Building'],
                  ['assigned',   'Assigned'],
                  ['due_date',   'Due'],
                ].map(([field, label]) => (
                  <th key={field} scope="col"
                    onClick={() => handleSort(field)}
                    aria-sort={sort === field ? (dir === 'asc' ? 'ascending' : 'descending') : 'none'}
                    className="px-4 py-3 text-left text-xs font-semibold text-gray-500 dark:text-slate-400 uppercase tracking-wider cursor-pointer hover:text-gray-700 dark:hover:text-slate-200 select-none whitespace-nowrap">
                    <span className="flex items-center gap-0.5">
                      {label}<SortIcon field={field} sort={sort} dir={dir}/>
                    </span>
                  </th>
                ))}
                <th scope="col" className="px-4 py-3 text-left text-xs font-semibold text-gray-500 dark:text-slate-400 uppercase tracking-wider">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-100 dark:divide-slate-700">
              {isLoading ? (
                Array.from({ length: 8 }, (_, i) => (
                  <tr key={i}>{Array.from({ length: 11 }, (_, j) => (
                    <td key={j} className="px-4 py-3"><div className="h-4 bg-gray-200 dark:bg-slate-700 rounded animate-pulse"/></td>
                  ))}</tr>
                ))
              ) : wos.length === 0 ? (
                <tr><td colSpan={11} className="py-16 text-center">
                  <Wrench className="w-10 h-10 text-gray-300 mx-auto mb-3"/>
                  <p className="text-gray-500 font-medium">No work orders found</p>
                  <p className="text-xs text-gray-400 mt-1">{hasFilters ? 'Try adjusting your filters' : 'Create your first work order to get started'}</p>
                  {!hasFilters && <button onClick={()=>{setForm({...EMPTY});setShowCreate(true);}} className="mt-3 px-4 py-1.5 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700">Create First Work Order</button>}
                </td></tr>
              ) : wos.map(wo => {
                const isOverdue = !['completed','closed'].includes(wo.status) && wo.due_date && new Date(wo.due_date) < new Date();
                return (
                  <tr key={wo.id}
                    className={`hover:bg-gray-50 dark:hover:bg-slate-700/40 transition-colors ${bulkSelected.has(wo.id) ? 'bg-blue-50 dark:bg-blue-900/20' : ''}`}>
                    <td className="px-3 py-3" onClick={e => e.stopPropagation()}>
                      <input type="checkbox" checked={bulkSelected.has(wo.id)}
                        onChange={() => toggleBulk(wo.id)} className="rounded border-gray-300"/>
                    </td>
                    <td className="px-4 py-3 cursor-pointer" role="button" tabIndex={0} aria-label={`View work order ${wo.wo_number}`}
                      onClick={() => setSelected(wo)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();setSelected(wo);}}}>
                      <span className="font-mono text-xs font-bold text-blue-600 dark:text-blue-400">{wo.wo_number}</span>
                    </td>
                    <td className="px-4 py-3 cursor-pointer max-w-[180px]" onClick={() => setSelected(wo)}>
                      <p className="text-sm font-medium text-gray-900 dark:text-white truncate">{wo.title}</p>
                    </td>
                    <td className="px-4 py-3"><Badge variant="default" size="sm">{wo.type}</Badge></td>
                    <td className="px-4 py-3"><Badge variant={priorityColor(wo.priority)} size="sm">{wo.priority}</Badge></td>
                    <td className="px-4 py-3"><Badge variant={statusColor(wo.status)} size="sm">{wo.status.replace('-',' ')}</Badge></td>
                    <td className="px-4 py-3 text-xs text-gray-500 dark:text-slate-400">{wo.asset_tag || '—'}</td>
                    <td className="px-4 py-3 text-xs text-gray-500 dark:text-slate-400 max-w-[100px] truncate">{wo.building_name || '—'}</td>
                    <td className="px-4 py-3 text-xs">
                      {wo.assigned_to_name
                        ? <span className="text-gray-700 dark:text-slate-300">{wo.assigned_to_name}</span>
                        : <span className="text-amber-500 font-medium">Unassigned</span>}
                    </td>
                    <td className={`px-4 py-3 text-xs font-medium whitespace-nowrap ${isOverdue ? 'text-red-600' : 'text-gray-500 dark:text-slate-400'}`}>
                      {wo.due_date || '—'}{isOverdue && <span className="text-red-600 ml-1 font-semibold" title="Overdue">Overdue</span>}
                    </td>
                    <td className="px-4 py-3" onClick={e => e.stopPropagation()}>
                      <div className="flex gap-1">
                        <button onClick={() => setSelected(wo)} className="p-1.5 hover:bg-blue-50 dark:hover:bg-blue-900/30 rounded text-blue-500" aria-label="View work order" title="View"><Eye className="w-3.5 h-3.5"/></button>
                        <button onClick={() => openEdit(wo)} className="p-1.5 hover:bg-gray-100 dark:hover:bg-slate-600 rounded text-gray-500" aria-label="Edit work order" title="Edit"><Edit className="w-3.5 h-3.5"/></button>
                        <button onClick={() => setDeleteItem(wo)} className="p-1.5 hover:bg-red-50 dark:hover:bg-red-900/30 rounded text-red-500" aria-label="Delete work order" title="Delete"><Trash2 className="w-3.5 h-3.5"/></button>
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <Pagination total={total} page={page} perPage={25} onPageChange={setPage}/>
      </div>

      {/* Detail modal */}
      <Modal isOpen={!!selected} onClose={() => setSelected(null)}
        title={selected ? `${selected.wo_number} — ${selected.title}` : ''} size="xl"
        headerAction={selected && (
          <button onClick={() => downloadWOPdf(selected)} disabled={pdfLoading===selected?.id}
            className="flex items-center gap-1.5 px-3 py-1.5 text-xs border border-gray-300 dark:border-slate-600 text-gray-700 dark:text-slate-300 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700 disabled:opacity-50">
            {pdfLoading===selected?.id ? <RefreshCw className="w-3 h-3 animate-spin"/> : <FileText className="w-3 h-3"/>}
            Export PDF
          </button>
        )}>
        {selected && (
          <WODetail
            wo={selected}
            onEdit={() => { openEdit(selected); setSelected(null); }}
            onDelete={() => { setDeleteItem(selected); setSelected(null); }}
            onStatusChange={(id, status) => statusM.mutate({ id, status })}
            statusM={statusM}
          />
        )}
      </Modal>

      {/* Create / Edit */}
      <Modal isOpen={showCreate || !!editItem} onClose={() => { setShowCreate(false); setEditItem(null); setForm({...EMPTY}); }}
        title={editItem ? `Edit ${editItem.wo_number}` : 'New Work Order'} size="xl">
        <div className="grid grid-cols-2 gap-4">
          <div className="col-span-2">
            <FormField label="Title" value={form.title} onChange={v => setForm(p => ({ ...p, title: v }))} required name="wt" placeholder="Brief description of work to be done"/>
          </div>
          <FormField label="Type"     value={form.type}     onChange={v => setForm(p => ({ ...p, type: v }))}     type="select" options={TYPES} name="wtype"/>
          <FormField label="Priority" value={form.priority} onChange={v => setForm(p => ({ ...p, priority: v }))} type="select" options={PRIORITIES} name="wpri"/>
          <FormField label="Asset"    value={form.asset_id} onChange={v => setForm(p => ({ ...p, asset_id: v }))}
            type="select" options={[{value:'',label:'— None —'}, ...assets.map(a => ({value:a.id,label:`${a.asset_tag} — ${a.name}`}))]} name="wasset"/>
          <FormField label="Building" value={form.building_id} onChange={v => setForm(p => ({ ...p, building_id: v }))}
            type="select" options={buildings.map(b => ({value:b.id,label:b.name}))} name="wbldg"/>
          <FormField label="Location"     value={form.location}         onChange={v => setForm(p => ({ ...p, location: v }))}         placeholder="Floor 3, Room 301" name="wloc"/>
          <FormField label="Due Date"     value={form.due_date}         onChange={v => setForm(p => ({ ...p, due_date: v }))}         type="date" name="wdue"/>
          <FormField label="Est. Hours"   value={form.estimated_hours}  onChange={v => setForm(p => ({ ...p, estimated_hours: v }))}  type="number" placeholder="2.5" name="whrs"/>
          {editItem && (
            <>
              <FormField label="Actual Hours" value={form.actual_hours||''} onChange={v => setForm(p => ({ ...p, actual_hours: v }))} type="number" name="wahrs"/>
              <FormField label="Status" value={form.status||'open'} onChange={v => setForm(p => ({ ...p, status: v }))} type="select" options={STATUSES.map(s=>({value:s,label:s.replace('-',' ')}))} name="wstatus"/>
              <FormField label="Labor Cost ($)"  value={form.labor_cost||''} onChange={v => setForm(p => ({ ...p, labor_cost: v }))} type="number" name="wlcost"/>
              <FormField label="Parts Cost ($)"  value={form.parts_cost||''} onChange={v => setForm(p => ({ ...p, parts_cost: v }))} type="number" name="wpcost"/>
            </>
          )}
          <div className="col-span-2">
            <FormField label="Description" value={form.description} onChange={v => setForm(p => ({ ...p, description: v }))} type="textarea" name="wdesc" placeholder="Detailed description of work required"/>
          </div>
          <div className="col-span-2">
            <FormField label="Notes" value={form.notes} onChange={v => setForm(p => ({ ...p, notes: v }))} type="textarea" name="wnotes" placeholder="Internal notes, safety warnings, etc."/>
          </div>
        </div>
        <div className="flex justify-end gap-3 pt-5 mt-2 border-t border-gray-200 dark:border-slate-700">
          <button onClick={() => { setShowCreate(false); setEditItem(null); }}
            className="px-4 py-2 text-sm border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700">
            Cancel
          </button>
          <button onClick={handleSave} disabled={!form.title || createM.isPending || editM.isPending}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50">
            {editItem ? 'Save Changes' : 'Create Work Order'}
          </button>
        </div>
      </Modal>

      <CsvImportModal
        isOpen={showImport}
        onClose={() => setShowImport(false)}
        type="workorders"
        onSuccess={() => { qc.invalidateQueries({ queryKey: ['workorders'] }); }}
      />
      <ConfirmDialog
        isOpen={bulkDeleteConfirm} onClose={() => setBulkDeleteConfirm(false)}
        onConfirm={runBulkDelete}
        title={`Delete ${bulkSelected.size} Work Order${bulkSelected.size !== 1 ? 's' : ''}?`}
        message={`Permanently delete ${bulkSelected.size} selected work order${bulkSelected.size !== 1 ? 's' : ''}? This cannot be undone.`}
      />
      <ConfirmDialog
        isOpen={!!deleteItem} onClose={() => setDeleteItem(null)}
        onConfirm={() => deleteM.mutate(deleteItem?.id)}
        title="Delete Work Order"
        message={`Delete ${deleteItem?.wo_number}? This cannot be undone.`}
      />
    </div>
  );
}
