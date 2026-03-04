import { useState, useEffect } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Plus, Edit, Trash2, Eye, Download, Package, AlertTriangle,
  CheckCircle, TrendingDown, Search, X, ChevronUp, ChevronDown,
} from 'lucide-react';
import { inventoryApi, buildingsApi } from '../../api/client';
import {
  Badge, Modal, ConfirmDialog, FormField,
  Pagination, StatCard, ProgressBar
} from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';

const CATS = ['Filters','Belts','Motors','Bearings','Gaskets','Valves','Sensors',
  'Electrical','Plumbing','HVAC','Safety','Janitorial','Lubricants','Hardware','Other'];
const UOMS = ['Each','Box','Case','Gallon','Pound','Foot','Roll','Pack','Set','Pair'];
const EMPTY = {
  part_number:'', name:'', description:'', category:'', manufacturer:'',
  quantity:'0', min_quantity:'10', max_quantity:'100', unit_cost:'',
  location:'', building_id:'', uom:'Each', reorder_point:'15',
  lead_time_days:'7', supplier:'', notes:''
};

const SortIcon = ({ field, sort, dir }) =>
  sort === field
    ? dir === 'asc' ? <ChevronUp className="w-3 h-3 ml-0.5"/> : <ChevronDown className="w-3 h-3 ml-0.5"/>
    : <ChevronUp className="w-3 h-3 ml-0.5 opacity-20"/>;

const stockStatus = (qty, reorder, max) => {
  if (qty === 0)            return { label:'Out of Stock', color:'danger',  bar:'red' };
  if (qty <= reorder)       return { label:'Low Stock',    color:'warning', bar:'amber' };
  if (qty >= max * 0.9)     return { label:'Overstocked',  color:'info',   bar:'blue' };
  return                           { label:'In Stock',     color:'success', bar:'emerald' };
};

// ── Detail Tabs ────────────────────────────────────────────────
const ItemDetail = ({ item, onEdit, onDelete }) => {
  const [tab, setTab] = useState('info');
  const pct = item.max_quantity > 0
    ? Math.min(Math.round((item.quantity / item.max_quantity) * 100), 100)
    : 0;
  const ss = stockStatus(item.quantity, item.reorder_point, item.max_quantity);

  return (
    <div className="space-y-4">
      {/* Stock level visual */}
      <div className="bg-gray-50 dark:bg-slate-700 rounded-xl p-4">
        <div className="flex items-end justify-between mb-2">
          <div>
            <p className="text-xs text-gray-500 dark:text-slate-400">Current Stock</p>
            <p className={`text-3xl font-bold ${item.quantity===0?'text-red-600':item.quantity<=item.reorder_point?'text-amber-600':'text-gray-900 dark:text-white'}`}>
              {item.quantity} <span className="text-sm font-normal text-gray-400">{item.uom}</span>
            </p>
          </div>
          <Badge variant={ss.color}>{ss.label}</Badge>
        </div>
        <ProgressBar value={pct} color={ss.bar} size="sm" showLabel={false}/>
        <div className="flex justify-between text-xs text-gray-400 mt-1.5">
          <span>Min: {item.min_quantity}</span>
          <span>Reorder: {item.reorder_point}</span>
          <span>Max: {item.max_quantity}</span>
        </div>
      </div>

      {/* Value cards */}
      <div className="grid grid-cols-3 gap-3">
        {[
          ['Unit Cost',    item.unit_cost ? `$${Number(item.unit_cost).toFixed(2)}` : '—'],
          ['Total Value',  item.unit_cost ? `$${(item.quantity * Number(item.unit_cost)).toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2})}` : '—'],
          ['Lead Time',    item.lead_time_days ? `${item.lead_time_days}d` : '—'],
        ].map(([k,v]) => (
          <div key={k} className="bg-gray-50 dark:bg-slate-700 rounded-lg p-3 text-center">
            <p className="text-xs text-gray-500 dark:text-slate-400">{k}</p>
            <p className="text-lg font-bold text-gray-900 dark:text-white mt-0.5">{v}</p>
          </div>
        ))}
      </div>

      {/* Tabs */}
      <div className="flex border-b border-gray-200 dark:border-slate-700">
        {['info','purchasing','usage'].map(t => (
          <button key={t} onClick={() => setTab(t)}
            className={`px-4 py-2.5 text-sm font-medium capitalize border-b-2 transition-colors ${
              tab===t ? 'border-blue-500 text-blue-600 dark:text-blue-400'
                      : 'border-transparent text-gray-500 hover:text-gray-700 dark:hover:text-slate-300'
            }`}>{t}</button>
        ))}
      </div>

      {tab === 'info' && (
        <div className="grid grid-cols-2 gap-x-8 text-sm">
          {[
            ['Part Number',  item.part_number],
            ['Category',     item.category],
            ['Manufacturer', item.manufacturer],
            ['UOM',          item.uom],
            ['Building',     item.building_name],
            ['Location',     item.location],
          ].map(([k,v]) => (
            <div key={k} className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
              <span className="text-gray-500">{k}</span>
              <span className="font-medium text-gray-900 dark:text-white">{v||'—'}</span>
            </div>
          ))}
          {item.description && (
            <div className="col-span-2 mt-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg text-xs">
              <h3 className="font-semibold text-gray-700 dark:text-slate-200 mb-1 text-sm">Description</h3>
              <p className="text-gray-600 dark:text-slate-300">{item.description}</p>
            </div>
          )}
          {item.notes && (
            <div className="col-span-2 mt-2 p-3 bg-amber-50 dark:bg-amber-900/20 border border-amber-200 dark:border-amber-800 rounded-lg text-xs">
              <p className="text-amber-800 dark:text-amber-200">{item.notes}</p>
            </div>
          )}
        </div>
      )}

      {tab === 'purchasing' && (
        <div className="grid grid-cols-2 gap-x-8 text-sm">
          {[
            ['Supplier',       item.supplier],
            ['Lead Time',      item.lead_time_days ? `${item.lead_time_days} days` : '—'],
            ['Reorder Point',  `${item.reorder_point} ${item.uom}`],
            ['Min Quantity',   `${item.min_quantity} ${item.uom}`],
            ['Max Quantity',   `${item.max_quantity} ${item.uom}`],
            ['Last PO Date',   item.last_po_date || '—'],
          ].map(([k,v]) => (
            <div key={k} className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
              <span className="text-gray-500">{k}</span>
              <span className="font-medium text-gray-900 dark:text-white">{v||'—'}</span>
            </div>
          ))}
          {item.quantity <= item.reorder_point && (
            <div className="col-span-2 mt-3 p-3 bg-amber-50 dark:bg-amber-900/20 border border-amber-200 dark:border-amber-800 rounded-lg flex items-center gap-3">
              <AlertTriangle className="w-5 h-5 text-amber-600 flex-shrink-0"/>
              <div>
                <p className="text-sm font-semibold text-amber-800 dark:text-amber-200">Reorder Required</p>
                <p className="text-xs text-amber-700 dark:text-amber-300 mt-0.5">
                  Stock is at {item.quantity} {item.uom}, below reorder point of {item.reorder_point}.
                  Suggest ordering {item.max_quantity - item.quantity} {item.uom}
                  {item.supplier ? ` from ${item.supplier}` : ''}.
                </p>
              </div>
            </div>
          )}
        </div>
      )}

      {tab === 'usage' && (
        <InventoryUsageLog item={item} />
      )}

      <div className="flex gap-2 pt-3 border-t border-gray-200 dark:border-slate-700">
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

// ── Inventory Usage Log ────────────────────────────────────────
const InventoryUsageLog = ({ item }) => {
  const storageKey = `fhp_inv_usage_${item?.id}`;
  const toast = useToast();
  const [logs, setLogs] = useState(() => {
    try { return JSON.parse(localStorage.getItem(storageKey) || '[]'); } catch { return []; }
  });
  const [form, setForm] = useState({ qty: '', reason: 'work_order', reference: '', notes: '' });

  const REASONS = [
    { value: 'work_order', label: 'Work Order' },
    { value: 'maintenance', label: 'Maintenance' },
    { value: 'adjustment', label: 'Adjustment' },
    { value: 'damaged', label: 'Damaged / Waste' },
    { value: 'other', label: 'Other' },
  ];

  const saveLogs = (next) => {
    setLogs(next);
    try { localStorage.setItem(storageKey, JSON.stringify(next)); } catch { /* intentionally empty */ }
  };

  const addLog = () => {
    const qty = parseInt(form.qty);
    if (!qty || qty <= 0) return toast('Enter a valid quantity', 'error');
    saveLogs([{ id: Date.now(), qty, reason: form.reason, reference: form.reference, notes: form.notes, date: new Date().toISOString() }, ...logs]);
    setForm({ qty: '', reason: 'work_order', reference: '', notes: '' });
    toast('Usage recorded', 'success');
  };

  const totalUsed = logs.reduce((a, l) => a + l.qty, 0);

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3">
        <div className="p-3 bg-gray-50 dark:bg-slate-700 rounded-lg text-center">
          <p className="text-xs text-gray-500 dark:text-slate-400">Current Stock</p>
          <p className="text-xl font-bold text-gray-900 dark:text-white">{item?.quantity ?? '—'}</p>
        </div>
        <div className="p-3 bg-gray-50 dark:bg-slate-700 rounded-lg text-center">
          <p className="text-xs text-gray-500 dark:text-slate-400">Total Logged Usage</p>
          <p className="text-xl font-bold text-gray-900 dark:text-white">{totalUsed}</p>
        </div>
      </div>

      {/* Log usage form */}
      <div className="p-3 border border-gray-200 dark:border-slate-600 rounded-lg space-y-2">
        <p className="text-xs font-semibold text-gray-600 dark:text-slate-400 uppercase tracking-wider">Log Usage</p>
        <div className="grid grid-cols-2 gap-2">
          <input type="number" min="1" value={form.qty} onChange={e => setForm(p => ({...p, qty: e.target.value}))}
            placeholder="Qty used" aria-label="Quantity used"
            className="px-3 py-1.5 text-sm border border-gray-200 dark:border-slate-600 rounded-lg bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500" />
          <select value={form.reason} onChange={e => setForm(p => ({...p, reason: e.target.value}))}
            aria-label="Usage reason"
            className="px-3 py-1.5 text-sm border border-gray-200 dark:border-slate-600 rounded-lg bg-white dark:bg-slate-800 dark:text-white">
            {REASONS.map(r => <option key={r.value} value={r.value}>{r.label}</option>)}
          </select>
        </div>
        <input value={form.reference} onChange={e => setForm(p => ({...p, reference: e.target.value}))}
          placeholder="WO# or reference (optional)" aria-label="Work order or reference"
          className="w-full px-3 py-1.5 text-sm border border-gray-200 dark:border-slate-600 rounded-lg bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500" />
        <button onClick={addLog} disabled={!form.qty}
          className="w-full py-1.5 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50">
          Record Usage
        </button>
      </div>

      {/* Log history */}
      {logs.length === 0 ? (
        <p className="text-sm text-gray-400 text-center py-2">No usage recorded yet</p>
      ) : (
        <ul className="space-y-1.5 max-h-48 overflow-y-auto">
          {logs.map(log => (
            <li key={log.id} className="flex items-center gap-3 p-2.5 bg-gray-50 dark:bg-slate-700 rounded-lg text-sm">
              <span className="font-bold text-gray-900 dark:text-white">−{log.qty}</span>
              <span className="text-gray-500 dark:text-slate-400 capitalize">{log.reason.replace('_',' ')}</span>
              {log.reference && <span className="text-blue-600 dark:text-blue-400 text-xs font-mono">{log.reference}</span>}
              <span className="ml-auto text-xs text-gray-400">{new Date(log.date).toLocaleDateString()}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
};

// ── Main page ─────────────────────────────────────────────────
export default function InventoryPage() {
  const qc    = useQueryClient();
  const toast = useToast();

  const [page,     setPage]    = useState(1);
  const [search,   setSearch]  = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [category, setCategory]= useState('');
  const [building, setBuilding]= useState('');
  const [lowStock, setLowStock]= useState(false);
  const [sort,     setSort]    = useState('name');
  const [dir,      setDir]     = useState('asc');

  const [selected,    setSelected]    = useState(null);
  const [showCreate,  setShowCreate]  = useState(false);
  const [editItem,    setEditItem]    = useState(null);
  const [deleteItem,  setDeleteItem]  = useState(null);
  const [bulkSelected,setBulkSelected]= useState(new Set());
  const [form,        setForm]        = useState(EMPTY);

  useEffect(() => {
    const t = setTimeout(() => setDebouncedSearch(search), 350);
    return () => clearTimeout(t);
  }, [search]);
  useEffect(() => setPage(1), [debouncedSearch, category, building, lowStock]);

  const { data, isLoading } = useQuery({
    queryKey: ['inventory', { page, search: debouncedSearch, category, building, lowStock, sort, dir }],
    queryFn: () => inventoryApi.list({
      page, limit: 25, search: debouncedSearch, category,
      ...(building ? { building } : {}),
      ...(lowStock  ? { low_stock: true } : {}),
      sort, dir,
    }).then(r => r.data),
    keepPreviousData: true,
  });
  const { data: buildings = [] } = useQuery({
    queryKey: ['buildings'],
    queryFn: () => buildingsApi.list().then(r => r.data),
  });

  const createM = useMutation({
    mutationFn: inventoryApi.create,
    onSuccess: () => { qc.invalidateQueries(['inventory']); toast('Part added','success'); setShowCreate(false); setForm(EMPTY); },
    onError: e => toast(e.response?.data?.error || 'Failed','error'),
  });
  const editM = useMutation({
    mutationFn: ({ id, data }) => inventoryApi.update(id, data),
    onSuccess: () => { qc.invalidateQueries(['inventory']); toast('Updated','success'); setEditItem(null); },
    onError: e => toast(e.response?.data?.error || 'Failed','error'),
  });
  const deleteM = useMutation({
    mutationFn: inventoryApi.delete,
    onSuccess: () => { qc.invalidateQueries(['inventory']); toast('Deleted','info'); setDeleteItem(null); setSelected(null); },
    onError: () => toast('Failed','error'),
  });

  const openEdit = item => {
    setForm({ ...EMPTY, ...item, building_id: item.building_id || '' });
    setEditItem(item);
  };
  const handleSave = () => {
    if (!form.part_number.trim() || !form.name.trim()) return toast('Part number and name required','error');
    const payload = {
      ...form,
      quantity:       Number(form.quantity)       || 0,
      min_quantity:   Number(form.min_quantity)   || 0,
      max_quantity:   Number(form.max_quantity)   || 0,
      reorder_point:  Number(form.reorder_point)  || 0,
      lead_time_days: Number(form.lead_time_days) || 7,
      unit_cost:      form.unit_cost ? Number(form.unit_cost) : null,
    };
    if (editItem) editM.mutate({ id: editItem.id, data: payload });
    else          createM.mutate(payload);
  };

  const handleSort = field => {
    if (sort === field) setDir(d => d === 'asc' ? 'desc' : 'asc');
    else { setSort(field); setDir('asc'); }
    setPage(1);
  };
  const toggleBulk = id => setBulkSelected(s => { const n=new Set(s); n.has(id)?n.delete(id):n.add(id); return n; });
  const toggleAll  = () => bulkSelected.size === items.length ? setBulkSelected(new Set()) : setBulkSelected(new Set(items.map(i=>i.id)));

  const exportCSV = () => {
    const rows = items.filter(i => bulkSelected.size === 0 || bulkSelected.has(i.id));
    if (!rows.length) return;
    const keys = ['part_number','name','category','quantity','uom','reorder_point','unit_cost','location','supplier','building_name'];
    const csv = [keys.join(','), ...rows.map(r => keys.map(k => JSON.stringify(r[k]??'')).join(','))].join('\n');
    const url = URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
    Object.assign(document.createElement('a'),{href:url,download:'inventory.csv'}).click();
    URL.revokeObjectURL(url);
    toast(`Exported ${rows.length} parts`,'success');
  };

  const clearFilters = () => { setSearch(''); setCategory(''); setBuilding(''); setLowStock(false); };
  const hasFilters   = search || category || building || lowStock;

  const items       = data?.data  || [];
  const total       = data?.total || 0;
  const outOfStock  = items.filter(i => i.quantity === 0).length;
  const lowStockCnt = items.filter(i => i.quantity > 0 && i.quantity <= i.reorder_point).length;
  const totalValue  = items.reduce((a,i) => a + Number(i.quantity||0)*Number(i.unit_cost||0), 0);
  const inStock     = items.filter(i => i.quantity > i.reorder_point).length;

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-white">Inventory</h1>
          <p className="text-sm text-gray-500 dark:text-slate-400">{total.toLocaleString()} parts and supplies · automated reorder alerts</p>
        </div>
        <div className="flex gap-2">
          <button onClick={exportCSV}
            className="px-3 py-2 text-sm bg-white dark:bg-slate-700 border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 flex items-center gap-1.5 text-gray-700 dark:text-slate-300">
            <Download className="w-4 h-4"/>
            {bulkSelected.size > 0 ? `Export (${bulkSelected.size})` : 'Export'}
          </button>
          <button onClick={() => { setForm(EMPTY); setShowCreate(true); }}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 flex items-center gap-1.5">
            <Plus className="w-4 h-4"/>New Part
          </button>
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatCard label="In Stock"     value={inStock}                                icon={CheckCircle}  color="emerald" loading={isLoading}/>
        <StatCard label="Low Stock"    value={lowStockCnt}                            icon={AlertTriangle} color="amber"  loading={isLoading}/>
        <StatCard label="Out of Stock" value={outOfStock}                             icon={TrendingDown} color="red"     loading={isLoading}/>
        <StatCard label="Total Value"  value={`$${Math.round(totalValue).toLocaleString()}`} icon={Package} color="blue"  loading={isLoading}/>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 p-3">
        <div className="flex flex-wrap gap-2 items-center">
          <div className="relative">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-gray-400"/>
            <input value={search} onChange={e => setSearch(e.target.value)} placeholder="Search part # or name…"
              className="pl-9 pr-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500 w-52"/>
            {search && <button onClick={() => setSearch('')} aria-label="Clear search" className="absolute right-2 top-1/2 -translate-y-1/2"><X className="w-3.5 h-3.5 text-gray-400"/></button>}
          </div>
          <select value={category} onChange={e => setCategory(e.target.value)} aria-label="Filter by category"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Categories</option>
            {CATS.map(c => <option key={c}>{c}</option>)}
          </select>
          <select value={building} onChange={e => setBuilding(e.target.value)} aria-label="Filter by building"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Buildings</option>
            {buildings.map(b => <option key={b.id} value={b.id}>{b.name}</option>)}
          </select>
          <label className="flex items-center gap-1.5 text-sm cursor-pointer text-gray-600 dark:text-slate-400 select-none">
            <input type="checkbox" checked={lowStock} onChange={e => setLowStock(e.target.checked)} className="rounded border-gray-300"/>
            Low stock only
          </label>
          {hasFilters && (
            <button onClick={clearFilters} className="px-2.5 py-1.5 text-xs text-gray-500 hover:text-red-500 flex items-center gap-1 border border-gray-200 dark:border-slate-600 rounded-lg">
              <X className="w-3.5 h-3.5"/>Clear
            </button>
          )}
          <span className="text-sm text-gray-500 ml-auto">{total.toLocaleString()} parts</span>
        </div>
        {bulkSelected.size > 0 && (
          <div className="mt-2 pt-2 border-t border-gray-100 dark:border-slate-700 flex items-center gap-3">
            <span className="text-xs font-medium text-blue-600">{bulkSelected.size} selected</span>
            <button onClick={exportCSV} className="text-xs text-gray-600 hover:text-blue-600 flex items-center gap-1"><Download className="w-3 h-3"/>Export selected</button>
            <button onClick={() => setBulkSelected(new Set())} className="text-xs text-gray-400">Clear</button>
          </div>
        )}
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 overflow-hidden">
        <div className="overflow-x-auto" role="region" aria-live="polite" aria-label="Table results">
          <table className="w-full">
            <thead className="bg-gray-50 dark:bg-slate-700 border-b border-gray-200 dark:border-slate-700">
              <tr>
                <th className="w-10 px-3 py-3">
                  <input type="checkbox" checked={bulkSelected.size===items.length&&items.length>0}
                    onChange={toggleAll} className="rounded border-gray-300"/>
                </th>
                {[
                  ['part_number','Part #'],['name','Name'],['category','Category'],
                  ['quantity','Qty'],['reorder_point','Reorder Pt'],
                  ['unit_cost','Unit Cost'],['stock_level','Stock Level'],
                  ['location','Location'],['supplier','Supplier'],
                ].map(([f,l]) => (
                  <th key={f} scope="col" onClick={() => handleSort(f)}
                    aria-sort={sort===f?(dir==='asc'?'ascending':'descending'):'none'}
                    className="px-4 py-3 text-left text-xs font-semibold text-gray-500 dark:text-slate-400 uppercase tracking-wider cursor-pointer hover:text-gray-700 dark:hover:text-slate-200 select-none whitespace-nowrap">
                    <span className="flex items-center gap-0.5">{l}<SortIcon field={f} sort={sort} dir={dir}/></span>
                  </th>
                ))}
                <th scope="col" className="px-4 py-3 text-left text-xs font-semibold text-gray-500 dark:text-slate-400 uppercase tracking-wider">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-100 dark:divide-slate-700">
              {isLoading ? Array.from({length:8},(_,i)=>(
                <tr key={i}>{Array.from({length:11},(_,j)=><td key={j} className="px-4 py-3"><div className="h-4 bg-gray-200 dark:bg-slate-700 rounded animate-pulse"/></td>)}</tr>
              )) : items.length===0 ? (
                <tr><td colSpan={11} className="py-16 text-center">
                  <Package className="w-10 h-10 text-gray-300 mx-auto mb-3"/>
                  <p className="text-gray-500 font-medium">No inventory items found</p>
                  <p className="text-xs text-gray-400 mt-1">{hasFilters ? 'Try adjusting or clearing your filters' : 'Add parts, supplies, and materials to track stock levels and reorder points'}</p>
                  {!hasFilters && <button onClick={()=>{setForm(EMPTY);setShowCreate(true);}} className="mt-3 px-4 py-1.5 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700">Add First Item</button>}
                </td></tr>
              ) : items.map(item => {
                const ss  = stockStatus(item.quantity, item.reorder_point, item.max_quantity);
                const pct = item.max_quantity>0 ? Math.min(Math.round((item.quantity/item.max_quantity)*100),100) : 0;
                return (
                  <tr key={item.id}
                    className={`hover:bg-gray-50 dark:hover:bg-slate-700/40 transition-colors ${bulkSelected.has(item.id)?'bg-blue-50 dark:bg-blue-900/20':''}`}>
                    <td className="px-3 py-3" onClick={e=>e.stopPropagation()}>
                      <input type="checkbox" checked={bulkSelected.has(item.id)} onChange={()=>toggleBulk(item.id)} className="rounded border-gray-300"/>
                    </td>
                    <td className="px-4 py-3 cursor-pointer" onClick={() => setSelected(item)}>
                      <span className="font-mono text-xs font-bold text-blue-600 dark:text-blue-400">{item.part_number}</span>
                    </td>
                    <td className="px-4 py-3 cursor-pointer" onClick={() => setSelected(item)}>
                      <p className="text-sm font-medium text-gray-900 dark:text-white">{item.name}</p>
                      {item.manufacturer && <p className="text-xs text-gray-400">{item.manufacturer}</p>}
                    </td>
                    <td className="px-4 py-3 text-xs text-gray-500">{item.category||'—'}</td>
                    <td className="px-4 py-3">
                      <span className={`text-sm font-bold ${item.quantity===0?'text-red-600':item.quantity<=item.reorder_point?'text-amber-600':'text-gray-900 dark:text-white'}`}>
                        {item.quantity}
                      </span>
                      <span className="text-xs text-gray-400 ml-1">{item.uom}</span>
                    </td>
                    <td className="px-4 py-3 text-xs text-gray-500">{item.reorder_point}</td>
                    <td className="px-4 py-3 text-xs text-gray-600 dark:text-slate-400">
                      {item.unit_cost ? `$${Number(item.unit_cost).toFixed(2)}` : '—'}
                    </td>
                    <td className="px-4 py-3 w-28">
                      <ProgressBar value={pct} color={ss.bar} size="sm" showLabel={false}/>
                      <p className="text-[10px] text-gray-400 mt-0.5">{pct}% full</p>
                    </td>
                    <td className="px-4 py-3 text-xs text-gray-500">{item.location||'—'}</td>
                    <td className="px-4 py-3 text-xs text-gray-500 max-w-[100px] truncate">{item.supplier||'—'}</td>
                    <td className="px-4 py-3" onClick={e=>e.stopPropagation()}>
                      <div className="flex gap-1">
                        <button onClick={()=>setSelected(item)} aria-label="View item" className="p-1.5 hover:bg-blue-50 dark:hover:bg-blue-900/30 rounded text-blue-500"><Eye className="w-3.5 h-3.5"/></button>
                        <button onClick={()=>openEdit(item)} aria-label="Edit item" className="p-1.5 hover:bg-gray-100 dark:hover:bg-slate-600 rounded text-gray-500"><Edit className="w-3.5 h-3.5"/></button>
                        <button onClick={()=>setDeleteItem(item)} aria-label="Delete item" className="p-1.5 hover:bg-red-50 dark:hover:bg-red-900/30 rounded text-red-500"><Trash2 className="w-3.5 h-3.5"/></button>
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
      <Modal isOpen={!!selected} onClose={()=>setSelected(null)}
        title={selected ? `${selected.part_number} — ${selected.name}` : ''} size="xl">
        {selected && (
          <ItemDetail
            item={selected}
            onEdit={() => { openEdit(selected); setSelected(null); }}
            onDelete={() => { setDeleteItem(selected); setSelected(null); }}
          />
        )}
      </Modal>

      {/* Create / Edit */}
      <Modal isOpen={showCreate||!!editItem} onClose={()=>{setShowCreate(false);setEditItem(null);setForm({...EMPTY});}}
        title={editItem ? `Edit: ${editItem.part_number}` : 'New Part'} size="xl">
        <div className="grid grid-cols-2 gap-4">
          <FormField label="Part Number" value={form.part_number} onChange={v=>setForm(p=>({...p,part_number:v}))} required name="pn" placeholder="PN-10001"/>
          <FormField label="Name"        value={form.name}        onChange={v=>setForm(p=>({...p,name:v}))}        required name="pname" placeholder="Air Filter 16×20×1"/>
          <FormField label="Category"    value={form.category}    onChange={v=>setForm(p=>({...p,category:v}))}    type="select" options={CATS} name="pcat"/>
          <FormField label="UOM"         value={form.uom}         onChange={v=>setForm(p=>({...p,uom:v}))}         type="select" options={UOMS} name="puom"/>
          <FormField label="Manufacturer" value={form.manufacturer} onChange={v=>setForm(p=>({...p,manufacturer:v}))} name="pmfr"/>
          <FormField label="Supplier"    value={form.supplier}    onChange={v=>setForm(p=>({...p,supplier:v}))}    name="psup"/>
          <FormField label="Current Qty" value={form.quantity}    onChange={v=>setForm(p=>({...p,quantity:v}))}    type="number" name="pqty"/>
          <FormField label="Unit Cost ($)" value={form.unit_cost} onChange={v=>setForm(p=>({...p,unit_cost:v}))}  type="number" placeholder="12.99" name="pcost"/>
          <FormField label="Min Qty"     value={form.min_quantity}  onChange={v=>setForm(p=>({...p,min_quantity:v}))}  type="number" name="pmin"/>
          <FormField label="Max Qty"     value={form.max_quantity}  onChange={v=>setForm(p=>({...p,max_quantity:v}))}  type="number" name="pmax"/>
          <FormField label="Reorder Point" value={form.reorder_point} onChange={v=>setForm(p=>({...p,reorder_point:v}))} type="number" name="preorder"/>
          <FormField label="Lead Time (days)" value={form.lead_time_days} onChange={v=>setForm(p=>({...p,lead_time_days:v}))} type="number" name="plead"/>
          <FormField label="Building"    value={form.building_id} onChange={v=>setForm(p=>({...p,building_id:v}))} type="select" options={buildings.map(b=>({value:b.id,label:b.name}))} name="pbldg"/>
          <FormField label="Location"    value={form.location}    onChange={v=>setForm(p=>({...p,location:v}))}    placeholder="Bin A1, Shelf 3" name="ploc"/>
          <div className="col-span-2"><FormField label="Description" value={form.description} onChange={v=>setForm(p=>({...p,description:v}))} type="textarea" name="pdesc"/></div>
          <div className="col-span-2"><FormField label="Notes" value={form.notes} onChange={v=>setForm(p=>({...p,notes:v}))} type="textarea" name="pnotes"/></div>
        </div>
        <div className="flex justify-end gap-3 pt-5 mt-2 border-t border-gray-200 dark:border-slate-700">
          <button onClick={()=>{setShowCreate(false);setEditItem(null);}} className="px-4 py-2 text-sm border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700">Cancel</button>
          <button onClick={handleSave} disabled={!form.part_number||!form.name||createM.isPending||editM.isPending}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50">
            {editItem ? 'Save Changes' : 'Add Part'}
          </button>
        </div>
      </Modal>

      <ConfirmDialog isOpen={!!deleteItem} onClose={()=>setDeleteItem(null)}
        onConfirm={()=>deleteM.mutate(deleteItem?.id)}
        title="Delete Part"
        message={`Delete ${deleteItem?.part_number} — ${deleteItem?.name}? This cannot be undone.`}/>
    </div>
  );
}
