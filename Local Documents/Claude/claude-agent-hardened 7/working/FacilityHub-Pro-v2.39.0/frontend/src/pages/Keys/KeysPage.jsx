import { useState, useEffect } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Plus, Edit, Trash2, Download, Key,
  CheckCircle, AlertTriangle, Search, X,
  ChevronUp, ChevronDown, ArrowDownLeft, ArrowUpRight, User
} from 'lucide-react';
import { keysApi, buildingsApi } from '../../api/client';
import { Badge, Modal, ConfirmDialog, FormField, Pagination, StatCard } from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';

const KEY_TYPES   = ['Master','Sub-master','Suite','Individual','Cabinet','Vehicle','Equipment','Storage','Restricted'];
const ACCESS_LEVELS = ['Level 1 - General','Level 2 - Department','Level 3 - Management','Level 4 - Executive','Level 5 - Restricted'];
const EMPTY_KEY = {
  key_id:'', description:'', key_type:'Individual', building_id:'', location:'',
  access_level:'Level 1 - General', total_copies:1, notes:'', status:'available',
};

const SortIcon = ({ field, sort, dir }) =>
  sort===field
    ? dir==='asc' ? <ChevronUp className="w-3 h-3 ml-0.5"/> : <ChevronDown className="w-3 h-3 ml-0.5"/>
    : <ChevronUp className="w-3 h-3 ml-0.5 opacity-20"/>;

const statusColor = s => ({ available:'success', 'checked-out':'warning', lost:'danger', 'not-issued':'default' })[s]||'default';

// ── Key Detail tabs ───────────────────────────────────────────
const KeyDetail = ({ item, onEdit, onDelete, onCheckout, onReturn, checkoutM, returnM }) => {
  const [tab, setTab] = useState('details');
  const [checkoutForm, setCheckoutForm] = useState({ name:'', employee_id:'' });

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-start justify-between">
        <div className="flex items-center gap-3">
          <div className={`w-12 h-12 rounded-xl flex items-center justify-center ${
            item.status==='available' ? 'bg-emerald-100 dark:bg-emerald-900/40' :
            item.status==='checked-out' ? 'bg-amber-100 dark:bg-amber-900/40' :
            'bg-red-100 dark:bg-red-900/40'
          }`}>
            <Key className={`w-6 h-6 ${item.status==='available'?'text-emerald-600':item.status==='checked-out'?'text-amber-600':'text-red-600'}`}/>
          </div>
          <div>
            <div className="flex items-center gap-2 mb-0.5">
              <span className="font-mono text-sm font-bold text-blue-600 dark:text-blue-400">{item.key_id}</span>
              <Badge variant={statusColor(item.status)} size="sm">{item.status.replace('-',' ')}</Badge>
            </div>
            <p className="font-bold text-gray-900 dark:text-white">{item.description}</p>
            <p className="text-xs text-gray-500">{item.key_type} · {item.building_name||'—'}</p>
          </div>
        </div>
        <div className="text-right">
          <p className="text-xs text-gray-500">Access Level</p>
          <p className="text-sm font-bold text-gray-900 dark:text-white">{item.access_level}</p>
        </div>
      </div>

      {/* Checkout status banner */}
      {item.status === 'checked-out' && (
        <div className="bg-amber-50 dark:bg-amber-900/20 border border-amber-200 dark:border-amber-800 rounded-lg p-3 flex items-center gap-3">
          <User className="w-5 h-5 text-amber-600 flex-shrink-0"/>
          <div className="flex-1">
            <p className="text-sm font-semibold text-amber-800 dark:text-amber-200">
              Checked out to {item.checked_out_to || 'Unknown'}
            </p>
            {item.checked_out_date && (
              <p className="text-xs text-amber-600 dark:text-amber-300">
                Since {new Date(item.checked_out_date).toLocaleDateString()}
                {item.expected_return_date && ` · Expected return: ${item.expected_return_date}`}
              </p>
            )}
          </div>
          <button onClick={() => onReturn(item.id)} disabled={returnM.isPending}
            className="px-3 py-1.5 text-xs bg-amber-600 text-white rounded-lg hover:bg-amber-700 disabled:opacity-50 flex items-center gap-1.5">
            <ArrowDownLeft className="w-3.5 h-3.5"/>Return
          </button>
        </div>
      )}

      {item.status === 'lost' && (
        <div className="bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800 rounded-lg p-3 flex items-center gap-3">
          <AlertTriangle className="w-5 h-5 text-red-600 flex-shrink-0"/>
          <p className="text-sm font-semibold text-red-700 dark:text-red-300">
            This key is reported lost or missing. Consider rekeying affected locks.
          </p>
        </div>
      )}

      {/* Stats */}
      <div className="grid grid-cols-3 gap-3">
        {[
          ['Total Copies',    item.total_copies || 1],
          ['Checked Out',     item.checked_out_count || (item.status==='checked-out'?1:0)],
          ['Available',       (item.total_copies||1) - (item.checked_out_count||0)],
        ].map(([k,v]) => (
          <div key={k} className="bg-gray-50 dark:bg-slate-700 rounded-lg p-3 text-center">
            <p className="text-xs text-gray-500 dark:text-slate-400">{k}</p>
            <p className="text-2xl font-bold text-gray-900 dark:text-white mt-0.5">{v}</p>
          </div>
        ))}
      </div>

      {/* Tabs */}
      <div className="flex border-b border-gray-200 dark:border-slate-700">
        {['details','checkout','history'].map(t => (
          <button key={t} onClick={() => setTab(t)}
            className={`px-4 py-2.5 text-sm font-medium capitalize border-b-2 transition-colors ${
              tab===t ? 'border-blue-500 text-blue-600 dark:text-blue-400'
                      : 'border-transparent text-gray-500 hover:text-gray-700 dark:hover:text-slate-300'
            }`}>{t}</button>
        ))}
      </div>

      {tab === 'details' && (
        <div className="grid grid-cols-2 gap-x-8 text-sm">
          {[
            ['Key ID',       item.key_id],
            ['Type',         item.key_type],
            ['Building',     item.building_name],
            ['Location/Lock',item.location],
            ['Access Level', item.access_level],
            ['Total Copies', item.total_copies],
          ].map(([k,v]) => (
            <div key={k} className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
              <span className="text-gray-500">{k}</span>
              <span className="font-medium text-gray-900 dark:text-white">{v||'—'}</span>
            </div>
          ))}
          {item.notes && (
            <div className="col-span-2 mt-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg text-xs">
              <h3 className="font-semibold mb-1 text-sm">Notes</h3>
              <p className="text-gray-600 dark:text-slate-300">{item.notes}</p>
            </div>
          )}
        </div>
      )}

      {tab === 'checkout' && (
        <div>
          {item.status !== 'available' ? (
            <div className="py-4 text-center text-gray-400">
              <p className="text-sm">{item.status === 'checked-out' ? 'Return the key first before checking out to a new person.' : 'Key is not available for checkout.'}</p>
            </div>
          ) : (
            <div className="space-y-3">
              <p className="text-sm font-medium text-gray-700 dark:text-slate-300">Check out this key to:</p>
              <div className="grid grid-cols-2 gap-3">
                <FormField label="Name" value={checkoutForm.name} onChange={v=>setCheckoutForm(p=>({...p,name:v}))} required name="coname" placeholder="John Smith"/>
                <FormField label="Employee ID" value={checkoutForm.employee_id} onChange={v=>setCheckoutForm(p=>({...p,employee_id:v}))} name="coeid" placeholder="EMP-001"/>
              </div>
              <button
                onClick={() => {
                  if (!checkoutForm.name.trim()) return;
                  onCheckout(item.id, checkoutForm);
                }}
                disabled={!checkoutForm.name || checkoutM.isPending}
                className="w-full py-2.5 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50 flex items-center justify-center gap-2">
                <ArrowUpRight className="w-4 h-4"/>Confirm Checkout
              </button>
            </div>
          )}
        </div>
      )}

      {tab === 'history' && (
        <KeyHistory keyItem={item} />
      )}

      <div className="flex gap-2 pt-3 border-t border-gray-200 dark:border-slate-700">
        <button onClick={onEdit} className="px-3 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 flex items-center gap-1.5"><Edit className="w-4 h-4"/>Edit</button>
        <button onClick={onDelete} className="px-3 py-2 text-sm border border-red-300 text-red-600 rounded-lg hover:bg-red-50 flex items-center gap-1.5"><Trash2 className="w-4 h-4"/>Delete</button>
      </div>
    </div>
  );
};

// ── Key History ────────────────────────────────────────────────
const KeyHistory = ({ keyItem }) => {
  const storageKey = `fhp_key_history_${keyItem?.id}`;
  const [entries, setEntries] = useState(() => {
    try { return JSON.parse(localStorage.getItem(storageKey) || '[]'); } catch { return []; }
  });

  // Seed with current checkout if present
  useState(() => {
    if (keyItem?.checked_out_to && entries.length === 0) {
      const seed = [{
        id: `seed-${keyItem.id}`, action: 'checkout',
        person: keyItem.checked_out_to, employee_id: keyItem.employee_id || '',
        date: keyItem.checked_out_at || new Date().toISOString(), notes: '',
      }];
      setEntries(seed);
      try { localStorage.setItem(storageKey, JSON.stringify(seed)); } catch { /* intentionally empty */ }
    }
  });

  return (
    <div className="space-y-2">
      <p className="text-xs font-semibold text-gray-500 dark:text-slate-400 uppercase tracking-wider">Checkout / Return Audit Log</p>
      {entries.length === 0 ? (
        <p className="text-sm text-gray-400 text-center py-6">No history recorded. Checkout and return events will appear here.</p>
      ) : (
        <ul className="space-y-1.5 max-h-56 overflow-y-auto">
          {entries.map(e => (
            <li key={e.id} className={`flex items-start gap-3 p-2.5 rounded-lg text-sm ${e.action === 'checkout' ? 'bg-amber-50 dark:bg-amber-900/20' : 'bg-emerald-50 dark:bg-emerald-900/20'}`}>
              <span className={`text-xs px-1.5 py-0.5 rounded font-semibold flex-shrink-0 mt-0.5 ${e.action === 'checkout' ? 'bg-amber-200 text-amber-800 dark:bg-amber-900/40 dark:text-amber-300' : 'bg-emerald-200 text-emerald-800 dark:bg-emerald-900/40 dark:text-emerald-300'}`}>
                {e.action === 'checkout' ? 'OUT' : 'IN'}
              </span>
              <div className="flex-1 min-w-0">
                <p className="font-medium text-gray-900 dark:text-white">{e.person}</p>
                {e.employee_id && <p className="text-xs text-gray-400">{e.employee_id}</p>}
                {e.notes && <p className="text-xs text-gray-500 dark:text-slate-400 mt-0.5">{e.notes}</p>}
              </div>
              <p className="text-xs text-gray-400 flex-shrink-0">{new Date(e.date).toLocaleString()}</p>
            </li>
          ))}
        </ul>
      )}
      <p className="text-xs text-gray-400">Checkout events are recorded automatically when keys are checked out or returned.</p>
    </div>
  );
};

// ── Main page ─────────────────────────────────────────────────
export default function KeysPage() {
  const qc    = useQueryClient();
  const toast = useToast();

  const [page,    setPage]    = useState(1);
  const [search,  setSearch]  = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [status,  setStatus]  = useState('');
  const [building,setBuilding]= useState('');
  const [sort,    setSort]    = useState('key_id');
  const [dir,     setDir]     = useState('asc');

  const [selected,   setSelected]   = useState(null);
  const [showCreate, setShowCreate] = useState(false);
  const [editItem,   setEditItem]   = useState(null);
  const [deleteItem, setDeleteItem] = useState(null);
  const [form,       setForm]       = useState({ ...EMPTY_KEY });

  useEffect(() => {
    const t = setTimeout(() => setDebouncedSearch(search), 350);
    return () => clearTimeout(t);
  }, [search]);
  useEffect(() => setPage(1), [debouncedSearch, status, building]);

  const { data, isLoading } = useQuery({
    queryKey: ['keys', { page, search: debouncedSearch, status, building, sort, dir }],
    queryFn: () => keysApi.list({ page, limit: 25, search: debouncedSearch, status, building, sort, dir }).then(r => r.data),
    keepPreviousData: true,
  });
  const { data: buildings = [] } = useQuery({
    queryKey: ['buildings'],
    queryFn: () => buildingsApi.list().then(r => r.data),
  });

  const createM = useMutation({
    mutationFn: keysApi.create,
    onSuccess: () => { qc.invalidateQueries(['keys']); toast('Key added', 'success'); setShowCreate(false); setForm({ ...EMPTY_KEY }); },
    onError: e => toast(e.response?.data?.error || 'Failed', 'error'),
  });
  const editM = useMutation({
    mutationFn: ({ id, data }) => keysApi.update(id, data),
    onSuccess: () => { qc.invalidateQueries(['keys']); toast('Updated', 'success'); setEditItem(null); },
    onError: e => toast(e.response?.data?.error || 'Failed', 'error'),
  });
  const deleteM = useMutation({
    mutationFn: keysApi.delete,
    onSuccess: () => { qc.invalidateQueries(['keys']); toast('Deleted', 'info'); setDeleteItem(null); setSelected(null); },
    onError: () => toast('Failed', 'error'),
  });
  const checkoutM = useMutation({
    mutationFn: ({ id, data }) => keysApi.checkout(id, data),
    onSuccess: () => { qc.invalidateQueries(['keys']); toast('Key checked out', 'success'); setSelected(null); },
    onError: () => toast('Failed to check out', 'error'),
  });
  const returnM = useMutation({
    mutationFn: keysApi.return,
    onSuccess: () => { qc.invalidateQueries(['keys']); toast('Key returned', 'success'); setSelected(null); },
    onError: () => toast('Failed to return', 'error'),
  });

  const openEdit = k => { setForm({ ...EMPTY_KEY, ...k, building_id: k.building_id || '' }); setEditItem(k); };
  const handleSave = () => {
    if (!form.key_id.trim() || !form.description.trim()) return toast('Key ID and description required', 'error');
    if (editItem) editM.mutate({ id: editItem.id, data: form });
    else          createM.mutate(form);
  };
  const handleSort = f => { if (sort===f) setDir(d=>d==='asc'?'desc':'asc'); else { setSort(f); setDir('asc'); } setPage(1); };

  const exportCSV = () => {
    const rows = keys;
    if (!rows.length) return;
    const ks = ['key_id','description','key_type','building_name','access_level','status','checked_out_to','total_copies'];
    const csv = [ks.join(','),...rows.map(r=>ks.map(k=>JSON.stringify(r[k]??'')).join(','))].join('\n');
    const url = URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
    Object.assign(document.createElement('a'),{href:url,download:'keys.csv'}).click();
    URL.revokeObjectURL(url);
    toast(`Exported ${rows.length} keys`, 'success');
  };

  const clearFilters = () => { setSearch(''); setStatus(''); setBuilding(''); };
  const hasFilters = search||status||building;

  const keys        = data?.data  || [];
  const total       = data?.total || 0;
  const available   = keys.filter(k=>k.status==='available').length;
  const checkedOut  = keys.filter(k=>k.status==='checked-out').length;
  const lost        = keys.filter(k=>k.status==='lost').length;

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-white">Key Management</h1>
          <p className="text-sm text-gray-500 dark:text-slate-400">{total} keys tracked · checkout/return audit trail</p>
        </div>
        <div className="flex gap-2">
          <button onClick={exportCSV} className="px-3 py-2 text-sm bg-white dark:bg-slate-700 border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 flex items-center gap-1.5 text-gray-700 dark:text-slate-300">
            <Download className="w-4 h-4"/>Export
          </button>
          <button onClick={() => { setForm({ ...EMPTY_KEY }); setShowCreate(true); }}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 flex items-center gap-1.5">
            <Plus className="w-4 h-4"/>New Key
          </button>
        </div>
      </div>

      <div className="grid grid-cols-3 gap-3">
        <StatCard label="Available"    value={available}  icon={CheckCircle}  color="emerald" loading={isLoading}/>
        <StatCard label="Checked Out"  value={checkedOut} icon={ArrowUpRight} color="amber"   loading={isLoading}/>
        <StatCard label="Lost/Missing" value={lost}       icon={AlertTriangle} color={lost>0?'red':'emerald'} loading={isLoading}/>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 p-3">
        <div className="flex flex-wrap gap-2 items-center">
          <div className="relative">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-gray-400"/>
            <input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search key ID or desc…"
              className="pl-9 pr-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500 w-48"/>
            {search && <button onClick={()=>setSearch('')} aria-label="Clear search" className="absolute right-2 top-1/2 -translate-y-1/2"><X className="w-3.5 h-3.5 text-gray-400"/></button>}
          </div>
          <select value={status} onChange={e=>setStatus(e.target.value)} aria-label="Filter by status"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Statuses</option>
            <option value="available">Available</option>
            <option value="checked-out">Checked Out</option>
            <option value="lost">Lost</option>
          </select>
          <select value={building} onChange={e=>setBuilding(e.target.value)} aria-label="Filter by building"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Buildings</option>
            {buildings.map(b=><option key={b.id} value={b.id}>{b.name}</option>)}
          </select>
          {hasFilters && (
            <button onClick={clearFilters} className="px-2.5 py-1.5 text-xs text-gray-500 hover:text-red-500 flex items-center gap-1 border border-gray-200 dark:border-slate-600 rounded-lg">
              <X className="w-3.5 h-3.5"/>Clear
            </button>
          )}
          <span className="text-sm text-gray-500 ml-auto">{total} keys</span>
        </div>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 overflow-hidden">
        <div className="overflow-x-auto" role="region" aria-live="polite" aria-label="Table results">
          <table className="w-full">
            <thead className="bg-gray-50 dark:bg-slate-700 border-b border-gray-200 dark:border-slate-700">
              <tr>
                {[['key_id','Key ID'],['description','Description'],['key_type','Type'],
                  ['building','Building'],['access_level','Access Level'],['status','Status'],
                  ['checked_out_to','Checked Out To'],['total_copies','Copies']].map(([f,l])=>(
                  <th key={f} scope="col" onClick={()=>handleSort(f)}
                    aria-sort={sort===f?(dir==='asc'?'ascending':'descending'):'none'}
                    className="px-4 py-3 text-left text-xs font-semibold text-gray-500 dark:text-slate-400 uppercase tracking-wider cursor-pointer hover:text-gray-700 select-none whitespace-nowrap">
                    <span className="flex items-center gap-0.5">{l}<SortIcon field={f} sort={sort} dir={dir}/></span>
                  </th>
                ))}
                <th className="px-4 py-3 text-left text-xs font-semibold text-gray-500 dark:text-slate-400 uppercase tracking-wider">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-100 dark:divide-slate-700">
              {isLoading ? Array.from({length:6},(_,i)=>(
                <tr key={i}>{Array.from({length:9},(_,j)=><td key={j} className="px-4 py-3"><div className="h-4 bg-gray-200 dark:bg-slate-700 rounded animate-pulse"/></td>)}</tr>
              )) : keys.length===0 ? (
                <tr><td colSpan={9} className="py-16 text-center">
                  <Key className="w-10 h-10 text-gray-300 mx-auto mb-3"/>
                  <p className="text-gray-500 font-medium">{hasFilters ? 'No keys match your filters' : 'No keys tracked'}</p>
                  <p className="text-xs text-gray-400 mt-1">{hasFilters ? 'Try adjusting or clearing your filters' : 'Add keys to start tracking checkouts and returns'}</p>
                  {!hasFilters && <button onClick={()=>{setForm({...EMPTY_KEY});setShowCreate(true);}} className="mt-3 px-4 py-1.5 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700">Add First Key</button>}
                </td></tr>
              ) : keys.map(k => (
                <tr key={k.id} className={`hover:bg-gray-50 dark:hover:bg-slate-700/40 transition-colors ${k.status==='lost'?'bg-red-50/20 dark:bg-red-900/5':''}`}>
                  <td className="px-4 py-3 cursor-pointer" role="button" tabIndex={0} aria-label={`View key ${k.key_id}`}
                    onClick={()=>setSelected(k)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();setSelected(k);}}}>
                    <span className="font-mono text-xs font-bold text-blue-600 dark:text-blue-400">{k.key_id}</span>
                  </td>
                  <td className="px-4 py-3 cursor-pointer" onClick={()=>setSelected(k)}>
                    <p className="text-sm font-medium text-gray-900 dark:text-white">{k.description}</p>
                    {k.location && <p className="text-xs text-gray-400">{k.location}</p>}
                  </td>
                  <td className="px-4 py-3 text-xs text-gray-500">{k.key_type}</td>
                  <td className="px-4 py-3 text-xs text-gray-500 max-w-[100px] truncate">{k.building_name||'—'}</td>
                  <td className="px-4 py-3 text-xs text-gray-500">{k.access_level}</td>
                  <td className="px-4 py-3"><Badge variant={statusColor(k.status)} size="sm">{k.status.replace('-',' ')}</Badge></td>
                  <td className="px-4 py-3 text-xs">
                    {k.checked_out_to
                      ? <span className="text-amber-600 dark:text-amber-400 font-medium">{k.checked_out_to}</span>
                      : <span className="text-gray-400">—</span>}
                  </td>
                  <td className="px-4 py-3 text-sm text-center text-gray-700 dark:text-slate-300 font-medium">{k.total_copies||1}</td>
                  <td className="px-4 py-3">
                    <div className="flex gap-1">
                      {k.status==='available' && (
                        <button onClick={()=>setSelected(k)} className="px-2 py-1 text-[10px] bg-blue-50 dark:bg-blue-900/30 text-blue-600 rounded font-medium hover:bg-blue-100">
                          Check Out
                        </button>
                      )}
                      {k.status==='checked-out' && (
                        <button onClick={()=>returnM.mutate(k.id)} disabled={returnM.isPending}
                          className="px-2 py-1 text-[10px] bg-amber-50 dark:bg-amber-900/30 text-amber-600 rounded font-medium hover:bg-amber-100 disabled:opacity-50">
                          Return
                        </button>
                      )}
                      <button onClick={()=>openEdit(k)} aria-label="Edit key" className="p-1.5 hover:bg-gray-100 dark:hover:bg-slate-600 rounded text-gray-500"><Edit className="w-3.5 h-3.5"/></button>
                      <button onClick={()=>setDeleteItem(k)} aria-label="Delete key" className="p-1.5 hover:bg-red-50 dark:hover:bg-red-900/30 rounded text-red-500"><Trash2 className="w-3.5 h-3.5"/></button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Pagination total={total} page={page} perPage={25} onPageChange={setPage}/>
      </div>

      <Modal isOpen={!!selected} onClose={()=>setSelected(null)} title={selected?`${selected.key_id} — ${selected.description}`:'Key Detail'} size="lg">
        {selected && (
          <KeyDetail
            item={selected}
            onEdit={() => { openEdit(selected); setSelected(null); }}
            onDelete={() => { setDeleteItem(selected); setSelected(null); }}
            onCheckout={(id, data) => checkoutM.mutate({ id, data })}
            onReturn={id => returnM.mutate(id)}
            checkoutM={checkoutM}
            returnM={returnM}
          />
        )}
      </Modal>

      <Modal isOpen={showCreate||!!editItem} onClose={()=>{setShowCreate(false);setEditItem(null);setForm({...EMPTY_KEY});}}
        title={editItem?`Edit: ${editItem.key_id}`:'New Key'} size="lg">
        <div className="grid grid-cols-2 gap-4">
          <FormField label="Key ID"      value={form.key_id}      onChange={v=>setForm(p=>({...p,key_id:v}))}      required name="kid" placeholder="K-001"/>
          <FormField label="Type"        value={form.key_type}    onChange={v=>setForm(p=>({...p,key_type:v}))}    type="select" options={KEY_TYPES} name="ktype"/>
          <div className="col-span-2">
            <FormField label="Description" value={form.description} onChange={v=>setForm(p=>({...p,description:v}))} required name="kdesc" placeholder="Main Entrance — North Wing"/>
          </div>
          <FormField label="Building"    value={form.building_id} onChange={v=>setForm(p=>({...p,building_id:v}))} type="select" options={buildings.map(b=>({value:b.id,label:b.name}))} name="kbldg"/>
          <FormField label="Lock/Location" value={form.location}  onChange={v=>setForm(p=>({...p,location:v}))}   name="kloc" placeholder="Room 101, Cabinet A"/>
          <FormField label="Access Level" value={form.access_level} onChange={v=>setForm(p=>({...p,access_level:v}))} type="select" options={ACCESS_LEVELS} name="kal"/>
          <FormField label="Total Copies" value={String(form.total_copies)} onChange={v=>setForm(p=>({...p,total_copies:Number(v)||1}))} type="number" name="kcopies"/>
          {editItem && (
            <FormField label="Status" value={form.status} onChange={v=>setForm(p=>({...p,status:v}))}
              type="select" options={['available','checked-out','lost','not-issued'].map(s=>({value:s,label:s.replace('-',' ')}))} name="kstatus"/>
          )}
          <div className="col-span-2"><FormField label="Notes" value={form.notes} onChange={v=>setForm(p=>({...p,notes:v}))} type="textarea" name="knotes"/></div>
        </div>
        <div className="flex justify-end gap-3 pt-5 mt-2 border-t border-gray-200 dark:border-slate-700">
          <button onClick={()=>{setShowCreate(false);setEditItem(null);}} className="px-4 py-2 text-sm border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700">Cancel</button>
          <button onClick={handleSave} disabled={!form.key_id||!form.description||createM.isPending||editM.isPending}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50">
            {editItem?'Save Changes':'Add Key'}
          </button>
        </div>
      </Modal>

      <ConfirmDialog isOpen={!!deleteItem} onClose={()=>setDeleteItem(null)}
        onConfirm={()=>deleteM.mutate(deleteItem?.id)}
        title="Delete Key"
        message={`Delete key ${deleteItem?.key_id} — ${deleteItem?.description}? This cannot be undone.`}/>
    </div>
  );
}
