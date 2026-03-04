import { useState, useEffect } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Plus, Edit, Trash2, Eye, Download, MessageSquare, AlertTriangle,
  CheckCircle, Activity, Search, X, ChevronUp, ChevronDown,
  ArrowRight, User
} from 'lucide-react';
import { requestsApi, buildingsApi } from '../../api/client';
import { Badge, Modal, ConfirmDialog, FormField, Pagination, StatCard } from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';
import { useAuthStore } from '../../context/authStore';

const PRIORITIES = ['low','medium','high','emergency'];
const STATUSES   = ['new','assigned','in-progress','resolved','closed'];

const priorityColor = p => ({ emergency:'danger', high:'warning', medium:'info', low:'default' })[p]||'default';
const statusColor   = s => ({ resolved:'success', closed:'success', 'in-progress':'primary', assigned:'info', new:'default' })[s]||'default';

const STATUS_NEXT = {
  new:          ['assigned','closed'],
  assigned:     ['in-progress','new'],
  'in-progress':['resolved','assigned'],
  resolved:     ['closed'],
  closed:       [],
};

const EMPTY = { title:'', description:'', priority:'medium', submitted_by:'', building_id:'', location:'', notes:'' };

const SortIcon = ({ field, sort, dir }) =>
  sort===field
    ? dir==='asc' ? <ChevronUp className="w-3 h-3 ml-0.5"/> : <ChevronDown className="w-3 h-3 ml-0.5"/>
    : <ChevronUp className="w-3 h-3 ml-0.5 opacity-20"/>;

// ── Detail modal ──────────────────────────────────────────────
const SRDetail = ({ sr, onEdit, onDelete, onStatusChange, onConvert, statusM, convertM }) => {
  const [tab, setTab] = useState('details');
  const isEmergency = sr.priority==='emergency';
  const nextStatuses = STATUS_NEXT[sr.status] || [];

  return (
    <div className="space-y-4">
      {/* Header strip */}
      <div className="flex items-start gap-4">
        <div className={`w-12 h-12 rounded-xl flex items-center justify-center flex-shrink-0 ${
          isEmergency ? 'bg-red-100 dark:bg-red-900/40' : 'bg-blue-100 dark:bg-blue-900/40'
        }`}>
          {isEmergency
            ? <AlertTriangle className="w-6 h-6 text-red-600"/>
            : <MessageSquare className="w-6 h-6 text-blue-600"/>}
        </div>
        <div>
          <div className="flex items-center gap-2 mb-1">
            <span className="font-mono text-xs font-bold text-blue-600 dark:text-blue-400">{sr.sr_number}</span>
            <Badge variant={priorityColor(sr.priority)} size="sm">{sr.priority}</Badge>
            <Badge variant={statusColor(sr.status)} size="sm">{sr.status.replace('-',' ')}</Badge>
          </div>
          <h3 className="font-bold text-gray-900 dark:text-white">{sr.title}</h3>
          <p className="text-xs text-gray-500 dark:text-slate-400">
            {sr.submitted_by && `Submitted by ${sr.submitted_by} · `}
            {new Date(sr.created_at).toLocaleDateString()}
          </p>
        </div>
      </div>

      {isEmergency && (
        <div className="bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800 rounded-lg p-3 flex items-center gap-3">
          <AlertTriangle className="w-5 h-5 text-red-500 flex-shrink-0"/>
          <p className="text-sm font-semibold text-red-700 dark:text-red-300">Emergency request — requires immediate attention</p>
        </div>
      )}

      {/* Tabs */}
      <div className="flex border-b border-gray-200 dark:border-slate-700">
        {['details','timeline'].map(t => (
          <button key={t} onClick={()=>setTab(t)}
            className={`px-4 py-2.5 text-sm font-medium capitalize border-b-2 transition-colors ${
              tab===t ? 'border-blue-500 text-blue-600 dark:text-blue-400'
                      : 'border-transparent text-gray-500 hover:text-gray-700 dark:hover:text-slate-300'
            }`}>{t}</button>
        ))}
      </div>

      {tab==='details' && (
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-x-8 text-sm">
            {[
              ['Building',    sr.building_name||'—'],
              ['Location',    sr.location||'—'],
              ['Assigned To', sr.assigned_to_name||<span className="text-amber-500 font-medium">Unassigned</span>],
              ['Submitted',   new Date(sr.created_at).toLocaleString()],
              ['Updated',     new Date(sr.updated_at).toLocaleString()],
              ['Linked WO',   sr.work_order_number||'—'],
            ].map(([k,v])=>(
              <div key={k} className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
                <span className="text-gray-500">{k}</span>
                <span className="font-medium text-gray-900 dark:text-white">{v}</span>
              </div>
            ))}
          </div>
          {sr.description && (
            <div className="p-3 bg-gray-50 dark:bg-slate-700 rounded-lg text-sm">
              <h3 className="font-semibold text-gray-700 dark:text-slate-200 mb-1 text-sm">Description</h3>
              <p className="text-gray-600 dark:text-slate-300 text-xs">{sr.description}</p>
            </div>
          )}
          {sr.notes && (
            <div className="p-3 bg-amber-50 dark:bg-amber-900/20 border border-amber-200 dark:border-amber-800 rounded-lg text-xs">
              <p className="text-amber-800 dark:text-amber-200">{sr.notes}</p>
            </div>
          )}
        </div>
      )}

      {tab==='timeline' && (
        <div className="space-y-3 py-1">
          {[
            { label:'Submitted', time:sr.created_at, icon:Plus, color:'bg-blue-100 text-blue-600' },
            sr.assigned_to_name && { label:`Assigned to ${sr.assigned_to_name}`, time:sr.updated_at, icon:User, color:'bg-violet-100 text-violet-600' },
            sr.status==='resolved' && { label:'Resolved', time:sr.updated_at, icon:CheckCircle, color:'bg-emerald-100 text-emerald-600' },
          ].filter(Boolean).map((e,i) => {
            const Icon = e.icon;
            return (
              <div key={i} className="flex items-start gap-3">
                <div className={`w-7 h-7 rounded-full flex items-center justify-center flex-shrink-0 ${e.color}`}>
                  <Icon className="w-3.5 h-3.5"/>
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

      {/* Status transitions */}
      {nextStatuses.length > 0 && (
        <div className="border-t border-gray-200 dark:border-slate-700 pt-4">
          <p className="text-xs font-semibold text-gray-500 uppercase tracking-wider mb-2">Move to Status</p>
          <div className="flex flex-wrap gap-2">
            {nextStatuses.map(s => (
              <button key={s} onClick={()=>onStatusChange(sr.id,s)} disabled={statusM.isPending}
                className="px-3 py-1.5 text-xs border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700 font-medium disabled:opacity-50 capitalize">
                → {s.replace('-',' ')}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Convert to WO */}
      {!sr.work_order_id && !['resolved','closed'].includes(sr.status) && (
        <div className="bg-blue-50 dark:bg-blue-900/20 border border-blue-200 dark:border-blue-800 rounded-lg p-3 flex items-center justify-between">
          <p className="text-sm text-blue-700 dark:text-blue-300 font-medium">Convert to Work Order</p>
          <button onClick={()=>onConvert(sr.id)} disabled={convertM.isPending}
            className="px-3 py-1.5 text-xs bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50 flex items-center gap-1.5">
            <ArrowRight className="w-3.5 h-3.5"/>Convert
          </button>
        </div>
      )}
      {sr.work_order_number && (
        <div className="bg-emerald-50 dark:bg-emerald-900/20 border border-emerald-200 dark:border-emerald-800 rounded-lg p-3">
          <p className="text-sm text-emerald-700 dark:text-emerald-300">
            Converted to Work Order <span className="font-mono font-bold">{sr.work_order_number}</span>
          </p>
        </div>
      )}

      <div className="flex gap-2 pt-3 border-t border-gray-200 dark:border-slate-700">
        <button onClick={onEdit} className="px-3 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 flex items-center gap-1.5"><Edit className="w-4 h-4"/>Edit</button>
        <button onClick={onDelete} className="px-3 py-2 text-sm border border-red-300 text-red-600 rounded-lg hover:bg-red-50 flex items-center gap-1.5"><Trash2 className="w-4 h-4"/>Delete</button>
      </div>
    </div>
  );
};

// ── Main page ─────────────────────────────────────────────────
export default function ServiceRequestsPage() {
  const qc    = useQueryClient();
  const toast = useToast();
  const { user } = useAuthStore();

  const [page,     setPage]     = useState(1);
  const [search,   setSearch]   = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [status,   setStatus]   = useState('');
  const [priority, setPriority] = useState('');
  const [building, setBuilding] = useState('');
  const [sort,     setSort]     = useState('created_at');
  const [dir,      setDir]      = useState('desc');

  const [selected,   setSelected]   = useState(null);
  const [showCreate, setShowCreate] = useState(false);
  const [editItem,   setEditItem]   = useState(null);
  const [deleteItem, setDeleteItem] = useState(null);
  const [form,       setForm]       = useState({...EMPTY});

  useEffect(()=>{ const t=setTimeout(()=>setDebouncedSearch(search),350); return()=>clearTimeout(t); },[search]);
  useEffect(()=>setPage(1),[debouncedSearch,status,priority,building]);

  const { data, isLoading } = useQuery({
    queryKey: ['requests',{page,search:debouncedSearch,status,priority,building,sort,dir}],
    queryFn: () => requestsApi.list({page,limit:25,search:debouncedSearch,status,priority,building,sort,dir}).then(r=>r.data),
    keepPreviousData: true,
  });
  const { data: buildings=[] } = useQuery({ queryKey:['buildings'], queryFn:()=>buildingsApi.list().then(r=>r.data) });

  const createM = useMutation({
    mutationFn: requestsApi.create,
    onSuccess: r=>{ qc.invalidateQueries(['requests']); toast(`${r.data.sr_number} submitted`,'success'); setShowCreate(false); setForm({...EMPTY}); },
    onError: e=>toast(e.response?.data?.error||'Failed','error'),
  });
  const editM = useMutation({
    mutationFn: ({id,data})=>requestsApi.update(id,data),
    onSuccess: ()=>{ qc.invalidateQueries(['requests']); toast('Updated','success'); setEditItem(null); },
    onError: e=>toast(e.response?.data?.error||'Failed','error'),
  });
  const deleteM = useMutation({
    mutationFn: requestsApi.delete,
    onSuccess: ()=>{ qc.invalidateQueries(['requests']); toast('Deleted','info'); setDeleteItem(null); setSelected(null); },
    onError: ()=>toast('Failed','error'),
  });
  const statusM = useMutation({
    mutationFn: ({id,status})=>requestsApi.update(id,{status}),
    onSuccess: (_, vars)=>{ qc.invalidateQueries(['requests']); toast(`→ ${vars.status.replace('-',' ')}`,'success'); setSelected(null); },
    onError: e=>toast(e.response?.data?.error||'Failed','error'),
  });
  const convertM = useMutation({
    mutationFn: requestsApi.convert,
    onSuccess: r=>{ qc.invalidateQueries(['requests']); toast(`Work Order ${r.data.wo_number} created`,'success'); setSelected(null); },
    onError: ()=>toast('Failed to convert','error'),
  });

  const openEdit = sr => { setForm({...EMPTY,...sr,building_id:sr.building_id||''}); setEditItem(sr); };
  const handleSave = () => {
    if (!form.title.trim()) return toast('Title is required','error');
    if (editItem) editM.mutate({id:editItem.id,data:form});
    else          createM.mutate({...form, submitted_by: form.submitted_by || user?.name || 'Portal'});
  };

  const handleSort = f => { if(sort===f) setDir(d=>d==='asc'?'desc':'asc'); else{setSort(f);setDir('asc');} setPage(1); };
  const clearFilters = ()=>{ setSearch(''); setStatus(''); setPriority(''); setBuilding(''); };
  const hasFilters = search||status||priority||building;

  const exportCSV = () => {
    const rows = srs;
    if (!rows.length) return;
    const keys=['sr_number','title','priority','status','submitted_by','building_name','assigned_to_name','created_at'];
    const csv=[keys.join(','),...rows.map(r=>keys.map(k=>JSON.stringify(r[k]??'')).join(','))].join('\n');
    const url=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
    Object.assign(document.createElement('a'),{href:url,download:'service-requests.csv'}).click();
    URL.revokeObjectURL(url);
    toast(`Exported ${rows.length} requests`,'success');
  };

  const srs   = data?.data  || [];
  const total = data?.total || 0;
  const newCount      = srs.filter(s=>s.status==='new').length;
  const inProgCount   = srs.filter(s=>s.status==='in-progress').length;
  const resolvedCount = srs.filter(s=>['resolved','closed'].includes(s.status)).length;
  const emergCount    = srs.filter(s=>s.priority==='emergency').length;

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-white">Service Requests</h1>
          <p className="text-sm text-gray-500 dark:text-slate-400">{total.toLocaleString()} total requests</p>
        </div>
        <div className="flex gap-2">
          <button onClick={exportCSV} className="px-3 py-2 text-sm bg-white dark:bg-slate-700 border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 flex items-center gap-1.5 text-gray-700 dark:text-slate-300">
            <Download className="w-4 h-4"/>Export
          </button>
          <button onClick={()=>{setForm({...EMPTY});setShowCreate(true);}}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 flex items-center gap-1.5">
            <Plus className="w-4 h-4"/>New Request
          </button>
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatCard label="New"        value={newCount}      icon={MessageSquare} color="blue"   loading={isLoading}/>
        <StatCard label="In Progress" value={inProgCount}  icon={Activity}      color="amber"  loading={isLoading}/>
        <StatCard label="Resolved"   value={resolvedCount} icon={CheckCircle}   color="emerald" loading={isLoading}/>
        <StatCard label="Emergency"  value={emergCount}    icon={AlertTriangle} color={emergCount>0?'red':'emerald'} loading={isLoading}/>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 p-3">
        <div className="flex flex-wrap gap-2 items-center">
          <div className="relative">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-gray-400"/>
            <input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search SR# or title…"
              className="pl-9 pr-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500 w-48"/>
            {search && <button onClick={()=>setSearch('')} aria-label="Clear search" className="absolute right-2 top-1/2 -translate-y-1/2"><X className="w-3.5 h-3.5 text-gray-400"/></button>}
          </div>
          {[
            ['All Statuses',   STATUSES,   status,   setStatus,   s=>s.replace('-',' ')],
            ['All Priorities', PRIORITIES, priority, setPriority, p=>p],
          ].map(([ph,opts,val,setter,fmt],i)=>(
            <select key={i} value={val} onChange={e=>setter(e.target.value)} aria-label={ph}
              className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
              <option value="">{ph}</option>
              {opts.map(o=><option key={o} value={o}>{fmt(o)}</option>)}
            </select>
          ))}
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
          <span className="text-sm text-gray-500 ml-auto">{total.toLocaleString()} results</span>
        </div>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 overflow-hidden">
        <div className="overflow-x-auto" role="region" aria-live="polite" aria-label="Table results">
          <table className="w-full">
            <thead className="bg-gray-50 dark:bg-slate-700 border-b border-gray-200 dark:border-slate-700">
              <tr>
                {[['sr_number','SR #'],['title','Title'],['priority','Priority'],
                  ['status','Status'],['submitted_by','Submitter'],['building','Building'],
                  ['assigned','Assigned To'],['created_at','Submitted']].map(([f,l])=>(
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
              {isLoading ? Array.from({length:8},(_,i)=>(
                <tr key={i}>{Array.from({length:9},(_,j)=><td key={j} className="px-4 py-3"><div className="h-4 bg-gray-200 dark:bg-slate-700 rounded animate-pulse"/></td>)}</tr>
              )) : srs.length===0 ? (
                <tr><td colSpan={9} className="py-16 text-center">
                  <MessageSquare className="w-10 h-10 text-gray-300 mx-auto mb-3"/>
                  <p className="text-gray-500 font-medium">No service requests found</p>
                  <p className="text-xs text-gray-400 mt-1">{hasFilters ? 'Try adjusting or clearing your filters' : 'Staff can submit service requests using the New button above'}</p>
                  {!hasFilters && <button onClick={()=>{setForm(EMPTY);setShowCreate(true);}} className="mt-3 px-4 py-1.5 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700">Create First Request</button>}
                </td></tr>
              ) : srs.map(sr=>(
                <tr key={sr.id}
                  className={`hover:bg-gray-50 dark:hover:bg-slate-700/40 transition-colors ${sr.priority==='emergency'?'bg-red-50/30 dark:bg-red-900/10':''}`}>
                  <td className="px-4 py-3 cursor-pointer" role="button" tabIndex={0} aria-label={`View request ${sr.sr_number}`}
                    onClick={()=>setSelected(sr)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();setSelected(sr);}}}>
                    <span className="font-mono text-xs font-bold text-blue-600 dark:text-blue-400">{sr.sr_number}</span>
                    {sr.priority==='emergency' && <span className="ml-1.5 text-[10px] font-bold text-red-600 bg-red-100 dark:bg-red-900/40 px-1.5 py-0.5 rounded">EMERGENCY</span>}
                  </td>
                  <td className="px-4 py-3 cursor-pointer max-w-[180px]" onClick={()=>setSelected(sr)}>
                    <p className="text-sm font-medium text-gray-900 dark:text-white truncate">{sr.title}</p>
                  </td>
                  <td className="px-4 py-3"><Badge variant={priorityColor(sr.priority)} size="sm">{sr.priority}</Badge></td>
                  <td className="px-4 py-3"><Badge variant={statusColor(sr.status)} size="sm">{sr.status.replace('-',' ')}</Badge></td>
                  <td className="px-4 py-3 text-xs text-gray-500 dark:text-slate-400">{sr.submitted_by||'—'}</td>
                  <td className="px-4 py-3 text-xs text-gray-500 dark:text-slate-400 max-w-[100px] truncate">{sr.building_name||'—'}</td>
                  <td className="px-4 py-3 text-xs">
                    {sr.assigned_to_name
                      ? <span className="text-gray-700 dark:text-slate-300">{sr.assigned_to_name}</span>
                      : <span className="text-amber-500 font-medium">Unassigned</span>}
                  </td>
                  <td className="px-4 py-3 text-xs text-gray-500">{new Date(sr.created_at).toLocaleDateString()}</td>
                  <td className="px-4 py-3">
                    <div className="flex gap-1">
                      <button onClick={()=>setSelected(sr)} aria-label="View request" className="p-1.5 hover:bg-blue-50 dark:hover:bg-blue-900/30 rounded text-blue-500"><Eye className="w-3.5 h-3.5"/></button>
                      <button onClick={()=>openEdit(sr)} aria-label="Edit request" className="p-1.5 hover:bg-gray-100 dark:hover:bg-slate-600 rounded text-gray-500"><Edit className="w-3.5 h-3.5"/></button>
                      <button onClick={()=>setDeleteItem(sr)} aria-label="Delete request" className="p-1.5 hover:bg-red-50 dark:hover:bg-red-900/30 rounded text-red-500"><Trash2 className="w-3.5 h-3.5"/></button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Pagination total={total} page={page} perPage={25} onPageChange={setPage}/>
      </div>

      <Modal isOpen={!!selected} onClose={()=>setSelected(null)}
        title={selected?`${selected.sr_number} — ${selected.title}`:'Request Detail'} size="xl">
        {selected && (
          <SRDetail
            sr={selected}
            onEdit={()=>{ openEdit(selected); setSelected(null); }}
            onDelete={()=>{ setDeleteItem(selected); setSelected(null); }}
            onStatusChange={(id,status)=>statusM.mutate({id,status})}
            onConvert={id=>convertM.mutate(id)}
            statusM={statusM}
            convertM={convertM}
          />
        )}
      </Modal>

      <Modal isOpen={showCreate||!!editItem} onClose={()=>{setShowCreate(false);setEditItem(null);setForm({...EMPTY});}}
        title={editItem?`Edit ${editItem.sr_number}`:'New Service Request'} size="lg">
        <div className="grid grid-cols-2 gap-4">
          <div className="col-span-2">
            <FormField label="Title" value={form.title} onChange={v=>setForm(p=>({...p,title:v}))} required name="srt" placeholder="Brief description of the issue"/>
          </div>
          <FormField label="Priority"    value={form.priority}    onChange={v=>setForm(p=>({...p,priority:v}))}    type="select" options={PRIORITIES} name="srp"/>
          <FormField label="Submitted By" value={form.submitted_by} onChange={v=>setForm(p=>({...p,submitted_by:v}))} name="srsub" placeholder="Name or employee ID"/>
          <FormField label="Building"    value={form.building_id} onChange={v=>setForm(p=>({...p,building_id:v}))} type="select" options={buildings.map(b=>({value:b.id,label:b.name}))} name="srbldg"/>
          <FormField label="Location"    value={form.location}    onChange={v=>setForm(p=>({...p,location:v}))}    placeholder="Room 201, Lab B" name="srloc"/>
          {editItem && (
            <FormField label="Status" value={form.status||'new'} onChange={v=>setForm(p=>({...p,status:v}))}
              type="select" options={STATUSES.map(s=>({value:s,label:s.replace('-',' ')}))} name="srstatus"/>
          )}
          <div className="col-span-2">
            <FormField label="Description" value={form.description} onChange={v=>setForm(p=>({...p,description:v}))} type="textarea" name="srdesc" placeholder="Provide as much detail as possible about the issue"/>
          </div>
          <div className="col-span-2">
            <FormField label="Notes" value={form.notes} onChange={v=>setForm(p=>({...p,notes:v}))} type="textarea" name="srnotes"/>
          </div>
        </div>
        <div className="flex justify-end gap-3 pt-5 mt-2 border-t border-gray-200 dark:border-slate-700">
          <button onClick={()=>{setShowCreate(false);setEditItem(null);}} className="px-4 py-2 text-sm border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700">Cancel</button>
          <button onClick={handleSave} disabled={!form.title||createM.isPending||editM.isPending}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50">
            {editItem?'Save Changes':'Submit Request'}
          </button>
        </div>
      </Modal>

      <ConfirmDialog isOpen={!!deleteItem} onClose={()=>setDeleteItem(null)}
        onConfirm={()=>deleteM.mutate(deleteItem?.id)}
        title="Delete Service Request"
        message={`Delete ${deleteItem?.sr_number}? This cannot be undone.`}/>
    </div>
  );
}
