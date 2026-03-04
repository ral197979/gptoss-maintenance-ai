import { useState, useEffect } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Plus, Edit, Trash2, Eye, Play, Download,
  Calendar, CheckCircle, AlertTriangle, Activity,
  Search, X, ChevronUp, ChevronDown, Clock, Wrench
} from 'lucide-react';
import { pmSchedulesApi, assetsApi } from '../../api/client';
import { Badge, Modal, ConfirmDialog, FormField, Pagination, StatCard, ProgressBar } from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';

const TRIGGERS   = ['time', 'meter', 'condition'];
const FREQS      = ['7d','14d','30d','60d','90d','180d','365d'];
const FREQ_LABEL = { '7d':'Weekly','14d':'Bi-weekly','30d':'Monthly','60d':'Every 2 months',
                     '90d':'Quarterly','180d':'Semi-annual','365d':'Annual' };
const EMPTY = {
  name:'', asset_id:'', trigger_type:'time', frequency:'30d',
  estimated_hours:'', next_due_date:'', notes:'', status:'active',
  description:'', assigned_to:''
};

const SortIcon = ({ field, sort, dir }) =>
  sort===field
    ? dir==='asc' ? <ChevronUp className="w-3 h-3 ml-0.5"/> : <ChevronDown className="w-3 h-3 ml-0.5"/>
    : <ChevronUp className="w-3 h-3 ml-0.5 opacity-20"/>;

const complianceColor = v => v >= 90 ? 'emerald' : v >= 70 ? 'blue' : 'amber';

// ── PM Detail tabs ─────────────────────────────────────────────
const PMDetail = ({ pm, onEdit, onDelete, onTrigger, triggerM }) => {
  const [tab, setTab] = useState('details');
  const isOverdue = pm.next_due_date && new Date(pm.next_due_date) < new Date() && pm.status === 'active';
  const daysUntil = pm.next_due_date
    ? Math.ceil((new Date(pm.next_due_date) - new Date()) / 86400000)
    : null;

  return (
    <div className="space-y-4">
      {/* Header strip */}
      <div className="flex items-start justify-between">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <Badge variant={pm.status==='active'?'success':pm.status==='paused'?'warning':'default'} size="sm">
              {pm.status}
            </Badge>
            <Badge variant="default" size="sm">{FREQ_LABEL[pm.frequency] || pm.frequency}</Badge>
            <Badge variant="default" size="sm">{pm.trigger_type}</Badge>
          </div>
          <h3 className="font-bold text-gray-900 dark:text-white">{pm.name}</h3>
          <p className="text-sm text-gray-500 dark:text-slate-400">{pm.asset_tag} — {pm.asset_name}</p>
        </div>
        <div className="text-right">
          <p className="text-xs text-gray-500">Compliance</p>
          <p className={`text-2xl font-bold ${pm.compliance>=90?'text-emerald-600':pm.compliance>=70?'text-blue-600':'text-amber-600'}`}>
            {pm.compliance || 0}%
          </p>
        </div>
      </div>

      {/* Due status */}
      {daysUntil !== null && (
        <div className={`p-3 rounded-lg flex items-center gap-3 ${
          isOverdue
            ? 'bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800'
            : daysUntil <= 7
            ? 'bg-amber-50 dark:bg-amber-900/20 border border-amber-200 dark:border-amber-800'
            : 'bg-emerald-50 dark:bg-emerald-900/20 border border-emerald-200 dark:border-emerald-800'
        }`}>
          <Clock className={`w-5 h-5 flex-shrink-0 ${isOverdue?'text-red-500':daysUntil<=7?'text-amber-500':'text-emerald-500'}`}/>
          <div>
            <p className={`text-sm font-semibold ${isOverdue?'text-red-700 dark:text-red-300':daysUntil<=7?'text-amber-700 dark:text-amber-300':'text-emerald-700 dark:text-emerald-300'}`}>
              {isOverdue
                ? `Overdue by ${Math.abs(daysUntil)} day${Math.abs(daysUntil)!==1?'s':''}`
                : daysUntil === 0 ? 'Due today'
                : `Due in ${daysUntil} day${daysUntil!==1?'s':''}`}
            </p>
            <p className="text-xs text-gray-500 dark:text-slate-400">Next due: {pm.next_due_date}</p>
          </div>
        </div>
      )}

      {/* Stats row */}
      <div className="grid grid-cols-3 gap-3">
        {[
          ['WOs Generated', pm.wo_generated || 0],
          ['Est. Hours',    pm.estimated_hours || '—'],
          ['Last Triggered',pm.last_triggered ? new Date(pm.last_triggered).toLocaleDateString() : 'Never'],
        ].map(([k,v]) => (
          <div key={k} className="bg-gray-50 dark:bg-slate-700 rounded-lg p-3 text-center">
            <p className="text-xs text-gray-500 dark:text-slate-400">{k}</p>
            <p className="text-lg font-bold text-gray-900 dark:text-white mt-0.5">{v}</p>
          </div>
        ))}
      </div>

      {/* Compliance bar */}
      <div className="bg-gray-50 dark:bg-slate-700 rounded-lg p-3">
        <div className="flex justify-between text-sm mb-2">
          <span className="font-medium text-gray-700 dark:text-slate-300">Compliance Rate</span>
          <span className={`font-bold ${complianceColor(pm.compliance||0)==='emerald'?'text-emerald-600':complianceColor(pm.compliance||0)==='blue'?'text-blue-600':'text-amber-600'}`}>
            {pm.compliance || 0}%
          </span>
        </div>
        <ProgressBar value={pm.compliance || 0} color={complianceColor(pm.compliance || 0)} showLabel={false}/>
      </div>

      {/* Tabs */}
      <div className="flex border-b border-gray-200 dark:border-slate-700">
        {['details','job plan'].map(t => (
          <button key={t} onClick={() => setTab(t)}
            className={`px-4 py-2.5 text-sm font-medium capitalize border-b-2 transition-colors ${
              tab===t ? 'border-blue-500 text-blue-600 dark:text-blue-400'
                      : 'border-transparent text-gray-500 hover:text-gray-700 dark:hover:text-slate-300'
            }`}>{t}</button>
        ))}
      </div>

      {tab==='details' && (
        <div className="grid grid-cols-2 gap-x-8 text-sm">
          {[
            ['Asset Tag',    pm.asset_tag],
            ['Asset Name',   pm.asset_name],
            ['Trigger Type', pm.trigger_type],
            ['Frequency',    FREQ_LABEL[pm.frequency]||pm.frequency],
            ['Est. Hours',   pm.estimated_hours],
            ['Status',       pm.status],
            ['Assigned To',  pm.assigned_to||'Unassigned'],
            ['Next Due',     pm.next_due_date],
          ].map(([k,v]) => (
            <div key={k} className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
              <span className="text-gray-500">{k}</span>
              <span className="font-medium text-gray-900 dark:text-white">{v||'—'}</span>
            </div>
          ))}
          {pm.description && (
            <div className="col-span-2 mt-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg text-xs">
              <h3 className="font-semibold text-gray-700 dark:text-slate-200 mb-1 text-sm">Description</h3>
              <p className="text-gray-600 dark:text-slate-300">{pm.description}</p>
            </div>
          )}
          {pm.notes && (
            <div className="col-span-2 mt-2 p-3 bg-amber-50 dark:bg-amber-900/20 border border-amber-200 dark:border-amber-800 rounded-lg text-xs">
              <p className="text-amber-800 dark:text-amber-200">{pm.notes}</p>
            </div>
          )}
        </div>
      )}

      {tab==='job plan' && (
        <PMJobPlan pm={pm} />
      )}

      {/* Actions */}
      <div className="flex gap-2 pt-3 border-t border-gray-200 dark:border-slate-700 flex-wrap">
        {pm.status === 'active' && (
          <button onClick={() => onTrigger(pm.id)} disabled={triggerM.isPending}
            className="px-3 py-2 text-sm bg-emerald-600 text-white rounded-lg hover:bg-emerald-700 disabled:opacity-50 flex items-center gap-1.5">
            <Play className="w-4 h-4"/>Trigger WO Now
          </button>
        )}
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

// ── PM Job Plan ────────────────────────────────────────────────
const STEP_TYPES = ['task', 'safety', 'tool', 'part'];
const STEP_TYPE_COLORS = {
  task:   'bg-blue-100 text-blue-700 dark:bg-blue-900/30 dark:text-blue-300',
  safety: 'bg-red-100 text-red-700 dark:bg-red-900/30 dark:text-red-300',
  tool:   'bg-amber-100 text-amber-700 dark:bg-amber-900/30 dark:text-amber-300',
  part:   'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/30 dark:text-emerald-300',
};

const PMJobPlan = ({ pm }) => {
  const storageKey = `fhp_pm_jobplan_${pm?.id}`;
  const toast = useToast();
  const [steps, setSteps] = useState(() => {
    try { return JSON.parse(localStorage.getItem(storageKey) || 'null') || []; } catch { return []; }
  });
  const [newStep, setNewStep] = useState({ label: '', type: 'task' });

  const save = (next) => {
    setSteps(next);
    try { localStorage.setItem(storageKey, JSON.stringify(next)); } catch { /* intentionally empty */ }
  };

  const addStep = () => {
    if (!newStep.label.trim()) return;
    save([...steps, { id: Date.now(), ...newStep, label: newStep.label.trim() }]);
    setNewStep({ label: '', type: 'task' });
    toast('Step added', 'success');
  };
  const removeStep = (id) => save(steps.filter(s => s.id !== id));
  const moveUp = (i) => { if (i === 0) return; const n = [...steps]; [n[i-1],n[i]]=[n[i],n[i-1]]; save(n); };
  const moveDown = (i) => { if (i === steps.length-1) return; const n=[...steps]; [n[i],n[i+1]]=[n[i+1],n[i]]; save(n); };

  const byType = (t) => steps.filter(s => s.type === t);

  return (
    <div className="space-y-4">
      {pm.description && (
        <div className="p-3 bg-gray-50 dark:bg-slate-700 rounded-lg">
          <p className="text-xs font-semibold text-gray-500 dark:text-slate-400 uppercase tracking-wider mb-1">Schedule Notes</p>
          <p className="text-sm text-gray-700 dark:text-slate-300">{pm.description}</p>
        </div>
      )}

      {/* Summary pills */}
      <div className="flex flex-wrap gap-2">
        {STEP_TYPES.map(t => (
          <span key={t} className={`text-xs px-2 py-0.5 rounded-full font-medium capitalize ${STEP_TYPE_COLORS[t]}`}>
            {byType(t).length} {t}{byType(t).length !== 1 ? 's' : ''}
          </span>
        ))}
      </div>

      {/* Step list */}
      {steps.length === 0 ? (
        <p className="text-sm text-gray-400 text-center py-4">No steps yet — add your first step below</p>
      ) : (
        <ol className="space-y-1">
          {steps.map((step, i) => (
            <li key={step.id} className="flex items-center gap-2 p-2.5 bg-gray-50 dark:bg-slate-700 rounded-lg group">
              <span className="text-xs text-gray-400 w-5 text-center flex-shrink-0">{i+1}</span>
              <span className={`text-[10px] px-1.5 py-0.5 rounded font-semibold uppercase flex-shrink-0 ${STEP_TYPE_COLORS[step.type]}`}>{step.type}</span>
              <span className="flex-1 text-sm text-gray-800 dark:text-slate-200">{step.label}</span>
              <div className="flex gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
                <button onClick={() => moveUp(i)} disabled={i===0} className="p-0.5 text-gray-400 hover:text-gray-600 disabled:opacity-20" aria-label="Move up"><ChevronUp className="w-3.5 h-3.5"/></button>
                <button onClick={() => moveDown(i)} disabled={i===steps.length-1} className="p-0.5 text-gray-400 hover:text-gray-600 disabled:opacity-20" aria-label="Move down"><ChevronDown className="w-3.5 h-3.5"/></button>
                <button onClick={() => removeStep(step.id)} className="p-0.5 text-gray-300 hover:text-red-500" aria-label="Remove step"><X className="w-3.5 h-3.5"/></button>
              </div>
            </li>
          ))}
        </ol>
      )}

      {/* Add step */}
      <div className="flex gap-2 pt-1 border-t border-gray-100 dark:border-slate-700">
        <select value={newStep.type} onChange={e => setNewStep(p => ({...p, type: e.target.value}))}
          className="px-2 py-1.5 text-xs border border-gray-200 dark:border-slate-600 rounded-lg bg-white dark:bg-slate-800 dark:text-white capitalize">
          {STEP_TYPES.map(t => <option key={t} value={t}>{t}</option>)}
        </select>
        <input value={newStep.label} onChange={e => setNewStep(p => ({...p, label: e.target.value}))}
          onKeyDown={e => e.key === 'Enter' && addStep()}
          placeholder="Describe the step…"
          aria-label="New job plan step"
          className="flex-1 px-3 py-1.5 text-sm border border-gray-200 dark:border-slate-600 rounded-lg bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500" />
        <button onClick={addStep} disabled={!newStep.label.trim()}
          className="px-3 py-1.5 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50">Add</button>
      </div>
    </div>
  );
};

// ── Main page ─────────────────────────────────────────────────
export default function PMSchedulesPage() {
  const qc    = useQueryClient();
  const toast = useToast();

  const [page,    setPage]    = useState(1);
  const [search,  setSearch]  = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [status,  setStatus]  = useState('');
  const [sort,    setSort]    = useState('next_due_date');
  const [dir,     setDir]     = useState('asc');

  const [selected,   setSelected]   = useState(null);
  const [showCreate, setShowCreate] = useState(false);
  const [editItem,   setEditItem]   = useState(null);
  const [deleteItem, setDeleteItem] = useState(null);
  const [form,       setForm]       = useState({ ...EMPTY });

  useEffect(() => {
    const t = setTimeout(() => setDebouncedSearch(search), 350);
    return () => clearTimeout(t);
  }, [search]);
  useEffect(() => setPage(1), [debouncedSearch, status]);

  const { data, isLoading } = useQuery({
    queryKey: ['pmschedules', { page, search: debouncedSearch, status, sort, dir }],
    queryFn: () => pmSchedulesApi.list({ page, limit: 25, search: debouncedSearch, status, sort, dir }).then(r => r.data),
    keepPreviousData: true,
  });
  const { data: assetsData } = useQuery({
    queryKey: ['assets-list'],
    queryFn: () => assetsApi.list({ page: 1, limit: 500 }).then(r => r.data),
  });
  const assets = assetsData?.data || [];

  const createM = useMutation({
    mutationFn: pmSchedulesApi.create,
    onSuccess: r => { qc.invalidateQueries(['pmschedules']); toast(`${r.data.pm_number || 'PM'} created`, 'success'); setShowCreate(false); setForm({ ...EMPTY }); },
    onError: e => toast(e.response?.data?.error || 'Failed', 'error'),
  });
  const editM = useMutation({
    mutationFn: ({ id, data }) => pmSchedulesApi.update(id, data),
    onSuccess: () => { qc.invalidateQueries(['pmschedules']); toast('Updated', 'success'); setEditItem(null); },
    onError: e => toast(e.response?.data?.error || 'Failed', 'error'),
  });
  const deleteM = useMutation({
    mutationFn: pmSchedulesApi.delete,
    onSuccess: () => { qc.invalidateQueries(['pmschedules']); toast('Deleted', 'info'); setDeleteItem(null); setSelected(null); },
    onError: () => toast('Failed', 'error'),
  });
  const triggerM = useMutation({
    mutationFn: pmSchedulesApi.trigger,
    onSuccess: r => { qc.invalidateQueries(['pmschedules']); toast(`Work order ${r.data.wo_number || ''} generated`, 'success'); setSelected(null); },
    onError: () => toast('Failed to trigger', 'error'),
  });

  const openEdit = pm => { setForm({ ...EMPTY, ...pm, asset_id: pm.asset_id || '' }); setEditItem(pm); };
  const handleSave = () => {
    if (!form.name.trim()) return toast('Name is required', 'error');
    if (editItem) editM.mutate({ id: editItem.id, data: form });
    else          createM.mutate(form);
  };
  const handleSort = f => { if (sort===f) setDir(d=>d==='asc'?'desc':'asc'); else { setSort(f); setDir('asc'); } setPage(1); };

  const exportCSV = () => {
    const rows = pms;
    if (!rows.length) return;
    const keys = ['name','asset_tag','trigger_type','frequency','next_due_date','compliance','wo_generated','status'];
    const csv = [keys.join(','),...rows.map(r=>keys.map(k=>JSON.stringify(r[k]??'')).join(','))].join('\n');
    const url = URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
    Object.assign(document.createElement('a'),{href:url,download:'pm-schedules.csv'}).click();
    URL.revokeObjectURL(url);
    toast(`Exported ${rows.length} schedules`, 'success');
  };

  const pms    = data?.data  || [];
  const total  = data?.total || 0;
  const active = pms.filter(p => p.status==='active').length;
  const overdue= pms.filter(p => p.next_due_date && new Date(p.next_due_date)<new Date() && p.status==='active').length;
  const avgComp= pms.length ? Math.round(pms.reduce((a,p)=>a+Number(p.compliance||0),0)/pms.length) : 0;
  const woGen  = pms.reduce((a,p)=>a+Number(p.wo_generated||0),0);

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-white">PM Schedules</h1>
          <p className="text-sm text-gray-500 dark:text-slate-400">{total} preventive maintenance schedules · automated work order generation</p>
        </div>
        <div className="flex gap-2">
          <button onClick={exportCSV} className="px-3 py-2 text-sm bg-white dark:bg-slate-700 border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 flex items-center gap-1.5 text-gray-700 dark:text-slate-300">
            <Download className="w-4 h-4"/>Export
          </button>
          <button onClick={() => { setForm({ ...EMPTY }); setShowCreate(true); }}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 flex items-center gap-1.5">
            <Plus className="w-4 h-4"/>New Schedule
          </button>
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatCard label="Active"        value={active}   icon={Activity}      color="emerald" loading={isLoading}/>
        <StatCard label="Overdue"       value={overdue}  icon={AlertTriangle} color={overdue>0?'red':'emerald'} loading={isLoading}/>
        <StatCard label="Avg Compliance" value={`${avgComp}%`} icon={CheckCircle} color={avgComp>=90?'emerald':avgComp>=70?'blue':'amber'} loading={isLoading}/>
        <StatCard label="WOs Generated" value={woGen}    icon={Wrench}        color="blue"    loading={isLoading}/>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 p-3">
        <div className="flex flex-wrap gap-2 items-center">
          <div className="relative">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-gray-400"/>
            <input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search schedules…"
              className="pl-9 pr-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500 w-48"/>
            {search && <button onClick={()=>setSearch('')} aria-label="Clear search" className="absolute right-2 top-1/2 -translate-y-1/2"><X className="w-3.5 h-3.5 text-gray-400"/></button>}
          </div>
          <select value={status} onChange={e=>setStatus(e.target.value)}
            aria-label="Filter by status"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Statuses</option>
            <option value="active">Active</option>
            <option value="paused">Paused</option>
            <option value="inactive">Inactive</option>
          </select>
          <span className="text-sm text-gray-500 ml-auto">{total} schedules</span>
        </div>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 overflow-hidden">
        <div className="overflow-x-auto" role="region" aria-live="polite" aria-label="Table results">
          <table className="w-full">
            <thead className="bg-gray-50 dark:bg-slate-700 border-b border-gray-200 dark:border-slate-700">
              <tr>
                {[['name','Name'],['asset','Asset'],['trigger_type','Trigger'],
                  ['frequency','Frequency'],['next_due_date','Next Due'],
                  ['compliance','Compliance'],['wo_generated','WOs Gen.'],['status','Status']].map(([f,l])=>(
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
              )) : pms.length===0 ? (
                <tr><td colSpan={9} className="py-16 text-center">
                  <Calendar className="w-10 h-10 text-gray-300 mx-auto mb-3"/>
                  <p className="text-gray-500 font-medium">{(search||status) ? 'No PM schedules match your filters' : 'No PM schedules'}</p>
                  <p className="text-xs text-gray-400 mt-1">{(search||status) ? 'Try adjusting or clearing your filters' : 'Create schedules to automate preventive maintenance work orders'}</p>
                  {!(search||status) && <button onClick={()=>{setForm({...EMPTY});setShowCreate(true);}} className="mt-3 px-4 py-1.5 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700">Create First Schedule</button>}
                </td></tr>
              ) : pms.map(pm => {
                const isOverdueRow = pm.next_due_date && new Date(pm.next_due_date)<new Date() && pm.status==='active';
                return (
                  <tr key={pm.id} className={`hover:bg-gray-50 dark:hover:bg-slate-700/40 transition-colors ${isOverdueRow?'bg-red-50/20 dark:bg-red-900/5':''}`}>
                    <td className="px-4 py-3 cursor-pointer" onClick={()=>setSelected(pm)}>
                      <p className="text-sm font-semibold text-gray-900 dark:text-white">{pm.name}</p>
                      {pm.description && <p className="text-xs text-gray-400 truncate max-w-[160px]">{pm.description}</p>}
                    </td>
                    <td className="px-4 py-3">
                      <p className="text-xs font-mono font-bold text-blue-600 dark:text-blue-400">{pm.asset_tag||'—'}</p>
                      <p className="text-xs text-gray-400 truncate max-w-[100px]">{pm.asset_name||''}</p>
                    </td>
                    <td className="px-4 py-3"><Badge variant="default" size="sm">{pm.trigger_type}</Badge></td>
                    <td className="px-4 py-3 text-xs text-gray-600 dark:text-slate-400">{FREQ_LABEL[pm.frequency]||pm.frequency}</td>
                    <td className={`px-4 py-3 text-xs font-medium whitespace-nowrap ${isOverdueRow?'text-red-600':'text-gray-500 dark:text-slate-400'}`}>
                      {pm.next_due_date||'—'}{isOverdueRow&&<span className="text-red-600 ml-1 font-semibold" title="Overdue">Overdue</span>}
                    </td>
                    <td className="px-4 py-3 w-28">
                      <ProgressBar value={pm.compliance||0} color={complianceColor(pm.compliance||0)} size="sm" showLabel={false}/>
                      <p className="text-[10px] text-gray-400 mt-0.5">{pm.compliance||0}%</p>
                    </td>
                    <td className="px-4 py-3 text-sm font-bold text-gray-700 dark:text-slate-300 text-center">{pm.wo_generated||0}</td>
                    <td className="px-4 py-3">
                      <Badge variant={pm.status==='active'?'success':pm.status==='paused'?'warning':'default'} size="sm">{pm.status}</Badge>
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex gap-1">
                        {pm.status==='active' && (
                          <button onClick={()=>triggerM.mutate(pm.id)} disabled={triggerM.isPending}
                            className="p-1.5 hover:bg-emerald-50 dark:hover:bg-emerald-900/30 rounded text-emerald-600" aria-label="Trigger work order" title="Trigger WO now">
                            <Play className="w-3.5 h-3.5"/>
                          </button>
                        )}
                        <button onClick={()=>setSelected(pm)} aria-label="View schedule" className="p-1.5 hover:bg-blue-50 dark:hover:bg-blue-900/30 rounded text-blue-500"><Eye className="w-3.5 h-3.5"/></button>
                        <button onClick={()=>openEdit(pm)} aria-label="Edit schedule" className="p-1.5 hover:bg-gray-100 dark:hover:bg-slate-600 rounded text-gray-500"><Edit className="w-3.5 h-3.5"/></button>
                        <button onClick={()=>setDeleteItem(pm)} aria-label="Delete schedule" className="p-1.5 hover:bg-red-50 dark:hover:bg-red-900/30 rounded text-red-500"><Trash2 className="w-3.5 h-3.5"/></button>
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

      <Modal isOpen={!!selected} onClose={()=>setSelected(null)} title={selected?.name||'PM Detail'} size="xl">
        {selected && (
          <PMDetail
            pm={selected}
            onEdit={() => { openEdit(selected); setSelected(null); }}
            onDelete={() => { setDeleteItem(selected); setSelected(null); }}
            onTrigger={id => triggerM.mutate(id)}
            triggerM={triggerM}
          />
        )}
      </Modal>

      <Modal isOpen={showCreate||!!editItem} onClose={()=>{setShowCreate(false);setEditItem(null);setForm({...EMPTY});}}
        title={editItem?`Edit: ${editItem.name}`:'New PM Schedule'} size="xl">
        <div className="grid grid-cols-2 gap-4">
          <div className="col-span-2">
            <FormField label="Schedule Name" value={form.name} onChange={v=>setForm(p=>({...p,name:v}))} required name="pmname" placeholder="HVAC Filter Replacement — Building A"/>
          </div>
          <FormField label="Asset" value={form.asset_id} onChange={v=>setForm(p=>({...p,asset_id:v}))}
            type="select" options={[{value:'',label:'— Select asset —'},...assets.map(a=>({value:a.id,label:`${a.asset_tag} — ${a.name}`}))]} name="pmasset"/>
          <FormField label="Status" value={form.status} onChange={v=>setForm(p=>({...p,status:v}))}
            type="select" options={['active','paused','inactive'].map(s=>({value:s,label:s}))} name="pmstatus"/>
          <FormField label="Trigger Type" value={form.trigger_type} onChange={v=>setForm(p=>({...p,trigger_type:v}))}
            type="select" options={TRIGGERS} name="pmtrigger"/>
          <FormField label="Frequency" value={form.frequency} onChange={v=>setForm(p=>({...p,frequency:v}))}
            type="select" options={FREQS.map(f=>({value:f,label:FREQ_LABEL[f]}))} name="pmfreq"/>
          <FormField label="Est. Hours" value={form.estimated_hours} onChange={v=>setForm(p=>({...p,estimated_hours:v}))} type="number" name="pmhrs" placeholder="2"/>
          <FormField label="Next Due Date" value={form.next_due_date} onChange={v=>setForm(p=>({...p,next_due_date:v}))} type="date" name="pmnext"/>
          <FormField label="Assigned To" value={form.assigned_to} onChange={v=>setForm(p=>({...p,assigned_to:v}))} name="pmassign" placeholder="Technician name or ID"/>
          <div className="col-span-2"><FormField label="Description / Job Plan Summary" value={form.description} onChange={v=>setForm(p=>({...p,description:v}))} type="textarea" name="pmdesc" placeholder="Describe the work steps required for this PM"/></div>
          <div className="col-span-2"><FormField label="Notes" value={form.notes} onChange={v=>setForm(p=>({...p,notes:v}))} type="textarea" name="pmnotes"/></div>
        </div>
        <div className="flex justify-end gap-3 pt-5 mt-2 border-t border-gray-200 dark:border-slate-700">
          <button onClick={()=>{setShowCreate(false);setEditItem(null);}} className="px-4 py-2 text-sm border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700">Cancel</button>
          <button onClick={handleSave} disabled={!form.name||createM.isPending||editM.isPending}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50">
            {editItem?'Save Changes':'Create Schedule'}
          </button>
        </div>
      </Modal>

      <ConfirmDialog isOpen={!!deleteItem} onClose={()=>setDeleteItem(null)}
        onConfirm={()=>deleteM.mutate(deleteItem?.id)}
        title="Delete PM Schedule"
        message={`Delete "${deleteItem?.name}"? All associated work order history will remain but this schedule will no longer trigger new WOs.`}/>
    </div>
  );
}
