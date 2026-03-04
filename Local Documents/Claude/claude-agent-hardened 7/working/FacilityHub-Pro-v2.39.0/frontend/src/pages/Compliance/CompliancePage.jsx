import { useState, useEffect } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Shield, AlertTriangle, CheckCircle, Clock, Edit,
  Download, Search, X, TrendingUp
} from 'lucide-react';
import { complianceApi, buildingsApi } from '../../api/client';
import { Badge, Modal, FormField, Pagination, StatCard, ProgressBar } from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';

const statusColor = s => ({ completed:'success', pending:'warning', overdue:'danger' })[s] || 'default';
const REGULATIONS = ['OSHA','EPA','NFPA','ADA','Local Fire Code','ASHRAE','Joint Commission','State Health','ISO 9001','Other'];
const _FREQS = ['Weekly','Monthly','Quarterly','Semi-Annual','Annual','As Needed'];

// ── Detail modal ──────────────────────────────────────────────
const ComplianceDetail = ({ item, onClose, onSave, saving }) => {
  const [form, setForm] = useState({
    status:           item.status || 'pending',
    score:            item.score  || '',
    findings:         item.findings || 0,
    last_inspection:  item.last_inspection  || '',
    next_inspection:  item.next_inspection  || '',
    inspector_name:   item.inspector_name   || '',
    corrective_action:item.corrective_action|| '',
    notes:            item.notes            || '',
  });
  const isOverdue = item.status === 'overdue' || (item.next_inspection && new Date(item.next_inspection) < new Date() && item.status !== 'completed');

  return (
    <div className="space-y-5">
      {/* Header strip */}
      <div className="flex items-start gap-4">
        <div className={`w-12 h-12 rounded-xl flex items-center justify-center flex-shrink-0 ${
          isOverdue ? 'bg-red-100 dark:bg-red-900/40' : item.status==='completed' ? 'bg-emerald-100 dark:bg-emerald-900/40' : 'bg-amber-100 dark:bg-amber-900/40'
        }`}>
          {isOverdue ? <AlertTriangle className="w-6 h-6 text-red-600"/> :
           item.status==='completed' ? <CheckCircle className="w-6 h-6 text-emerald-600"/> :
           <Clock className="w-6 h-6 text-amber-600"/>}
        </div>
        <div className="flex-1">
          <div className="flex items-center gap-2 mb-1">
            <Badge variant="default" size="sm">{item.regulation}</Badge>
            <Badge variant={statusColor(item.status)} size="sm">{item.status}</Badge>
            <Badge variant="default" size="sm">{item.frequency}</Badge>
          </div>
          <h3 className="font-bold text-gray-900 dark:text-white">{item.name}</h3>
          <p className="text-sm text-gray-500 dark:text-slate-400">{item.building_name} · {item.location || 'All areas'}</p>
        </div>
      </div>

      {/* Score display */}
      {item.score != null && (
        <div className="bg-gray-50 dark:bg-slate-700 rounded-xl p-4">
          <div className="flex items-center justify-between mb-2">
            <p className="text-sm font-medium text-gray-700 dark:text-slate-300">Compliance Score</p>
            <p className={`text-2xl font-bold ${item.score>=90?'text-emerald-600':item.score>=70?'text-amber-600':'text-red-600'}`}>{item.score}%</p>
          </div>
          <ProgressBar value={item.score} color={item.score>=90?'emerald':item.score>=70?'amber':'red'} size="sm" showLabel={false}/>
        </div>
      )}

      {/* Findings alert */}
      {item.findings > 0 && (
        <div role="alert" className="bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800 rounded-lg p-3 flex items-center gap-3">
          <AlertTriangle className="w-5 h-5 text-red-500 flex-shrink-0"/>
          <p className="text-sm text-red-700 dark:text-red-300">
            <strong>{item.findings} open finding{item.findings>1?'s':''}</strong> requiring corrective action
          </p>
        </div>
      )}

      <div className="grid grid-cols-2 gap-x-8 text-sm border-t border-gray-100 dark:border-slate-700 pt-4">
        {[
          ['Last Inspection',  item.last_inspection||'—'],
          ['Next Inspection',  item.next_inspection||'—'],
          ['Inspector',        item.inspector_name||'—'],
          ['Findings Count',   item.findings||0],
          ['Category',         item.category||'—'],
          ['Responsible Party',item.responsible_party||'—'],
        ].map(([k,v])=>(
          <div key={k} className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
            <span className="text-gray-500">{k}</span>
            <span className="font-medium text-gray-900 dark:text-white">{v}</span>
          </div>
        ))}
      </div>

      {item.description && (
        <div className="p-3 bg-gray-50 dark:bg-slate-700 rounded-lg text-sm">
          <p className="font-medium text-gray-700 dark:text-slate-200 mb-1">Requirements</p>
          <p className="text-gray-600 dark:text-slate-300 text-xs">{item.description}</p>
        </div>
      )}

      {/* Update section */}
      <div className="border-t border-gray-200 dark:border-slate-700 pt-4">
        <p className="text-sm font-bold text-gray-700 dark:text-slate-200 mb-3">Update Inspection Record</p>
        <div className="grid grid-cols-2 gap-3">
          <FormField label="Status" value={form.status} onChange={v=>setForm(p=>({...p,status:v}))}
            type="select" options={['pending','completed','overdue'].map(s=>({value:s,label:s}))} name="cstatus"/>
          <FormField label="Score (%)" value={form.score} onChange={v=>setForm(p=>({...p,score:v}))} type="number" name="cscore"/>
          <FormField label="Findings Count" value={String(form.findings)} onChange={v=>setForm(p=>({...p,findings:Number(v)||0}))} type="number" name="cfindings"/>
          <FormField label="Inspector Name" value={form.inspector_name} onChange={v=>setForm(p=>({...p,inspector_name:v}))} name="cinsp"/>
          <FormField label="Last Inspection" value={form.last_inspection} onChange={v=>setForm(p=>({...p,last_inspection:v}))} type="date" name="clast"/>
          <FormField label="Next Inspection" value={form.next_inspection} onChange={v=>setForm(p=>({...p,next_inspection:v}))} type="date" name="cnext"/>
          <div className="col-span-2">
            <FormField label="Corrective Action Required" value={form.corrective_action} onChange={v=>setForm(p=>({...p,corrective_action:v}))} type="textarea" name="cca"/>
          </div>
          <div className="col-span-2">
            <FormField label="Internal Notes" value={form.notes} onChange={v=>setForm(p=>({...p,notes:v}))} type="textarea" name="cnotes"/>
          </div>
        </div>
        <div className="flex justify-end gap-3 mt-4">
          <button onClick={onClose} className="px-4 py-2 text-sm border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700">Cancel</button>
          <button onClick={()=>onSave(item.id, form)} disabled={saving}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50">
            Save Inspection Record
          </button>
        </div>
      </div>
    </div>
  );
};

// ── Main page ─────────────────────────────────────────────────
export default function CompliancePage() {
  const qc    = useQueryClient();
  const toast = useToast();

  const [page,      setPage]     = useState(1);
  const [search,    setSearch]   = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [status,    setStatus]   = useState('');
  const [building,  setBuilding] = useState('');
  const [regulation,setRegulation]= useState('');
  const [selected,  setSelected] = useState(null);

  useEffect(() => {
    const t = setTimeout(() => setDebouncedSearch(search), 350);
    return () => clearTimeout(t);
  }, [search]);
  useEffect(() => setPage(1), [debouncedSearch, status, building, regulation]);

  const { data, isLoading } = useQuery({
    queryKey: ['compliance', { page, search: debouncedSearch, status, building, regulation }],
    queryFn: () => complianceApi.list({
      page, limit: 25, search: debouncedSearch,
      status, building, regulation,
    }).then(r => r.data),
    keepPreviousData: true,
  });
  const { data: buildings = [] } = useQuery({
    queryKey: ['buildings'],
    queryFn: () => buildingsApi.list().then(r => r.data),
  });

  const updateM = useMutation({
    mutationFn: ({ id, data }) => complianceApi.update(id, data),
    onSuccess: () => { qc.invalidateQueries(['compliance']); toast('Inspection record saved', 'success'); setSelected(null); },
    onError: () => toast('Failed to save', 'error'),
  });

  const exportCSV = () => {
    const rows = items;
    const keys = ['name','regulation','frequency','status','score','findings','last_inspection','next_inspection','building_name'];
    const csv = [keys.join(','),...rows.map(r=>keys.map(k=>JSON.stringify(r[k]??'')).join(','))].join('\n');
    const url = URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
    Object.assign(document.createElement('a'),{href:url,download:'compliance.csv'}).click();
    URL.revokeObjectURL(url);
    toast(`Exported ${rows.length} items`,'success');
  };

  const clearFilters = () => { setSearch(''); setStatus(''); setBuilding(''); setRegulation(''); };
  const hasFilters   = search || status || building || regulation;

  const items      = data?.data  || [];
  const total      = data?.total || 0;
  const completed  = items.filter(i=>i.status==='completed').length;
  const pending    = items.filter(i=>i.status==='pending').length;
  const overdue    = items.filter(i=>i.status==='overdue').length;
  const avgScore   = items.filter(i=>i.score!=null).length
    ? Math.round(items.filter(i=>i.score!=null).reduce((a,i)=>a+Number(i.score),0) / items.filter(i=>i.score!=null).length)
    : null;

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-white">Compliance</h1>
          <p className="text-sm text-gray-500 dark:text-slate-400">Regulatory inspection tracking across OSHA, EPA, NFPA, and local codes</p>
        </div>
        <button onClick={exportCSV}
          className="px-3 py-2 text-sm bg-white dark:bg-slate-700 border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 flex items-center gap-1.5 text-gray-700 dark:text-slate-300">
          <Download className="w-4 h-4"/>Export
        </button>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatCard label="Completed"  value={completed} icon={CheckCircle}  color="emerald" loading={isLoading}/>
        <StatCard label="Pending"    value={pending}   icon={Clock}        color="amber"   loading={isLoading}/>
        <StatCard label="Overdue"    value={overdue}   icon={AlertTriangle} color={overdue>0?'red':'emerald'} loading={isLoading}/>
        <StatCard label="Avg Score"  value={avgScore!=null?`${avgScore}%`:'—'} icon={TrendingUp} color={avgScore>=90?'emerald':avgScore>=70?'amber':'red'} loading={isLoading}/>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 p-3">
        <div className="flex flex-wrap gap-2 items-center">
          <div className="relative">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-gray-400"/>
            <input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search checklist…"
              className="pl-9 pr-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500 w-48"/>
            {search && <button onClick={()=>setSearch('')} aria-label="Clear search" className="absolute right-2 top-1/2 -translate-y-1/2"><X className="w-3.5 h-3.5 text-gray-400"/></button>}
          </div>
          <select value={status} onChange={e=>setStatus(e.target.value)} aria-label="Filter by status"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Statuses</option>
            <option value="completed">Completed</option>
            <option value="pending">Pending</option>
            <option value="overdue">Overdue</option>
          </select>
          <select value={regulation} onChange={e=>setRegulation(e.target.value)} aria-label="Filter by regulation"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Regulations</option>
            {REGULATIONS.map(r=><option key={r}>{r}</option>)}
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
          <span className="text-sm text-gray-500 ml-auto">{total} checklists</span>
        </div>
      </div>

      {/* Card grid */}
      {isLoading ? (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {Array.from({length:6},(_,i)=><div key={i} className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 h-40 animate-pulse"/>)}
        </div>
      ) : items.length===0 ? (
        <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 py-16 text-center">
          <Shield className="w-10 h-10 text-gray-300 mx-auto mb-3"/>
          <p className="text-gray-500 font-medium">No compliance items found</p>
          <p className="text-xs text-gray-400 mt-1">{hasFilters?'Adjust your filters':'Compliance items are seeded from your regulatory requirements'}</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {items.map(item => {
            const isOverdueItem = item.status==='overdue' || (item.next_inspection && new Date(item.next_inspection)<new Date() && item.status!=='completed');
            const daysUntil = item.next_inspection ? Math.ceil((new Date(item.next_inspection)-new Date())/86400000) : null;
            return (
              <div key={item.id}
                role="button"
                tabIndex={0}
                aria-label={`${item.name} — Status: ${item.status}${isOverdueItem ? ' — OVERDUE' : ''}${daysUntil != null ? ` — ${isOverdueItem ? Math.abs(daysUntil) + ' days overdue' : 'Next in ' + daysUntil + ' days'}` : ''}`}
                onKeyDown={e => (e.key === 'Enter' || e.key === ' ') && setSelected(item)}
                className={`bg-white dark:bg-slate-800 rounded-xl border-l-4 border border-gray-200 dark:border-slate-700 p-5 hover:shadow-md transition-all cursor-pointer
                  ${isOverdueItem ? 'border-l-red-500' : item.status==='completed' ? 'border-l-emerald-500' : 'border-l-amber-500'}`}
                onClick={() => setSelected(item)}>
                <div className="flex items-start justify-between mb-3">
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2 mb-1">
                      <Badge variant="default" size="sm">{item.regulation}</Badge>
                      <Badge variant={statusColor(item.status)} size="sm">{item.status}</Badge>
                      <Badge variant="default" size="sm">{item.frequency}</Badge>
                    </div>
                    <h3 className="font-bold text-gray-900 dark:text-white text-sm truncate">{item.name}</h3>
                    <p className="text-xs text-gray-500 dark:text-slate-400">{item.building_name}</p>
                  </div>
                  <button onClick={e=>{e.stopPropagation();setSelected(item);}} aria-label={`Edit ${item.name} checklist`}
                    className="p-1.5 hover:bg-gray-100 dark:hover:bg-slate-600 rounded text-gray-400 ml-2 flex-shrink-0">
                    <Edit className="w-4 h-4"/>
                  </button>
                </div>

                {/* Score bar */}
                {item.score != null && (
                  <div className="mb-3">
                    <div className="flex justify-between text-xs text-gray-500 mb-1">
                      <span>Compliance Score</span>
                      <span className={`font-bold ${item.score>=90?'text-emerald-600':item.score>=70?'text-amber-600':'text-red-600'}`}>{item.score}%</span>
                    </div>
                    <ProgressBar value={item.score} color={item.score>=90?'emerald':item.score>=70?'amber':'red'} size="sm" showLabel={false}/>
                  </div>
                )}

                <div className="flex items-center justify-between text-xs">
                  <div className="flex items-center gap-3 text-gray-500">
                    {item.last_inspection && <span>Last: {item.last_inspection}</span>}
                    {daysUntil !== null && (
                      <span className={`font-medium ${isOverdueItem?'text-red-600':daysUntil<30?'text-amber-600':'text-gray-500'}`}>
                        {isOverdueItem ? `${Math.abs(daysUntil)}d overdue` : `Next: ${daysUntil}d`}
                      </span>
                    )}
                  </div>
                  {item.findings > 0 && (
                    <span className="flex items-center gap-1 text-red-600 font-medium">
                      <AlertTriangle className="w-3 h-3"/>{item.findings} finding{item.findings>1?'s':''}
                    </span>
                  )}
                  {item.findings === 0 && item.status === 'completed' && (
                    <span className="flex items-center gap-1 text-emerald-600 font-medium">
                      <CheckCircle className="w-3 h-3"/>No findings
                    </span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
      <Pagination total={total} page={page} perPage={25} onPageChange={setPage}/>

      <Modal isOpen={!!selected} onClose={()=>setSelected(null)}
        title={selected?.name||'Compliance Detail'} size="xl">
        {selected && (
          <ComplianceDetail
            item={selected}
            onClose={() => setSelected(null)}
            onSave={(id, data) => updateM.mutate({ id, data })}
            saving={updateM.isPending}
          />
        )}
      </Modal>
    </div>
  );
}
