import { useState, useEffect } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Plus, Edit, Trash2, Eye, Download, TrendingUp,
  AlertTriangle, DollarSign,
  Search, X, ChevronUp, ChevronDown, BarChart3,
  Target, Layers
} from 'lucide-react';
import { capitalApi, buildingsApi } from '../../api/client';
import { Badge, Modal, ConfirmDialog, FormField, Pagination, StatCard, ProgressBar } from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer
} from 'recharts';

const CATEGORIES = ['HVAC Replacement','Roof','Elevator','Electrical','Plumbing','Security','Windows/Doors','Flooring','Parking Lot','Lighting','Structural','Technology','Other'];
const PRIORITIES = ['critical','high','medium','low'];
const STATUSES   = ['planning','approved','in-progress','completed','deferred','cancelled'];
const EMPTY = {
  title:'', building_id:'', category:'', priority:'medium', status:'planning',
  estimated_cost:'', actual_cost:'', planned_year:'', description:'',
  justification:'', notes:'', contact:'',
};

const statusColor = s => ({
  planning:'default', approved:'info', 'in-progress':'primary',
  completed:'success', deferred:'warning', cancelled:'danger'
})[s] || 'default';
const priorityColor = p => ({critical:'danger',high:'warning',medium:'info',low:'default'})[p]||'default';

const SortIcon = ({ field, sort, dir }) =>
  sort===field
    ? dir==='asc' ? <ChevronUp className="w-3 h-3 ml-0.5"/> : <ChevronDown className="w-3 h-3 ml-0.5"/>
    : <ChevronUp className="w-3 h-3 ml-0.5 opacity-20"/>;

const fmtCurrency = v => v!=null && v!=='' ? `$${Number(v).toLocaleString()}` : '—';

// ── Detail modal ──────────────────────────────────────────────
const ProjectDetail = ({ project, onEdit, onDelete }) => {
  const [tab, setTab] = useState('details');
  const budgetPct = project.estimated_cost && project.actual_cost
    ? Math.round((Number(project.actual_cost)/Number(project.estimated_cost))*100)
    : null;
  const variance = project.estimated_cost && project.actual_cost
    ? Number(project.actual_cost) - Number(project.estimated_cost)
    : null;

  return (
    <div className="space-y-4">
      {/* Header strip */}
      <div className="flex items-start justify-between">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <Badge variant={priorityColor(project.priority)} size="sm">{project.priority}</Badge>
            <Badge variant={statusColor(project.status)} size="sm">{project.status.replace('-',' ')}</Badge>
            <Badge variant="default" size="sm">{project.planned_year || '—'}</Badge>
          </div>
          <h3 className="font-bold text-gray-900 dark:text-white">{project.title}</h3>
          <p className="text-sm text-gray-500 dark:text-slate-400">{project.category} · {project.building_name||'All Buildings'}</p>
        </div>
      </div>

      {/* Budget cards */}
      <div className="grid grid-cols-3 gap-3">
        <div className="bg-gray-50 dark:bg-slate-700 rounded-lg p-3 text-center">
          <p className="text-xs text-gray-500">Estimated</p>
          <p className="text-lg font-bold text-gray-900 dark:text-white mt-0.5">{fmtCurrency(project.estimated_cost)}</p>
        </div>
        <div className="bg-gray-50 dark:bg-slate-700 rounded-lg p-3 text-center">
          <p className="text-xs text-gray-500">Actual</p>
          <p className="text-lg font-bold text-gray-900 dark:text-white mt-0.5">{fmtCurrency(project.actual_cost)}</p>
        </div>
        <div className={`rounded-lg p-3 text-center ${variance===null?'bg-gray-50 dark:bg-slate-700':variance>0?'bg-red-50 dark:bg-red-900/20':'bg-emerald-50 dark:bg-emerald-900/20'}`}>
          <p className="text-xs text-gray-500">Variance</p>
          <p className={`text-lg font-bold mt-0.5 ${variance===null?'text-gray-900 dark:text-white':variance>0?'text-red-600':'text-emerald-600'}`}>
            {variance===null?'—':`${variance>0?'+':''}${fmtCurrency(Math.abs(variance))}`}
          </p>
        </div>
      </div>

      {/* Budget progress */}
      {budgetPct !== null && (
        <div className="bg-gray-50 dark:bg-slate-700 rounded-lg p-3">
          <div className="flex justify-between text-sm mb-2">
            <span className="font-medium text-gray-700 dark:text-slate-300">Budget Utilized</span>
            <span className={`font-bold ${budgetPct>110?'text-red-600':budgetPct>90?'text-amber-600':'text-emerald-600'}`}>{budgetPct}%</span>
          </div>
          <ProgressBar value={Math.min(budgetPct,100)} color={budgetPct>110?'red':budgetPct>90?'amber':'emerald'} showLabel={false}/>
        </div>
      )}

      {/* Tabs */}
      <div className="flex border-b border-gray-200 dark:border-slate-700">
        {['details','justification'].map(t=>(
          <button key={t} onClick={()=>setTab(t)}
            className={`px-4 py-2.5 text-sm font-medium capitalize border-b-2 transition-colors ${
              tab===t?'border-blue-500 text-blue-600 dark:text-blue-400':'border-transparent text-gray-500 hover:text-gray-700 dark:hover:text-slate-300'
            }`}>{t}</button>
        ))}
      </div>

      {tab==='details' && (
        <div className="grid grid-cols-2 gap-x-8 text-sm">
          {[
            ['Category',    project.category],
            ['Building',    project.building_name||'All Buildings'],
            ['Planned Year',project.planned_year],
            ['Priority',    project.priority],
            ['Status',      project.status.replace('-',' ')],
            ['Contact',     project.contact],
          ].map(([k,v])=>(
            <div key={k} className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
              <span className="text-gray-500">{k}</span>
              <span className="font-medium text-gray-900 dark:text-white capitalize">{v||'—'}</span>
            </div>
          ))}
          {project.notes && (
            <div className="col-span-2 mt-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg text-xs">
              <h3 className="font-semibold mb-1 text-sm">Notes</h3>
              <p className="text-gray-600 dark:text-slate-300">{project.notes}</p>
            </div>
          )}
        </div>
      )}

      {tab==='justification' && (
        <div>
          {project.justification ? (
            <div className="p-4 bg-gray-50 dark:bg-slate-700 rounded-lg text-sm text-gray-700 dark:text-slate-300 leading-relaxed">
              {project.justification}
            </div>
          ) : (
            <div className="py-8 text-center text-gray-400">
              <Target className="w-8 h-8 mx-auto mb-2 opacity-30"/>
              <p className="text-sm">No business justification recorded</p>
              <button onClick={onEdit} className="mt-2 text-xs text-blue-600 hover:underline">Add justification</button>
            </div>
          )}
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
export default function CapitalPlanPage() {
  const qc    = useQueryClient();
  const toast = useToast();

  const [page,     setPage]     = useState(1);
  const [search,   setSearch]   = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [status,   setStatus]   = useState('');
  const [priority, setPriority] = useState('');
  const [year,     setYear]     = useState('');
  const [_view,    _setView]    = useState('table');
  const [sort,     setSort]     = useState('planned_year');
  const [dir,      setDir]      = useState('asc');

  const [selected,   setSelected]   = useState(null);
  const [showCreate, setShowCreate] = useState(false);
  const [editItem,   setEditItem]   = useState(null);
  const [deleteItem, setDeleteItem] = useState(null);
  const [form,       setForm]       = useState({ ...EMPTY });

  useEffect(()=>{const t=setTimeout(()=>setDebouncedSearch(search),350);return()=>clearTimeout(t);},[search]);
  useEffect(()=>setPage(1),[debouncedSearch,status,priority,year]);

  const { data, isLoading } = useQuery({
    queryKey: ['capital',{page,search:debouncedSearch,status,priority,year,sort,dir}],
    queryFn: ()=>capitalApi.list({page,limit:25,search:debouncedSearch,status,priority,year,sort,dir}).then(r=>r.data),
    keepPreviousData: true,
  });
  const { data: buildings=[] } = useQuery({ queryKey:['buildings'], queryFn:()=>buildingsApi.list().then(r=>r.data) });

  const createM = useMutation({
    mutationFn: capitalApi.create,
    onSuccess:()=>{ qc.invalidateQueries(['capital']); toast('Project added','success'); setShowCreate(false); setForm({...EMPTY}); },
    onError:e=>toast(e.response?.data?.error||'Failed','error'),
  });
  const editM = useMutation({
    mutationFn:({id,data})=>capitalApi.update(id,data),
    onSuccess:()=>{ qc.invalidateQueries(['capital']); toast('Updated','success'); setEditItem(null); },
    onError:e=>toast(e.response?.data?.error||'Failed','error'),
  });
  const deleteM = useMutation({
    mutationFn: capitalApi.delete,
    onSuccess:()=>{ qc.invalidateQueries(['capital']); toast('Deleted','info'); setDeleteItem(null); setSelected(null); },
    onError:()=>toast('Failed','error'),
  });

  const openEdit = p=>{ setForm({...EMPTY,...p,building_id:p.building_id||''}); setEditItem(p); };
  const handleSave = ()=>{
    if (!form.title.trim()) return toast('Title required','error');
    const payload={...form, estimated_cost:form.estimated_cost?Number(form.estimated_cost):null, actual_cost:form.actual_cost?Number(form.actual_cost):null};
    if (editItem) editM.mutate({id:editItem.id,data:payload});
    else          createM.mutate(payload);
  };
  const handleSort = f=>{ if(sort===f) setDir(d=>d==='asc'?'desc':'asc'); else{setSort(f);setDir('asc');} setPage(1); };

  const exportCSV = ()=>{
    const rows=projects;
    if (!rows.length) return;
    const ks=['title','category','building_name','priority','status','planned_year','estimated_cost','actual_cost'];
    const csv=[ks.join(','),...rows.map(r=>ks.map(k=>JSON.stringify(r[k]??'')).join(','))].join('\n');
    const url=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
    Object.assign(document.createElement('a'),{href:url,download:'capital-plan.csv'}).click();
    URL.revokeObjectURL(url);
    toast(`Exported ${rows.length} projects`,'success');
  };

  const clearFilters=()=>{setSearch('');setStatus('');setPriority('');setYear('');};
  const hasFilters=search||status||priority||year;

  const projects     = data?.data  || [];
  const total        = data?.total || 0;
  const totalBudget  = projects.reduce((a,p)=>a+Number(p.estimated_cost||0),0);
  const totalActual  = projects.reduce((a,p)=>a+Number(p.actual_cost||0),0);
  const critical     = projects.filter(p=>p.priority==='critical').length;
  const inProgress   = projects.filter(p=>p.status==='in-progress').length;

  // Chart: spending by year
  const yearlyData = Object.entries(
    projects.reduce((acc,p)=>{
      if (!p.planned_year) return acc;
      acc[p.planned_year] = acc[p.planned_year] || { year: String(p.planned_year), budget:0, actual:0 };
      acc[p.planned_year].budget += Number(p.estimated_cost||0);
      acc[p.planned_year].actual += Number(p.actual_cost||0);
      return acc;
    }, {})
  ).map(([,v])=>v).sort((a,b)=>a.year.localeCompare(b.year)).slice(0,8);

  const currentYear = new Date().getFullYear();
  const yearOptions = Array.from({length:10},(_,i)=>String(currentYear-2+i));

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-white">Capital Plan</h1>
          <p className="text-sm text-gray-500 dark:text-slate-400">{total} capital improvement projects · multi-year budget planning</p>
        </div>
        <div className="flex gap-2">
          <button onClick={exportCSV}
            className="px-3 py-2 text-sm bg-white dark:bg-slate-700 border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 flex items-center gap-1.5 text-gray-700 dark:text-slate-300">
            <Download className="w-4 h-4"/>Export
          </button>
          <button onClick={()=>{setForm({...EMPTY});setShowCreate(true);}}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 flex items-center gap-1.5">
            <Plus className="w-4 h-4"/>New Project
          </button>
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatCard label="Total Budget"    value={`$${Math.round(totalBudget/1000)}k`} icon={DollarSign}   color="blue"    loading={isLoading}/>
        <StatCard label="Critical Items"  value={critical}                            icon={AlertTriangle} color={critical>0?'red':'emerald'} loading={isLoading}/>
        <StatCard label="In Progress"     value={inProgress}                          icon={TrendingUp}   color="amber"   loading={isLoading}/>
        <StatCard label="Actual Spent"    value={`$${Math.round(totalActual/1000)}k`} icon={BarChart3}    color="violet"  loading={isLoading}/>
      </div>

      {/* Spending by year chart */}
      {yearlyData.length > 0 && (
        <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 p-5">
          <h3 className="text-sm font-bold text-gray-800 dark:text-white mb-4">Capital Spending by Year — Budget vs Actual</h3>
          <ResponsiveContainer width="100%" height={160}>
            <BarChart data={yearlyData} margin={{top:0,right:10,left:0,bottom:0}}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" className="dark:stroke-slate-700" vertical={false}/>
              <XAxis dataKey="year" tick={{fontSize:11}} tickLine={false}/>
              <YAxis tick={{fontSize:11}} tickLine={false} axisLine={false} tickFormatter={v=>`$${(v/1000).toFixed(0)}k`}/>
              <Tooltip formatter={v=>[`$${Number(v).toLocaleString()}`]} contentStyle={{fontSize:12,borderRadius:8}}/>
              <Bar dataKey="budget" name="Budget"   fill="#DBEAFE" stroke="#2563EB" strokeWidth={1.5} radius={[4,4,0,0]}/>
              <Bar dataKey="actual" name="Actual"   fill="#059669" radius={[4,4,0,0]}/>
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 p-3">
        <div className="flex flex-wrap gap-2 items-center">
          <div className="relative">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-gray-400"/>
            <input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search projects…"
              className="pl-9 pr-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500 w-48"/>
            {search && <button onClick={()=>setSearch('')} aria-label="Clear search" className="absolute right-2 top-1/2 -translate-y-1/2"><X className="w-3.5 h-3.5 text-gray-400"/></button>}
          </div>
          <select value={status} onChange={e=>setStatus(e.target.value)} aria-label="Filter by status"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Statuses</option>
            {STATUSES.map(s=><option key={s} value={s}>{s.replace('-',' ')}</option>)}
          </select>
          <select value={priority} onChange={e=>setPriority(e.target.value)} aria-label="Filter by priority"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Priorities</option>
            {PRIORITIES.map(p=><option key={p}>{p}</option>)}
          </select>
          <select value={year} onChange={e=>setYear(e.target.value)} aria-label="Filter by year"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Years</option>
            {yearOptions.map(y=><option key={y}>{y}</option>)}
          </select>
          {hasFilters && (
            <button onClick={clearFilters} className="px-2.5 py-1.5 text-xs text-gray-500 hover:text-red-500 flex items-center gap-1 border border-gray-200 dark:border-slate-600 rounded-lg">
              <X className="w-3.5 h-3.5"/>Clear
            </button>
          )}
          <span className="text-sm text-gray-500 ml-auto">{total} projects</span>
        </div>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 overflow-hidden">
        <div className="overflow-x-auto" role="region" aria-live="polite" aria-label="Table results">
          <table className="w-full">
            <thead className="bg-gray-50 dark:bg-slate-700 border-b border-gray-200 dark:border-slate-700">
              <tr>
                {[['title','Project'],['category','Category'],['building','Building'],
                  ['priority','Priority'],['status','Status'],['planned_year','Year'],
                  ['estimated_cost','Budget'],['actual_cost','Actual']].map(([f,l])=>(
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
              )) : projects.length===0 ? (
                <tr><td colSpan={9} className="py-16 text-center">
                  <Layers className="w-10 h-10 text-gray-300 mx-auto mb-3"/>
                  <p className="text-gray-500 font-medium">No capital projects yet</p>
                  <p className="text-xs text-gray-400 mt-1">{hasFilters ? 'Try adjusting or clearing your filters' : 'Track major projects, budgets vs actuals, and approval workflows'}</p>
                  {!hasFilters && <button onClick={()=>{setForm(EMPTY);setShowCreate(true);}} className="mt-3 px-4 py-1.5 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700">Create First Project</button>}
                </td></tr>
              ) : projects.map(p=>{
                const variance = p.actual_cost && p.estimated_cost ? Number(p.actual_cost)-Number(p.estimated_cost) : null;
                return (
                  <tr key={p.id} className={`hover:bg-gray-50 dark:hover:bg-slate-700/40 transition-colors ${p.priority==='critical'?'bg-red-50/20 dark:bg-red-900/5':''}`}>
                    <td className="px-4 py-3 cursor-pointer" onClick={()=>setSelected(p)}>
                      <p className="text-sm font-semibold text-gray-900 dark:text-white">{p.title}</p>
                      {p.description && <p className="text-xs text-gray-400 truncate max-w-[160px]">{p.description}</p>}
                    </td>
                    <td className="px-4 py-3 text-xs text-gray-500">{p.category||'—'}</td>
                    <td className="px-4 py-3 text-xs text-gray-500 max-w-[90px] truncate">{p.building_name||'All'}</td>
                    <td className="px-4 py-3"><Badge variant={priorityColor(p.priority)} size="sm">{p.priority}</Badge></td>
                    <td className="px-4 py-3"><Badge variant={statusColor(p.status)} size="sm">{p.status.replace('-',' ')}</Badge></td>
                    <td className="px-4 py-3 text-sm font-bold text-gray-700 dark:text-slate-300 text-center">{p.planned_year||'—'}</td>
                    <td className="px-4 py-3 text-sm font-bold text-gray-900 dark:text-white">{fmtCurrency(p.estimated_cost)}</td>
                    <td className={`px-4 py-3 text-sm font-bold ${variance===null?'text-gray-400':variance>0?'text-red-600':'text-emerald-600'}`}>
                      {fmtCurrency(p.actual_cost)}{variance!==null&&<span className="text-xs ml-1">({variance>0?'+':''}{fmtCurrency(Math.abs(variance))})</span>}
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex gap-1">
                        <button onClick={()=>setSelected(p)} aria-label="View project" className="p-1.5 hover:bg-blue-50 dark:hover:bg-blue-900/30 rounded text-blue-500"><Eye className="w-3.5 h-3.5"/></button>
                        <button onClick={()=>openEdit(p)} aria-label="Edit project" className="p-1.5 hover:bg-gray-100 dark:hover:bg-slate-600 rounded text-gray-500"><Edit className="w-3.5 h-3.5"/></button>
                        <button onClick={()=>setDeleteItem(p)} aria-label="Delete project" className="p-1.5 hover:bg-red-50 dark:hover:bg-red-900/30 rounded text-red-500"><Trash2 className="w-3.5 h-3.5"/></button>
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

      <Modal isOpen={!!selected} onClose={()=>setSelected(null)}
        title={selected?.title||'Project Detail'} size="xl">
        {selected && (
          <ProjectDetail
            project={selected}
            onEdit={()=>{openEdit(selected);setSelected(null);}}
            onDelete={()=>{setDeleteItem(selected);setSelected(null);}}
          />
        )}
      </Modal>

      <Modal isOpen={showCreate||!!editItem} onClose={()=>{setShowCreate(false);setEditItem(null);setForm({...EMPTY});}}
        title={editItem?`Edit: ${editItem.title}`:'New Capital Project'} size="xl">
        <div className="grid grid-cols-2 gap-4">
          <div className="col-span-2"><FormField label="Project Title" value={form.title} onChange={v=>setForm(p=>({...p,title:v}))} required name="cpt" placeholder="Roof Replacement — Building A"/></div>
          <FormField label="Category"     value={form.category}      onChange={v=>setForm(p=>({...p,category:v}))}      type="select" options={CATEGORIES} name="cpcat"/>
          <FormField label="Building"     value={form.building_id}   onChange={v=>setForm(p=>({...p,building_id:v}))}   type="select" options={[{value:'',label:'All Buildings'},...buildings.map(b=>({value:b.id,label:b.name}))]} name="cpbldg"/>
          <FormField label="Priority"     value={form.priority}      onChange={v=>setForm(p=>({...p,priority:v}))}      type="select" options={PRIORITIES.map(p=>({value:p,label:p}))} name="cpri"/>
          <FormField label="Status"       value={form.status}        onChange={v=>setForm(p=>({...p,status:v}))}        type="select" options={STATUSES.map(s=>({value:s,label:s.replace('-',' ')}))} name="cpst"/>
          <FormField label="Planned Year" value={form.planned_year}  onChange={v=>setForm(p=>({...p,planned_year:v}))}  type="select" options={yearOptions} name="cpyr"/>
          <FormField label="Contact"      value={form.contact}       onChange={v=>setForm(p=>({...p,contact:v}))}       name="cpcont" placeholder="Project manager name"/>
          <FormField label="Estimated Cost ($)" value={form.estimated_cost} onChange={v=>setForm(p=>({...p,estimated_cost:v}))} type="number" name="cpest"/>
          <FormField label="Actual Cost ($)"    value={form.actual_cost}    onChange={v=>setForm(p=>({...p,actual_cost:v}))}    type="number" name="cpact"/>
          <div className="col-span-2"><FormField label="Description" value={form.description} onChange={v=>setForm(p=>({...p,description:v}))} type="textarea" name="cpdesc"/></div>
          <div className="col-span-2"><FormField label="Business Justification" value={form.justification} onChange={v=>setForm(p=>({...p,justification:v}))} type="textarea" name="cpjust" placeholder="Why is this project necessary? What are the consequences of deferral?"/></div>
          <div className="col-span-2"><FormField label="Notes" value={form.notes} onChange={v=>setForm(p=>({...p,notes:v}))} type="textarea" name="cpnotes"/></div>
        </div>
        <div className="flex justify-end gap-3 pt-5 mt-2 border-t border-gray-200 dark:border-slate-700">
          <button onClick={()=>{setShowCreate(false);setEditItem(null);}} className="px-4 py-2 text-sm border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700">Cancel</button>
          <button onClick={handleSave} disabled={!form.title||createM.isPending||editM.isPending}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50">
            {editItem?'Save Changes':'Add Project'}
          </button>
        </div>
      </Modal>

      <ConfirmDialog isOpen={!!deleteItem} onClose={()=>setDeleteItem(null)}
        onConfirm={()=>deleteM.mutate(deleteItem?.id)}
        title="Delete Capital Project"
        message={`Delete "${deleteItem?.title}"? This cannot be undone.`}/>
    </div>
  );
}
