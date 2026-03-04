import { useState, useEffect } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Plus, Edit, Trash2, Eye, Download, Users, Star,
  AlertTriangle, CheckCircle, Phone, Mail, MapPin, Search, X,
  ChevronUp, ChevronDown, List, LayoutGrid, Clock, Shield
} from 'lucide-react';
import { vendorsApi } from '../../api/client';
import { Badge, Modal, ConfirmDialog, FormField, Pagination, StatCard } from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';

const SPECIALTIES = ['HVAC','Electrical','Plumbing','Elevator','Roofing','Landscaping',
  'Janitorial','Security','Fire Protection','General Contractor','IT/AV','Painting','Pest Control'];
const EMPTY = {
  name:'', specialty:'', contact_name:'', email:'', phone:'',
  address:'', city:'', state:'', rating:'', response_time_hours:'',
  completion_rate:'', insurance_expiry:'', on_time_rate:'', quality_score:'',
  notes:'', active: true
};

const SortIcon = ({ field, sort, dir }) =>
  sort === field
    ? dir==='asc' ? <ChevronUp className="w-3 h-3 ml-0.5"/> : <ChevronDown className="w-3 h-3 ml-0.5"/>
    : <ChevronUp className="w-3 h-3 ml-0.5 opacity-20"/>;

const StarRow = ({ value = 0, onChange }) => (
  <div className="flex gap-1">
    {[1,2,3,4,5].map(n => (
      <button key={n} type="button" onClick={() => onChange(n)}
        className={`text-xl transition-colors ${n <= value ? 'text-amber-400' : 'text-gray-200 dark:text-slate-600 hover:text-amber-300'}`}>★</button>
    ))}
    <span className="text-xs text-gray-400 ml-1 self-center">{value > 0 ? value.toFixed(1) : 'Not rated'}</span>
  </div>
);

const StarDisplay = ({ value = 0, size = 'sm' }) => {
  const cls = size === 'sm' ? 'text-xs' : 'text-base';
  return (
    <span className={`inline-flex items-center gap-0.5 ${cls}`}>
      {[1,2,3,4,5].map(n => (
        <span key={n} className={n <= Math.round(value) ? 'text-amber-400' : 'text-gray-200 dark:text-slate-600'}>★</span>
      ))}
      {value > 0 && <span className="text-xs text-gray-500 dark:text-slate-400 ml-1">{Number(value).toFixed(1)}</span>}
    </span>
  );
};

const MetricBar = ({ label, value, color }) => (
  <div>
    <div className="flex justify-between text-xs text-gray-500 dark:text-slate-400 mb-1">
      <span>{label}</span>
      <span className={`font-bold ${color==='red'?'text-red-600':color==='amber'?'text-amber-600':'text-emerald-600'}`}>{value}%</span>
    </div>
    <div className="w-full bg-gray-100 dark:bg-slate-700 rounded-full h-1.5">
      <div className={`h-1.5 rounded-full ${color==='red'?'bg-red-500':color==='amber'?'bg-amber-500':'bg-emerald-500'}`} style={{width:`${value}%`}}/>
    </div>
  </div>
);

const detailColor = v => v >= 90 ? 'emerald' : v >= 75 ? 'amber' : 'red';

// ── Vendor Detail Tabs ─────────────────────────────────────────
const VendorDetail = ({ vendor, onEdit, onDelete }) => {
  const [tab, setTab] = useState('profile');
  const daysToExpiry = vendor.insurance_expiry
    ? Math.ceil((new Date(vendor.insurance_expiry) - new Date()) / 86400000)
    : null;

  return (
    <div className="space-y-4">
      {/* Header strip */}
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-12 h-12 rounded-xl bg-blue-100 dark:bg-blue-900/40 flex items-center justify-center">
            <span className="text-blue-600 dark:text-blue-400 font-bold text-lg">{vendor.name[0]}</span>
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h3 className="font-bold text-gray-900 dark:text-white">{vendor.name}</h3>
              <Badge variant={vendor.active ? 'success' : 'default'} size="sm">{vendor.active ? 'Active' : 'Inactive'}</Badge>
            </div>
            <p className="text-sm text-gray-500 dark:text-slate-400">{vendor.specialty}</p>
          </div>
        </div>
        <StarDisplay value={vendor.rating} size="base"/>
      </div>

      {/* Performance cards */}
      <div className="grid grid-cols-3 gap-3">
        {[
          ['Completion Rate', vendor.completion_rate, detailColor(vendor.completion_rate)],
          ['On-Time Rate',    vendor.on_time_rate,    detailColor(vendor.on_time_rate)],
          ['Quality Score',   vendor.quality_score,   detailColor(vendor.quality_score)],
        ].map(([k,v,c]) => (
          <div key={k} className="bg-gray-50 dark:bg-slate-700 rounded-lg p-3 text-center">
            <p className="text-xs text-gray-500 dark:text-slate-400">{k}</p>
            <p className={`text-2xl font-bold mt-0.5 ${c==='emerald'?'text-emerald-600':c==='amber'?'text-amber-600':'text-red-600'}`}>
              {v != null ? `${v}%` : '—'}
            </p>
          </div>
        ))}
      </div>

      {/* Insurance alert */}
      {daysToExpiry !== null && daysToExpiry < 90 && (
        <div className={`p-3 rounded-lg border flex items-center gap-3 ${daysToExpiry < 0 ? 'bg-red-50 dark:bg-red-900/20 border-red-200 dark:border-red-800' : 'bg-amber-50 dark:bg-amber-900/20 border-amber-200 dark:border-amber-800'}`}>
          <Shield className={`w-5 h-5 flex-shrink-0 ${daysToExpiry < 0 ? 'text-red-500' : 'text-amber-500'}`}/>
          <p className={`text-sm font-medium ${daysToExpiry < 0 ? 'text-red-700 dark:text-red-300' : 'text-amber-700 dark:text-amber-300'}`}>
            Insurance {daysToExpiry < 0 ? `expired ${Math.abs(daysToExpiry)} days ago` : `expires in ${daysToExpiry} days`} ({vendor.insurance_expiry})
          </p>
        </div>
      )}

      {/* Tabs */}
      <div className="flex border-b border-gray-200 dark:border-slate-700">
        {['profile','contact','performance'].map(t => (
          <button key={t} onClick={() => setTab(t)}
            className={`px-4 py-2.5 text-sm font-medium capitalize border-b-2 transition-colors ${
              tab===t ? 'border-blue-500 text-blue-600 dark:text-blue-400'
                      : 'border-transparent text-gray-500 hover:text-gray-700 dark:hover:text-slate-300'
            }`}>{t}</button>
        ))}
      </div>

      {tab === 'profile' && (
        <div className="grid grid-cols-2 gap-x-8 text-sm">
          {[
            ['Specialty',     vendor.specialty],
            ['Response Time', vendor.response_time_hours ? `${vendor.response_time_hours} hrs` : '—'],
            ['Insurance Exp.', vendor.insurance_expiry || '—'],
            ['Rating',        vendor.rating ? `${Number(vendor.rating).toFixed(1)}/5` : 'Not rated'],
          ].map(([k,v]) => (
            <div key={k} className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
              <span className="text-gray-500">{k}</span>
              <span className="font-medium text-gray-900 dark:text-white">{v||'—'}</span>
            </div>
          ))}
          {vendor.notes && (
            <div className="col-span-2 mt-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg text-xs">
              <h3 className="font-semibold text-gray-700 dark:text-slate-200 mb-1 text-sm">Notes</h3>
              <p className="text-gray-600 dark:text-slate-300">{vendor.notes}</p>
            </div>
          )}
        </div>
      )}

      {tab === 'contact' && (
        <div className="space-y-3">
          {vendor.contact_name && (
            <div className="flex items-center gap-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg">
              <Users className="w-4 h-4 text-gray-400"/><span className="text-sm font-medium text-gray-800 dark:text-white">{vendor.contact_name}</span>
            </div>
          )}
          {vendor.email && (
            <a href={`mailto:${vendor.email}`} className="flex items-center gap-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg hover:bg-blue-50 dark:hover:bg-blue-900/20 transition-colors group">
              <Mail className="w-4 h-4 text-gray-400 group-hover:text-blue-500"/>
              <span className="text-sm text-gray-800 dark:text-white group-hover:text-blue-600">{vendor.email}</span>
            </a>
          )}
          {vendor.phone && (
            <a href={`tel:${vendor.phone}`} className="flex items-center gap-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg hover:bg-blue-50 dark:hover:bg-blue-900/20 transition-colors group">
              <Phone className="w-4 h-4 text-gray-400 group-hover:text-blue-500"/>
              <span className="text-sm text-gray-800 dark:text-white group-hover:text-blue-600">{vendor.phone}</span>
            </a>
          )}
          {(vendor.address || vendor.city) && (
            <div className="flex items-start gap-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg">
              <MapPin className="w-4 h-4 text-gray-400 mt-0.5 flex-shrink-0"/>
              <span className="text-sm text-gray-800 dark:text-white">
                {[vendor.address, vendor.city, vendor.state].filter(Boolean).join(', ')}
              </span>
            </div>
          )}
          {!vendor.email && !vendor.phone && !vendor.address && (
            <p className="text-sm text-gray-400 text-center py-4">No contact information on file</p>
          )}
        </div>
      )}

      {tab === 'performance' && (
        <div className="space-y-4">
          <MetricBar label="Completion Rate" value={vendor.completion_rate || 0} color={detailColor(vendor.completion_rate)}/>
          <MetricBar label="On-Time Rate"    value={vendor.on_time_rate    || 0} color={detailColor(vendor.on_time_rate)}/>
          <MetricBar label="Quality Score"   value={vendor.quality_score   || 0} color={detailColor(vendor.quality_score)}/>
          <div className="grid grid-cols-2 gap-3 pt-2">
            <div className="bg-gray-50 dark:bg-slate-700 rounded-lg p-3">
              <p className="text-xs text-gray-500">Avg Response Time</p>
              <p className="text-lg font-bold text-gray-900 dark:text-white mt-0.5">
                {vendor.response_time_hours ? `${vendor.response_time_hours}h` : '—'}
              </p>
            </div>
            <div className="bg-gray-50 dark:bg-slate-700 rounded-lg p-3">
              <p className="text-xs text-gray-500">Star Rating</p>
              <StarDisplay value={vendor.rating || 0} size="base"/>
            </div>
          </div>
        </div>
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

// ── Main Page ─────────────────────────────────────────────────
export default function VendorsPage() {
  const qc    = useQueryClient();
  const toast = useToast();

  const [page,     setPage]     = useState(1);
  const [search,   setSearch]   = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [specialty, setSpecialty]= useState('');
  const [activeOnly,setActiveOnly]= useState(false);
  const [sort,     setSort]     = useState('name');
  const [dir,      setDir]      = useState('asc');
  const [view,     setView]     = useState('grid');

  const [selected,   setSelected]   = useState(null);
  const [showCreate, setShowCreate] = useState(false);
  const [editItem,   setEditItem]   = useState(null);
  const [deleteItem, setDeleteItem] = useState(null);
  const [bulkSelected,_setBulkSelected]= useState(new Set());
  const [form,       setForm]       = useState(EMPTY);

  useEffect(() => {
    const t = setTimeout(() => setDebouncedSearch(search), 350);
    return () => clearTimeout(t);
  }, [search]);
  useEffect(() => setPage(1), [debouncedSearch, specialty, activeOnly]);

  const { data, isLoading } = useQuery({
    queryKey: ['vendors', { page, search: debouncedSearch, specialty, activeOnly, sort, dir }],
    queryFn: () => vendorsApi.list({
      page, limit: view==='grid' ? 30 : 25,
      search: debouncedSearch, specialty,
      ...(activeOnly ? { active: true } : {}),
      sort, dir,
    }).then(r => r.data),
    keepPreviousData: true,
  });

  const createM = useMutation({
    mutationFn: vendorsApi.create,
    onSuccess: () => { qc.invalidateQueries(['vendors']); toast('Vendor added','success'); setShowCreate(false); setForm(EMPTY); },
    onError: e => toast(e.response?.data?.error||'Failed','error'),
  });
  const editM = useMutation({
    mutationFn: ({id,data}) => vendorsApi.update(id,data),
    onSuccess: () => { qc.invalidateQueries(['vendors']); toast('Updated','success'); setEditItem(null); },
    onError: e => toast(e.response?.data?.error||'Failed','error'),
  });
  const deleteM = useMutation({
    mutationFn: vendorsApi.delete,
    onSuccess: () => { qc.invalidateQueries(['vendors']); toast('Deleted','info'); setDeleteItem(null); setSelected(null); },
    onError: () => toast('Failed','error'),
  });

  const openEdit = v => {
    setForm({ ...EMPTY, ...v });
    setEditItem(v);
  };
  const handleSave = () => {
    if (!form.name.trim()) return toast('Vendor name required','error');
    const payload = {
      ...form,
      rating:               form.rating         ? Number(form.rating)         : null,
      completion_rate:      form.completion_rate ? Number(form.completion_rate): null,
      response_time_hours:  form.response_time_hours ? Number(form.response_time_hours) : null,
      on_time_rate:         form.on_time_rate    ? Number(form.on_time_rate)   : null,
      quality_score:        form.quality_score   ? Number(form.quality_score)  : null,
    };
    if (editItem) editM.mutate({ id: editItem.id, data: payload });
    else          createM.mutate(payload);
  };

  const handleSort = field => {
    if (sort===field) setDir(d=>d==='asc'?'desc':'asc');
    else { setSort(field); setDir('asc'); }
    setPage(1);
  };

  const exportCSV = () => {
    const rows = vendors.filter(v => bulkSelected.size===0||bulkSelected.has(v.id));
    if (!rows.length) return;
    const keys = ['name','specialty','contact_name','email','phone','rating','completion_rate','on_time_rate','insurance_expiry'];
    const csv = [keys.join(','),...rows.map(r=>keys.map(k=>JSON.stringify(r[k]??'')).join(','))].join('\n');
    const url = URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
    Object.assign(document.createElement('a'),{href:url,download:'vendors.csv'}).click();
    URL.revokeObjectURL(url);
    toast(`Exported ${rows.length} vendors`,'success');
  };

  const clearFilters = () => { setSearch(''); setSpecialty(''); setActiveOnly(false); };
  const hasFilters   = search || specialty || activeOnly;

  const vendors    = data?.data  || [];
  const total      = data?.total || 0;
  const active     = vendors.filter(v=>v.active).length;
  const avgRating  = vendors.length ? (vendors.reduce((a,v)=>a+Number(v.rating||0),0)/vendors.length).toFixed(1) : '—';
  const insExpiring= vendors.filter(v=>v.insurance_expiry && Math.ceil((new Date(v.insurance_expiry)-new Date())/86400000)<90).length;

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-white">Vendor Management</h1>
          <p className="text-sm text-gray-500 dark:text-slate-400">{total} vendors · performance tracking and insurance monitoring</p>
        </div>
        <div className="flex gap-2">
          <button onClick={exportCSV}
            className="px-3 py-2 text-sm bg-white dark:bg-slate-700 border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 flex items-center gap-1.5 text-gray-700 dark:text-slate-300">
            <Download className="w-4 h-4"/>Export
          </button>
          <button onClick={() => { setForm(EMPTY); setShowCreate(true); }}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 flex items-center gap-1.5">
            <Plus className="w-4 h-4"/>New Vendor
          </button>
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatCard label="Total Vendors"    value={total}        icon={Users}       color="blue"   loading={isLoading}/>
        <StatCard label="Active"           value={active}       icon={CheckCircle} color="emerald" loading={isLoading}/>
        <StatCard label="Avg Star Rating"  value={avgRating}    icon={Star}        color="amber"  loading={isLoading}/>
        <StatCard label="Insurance Expiring" value={insExpiring} icon={AlertTriangle} color={insExpiring>0?'red':'emerald'} loading={isLoading}
          subtitle={insExpiring>0?'within 90 days':undefined}/>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 p-3">
        <div className="flex flex-wrap gap-2 items-center">
          <div className="relative">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-gray-400"/>
            <input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search vendors…"
              className="pl-9 pr-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500 w-48"/>
            {search && <button onClick={()=>setSearch('')} aria-label="Clear search" className="absolute right-2 top-1/2 -translate-y-1/2"><X className="w-3.5 h-3.5 text-gray-400"/></button>}
          </div>
          <select value={specialty} onChange={e=>setSpecialty(e.target.value)} aria-label="Filter by specialty"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Specialties</option>
            {SPECIALTIES.map(s=><option key={s}>{s}</option>)}
          </select>
          <label className="flex items-center gap-1.5 text-sm cursor-pointer text-gray-600 dark:text-slate-400 select-none">
            <input type="checkbox" checked={activeOnly} onChange={e=>setActiveOnly(e.target.checked)} className="rounded"/>
            Active only
          </label>
          {hasFilters && (
            <button onClick={clearFilters} className="px-2.5 py-1.5 text-xs text-gray-500 hover:text-red-500 flex items-center gap-1 border border-gray-200 dark:border-slate-600 rounded-lg">
              <X className="w-3.5 h-3.5"/>Clear
            </button>
          )}
          <span className="text-sm text-gray-500 ml-auto">{total} vendors</span>
          <div className="flex gap-1 ml-2">
            <button onClick={()=>setView('grid')} aria-label="Grid view" aria-pressed={view==='grid'} className={`p-1.5 rounded-lg ${view==='grid'?'bg-blue-100 text-blue-600 dark:bg-blue-900/40':'text-gray-400 hover:bg-gray-100 dark:hover:bg-slate-700'}`}><LayoutGrid className="w-4 h-4"/></button>
            <button onClick={()=>setView('table')} aria-label="Table view" aria-pressed={view==='table'} className={`p-1.5 rounded-lg ${view==='table'?'bg-blue-100 text-blue-600 dark:bg-blue-900/40':'text-gray-400 hover:bg-gray-100 dark:hover:bg-slate-700'}`}><List className="w-4 h-4"/></button>
          </div>
        </div>
      </div>

      {/* Grid view */}
      {view==='grid' && (
        <div>
          {isLoading ? (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
              {Array.from({length:6},(_,i)=><div key={i} className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 h-56 animate-pulse"/>)}
            </div>
          ) : vendors.length===0 ? (
            <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 py-16 text-center">
              <Users className="w-10 h-10 text-gray-300 mx-auto mb-3"/>
              <p className="text-gray-500 font-medium">{hasFilters ? 'No vendors match your filters' : 'No vendors yet'}</p>
              <p className="text-xs text-gray-400 mt-1">{hasFilters ? 'Try adjusting or clearing your filters' : 'Add vendors to track contacts, ratings, and insurance'}</p>
              {!hasFilters && <button onClick={()=>{setForm({...EMPTY});setShowCreate(true);}} className="mt-3 px-4 py-1.5 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700">Add First Vendor</button>}
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
              {vendors.map(v => {
                const daysToExp = v.insurance_expiry ? Math.ceil((new Date(v.insurance_expiry)-new Date())/86400000) : null;
                const insUrgent = daysToExp !== null && daysToExp < 90;
                return (
                  <div key={v.id} role="button" tabIndex={0} aria-label={`View vendor: ${v.name}`}
                    onClick={() => setSelected(v)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();setSelected(v);}}}
                    className={`bg-white dark:bg-slate-800 rounded-xl border-2 p-5 hover:shadow-lg cursor-pointer transition-all ${insUrgent?'border-amber-200 dark:border-amber-800':'border-gray-200 dark:border-slate-700 hover:border-blue-300 dark:hover:border-blue-600'}`}>
                    <div className="flex items-start justify-between mb-3">
                      <div className="flex items-center gap-2.5">
                        <div className="w-9 h-9 rounded-lg bg-blue-100 dark:bg-blue-900/40 flex items-center justify-center flex-shrink-0">
                          <span className="text-blue-600 dark:text-blue-400 font-bold">{v.name[0]}</span>
                        </div>
                        <div>
                          <p className="font-bold text-gray-900 dark:text-white text-sm">{v.name}</p>
                          <p className="text-xs text-gray-500 dark:text-slate-400">{v.specialty}</p>
                        </div>
                      </div>
                      <Badge variant={v.active?'success':'default'} size="sm">{v.active?'Active':'Inactive'}</Badge>
                    </div>

                    <StarDisplay value={v.rating||0}/>

                    <div className="mt-3 space-y-1.5">
                      {v.completion_rate != null && (
                        <MetricBar label="Completion" value={v.completion_rate} color={detailColor(v.completion_rate)}/>
                      )}
                      {v.on_time_rate != null && (
                        <MetricBar label="On-Time" value={v.on_time_rate} color={detailColor(v.on_time_rate)}/>
                      )}
                    </div>

                    <div className="mt-3 flex items-center justify-between text-xs text-gray-400 dark:text-slate-500">
                      {v.response_time_hours && <span className="flex items-center gap-1"><Clock className="w-3 h-3"/>{v.response_time_hours}h response</span>}
                      {insUrgent && (
                        <span className={`flex items-center gap-1 font-medium ${daysToExp<0?'text-red-500':'text-amber-500'}`}>
                          <Shield className="w-3 h-3"/>
                          {daysToExp<0?'Ins. EXPIRED':`Ins. ${daysToExp}d`}
                        </span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
          <div className="mt-4"><Pagination total={total} page={page} perPage={30} onPageChange={setPage}/></div>
        </div>
      )}

      {/* Table view */}
      {view==='table' && (
        <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 overflow-hidden">
          <div className="overflow-x-auto" role="region" aria-live="polite" aria-label="Table results">
            <table className="w-full">
              <thead className="bg-gray-50 dark:bg-slate-700 border-b border-gray-200 dark:border-slate-700">
                <tr>
                  {[['name','Vendor'],['specialty','Specialty'],['contact_name','Contact'],
                    ['rating','Rating'],['completion_rate','Completion'],['on_time_rate','On-Time'],
                    ['response_time_hours','Response'],['insurance_expiry','Ins. Expiry'],['status','Status']].map(([f,l])=>(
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
                  <tr key={i}>{Array.from({length:10},(_,j)=><td key={j} className="px-4 py-3"><div className="h-4 bg-gray-200 dark:bg-slate-700 rounded animate-pulse"/></td>)}</tr>
                )) : vendors.length===0 ? (
                  <tr><td colSpan={10} className="py-16 text-center">
                    <Users className="w-10 h-10 text-gray-300 mx-auto mb-3"/>
                    <p className="text-gray-500 font-medium">{hasFilters ? 'No vendors match your filters' : 'No vendors yet'}</p>
                    <p className="text-xs text-gray-400 mt-1">{hasFilters ? 'Try adjusting or clearing your filters' : 'Add vendors to track contacts, ratings, and insurance'}</p>
                    {!hasFilters && <button onClick={()=>{setForm({...EMPTY});setShowCreate(true);}} className="mt-3 px-4 py-1.5 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700">Add First Vendor</button>}
                  </td></tr>
                ) : vendors.map(v => {
                  const daysToExp = v.insurance_expiry ? Math.ceil((new Date(v.insurance_expiry)-new Date())/86400000) : null;
                  return (
                    <tr key={v.id} className="hover:bg-gray-50 dark:hover:bg-slate-700/40 transition-colors">
                      <td className="px-4 py-3 cursor-pointer" onClick={()=>setSelected(v)}>
                        <p className="text-sm font-bold text-gray-900 dark:text-white">{v.name}</p>
                      </td>
                      <td className="px-4 py-3 text-xs text-gray-500">{v.specialty}</td>
                      <td className="px-4 py-3 text-xs text-gray-600 dark:text-slate-400">{v.contact_name||'—'}</td>
                      <td className="px-4 py-3"><StarDisplay value={v.rating||0}/></td>
                      <td className="px-4 py-3">
                        {v.completion_rate!=null
                          ? <span className={`text-sm font-bold ${v.completion_rate>=90?'text-emerald-600':v.completion_rate>=75?'text-amber-600':'text-red-600'}`}>{v.completion_rate}%</span>
                          : <span className="text-xs text-gray-400">—</span>}
                      </td>
                      <td className="px-4 py-3">
                        {v.on_time_rate!=null
                          ? <span className={`text-sm font-bold ${v.on_time_rate>=90?'text-emerald-600':v.on_time_rate>=75?'text-amber-600':'text-red-600'}`}>{v.on_time_rate}%</span>
                          : <span className="text-xs text-gray-400">—</span>}
                      </td>
                      <td className="px-4 py-3 text-xs text-gray-500">{v.response_time_hours?`${v.response_time_hours}h`:'—'}</td>
                      <td className={`px-4 py-3 text-xs font-medium ${daysToExp!==null&&daysToExp<0?'text-red-600':daysToExp!==null&&daysToExp<90?'text-amber-600':'text-gray-500'}`}>
                        {v.insurance_expiry||'—'}
                        {daysToExp!==null&&daysToExp<0&&<span className="text-red-600 ml-1 font-semibold" title="Expired">Expired</span>}
                      </td>
                      <td className="px-4 py-3"><Badge variant={v.active?'success':'default'} size="sm">{v.active?'Active':'Inactive'}</Badge></td>
                      <td className="px-4 py-3">
                        <div className="flex gap-1">
                          <button onClick={()=>setSelected(v)} aria-label="View vendor" className="p-1.5 hover:bg-blue-50 dark:hover:bg-blue-900/30 rounded text-blue-500"><Eye className="w-3.5 h-3.5"/></button>
                          <button onClick={()=>openEdit(v)} aria-label="Edit vendor" className="p-1.5 hover:bg-gray-100 dark:hover:bg-slate-600 rounded text-gray-500"><Edit className="w-3.5 h-3.5"/></button>
                          <button onClick={()=>setDeleteItem(v)} aria-label="Delete vendor" className="p-1.5 hover:bg-red-50 dark:hover:bg-red-900/30 rounded text-red-500"><Trash2 className="w-3.5 h-3.5"/></button>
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
      )}

      {/* Detail */}
      <Modal isOpen={!!selected} onClose={()=>setSelected(null)} title={selected?.name||''} size="lg">
        {selected && (
          <VendorDetail
            vendor={selected}
            onEdit={() => { openEdit(selected); setSelected(null); }}
            onDelete={() => { setDeleteItem(selected); setSelected(null); }}
          />
        )}
      </Modal>

      {/* Create / Edit */}
      <Modal isOpen={showCreate||!!editItem} onClose={()=>{setShowCreate(false);setEditItem(null);setForm({...EMPTY});}}
        title={editItem ? `Edit: ${editItem.name}` : 'New Vendor'} size="xl">
        <div className="grid grid-cols-2 gap-4">
          <div className="col-span-2">
            <FormField label="Company Name" value={form.name} onChange={v=>setForm(p=>({...p,name:v}))} required name="vname" placeholder="Acme HVAC Services"/>
          </div>
          <FormField label="Specialty"    value={form.specialty}     onChange={v=>setForm(p=>({...p,specialty:v}))}     type="select" options={SPECIALTIES} name="vspec"/>
          <FormField label="Contact Name" value={form.contact_name}  onChange={v=>setForm(p=>({...p,contact_name:v}))}  name="vcn" placeholder="Jane Smith"/>
          <FormField label="Email"        value={form.email}         onChange={v=>setForm(p=>({...p,email:v}))}         type="email" name="vemail"/>
          <FormField label="Phone"        value={form.phone}         onChange={v=>setForm(p=>({...p,phone:v}))}         name="vphone"/>
          <FormField label="Address"      value={form.address}       onChange={v=>setForm(p=>({...p,address:v}))}       name="vaddr"/>
          <FormField label="City"         value={form.city}          onChange={v=>setForm(p=>({...p,city:v}))}          name="vcity"/>
          <FormField label="State"        value={form.state}         onChange={v=>setForm(p=>({...p,state:v}))}         name="vstate" placeholder="CA"/>
          <FormField label="Ins. Expiry"  value={form.insurance_expiry} onChange={v=>setForm(p=>({...p,insurance_expiry:v}))} type="date" name="vins"/>
          <FormField label="Response Time (hrs)" value={form.response_time_hours} onChange={v=>setForm(p=>({...p,response_time_hours:v}))} type="number" name="vrt"/>
          <FormField label="Completion Rate (%)" value={form.completion_rate}  onChange={v=>setForm(p=>({...p,completion_rate:v}))}  type="number" name="vcr"/>
          <FormField label="On-Time Rate (%)"    value={form.on_time_rate}     onChange={v=>setForm(p=>({...p,on_time_rate:v}))}     type="number" name="votr"/>
          <FormField label="Quality Score (%)"   value={form.quality_score}    onChange={v=>setForm(p=>({...p,quality_score:v}))}    type="number" name="vqs"/>
          <div>
            <p className="text-sm font-medium text-gray-700 dark:text-slate-300 mb-2">Star Rating</p>
            <StarRow value={Number(form.rating)||0} onChange={v=>setForm(p=>({...p,rating:v}))}/>
          </div>
          <div className="flex items-center gap-2 pt-6">
            <input type="checkbox" id="vactive" checked={form.active} onChange={e=>setForm(p=>({...p,active:e.target.checked}))} className="rounded"/>
            <label htmlFor="vactive" className="text-sm text-gray-700 dark:text-slate-300">Active vendor</label>
          </div>
          <div className="col-span-2"><FormField label="Notes" value={form.notes} onChange={v=>setForm(p=>({...p,notes:v}))} type="textarea" name="vnotes"/></div>
        </div>
        <div className="flex justify-end gap-3 pt-5 mt-2 border-t border-gray-200 dark:border-slate-700">
          <button onClick={()=>{setShowCreate(false);setEditItem(null);}} className="px-4 py-2 text-sm border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700">Cancel</button>
          <button onClick={handleSave} disabled={!form.name||createM.isPending||editM.isPending}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50">
            {editItem ? 'Save Changes' : 'Add Vendor'}
          </button>
        </div>
      </Modal>

      <ConfirmDialog isOpen={!!deleteItem} onClose={()=>setDeleteItem(null)}
        onConfirm={()=>deleteM.mutate(deleteItem?.id)}
        title="Delete Vendor"
        message={`Delete ${deleteItem?.name}? This cannot be undone.`}/>
    </div>
  );
}
