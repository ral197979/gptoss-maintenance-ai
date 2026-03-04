import { useState, useEffect } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Plus, Edit, Trash2, Eye, Download, FileText,
  AlertTriangle, CheckCircle, DollarSign, Search, X,
  ChevronUp, ChevronDown, Building2
} from 'lucide-react';
import { leasesApi, buildingsApi } from '../../api/client';
import { Badge, Modal, ConfirmDialog, FormField, Pagination, StatCard } from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';

const LEASE_TYPES = ['Operating','Finance','Ground','Month-to-Month','Sublease'];
const EMPTY = {
  tenant:'', building_id:'', lease_type:'Operating', start_date:'', end_date:'',
  monthly_rent:'', sqft:'', escalation_rate:'', renewal_option: false,
  renewal_notice_days:'90', contact_name:'', contact_email:'', contact_phone:'',
  notes:'',
};

const SortIcon = ({ field, sort, dir }) =>
  sort===field
    ? dir==='asc' ? <ChevronUp className="w-3 h-3 ml-0.5"/> : <ChevronDown className="w-3 h-3 ml-0.5"/>
    : <ChevronUp className="w-3 h-3 ml-0.5 opacity-20"/>;

const statusColor = s => ({ active:'success', expired:'danger', terminated:'default', 'month-to-month':'warning' })[s] || 'default';

const daysUntil = d => d ? Math.ceil((new Date(d) - new Date()) / 86400000) : null;
const formatCurrency = v => v != null ? `$${Number(v).toLocaleString(undefined,{minimumFractionDigits:0})}` : '—';

// ── Lease Detail tabs ──────────────────────────────────────────
const LeaseDetail = ({ lease, onEdit, onDelete }) => {
  const [tab, setTab] = useState('details');
  const days = daysUntil(lease.end_date);
  const isExpiring = days !== null && days >= 0 && days <= 90;
  const isExpired  = days !== null && days < 0;
  const annualRent = lease.monthly_rent ? Number(lease.monthly_rent) * 12 : null;
  const totalValue = lease.monthly_rent && lease.start_date && lease.end_date
    ? Math.round(Number(lease.monthly_rent) * Math.max(0, Math.ceil((new Date(lease.end_date)-new Date(lease.start_date))/(1000*60*60*24*30))))
    : null;

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-start justify-between">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <Badge variant={statusColor(lease.status)} size="sm">{lease.status}</Badge>
            <Badge variant="default" size="sm">{lease.lease_type}</Badge>
            {lease.renewal_option && <Badge variant="info" size="sm">Renewal Option</Badge>}
          </div>
          <h3 className="font-bold text-gray-900 dark:text-white">{lease.tenant}</h3>
          <p className="text-sm text-gray-500 dark:text-slate-400">{lease.building_name} · {lease.ls_number}</p>
        </div>
      </div>

      {/* Expiry alert */}
      {(isExpiring || isExpired) && (
        <div className={`p-3 rounded-lg border flex items-center gap-3 ${
          isExpired
            ? 'bg-red-50 dark:bg-red-900/20 border-red-200 dark:border-red-800'
            : 'bg-amber-50 dark:bg-amber-900/20 border-amber-200 dark:border-amber-800'
        }`}>
          <AlertTriangle className={`w-5 h-5 flex-shrink-0 ${isExpired?'text-red-500':'text-amber-500'}`}/>
          <div>
            <p className={`text-sm font-semibold ${isExpired?'text-red-700 dark:text-red-300':'text-amber-700 dark:text-amber-300'}`}>
              {isExpired ? `Lease expired ${Math.abs(days)} days ago` : `Expires in ${days} days`}
            </p>
            {lease.renewal_option && !isExpired && (
              <p className="text-xs text-gray-600 dark:text-slate-400 mt-0.5">
                Renewal notice required {lease.renewal_notice_days || 90} days before expiry
                {days <= Number(lease.renewal_notice_days || 90) && ' — NOTICE WINDOW OPEN'}
              </p>
            )}
          </div>
        </div>
      )}

      {/* Value cards */}
      <div className="grid grid-cols-3 gap-3">
        {[
          ['Monthly Rent',  formatCurrency(lease.monthly_rent)],
          ['Annual Rent',   annualRent ? formatCurrency(annualRent) : '—'],
          ['Total Value',   totalValue ? formatCurrency(totalValue) : '—'],
        ].map(([k,v]) => (
          <div key={k} className="bg-gray-50 dark:bg-slate-700 rounded-lg p-3 text-center">
            <p className="text-xs text-gray-500 dark:text-slate-400">{k}</p>
            <p className="text-lg font-bold text-gray-900 dark:text-white mt-0.5">{v}</p>
          </div>
        ))}
      </div>

      {/* Tabs */}
      <div className="flex border-b border-gray-200 dark:border-slate-700">
        {['details','financials','contact'].map(t => (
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
            ['Lease Number',     lease.ls_number],
            ['Type',             lease.lease_type],
            ['Building',         lease.building_name],
            ['Start Date',       lease.start_date],
            ['End Date',         lease.end_date],
            ['Sq Footage',       lease.sqft ? `${Number(lease.sqft).toLocaleString()} sqft` : '—'],
            ['Renewal Option',   lease.renewal_option ? 'Yes' : 'No'],
            ['Notice Period',    lease.renewal_notice_days ? `${lease.renewal_notice_days} days` : '—'],
          ].map(([k,v]) => (
            <div key={k} className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
              <span className="text-gray-500">{k}</span>
              <span className="font-medium text-gray-900 dark:text-white">{v||'—'}</span>
            </div>
          ))}
          {lease.notes && (
            <div className="col-span-2 mt-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg text-xs">
              <h3 className="font-semibold mb-1 text-sm">Notes</h3>
              <p className="text-gray-600 dark:text-slate-300">{lease.notes}</p>
            </div>
          )}
        </div>
      )}

      {tab === 'financials' && (
        <div className="grid grid-cols-2 gap-x-8 text-sm">
          {[
            ['Monthly Rent',     formatCurrency(lease.monthly_rent)],
            ['Annual Rent',      formatCurrency(annualRent)],
            ['Escalation Rate',  lease.escalation_rate ? `${lease.escalation_rate}% / year` : '—'],
            ['$/sqft/month',     lease.monthly_rent && lease.sqft ? `$${(Number(lease.monthly_rent)/Number(lease.sqft)).toFixed(2)}` : '—'],
          ].map(([k,v]) => (
            <div key={k} className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
              <span className="text-gray-500">{k}</span>
              <span className="font-medium text-gray-900 dark:text-white">{v||'—'}</span>
            </div>
          ))}
        </div>
      )}

      {tab === 'contact' && (
        <div className="space-y-2">
          {[
            [lease.contact_name,  'Contact Name'],
            [lease.contact_email, 'Email'],
            [lease.contact_phone, 'Phone'],
          ].filter(([v]) => v).map(([v,l]) => (
            <div key={l} className="flex items-center gap-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg">
              <span className="text-xs text-gray-500 w-24 flex-shrink-0">{l}</span>
              <span className="text-sm font-medium text-gray-800 dark:text-white">{v}</span>
            </div>
          ))}
          {!lease.contact_name && !lease.contact_email && !lease.contact_phone && (
            <p className="text-sm text-center text-gray-400 py-4">No contact information on file</p>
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
export default function LeasesPage() {
  const qc    = useQueryClient();
  const toast = useToast();

  const [page,    setPage]    = useState(1);
  const [search,  setSearch]  = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [status,  setStatus]  = useState('');
  const [building,setBuilding]= useState('');
  const [sort,    setSort]    = useState('end_date');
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
  useEffect(() => setPage(1), [debouncedSearch, status, building]);

  const { data, isLoading } = useQuery({
    queryKey: ['leases', { page, search: debouncedSearch, status, building, sort, dir }],
    queryFn: () => leasesApi.list({ page, limit: 25, search: debouncedSearch, status, building, sort, dir }).then(r => r.data),
    keepPreviousData: true,
  });
  const { data: buildings = [] } = useQuery({
    queryKey: ['buildings'],
    queryFn: () => buildingsApi.list().then(r => r.data),
  });

  const createM = useMutation({
    mutationFn: leasesApi.create,
    onSuccess: () => { qc.invalidateQueries(['leases']); toast('Lease created', 'success'); setShowCreate(false); setForm({ ...EMPTY }); },
    onError: e => toast(e.response?.data?.error || 'Failed', 'error'),
  });
  const editM = useMutation({
    mutationFn: ({ id, data }) => leasesApi.update(id, data),
    onSuccess: () => { qc.invalidateQueries(['leases']); toast('Updated', 'success'); setEditItem(null); },
    onError: e => toast(e.response?.data?.error || 'Failed', 'error'),
  });
  const deleteM = useMutation({
    mutationFn: leasesApi.delete,
    onSuccess: () => { qc.invalidateQueries(['leases']); toast('Deleted', 'info'); setDeleteItem(null); setSelected(null); },
    onError: () => toast('Failed', 'error'),
  });

  const openEdit = l => { setForm({ ...EMPTY, ...l, building_id: l.building_id || '', renewal_option: l.renewal_option || false }); setEditItem(l); };
  const handleSave = () => {
    if (!form.tenant.trim()) return toast('Tenant name required', 'error');
    const payload = { ...form, monthly_rent: form.monthly_rent ? Number(form.monthly_rent) : null, sqft: form.sqft ? Number(form.sqft) : null, escalation_rate: form.escalation_rate ? Number(form.escalation_rate) : null };
    if (editItem) editM.mutate({ id: editItem.id, data: payload });
    else          createM.mutate(payload);
  };
  const handleSort = f => { if (sort===f) setDir(d=>d==='asc'?'desc':'asc'); else { setSort(f); setDir('asc'); } setPage(1); };

  const exportCSV = () => {
    const rows = leases;
    if (!rows.length) return;
    const ks = ['ls_number','tenant','lease_type','status','building_name','start_date','end_date','monthly_rent','sqft','renewal_option'];
    const csv = [ks.join(','),...rows.map(r=>ks.map(k=>JSON.stringify(r[k]??'')).join(','))].join('\n');
    const url = URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
    Object.assign(document.createElement('a'),{href:url,download:'leases.csv'}).click();
    URL.revokeObjectURL(url);
    toast(`Exported ${rows.length} leases`, 'success');
  };

  const clearFilters = () => { setSearch(''); setStatus(''); setBuilding(''); };
  const hasFilters = search||status||building;

  const leases     = data?.data  || [];
  const total      = data?.total || 0;
  const active     = leases.filter(l=>l.status==='active').length;
  const expiring   = leases.filter(l=>{ const d=daysUntil(l.end_date); return d!==null&&d>=0&&d<=90; }).length;
  const totalMRR   = leases.filter(l=>l.status==='active').reduce((a,l)=>a+Number(l.monthly_rent||0),0);
  const totalSqft  = leases.filter(l=>l.status==='active').reduce((a,l)=>a+Number(l.sqft||0),0);

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-white">Lease Management</h1>
          <p className="text-sm text-gray-500 dark:text-slate-400">{total} leases · renewal alerts and rent roll tracking</p>
        </div>
        <div className="flex gap-2">
          <button onClick={exportCSV} className="px-3 py-2 text-sm bg-white dark:bg-slate-700 border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 flex items-center gap-1.5 text-gray-700 dark:text-slate-300">
            <Download className="w-4 h-4"/>Export Rent Roll
          </button>
          <button onClick={() => { setForm({ ...EMPTY }); setShowCreate(true); }}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 flex items-center gap-1.5">
            <Plus className="w-4 h-4"/>New Lease
          </button>
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatCard label="Active Leases"  value={active}               icon={FileText}     color="blue"    loading={isLoading}/>
        <StatCard label="Expiring < 90d" value={expiring}             icon={AlertTriangle} color={expiring>0?'amber':'emerald'} loading={isLoading}/>
        <StatCard label="Monthly Rent"   value={formatCurrency(totalMRR)} icon={DollarSign} color="emerald" loading={isLoading}/>
        <StatCard label="Total Leased"   value={totalSqft ? `${totalSqft.toLocaleString()} sqft` : '—'} icon={Building2} color="violet" loading={isLoading}/>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 p-3">
        <div className="flex flex-wrap gap-2 items-center">
          <div className="relative">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-gray-400"/>
            <input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search tenant or lease #…"
              className="pl-9 pr-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500 w-48"/>
            {search && <button onClick={()=>setSearch('')} aria-label="Clear search" className="absolute right-2 top-1/2 -translate-y-1/2"><X className="w-3.5 h-3.5 text-gray-400"/></button>}
          </div>
          <select value={status} onChange={e=>setStatus(e.target.value)} aria-label="Filter by status"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Statuses</option>
            <option value="active">Active</option>
            <option value="expired">Expired</option>
            <option value="terminated">Terminated</option>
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
          <span className="text-sm text-gray-500 ml-auto">{total} leases</span>
        </div>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 overflow-hidden">
        <div className="overflow-x-auto" role="region" aria-live="polite" aria-label="Table results">
          <table className="w-full">
            <thead className="bg-gray-50 dark:bg-slate-700 border-b border-gray-200 dark:border-slate-700">
              <tr>
                {[['ls_number','Lease #'],['tenant','Tenant'],['lease_type','Type'],
                  ['building','Building'],['status','Status'],['monthly_rent','Monthly Rent'],
                  ['sqft','Sqft'],['end_date','Expires'],['renewal','Renewal']].map(([f,l])=>(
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
              )) : leases.length===0 ? (
                <tr><td colSpan={10} className="py-16 text-center">
                  <FileText className="w-10 h-10 text-gray-300 mx-auto mb-3"/>
                  <p className="text-gray-500 font-medium">No leases found</p>
                  <p className="text-xs text-gray-400 mt-1">{hasFilters?'Adjust your filters':'Add your first lease'}</p>
                </td></tr>
              ) : leases.map(l => {
                const d = daysUntil(l.end_date);
                const urgent = d !== null && d >= 0 && d <= 90;
                const expired = d !== null && d < 0;
                return (
                  <tr key={l.id} className={`hover:bg-gray-50 dark:hover:bg-slate-700/40 transition-colors ${urgent?'bg-amber-50/20 dark:bg-amber-900/5':expired?'bg-red-50/20 dark:bg-red-900/5':''}`}>
                    <td className="px-4 py-3 cursor-pointer" role="button" tabIndex={0} aria-label={`View lease ${l.ls_number}`}
                      onClick={()=>setSelected(l)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();setSelected(l);}}}>
                      <span className="font-mono text-xs font-bold text-blue-600 dark:text-blue-400">{l.ls_number}</span>
                    </td>
                    <td className="px-4 py-3 cursor-pointer" onClick={()=>setSelected(l)}>
                      <p className="text-sm font-semibold text-gray-900 dark:text-white">{l.tenant}</p>
                    </td>
                    <td className="px-4 py-3"><Badge variant="default" size="sm">{l.lease_type}</Badge></td>
                    <td className="px-4 py-3 text-xs text-gray-500 max-w-[100px] truncate">{l.building_name||'—'}</td>
                    <td className="px-4 py-3"><Badge variant={statusColor(l.status)} size="sm">{l.status}</Badge></td>
                    <td className="px-4 py-3 text-sm font-bold text-gray-900 dark:text-white">{formatCurrency(l.monthly_rent)}</td>
                    <td className="px-4 py-3 text-xs text-gray-500">{l.sqft?`${Number(l.sqft).toLocaleString()}`:'—'}</td>
                    <td className={`px-4 py-3 text-xs font-medium whitespace-nowrap ${urgent?'text-amber-600':expired?'text-red-600':'text-gray-500 dark:text-slate-400'}`}>
                      {l.end_date||'—'}{urgent&&` (${d}d)`}{expired&&' EXPIRED'}
                    </td>
                    <td className="px-4 py-3 text-center">
                      {l.renewal_option ? <CheckCircle className="w-4 h-4 text-emerald-500 inline-block"/> : <span className="text-xs text-gray-400">—</span>}
                    </td>
                    <td className="px-4 py-3">
                      <div className="flex gap-1">
                        <button onClick={()=>setSelected(l)} aria-label="View lease" className="p-1.5 hover:bg-blue-50 dark:hover:bg-blue-900/30 rounded text-blue-500"><Eye className="w-3.5 h-3.5"/></button>
                        <button onClick={()=>openEdit(l)} aria-label="Edit lease" className="p-1.5 hover:bg-gray-100 dark:hover:bg-slate-600 rounded text-gray-500"><Edit className="w-3.5 h-3.5"/></button>
                        <button onClick={()=>setDeleteItem(l)} aria-label="Delete lease" className="p-1.5 hover:bg-red-50 dark:hover:bg-red-900/30 rounded text-red-500"><Trash2 className="w-3.5 h-3.5"/></button>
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

      <Modal isOpen={!!selected} onClose={()=>setSelected(null)} title={selected?`${selected.ls_number} — ${selected.tenant}`:'Lease Detail'} size="xl">
        {selected && (
          <LeaseDetail
            lease={selected}
            onEdit={() => { openEdit(selected); setSelected(null); }}
            onDelete={() => { setDeleteItem(selected); setSelected(null); }}
          />
        )}
      </Modal>

      <Modal isOpen={showCreate||!!editItem} onClose={()=>{setShowCreate(false);setEditItem(null);setForm({...EMPTY});}}
        title={editItem?`Edit: ${editItem.tenant}`:'New Lease'} size="xl">
        <div className="grid grid-cols-2 gap-4">
          <div className="col-span-2"><FormField label="Tenant Name" value={form.tenant} onChange={v=>setForm(p=>({...p,tenant:v}))} required name="lt" placeholder="Acme Corporation"/></div>
          <FormField label="Lease Type"  value={form.lease_type}   onChange={v=>setForm(p=>({...p,lease_type:v}))}   type="select" options={LEASE_TYPES} name="ltype"/>
          <FormField label="Building"    value={form.building_id}  onChange={v=>setForm(p=>({...p,building_id:v}))}  type="select" options={buildings.map(b=>({value:b.id,label:b.name}))} name="lbldg"/>
          <FormField label="Start Date"  value={form.start_date}   onChange={v=>setForm(p=>({...p,start_date:v}))}   type="date" name="lstart"/>
          <FormField label="End Date"    value={form.end_date}     onChange={v=>setForm(p=>({...p,end_date:v}))}     type="date" name="lend"/>
          <FormField label="Monthly Rent ($)" value={form.monthly_rent} onChange={v=>setForm(p=>({...p,monthly_rent:v}))} type="number" name="lrent" placeholder="5000"/>
          <FormField label="Square Footage"   value={form.sqft}         onChange={v=>setForm(p=>({...p,sqft:v}))}         type="number" name="lsqft" placeholder="2500"/>
          <FormField label="Annual Escalation (%)" value={form.escalation_rate} onChange={v=>setForm(p=>({...p,escalation_rate:v}))} type="number" name="lesc" placeholder="3"/>
          <FormField label="Renewal Notice (days)"  value={form.renewal_notice_days} onChange={v=>setForm(p=>({...p,renewal_notice_days:v}))} type="number" name="lnotice"/>
          <FormField label="Contact Name"  value={form.contact_name}  onChange={v=>setForm(p=>({...p,contact_name:v}))}  name="lcn"/>
          <FormField label="Contact Email" value={form.contact_email} onChange={v=>setForm(p=>({...p,contact_email:v}))} type="email" name="lce"/>
          <FormField label="Contact Phone" value={form.contact_phone} onChange={v=>setForm(p=>({...p,contact_phone:v}))} name="lcp"/>
          <div className="flex items-center gap-2 col-span-2 pt-1">
            <input type="checkbox" id="lrenew" checked={form.renewal_option} onChange={e=>setForm(p=>({...p,renewal_option:e.target.checked}))} className="rounded"/>
            <label htmlFor="lrenew" className="text-sm text-gray-700 dark:text-slate-300">Lease includes renewal option</label>
          </div>
          <div className="col-span-2"><FormField label="Notes" value={form.notes} onChange={v=>setForm(p=>({...p,notes:v}))} type="textarea" name="lnotes"/></div>
        </div>
        <div className="flex justify-end gap-3 pt-5 mt-2 border-t border-gray-200 dark:border-slate-700">
          <button onClick={()=>{setShowCreate(false);setEditItem(null);}} className="px-4 py-2 text-sm border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700">Cancel</button>
          <button onClick={handleSave} disabled={!form.tenant||createM.isPending||editM.isPending}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50">
            {editItem?'Save Changes':'Create Lease'}
          </button>
        </div>
      </Modal>

      <ConfirmDialog isOpen={!!deleteItem} onClose={()=>setDeleteItem(null)}
        onConfirm={()=>deleteM.mutate(deleteItem?.id)}
        title="Delete Lease"
        message={`Delete lease for ${deleteItem?.tenant}? This cannot be undone.`}/>
    </div>
  );
}
