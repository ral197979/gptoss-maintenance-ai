import { useState, useEffect } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Plus, Edit, Trash2, Eye, Download, Shield,
  AlertTriangle, CheckCircle, Clock, Search, X,
  ChevronUp, ChevronDown
} from 'lucide-react';
import { warrantiesApi, vendorsApi } from '../../api/client';
import { Badge, Modal, ConfirmDialog, FormField, Pagination, StatCard } from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';

const WARRANTY_TYPES = ['Parts','Labor','Full','Limited','Extended','Manufacturer','Third Party'];
const EMPTY = {
  asset_id:'', asset_name:'', vendor_id:'', warranty_type:'Full',
  start_date:'', end_date:'', coverage_details:'', claim_contact:'',
  claim_phone:'', claim_email:'', notes:'', value:'',
};

const SortIcon = ({ field, sort, dir }) =>
  sort===field
    ? dir==='asc' ? <ChevronUp className="w-3 h-3 ml-0.5"/> : <ChevronDown className="w-3 h-3 ml-0.5"/>
    : <ChevronUp className="w-3 h-3 ml-0.5 opacity-20"/>;

const daysLeft = d => d ? Math.ceil((new Date(d) - new Date()) / 86400000) : null;
const statusBadge = days => {
  if (days === null) return { label:'Unknown',  variant:'default' };
  if (days < 0)      return { label:'Expired',  variant:'danger'  };
  if (days <= 90)    return { label:'Expiring',  variant:'warning' };
  return               { label:'Active',   variant:'success' };
};

// ── Warranty Detail ────────────────────────────────────────────
const WarrantyDetail = ({ warranty, onEdit, onDelete }) => {
  const days  = daysLeft(warranty.end_date);
  const badge = statusBadge(days);
  const coveragePct = warranty.start_date && warranty.end_date
    ? Math.round(
        ((new Date() - new Date(warranty.start_date)) /
         (new Date(warranty.end_date) - new Date(warranty.start_date))) * 100
      )
    : null;

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-start gap-4">
        <div className={`w-12 h-12 rounded-xl flex items-center justify-center flex-shrink-0 ${
          days!==null&&days<0?'bg-red-100 dark:bg-red-900/40':days!==null&&days<=90?'bg-amber-100 dark:bg-amber-900/40':'bg-emerald-100 dark:bg-emerald-900/40'
        }`}>
          <Shield className={`w-6 h-6 ${days!==null&&days<0?'text-red-600':days!==null&&days<=90?'text-amber-600':'text-emerald-600'}`}/>
        </div>
        <div>
          <div className="flex items-center gap-2 mb-1">
            <Badge variant={badge.variant} size="sm">{badge.label}</Badge>
            <Badge variant="default" size="sm">{warranty.warranty_type}</Badge>
          </div>
          <h3 className="font-bold text-gray-900 dark:text-white">{warranty.asset_name || 'Asset warranty'}</h3>
          <p className="text-sm text-gray-500 dark:text-slate-400">{warranty.vendor_name || 'No vendor'} · {warranty.warranty_number}</p>
        </div>
      </div>

      {/* Expiry alert */}
      {days !== null && days <= 90 && (
        <div className={`p-3 rounded-lg border flex items-center gap-3 ${
          days < 0 ? 'bg-red-50 dark:bg-red-900/20 border-red-200 dark:border-red-800' : 'bg-amber-50 dark:bg-amber-900/20 border-amber-200 dark:border-amber-800'
        }`}>
          <AlertTriangle className={`w-5 h-5 ${days<0?'text-red-500':'text-amber-500'}`}/>
          <p className={`text-sm font-semibold ${days<0?'text-red-700 dark:text-red-300':'text-amber-700 dark:text-amber-300'}`}>
            {days < 0 ? `Expired ${Math.abs(days)} days ago` : `Expires in ${days} days — consider renewal`}
          </p>
        </div>
      )}

      {/* Duration visual */}
      {coveragePct !== null && (
        <div className="bg-gray-50 dark:bg-slate-700 rounded-lg p-3">
          <div className="flex justify-between text-xs text-gray-500 mb-2">
            <span>Start: {warranty.start_date}</span>
            <span className={`font-medium ${days!==null&&days<0?'text-red-600':days!==null&&days<=90?'text-amber-600':'text-emerald-600'}`}>
              {days !== null && days >= 0 ? `${days} days remaining` : days !== null ? 'Expired' : '—'}
            </span>
            <span>End: {warranty.end_date}</span>
          </div>
          <div className="w-full bg-gray-200 dark:bg-slate-600 rounded-full h-2">
            <div className={`h-2 rounded-full transition-all ${days!==null&&days<0?'bg-red-500':days!==null&&days<=90?'bg-amber-500':'bg-emerald-500'}`}
              style={{width:`${Math.min(Math.max(coveragePct,0),100)}%`}}/>
          </div>
          {warranty.value && (
            <p className="text-xs text-gray-500 mt-2 text-right">Warranty value: <strong className="text-gray-800 dark:text-white">${Number(warranty.value).toLocaleString()}</strong></p>
          )}
        </div>
      )}

      {/* Details grid */}
      <div className="grid grid-cols-2 gap-x-8 text-sm">
        {[
          ['Warranty #',  warranty.warranty_number],
          ['Type',        warranty.warranty_type],
          ['Asset',       warranty.asset_name],
          ['Vendor',      warranty.vendor_name],
          ['Start Date',  warranty.start_date],
          ['End Date',    warranty.end_date],
          ['Claim Contact', warranty.claim_contact],
          ['Claim Phone', warranty.claim_phone],
        ].map(([k,v])=>(
          <div key={k} className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
            <span className="text-gray-500">{k}</span>
            <span className="font-medium text-gray-900 dark:text-white">{v||'—'}</span>
          </div>
        ))}
        {warranty.claim_email && (
          <div className="col-span-2 flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
            <span className="text-gray-500 text-sm">Claim Email</span>
            <a href={`mailto:${warranty.claim_email}`} className="text-sm font-medium text-blue-600 hover:underline">{warranty.claim_email}</a>
          </div>
        )}
      </div>

      {warranty.coverage_details && (
        <div className="p-3 bg-gray-50 dark:bg-slate-700 rounded-lg text-sm">
          <h3 className="font-semibold text-gray-700 dark:text-slate-200 mb-1 text-sm">Coverage Details</h3>
          <p className="text-xs text-gray-600 dark:text-slate-300 leading-relaxed">{warranty.coverage_details}</p>
        </div>
      )}
      {warranty.notes && (
        <div className="p-3 bg-amber-50 dark:bg-amber-900/20 border border-amber-200 dark:border-amber-800 rounded-lg text-xs text-amber-800 dark:text-amber-200">
          {warranty.notes}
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
export default function WarrantiesPage() {
  const qc    = useQueryClient();
  const toast = useToast();

  const [page,   setPage]   = useState(1);
  const [search, setSearch] = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [expiring, setExpiring] = useState(false);
  const [sort,   setSort]   = useState('end_date');
  const [dir,    setDir]    = useState('asc');

  const [selected,   setSelected]   = useState(null);
  const [showCreate, setShowCreate] = useState(false);
  const [editItem,   setEditItem]   = useState(null);
  const [deleteItem, setDeleteItem] = useState(null);
  const [form,       setForm]       = useState({ ...EMPTY });

  useEffect(()=>{const t=setTimeout(()=>setDebouncedSearch(search),350);return()=>clearTimeout(t);},[search]);
  useEffect(()=>setPage(1),[debouncedSearch,expiring]);

  const { data, isLoading } = useQuery({
    queryKey: ['warranties',{page,search:debouncedSearch,expiring,sort,dir}],
    queryFn: ()=>warrantiesApi.list({page,limit:25,search:debouncedSearch,sort,dir,...(expiring?{expiring_days:90}:{})}).then(r=>r.data),
    keepPreviousData: true,
  });
  const { data: vendorList = [] } = useQuery({
    queryKey: ['vendors-list'],
    queryFn: ()=>vendorsApi.list({limit:200}).then(r=>r.data?.data||[]),
  });

  const createM = useMutation({
    mutationFn: warrantiesApi.create,
    onSuccess:()=>{ qc.invalidateQueries(['warranties']); toast('Warranty added','success'); setShowCreate(false); setForm({...EMPTY}); },
    onError:e=>toast(e.response?.data?.error||'Failed','error'),
  });
  const editM = useMutation({
    mutationFn:({id,data})=>warrantiesApi.update(id,data),
    onSuccess:()=>{ qc.invalidateQueries(['warranties']); toast('Updated','success'); setEditItem(null); },
    onError:e=>toast(e.response?.data?.error||'Failed','error'),
  });
  const deleteM = useMutation({
    mutationFn: warrantiesApi.delete,
    onSuccess:()=>{ qc.invalidateQueries(['warranties']); toast('Deleted','info'); setDeleteItem(null); setSelected(null); },
    onError:()=>toast('Failed','error'),
  });

  const openEdit = w=>{ setForm({...EMPTY,...w,vendor_id:w.vendor_id||''}); setEditItem(w); };
  const handleSave = ()=>{
    if (!form.asset_name?.trim()) return toast('Asset name required','error');
    const payload={...form,value:form.value?Number(form.value):null};
    if (editItem) editM.mutate({id:editItem.id,data:payload});
    else          createM.mutate(payload);
  };
  const handleSort = f=>{ if(sort===f) setDir(d=>d==='asc'?'desc':'asc'); else{setSort(f);setDir('asc');} setPage(1); };

  const exportCSV=()=>{
    const rows=warranties;
    if (!rows.length) return;
    const ks=['warranty_number','asset_name','vendor_name','warranty_type','start_date','end_date','claim_contact','claim_phone'];
    const csv=[ks.join(','),...rows.map(r=>ks.map(k=>JSON.stringify(r[k]??'')).join(','))].join('\n');
    const url=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
    Object.assign(document.createElement('a'),{href:url,download:'warranties.csv'}).click();
    URL.revokeObjectURL(url);
    toast(`Exported ${rows.length} warranties`,'success');
  };

  const warranties  = data?.data  || [];
  const total       = data?.total || 0;
  const active      = warranties.filter(w=>{ const d=daysLeft(w.end_date); return d!==null&&d>=0; }).length;
  const expiringCnt = warranties.filter(w=>{ const d=daysLeft(w.end_date); return d!==null&&d>=0&&d<=90; }).length;
  const expired     = warranties.filter(w=>{ const d=daysLeft(w.end_date); return d!==null&&d<0; }).length;

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-white">Warranties</h1>
          <p className="text-sm text-gray-500 dark:text-slate-400">{total} warranties tracked · expiry alerts and coverage details</p>
        </div>
        <div className="flex gap-2">
          <button onClick={exportCSV}
            className="px-3 py-2 text-sm bg-white dark:bg-slate-700 border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 flex items-center gap-1.5 text-gray-700 dark:text-slate-300">
            <Download className="w-4 h-4"/>Export
          </button>
          <button onClick={()=>{ setForm({...EMPTY}); setShowCreate(true); }}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 flex items-center gap-1.5">
            <Plus className="w-4 h-4"/>New Warranty
          </button>
        </div>
      </div>

      <div className="grid grid-cols-3 gap-3">
        <StatCard label="Active"    value={active}      icon={CheckCircle}   color="emerald" loading={isLoading}/>
        <StatCard label="Expiring < 90d" value={expiringCnt} icon={Clock}    color={expiringCnt>0?'amber':'emerald'} loading={isLoading}/>
        <StatCard label="Expired"   value={expired}     icon={AlertTriangle} color={expired>0?'red':'emerald'}  loading={isLoading}/>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 p-3">
        <div className="flex flex-wrap gap-2 items-center">
          <div className="relative">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-gray-400"/>
            <input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search asset or warranty #…"
              className="pl-9 pr-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500 w-48"/>
            {search && <button onClick={()=>setSearch('')} aria-label="Clear search" className="absolute right-2 top-1/2 -translate-y-1/2"><X className="w-3.5 h-3.5 text-gray-400"/></button>}
          </div>
          <label className="flex items-center gap-1.5 text-sm cursor-pointer text-gray-600 dark:text-slate-400 select-none">
            <input type="checkbox" checked={expiring} onChange={e=>setExpiring(e.target.checked)} className="rounded"/>
            Expiring within 90 days
          </label>
          {(search||expiring) && (
            <button onClick={()=>{setSearch('');setExpiring(false);}} className="px-2.5 py-1.5 text-xs text-gray-500 hover:text-red-500 flex items-center gap-1 border border-gray-200 dark:border-slate-600 rounded-lg">
              <X className="w-3.5 h-3.5"/>Clear
            </button>
          )}
          <span className="text-sm text-gray-500 ml-auto">{total} warranties</span>
        </div>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 overflow-hidden">
        <div className="overflow-x-auto" role="region" aria-live="polite" aria-label="Table results">
          <table className="w-full">
            <thead className="bg-gray-50 dark:bg-slate-700 border-b border-gray-200 dark:border-slate-700">
              <tr>
                {[['warranty_number','#'],['asset_name','Asset'],['vendor_name','Vendor'],
                  ['warranty_type','Type'],['start_date','Start'],['end_date','Expires'],
                  ['status','Status'],['value','Value']].map(([f,l])=>(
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
              )) : warranties.length===0 ? (
                <tr><td colSpan={9} className="py-16 text-center">
                  <Shield className="w-10 h-10 text-gray-300 mx-auto mb-3"/>
                  <p className="text-gray-500 font-medium">{(search||expiring) ? 'No warranties match your filters' : 'No warranties found'}</p>
                  <p className="text-xs text-gray-400 mt-1">{(search||expiring) ? 'Try adjusting or clearing your filters' : 'Track manufacturer and extended warranties for your assets'}</p>
                  {!(search||expiring) && <button onClick={()=>{setForm({...EMPTY});setShowCreate(true);}} className="mt-3 px-4 py-1.5 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700">Add First Warranty</button>}
                </td></tr>
              ) : warranties.map(w=>{
                const d=daysLeft(w.end_date);
                const badge=statusBadge(d);
                return (
                  <tr key={w.id} className={`hover:bg-gray-50 dark:hover:bg-slate-700/40 transition-colors ${d!==null&&d<0?'opacity-60':d!==null&&d<=90?'bg-amber-50/20 dark:bg-amber-900/5':''}`}>
                    <td className="px-4 py-3 font-mono text-xs font-bold text-blue-600 dark:text-blue-400 cursor-pointer" role="button" tabIndex={0} aria-label={`View warranty ${w.warranty_number||''}`}
                      onClick={()=>setSelected(w)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();setSelected(w);}}}>{w.warranty_number||'—'}</td>
                    <td className="px-4 py-3 cursor-pointer" onClick={()=>setSelected(w)}>
                      <p className="text-sm font-medium text-gray-900 dark:text-white">{w.asset_name}</p>
                    </td>
                    <td className="px-4 py-3 text-xs text-gray-500">{w.vendor_name||'—'}</td>
                    <td className="px-4 py-3"><Badge variant="default" size="sm">{w.warranty_type}</Badge></td>
                    <td className="px-4 py-3 text-xs text-gray-500">{w.start_date||'—'}</td>
                    <td className={`px-4 py-3 text-xs font-medium ${d!==null&&d<0?'text-red-600':d!==null&&d<=90?'text-amber-600':'text-gray-500 dark:text-slate-400'}`}>
                      {w.end_date||'—'}{d!==null&&d>=0&&d<=90&&<span className="ml-1">({d}d)</span>}
                    </td>
                    <td className="px-4 py-3"><Badge variant={badge.variant} size="sm">{badge.label}</Badge></td>
                    <td className="px-4 py-3 text-sm font-bold text-gray-700 dark:text-slate-300">{w.value?`$${Number(w.value).toLocaleString()}`:'—'}</td>
                    <td className="px-4 py-3">
                      <div className="flex gap-1">
                        <button onClick={()=>setSelected(w)} aria-label="View warranty" className="p-1.5 hover:bg-blue-50 dark:hover:bg-blue-900/30 rounded text-blue-500"><Eye className="w-3.5 h-3.5"/></button>
                        <button onClick={()=>openEdit(w)} aria-label="Edit warranty" className="p-1.5 hover:bg-gray-100 dark:hover:bg-slate-600 rounded text-gray-500"><Edit className="w-3.5 h-3.5"/></button>
                        <button onClick={()=>setDeleteItem(w)} aria-label="Delete warranty" className="p-1.5 hover:bg-red-50 dark:hover:bg-red-900/30 rounded text-red-500"><Trash2 className="w-3.5 h-3.5"/></button>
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

      <Modal isOpen={!!selected} onClose={()=>setSelected(null)} title={selected?.asset_name||'Warranty Detail'} size="xl">
        {selected && <WarrantyDetail warranty={selected} onEdit={()=>{openEdit(selected);setSelected(null);}} onDelete={()=>{setDeleteItem(selected);setSelected(null);}}/>}
      </Modal>

      <Modal isOpen={showCreate||!!editItem} onClose={()=>{setShowCreate(false);setEditItem(null);setForm({...EMPTY});}}
        title={editItem?`Edit: ${editItem.asset_name}`:'New Warranty'} size="xl">
        <div className="grid grid-cols-2 gap-4">
          <div className="col-span-2"><FormField label="Asset Name" value={form.asset_name||''} onChange={v=>setForm(p=>({...p,asset_name:v}))} required name="wan" placeholder="HVAC Unit A — Building A"/></div>
          <FormField label="Warranty Type" value={form.warranty_type} onChange={v=>setForm(p=>({...p,warranty_type:v}))} type="select" options={WARRANTY_TYPES} name="wat"/>
          <FormField label="Vendor" value={form.vendor_id||''} onChange={v=>setForm(p=>({...p,vendor_id:v}))} type="select" options={[{value:'',label:'— Select vendor —'},...vendorList.map(v=>({value:v.id,label:v.name}))]} name="waven"/>
          <FormField label="Start Date" value={form.start_date} onChange={v=>setForm(p=>({...p,start_date:v}))} type="date" name="wast"/>
          <FormField label="End Date"   value={form.end_date}   onChange={v=>setForm(p=>({...p,end_date:v}))}   type="date" name="waen"/>
          <FormField label="Value ($)"  value={form.value||''}  onChange={v=>setForm(p=>({...p,value:v}))}      type="number" name="waval"/>
          <FormField label="Claim Contact" value={form.claim_contact||''} onChange={v=>setForm(p=>({...p,claim_contact:v}))} name="wacc"/>
          <FormField label="Claim Phone"   value={form.claim_phone||''}   onChange={v=>setForm(p=>({...p,claim_phone:v}))}   name="wacp"/>
          <FormField label="Claim Email"   value={form.claim_email||''}   onChange={v=>setForm(p=>({...p,claim_email:v}))}   type="email" name="wace"/>
          <div className="col-span-2"><FormField label="Coverage Details" value={form.coverage_details||''} onChange={v=>setForm(p=>({...p,coverage_details:v}))} type="textarea" name="wacd" placeholder="What is and isn't covered…"/></div>
          <div className="col-span-2"><FormField label="Notes" value={form.notes||''} onChange={v=>setForm(p=>({...p,notes:v}))} type="textarea" name="wan2"/></div>
        </div>
        <div className="flex justify-end gap-3 pt-5 mt-2 border-t border-gray-200 dark:border-slate-700">
          <button onClick={()=>{setShowCreate(false);setEditItem(null);}} className="px-4 py-2 text-sm border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700">Cancel</button>
          <button onClick={handleSave} disabled={!form.asset_name||createM.isPending||editM.isPending}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50">
            {editItem?'Save Changes':'Add Warranty'}
          </button>
        </div>
      </Modal>

      <ConfirmDialog isOpen={!!deleteItem} onClose={()=>setDeleteItem(null)}
        onConfirm={()=>deleteM.mutate(deleteItem?.id)}
        title="Delete Warranty"
        message={`Delete warranty for ${deleteItem?.asset_name}? This cannot be undone.`}/>
    </div>
  );
}
