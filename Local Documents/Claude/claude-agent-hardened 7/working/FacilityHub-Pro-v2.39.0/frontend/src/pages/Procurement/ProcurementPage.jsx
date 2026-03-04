import { useState, useEffect } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Plus, Edit, Trash2, Eye, Download, ShoppingCart,
  CheckCircle, Clock, AlertTriangle, DollarSign,
  Search, X, ChevronUp, ChevronDown, Send, ThumbsUp,
  Package, FileText
} from 'lucide-react';
import { procurementApi, vendorsApi } from '../../api/client';
import { Badge, Modal, ConfirmDialog, FormField, Pagination, StatCard } from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';

const PO_STATUSES = ['draft','submitted','approved','ordered','received','cancelled'];
const EMPTY = {
  po_number_manual:'', vendor_id:'', description:'', line_items:'',
  estimated_total:'', requested_by:'', department:'', notes:'',
  required_date:'', budget_code:'',
};

const statusColor = s => ({
  draft:'default', submitted:'info', approved:'success',
  ordered:'primary', received:'success', cancelled:'danger'
})[s] || 'default';

const statusIcon = s => ({
  draft: FileText, submitted: Send, approved: ThumbsUp,
  ordered: Package, received: CheckCircle, cancelled: AlertTriangle,
})[s] || FileText;

const SortIcon = ({ field, sort, dir }) =>
  sort===field
    ? dir==='asc' ? <ChevronUp className="w-3 h-3 ml-0.5"/> : <ChevronDown className="w-3 h-3 ml-0.5"/>
    : <ChevronUp className="w-3 h-3 ml-0.5 opacity-20"/>;

// ── Line items editor ─────────────────────────────────────────
const LineItemEditor = ({ value, onChange }) => {
  const [items, setItems] = useState(() => {
    try { return JSON.parse(value || '[]'); } catch { return []; }
  });

  const update = (i, key, val) => {
    const next = items.map((r, idx) => idx===i ? {...r, [key]: val} : r);
    setItems(next);
    onChange(JSON.stringify(next));
  };
  const addRow = () => {
    const next = [...items, { description:'', qty:1, unit_cost:'', total:'' }];
    setItems(next);
    onChange(JSON.stringify(next));
  };
  const removeRow = i => {
    const next = items.filter((_,idx)=>idx!==i);
    setItems(next);
    onChange(JSON.stringify(next));
  };

  const grandTotal = items.reduce((a,r)=>a+Number(r.qty||0)*Number(r.unit_cost||0),0);

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between mb-1">
        <p className="text-sm font-medium text-gray-700 dark:text-slate-300">Line Items</p>
        <button type="button" onClick={addRow}
          className="text-xs px-2 py-1 bg-blue-50 dark:bg-blue-900/30 text-blue-600 rounded hover:bg-blue-100">
          + Add Item
        </button>
      </div>
      {items.length > 0 && (
        <div className="border border-gray-200 dark:border-slate-600 rounded-lg overflow-hidden">
          <table className="w-full text-xs" aria-label="Line items">
            <thead className="bg-gray-50 dark:bg-slate-700">
              <tr>
                <th className="px-2 py-1.5 text-left text-gray-500 font-medium">Description</th>
                <th className="px-2 py-1.5 text-center text-gray-500 font-medium w-12">Qty</th>
                <th className="px-2 py-1.5 text-right text-gray-500 font-medium w-24">Unit Cost</th>
                <th className="px-2 py-1.5 text-right text-gray-500 font-medium w-24">Total</th>
                <th className="w-8"/>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-100 dark:divide-slate-700">
              {items.map((row, i) => {
                const rowTotal = Number(row.qty||0)*Number(row.unit_cost||0);
                return (
                  <tr key={i}>
                    <td className="px-2 py-1">
                      <input value={row.description||''} onChange={e=>update(i,'description',e.target.value)}
                        placeholder="Part or service description" aria-label={`Line item ${i+1} description`}
                        className="w-full bg-transparent border-none outline-none text-xs text-gray-900 dark:text-white placeholder-gray-400"/>
                    </td>
                    <td className="px-2 py-1">
                      <input type="number" value={row.qty||''} onChange={e=>update(i,'qty',e.target.value)} min="1"
                        aria-label={`Line item ${i+1} quantity`}
                        className="w-12 bg-transparent border-none outline-none text-xs text-center text-gray-900 dark:text-white"/>
                    </td>
                    <td className="px-2 py-1">
                      <input type="number" value={row.unit_cost||''} onChange={e=>update(i,'unit_cost',e.target.value)}
                        placeholder="0.00" aria-label={`Line item ${i+1} unit cost`}
                        className="w-24 bg-transparent border-none outline-none text-xs text-right text-gray-900 dark:text-white placeholder-gray-400"/>
                    </td>
                    <td className="px-2 py-1 text-right font-medium text-gray-700 dark:text-slate-300">
                      {rowTotal > 0 ? `$${rowTotal.toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2})}` : '—'}
                    </td>
                    <td className="px-1 py-1">
                      <button type="button" onClick={()=>removeRow(i)} aria-label={`Remove line item ${i+1}`} className="text-gray-400 hover:text-red-500 p-0.5">
                        <X className="w-3 h-3" aria-hidden="true"/>
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
            {grandTotal > 0 && (
              <tfoot className="bg-gray-50 dark:bg-slate-700/50">
                <tr>
                  <td colSpan={3} className="px-2 py-1.5 text-right font-bold text-gray-700 dark:text-slate-200 text-xs">Grand Total</td>
                  <td className="px-2 py-1.5 text-right font-bold text-blue-600 dark:text-blue-400 text-xs">
                    ${grandTotal.toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2})}
                  </td>
                  <td/>
                </tr>
              </tfoot>
            )}
          </table>
        </div>
      )}
      {items.length === 0 && (
        <button type="button" onClick={addRow}
          className="w-full py-3 border-2 border-dashed border-gray-200 dark:border-slate-600 rounded-lg text-xs text-gray-400 hover:text-blue-500 hover:border-blue-300 transition-colors">
          Click to add line items
        </button>
      )}
    </div>
  );
};

// ── PO Detail modal ────────────────────────────────────────────
const PODetail = ({ po, onEdit, onDelete, onSubmit, onApprove, submitM, approveM }) => {
  const [tab, setTab] = useState('details');
  let lineItems = [];
  try { lineItems = JSON.parse(po.line_items || '[]'); } catch { /* intentionally empty */ }
  const StatusIcon = statusIcon(po.status);
  const computedTotal = lineItems.reduce((a,r)=>a+Number(r.qty||0)*Number(r.unit_cost||0),0);
  const displayTotal  = computedTotal > 0 ? computedTotal : Number(po.estimated_total || 0);

  return (
    <div className="space-y-4">
      {/* Header strip */}
      <div className="flex items-start justify-between">
        <div>
          <div className="flex items-center gap-2 mb-1">
            <span className="font-mono text-sm font-bold text-blue-600 dark:text-blue-400">{po.po_number}</span>
            <Badge variant={statusColor(po.status)} size="sm">{po.status}</Badge>
          </div>
          <h3 className="font-bold text-gray-900 dark:text-white">{po.description}</h3>
          <p className="text-sm text-gray-500 dark:text-slate-400">{po.vendor_name || 'No vendor'} · {po.department || 'No department'}</p>
        </div>
        <div className={`w-12 h-12 rounded-xl flex items-center justify-center ${
          po.status==='received'?'bg-emerald-100 dark:bg-emerald-900/40':
          po.status==='cancelled'?'bg-red-100 dark:bg-red-900/40':
          po.status==='approved'||po.status==='ordered'?'bg-blue-100 dark:bg-blue-900/40':
          'bg-gray-100 dark:bg-slate-700'
        }`}>
          <StatusIcon className={`w-6 h-6 ${
            po.status==='received'?'text-emerald-600':
            po.status==='cancelled'?'text-red-600':
            po.status==='approved'||po.status==='ordered'?'text-blue-600':'text-gray-500'
          }`}/>
        </div>
      </div>

      {/* Total banner */}
      <div className="bg-blue-50 dark:bg-blue-900/20 border border-blue-100 dark:border-blue-800 rounded-xl p-4 flex items-center justify-between">
        <span className="text-sm font-medium text-blue-700 dark:text-blue-300">PO Total</span>
        <span className="text-2xl font-bold text-blue-700 dark:text-blue-300">
          ${displayTotal.toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2})}
        </span>
      </div>

      {/* Tabs */}
      <div className="flex border-b border-gray-200 dark:border-slate-700">
        {['details','line items','timeline'].map(t=>(
          <button key={t} onClick={()=>setTab(t)}
            className={`px-4 py-2.5 text-sm font-medium capitalize border-b-2 transition-colors ${
              tab===t?'border-blue-500 text-blue-600 dark:text-blue-400':'border-transparent text-gray-500 hover:text-gray-700 dark:hover:text-slate-300'
            }`}>{t}</button>
        ))}
      </div>

      {tab==='details' && (
        <div className="grid grid-cols-2 gap-x-8 text-sm">
          {[
            ['PO Number',    po.po_number],
            ['Vendor',       po.vendor_name||'—'],
            ['Requested By', po.requested_by||'—'],
            ['Department',   po.department||'—'],
            ['Budget Code',  po.budget_code||'—'],
            ['Required Date',po.required_date||'—'],
            ['Created',      new Date(po.created_at).toLocaleDateString()],
            ['Updated',      new Date(po.updated_at).toLocaleDateString()],
          ].map(([k,v])=>(
            <div key={k} className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
              <span className="text-gray-500">{k}</span>
              <span className="font-medium text-gray-900 dark:text-white">{v}</span>
            </div>
          ))}
          {po.notes && (
            <div className="col-span-2 mt-3 p-3 bg-gray-50 dark:bg-slate-700 rounded-lg text-xs">
              <h3 className="font-semibold mb-1 text-sm">Notes</h3>
              <p className="text-gray-600 dark:text-slate-300">{po.notes}</p>
            </div>
          )}
        </div>
      )}

      {tab==='line items' && (
        <div>
          {lineItems.length === 0 ? (
            <p className="text-sm text-gray-400 text-center py-6">No line items recorded on this PO</p>
          ) : (
            <div className="border border-gray-200 dark:border-slate-600 rounded-lg overflow-hidden">
              <table className="w-full text-sm" aria-label="Purchase order line items">
                <thead className="bg-gray-50 dark:bg-slate-700">
                  <tr>
                    <th className="px-4 py-2 text-left text-xs font-semibold text-gray-500">#</th>
                    <th className="px-4 py-2 text-left text-xs font-semibold text-gray-500">Description</th>
                    <th className="px-4 py-2 text-center text-xs font-semibold text-gray-500">Qty</th>
                    <th className="px-4 py-2 text-right text-xs font-semibold text-gray-500">Unit Cost</th>
                    <th className="px-4 py-2 text-right text-xs font-semibold text-gray-500">Total</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-100 dark:divide-slate-700">
                  {lineItems.map((r,i)=>(
                    <tr key={i}>
                      <td className="px-4 py-2 text-xs text-gray-400">{i+1}</td>
                      <td className="px-4 py-2 text-sm text-gray-900 dark:text-white">{r.description}</td>
                      <td className="px-4 py-2 text-sm text-center text-gray-700 dark:text-slate-300">{r.qty}</td>
                      <td className="px-4 py-2 text-sm text-right text-gray-700 dark:text-slate-300">
                        {r.unit_cost?`$${Number(r.unit_cost).toFixed(2)}`:'—'}
                      </td>
                      <td className="px-4 py-2 text-sm text-right font-medium text-gray-900 dark:text-white">
                        {r.qty&&r.unit_cost?`$${(Number(r.qty)*Number(r.unit_cost)).toFixed(2)}`:'—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
                <tfoot className="bg-gray-50 dark:bg-slate-700/50">
                  <tr>
                    <td colSpan={4} className="px-4 py-2 text-right text-xs font-bold text-gray-700 dark:text-slate-200">Total</td>
                    <td className="px-4 py-2 text-right text-sm font-bold text-blue-600 dark:text-blue-400">
                      ${computedTotal.toFixed(2)}
                    </td>
                  </tr>
                </tfoot>
              </table>
            </div>
          )}
        </div>
      )}

      {tab==='timeline' && (
        <div className="space-y-3">
          {[
            { label:'Draft created', time: po.created_at, show: true },
            { label:'Submitted for approval', time: po.submitted_at, show: ['submitted','approved','ordered','received'].includes(po.status) },
            { label:'Approved', time: po.approved_at, show: ['approved','ordered','received'].includes(po.status) },
            { label:'Order placed', time: po.ordered_at, show: ['ordered','received'].includes(po.status) },
            { label:'Received', time: po.received_at, show: po.status==='received' },
          ].filter(e=>e.show).map((e,i) => (
            <div key={i} className="flex items-start gap-3">
              <div className="w-6 h-6 rounded-full bg-blue-100 dark:bg-blue-900/40 flex items-center justify-center flex-shrink-0">
                <span className="text-blue-600 text-[10px] font-bold">{i+1}</span>
              </div>
              <div>
                <p className="text-sm font-medium text-gray-800 dark:text-white">{e.label}</p>
                <p className="text-xs text-gray-400">{e.time ? new Date(e.time).toLocaleString() : 'Pending'}</p>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Workflow actions */}
      <div className="border-t border-gray-200 dark:border-slate-700 pt-4 flex flex-wrap gap-2">
        {po.status === 'draft' && (
          <button onClick={()=>onSubmit(po.id)} disabled={submitM.isPending}
            className="px-3 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50 flex items-center gap-1.5">
            <Send className="w-4 h-4"/>Submit for Approval
          </button>
        )}
        {po.status === 'submitted' && (
          <button onClick={()=>onApprove(po.id)} disabled={approveM.isPending}
            className="px-3 py-2 text-sm bg-emerald-600 text-white rounded-lg hover:bg-emerald-700 disabled:opacity-50 flex items-center gap-1.5">
            <ThumbsUp className="w-4 h-4"/>Approve
          </button>
        )}
        <button onClick={onEdit}
          className="px-3 py-2 text-sm bg-gray-100 dark:bg-slate-700 text-gray-700 dark:text-slate-300 rounded-lg hover:bg-gray-200 flex items-center gap-1.5">
          <Edit className="w-4 h-4"/>Edit
        </button>
        <button onClick={onDelete}
          className="px-3 py-2 text-sm border border-red-300 text-red-600 rounded-lg hover:bg-red-50 flex items-center gap-1.5">
          <Trash2 className="w-4 h-4"/>Delete
        </button>
      </div>
    </div>
  );
};

// ── Main page ─────────────────────────────────────────────────
export default function ProcurementPage() {
  const qc    = useQueryClient();
  const toast = useToast();

  const [page,   setPage]   = useState(1);
  const [search, setSearch] = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [status, setStatus] = useState('');
  const [vendor, setVendor] = useState('');
  const [sort,   setSort]   = useState('created_at');
  const [dir,    setDir]    = useState('desc');

  const [selected,   setSelected]   = useState(null);
  const [showCreate, setShowCreate] = useState(false);
  const [editItem,   setEditItem]   = useState(null);
  const [deleteItem, setDeleteItem] = useState(null);
  const [form,       setForm]       = useState({ ...EMPTY });

  useEffect(()=>{const t=setTimeout(()=>setDebouncedSearch(search),350);return()=>clearTimeout(t);},[search]);
  useEffect(()=>setPage(1),[debouncedSearch,status,vendor]);

  const { data, isLoading } = useQuery({
    queryKey: ['procurement',{page,search:debouncedSearch,status,vendor,sort,dir}],
    queryFn: ()=>procurementApi.list({page,limit:25,search:debouncedSearch,status,vendor,sort,dir}).then(r=>r.data),
    keepPreviousData: true,
  });
  const { data: vendors = [] } = useQuery({
    queryKey: ['vendors-list'],
    queryFn: ()=>vendorsApi.list({limit:200}).then(r=>r.data?.data||[]),
  });

  const createM = useMutation({
    mutationFn: procurementApi.create,
    onSuccess: r=>{ qc.invalidateQueries(['procurement']); toast(`${r.data.po_number||'PO'} created`,'success'); setShowCreate(false); setForm({...EMPTY}); },
    onError: e=>toast(e.response?.data?.error||'Failed','error'),
  });
  const editM = useMutation({
    mutationFn:({id,data})=>procurementApi.update(id,data),
    onSuccess:()=>{ qc.invalidateQueries(['procurement']); toast('Updated','success'); setEditItem(null); },
    onError:e=>toast(e.response?.data?.error||'Failed','error'),
  });
  const deleteM = useMutation({
    mutationFn: procurementApi.delete,
    onSuccess:()=>{ qc.invalidateQueries(['procurement']); toast('Deleted','info'); setDeleteItem(null); setSelected(null); },
    onError:()=>toast('Failed','error'),
  });
  const submitM = useMutation({
    mutationFn: procurementApi.submit,
    onSuccess:()=>{ qc.invalidateQueries(['procurement']); toast('Submitted for approval','success'); setSelected(null); },
    onError:()=>toast('Failed','error'),
  });
  const approveM = useMutation({
    mutationFn: procurementApi.approve,
    onSuccess:()=>{ qc.invalidateQueries(['procurement']); toast('PO approved','success'); setSelected(null); },
    onError:()=>toast('Failed','error'),
  });

  const openEdit = po=>{
    setForm({...EMPTY,...po,vendor_id:po.vendor_id||''});
    setEditItem(po);
  };
  const handleSave = ()=>{
    if (!form.description.trim()) return toast('Description required','error');
    const payload = {
      ...form,
      estimated_total: form.estimated_total ? Number(form.estimated_total) : null,
    };
    if (editItem) editM.mutate({id:editItem.id,data:payload});
    else          createM.mutate(payload);
  };
  const handleSort = f=>{ if(sort===f) setDir(d=>d==='asc'?'desc':'asc'); else{setSort(f);setDir('asc');} setPage(1); };

  const exportCSV = ()=>{
    const rows = pos;
    if (!rows.length) return;
    const ks=['po_number','description','vendor_name','status','department','estimated_total','required_date','requested_by'];
    const csv=[ks.join(','),...rows.map(r=>ks.map(k=>JSON.stringify(r[k]??'')).join(','))].join('\n');
    const url=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
    Object.assign(document.createElement('a'),{href:url,download:'purchase-orders.csv'}).click();
    URL.revokeObjectURL(url);
    toast(`Exported ${rows.length} POs`,'success');
  };

  const pos        = data?.data  || [];
  const total      = data?.total || 0;
  const drafts     = pos.filter(p=>p.status==='draft').length;
  const pending    = pos.filter(p=>p.status==='submitted').length;
  const approved   = pos.filter(p=>['approved','ordered'].includes(p.status)).length;
  const totalSpend = pos.filter(p=>['approved','ordered','received'].includes(p.status))
    .reduce((a,p)=>a+Number(p.estimated_total||0),0);

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-white">Procurement</h1>
          <p className="text-sm text-gray-500 dark:text-slate-400">{total} purchase orders · draft → submit → approve → order → receive</p>
        </div>
        <div className="flex gap-2">
          <button onClick={exportCSV}
            className="px-3 py-2 text-sm bg-white dark:bg-slate-700 border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 flex items-center gap-1.5 text-gray-700 dark:text-slate-300">
            <Download className="w-4 h-4"/>Export
          </button>
          <button onClick={()=>{ setForm({...EMPTY}); setShowCreate(true); }}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 flex items-center gap-1.5">
            <Plus className="w-4 h-4"/>New PO
          </button>
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatCard label="Drafts"        value={drafts}   icon={FileText}    color="default" loading={isLoading}/>
        <StatCard label="Pending Approval" value={pending} icon={Clock}    color="amber"   loading={isLoading}/>
        <StatCard label="Approved/Ordered" value={approved} icon={CheckCircle} color="emerald" loading={isLoading}/>
        <StatCard label="Approved Spend"  value={`$${Math.round(totalSpend).toLocaleString()}`} icon={DollarSign} color="blue" loading={isLoading}/>
      </div>

      {/* Kanban status lane strip */}
      <div className="grid grid-cols-5 gap-2 text-center">
        {PO_STATUSES.filter(s=>s!=='cancelled').map(s=>{
          const cnt = pos.filter(p=>p.status===s).length;
          const color = {draft:'bg-gray-100 text-gray-600 dark:bg-slate-700 dark:text-slate-400', submitted:'bg-blue-100 text-blue-700 dark:bg-blue-900/40 dark:text-blue-300', approved:'bg-emerald-100 text-emerald-700 dark:bg-emerald-900/40 dark:text-emerald-300', ordered:'bg-violet-100 text-violet-700 dark:bg-violet-900/40 dark:text-violet-300', received:'bg-teal-100 text-teal-700 dark:bg-teal-900/40 dark:text-teal-300'}[s]||'bg-gray-100';
          return (
            <button key={s} onClick={()=>setStatus(status===s?'':s)}
              className={`rounded-lg p-2.5 transition-all border-2 ${status===s?'border-blue-500':'border-transparent'} ${color}`}>
              <p className="text-xl font-bold">{cnt}</p>
              <p className="text-xs capitalize font-medium mt-0.5">{s}</p>
            </button>
          );
        })}
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 p-3">
        <div className="flex flex-wrap gap-2 items-center">
          <div className="relative">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-gray-400"/>
            <input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search PO # or description…"
              className="pl-9 pr-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500 w-48"/>
            {search && <button onClick={()=>setSearch('')} aria-label="Clear search" className="absolute right-2 top-1/2 -translate-y-1/2"><X className="w-3.5 h-3.5 text-gray-400"/></button>}
          </div>
          <select value={vendor} onChange={e=>setVendor(e.target.value)} aria-label="Filter by vendor"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Vendors</option>
            {vendors.map(v=><option key={v.id} value={v.id}>{v.name}</option>)}
          </select>
          {(search||status||vendor) && (
            <button onClick={()=>{setSearch('');setStatus('');setVendor('');}} className="px-2.5 py-1.5 text-xs text-gray-500 hover:text-red-500 flex items-center gap-1 border border-gray-200 dark:border-slate-600 rounded-lg">
              <X className="w-3.5 h-3.5"/>Clear
            </button>
          )}
          <span className="text-sm text-gray-500 ml-auto">{total} POs</span>
        </div>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 overflow-hidden">
        <div className="overflow-x-auto" role="region" aria-live="polite" aria-label="Table results">
          <table className="w-full">
            <thead className="bg-gray-50 dark:bg-slate-700 border-b border-gray-200 dark:border-slate-700">
              <tr>
                {[['po_number','PO #'],['description','Description'],['vendor','Vendor'],
                  ['status','Status'],['department','Dept'],['estimated_total','Amount'],
                  ['required_date','Required'],['requested_by','Requestor'],['created_at','Created']].map(([f,l])=>(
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
                <tr key={i}>{Array.from({length:10},(_,j)=><td key={j} className="px-4 py-3"><div className="h-4 bg-gray-200 dark:bg-slate-700 rounded animate-pulse"/></td>)}</tr>
              )) : pos.length===0 ? (
                <tr><td colSpan={10} className="py-16 text-center">
                  <ShoppingCart className="w-10 h-10 text-gray-300 mx-auto mb-3"/>
                  <p className="text-gray-500 font-medium">No purchase orders</p>
                  <p className="text-xs text-gray-400 mt-1">{(search||status)?`No POs match your filters`:'Create your first purchase order to get started'}</p>
                  {!(search||status) && <button onClick={()=>{setForm({...EMPTY});setShowCreate(true);}} className="mt-3 px-4 py-1.5 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700">Create First PO</button>}
                </td></tr>
              ) : pos.map(po=>(
                <tr key={po.id} className="hover:bg-gray-50 dark:hover:bg-slate-700/40 transition-colors">
                  <td className="px-4 py-3 cursor-pointer" onClick={()=>setSelected(po)}>
                    <span className="font-mono text-xs font-bold text-blue-600 dark:text-blue-400">{po.po_number}</span>
                  </td>
                  <td className="px-4 py-3 cursor-pointer max-w-[160px]" onClick={()=>setSelected(po)}>
                    <p className="text-sm font-medium text-gray-900 dark:text-white truncate">{po.description}</p>
                  </td>
                  <td className="px-4 py-3 text-xs text-gray-500 max-w-[100px] truncate">{po.vendor_name||'—'}</td>
                  <td className="px-4 py-3"><Badge variant={statusColor(po.status)} size="sm">{po.status}</Badge></td>
                  <td className="px-4 py-3 text-xs text-gray-500">{po.department||'—'}</td>
                  <td className="px-4 py-3 text-sm font-bold text-gray-900 dark:text-white">
                    {po.estimated_total ? `$${Number(po.estimated_total).toLocaleString()}` : '—'}
                  </td>
                  <td className="px-4 py-3 text-xs text-gray-500">{po.required_date||'—'}</td>
                  <td className="px-4 py-3 text-xs text-gray-500">{po.requested_by||'—'}</td>
                  <td className="px-4 py-3 text-xs text-gray-500">{new Date(po.created_at).toLocaleDateString()}</td>
                  <td className="px-4 py-3">
                    <div className="flex gap-1">
                      {po.status==='draft' && (
                        <button onClick={()=>submitM.mutate(po.id)} disabled={submitM.isPending}
                          className="p-1.5 hover:bg-blue-50 dark:hover:bg-blue-900/30 rounded text-blue-500" aria-label="Submit PO" title="Submit"><Send className="w-3.5 h-3.5"/></button>
                      )}
                      {po.status==='submitted' && (
                        <button onClick={()=>approveM.mutate(po.id)} disabled={approveM.isPending}
                          className="p-1.5 hover:bg-emerald-50 dark:hover:bg-emerald-900/30 rounded text-emerald-500" aria-label="Approve PO" title="Approve"><ThumbsUp className="w-3.5 h-3.5"/></button>
                      )}
                      <button onClick={()=>setSelected(po)} aria-label="View PO" className="p-1.5 hover:bg-blue-50 dark:hover:bg-blue-900/30 rounded text-blue-500"><Eye className="w-3.5 h-3.5"/></button>
                      <button onClick={()=>openEdit(po)} aria-label="Edit PO" className="p-1.5 hover:bg-gray-100 dark:hover:bg-slate-600 rounded text-gray-500"><Edit className="w-3.5 h-3.5"/></button>
                      <button onClick={()=>setDeleteItem(po)} aria-label="Delete PO" className="p-1.5 hover:bg-red-50 dark:hover:bg-red-900/30 rounded text-red-500"><Trash2 className="w-3.5 h-3.5"/></button>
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
        title={selected?`${selected.po_number} — ${selected.description}`:'PO Detail'} size="xl">
        {selected && (
          <PODetail
            po={selected}
            onEdit={()=>{ openEdit(selected); setSelected(null); }}
            onDelete={()=>{ setDeleteItem(selected); setSelected(null); }}
            onSubmit={id=>submitM.mutate(id)}
            onApprove={id=>approveM.mutate(id)}
            submitM={submitM}
            approveM={approveM}
          />
        )}
      </Modal>

      <Modal isOpen={showCreate||!!editItem} onClose={()=>{setShowCreate(false);setEditItem(null);setForm({...EMPTY});}}
        title={editItem?`Edit: ${editItem.po_number}`:'New Purchase Order'} size="xl">
        <div className="grid grid-cols-2 gap-4">
          <div className="col-span-2">
            <FormField label="Description" value={form.description} onChange={v=>setForm(p=>({...p,description:v}))} required name="pod" placeholder="What are you purchasing?"/>
          </div>
          <FormField label="Vendor" value={form.vendor_id} onChange={v=>setForm(p=>({...p,vendor_id:v}))}
            type="select" options={[{value:'',label:'— Select vendor —'},...vendors.map(v=>({value:v.id,label:v.name}))]} name="pov"/>
          <FormField label="Required Date" value={form.required_date} onChange={v=>setForm(p=>({...p,required_date:v}))} type="date" name="pord"/>
          <FormField label="Requested By" value={form.requested_by} onChange={v=>setForm(p=>({...p,requested_by:v}))} name="porb" placeholder="Your name"/>
          <FormField label="Department" value={form.department} onChange={v=>setForm(p=>({...p,department:v}))} name="podept"/>
          <FormField label="Budget Code" value={form.budget_code} onChange={v=>setForm(p=>({...p,budget_code:v}))} name="pobc" placeholder="MAINT-2024-Q1"/>
          <FormField label="Est. Total ($)" value={form.estimated_total} onChange={v=>setForm(p=>({...p,estimated_total:v}))} type="number" name="poet"/>
          <div className="col-span-2">
            <LineItemEditor
              value={form.line_items}
              onChange={v=>setForm(p=>({...p,line_items:v}))}
            />
          </div>
          <div className="col-span-2">
            <FormField label="Notes" value={form.notes} onChange={v=>setForm(p=>({...p,notes:v}))} type="textarea" name="ponotes"/>
          </div>
        </div>
        <div className="flex justify-end gap-3 pt-5 mt-2 border-t border-gray-200 dark:border-slate-700">
          <button onClick={()=>{setShowCreate(false);setEditItem(null);}} className="px-4 py-2 text-sm border border-gray-200 dark:border-slate-600 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-700">Cancel</button>
          <button onClick={handleSave} disabled={!form.description||createM.isPending||editM.isPending}
            className="px-4 py-2 text-sm bg-blue-600 text-white rounded-lg hover:bg-blue-700 disabled:opacity-50">
            {editItem?'Save Changes':'Create Draft PO'}
          </button>
        </div>
      </Modal>

      <ConfirmDialog isOpen={!!deleteItem} onClose={()=>setDeleteItem(null)}
        onConfirm={()=>deleteM.mutate(deleteItem?.id)}
        title="Delete Purchase Order"
        message={`Delete ${deleteItem?.po_number}? This cannot be undone.`}/>
    </div>
  );
}
