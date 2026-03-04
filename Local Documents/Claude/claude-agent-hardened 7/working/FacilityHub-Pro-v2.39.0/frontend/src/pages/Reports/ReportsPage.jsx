import { useState } from 'react';
import { FileText, Download, RefreshCw, BarChart3, ClipboardList, ShieldCheck, Package } from 'lucide-react';
import { reportsApi, downloadBlob } from '../../api/client';
import { useToast } from '../../components/shared/Toast';

const REPORTS = [
  {
    id: 'maintenance',
    title: 'Maintenance Summary',
    description: 'Work orders, costs, completion rates, and overdue items for a selected time period.',
    icon: ClipboardList,
    color: 'blue',
    params: [{ key: 'days', label: 'Period', type: 'select', options: [
      { label: 'Last 7 days', value: '7' },
      { label: 'Last 30 days', value: '30' },
      { label: 'Last 90 days', value: '90' },
      { label: 'Last 365 days', value: '365' },
    ], default: '30' }],
  },
  {
    id: 'assets',
    title: 'Asset Register',
    description: 'Full asset listing with status, health scores, criticality, and replacement values.',
    icon: Package,
    color: 'emerald',
    params: [
      { key: 'status', label: 'Status Filter', type: 'select', options: [
        { label: 'All statuses', value: '' },
        { label: 'Operational', value: 'operational' },
        { label: 'Maintenance', value: 'maintenance' },
        { label: 'Out of Service', value: 'out-of-service' },
      ], default: '' },
    ],
  },
  {
    id: 'compliance',
    title: 'Compliance Status',
    description: 'Compliance checklist items — overdue, pending, and completed — across all buildings.',
    icon: ShieldCheck,
    color: 'amber',
    params: [],
  },
];

const colorMap = {
  blue:    { bg: 'bg-blue-50 dark:bg-blue-900/20',    icon: 'text-blue-600 dark:text-blue-400',   btn: 'bg-blue-600 hover:bg-blue-700' },
  emerald: { bg: 'bg-emerald-50 dark:bg-emerald-900/20', icon: 'text-emerald-600 dark:text-emerald-400', btn: 'bg-emerald-600 hover:bg-emerald-700' },
  amber:   { bg: 'bg-amber-50 dark:bg-amber-900/20',  icon: 'text-amber-600 dark:text-amber-400', btn: 'bg-amber-600 hover:bg-amber-700' },
};

function ReportCard({ report }) {
  const toast = useToast();
  const [loading, setLoading] = useState(false);
  const [params, setParams] = useState(() =>
    Object.fromEntries(report.params.map(p => [p.key, p.default ?? '']))
  );
  const col = colorMap[report.color];
  const Icon = report.icon;

  const generate = async () => {
    setLoading(true);
    try {
      const res = await reportsApi[report.id](params);
      const date = new Date().toISOString().slice(0, 10);
      downloadBlob(new Blob([res.data], { type: 'application/pdf' }), `${report.id}-${date}.pdf`);
      toast(`${report.title} generated`, 'success');
    } catch (e) {
      toast(e.response?.data?.error || 'Failed to generate report', 'error');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="bg-white dark:bg-slate-800 rounded-2xl border border-gray-200 dark:border-slate-700 p-6 flex flex-col gap-4">
      <div className="flex items-start gap-4">
        <div className={`p-3 rounded-xl ${col.bg}`}>
          <Icon className={`w-6 h-6 ${col.icon}`} />
        </div>
        <div className="flex-1 min-w-0">
          <h3 className="font-semibold text-gray-900 dark:text-white">{report.title}</h3>
          <p className="text-sm text-gray-500 dark:text-slate-400 mt-1 leading-relaxed">{report.description}</p>
        </div>
      </div>

      {report.params.length > 0 && (
        <div className="grid grid-cols-1 gap-3 pt-1">
          {report.params.map(p => (
            <div key={p.key}>
              <label htmlFor={`report-${report.id}-${p.key}`} className="block text-xs font-medium text-gray-600 dark:text-slate-400 mb-1">{p.label}</label>
              {p.type === 'select' && (
                <select
                  id={`report-${report.id}-${p.key}`}
                  value={params[p.key]}
                  onChange={e => setParams(prev => ({ ...prev, [p.key]: e.target.value }))}
                  className="w-full px-3 py-2 text-sm border border-gray-300 dark:border-slate-600 rounded-lg bg-white dark:bg-slate-700 text-gray-900 dark:text-white focus:ring-2 focus:ring-blue-500 focus:outline-none">
                  {p.options.map(o => <option key={o.value} value={o.value}>{o.label}</option>)}
                </select>
              )}
            </div>
          ))}
        </div>
      )}

      <button
        onClick={generate}
        disabled={loading}
        className={`w-full py-2.5 text-sm font-medium text-white rounded-xl flex items-center justify-center gap-2 transition-colors disabled:opacity-60 ${col.btn}`}>
        {loading
          ? <><RefreshCw className="w-4 h-4 animate-spin"/>Generating…</>
          : <><Download className="w-4 h-4"/>Generate PDF</>}
      </button>
    </div>
  );
}

export default function ReportsPage() {
  return (
    <div className="max-w-5xl space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-gray-900 dark:text-white flex items-center gap-3">
          <BarChart3 className="w-7 h-7 text-blue-600" />
          Reports
        </h1>
        <p className="text-gray-500 dark:text-slate-400 mt-1">
          Generate and download PDF reports for maintenance, assets, and compliance.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-5">
        {REPORTS.map(r => <ReportCard key={r.id} report={r} />)}
      </div>

      <div className="bg-blue-50 dark:bg-blue-900/20 border border-blue-200 dark:border-blue-800 rounded-2xl p-5">
        <div className="flex items-start gap-3">
          <FileText className="w-5 h-5 text-blue-600 dark:text-blue-400 flex-shrink-0 mt-0.5" />
          <div>
            <p className="text-sm font-medium text-blue-800 dark:text-blue-300">Work Order PDFs</p>
            <p className="text-sm text-blue-700 dark:text-blue-400 mt-0.5">
              Individual work order PDFs can be generated from the Work Orders page — open any work order and click <strong>Export PDF</strong> in the detail view.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
