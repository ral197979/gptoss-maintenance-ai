import { useState, useEffect } from 'react';
import { useQuery, useMutation } from '@tanstack/react-query';
import { useNavigate } from 'react-router-dom';
import {
  Building2, Wrench, Package, Wifi, Shield, FileText,
  AlertTriangle, Plus, TrendingUp,
  ArrowRight, Calendar, Cpu, Activity, RefreshCw, Settings, Eye, EyeOff,
} from 'lucide-react';
import { StatCard, Badge, ProgressBar, SectionCard } from '../../components/shared/index.jsx';
import { dashboardApi, workOrdersApi, requestsApi, analyticsApi, preferencesApi } from '../../api/client';
import { useAuthStore } from '../../context/authStore';
import {
  AreaChart, Area,
  XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts';

const priorityDot = p => ({ emergency:'bg-red-500', high:'bg-amber-500', medium:'bg-blue-400', low:'bg-gray-300' })[p] || 'bg-gray-300';
const statusColor  = s => ({ completed:'success', closed:'success', 'in-progress':'primary', assigned:'info', open:'default', 'on-hold':'warning' })[s] || 'default';

// ── Quick action button ───────────────────────────────────────
const QuickAction = ({ icon: Icon, label, color, onClick }) => (
  <button onClick={onClick} aria-label={`Go to ${label}`} className={`flex flex-col items-center gap-2 p-4 rounded-xl border-2 border-dashed transition-all hover:shadow-md ${color} group`}>
    <Icon className="w-5 h-5 group-hover:scale-110 transition-transform" />
    <span className="text-xs font-semibold text-center leading-tight">{label}</span>
  </button>
);

export default function Dashboard() {
  const navigate = useNavigate();
  const { user, can: _can } = useAuthStore();

  // ── Widget customization — server-persisted via /api/preferences ──
  const WIDGET_DEFAULTS = [
    { id: 'kpis',       label: 'KPI Cards',             visible: true  },
    { id: 'quickact',   label: 'Quick Actions',          visible: true  },
    { id: 'chart',      label: 'Work Order Trend Chart', visible: true  },
    { id: 'backlog',    label: 'WO Backlog by Priority', visible: true  },
    { id: 'recent-wo',  label: 'Recent Work Orders',     visible: true  },
    { id: 'recent-sr',  label: 'Recent Service Requests',visible: true  },
    { id: 'modules',    label: 'Module Summary',         visible: true  },
  ];

  // Merge saved visibility with defaults (handles new widgets added after save)
  const mergeWidgets = (saved) => {
    if (!saved) return WIDGET_DEFAULTS;
    return WIDGET_DEFAULTS.map(w => ({
      ...w,
      visible: saved.find(s => s.id === w.id)?.visible ?? w.visible,
    }));
  };

  // Load from server; fall back to localStorage during hydration
  const { data: serverPrefs } = useQuery({
    queryKey: ['user-preferences'],
    queryFn: () => preferencesApi.get().then(r => r.data),
    staleTime: 5 * 60_000,
    onError: () => {}, // non-fatal
  });

  const [widgets, setWidgets] = useState(() => {
    try {
      const local = JSON.parse(localStorage.getItem('fhp_dashboard_widgets') || 'null');
      return mergeWidgets(local);
    } catch { return WIDGET_DEFAULTS; }
  });

  // Sync from server once loaded
  useEffect(() => {
    if (serverPrefs?.dashboard_widgets) {
      setWidgets(mergeWidgets(serverPrefs.dashboard_widgets));
    }
  }, [serverPrefs]);

  const prefsMutation = useMutation({
    mutationFn: (updated) =>
      preferencesApi.update({ dashboard_widgets: updated }),
  });

  const [showCustom,  setShowCustom]  = useState(false);
  const isVisible = (id) => widgets.find(w => w.id === id)?.visible !== false;

  const toggleWidget = (id) => {
    const next = widgets.map(w => w.id === id ? { ...w, visible: !w.visible } : w);
    setWidgets(next);
    // Persist to server; localStorage kept as offline fallback only
    prefsMutation.mutate(next);
    try { localStorage.setItem('fhp_dashboard_widgets', JSON.stringify(next)); } catch { /* intentionally empty */ }
  };

  const { data: stats, isLoading: statsLoad, refetch: refetchStats } = useQuery({
    queryKey: ['dashboard-stats'],
    queryFn: () => dashboardApi.stats().then(r => r.data),
    refetchInterval: 60_000,
  });
  const { data: recentWOs } = useQuery({
    queryKey: ['dashboard-recent-wo'],
    queryFn: () => workOrdersApi.list({ page: 1, limit: 8, sort: 'created_at', dir: 'desc' }).then(r => r.data),
    refetchInterval: 60_000,
  });
  const { data: recentSRs } = useQuery({
    queryKey: ['dashboard-recent-sr'],
    queryFn: () => requestsApi.list({ page: 1, limit: 5, sort: 'created_at', dir: 'desc' }).then(r => r.data),
    refetchInterval: 60_000,
  });
  const { data: woTrend = [] } = useQuery({
    queryKey: ['analytics', 'wo-trend'],
    queryFn: () => analyticsApi.woTrend().then(r => r.data),
  });
  const { data: woPriority = [] } = useQuery({
    queryKey: ['analytics', 'wo-priority'],
    queryFn: () => analyticsApi.woPriority().then(r => r.data),
  });

  const overdueWOs       = parseInt(stats?.workOrders?.overdue || 0);
  const openWOs          = parseInt(stats?.workOrders?.open || 0);
  const lowStock         = parseInt(stats?.inventory?.low_stock || 0);
  const pendingSRs       = parseInt(stats?.serviceRequests?.pending || 0);
  const complianceOverdue= parseInt(stats?.compliance?.overdue || 0);
  const hasAlerts        = overdueWOs > 0 || complianceOverdue > 0 || lowStock > 5;

  const wos = recentWOs?.data || [];
  const srs = recentSRs?.data || [];

  return (
    <div className="space-y-5">

      {/* ── Header ──────────────────────────────────────────────── */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-white">Operations Dashboard</h1>
          <p className="text-sm text-gray-500 dark:text-slate-400">
            {new Date().toLocaleDateString('en-US', { weekday:'long', year:'numeric', month:'long', day:'numeric' })} · Welcome back, {user?.name}
          </p>
        </div>
        <div className="flex items-center gap-3">
          <button onClick={() => refetchStats()} className="p-2 rounded-lg border border-gray-200 dark:border-slate-600 hover:bg-gray-50 dark:hover:bg-slate-700 text-gray-500" title="Refresh" aria-label="Refresh dashboard">
            <RefreshCw className="w-4 h-4" aria-hidden="true" />
          </button>
          <button onClick={() => setShowCustom(o => !o)}
            className={`flex items-center gap-1.5 px-3 py-2 text-sm rounded-lg border transition-colors ${showCustom ? "bg-blue-600 text-white border-blue-600" : "border-gray-200 dark:border-slate-600 text-gray-600 dark:text-slate-300 hover:bg-gray-50 dark:hover:bg-slate-700"}`}>
            <Settings className="w-3.5 h-3.5"/>Customize
          </button>
          <span className="flex items-center gap-1.5 text-xs text-emerald-600 font-medium bg-emerald-50 dark:bg-emerald-900/20 px-3 py-1.5 rounded-full border border-emerald-200 dark:border-emerald-800">
            <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />All Systems Online
          </span>
        </div>
      </div>

      {showCustom && (
        <div className="bg-blue-50 dark:bg-blue-900/10 border border-blue-200 dark:border-blue-800 rounded-xl p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-blue-900 dark:text-blue-200 flex items-center gap-1.5">
              <Settings className="w-3.5 h-3.5"/>Dashboard Widgets
            </h3>
            <button onClick={() => { setWidgets(WIDGET_DEFAULTS); prefsMutation.mutate(WIDGET_DEFAULTS); try { localStorage.removeItem("fhp_dashboard_widgets"); } catch { /* intentionally empty */ } }}
              className="text-xs text-blue-600 dark:text-blue-400 hover:underline">Reset to default</button>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-2">
            {widgets.map(w => (
              <button key={w.id} onClick={() => toggleWidget(w.id)}
                aria-pressed={w.visible}
                aria-label={`${w.visible ? 'Hide' : 'Show'} ${w.label} widget`}
                className={`flex items-center gap-2 px-3 py-2 rounded-lg border text-sm transition-colors ${w.visible ? "bg-white dark:bg-slate-800 border-blue-300 dark:border-blue-700 text-gray-800 dark:text-white" : "bg-transparent border-gray-200 dark:border-slate-700 text-gray-400 dark:text-slate-500"}`}>
                {w.visible ? <Eye className="w-3.5 h-3.5 text-blue-600 flex-shrink-0"/> : <EyeOff className="w-3.5 h-3.5 flex-shrink-0"/>}
                <span className="truncate">{w.label}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      {/* ── Alert Banner ────────────────────────────────────────── */}
      {hasAlerts && (
        <div className="bg-red-50 dark:bg-red-950/30 border border-red-200 dark:border-red-800 rounded-xl p-4">
          <div className="flex items-start gap-3">
            <AlertTriangle className="w-5 h-5 text-red-500 flex-shrink-0 mt-0.5" />
            <div>
              <p className="text-sm font-bold text-red-700 dark:text-red-400 mb-1">Action Required</p>
              <div className="flex flex-wrap gap-x-6 gap-y-1">
                {overdueWOs > 0 && (
                  <button onClick={() => navigate('/workorders')} className="text-sm text-red-700 dark:text-red-300 hover:underline flex items-center gap-1">
                    <ArrowRight className="w-3.5 h-3.5" />{overdueWOs} overdue work order{overdueWOs !== 1 ? 's' : ''}
                  </button>
                )}
                {complianceOverdue > 0 && (
                  <button onClick={() => navigate('/compliance')} className="text-sm text-amber-700 dark:text-amber-300 hover:underline flex items-center gap-1">
                    <ArrowRight className="w-3.5 h-3.5" />{complianceOverdue} compliance item{complianceOverdue !== 1 ? 's' : ''} overdue
                  </button>
                )}
                {lowStock > 5 && (
                  <button onClick={() => navigate('/inventory')} className="text-sm text-amber-700 dark:text-amber-300 hover:underline flex items-center gap-1">
                    <ArrowRight className="w-3.5 h-3.5" />{lowStock} inventory items below reorder point
                  </button>
                )}
                {pendingSRs > 0 && (
                  <button onClick={() => navigate('/requests')} className="text-sm text-blue-700 dark:text-blue-300 hover:underline flex items-center gap-1">
                    <ArrowRight className="w-3.5 h-3.5" />{pendingSRs} service request{pendingSRs !== 1 ? 's' : ''} awaiting assignment
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ── KPI Grid ────────────────────────────────────────────── */}
      {isVisible('kpis') && <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        <StatCard label="Total Assets"      value={stats?.assets?.total ?? '—'}         icon={Building2}  color="blue"   loading={statsLoad} onClick={() => navigate('/assets')} />
        <StatCard label="Open Work Orders"  value={openWOs || '—'}                       icon={Wrench}     color="amber"  loading={statsLoad} onClick={() => navigate('/workorders')}
          trend={overdueWOs > 0 ? `${overdueWOs} overdue` : undefined} trendDir="down" />
        <StatCard label="Low Stock Items"   value={lowStock || '—'}                      icon={Package}    color={lowStock > 0 ? 'red' : 'emerald'}  loading={statsLoad} onClick={() => navigate('/inventory')} />
        <StatCard label="IoT Online"        value={stats ? `${stats.iot?.online ?? 0}/${stats.iot?.total ?? 0}` : '—'} icon={Cpu} color="cyan" loading={statsLoad} onClick={() => navigate('/iot')} />
        <StatCard label="Service Requests"  value={stats?.serviceRequests?.open ?? '—'} icon={Activity}   color="violet" loading={statsLoad} onClick={() => navigate('/requests')}
          subtitle={pendingSRs > 0 ? `${pendingSRs} unassigned` : undefined} />
        <StatCard label="Active Warranties" value={stats?.warranties?.active ?? '—'}     icon={Shield}     color="emerald" loading={statsLoad} onClick={() => navigate('/warranties')}
          subtitle={stats?.warranties?.expiring > 0 ? `${stats.warranties.expiring} expiring < 90d` : undefined} />
        <StatCard label="Compliance"        value={stats?.compliance ? `${100 - Math.round((stats.compliance.overdue / Math.max(stats.compliance.total, 1)) * 100)}%` : '—'} icon={FileText} color={complianceOverdue > 0 ? 'amber' : 'emerald'} loading={statsLoad} onClick={() => navigate('/compliance')} />
        <StatCard label="Avg Asset Health"  value={stats?.assets?.avg_health ? `${stats.assets.avg_health}%` : '—'} icon={TrendingUp} color="blue" loading={statsLoad} onClick={() => navigate('/assets')} />
      </div>}

      {/* ── Quick Actions ────────────────────────────────────────── */}
      {isVisible('quickact') && <SectionCard title="Quick Actions">
        <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 gap-3 p-4">
          <QuickAction icon={Plus}     label="New Work Order"    color="border-blue-200 hover:border-blue-400 text-blue-600 hover:bg-blue-50 dark:hover:bg-blue-900/20 dark:border-blue-800"    onClick={() => navigate('/workorders')} />
          <QuickAction icon={Plus}     label="Service Request"   color="border-violet-200 hover:border-violet-400 text-violet-600 hover:bg-violet-50 dark:hover:bg-violet-900/20 dark:border-violet-800" onClick={() => navigate('/requests')} />
          <QuickAction icon={Calendar} label="PM Schedules"      color="border-emerald-200 hover:border-emerald-400 text-emerald-600 hover:bg-emerald-50 dark:hover:bg-emerald-900/20 dark:border-emerald-800" onClick={() => navigate('/pmschedules')} />
          <QuickAction icon={Package}  label="Low Stock"         color="border-amber-200 hover:border-amber-400 text-amber-600 hover:bg-amber-50 dark:hover:bg-amber-900/20 dark:border-amber-800"  onClick={() => navigate('/inventory')} />
          <QuickAction icon={Wifi}     label="IoT Alerts"        color="border-cyan-200 hover:border-cyan-400 text-cyan-600 hover:bg-cyan-50 dark:hover:bg-cyan-900/20 dark:border-cyan-800"      onClick={() => navigate('/iot')} />
          <QuickAction icon={TrendingUp} label="Analytics"       color="border-pink-200 hover:border-pink-400 text-pink-600 hover:bg-pink-50 dark:hover:bg-pink-900/20 dark:border-pink-800"      onClick={() => navigate('/analytics')} />
        </div>
      </SectionCard>}

      {/* ── Charts Row ──────────────────────────────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">

        {/* WO Trend - takes 2 cols */}
        <SectionCard title="Work Order Trend — Last 12 Months" className="lg:col-span-2">
          <div className="p-4 pt-3">
            {woTrend.length === 0 ? (
              <div className="h-44 flex items-center justify-center text-gray-400 text-sm">No trend data yet</div>
            ) : (
              <ResponsiveContainer width="100%" height={176}>
                <AreaChart data={woTrend} margin={{ top: 5, right: 10, left: -20, bottom: 0 }}>
                  <defs>
                    <linearGradient id="gTotal" x1="0" y1="0" x2="0" y2="1"><stop offset="5%" stopColor="#2563EB" stopOpacity={0.15}/><stop offset="95%" stopColor="#2563EB" stopOpacity={0}/></linearGradient>
                    <linearGradient id="gDone"  x1="0" y1="0" x2="0" y2="1"><stop offset="5%" stopColor="#059669" stopOpacity={0.15}/><stop offset="95%" stopColor="#059669" stopOpacity={0}/></linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" className="dark:stroke-slate-700" />
                  <XAxis dataKey="month" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8, border: '1px solid #e5e7eb' }} />
                  <Area type="monotone" dataKey="total"     name="Created"   stroke="#2563EB" fill="url(#gTotal)" strokeWidth={2} />
                  <Area type="monotone" dataKey="completed" name="Completed" stroke="#059669" fill="url(#gDone)"  strokeWidth={2} />
                </AreaChart>
              </ResponsiveContainer>
            )}
          </div>
        </SectionCard>

        {/* WO Backlog by priority */}
        <SectionCard title="Open WO Backlog by Priority">
          <div className="p-4 pt-3">
            {woPriority.length === 0 ? (
              <div className="h-44 flex items-center justify-center text-gray-400 text-sm">No open work orders</div>
            ) : (
              <div className="space-y-3 pt-2">
                {woPriority.map(d => {
                  const total = woPriority.reduce((a, r) => a + Number(r.count), 0);
                  const pct   = Math.round((Number(d.count) / total) * 100);
                  const color = { emergency:'red', high:'amber', medium:'blue', low:'gray' }[d.priority] || 'blue';
                  return (
                    <div key={d.priority}>
                      <div className="flex justify-between text-sm mb-1.5">
                        <span className="capitalize text-gray-700 dark:text-slate-300 font-medium flex items-center gap-2">
                          <span className={`w-2.5 h-2.5 rounded-full ${priorityDot(d.priority)}`} />
                          {d.priority}
                        </span>
                        <span className="font-bold text-gray-900 dark:text-white">{d.count}</span>
                      </div>
                      <ProgressBar value={pct} color={color} size="sm" showLabel={false} />
                    </div>
                  );
                })}
                <p className="text-xs text-gray-400 pt-1 text-right">Total: {woPriority.reduce((a, r) => a + Number(r.count), 0)} open</p>
              </div>
            )}
          </div>
        </SectionCard>
      </div>

      {/* ── Recent Activity Row ──────────────────────────────────── */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">

        {/* Recent Work Orders */}
        <SectionCard title="Recent Work Orders" action="View all" onAction={() => navigate("/workorders")}>
          {wos.length === 0 ? (
            <div className="py-10 text-center text-gray-400 text-sm">No work orders yet</div>
          ) : (
            <ul className="divide-y divide-gray-100 dark:divide-slate-700">
              {wos.map(wo => {
                const isOverdue = !['completed','closed'].includes(wo.status) && wo.due_date && new Date(wo.due_date) < new Date();
                return (
                  <li key={wo.id} className="px-5 py-3 hover:bg-gray-50 dark:hover:bg-slate-700/40 cursor-pointer transition-colors" onClick={() => navigate('/workorders')}>
                    <div className="flex items-center justify-between gap-3">
                      <div className="flex items-center gap-2.5 min-w-0">
                        <span className={`w-2 h-2 rounded-full flex-shrink-0 ${priorityDot(wo.priority)}`} />
                        <div className="min-w-0">
                          <p className="text-sm font-medium text-gray-900 dark:text-white truncate">{wo.title}</p>
                          <p className="text-xs text-gray-500 dark:text-slate-400">{wo.wo_number} · {wo.asset_tag || wo.building_name || '—'}</p>
                        </div>
                      </div>
                      <div className="flex items-center gap-2 flex-shrink-0">
                        {isOverdue && <span className="text-xs text-red-600 font-bold">OVERDUE</span>}
                        <Badge variant={statusColor(wo.status)} size="sm">{wo.status}</Badge>
                      </div>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </SectionCard>

        {/* Recent Service Requests */}
        <SectionCard title="Recent Service Requests" action="View all" onAction={() => navigate("/requests")}>
          {srs.length === 0 ? (
            <div className="py-10 text-center text-gray-400 text-sm">No service requests yet</div>
          ) : (
            <ul className="divide-y divide-gray-100 dark:divide-slate-700">
              {srs.map(sr => (
                <li key={sr.id} className="px-5 py-3 hover:bg-gray-50 dark:hover:bg-slate-700/40 cursor-pointer transition-colors" onClick={() => navigate('/requests')}>
                  <div className="flex items-center justify-between gap-3">
                    <div className="flex items-center gap-2.5 min-w-0">
                      <span className={`w-2 h-2 rounded-full flex-shrink-0 ${priorityDot(sr.priority)}`} />
                      <div className="min-w-0">
                        <p className="text-sm font-medium text-gray-900 dark:text-white truncate">{sr.title}</p>
                        <p className="text-xs text-gray-500 dark:text-slate-400">{sr.sr_number} · {sr.submitted_by}</p>
                      </div>
                    </div>
                    <div className="flex items-center gap-2 flex-shrink-0">
                      <Badge variant={sr.status === 'new' ? 'default' : sr.status === 'resolved' ? 'success' : 'primary'} size="sm">{sr.status}</Badge>
                    </div>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </SectionCard>
      </div>

      {/* ── Module Health Grid ───────────────────────────────────── */}
      <SectionCard title="Module Summary">
        <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-0 divide-x divide-y divide-gray-100 dark:divide-slate-700">
          {[
            { label:'Assets',      val: stats?.assets?.total,              sub: `${stats?.assets?.operational ?? 0} operational`,       color:'blue',    to:'/assets' },
            { label:'Open WOs',    val: openWOs,                           sub: overdueWOs > 0 ? `${overdueWOs} overdue` : 'on track',   color: overdueWOs > 0 ? 'red' : 'emerald', to:'/workorders' },
            { label:'Low Stock',   val: lowStock,                          sub: 'items below reorder pt',                                color: lowStock > 0 ? 'amber' : 'emerald', to:'/inventory' },
            { label:'IoT Devices', val: `${stats?.iot?.online ?? 0}/${stats?.iot?.total ?? 0}`, sub:`${stats?.iot?.warning ?? 0} warnings`, color:'cyan', to:'/iot' },
            { label:'Pending SRs', val: pendingSRs,                        sub: 'awaiting assignment',                                   color: pendingSRs > 0 ? 'amber' : 'emerald', to:'/requests' },
            { label:'Compliance',  val: complianceOverdue > 0 ? `${complianceOverdue} overdue` : 'On track', sub:`${stats?.compliance?.total ?? 0} checklists`, color: complianceOverdue > 0 ? 'red' : 'emerald', to:'/compliance' },
          ].map(({ label, val, sub, color, to }) => (
            <button key={label} onClick={() => navigate(to)} className="p-4 text-left hover:bg-gray-50 dark:hover:bg-slate-700/40 transition-colors">
              <p className="text-xs text-gray-500 dark:text-slate-400 font-medium mb-1">{label}</p>
              <p className={`text-lg font-bold ${color === 'red' ? 'text-red-600' : color === 'amber' ? 'text-amber-600' : color === 'emerald' ? 'text-emerald-600' : 'text-gray-900 dark:text-white'}`}>{statsLoad ? '…' : val ?? '—'}</p>
              <p className="text-xs text-gray-400 dark:text-slate-500 mt-0.5">{sub}</p>
            </button>
          ))}
        </div>
      </SectionCard>

      {/* ── Footer status bar ───────────────────────────────────── */}
      <div className="flex flex-wrap items-center gap-4 text-xs text-gray-400 dark:text-slate-500 px-1">
        <span>FacilityHub Pro v{typeof __APP_VERSION__ !== 'undefined' ? __APP_VERSION__ : '2.43.0'}</span>
        <span>·</span>
        <span>Backend: Node.js + Express</span>
        <span>·</span>
        <span>Database: PostgreSQL 16</span>
        <span className="ml-auto">Auto-refreshes every 60s</span>
      </div>

    </div>
  );
}
