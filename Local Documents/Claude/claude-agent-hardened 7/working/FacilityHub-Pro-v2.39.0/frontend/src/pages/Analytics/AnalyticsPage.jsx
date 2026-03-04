import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  BarChart3, TrendingUp,
  Wrench, Activity
} from 'lucide-react';
import { analyticsApi } from '../../api/client';
import { StatCard, ProgressBar, SectionCard } from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';
import {
  AreaChart, Area, BarChart, Bar, PieChart, Pie, Cell, LineChart, Line,
  XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer
} from 'recharts';

// ── Shared chart tooltip style ─────────────────────────────────
const TT = { contentStyle: { fontSize: 12, borderRadius: 8, border: '1px solid #e5e7eb' } };

const Empty = ({ msg = 'No data for this period' }) => (
  <div className="h-44 flex items-center justify-center text-gray-400 text-sm bg-gray-50 dark:bg-slate-700/50 rounded-lg">{msg}</div>
);

const PIE_COLORS = { emergency:'#DC2626', high:'#D97706', medium:'#2563EB', low:'#6B7280' };

export default function AnalyticsPage() {
  const toast = useToast();
  const [period, setPeriod] = useState('12');
  const [activeTab, setActiveTab] = useState('operations');

  const onError = () => toast('Failed to load chart data', 'error');
  const opts = { keepPreviousData: true, onError };
  const { data: kpis={},  isLoading } = useQuery({ queryKey:['analytics','kpis',period],   queryFn:()=>analyticsApi.kpis(period).then(r=>r.data),       ...opts });
  const { data: woTrend=[] }           = useQuery({ queryKey:['analytics','wo-trend',period], queryFn:()=>analyticsApi.woTrend(period).then(r=>r.data),    ...opts });
  const { data: woPriority=[] }        = useQuery({ queryKey:['analytics','wo-priority'],     queryFn:()=>analyticsApi.woPriority().then(r=>r.data),       ...opts });
  const { data: healthDist=[] }        = useQuery({ queryKey:['analytics','health-dist'],     queryFn:()=>analyticsApi.healthDistribution().then(r=>r.data),...opts });
  const { data: costByCategory=[] }    = useQuery({ queryKey:['analytics','cost-cat',period], queryFn:()=>analyticsApi.costByCategory(period).then(r=>r.data),...opts });
  const { data: pmCompliance=[] }      = useQuery({ queryKey:['analytics','pm-compliance'],   queryFn:()=>analyticsApi.pmComplianceByBuilding().then(r=>r.data),...opts });
  const { data: openByBuilding=[] }    = useQuery({ queryKey:['analytics','wo-building'],     queryFn:()=>analyticsApi.woByBuilding().then(r=>r.data),     ...opts });
  const { data: costTrend=[] }         = useQuery({ queryKey:['analytics','cost-trend',period],queryFn:()=>analyticsApi.costTrend(period).then(r=>r.data), ...opts });

  const exportCSV = (data, filename) => {
    if (!data?.length) return;
    const keys = Object.keys(data[0]);
    const csv = [keys.join(','), ...data.map(r => keys.map(k => JSON.stringify(r[k]??'')).join(','))].join('\n');
    const url = URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
    Object.assign(document.createElement('a'),{href:url,download:filename}).click();
    URL.revokeObjectURL(url);
  };

  const TABS = ['operations','assets','costs','compliance'];

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-white">Analytics</h1>
          <p className="text-sm text-gray-500 dark:text-slate-400">Operational intelligence and KPI dashboards</p>
        </div>
        <div className="flex items-center gap-2">
          <select value={period} onChange={e=>setPeriod(e.target.value)} aria-label="Filter by time period"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="3">Last 3 months</option>
            <option value="6">Last 6 months</option>
            <option value="12">Last 12 months</option>
            <option value="24">Last 24 months</option>
          </select>
        </div>
      </div>

      {/* KPI row */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatCard label="Open Work Orders"  value={kpis.open_wo ?? '—'}         icon={Wrench}    color="amber"   loading={isLoading}
          trend={kpis.wo_trend} trendDir={Number(kpis.wo_trend) > 0 ? 'down' : 'up'}/>
        <StatCard label="WOs Completed"     value={kpis.completed_wo ?? '—'}    icon={Activity}  color="emerald" loading={isLoading}
          trend={kpis.completed_trend} trendDir="up"/>
        <StatCard label="Avg Asset Health"  value={kpis.avg_health ? `${kpis.avg_health}%` : '—'} icon={TrendingUp} color="blue" loading={isLoading}/>
        <StatCard label="Compliance Rate"   value={kpis.compliance_rate ? `${kpis.compliance_rate}%` : '—'} icon={BarChart3} color={kpis.compliance_rate>=90?'emerald':kpis.compliance_rate>=70?'amber':'red'} loading={isLoading}/>
      </div>

      {/* Tab nav */}
      <div className="flex border-b border-gray-200 dark:border-slate-700">
        {TABS.map(t => (
          <button key={t} onClick={() => setActiveTab(t)}
            className={`px-5 py-2.5 text-sm font-medium capitalize border-b-2 transition-colors ${
              activeTab===t ? 'border-blue-500 text-blue-600 dark:text-blue-400'
                           : 'border-transparent text-gray-500 hover:text-gray-700 dark:hover:text-slate-300'
            }`}>{t}</button>
        ))}
      </div>

      {/* ── Operations tab ─────────────────────────────────────── */}
      {activeTab==='operations' && (
        <div className="space-y-5">
          {/* WO Trend */}
          <SectionCard
            title="Work Order Volume — Created vs Completed"
            subtitle={`Last ${period} months`}
            action="Export CSV"
            onAction={() => exportCSV(woTrend, 'wo-trend.csv')}>
            {woTrend.length===0 ? <Empty/> : (
              <div role="img" aria-label="Work order volume chart: created vs completed over time"><ResponsiveContainer width="100%" height={220}>
                <AreaChart data={woTrend} margin={{top:5,right:10,left:-20,bottom:0}}>
                  <defs>
                    <linearGradient id="gT" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%"  stopColor="#2563EB" stopOpacity={0.15}/>
                      <stop offset="95%" stopColor="#2563EB" stopOpacity={0}/>
                    </linearGradient>
                    <linearGradient id="gC" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%"  stopColor="#059669" stopOpacity={0.15}/>
                      <stop offset="95%" stopColor="#059669" stopOpacity={0}/>
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" className="dark:stroke-slate-700"/>
                  <XAxis dataKey="month" tick={{fontSize:11}} tickLine={false}/>
                  <YAxis tick={{fontSize:11}} tickLine={false} axisLine={false}/>
                  <Tooltip {...TT}/>
                  <Legend iconType="circle" iconSize={8}/>
                  <Area type="monotone" dataKey="total"     name="Created"   stroke="#2563EB" fill="url(#gT)" strokeWidth={2}/>
                  <Area type="monotone" dataKey="completed" name="Completed" stroke="#059669" fill="url(#gC)" strokeWidth={2}/>
                </AreaChart>
              </ResponsiveContainer></div>
            )}
          </SectionCard>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            {/* WO Backlog by Priority */}
            <SectionCard title="Open WO Backlog by Priority" subtitle="Current snapshot">
              {woPriority.length===0 ? <Empty msg="No open work orders"/> : (
                <div className="flex flex-col gap-4">
                  <div role="img" aria-label="Pie chart: open work order backlog by priority"><ResponsiveContainer width="100%" height={180}>
                    <PieChart>
                      <Pie data={woPriority} dataKey="count" nameKey="priority" cx="50%" cy="50%"
                        outerRadius={75} label={({priority,percent})=>`${priority} ${(percent*100).toFixed(0)}%`}
                        labelLine={false}>
                        {woPriority.map((d,i)=>(
                          <Cell key={i} fill={PIE_COLORS[d.priority]||'#6B7280'}/>
                        ))}
                      </Pie>
                      <Tooltip {...TT} formatter={(v,n)=>[v,n.charAt(0).toUpperCase()+n.slice(1)]}/>
                    </PieChart>
                  </ResponsiveContainer></div>
                  <div className="space-y-2">
                    {woPriority.map(d=>{
                      const total = woPriority.reduce((a,r)=>a+Number(r.count),0);
                      const pct = Math.round((Number(d.count)/total)*100);
                      return (
                        <div key={d.priority} className="flex items-center gap-3">
                          <span style={{background:PIE_COLORS[d.priority]||'#6B7280'}} className="w-3 h-3 rounded-full flex-shrink-0"/>
                          <span className="text-sm capitalize text-gray-700 dark:text-slate-300 w-20">{d.priority}</span>
                          <div className="flex-1 bg-gray-100 dark:bg-slate-700 rounded-full h-1.5">
                            <div className="h-1.5 rounded-full transition-all" style={{width:`${pct}%`,background:PIE_COLORS[d.priority]||'#6B7280'}}/>
                          </div>
                          <span className="text-xs font-bold text-gray-700 dark:text-slate-300 w-8 text-right">{d.count}</span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </SectionCard>

            {/* Open WOs by Building */}
            <SectionCard title="Open Work Orders by Building" subtitle="Current backlog">
              {openByBuilding.length===0 ? <Empty msg="No building data"/> : (
                <div role="img" aria-label="Bar chart: open work orders by building"><ResponsiveContainer width="100%" height={220}>
                  <BarChart data={openByBuilding} layout="vertical" margin={{top:0,right:10,left:80,bottom:0}}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" className="dark:stroke-slate-700" horizontal={false}/>
                    <XAxis type="number" tick={{fontSize:11}} tickLine={false}/>
                    <YAxis type="category" dataKey="building" tick={{fontSize:11}} tickLine={false} axisLine={false} width={75}/>
                    <Tooltip {...TT}/>
                    <Bar dataKey="open_count" name="Open WOs" fill="#2563EB" radius={[0,4,4,0]}/>
                  </BarChart>
                </ResponsiveContainer></div>
              )}
            </SectionCard>
          </div>
        </div>
      )}

      {/* ── Assets tab ─────────────────────────────────────────── */}
      {activeTab==='assets' && (
        <div className="space-y-5">
          <SectionCard title="Asset Health Distribution" subtitle="Across all tracked assets">
            {healthDist.length===0 ? <Empty msg="No asset health data"/> : (
              <div className="space-y-4">
                {healthDist.map(d=>{
                  const total = healthDist.reduce((a,r)=>a+Number(r.count),0);
                  const pct = total>0 ? Math.round((Number(d.count)/total)*100) : 0;
                  const color = d.band==='Critical'?'red':d.band==='Poor'?'orange':d.band==='Fair'?'amber':'emerald';
                  return (
                    <div key={d.band}>
                      <div className="flex justify-between text-sm mb-1.5">
                        <span className="font-medium text-gray-700 dark:text-slate-300">
                          {d.band}
                          <span className="text-xs text-gray-400 ml-2">({d.range})</span>
                        </span>
                        <span className="text-gray-500 dark:text-slate-400">{d.count} assets · {pct}%</span>
                      </div>
                      <ProgressBar value={pct} color={color} size="sm" showLabel={false}/>
                    </div>
                  );
                })}
              </div>
            )}
          </SectionCard>
        </div>
      )}

      {/* ── Costs tab ──────────────────────────────────────────── */}
      {activeTab==='costs' && (
        <div className="space-y-5">
          {/* Cost trend */}
          <SectionCard
            title="Maintenance Cost Trend"
            subtitle={`Labor + parts over last ${period} months`}
            action="Export CSV"
            onAction={() => exportCSV(costTrend, 'cost-trend.csv')}>
            {costTrend.length===0 ? <Empty/> : (
              <div role="img" aria-label="Line chart: maintenance cost trend over time"><ResponsiveContainer width="100%" height={220}>
                <LineChart data={costTrend} margin={{top:5,right:10,left:0,bottom:0}}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" className="dark:stroke-slate-700"/>
                  <XAxis dataKey="month" tick={{fontSize:11}} tickLine={false}/>
                  <YAxis tick={{fontSize:11}} tickLine={false} axisLine={false} tickFormatter={v=>`$${(v/1000).toFixed(0)}k`}/>
                  <Tooltip {...TT} formatter={v=>[`$${Number(v).toLocaleString()}`, 'Total Cost']}/>
                  <Legend iconType="circle" iconSize={8}/>
                  <Line type="monotone" dataKey="labor_cost"  name="Labor" stroke="#2563EB" strokeWidth={2} dot={false}/>
                  <Line type="monotone" dataKey="parts_cost"  name="Parts" stroke="#D97706" strokeWidth={2} dot={false}/>
                  <Line type="monotone" dataKey="total_cost"  name="Total" stroke="#059669" strokeWidth={2.5} dot={false} strokeDasharray="5 5"/>
                </LineChart>
              </ResponsiveContainer></div>
            )}
          </SectionCard>

          {/* Cost by category */}
          <SectionCard
            title="Maintenance Cost by Category"
            subtitle="Top 10 categories by total spend"
            action="Export CSV"
            onAction={() => exportCSV(costByCategory, 'cost-by-category.csv')}>
            {costByCategory.length===0 ? <Empty/> : (
              <div role="img" aria-label="Bar chart: maintenance cost by category"><ResponsiveContainer width="100%" height={260}>
                <BarChart
                  data={costByCategory.slice(0,10)}
                  layout="vertical"
                  margin={{top:0,right:60,left:80,bottom:0}}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" className="dark:stroke-slate-700" horizontal={false}/>
                  <XAxis type="number" tick={{fontSize:11}} tickLine={false} tickFormatter={v=>`$${(v/1000).toFixed(0)}k`}/>
                  <YAxis type="category" dataKey="category" tick={{fontSize:11}} tickLine={false} axisLine={false} width={75}/>
                  <Tooltip {...TT} formatter={v=>[`$${Number(v).toLocaleString()}`,'Total Cost']}/>
                  <Bar dataKey="total_cost" name="Total Cost" fill="#2563EB" radius={[0,4,4,0]}
                    label={{position:'right',fontSize:10,fill:'#6B7280',formatter:v=>`$${(v/1000).toFixed(1)}k`}}/>
                </BarChart>
              </ResponsiveContainer></div>
            )}
          </SectionCard>
        </div>
      )}

      {/* ── Compliance tab ─────────────────────────────────────── */}
      {activeTab==='compliance' && (
        <div className="space-y-5">
          <SectionCard title="PM Compliance Rate by Building" subtitle="Preventive maintenance completion tracking">
            {pmCompliance.length===0 ? <Empty msg="No PM compliance data"/> : (
              <div className="space-y-4">
                {pmCompliance.map(d=>{
                  const color = d.compliance_rate>=90?'emerald':d.compliance_rate>=75?'blue':'amber';
                  return (
                    <div key={d.building}>
                      <div className="flex justify-between text-sm mb-1.5">
                        <span className="font-medium text-gray-700 dark:text-slate-300">{d.building}</span>
                        <span className={`font-bold text-sm ${color==='emerald'?'text-emerald-600':color==='blue'?'text-blue-600':'text-amber-600'}`}>
                          {d.compliance_rate}%
                        </span>
                      </div>
                      <ProgressBar value={d.compliance_rate||0} color={color} size="sm" showLabel={false}/>
                      <p className="text-xs text-gray-400 mt-0.5">{d.completed} of {d.total} PMs completed</p>
                    </div>
                  );
                })}
              </div>
            )}
          </SectionCard>
        </div>
      )}
    </div>
  );
}
