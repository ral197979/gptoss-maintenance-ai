import { useState, useEffect } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Activity, AlertTriangle, Wifi, WifiOff,
  Thermometer, Droplets, Zap, RefreshCw,
  Search, X, LayoutGrid, List
} from 'lucide-react';
import { iotApi, buildingsApi } from '../../api/client';
import { Badge, Modal, StatCard, ProgressBar } from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceLine
} from 'recharts';

const TYPES = ['temperature','humidity','pressure','co2','vibration','current','voltage','occupancy','water_leak','motion'];
const TYPE_ICON = { temperature:Thermometer, humidity:Droplets, current:Zap, voltage:Zap, vibration:Activity };
const TYPE_UNIT = { temperature:'°F', humidity:'%', pressure:'psi', co2:'ppm', current:'A', voltage:'V', vibration:'mm/s', occupancy:'', water_leak:'', motion:'' };

const statusVariant = s => ({ online:'success', offline:'danger', warning:'warning', unknown:'default' })[s]||'default';

const DeviceIcon = ({ type, className }) => {
  const Icon = TYPE_ICON[type] || Activity;
  return <Icon className={className}/>;
};

const ReadingBar = ({ value, min = 0, max = 100, warnLow, warnHigh }) => {
  const pct = max > min ? Math.min(Math.max(((value-min)/(max-min))*100, 0), 100) : 50;
  const isWarn = (warnLow != null && value < warnLow) || (warnHigh != null && value > warnHigh);
  return (
    <div className="w-full bg-gray-100 dark:bg-slate-700 rounded-full h-1.5">
      <div className={`h-1.5 rounded-full transition-all ${isWarn?'bg-amber-500':'bg-blue-500'}`} style={{width:`${pct}%`}}/>
    </div>
  );
};

// ── Device detail modal ────────────────────────────────────────
const DeviceDetail = ({ device, onClose: _onClose }) => {
  const [tab, setTab] = useState('live');
  const [hours, setHours] = useState(24);
  const { data: readings = [], isLoading: loadingReadings } = useQuery({
    queryKey: ['iot-readings', device.id, hours],
    queryFn: () => iotApi.readings(device.id, hours).then(r => r.data),
    enabled: tab === 'history',
    refetchInterval: tab === 'live' ? 30000 : false,
  });
  const { data: _liveData = [], isLoading: _loadingLive } = useQuery({
    queryKey: ['iot-live', device.id],
    queryFn: () => iotApi.readings(device.id, 1).then(r => r.data),
    enabled: tab === 'live',
    refetchInterval: 30000,
  });

  const unit = TYPE_UNIT[device.sensor_type] || '';
  const lastReading = device.last_value != null ? `${device.last_value}${unit}` : 'No data';
  const isOnline = device.status === 'online';
  const isWarning = device.status === 'warning';
  const inAlarm = device.last_value != null && (
    (device.threshold_low  != null && device.last_value < device.threshold_low) ||
    (device.threshold_high != null && device.last_value > device.threshold_high)
  );

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-start justify-between">
        <div className="flex items-center gap-3">
          <div className={`w-12 h-12 rounded-xl flex items-center justify-center ${
            inAlarm ? 'bg-red-100 dark:bg-red-900/40' :
            isWarning ? 'bg-amber-100 dark:bg-amber-900/40' :
            isOnline ? 'bg-emerald-100 dark:bg-emerald-900/40' :
            'bg-gray-100 dark:bg-slate-700'
          }`}>
            <DeviceIcon type={device.sensor_type} className={`w-6 h-6 ${
              inAlarm?'text-red-600':isWarning?'text-amber-600':isOnline?'text-emerald-600':'text-gray-400'
            }`}/>
          </div>
          <div>
            <div className="flex items-center gap-2 mb-0.5">
              <span className="font-mono text-xs font-bold text-blue-600 dark:text-blue-400">{device.device_id}</span>
              <Badge variant={statusVariant(device.status)} size="sm">{device.status}</Badge>
            </div>
            <p className="font-bold text-gray-900 dark:text-white">{device.name}</p>
            <p className="text-xs text-gray-500">{device.sensor_type} · {device.building_name} · {device.location}</p>
          </div>
        </div>
        <div className="text-right">
          <p className="text-3xl font-bold text-gray-900 dark:text-white">{lastReading}</p>
          <p className="text-xs text-gray-400 mt-0.5">
            {device.last_seen ? `Updated ${new Date(device.last_seen).toLocaleTimeString()}` : 'Never updated'}
          </p>
        </div>
      </div>

      {/* Alarm banner */}
      {inAlarm && (
        <div className="bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800 rounded-lg p-3 flex items-center gap-3">
          <AlertTriangle className="w-5 h-5 text-red-600 flex-shrink-0"/>
          <div>
            <p className="text-sm font-semibold text-red-700 dark:text-red-300">Threshold Alarm</p>
            <p className="text-xs text-red-600 dark:text-red-400">
              Current value {device.last_value}{unit} is {device.last_value < device.threshold_low ? `below min (${device.threshold_low}${unit})` : `above max (${device.threshold_high}${unit})`}
            </p>
          </div>
        </div>
      )}

      {/* Threshold visual */}
      {device.last_value != null && (
        <div className="bg-gray-50 dark:bg-slate-700 rounded-lg p-3">
          <div className="flex justify-between text-xs text-gray-500 mb-2">
            <span>Min: {device.threshold_low ?? '—'}{unit}</span>
            <span className="font-bold text-gray-700 dark:text-slate-300">Current: {device.last_value}{unit}</span>
            <span>Max: {device.threshold_high ?? '—'}{unit}</span>
          </div>
          <ReadingBar
            value={Number(device.last_value)}
            min={Number(device.threshold_low ?? 0)}
            max={Number(device.threshold_high ?? 100)}
            warnLow={device.threshold_low}
            warnHigh={device.threshold_high}
          />
        </div>
      )}

      {/* Tabs */}
      <div className="flex border-b border-gray-200 dark:border-slate-700">
        {['live','history','config'].map(t=>(
          <button key={t} onClick={()=>setTab(t)}
            className={`px-4 py-2.5 text-sm font-medium capitalize border-b-2 transition-colors ${
              tab===t?'border-blue-500 text-blue-600 dark:text-blue-400':'border-transparent text-gray-500 hover:text-gray-700 dark:hover:text-slate-300'
            }`}>{t}</button>
        ))}
      </div>

      {tab === 'live' && (
        <div className="grid grid-cols-2 gap-x-8 text-sm">
          {[
            ['Device ID',   device.device_id],
            ['Protocol',    device.protocol||'—'],
            ['Location',    device.location||'—'],
            ['Building',    device.building_name||'—'],
            ['Last Seen',   device.last_seen ? new Date(device.last_seen).toLocaleString() : '—'],
            ['Battery',     device.battery_level != null ? `${device.battery_level}%` : '—'],
          ].map(([k,v])=>(
            <div key={k} className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
              <span className="text-gray-500">{k}</span>
              <span className="font-medium text-gray-900 dark:text-white">{v}</span>
            </div>
          ))}
        </div>
      )}

      {tab === 'history' && (
        <div>
          <div className="flex items-center gap-2 mb-3">
            <span className="text-xs text-gray-500">Time range:</span>
            {[1,6,24,72].map(h=>(
              <button key={h} onClick={()=>setHours(h)}
                className={`px-2.5 py-1 text-xs rounded-lg font-medium transition-colors ${hours===h?'bg-blue-600 text-white':'bg-gray-100 dark:bg-slate-700 text-gray-600 dark:text-slate-400 hover:bg-gray-200'}`}>
                {h < 24 ? `${h}h` : `${h/24}d`}
              </button>
            ))}
          </div>
          {loadingReadings ? (
            <div className="h-44 flex items-center justify-center text-gray-400 text-sm">Loading readings…</div>
          ) : readings.length === 0 ? (
            <div className="h-44 flex items-center justify-center text-gray-400 text-sm">No readings for this period</div>
          ) : (
            <ResponsiveContainer width="100%" height={180}>
              <LineChart data={readings} margin={{top:5,right:10,left:-20,bottom:0}}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" className="dark:stroke-slate-700"/>
                <XAxis dataKey="time" tick={{fontSize:10}} tickLine={false} tickFormatter={v=>new Date(v).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'})}/>
                <YAxis tick={{fontSize:10}} tickLine={false} axisLine={false} unit={unit}/>
                <Tooltip formatter={v=>[`${v}${unit}`, device.sensor_type]} contentStyle={{fontSize:12,borderRadius:8}} labelFormatter={v=>new Date(v).toLocaleString()}/>
                {device.threshold_high != null && (
                  <ReferenceLine y={device.threshold_high} stroke="#DC2626" strokeDasharray="4 2" strokeWidth={1.5} label={{value:'Max',fontSize:10,fill:'#DC2626',position:'right'}}/>
                )}
                {device.threshold_low != null && (
                  <ReferenceLine y={device.threshold_low} stroke="#D97706" strokeDasharray="4 2" strokeWidth={1.5} label={{value:'Min',fontSize:10,fill:'#D97706',position:'right'}}/>
                )}
                <Line type="monotone" dataKey="value" stroke="#2563EB" strokeWidth={2} dot={false} connectNulls/>
              </LineChart>
            </ResponsiveContainer>
          )}
        </div>
      )}

      {tab === 'config' && (
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-x-8 text-sm">
            {[
              ['Sensor Type',   device.sensor_type],
              ['Protocol',      device.protocol],
              ['Low Threshold', device.threshold_low != null ? `${device.threshold_low}${unit}` : 'Not set'],
              ['High Threshold',device.threshold_high != null ? `${device.threshold_high}${unit}` : 'Not set'],
            ].map(([k,v])=>(
              <div key={k} className="flex justify-between py-2 border-b border-gray-100 dark:border-slate-700">
                <span className="text-gray-500">{k}</span>
                <span className="font-medium text-gray-900 dark:text-white">{v||'—'}</span>
              </div>
            ))}
          </div>
          <IoTThresholds device={device} />
        </div>
      )}
    </div>
  );
};

// ── IoT Thresholds ────────────────────────────────────────────
const IoTThresholds = ({ device }) => {
  const storageKey = `fhp_iot_thresholds_${device?.id}`;
  const toast = useToast();
  const [thresholds, setThresholds] = useState(() => {
    try {
      return JSON.parse(localStorage.getItem(storageKey) || 'null') || { min: '', max: '', alertEmail: '', enabled: true };
    } catch { return { min: '', max: '', alertEmail: '', enabled: true }; }
  });
  const [saved, setSaved] = useState(false);

  const save = () => {
    try { localStorage.setItem(storageKey, JSON.stringify(thresholds)); } catch { /* intentionally empty */ }
    setSaved(true);
    toast('Thresholds saved', 'success');
    setTimeout(() => setSaved(false), 2000);
  };

  const unit = device?.unit || '';
  const metricLabel = device?.metric_type || device?.type || 'reading';

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <p className="text-xs font-semibold text-gray-600 dark:text-slate-400 uppercase tracking-wider">Alert Thresholds — {metricLabel}</p>
        <label className="flex items-center gap-1.5 text-xs text-gray-600 dark:text-slate-400 cursor-pointer">
          <input type="checkbox" checked={thresholds.enabled}
            onChange={e => setThresholds(p => ({...p, enabled: e.target.checked}))}
            className="rounded border-gray-300 text-blue-600" />
          Alerts enabled
        </label>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div>
          <label htmlFor="threshold-min" className="block text-xs text-gray-500 dark:text-slate-400 mb-1">Min threshold {unit && `(${unit})`}</label>
          <input id="threshold-min" type="number" value={thresholds.min}
            onChange={e => setThresholds(p => ({...p, min: e.target.value}))}
            placeholder="e.g. 18"
            className="w-full px-3 py-1.5 text-sm border border-gray-200 dark:border-slate-600 rounded-lg bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500" />
        </div>
        <div>
          <label htmlFor="threshold-max" className="block text-xs text-gray-500 dark:text-slate-400 mb-1">Max threshold {unit && `(${unit})`}</label>
          <input id="threshold-max" type="number" value={thresholds.max}
            onChange={e => setThresholds(p => ({...p, max: e.target.value}))}
            placeholder="e.g. 26"
            className="w-full px-3 py-1.5 text-sm border border-gray-200 dark:border-slate-600 rounded-lg bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500" />
        </div>
      </div>

      <div>
        <label htmlFor="threshold-email" className="block text-xs text-gray-500 dark:text-slate-400 mb-1">Alert email (optional)</label>
        <input id="threshold-email" type="email" value={thresholds.alertEmail}
          onChange={e => setThresholds(p => ({...p, alertEmail: e.target.value}))}
          placeholder="alerts@yourorg.com"
          className="w-full px-3 py-1.5 text-sm border border-gray-200 dark:border-slate-600 rounded-lg bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500" />
      </div>

      {thresholds.min && thresholds.max && Number(thresholds.min) >= Number(thresholds.max) && (
        <p className="text-xs text-red-500">Min must be less than max</p>
      )}

      <button onClick={save}
        disabled={!!(thresholds.min && thresholds.max && Number(thresholds.min) >= Number(thresholds.max))}
        className={`w-full py-1.5 text-sm rounded-lg font-medium transition-colors disabled:opacity-50 ${saved ? 'bg-emerald-600 text-white' : 'bg-blue-600 hover:bg-blue-700 text-white'}`}>
        {saved ? '✓ Saved' : 'Save Thresholds'}
      </button>
    </div>
  );
};

// ── Main page ─────────────────────────────────────────────────
export default function IoTPage() {
  const toast = useToast();
  const [search,  setSearch]  = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [type,    setType]    = useState('');
  const [status,  setStatus]  = useState('');
  const [building,setBuilding]= useState('');
  const [view,    setView]    = useState('grid');
  const [selected,setSelected]= useState(null);

  useEffect(()=>{const t=setTimeout(()=>setDebouncedSearch(search),350);return()=>clearTimeout(t);},[search]);

  const { data, isLoading, refetch } = useQuery({
    queryKey: ['iot',{search:debouncedSearch,type,status,building}],
    queryFn: ()=>iotApi.list({search:debouncedSearch,type,status,building,limit:200}).then(r=>r.data),
    refetchInterval: 60000,
    onError: () => toast('Failed to load IoT devices', 'error'),
  });
  const { data: _summary={} } = useQuery({
    queryKey: ['iot-summary'],
    queryFn: ()=>iotApi.summary().then(r=>r.data),
    refetchInterval: 30000,
    onError: () => {},
  });
  const { data: buildings=[] } = useQuery({
    queryKey: ['buildings'],
    queryFn: ()=>buildingsApi.list().then(r=>r.data),
    onError: () => {},
  });

  const clearFilters=()=>{setSearch('');setType('');setStatus('');setBuilding('');};
  const hasFilters=search||type||status||building;

  const devices   = data?.data || [];
  const total     = data?.total || devices.length;
  const online    = devices.filter(d=>d.status==='online').length;
  const offline   = devices.filter(d=>d.status==='offline').length;
  const alarms    = devices.filter(d=>d.last_value!=null&&((d.threshold_low!=null&&d.last_value<d.threshold_low)||(d.threshold_high!=null&&d.last_value>d.threshold_high))).length;

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold text-gray-900 dark:text-white">IoT Monitoring</h1>
          <p className="text-sm text-gray-500 dark:text-slate-400">{total} connected sensors · MQTT / Modbus / BACnet / OPC-UA · 60s auto-refresh</p>
        </div>
        <div className="flex gap-2">
          <button onClick={()=>refetch()} className="p-2 hover:bg-gray-100 dark:hover:bg-slate-700 rounded-lg text-gray-500 border border-gray-200 dark:border-slate-600" title="Refresh" aria-label="Refresh devices">
            <RefreshCw className="w-4 h-4" aria-hidden="true"/>
          </button>
          <div className="flex gap-1">
            <button onClick={()=>setView('grid')} aria-label="Grid view" aria-pressed={view==='grid'} className={`p-2 rounded-lg ${view==='grid'?'bg-blue-100 text-blue-600 dark:bg-blue-900/40':'text-gray-400 hover:bg-gray-100 dark:hover:bg-slate-700'}`}><LayoutGrid className="w-4 h-4"/></button>
            <button onClick={()=>setView('list')} aria-label="List view" aria-pressed={view==='list'} className={`p-2 rounded-lg ${view==='list'?'bg-blue-100 text-blue-600 dark:bg-blue-900/40':'text-gray-400 hover:bg-gray-100 dark:hover:bg-slate-700'}`}><List className="w-4 h-4"/></button>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        <StatCard label="Online"    value={online}  icon={Wifi}          color="emerald" loading={isLoading}/>
        <StatCard label="Offline"   value={offline} icon={WifiOff}       color={offline>0?'red':'emerald'} loading={isLoading}/>
        <StatCard label="In Alarm"  value={alarms}  icon={AlertTriangle} color={alarms>0?'red':'emerald'}  loading={isLoading}/>
        <StatCard label="Total"     value={total}   icon={Activity}      color="blue"    loading={isLoading}/>
      </div>

      <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 p-3">
        <div className="flex flex-wrap gap-2 items-center">
          <div className="relative">
            <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-gray-400"/>
            <input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Search device ID or name…"
              className="pl-9 pr-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500 w-48"/>
            {search && <button onClick={()=>setSearch('')} aria-label="Clear search" className="absolute right-2 top-1/2 -translate-y-1/2"><X className="w-3.5 h-3.5 text-gray-400"/></button>}
          </div>
          <select value={type} onChange={e=>setType(e.target.value)} aria-label="Filter by type"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Types</option>
            {TYPES.map(t=><option key={t}>{t}</option>)}
          </select>
          <select value={status} onChange={e=>setStatus(e.target.value)} aria-label="Filter by status"
            className="px-3 py-1.5 border border-gray-200 dark:border-slate-600 rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white">
            <option value="">All Statuses</option>
            <option value="online">Online</option>
            <option value="offline">Offline</option>
            <option value="warning">Warning</option>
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
          <span className="text-sm text-gray-500 ml-auto">{devices.length} devices</span>
        </div>
      </div>

      {isLoading ? (
        <div className={`grid gap-4 ${view==='grid'?'grid-cols-1 sm:grid-cols-2 lg:grid-cols-3':'grid-cols-1'}`}>
          {Array.from({length:6},(_,i)=><div key={i} className={`bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 animate-pulse ${view==='grid'?'h-40':'h-16'}`}/>)}
        </div>
      ) : devices.length === 0 ? (
        <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 py-16 text-center">
          <Activity className="w-10 h-10 text-gray-300 mx-auto mb-3"/>
          <p className="text-gray-500 font-medium">No IoT devices found</p>
          <p className="text-xs text-gray-400 mt-1">{hasFilters?'Adjust your filters':'Connect devices via the API to start monitoring'}</p>
        </div>
      ) : view === 'grid' ? (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {devices.map(d=>{
            const unit = TYPE_UNIT[d.sensor_type]||'';
            const inAlarm = d.last_value!=null&&((d.threshold_low!=null&&d.last_value<d.threshold_low)||(d.threshold_high!=null&&d.last_value>d.threshold_high));
            const pct = d.threshold_high && d.last_value!=null
              ? Math.min(Math.round((Number(d.last_value)/Number(d.threshold_high))*100),100) : null;
            return (
              <div key={d.id} onClick={()=>setSelected(d)}
                role="button"
                tabIndex={0}
                onKeyDown={e => (e.key === 'Enter' || e.key === ' ') && setSelected(d)}
                aria-label={`${d.name} — ${d.sensor_type} — Status: ${d.status}${d.last_value != null ? ` — Reading: ${d.last_value}` : ''}`}
                className={`bg-white dark:bg-slate-800 rounded-xl border-2 p-5 hover:shadow-md cursor-pointer transition-all ${
                  inAlarm?'border-red-300 dark:border-red-700':
                  d.status==='offline'?'border-gray-200 dark:border-slate-600 opacity-60':
                  d.status==='warning'?'border-amber-300 dark:border-amber-700':
                  'border-gray-200 dark:border-slate-700 hover:border-blue-300'
                }`}>
                <div className="flex items-start justify-between mb-3">
                  <div>
                    <p className="font-mono text-xs text-blue-600 dark:text-blue-400 font-bold">{d.device_id}</p>
                    <p className="font-bold text-gray-900 dark:text-white text-sm mt-0.5">{d.name}</p>
                    <p className="text-xs text-gray-400">{d.location||'—'}</p>
                  </div>
                  <Badge variant={statusVariant(d.status)} size="sm">{d.status}</Badge>
                </div>

                <div className="flex items-end justify-between mb-2">
                  <div>
                    <p className="text-xs text-gray-500 capitalize">{d.sensor_type}</p>
                    <p className={`text-2xl font-bold ${inAlarm?'text-red-600':'text-gray-900 dark:text-white'}`}>
                      {d.last_value != null ? `${d.last_value}${unit}` : <span className="text-sm text-gray-400">No data</span>}
                    </p>
                  </div>
                  <DeviceIcon type={d.sensor_type} className={`w-8 h-8 opacity-20 ${inAlarm?'text-red-500':'text-blue-500'}`}/>
                </div>

                {pct !== null && (
                  <ProgressBar value={pct} color={inAlarm?'red':pct>80?'amber':'blue'} size="sm" showLabel={false}/>
                )}

                {inAlarm && (
                  <div className="mt-2 flex items-center gap-1.5 text-xs text-red-600 font-medium">
                    <AlertTriangle className="w-3.5 h-3.5"/><span>Threshold exceeded</span>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      ) : (
        /* List view */
        <div className="bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 overflow-hidden">
          <table className="w-full">
            <thead className="bg-gray-50 dark:bg-slate-700 border-b border-gray-200 dark:border-slate-700">
              <tr>
                {['Device ID','Name','Type','Building','Location','Status','Value','Thresholds','Last Seen'].map(h=>(
                  <th key={h} className="px-4 py-3 text-left text-xs font-semibold text-gray-500 dark:text-slate-400 uppercase tracking-wider whitespace-nowrap">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-100 dark:divide-slate-700">
              {devices.map(d=>{
                const unit = TYPE_UNIT[d.sensor_type]||'';
                const inAlarm = d.last_value!=null&&((d.threshold_low!=null&&d.last_value<d.threshold_low)||(d.threshold_high!=null&&d.last_value>d.threshold_high));
                return (
                  <tr key={d.id} role="button" tabIndex={0} aria-label={`View device: ${d.name} (${d.device_id}) — Status: ${d.status}`}
                    className={`hover:bg-gray-50 dark:hover:bg-slate-700/40 transition-colors cursor-pointer ${inAlarm?'bg-red-50/20 dark:bg-red-900/5':''}`}
                    onClick={()=>setSelected(d)} onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();setSelected(d);}}}>
                    <td className="px-4 py-3 font-mono text-xs font-bold text-blue-600 dark:text-blue-400">{d.device_id}</td>
                    <td className="px-4 py-3 text-sm font-medium text-gray-900 dark:text-white">{d.name}</td>
                    <td className="px-4 py-3 text-xs text-gray-500 capitalize">{d.sensor_type}</td>
                    <td className="px-4 py-3 text-xs text-gray-500">{d.building_name||'—'}</td>
                    <td className="px-4 py-3 text-xs text-gray-500">{d.location||'—'}</td>
                    <td className="px-4 py-3"><Badge variant={statusVariant(d.status)} size="sm">{d.status}</Badge></td>
                    <td className={`px-4 py-3 text-sm font-bold ${inAlarm?'text-red-600':'text-gray-900 dark:text-white'}`}>
                      {d.last_value != null ? `${d.last_value}${unit}` : '—'}
                      {inAlarm && <AlertTriangle className="w-3.5 h-3.5 text-red-500 inline ml-1"/>}
                    </td>
                    <td className="px-4 py-3 text-xs text-gray-500">
                      {d.threshold_low ?? '—'} / {d.threshold_high ?? '—'} {unit}
                    </td>
                    <td className="px-4 py-3 text-xs text-gray-500">
                      {d.last_seen ? new Date(d.last_seen).toLocaleTimeString() : '—'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      <Modal isOpen={!!selected} onClose={()=>setSelected(null)}
        title={selected?`${selected.name} (${selected.device_id})`:'Sensor Detail'} size="xl">
        {selected && <DeviceDetail device={selected} onClose={()=>setSelected(null)}/>}
      </Modal>
    </div>
  );
}
