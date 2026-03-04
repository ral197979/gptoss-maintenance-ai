import { useState, useMemo, useCallback } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  ChevronLeft, ChevronRight, Plus, X, Calendar,
  AlertTriangle, CheckCircle, Clock, Building2,
  Wrench, Key, TrendingUp, Filter,
  List, LayoutGrid, Info,
} from 'lucide-react';
import { calendarApi, buildingsApi } from '../../api/client';
import { Modal, FormField, Badge, StatCard, ConfirmDialog } from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';
import { useAuthStore } from '../../context/authStore';

// ── Constants ─────────────────────────────────────────────────
const DAYS = ['Sun','Mon','Tue','Wed','Thu','Fri','Sat'];
const MONTHS = ['January','February','March','April','May','June',
                'July','August','September','October','November','December'];

const EVENT_TYPE_META = {
  work_order:  { label: 'Work Order',  icon: Wrench,    color: '#3B82F6' },
  pm_schedule: { label: 'PM Schedule', icon: CheckCircle, color: '#10B981' },
  compliance:  { label: 'Compliance',  icon: AlertTriangle, color: '#F59E0B' },
  lease:       { label: 'Lease',       icon: Building2,  color: '#8B5CF6' },
  capital:     { label: 'Capital',     icon: TrendingUp, color: '#EF4444' },
  event:       { label: 'Event',       icon: Calendar,   color: '#6B7280' },
};

const PRIORITY_DOT = { critical:'bg-red-500', high:'bg-orange-500', medium:'bg-yellow-500', low:'bg-green-500' };

const EMPTY_EVENT = {
  title:'', start_date:'', end_date:'', all_day:true,
  description:'', location:'', color:'#6B7280', building_id:'',
};

// ── Helpers ───────────────────────────────────────────────────
const toDateStr = (d) => d.toISOString().split('T')[0];
const addMonths  = (d, n) => { const r = new Date(d); r.setMonth(r.getMonth() + n); return r; };
const addDays    = (d, n) => { const r = new Date(d); r.setDate(r.getDate() + n); return r; };
const isSameDay  = (a, b) => toDateStr(new Date(a)) === toDateStr(new Date(b));
const fmt        = (d) => new Date(d).toLocaleDateString('en-GB', { day:'numeric', month:'short', year:'numeric' });

// Build calendar grid: 6 rows × 7 cols, starting from Sunday of the first week of month
const buildGrid = (year, month) => {
  const first = new Date(year, month, 1);
  const start = addDays(first, -first.getDay());
  return Array.from({ length: 42 }, (_, i) => addDays(start, i));
};

// Group events by their start date string
const groupByDate = (events) =>
  events.reduce((acc, ev) => {
    const key = toDateStr(new Date(ev.start));
    if (!acc[key]) acc[key] = [];
    acc[key].push(ev);
    return acc;
  }, {});

// ── Event Pill ────────────────────────────────────────────────
const EventPill = ({ event, onClick }) => (
  <button
    onClick={(e) => { e.stopPropagation(); onClick(event); }}
    className="w-full text-left text-[10px] font-medium px-1.5 py-0.5 rounded truncate leading-4 hover:opacity-90 transition-opacity"
    style={{ backgroundColor: event.color + '22', color: event.color, borderLeft: `2px solid ${event.color}` }}
    title={event.title}
  >
    {event.title}
  </button>
);

// ── Event Detail Panel ────────────────────────────────────────
const EventDetail = ({ event, onClose: _onClose, canCreate: _canCreate }) => {
  const meta  = EVENT_TYPE_META[event.source_type] || EVENT_TYPE_META.event;
  const Icon  = meta.icon;
  return (
    <div className="space-y-4">
      <div className="flex items-start gap-3">
        <div className="w-9 h-9 rounded-lg flex items-center justify-center flex-shrink-0"
             style={{ backgroundColor: event.color + '22' }}>
          <Icon className="w-5 h-5" style={{ color: event.color }} />
        </div>
        <div className="flex-1 min-w-0">
          <Badge variant="default" size="sm" className="mb-1">{meta.label}</Badge>
          <h3 className="font-bold text-gray-900 dark:text-white text-sm leading-tight">{event.title}</h3>
          <p className="text-xs text-gray-500 mt-0.5">{fmt(event.start)}</p>
        </div>
      </div>

      {event.meta && (
        <div className="bg-gray-50 dark:bg-slate-800 rounded-lg p-3 space-y-1.5 text-sm">
          {event.meta.building  && <Row icon={Building2} label="Building"  value={event.meta.building} />}
          {event.meta.asset     && <Row icon={Wrench}    label="Asset"     value={event.meta.asset} />}
          {event.meta.assigned  && <Row icon={Key}       label="Assigned"  value={event.meta.assigned} />}
          {event.meta.status    && <Row icon={Info}      label="Status"    value={event.meta.status} />}
          {event.meta.priority  && (
            <div className="flex items-center gap-2 text-xs">
              <span className={`w-2 h-2 rounded-full ${PRIORITY_DOT[event.meta.priority] || 'bg-gray-400'}`}/>
              <span className="text-gray-500 w-20 shrink-0">Priority</span>
              <span className="capitalize font-medium text-gray-900 dark:text-white">{event.meta.priority}</span>
            </div>
          )}
          {event.meta.description && (
            <p className="text-xs text-gray-600 dark:text-slate-300 pt-1 border-t border-gray-200 dark:border-slate-700">
              {event.meta.description}
            </p>
          )}
        </div>
      )}

      {event.url && (
        <a href={event.url} className="block text-center text-xs text-blue-600 hover:underline">
          View full record →
        </a>
      )}
    </div>
  );
};

const Row = ({ icon: Icon, label, value }) => (
  <div className="flex items-center gap-2 text-xs">
    <Icon className="w-3.5 h-3.5 text-gray-400 shrink-0" />
    <span className="text-gray-500 w-20 shrink-0">{label}</span>
    <span className="font-medium text-gray-900 dark:text-white truncate">{value}</span>
  </div>
);

// ── New Event Form ────────────────────────────────────────────
const EventForm = ({ initial, buildings, onSubmit, onCancel, isSubmitting }) => {
  const [form, setForm] = useState(initial || EMPTY_EVENT);
  const set = (k, v) => setForm(f => ({ ...f, [k]: v }));

  return (
    <div className="space-y-4">
      <FormField label="Title *">
        <input value={form.title} onChange={e=>set('title',e.target.value)}
          className="w-full border border-gray-300 dark:border-slate-600 rounded-lg px-3 py-2 text-sm bg-white dark:bg-slate-800 text-gray-900 dark:text-white focus:ring-2 focus:ring-blue-500 focus:border-transparent" />
      </FormField>
      <div className="grid grid-cols-2 gap-3">
        <FormField label="Start Date *">
          <input type="date" value={form.start_date} onChange={e=>set('start_date',e.target.value)}
            className="w-full border border-gray-300 dark:border-slate-600 rounded-lg px-3 py-2 text-sm bg-white dark:bg-slate-800 text-gray-900 dark:text-white focus:ring-2 focus:ring-blue-500" />
        </FormField>
        <FormField label="End Date">
          <input type="date" value={form.end_date} onChange={e=>set('end_date',e.target.value)}
            min={form.start_date}
            className="w-full border border-gray-300 dark:border-slate-600 rounded-lg px-3 py-2 text-sm bg-white dark:bg-slate-800 text-gray-900 dark:text-white focus:ring-2 focus:ring-blue-500" />
        </FormField>
      </div>
      <FormField label="Building">
        <select value={form.building_id} onChange={e=>set('building_id',e.target.value)}
          className="w-full border border-gray-300 dark:border-slate-600 rounded-lg px-3 py-2 text-sm bg-white dark:bg-slate-800 text-gray-900 dark:text-white focus:ring-2 focus:ring-blue-500">
          <option value="">— No building —</option>
          {buildings.map(b => <option key={b.id} value={b.id}>{b.name}</option>)}
        </select>
      </FormField>
      <FormField label="Location">
        <input value={form.location} onChange={e=>set('location',e.target.value)}
          placeholder="Room 301, Floor 2, etc."
          className="w-full border border-gray-300 dark:border-slate-600 rounded-lg px-3 py-2 text-sm bg-white dark:bg-slate-800 text-gray-900 dark:text-white focus:ring-2 focus:ring-blue-500" />
      </FormField>
      <FormField label="Description">
        <textarea rows={3} value={form.description} onChange={e=>set('description',e.target.value)}
          className="w-full border border-gray-300 dark:border-slate-600 rounded-lg px-3 py-2 text-sm bg-white dark:bg-slate-800 text-gray-900 dark:text-white focus:ring-2 focus:ring-blue-500 resize-none" />
      </FormField>
      <FormField label="Colour">
        <div className="flex items-center gap-2">
          <input type="color" value={form.color} onChange={e=>set('color',e.target.value)}
            className="w-10 h-8 rounded border border-gray-300 cursor-pointer" />
          <span className="text-sm text-gray-500">{form.color}</span>
        </div>
      </FormField>

      <div className="flex justify-end gap-2 pt-2">
        <button onClick={onCancel}
          className="px-4 py-2 text-sm font-medium text-gray-700 bg-gray-100 hover:bg-gray-200 dark:bg-slate-700 dark:text-slate-200 dark:hover:bg-slate-600 rounded-lg transition-colors">
          Cancel
        </button>
        <button onClick={() => onSubmit(form)} disabled={isSubmitting || !form.title || !form.start_date}
          className="px-4 py-2 text-sm font-medium text-white bg-blue-600 hover:bg-blue-700 rounded-lg disabled:opacity-50 disabled:cursor-not-allowed transition-colors">
          {isSubmitting ? 'Saving…' : 'Save Event'}
        </button>
      </div>
    </div>
  );
};

// ── Main Page ─────────────────────────────────────────────────
export default function CalendarPage() {
  const qc = useQueryClient();
  const { toast } = useToast();
  const { can } = useAuthStore();
  const canCreate = can('calendar');

  const [view, setView]           = useState('month');  // 'month' | 'list'
  const [current, setCurrent]     = useState(new Date());
  const [typeFilter, setTypeFilter] = useState('');
  const [bldgFilter, setBldgFilter] = useState('');
  const [selected, setSelected]   = useState(null);    // event detail
  const [showForm, setShowForm]   = useState(false);
  const [clickDate, setClickDate] = useState(null);    // date cell clicked
  const [deleteEvent, setDeleteEvent] = useState(null); // confirm delete

  const year  = current.getFullYear();
  const month = current.getMonth();
  const grid  = useMemo(() => buildGrid(year, month), [year, month]);

  const rangeStart = toDateStr(grid[0]);
  const rangeEnd   = toDateStr(grid[41]);

  // ── Queries ─────────────────────────────────────────────────
  const { data: evData, isLoading } = useQuery({
    queryKey: ['calendar-events', rangeStart, rangeEnd, typeFilter, bldgFilter],
    queryFn:  () => calendarApi.events({
      start: rangeStart, end: rangeEnd,
      ...(typeFilter && { type: typeFilter }),
      ...(bldgFilter && { building: bldgFilter }),
    }).then(r => r.data),
    staleTime: 60_000,
  });

  const { data: summary } = useQuery({
    queryKey: ['calendar-summary'],
    queryFn:  () => calendarApi.summary().then(r => r.data),
    staleTime: 120_000,
  });

  const { data: buildings = [] } = useQuery({
    queryKey: ['buildings'],
    queryFn:  () => buildingsApi.list().then(r => r.data),
    staleTime: 300_000,
  });

  const events = evData?.events || [];
  const byDate = useMemo(() => groupByDate(events), [events]);

  // ── Mutations ───────────────────────────────────────────────
  const invalidate = () => qc.invalidateQueries({ queryKey: ['calendar-events'] });

  const createM = useMutation({
    mutationFn: calendarApi.create,
    onSuccess: () => { invalidate(); setShowForm(false); toast('Event created', 'success'); },
    onError:   () => toast('Failed to create event', 'error'),
  });

  const deleteM = useMutation({
    mutationFn: (id) => calendarApi.delete(id),
    onSuccess: () => { invalidate(); setSelected(null); setDeleteEvent(null); toast('Event deleted', 'success'); },
    onError:   () => toast('Failed to delete event', 'error'),
  });

  // ── Handlers ────────────────────────────────────────────────
  const prevMonth = () => setCurrent(c => addMonths(c, -1));
  const nextMonth = () => setCurrent(c => addMonths(c, +1));
  const goToday   = () => setCurrent(new Date());

  const handleDayClick = useCallback((day) => {
    if (!canCreate) return;
    setClickDate(toDateStr(day));
    setShowForm(true);
  }, [canCreate]);

  // ── List view (next 60 days) ─────────────────────────────────
  const listEvents = useMemo(() => {
    const today = toDateStr(new Date());
    return events.filter(ev => ev.start >= today).slice(0, 100);
  }, [events]);

  // ── Legend ───────────────────────────────────────────────────
  const Legend = () => (
    <div className="flex flex-wrap gap-x-4 gap-y-1" role="group" aria-label="Event type filter">
      {Object.entries(EVENT_TYPE_META).map(([type, meta]) => (
        <button key={type} onClick={() => setTypeFilter(f => f === type ? '' : type)}
          aria-pressed={typeFilter === type}
          className={`flex items-center gap-1.5 text-xs transition-opacity ${typeFilter && typeFilter !== type ? 'opacity-40' : 'opacity-100'}`}>
          <span className="w-2.5 h-2.5 rounded-sm inline-block" style={{ backgroundColor: meta.color }} aria-hidden="true" />
          <span className="text-gray-600 dark:text-slate-400">{meta.label}</span>
        </button>
      ))}
    </div>
  );

  return (
    <div className="flex flex-col h-full gap-4">
      {/* ── Header ── */}
      <div className="flex flex-col sm:flex-row sm:items-center gap-3 flex-shrink-0">
        <div className="flex-1">
          <h1 className="text-xl font-bold text-gray-900 dark:text-white flex items-center gap-2">
            <Calendar className="w-5 h-5 text-blue-600" /> Scheduler &amp; Calendar
          </h1>
          <p className="text-sm text-gray-500 dark:text-slate-400">
            Unified view of work orders, PM schedules, compliance, leases, and capital milestones
          </p>
        </div>
        <div className="flex items-center gap-2">
          {canCreate && (
            <button onClick={() => { setClickDate(toDateStr(new Date())); setShowForm(true); }}
              className="flex items-center gap-1.5 bg-blue-600 hover:bg-blue-700 text-white text-sm font-medium px-3 py-2 rounded-lg transition-colors">
              <Plus className="w-4 h-4" /> New Event
            </button>
          )}
          <div className="flex border border-gray-200 dark:border-slate-700 rounded-lg overflow-hidden">
            <button onClick={() => setView('month')}
              className={`px-3 py-2 text-sm flex items-center gap-1 ${view==='month'
                ? 'bg-blue-600 text-white' : 'text-gray-600 dark:text-slate-400 hover:bg-gray-50 dark:hover:bg-slate-800'}`}>
              <LayoutGrid className="w-4 h-4" />
            </button>
            <button onClick={() => setView('list')}
              className={`px-3 py-2 text-sm flex items-center gap-1 ${view==='list'
                ? 'bg-blue-600 text-white' : 'text-gray-600 dark:text-slate-400 hover:bg-gray-50 dark:hover:bg-slate-800'}`}>
              <List className="w-4 h-4" />
            </button>
          </div>
        </div>
      </div>

      {/* ── Summary Cards ── */}
      {summary && (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 flex-shrink-0">
          <StatCard label="WOs Due (7d)"        value={summary.wo_due_7d}      color="blue"    icon={Wrench} />
          <StatCard label="PMs Due (30d)"        value={summary.pm_due_30d}     color="emerald" icon={CheckCircle} />
          <StatCard label="Compliance (30d)"     value={summary.compliance_30d} color="amber"   icon={AlertTriangle} />
          <StatCard label="Lease Expiries (30d)" value={summary.lease_exp_30d}  color="violet"  icon={Building2} />
        </div>
      )}

      {/* ── Filters ── */}
      <div className="flex flex-wrap items-center gap-3 flex-shrink-0">
        <Legend />
        <div className="ml-auto flex items-center gap-2">
          <Filter className="w-4 h-4 text-gray-400" />
          <select value={bldgFilter} onChange={e=>setBldgFilter(e.target.value)} aria-label="Filter by building"
            className="text-sm border border-gray-200 dark:border-slate-700 rounded-lg px-2 py-1.5 bg-white dark:bg-slate-800 text-gray-900 dark:text-white">
            <option value="">All buildings</option>
            {buildings.map(b => <option key={b.id} value={b.id}>{b.name}</option>)}
          </select>
          {(typeFilter || bldgFilter) && (
            <button onClick={() => { setTypeFilter(''); setBldgFilter(''); }}
              className="text-xs text-blue-600 hover:underline flex items-center gap-1">
              <X className="w-3 h-3" /> Clear
            </button>
          )}
        </div>
      </div>

      {/* ── Calendar Navigation ── */}
      <div className="flex items-center gap-3 flex-shrink-0">
        <button onClick={prevMonth} aria-label="Previous month"
          className="p-1.5 rounded-lg hover:bg-gray-100 dark:hover:bg-slate-800 text-gray-600 dark:text-slate-400">
          <ChevronLeft className="w-5 h-5" />
        </button>
        <h2 className="text-base font-semibold text-gray-900 dark:text-white min-w-[160px] text-center">
          {MONTHS[month]} {year}
        </h2>
        <button onClick={nextMonth} aria-label="Next month"
          className="p-1.5 rounded-lg hover:bg-gray-100 dark:hover:bg-slate-800 text-gray-600 dark:text-slate-400">
          <ChevronRight className="w-5 h-5" />
        </button>
        <button onClick={goToday}
          className="text-xs font-medium text-blue-600 hover:text-blue-800 px-2 py-1 rounded border border-blue-200 hover:border-blue-400 transition-colors">
          Today
        </button>
        {isLoading && <span className="text-xs text-gray-400 animate-pulse">Loading…</span>}
      </div>

      {/* ── Views ── */}
      {view === 'month' ? (
        <div className="flex-1 overflow-auto min-h-0">
          {/* Day headers */}
          <div role="row" className="grid grid-cols-7 border-b border-gray-200 dark:border-slate-700 mb-px">
            {DAYS.map(d => (
              <div key={d} role="columnheader" className="text-center text-xs font-medium text-gray-500 dark:text-slate-400 py-2">
                {d}
              </div>
            ))}
          </div>
          {/* Calendar grid */}
          <div role="grid" aria-label={`Calendar for ${new Date(year, month).toLocaleString('default', { month: 'long', year: 'numeric' })}`} className="grid grid-cols-7 gap-px bg-gray-200 dark:bg-slate-700">
            {grid.map((day, idx) => {
              const key      = toDateStr(day);
              const dayEvs   = byDate[key] || [];
              const isToday  = isSameDay(day, new Date());
              const isMonth  = day.getMonth() === month;
              const overflow = dayEvs.length > 3;
              return (
                <div key={idx}
                  role="gridcell"
                  tabIndex={isMonth ? 0 : -1}
                  aria-label={`${day.toLocaleDateString('default', {weekday:'long', month:'long', day:'numeric'})}${dayEvs.length > 0 ? `, ${dayEvs.length} event${dayEvs.length !== 1 ? 's' : ''}` : ''}`}
                  aria-current={isToday ? 'date' : undefined}
                  onClick={() => handleDayClick(day)}
                  onKeyDown={e => (e.key === 'Enter' || e.key === ' ') && handleDayClick(day)}
                  className={`bg-white dark:bg-slate-900 min-h-[90px] p-1 flex flex-col gap-0.5
                    ${isMonth ? '' : 'opacity-40'}
                    ${canCreate ? 'cursor-pointer hover:bg-blue-50/30 dark:hover:bg-blue-900/10' : ''}
                    transition-colors`}>
                  <span className={`text-xs font-medium self-end mb-0.5 w-5 h-5 flex items-center justify-center rounded-full
                    ${isToday ? 'bg-blue-600 text-white' : 'text-gray-700 dark:text-slate-300'}`}>
                    {day.getDate()}
                  </span>
                  {dayEvs.slice(0, 3).map(ev => (
                    <EventPill key={ev.id} event={ev} onClick={setSelected} />
                  ))}
                  {overflow && (
                    <button
                      onClick={e => { e.stopPropagation(); setSelected({ _group: dayEvs, date: key }); }}
                      aria-label={`Show ${dayEvs.length - 3} more events`}
                      className="text-[10px] text-blue-600 hover:underline pl-1">
                      +{dayEvs.length - 3} more
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      ) : (
        /* ── List View ── */
        <div className="flex-1 overflow-auto min-h-0">
          {listEvents.length === 0 ? (
            <div className="text-center py-16 text-gray-400">
              <Clock className="w-10 h-10 mx-auto mb-3 opacity-40" />
              <p className="text-sm font-medium text-gray-500 dark:text-slate-400">No upcoming events in this range</p>
              <p className="text-xs mt-1 text-gray-400">Switch to Month view and click any day to schedule an event</p>
            </div>
          ) : (
            <div className="space-y-1">
              {listEvents.map((ev, idx) => {
                const meta = EVENT_TYPE_META[ev.source_type] || EVENT_TYPE_META.event;
                const Icon = meta.icon;
                const prevDate = idx > 0 ? toDateStr(new Date(listEvents[idx-1].start)) : null;
                const thisDate = toDateStr(new Date(ev.start));
                const showDate = thisDate !== prevDate;
                return (
                  <div key={ev.id}>
                    {showDate && (
                      <div className="text-xs font-semibold text-gray-500 dark:text-slate-400 uppercase tracking-wide pt-3 pb-1 px-2">
                        {new Date(ev.start).toLocaleDateString('en-GB', { weekday:'long', day:'numeric', month:'long' })}
                      </div>
                    )}
                    <button
                      onClick={() => setSelected(ev)}
                      className="w-full flex items-center gap-3 p-2.5 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-800 transition-colors text-left">
                      <div className="w-8 h-8 rounded-lg flex items-center justify-center flex-shrink-0"
                           style={{ backgroundColor: ev.color + '22' }}>
                        <Icon className="w-4 h-4" style={{ color: ev.color }} />
                      </div>
                      <div className="flex-1 min-w-0">
                        <p className="text-sm font-medium text-gray-900 dark:text-white truncate">{ev.title}</p>
                        <p className="text-xs text-gray-500 dark:text-slate-400">
                          {meta.label}{ev.meta?.building ? ` · ${ev.meta.building}` : ''}
                        </p>
                      </div>
                      {ev.meta?.priority && (
                        <span className={`w-2 h-2 rounded-full flex-shrink-0 ${PRIORITY_DOT[ev.meta.priority] || 'bg-gray-300'}`} />
                      )}
                    </button>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* ── Event Detail Modal ── */}
      <Modal
        isOpen={!!selected && !selected._group}
        onClose={() => setSelected(null)}
        title="Event Details"
        size="sm">
        {selected && !selected._group && (
          <>
            <EventDetail event={selected} onClose={() => setSelected(null)} canCreate={canCreate} />
            {selected.source_type === 'event' && canCreate && (
              <div className="mt-4 pt-4 border-t border-gray-200 dark:border-slate-700 flex justify-end">
                <button
                  onClick={() => setDeleteEvent(selected)}
                  className="text-xs text-red-600 hover:underline flex items-center gap-1">
                  <X className="w-3 h-3" /> Delete event
                </button>
              </div>
            )}
          </>
        )}
      </Modal>

      {/* ── Overflow day Modal ── */}
      <Modal
        isOpen={!!selected?.date && !!selected?._group}
        onClose={() => setSelected(null)}
        title={selected?.date ? new Date(selected.date).toLocaleDateString('en-GB', { weekday:'long', day:'numeric', month:'long' }) : ''}
        size="sm">
        {selected?._group && (
          <div className="space-y-2 max-h-80 overflow-y-auto">
            {selected._group.map(ev => {
              const meta = EVENT_TYPE_META[ev.source_type] || EVENT_TYPE_META.event;
              const Icon = meta.icon;
              return (
                <button key={ev.id} onClick={() => setSelected(ev)}
                  className="w-full flex items-center gap-2 p-2 rounded-lg hover:bg-gray-50 dark:hover:bg-slate-800 text-left transition-colors">
                  <Icon className="w-4 h-4 flex-shrink-0" style={{ color: ev.color }} />
                  <div className="flex-1 min-w-0">
                    <p className="text-sm font-medium text-gray-900 dark:text-white truncate">{ev.title}</p>
                    <p className="text-xs text-gray-500">{meta.label}</p>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </Modal>

      {/* ── New Event Modal ── */}
      <Modal
        isOpen={showForm}
        onClose={() => setShowForm(false)}
        title="New Calendar Event"
        size="md">
        <EventForm
          initial={{ ...EMPTY_EVENT, start_date: clickDate || toDateStr(new Date()) }}
          buildings={buildings}
          onSubmit={(data) => createM.mutate(data)}
          onCancel={() => setShowForm(false)}
          isSubmitting={createM.isPending}
        />
      </Modal>

      <ConfirmDialog
        isOpen={!!deleteEvent}
        onClose={() => setDeleteEvent(null)}
        onConfirm={() => deleteM.mutate(deleteEvent?.source_id)}
        title="Delete Calendar Event"
        message={`Delete "${deleteEvent?.title}"? This cannot be undone.`}
      />
    </div>
  );
}
