import { useState, useMemo } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Bell, BellOff, CheckCheck, AlertTriangle,
  Info, CheckCircle, Wrench, Shield, TrendingUp,
  Calendar, Package, X, RefreshCw,
} from 'lucide-react';
import { notificationsApi } from '../../api/client';
import { Badge } from '../../components/shared/index.jsx';
import { useToast } from '../../components/shared/Toast';

// ── Type metadata ─────────────────────────────────────────────
const TYPE_META = {
  info:       { icon: Info,          color: 'text-blue-500',   bg: 'bg-blue-50 dark:bg-blue-900/20',    label: 'Info'       },
  success:    { icon: CheckCircle,   color: 'text-emerald-500',bg: 'bg-emerald-50 dark:bg-emerald-900/20', label: 'Success'  },
  warning:    { icon: AlertTriangle, color: 'text-amber-500',  bg: 'bg-amber-50 dark:bg-amber-900/20',  label: 'Warning'    },
  error:      { icon: AlertTriangle, color: 'text-red-500',    bg: 'bg-red-50 dark:bg-red-900/20',      label: 'Alert'      },
  workorder:  { icon: Wrench,        color: 'text-blue-500',   bg: 'bg-blue-50 dark:bg-blue-900/20',    label: 'Work Order' },
  compliance: { icon: Shield,        color: 'text-amber-500',  bg: 'bg-amber-50 dark:bg-amber-900/20',  label: 'Compliance' },
  pm:         { icon: Calendar,      color: 'text-emerald-500',bg: 'bg-emerald-50 dark:bg-emerald-900/20', label: 'PM'      },
  inventory:  { icon: Package,       color: 'text-violet-500', bg: 'bg-violet-50 dark:bg-violet-900/20',label: 'Inventory'  },
  system:     { icon: TrendingUp,    color: 'text-gray-500',   bg: 'bg-gray-50 dark:bg-slate-800',      label: 'System'     },
};

const getMeta = (type) => TYPE_META[type] || TYPE_META.info;

// ── Time ago helper ───────────────────────────────────────────
const timeAgo = (iso) => {
  const diff = Date.now() - new Date(iso).getTime();
  const m = Math.floor(diff / 60000);
  if (m < 1)  return 'Just now';
  if (m < 60) return `${m}m ago`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ago`;
  const d = Math.floor(h / 24);
  if (d < 7)  return `${d}d ago`;
  return new Date(iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' });
};

// ── Single notification row ───────────────────────────────────
const NotifRow = ({ notif, onMarkRead }) => {
  const meta = getMeta(notif.type);
  const Icon = meta.icon;

  return (
    <div
      role={notif.is_read ? undefined : 'button'}
      tabIndex={notif.is_read ? undefined : 0}
      aria-label={notif.is_read ? undefined : `Mark "${notif.title}" as read`}
      onClick={() => !notif.is_read && onMarkRead(notif.id)}
      onKeyDown={e => { if (!notif.is_read && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); onMarkRead(notif.id); } }}
      className={`flex items-start gap-4 p-4 rounded-xl border transition-all
        ${notif.is_read
          ? 'border-gray-100 dark:border-slate-800 opacity-70'
          : `border-gray-200 dark:border-slate-700 ${meta.bg} cursor-pointer hover:opacity-90`
        }`}>
      {/* Icon */}
      <div className={`w-9 h-9 rounded-lg flex items-center justify-center flex-shrink-0 ${meta.bg}`}>
        <Icon className={`w-5 h-5 ${meta.color}`}/>
      </div>

      {/* Content */}
      <div className="flex-1 min-w-0">
        <div className="flex items-start justify-between gap-2">
          <div className="flex-1 min-w-0">
            <p className={`text-sm font-semibold leading-snug ${
              notif.is_read
                ? 'text-gray-500 dark:text-slate-400'
                : 'text-gray-900 dark:text-white'
            }`}>{notif.title}</p>
            {notif.message && (
              <p className="text-xs text-gray-500 dark:text-slate-400 mt-0.5 leading-relaxed">
                {notif.message}
              </p>
            )}
            <div className="flex items-center gap-2 mt-1.5">
              <Badge variant="default" size="sm">{getMeta(notif.type).label}</Badge>
              {notif.module && (
                <span className="text-[10px] text-gray-400 uppercase tracking-wide">{notif.module}</span>
              )}
              <span className="text-[10px] text-gray-400">{timeAgo(notif.created_at)}</span>
            </div>
          </div>

          {/* Unread indicator */}
          {!notif.is_read && (
            <div className="w-2 h-2 rounded-full bg-blue-500 flex-shrink-0 mt-1.5" title="Unread"/>
          )}
        </div>
      </div>
    </div>
  );
};

// ── Empty state ───────────────────────────────────────────────
const EmptyState = ({ filtered }) => (
  <div className="text-center py-16">
    <BellOff className="w-12 h-12 mx-auto text-gray-300 dark:text-slate-600 mb-4"/>
    <p className="text-base font-semibold text-gray-700 dark:text-slate-300">
      {filtered ? 'No notifications match this filter' : 'All caught up!'}
    </p>
    <p className="text-sm text-gray-400 dark:text-slate-500 mt-1">
      {filtered ? 'Try clearing the filter to see all notifications.' : 'New alerts will appear here as system events occur.'}
    </p>
  </div>
);

// ── Main page ─────────────────────────────────────────────────
export default function NotificationsPage() {
  const qc = useQueryClient();
  const toast = useToast();

  const [filter, setFilter]     = useState('all');  // 'all' | 'unread' | type key
  const [search, setSearch]     = useState('');

  const { data, isLoading, refetch } = useQuery({
    queryKey: ['notifications'],
    queryFn:  () => notificationsApi.list().then(r => r.data),
    staleTime: 30_000,
    refetchInterval: 60_000,
  });

  const notifications = Array.isArray(data) ? data : (data?.notifications || []);
  const unreadCount   = notifications.filter(n => !n.is_read).length;

  const markReadM = useMutation({
    mutationFn: (id) => notificationsApi.markRead(id),
    onSuccess:  () => qc.invalidateQueries({ queryKey: ['notifications'] }),
    onError:    () => toast('Failed to mark as read', 'error'),
  });

  const markAllM = useMutation({
    mutationFn: () => notificationsApi.readAll(),
    onSuccess:  () => { qc.invalidateQueries({ queryKey: ['notifications'] }); toast('All marked as read', 'success'); },
    onError:    () => toast('Failed to mark all read', 'error'),
  });

  // Derive unique types for filter pills
  const types = useMemo(() => {
    const seen = new Set();
    notifications.forEach(n => { if (n.type) seen.add(n.type); });
    return Array.from(seen);
  }, [notifications]);

  // Apply filters
  const visible = useMemo(() => {
    let list = notifications;
    if (filter === 'unread') list = list.filter(n => !n.is_read);
    else if (filter !== 'all') list = list.filter(n => n.type === filter);
    if (search.trim()) {
      const q = search.toLowerCase();
      list = list.filter(n =>
        n.title?.toLowerCase().includes(q) ||
        n.message?.toLowerCase().includes(q) ||
        n.module?.toLowerCase().includes(q)
      );
    }
    return list;
  }, [notifications, filter, search]);

  const isFiltered = filter !== 'all' || search.trim().length > 0;

  const FILTER_PILLS = [
    { id: 'all',    label: 'All' },
    { id: 'unread', label: `Unread${unreadCount > 0 ? ` (${unreadCount})` : ''}` },
    ...types.map(t => ({ id: t, label: getMeta(t).label })),
  ];

  return (
    <div className="max-w-3xl mx-auto space-y-5">
      {/* Header */}
      <div className="flex items-start justify-between">
        <div>
          <h1 className="text-xl font-bold text-gray-900 dark:text-white flex items-center gap-2">
            <Bell className="w-5 h-5 text-blue-600"/>
            Notifications
            {unreadCount > 0 && (
              <span className="inline-flex items-center justify-center w-5 h-5 text-[10px] font-bold text-white bg-blue-600 rounded-full">
                {unreadCount > 99 ? '99+' : unreadCount}
              </span>
            )}
          </h1>
          <p className="text-sm text-gray-500 dark:text-slate-400 mt-0.5">
            System alerts, PM due dates, compliance deadlines, and work order updates
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button onClick={() => refetch()} aria-label="Refresh notifications"
            className="p-2 text-gray-500 hover:text-gray-700 dark:text-slate-400 dark:hover:text-slate-200 hover:bg-gray-100 dark:hover:bg-slate-800 rounded-lg transition-colors"
            title="Refresh">
            <RefreshCw className="w-4 h-4"/>
          </button>
          {unreadCount > 0 && (
            <button
              onClick={() => markAllM.mutate()}
              disabled={markAllM.isPending}
              className="flex items-center gap-1.5 px-3 py-2 text-sm font-medium text-blue-600 dark:text-blue-400 hover:bg-blue-50 dark:hover:bg-blue-900/20 border border-blue-200 dark:border-blue-800 rounded-lg disabled:opacity-50 transition-colors">
              <CheckCheck className="w-4 h-4"/>
              Mark all read
            </button>
          )}
        </div>
      </div>

      {/* Search */}
      <div className="relative">
        <input
          value={search}
          onChange={e => setSearch(e.target.value)}
          placeholder="Search notifications…"
          className="w-full pl-4 pr-9 py-2.5 text-sm border border-gray-200 dark:border-slate-700 rounded-xl bg-white dark:bg-slate-800 text-gray-900 dark:text-white placeholder-gray-400 focus:outline-none focus:ring-2 focus:ring-blue-500"
        />
        {search && (
          <button onClick={() => setSearch('')} aria-label="Clear search"
            className="absolute right-3 top-1/2 -translate-y-1/2 text-gray-400 hover:text-gray-600">
            <X className="w-4 h-4"/>
          </button>
        )}
      </div>

      {/* Filter pills */}
      <div className="flex flex-wrap gap-2">
        {FILTER_PILLS.map(pill => (
          <button
            key={pill.id}
            onClick={() => setFilter(pill.id)}
            aria-pressed={filter === pill.id}
            className={`px-3 py-1.5 rounded-full text-xs font-medium transition-colors ${
              filter === pill.id
                ? 'bg-blue-600 text-white'
                : 'bg-gray-100 dark:bg-slate-800 text-gray-600 dark:text-slate-400 hover:bg-gray-200 dark:hover:bg-slate-700'
            }`}>
            {pill.label}
          </button>
        ))}
        {isFiltered && (
          <button
            onClick={() => { setFilter('all'); setSearch(''); }}
            className="px-3 py-1.5 rounded-full text-xs font-medium text-red-600 dark:text-red-400 bg-red-50 dark:bg-red-900/20 hover:bg-red-100 dark:hover:bg-red-900/30 flex items-center gap-1 transition-colors">
            <X className="w-3 h-3"/> Clear filters
          </button>
        )}
      </div>

      {/* Stats row */}
      {!isLoading && notifications.length > 0 && (
        <div className="flex gap-4 text-xs text-gray-500 dark:text-slate-400 px-1">
          <span>{notifications.length} total</span>
          <span>·</span>
          <span className={unreadCount > 0 ? 'text-blue-600 dark:text-blue-400 font-medium' : ''}>
            {unreadCount} unread
          </span>
          {visible.length !== notifications.length && (
            <>
              <span>·</span>
              <span>{visible.length} shown</span>
            </>
          )}
        </div>
      )}

      {/* Notification list */}
      <div className="space-y-2">
        {isLoading ? (
          Array.from({ length: 5 }, (_, i) => (
            <div key={i} className="h-20 bg-gray-100 dark:bg-slate-800 rounded-xl animate-pulse"/>
          ))
        ) : visible.length === 0 ? (
          <EmptyState filtered={isFiltered}/>
        ) : (
          visible.map(n => (
            <NotifRow
              key={n.id}
              notif={n}
              onMarkRead={(id) => markReadM.mutate(id)}
            />
          ))
        )}
      </div>

      {/* Footer hint */}
      {!isLoading && notifications.length > 0 && (
        <p className="text-center text-xs text-gray-400 dark:text-slate-500 pb-4">
          Showing the most recent 30 notifications · Auto-refreshes every minute
        </p>
      )}
    </div>
  );
}
