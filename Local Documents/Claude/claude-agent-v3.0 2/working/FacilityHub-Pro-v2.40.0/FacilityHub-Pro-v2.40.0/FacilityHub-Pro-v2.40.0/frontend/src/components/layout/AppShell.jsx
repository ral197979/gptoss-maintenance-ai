import { useState, useEffect, useRef, useCallback } from 'react';
import { Outlet, NavLink, useNavigate, useMatch, useLocation } from 'react-router-dom';

// NavItem sets aria-current="page" imperatively via useMatch (React Router v6)
// This avoids the bug of passing a function reference as an HTML attribute.
function NavItem({ to, label, icon: Icon, sidebarOpen }) {
  const match = useMatch({ path: to, end: false });
  const isActive = !!match;
  return (
    <NavLink
      to={to}
      aria-current={isActive ? 'page' : undefined}
      className={
        `w-full px-3 py-2 flex items-center gap-2.5 text-sm transition-colors border-l-2 ${
          isActive
            ? 'bg-blue-600/20 text-blue-400 border-blue-400'
            : 'text-slate-400 hover:bg-slate-800 hover:text-white border-transparent'
        }`
      }
      title={!sidebarOpen ? label : ''}
    >
      <Icon className="w-4 h-4 flex-shrink-0" aria-hidden="true" />
      {sidebarOpen && <span className="truncate font-medium">{label}</span>}
      {isActive && <span className="sr-only">(current page)</span>}
    </NavLink>
  );
}

import {
  BarChart3, Building2, Package, Users, Shield, TrendingUp,
  Settings, Bell, Search, Menu, Sun, Moon, HelpCircle, LogOut,
  MessageSquare, X, Clock, LayoutDashboard,
  // Navigation icons used in NAV array
  ClipboardList, CalendarCheck, CalendarDays, ShoppingCart,
  Key, ShieldCheck, Cpu, Home, Receipt,
  RefreshCw,
  // New module icons
  AlertTriangle, GraduationCap, Timer, GitPullRequest,
  FileText, ListChecks, FileSpreadsheet, Plug, Globe, Activity,
  Truck, FileCode,
} from 'lucide-react';
import { useAuthStore } from '../../context/authStore';
import { searchApi, notificationsApi } from '../../api/client';
import Breadcrumb from '../shared/Breadcrumb';

const NAV = [
  { section: 'Main' },
  { to: '/dashboard',   label: 'Dashboard',        icon: LayoutDashboard, module: 'dashboard' },
  { section: 'Operations' },
  { to: '/assets',      label: 'Assets',            icon: Building2,       module: 'assets' },
  { to: '/workorders',  label: 'Work Orders',       icon: ClipboardList,   module: 'workorders' },
  { to: '/pmschedules', label: 'PM Schedules',      icon: CalendarCheck,   module: 'pmschedules' },
  { to: '/requests',    label: 'Service Requests',  icon: MessageSquare,   module: 'requests' },
  { section: 'Inventory & Vendors' },
  { to: '/inventory',   label: 'Inventory',         icon: Package,         module: 'inventory' },
  { to: '/vendors',     label: 'Vendors',           icon: Users,           module: 'vendors' },
  { to: '/vendorvisits',label: 'Vendor Visits',     icon: Truck,           module: 'vendorvisits' },
  { to: '/procurement', label: 'Procurement',       icon: ShoppingCart,    module: 'procurement' },
  { to: '/keys',        label: 'Keys',              icon: Key,             module: 'keys' },
  { section: 'Compliance & Leases' },
  { to: '/compliance',  label: 'Compliance',        icon: ShieldCheck,     module: 'compliance' },
  { to: '/warranties',  label: 'Warranties',        icon: Shield,          module: 'warranty' },
  { to: '/leases',      label: 'Leases',            icon: Home,            module: 'leases' },
  { section: 'Planning & Analytics' },
  { to: '/calendar',    label: 'Calendar',          icon: CalendarDays,    module: 'calendar' },
  { to: '/capital',     label: 'Capital Plan',      icon: TrendingUp,      module: 'capitalplan' },
  { to: '/iot',         label: 'IoT Monitoring',    icon: Cpu,             module: 'iot' },
  { to: '/analytics',   label: 'Analytics',         icon: BarChart3,       module: 'analytics' },
  { to: '/reports',     label: 'Reports',           icon: Receipt,         module: 'analytics' },
  { section: 'Workforce' },
  { to: '/safety',      label: 'Safety',            icon: AlertTriangle,   module: 'safety' },
  { to: '/training',    label: 'Training Matrix',   icon: GraduationCap,   module: 'training' },
  { to: '/timelabor',   label: 'Time & Labor',      icon: Timer,           module: 'timelabor' },
  { section: 'Projects' },
  { to: '/sowrfq',      label: 'SOW & RFQ',        icon: FileCode,        module: 'sowrfq' },
  { to: '/changeorders', label: 'Change Orders',    icon: GitPullRequest,  module: 'changeorders' },
  { to: '/fieldreports', label: 'Field Reports',    icon: FileText,        module: 'fieldreports' },
  { to: '/punchlist',   label: 'Punch Lists',       icon: ListChecks,      module: 'punchlist' },
  { to: '/quotes',      label: 'Quotes',            icon: FileSpreadsheet, module: 'quotes' },
  { section: 'System' },
  { to: '/integrations', label: 'Integrations',     icon: Plug,            module: 'integrations' },
  { to: '/portal',      label: 'Client Portal',     icon: Globe,           module: 'portal' },
  { to: '/progress',    label: 'Live Progress',     icon: Activity,        module: 'progress' },
  { to: '/notifications', label: 'Notifications',   icon: Bell,            module: 'notifications' },
  { to: '/settings',    label: 'Settings',          icon: Settings,        module: 'settings' },
];
const SECTION_LABELS = {
  'Main':                  '',
  'Operations':            'Operations',
  'Inventory & Vendors':   'Inventory & Vendors',
  'Compliance & Leases':   'Compliance & Leases',
  'Planning & Analytics':  'Planning & Analytics',
  'Workforce':             'Workforce',
  'Projects':              'Projects',
  'System':                'System',
};

export default function AppShell() {
  const { user, logout, can } = useAuthStore();
  const navigate = useNavigate();
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [darkMode, setDarkMode] = useState(() => localStorage.getItem('fh_dark') === 'true');

  // ── Document title (accessibility: screen readers announce page) ──
  const location = useLocation();
  useEffect(() => {
    const seg = location.pathname.replace(/^\//, '').split('/')[0];
    const navItem = NAV.find(n => n.to === `/${seg}`);
    document.title = navItem ? `${navItem.label} — FacilityHub Pro` : 'FacilityHub Pro';
  }, [location.pathname]);

  // ── PWA update banner ────────────────────────────────────────
  const [_swUpdateReady, setSwUpdateReady] = useState(false);
  useEffect(() => {
    const handler = () => setSwUpdateReady(true);
    window.addEventListener('fhp:sw-update-available', handler);
    return () => window.removeEventListener('fhp:sw-update-available', handler);
  }, []);

  // ── PWA update notification ──────────────────────────────
  const [_swUpdate, setSwUpdate] = useState(false);
  useEffect(() => {
    const handler = () => setSwUpdate(true);
    window.addEventListener('fhp:sw-update', handler);
    return () => window.removeEventListener('fhp:sw-update', handler);
  }, []);

  // ── Global search ────────────────────────────────────────
  const [searchQuery, setSearchQuery]   = useState('');
  const [searchResults, setSearchResults] = useState([]);
  const [searchOpen, setSearchOpen]     = useState(false);
  const [searchLoading, setSearchLoading] = useState(false);
  const searchRef = useRef(null);
  const searchDebounce = useRef(null);

  const handleSearchChange = useCallback((e) => {
    const val = e.target.value;
    setSearchQuery(val);
    clearTimeout(searchDebounce.current);
    if (!val.trim() || val.length < 2) { setSearchResults([]); setSearchOpen(false); return; }
    searchDebounce.current = setTimeout(async () => {
      setSearchLoading(true);
      try {
        const { data } = await searchApi.global(val);
        // Flatten grouped results, normalise label/sub fields
        const flat = Object.entries(data.results || {}).flatMap(([type, items]) =>
          items.map(item => ({ ...item, type, label: item.title, sub: [item.subtitle, item.meta].filter(Boolean).join(' · ') }))
        );
        setSearchResults(flat);
        setSearchOpen(true);
      } catch { setSearchResults([]); }
      finally { setSearchLoading(false); }
    }, 350);
  }, []);

  const handleSearchSelect = useCallback((result) => {
    const routes = { asset: '/assets', workorder: '/workorders', inventory: '/inventory', vendor: '/vendors', request: '/requests' };
    setSearchQuery(''); setSearchResults([]); setSearchOpen(false);
    const base = routes[result.type] || '/dashboard';
    // Deep-link: pass the record id as a query param so the target page can open it
    const path = result.id ? `${base}?highlight=${result.id}` : base;
    navigate(path);
  }, [navigate]);

  useEffect(() => {
    const handler = (e) => { if (searchRef.current && !searchRef.current.contains(e.target)) setSearchOpen(false); };
    document.addEventListener('mousedown', handler);
    return () => document.removeEventListener('mousedown', handler);
  }, []);

  const inputRef = useRef(null);

  // Cmd+K / Ctrl+K global shortcut
  useEffect(() => {
    const handler = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
        e.preventDefault();
        inputRef.current?.focus();
        inputRef.current?.select();
      }
      if (e.key === 'Escape') { setSearchOpen(false); setSearchQuery(''); setSearchResults([]); setShortcutsOpen(false); }
      if (e.key === '?' && !e.ctrlKey && !e.metaKey && e.target.tagName !== 'INPUT' && e.target.tagName !== 'TEXTAREA') {
        e.preventDefault(); setShortcutsOpen(o => !o);
      }
    };
    document.addEventListener('keydown', handler);
    return () => document.removeEventListener('keydown', handler);
  }, []);

  const TYPE_LABELS = { asset: 'Asset', workorder: 'Work Order', inventory: 'Inventory', vendor: 'Vendor', request: 'Request' };

  // ── Notifications ─────────────────────────────────────────
  const [notifOpen, setNotifOpen]   = useState(false);
  const [notifications, setNotifs]  = useState([]);
  const [notifUnread, setNotifUnread] = useState(0);
  const notifRef = useRef(null);

  const loadNotifs = useCallback(async () => {
    try {
      const { data } = await notificationsApi.list();
      const list = Array.isArray(data) ? data : (data.data || []);
      setNotifs(list.slice(0, 10));
      setNotifUnread(list.filter(n => !n.is_read).length);
    } catch { /* intentionally empty */ }
  }, []);

  useEffect(() => {
    loadNotifs();
    const interval = setInterval(loadNotifs, 60_000); // poll every 60s
    return () => clearInterval(interval);
  }, [loadNotifs]);

  useEffect(() => {
    const handler = (e) => { if (notifRef.current && !notifRef.current.contains(e.target)) setNotifOpen(false); };
    document.addEventListener('mousedown', handler);
    return () => document.removeEventListener('mousedown', handler);
  }, []);

  const handleMarkAllRead = async () => {
    await notificationsApi.readAll().catch(() => {});
    setNotifs(n => n.map(x => ({ ...x, is_read: true })));
    setNotifUnread(0);
  };
  const [_showNotifs, _setShowNotifs] = useState(false);
  const [sessionWarning, setSessionWarning] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);

  // Apply dark mode class
  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode);
    localStorage.setItem('fh_dark', darkMode);
  }, [darkMode]);

  // Session expiry warning (access token = 30 min; warn at 25 min)
  const [sessionMinutes, setSessionMinutes] = useState(30);
  useEffect(() => {
    const interval = setInterval(() => {
      setSessionMinutes(m => {
        const next = m - 1;
        if (next <= 5 && !sessionWarning) setSessionWarning(true);
        return Math.max(next, 0);
      });
    }, 60_000);
    return () => clearInterval(interval);
  }, [sessionWarning]);

  const handleLogout = async () => {
    await logout();
    navigate('/login');
  };

  const visibleNav = NAV.filter(n => n.section || can(n.module) || n.module === 'dashboard' || n.module === 'settings');
  const initials = user?.name?.split(' ').map(n => n[0]).join('') || '?';

  return (
    <div className={darkMode ? 'dark' : ''}>
      {/* Skip-to-content — allows keyboard users to bypass the sidebar */}
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:z-[100] focus:px-4 focus:py-2 focus:bg-blue-600 focus:text-white focus:rounded-lg focus:text-sm focus:font-medium"
      >
        Skip to main content
      </a>
      <div className="flex h-screen bg-gray-100 dark:bg-slate-950 text-gray-900 dark:text-white overflow-hidden">

        {/* ── Sidebar ── */}
        <aside className={`bg-slate-900 dark:bg-slate-950 border-r border-slate-800 text-white flex flex-col transition-all duration-200 flex-shrink-0 ${sidebarOpen ? 'w-56' : 'w-16'}`}>
          <div className="p-3 flex items-center justify-between border-b border-slate-800">
            {sidebarOpen && (
              <div>
                <h1 className="text-base font-bold tracking-tight">FacilityHub Pro</h1>
                <p className="text-[10px] text-slate-400 font-mono">v{typeof __APP_VERSION__ !== 'undefined' ? __APP_VERSION__ : '2.65.0'} Enterprise</p>
              </div>
            )}
            <button
              onClick={() => setSidebarOpen(o => !o)}
              className="p-1.5 hover:bg-slate-800 rounded-lg"
              aria-label={sidebarOpen ? 'Collapse sidebar' : 'Expand sidebar'}
              aria-expanded={sidebarOpen}
            >
              <Menu className="w-4 h-4" />
            </button>
          </div>

          <nav className="flex-1 overflow-y-auto py-2" aria-label="Main navigation">
            {visibleNav.map((item, idx) => {
              const prevSection = idx > 0 ? visibleNav[idx - 1].section : null;
              const showSection = sidebarOpen && item.section !== prevSection && SECTION_LABELS[item.section];
              return (
                <div key={item.to || `section-${idx}`}>
                  {showSection && (
                    <p className="px-4 pt-4 pb-1 text-[10px] font-bold text-slate-500 uppercase tracking-widest">
                      {SECTION_LABELS[item.section]}
                    </p>
                  )}
                  {item.to && (
                    <NavItem
                      to={item.to}
                      label={item.label}
                      icon={item.icon}
                      sidebarOpen={sidebarOpen}
                    />
                  )}
                </div>
              );
            })}
          </nav>

          <div className="p-3 border-t border-slate-800">
            {sidebarOpen ? (
              <div className="flex items-center gap-2.5">
                <div className="w-8 h-8 rounded-full bg-blue-600 flex items-center justify-center text-xs font-bold">{initials}</div>
                <div className="min-w-0">
                  <p className="text-xs font-medium truncate">{user?.name}</p>
                  <p className="text-[10px] text-slate-500">{user?.role?.replace('_',' ')}</p>
                </div>
              </div>
            ) : (
              <div className="w-8 h-8 rounded-full bg-blue-600 flex items-center justify-center text-xs font-bold mx-auto">{initials}</div>
            )}
          </div>
        </aside>

        {/* ── Main ── */}
        <div className="flex-1 flex flex-col overflow-hidden">

          {/* Session warning */}
          {sessionWarning && (
            <div className="bg-amber-500 text-white text-sm px-5 py-2 flex items-center justify-between flex-shrink-0" role="alert" aria-live="assertive">
              <span className="flex items-center gap-2"><Clock className="w-4 h-4" />Your session will expire soon. Please save your work.</span>
              <div className="flex items-center gap-2">
                <button
                  onClick={async () => {
                    try {
                      // Refresh via HttpOnly cookie (no localStorage token needed)
                      const { default: api } = await import('../../api/client');
                      await api.post('/auth/refresh');
                    } catch { /* intentionally empty */ }
                    setSessionWarning(false);
                    setSessionMinutes(30);
                  }}
                  className="flex items-center gap-1 px-2 py-0.5 bg-white/20 hover:bg-white/30 rounded text-xs font-medium"
                >
                  <RefreshCw className="w-3 h-3" /> Extend
                </button>
                <button onClick={() => setSessionWarning(false)} className="p-1 hover:bg-white/20 rounded"><X className="w-4 h-4" /></button>
              </div>
            </div>
          )}

          {/* Top Bar */}
          <header className="bg-white dark:bg-slate-900 border-b border-gray-200 dark:border-slate-800 px-5 py-3 flex items-center gap-4 flex-shrink-0">
            {/* Breadcrumb */}
            <Breadcrumb />

            {/* Search */}
            <div className="relative flex-1 max-w-md" ref={searchRef}>
              <Search className="w-4 h-4 text-gray-400 absolute left-3 top-1/2 -translate-y-1/2 z-10" />
              {searchLoading && <div className="absolute right-3 top-1/2 -translate-y-1/2 w-3.5 h-3.5 border-2 border-blue-500 border-t-transparent rounded-full animate-spin" />}
              <input
                value={searchQuery}
                onChange={handleSearchChange}
                onFocus={() => searchResults.length > 0 && setSearchOpen(true)}
                placeholder="Search assets, work orders, vendors…"
                aria-label="Global search"
                aria-expanded={searchOpen}
                aria-haspopup="listbox"
                role="combobox"
                autoComplete="off"
                className="w-full pl-9 pr-3 py-2 border border-gray-200 dark:border-slate-700 rounded-lg text-sm bg-transparent dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500 dark:bg-slate-800"
              />
              {searchOpen && searchResults.length > 0 && (
                <ul role="listbox" aria-label="Search results" className="absolute top-full left-0 mt-1 w-full bg-white dark:bg-slate-800 border border-gray-200 dark:border-slate-700 rounded-xl shadow-2xl z-50 overflow-hidden max-h-80 overflow-y-auto">
                  {searchResults.map((r, i) => (
                    <li key={i} role="option" aria-selected="false">
                      <button
                        onClick={() => handleSearchSelect(r)}
                        className="w-full px-4 py-2.5 flex items-center gap-3 hover:bg-gray-50 dark:hover:bg-slate-700 text-left transition-colors"
                      >
                        <span className="text-[10px] font-bold px-1.5 py-0.5 bg-blue-100 dark:bg-blue-900/50 text-blue-600 dark:text-blue-300 rounded uppercase flex-shrink-0 w-20 text-center">{TYPE_LABELS[r.type] || r.type}</span>
                        <span className="flex-1 min-w-0">
                          <span className="block text-sm font-medium text-gray-900 dark:text-white truncate">{r.label}</span>
                          {r.sub && <span className="block text-xs text-gray-400 dark:text-slate-500 truncate">{r.sub}</span>}
                        </span>
                        {r.status && <span className="text-xs text-gray-400 dark:text-slate-500 flex-shrink-0">{r.status}</span>}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="flex items-center gap-2 ml-auto">
              <button onClick={() => setDarkMode(d => !d)} className="p-2 hover:bg-gray-100 dark:hover:bg-slate-800 rounded-lg" aria-label={darkMode ? 'Light mode' : 'Dark mode'}>
                {darkMode ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4 text-gray-500" />}
              </button>
              <div className="relative" ref={notifRef}>
                <button
                  onClick={() => setNotifOpen(o => !o)}
                  className="p-2 hover:bg-gray-100 dark:hover:bg-slate-800 rounded-lg relative"
                  aria-label={`Notifications${notifUnread > 0 ? ` (${notifUnread} unread)` : ''}`}
                  aria-expanded={notifOpen}
                  aria-haspopup="true"
                >
                  <Bell className="w-4 h-4 text-gray-500 dark:text-slate-400" />
                  {notifUnread > 0 && (
                    <span className="absolute top-1 right-1 w-2 h-2 bg-red-500 rounded-full" aria-hidden="true" />
                  )}
                </button>
                {notifOpen && (
                  <div className="absolute right-0 top-full mt-2 w-80 bg-white dark:bg-slate-800 border border-gray-200 dark:border-slate-700 rounded-xl shadow-2xl z-50 overflow-hidden">
                    <div className="flex items-center justify-between px-4 py-3 border-b border-gray-100 dark:border-slate-700">
                      <h3 className="text-sm font-semibold text-gray-900 dark:text-white">Notifications</h3>
                      {notifUnread > 0 && (
                        <button onClick={handleMarkAllRead} className="text-xs text-blue-600 hover:underline">Mark all read</button>
                      )}
                    </div>
                    <ul className="max-h-72 overflow-y-auto divide-y divide-gray-100 dark:divide-slate-700">
                      {notifications.length === 0 ? (
                        <li className="px-4 py-8 text-center text-sm text-gray-400">No notifications</li>
                      ) : notifications.map(n => (
                        <li key={n.id} className={`px-4 py-3 ${!n.is_read ? 'bg-blue-50 dark:bg-blue-900/10' : ''}`}>
                          <p className="text-sm text-gray-800 dark:text-slate-200">{n.message || n.title}</p>
                          <p className="text-xs text-gray-400 mt-0.5">{n.created_at ? new Date(n.created_at).toLocaleString() : ''}</p>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
              <button onClick={() => setShortcutsOpen(o => !o)} className="p-2 hover:bg-gray-100 dark:hover:bg-slate-800 rounded-lg" aria-label="Keyboard shortcuts">
                <HelpCircle className="w-4 h-4 text-gray-500" />
              </button>
              <div className="flex items-center gap-2 ml-2 pl-2 border-l border-gray-200 dark:border-slate-700">
                <div className="text-right hidden sm:block">
                  <p className="text-xs font-medium text-gray-700 dark:text-slate-300">{user?.name}</p>
                  <p className={`text-[10px] ${sessionMinutes <= 5 ? 'text-red-500' : 'text-gray-400'}`}>
                    {sessionMinutes > 0 ? `Session: ${sessionMinutes}m` : 'Session expired'}
                  </p>
                </div>
                <div className="w-8 h-8 rounded-full bg-blue-600 flex items-center justify-center text-white text-xs font-bold">{initials}</div>
                <button onClick={handleLogout} className="p-1.5 hover:bg-red-50 dark:hover:bg-red-900/20 rounded-lg text-gray-400 hover:text-red-500" aria-label="Sign out">
                  <LogOut className="w-4 h-4" />
                </button>
              </div>
            </div>
          </header>

          {/* Page content */}
          <main id="main-content" className="flex-1 overflow-y-auto p-5" aria-label="Page content" tabIndex={-1}>
            <Outlet />
          </main>
        </div>
      </div>

      {/* Keyboard shortcuts dialog */}
      {shortcutsOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50" onClick={() => setShortcutsOpen(false)}>
          <div className="bg-white dark:bg-slate-800 border border-gray-200 dark:border-slate-700 rounded-xl shadow-2xl w-full max-w-sm mx-4" onClick={e => e.stopPropagation()} role="dialog" aria-modal="true" aria-labelledby="shortcuts-title">
            <div className="flex items-center justify-between px-5 py-3 border-b border-gray-100 dark:border-slate-700">
              <h2 id="shortcuts-title" className="text-sm font-semibold text-gray-900 dark:text-white">Keyboard Shortcuts</h2>
              <button onClick={() => setShortcutsOpen(false)} className="p-1 hover:bg-gray-100 dark:hover:bg-slate-700 rounded" aria-label="Close"><X className="w-4 h-4" /></button>
            </div>
            <div className="px-5 py-3 space-y-2 text-sm">
              {[
                ['Ctrl + K', 'Search'],
                ['?', 'Show shortcuts'],
                ['Esc', 'Close dialog / search'],
              ].map(([key, desc]) => (
                <div key={key} className="flex items-center justify-between py-1">
                  <span className="text-gray-600 dark:text-slate-300">{desc}</span>
                  <kbd className="px-2 py-0.5 bg-gray-100 dark:bg-slate-700 text-gray-700 dark:text-slate-300 text-xs rounded border border-gray-200 dark:border-slate-600 font-mono">{key}</kbd>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
