/**
 * GlobalSearch — Cmd+K / Ctrl+K command palette
 *
 * Usage: <GlobalSearch /> in App.jsx (renders as portal overlay)
 * Navigation: keyboard ↑↓ Enter Esc, or click
 */
import { useState, useEffect, useRef, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Search, X, Package, Wrench, Building2, ShoppingCart, Layers, ArrowRight,
} from 'lucide-react';
import api from '../../api/client';

const TYPE_META = {
  assets:     { label: 'Assets',     icon: Package,      route: id => `/assets?highlight=${id}`,     color: 'text-blue-600'   },
  workorders: { label: 'Work Orders',icon: Wrench,       route: id => `/work-orders?highlight=${id}`,color: 'text-amber-600'  },
  vendors:    { label: 'Vendors',    icon: ShoppingCart, route: id => `/vendors?highlight=${id}`,    color: 'text-purple-600' },
  buildings:  { label: 'Buildings',  icon: Building2,    route: _id => `/buildings`,                  color: 'text-emerald-600'},
  inventory:  { label: 'Inventory',  icon: Layers,       route: id => `/inventory?highlight=${id}`,  color: 'text-pink-600'   },
};

function flattenResults(data) {
  if (!data?.results) return [];
  const flat = [];
  Object.entries(data.results).forEach(([type, items]) => {
    items.forEach(item => flat.push({ ...item, type }));
  });
  return flat;
}

export default function GlobalSearch() {
  const [open,    setOpen]    = useState(false);
  const [query,   setQuery]   = useState('');
  const [cursor,  setCursor]  = useState(0);
  const inputRef  = useRef(null);
  const listRef   = useRef(null);
  const navigate  = useNavigate();

  // Keyboard shortcut: Cmd/Ctrl + K
  useEffect(() => {
    const handler = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
        e.preventDefault();
        setOpen(o => !o);
      }
      if (e.key === 'Escape') setOpen(false);
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, []);

  useEffect(() => { if (open) { setQuery(''); setCursor(0); setTimeout(() => inputRef.current?.focus(), 50); } }, [open]);

  const { data, isFetching } = useQuery({
    queryKey: ['global-search', query],
    queryFn:  () => api.get('/search', { params: { q: query } }).then(r => r.data),
    enabled:  open && query.length >= 2,
    keepPreviousData: true,
    staleTime: 5000,
  });

  const results = flattenResults(data);

  const go = useCallback((item) => {
    const meta = TYPE_META[item.type];
    if (meta) navigate(meta.route(item.id));
    setOpen(false);
  }, [navigate]);

  const handleKey = (e) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); setCursor(c => Math.min(c + 1, results.length - 1)); }
    if (e.key === 'ArrowUp')   { e.preventDefault(); setCursor(c => Math.max(c - 1, 0)); }
    if (e.key === 'Enter' && results[cursor]) go(results[cursor]);
  };

  useEffect(() => {
    const el = listRef.current?.querySelector(`[data-idx="${cursor}"]`);
    el?.scrollIntoView({ block: 'nearest' });
  }, [cursor]);

  // Group by type for rendering
  const grouped = {};
  results.forEach(r => { (grouped[r.type] = grouped[r.type] || []).push(r); });

  if (!open) return (
    <button
      onClick={() => setOpen(true)}
      aria-label="Open global search (Command K)"
      aria-keyshortcuts="Meta+k Ctrl+k"
      className="hidden md:flex items-center gap-2 px-3 py-1.5 text-sm text-gray-400 dark:text-slate-400
        border border-gray-200 dark:border-slate-700 rounded-lg hover:border-blue-400
        hover:text-blue-600 dark:hover:text-blue-400 transition-colors bg-white dark:bg-slate-800 focus:outline-none focus:ring-2 focus:ring-blue-500">
      <Search className="w-3.5 h-3.5" aria-hidden="true"/>
      <span>Search…</span>
      <kbd className="ml-2 text-xs bg-gray-100 dark:bg-slate-700 px-1.5 py-0.5 rounded font-mono" aria-hidden="true">⌘K</kbd>
    </button>
  );

  return (
    <div
      className="fixed inset-0 z-[100] flex items-start justify-center pt-[10vh] px-4"
      onClick={e => { if (e.target === e.currentTarget) setOpen(false); }}
      role="presentation"
    >
      {/* Backdrop */}
      <div className="fixed inset-0 bg-black/50" aria-hidden="true"/>

      {/* Palette */}
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Global search"
        className="relative w-full max-w-2xl bg-white dark:bg-slate-800 rounded-2xl shadow-2xl
          border border-gray-200 dark:border-slate-700 overflow-hidden"
      >
        {/* Input */}
        <div className="flex items-center gap-3 px-4 py-3 border-b border-gray-200 dark:border-slate-700">
          <Search className="w-5 h-5 text-gray-400 flex-shrink-0" aria-hidden="true"/>
          <input
            ref={inputRef}
            role="combobox"
            aria-expanded={results.length > 0}
            aria-controls="search-listbox"
            aria-activedescendant={results[cursor] ? `search-result-${cursor}` : undefined}
            aria-autocomplete="list"
            aria-label="Search"
            value={query}
            onChange={e => { setQuery(e.target.value); setCursor(0); }}
            onKeyDown={handleKey}
            placeholder="Search assets, work orders, vendors, buildings…"
            className="flex-1 bg-transparent text-gray-900 dark:text-white placeholder-gray-400
              dark:placeholder-slate-500 outline-none text-sm"
          />
          {isFetching && (
            <div
              className="w-4 h-4 border-2 border-blue-500 border-t-transparent rounded-full animate-spin"
              role="status"
              aria-label="Searching…"
            />
          )}
          <button
            onClick={() => setOpen(false)}
            className="text-gray-400 hover:text-gray-600 p-1 rounded focus:outline-none focus:ring-2 focus:ring-blue-500"
            aria-label="Close search"
          >
            <X className="w-4 h-4" aria-hidden="true"/>
          </button>
        </div>

        {/* aria-live region announces result count to screen readers */}
        <div aria-live="polite" aria-atomic="true" className="sr-only">
          {query.length >= 2 && !isFetching && (
            results.length === 0
              ? `No results for ${query}`
              : `${results.length} result${results.length !== 1 ? 's' : ''} found`
          )}
        </div>

        {/* Results */}
        <div
          ref={listRef}
          id="search-listbox"
          role="listbox"
          aria-label="Search results"
          className="max-h-[60vh] overflow-y-auto"
        >
          {query.length < 2 && (
            <div className="px-4 py-8 text-center text-sm text-gray-400 dark:text-slate-500">
              Type at least 2 characters to search
            </div>
          )}

          {query.length >= 2 && !isFetching && results.length === 0 && (
            <div className="px-4 py-8 text-center text-sm text-gray-400 dark:text-slate-500">
              No results for "<span className="font-medium">{query}</span>"
            </div>
          )}

          {Object.entries(grouped).map(([type, items]) => {
            const meta = TYPE_META[type];
            if (!meta || !items.length) return null;
            const Icon = meta.icon;
            return (
              <div key={type}>
                <div className="px-4 py-2 text-xs font-semibold text-gray-400 dark:text-slate-500
                  uppercase tracking-wider bg-gray-50 dark:bg-slate-900/30 flex items-center gap-1.5">
                  <Icon className={`w-3 h-3 ${meta.color}`}/>
                  {meta.label}
                </div>
                {items.map((item) => {
                  const globalIdx = results.indexOf(item);
                  const active    = cursor === globalIdx;
                  return (
                    <button
                      key={item.id}
                      data-idx={globalIdx}
                      onClick={() => go(item)}
                      className={`w-full flex items-center gap-3 px-4 py-3 text-left transition-colors
                        border-b border-gray-100 dark:border-slate-700/50 last:border-0
                        ${active
                          ? 'bg-blue-50 dark:bg-blue-900/20'
                          : 'hover:bg-gray-50 dark:hover:bg-slate-700/40'}`}>
                      <Icon className={`w-4 h-4 flex-shrink-0 ${meta.color}`}/>
                      <div className="flex-1 min-w-0">
                        <p className="text-sm font-medium text-gray-900 dark:text-white truncate">{item.title}</p>
                        <p className="text-xs text-gray-400 dark:text-slate-500 truncate">
                          {item.subtitle && <span className="font-mono">{item.subtitle}</span>}
                          {item.meta && <span> · {item.meta}</span>}
                        </p>
                      </div>
                      {active && <ArrowRight className="w-3.5 h-3.5 text-blue-500 flex-shrink-0"/>}
                    </button>
                  );
                })}
              </div>
            );
          })}
        </div>

        {/* Footer */}
        <div className="px-4 py-2 border-t border-gray-100 dark:border-slate-700 flex items-center gap-4 text-xs text-gray-400">
          <span><kbd className="font-mono bg-gray-100 dark:bg-slate-700 px-1 rounded">↑↓</kbd> navigate</span>
          <span><kbd className="font-mono bg-gray-100 dark:bg-slate-700 px-1 rounded">↵</kbd> open</span>
          <span><kbd className="font-mono bg-gray-100 dark:bg-slate-700 px-1 rounded">Esc</kbd> close</span>
          {data?.total > 0 && <span className="ml-auto">{data.total} result{data.total !== 1 ? 's' : ''}</span>}
        </div>
      </div>
    </div>
  );
}
