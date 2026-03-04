// ============================================================
// FacilityHub Pro — Shared UI Components
// ============================================================
import { useEffect, useRef } from 'react';
import { X, ArrowUp, ArrowDown } from 'lucide-react';

// ── Badge ─────────────────────────────────────────────────────
const BADGE_COLORS = {
  default: 'bg-gray-100 text-gray-700 dark:bg-gray-700 dark:text-gray-300',
  primary: 'bg-blue-100 text-blue-700 dark:bg-blue-900 dark:text-blue-300',
  success: 'bg-emerald-100 text-emerald-700 dark:bg-emerald-900 dark:text-emerald-300',
  warning: 'bg-amber-100 text-amber-700 dark:bg-amber-900 dark:text-amber-300',
  danger:  'bg-red-100 text-red-700 dark:bg-red-900 dark:text-red-300',
  info:    'bg-cyan-100 text-cyan-700 dark:bg-cyan-900 dark:text-cyan-300',
  purple:  'bg-violet-100 text-violet-700 dark:bg-violet-900 dark:text-violet-300',
};
export const Badge = ({ children, variant = 'default', size = 'sm' }) => (
  <span className={`inline-flex items-center font-semibold rounded-full ${size === 'sm' ? 'px-2.5 py-0.5 text-xs' : 'px-3 py-1 text-sm'} ${BADGE_COLORS[variant] || BADGE_COLORS.default}`}>
    {children}
  </span>
);

// ── StatCard ──────────────────────────────────────────────────
const TW_COLOR = { blue:'bg-blue-100 dark:bg-blue-900/40', emerald:'bg-emerald-100 dark:bg-emerald-900/40', amber:'bg-amber-100 dark:bg-amber-900/40', red:'bg-red-100 dark:bg-red-900/40', violet:'bg-violet-100 dark:bg-violet-900/40', cyan:'bg-cyan-100 dark:bg-cyan-900/40', orange:'bg-orange-100 dark:bg-orange-900/40', pink:'bg-pink-100 dark:bg-pink-900/40', gray:'bg-gray-100 dark:bg-slate-700', default:'bg-gray-100 dark:bg-slate-700' };
const TW_ICON  = { blue:'text-blue-600 dark:text-blue-400', emerald:'text-emerald-600 dark:text-emerald-400', amber:'text-amber-600 dark:text-amber-400', red:'text-red-600 dark:text-red-400', violet:'text-violet-600 dark:text-violet-400', cyan:'text-cyan-600 dark:text-cyan-400', orange:'text-orange-600 dark:text-orange-400', pink:'text-pink-600 dark:text-pink-400', gray:'text-gray-500 dark:text-slate-400', default:'text-gray-500 dark:text-slate-400' };
export const StatCard = ({ label, value, icon: Icon, trend, trendDir, color = 'blue', onClick, subtitle, loading }) => (
  <div onClick={onClick} className={`bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 p-5 hover:shadow-lg transition-all duration-200 ${onClick ? 'cursor-pointer hover:border-blue-300 dark:hover:border-blue-600' : ''}`}>
    <div className="flex items-start justify-between mb-3">
      <div className={`p-2.5 rounded-lg ${TW_COLOR[color] || TW_COLOR.blue}`}>
        <Icon className={`w-5 h-5 ${TW_ICON[color] || TW_ICON.blue}`} />
      </div>
      {trend && (
        <span className={`flex items-center text-xs font-semibold ${trendDir === 'up' ? 'text-emerald-600' : 'text-red-500'}`}>
          {trendDir === 'up' ? <ArrowUp className="w-3 h-3 mr-0.5" /> : <ArrowDown className="w-3 h-3 mr-0.5" />}
          {trend}
        </span>
      )}
    </div>
    <p className="text-sm text-gray-500 dark:text-slate-400 font-medium">{label}</p>
    {loading ? (
      <div className="h-8 w-20 bg-gray-200 dark:bg-slate-700 rounded animate-pulse mt-1" />
    ) : (
      <p className="text-2xl font-bold text-gray-900 dark:text-white mt-0.5">{value}</p>
    )}
    {subtitle && <p className="text-xs text-gray-400 dark:text-slate-500 mt-1">{subtitle}</p>}
  </div>
);

// ── ProgressBar ───────────────────────────────────────────────
const TW_BAR = { blue:'bg-blue-500', emerald:'bg-emerald-500', amber:'bg-amber-500', red:'bg-red-500', violet:'bg-violet-500', cyan:'bg-cyan-500', orange:'bg-orange-500', pink:'bg-pink-500', gray:'bg-gray-400' };
export const ProgressBar = ({ value, max = 100, color = 'blue', size = 'md', showLabel = true }) => (
  <div className="w-full">
    <div className={`w-full bg-gray-200 dark:bg-slate-700 rounded-full ${size === 'sm' ? 'h-1.5' : 'h-2.5'}`}>
      <div className={`h-full rounded-full ${TW_BAR[color] || TW_BAR.blue} transition-all duration-500`} style={{ width: `${Math.min((value / max) * 100, 100)}%` }} />
    </div>
    {showLabel && <p className="text-xs text-gray-500 dark:text-slate-400 mt-1">{value}%</p>}
  </div>
);

// ── Modal ────────────────────────────────────────────────────
let modalCounter = 0; // unique IDs for stacked modals

export const Modal = ({ isOpen, onClose, title, children, size = 'lg' }) => {
  const dialogRef = useRef(null);
  const titleId = useRef(`modal-title-${++modalCounter}`).current;

  useEffect(() => {
    if (!isOpen) return;

    // Focus trap
    const focusable = 'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])';
    const trap = (e) => {
      if (e.key !== 'Tab' || !dialogRef.current) return;
      const els = Array.from(dialogRef.current.querySelectorAll(focusable)).filter(el => !el.disabled);
      if (!els.length) return;
      const first = els[0]; const last = els[els.length - 1];
      if (e.shiftKey) { if (document.activeElement === first) { e.preventDefault(); last.focus(); } }
      else            { if (document.activeElement === last)  { e.preventDefault(); first.focus(); } }
    };
    const onKey = (e) => {
      if (e.key === 'Escape') onClose();
      trap(e);
    };

    // Move focus into modal
    const prev = document.activeElement;
    setTimeout(() => dialogRef.current?.querySelector(focusable)?.focus(), 0);

    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('keydown', onKey);
      prev?.focus?.(); // return focus on close
    };
  }, [isOpen, onClose]);

  if (!isOpen) return null;
  const w = size === 'sm' ? 'max-w-md' : size === 'lg' ? 'max-w-2xl' : 'max-w-4xl';
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/50" onClick={onClose}>
      <div ref={dialogRef} role="dialog" aria-modal="true" aria-labelledby={titleId}
        className={`bg-white dark:bg-slate-800 rounded-xl shadow-2xl ${w} w-full max-h-[85vh] overflow-hidden flex flex-col`}
        onClick={e => e.stopPropagation()}
      >
        <div className="flex items-center justify-between px-6 py-4 border-b border-gray-200 dark:border-slate-700">
          <h3 id={titleId} className="text-lg font-bold text-gray-900 dark:text-white">{title}</h3>
          <button onClick={onClose} className="p-1.5 hover:bg-gray-100 dark:hover:bg-slate-700 rounded-lg" aria-label="Close dialog">
            <X className="w-5 h-5" />
          </button>
        </div>
        <div className="flex-1 overflow-y-auto p-6">{children}</div>
      </div>
    </div>
  );
};

// ── ConfirmDialog + EmptyState ────────────────────────────────
// Single source of truth: primitives.jsx
// These re-exports replace former inline definitions to prevent prop-shape
// divergence. All callers continue to work — primitive versions are a superset
// (ConfirmDialog adds `loading` + `confirmVariant`; EmptyState adds `action`).
export { ConfirmDialog, EmptyState, SectionCard } from './primitives';

// ── Pagination ────────────────────────────────────────────────
export const Pagination = ({ total, page, perPage, onPageChange }) => {
  const pages = Math.ceil(total / perPage);
  if (pages <= 1) return (
    <div className="px-4 py-3 bg-gray-50 dark:bg-slate-700 border-t border-gray-200 dark:border-slate-700 text-sm text-gray-500 dark:text-slate-400">
      Showing all {total} items
    </div>
  );
  const start = (page - 1) * perPage + 1;
  const end = Math.min(page * perPage, total);
  return (
    <div className="px-4 py-3 bg-gray-50 dark:bg-slate-700 border-t border-gray-200 dark:border-slate-700 flex items-center justify-between">
      <span className="text-sm text-gray-500 dark:text-slate-400">Showing {start}–{end} of {total}</span>
      <nav aria-label="Pagination" className="flex items-center gap-1">
        <button disabled={page <= 1} onClick={() => onPageChange(page - 1)} aria-label="Previous page" className="px-2.5 py-1 text-sm border border-gray-200 dark:border-slate-600 rounded-lg disabled:opacity-40 hover:bg-gray-100 dark:hover:bg-slate-600">Prev</button>
        {Array.from({ length: Math.min(pages, 5) }, (_, i) => {
          const p = pages <= 5 ? i + 1 : page <= 3 ? i + 1 : page >= pages - 2 ? pages - 4 + i : page - 2 + i;
          return <button key={p} onClick={() => onPageChange(p)} aria-label={`Page ${p}`} aria-current={p === page ? 'page' : undefined} className={`px-2.5 py-1 text-sm rounded-lg ${p === page ? 'bg-blue-600 text-white' : 'border border-gray-200 dark:border-slate-600 hover:bg-gray-100 dark:hover:bg-slate-600'}`}>{p}</button>;
        })}
        <button disabled={page >= pages} onClick={() => onPageChange(page + 1)} aria-label="Next page" className="px-2.5 py-1 text-sm border border-gray-200 dark:border-slate-600 rounded-lg disabled:opacity-40 hover:bg-gray-100 dark:hover:bg-slate-600">Next</button>
      </nav>
    </div>
  );
};

// ── FormField (accessible) ────────────────────────────────────
// Backward-compatible upgrade: adds `error` prop support with aria-invalid
// and aria-describedby wiring. All existing call sites continue to work
// unchanged; error state is opt-in.
export const FormField = ({ label, value, onChange, type = 'text', options, placeholder, required, name, error, children }) => {
  const id = `ff-${name || label?.toLowerCase().replace(/\s+/g, '-')}`;
  const errorId = `${id}-err`;
  const hasError = Boolean(error);
  const sharedAttrs = {
    id,
    'aria-invalid':      hasError ? 'true' : undefined,
    'aria-describedby':  hasError ? errorId : undefined,
    'aria-required':     required ? 'true' : undefined,
  };
  const baseCls = `w-full px-3 py-2 border rounded-lg text-sm bg-white dark:bg-slate-800 dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500 ${
    hasError
      ? 'border-red-400 dark:border-red-500'
      : 'border-gray-200 dark:border-slate-600'
  }`;
  return (
    <div>
      {label && (
        <label htmlFor={id} className="block text-sm font-medium text-gray-700 dark:text-slate-300 mb-1">
          {label}{required && <span className="text-red-500 ml-0.5" aria-hidden="true">*</span>}
          {required && <span className="sr-only"> (required)</span>}
        </label>
      )}
      {/* Render-prop / child slot for custom inputs (e.g. CalendarPage) */}
      {children ? (
        children
      ) : type === 'select' ? (
        <select {...sharedAttrs} value={value} onChange={e => onChange(e.target.value)} className={baseCls}>
          <option value="">Select...</option>
          {options?.map(o => <option key={o.value ?? o} value={o.value ?? o}>{o.label ?? o}</option>)}
        </select>
      ) : type === 'textarea' ? (
        <textarea {...sharedAttrs} value={value} onChange={e => onChange(e.target.value)} placeholder={placeholder} rows={3} className={baseCls} />
      ) : (
        <input {...sharedAttrs} type={type} value={value} onChange={e => onChange(e.target.value)} placeholder={placeholder} className={baseCls} {...(type === 'number' ? { min: '0' } : {})} />
      )}
      {hasError && (
        <p id={errorId} role="alert" className="mt-1 text-xs text-red-500 dark:text-red-400">
          {error}
        </p>
      )}
    </div>
  );
};

// ── AccessDenied ──────────────────────────────────────────────
export { default as AccessDenied } from './AccessDenied';

// ── New v2.33 components ──────────────────────────────────────
export { default as AccessibleModal }  from './AccessibleModal';
export { default as StatusBadge }      from './StatusBadge';
export { default as SkeletonLoader,
  SkeletonLine, SkeletonCard, SkeletonStat,
  SkeletonTable, SkeletonList, SkeletonDashboard } from './SkeletonLoader';
