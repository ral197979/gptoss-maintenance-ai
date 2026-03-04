/**
 * FacilityHub Pro — Primitive Component Library
 * Single source of truth for all interactive UI primitives.
 * All components reference design tokens via CSS custom properties
 * surfaced through tailwind.config.js — no hardcoded palette values.
 *
 * Components: Button, Input, Select, Textarea, Card, Table, EmptyState
 */

import { forwardRef } from 'react';
import { Loader2 } from 'lucide-react';

// ─── Button ───────────────────────────────────────────────────────────────────

const BUTTON_VARIANTS = {
  primary:   'bg-blue-600 hover:bg-blue-700 text-white border-transparent shadow-sm focus-visible:ring-blue-500',
  secondary: 'bg-white hover:bg-gray-50 dark:bg-slate-800 dark:hover:bg-slate-700 text-gray-700 dark:text-slate-200 border-gray-300 dark:border-slate-600 shadow-sm focus-visible:ring-blue-500',
  danger:    'bg-red-600 hover:bg-red-700 text-white border-transparent shadow-sm focus-visible:ring-red-500',
  ghost:     'bg-transparent hover:bg-gray-100 dark:hover:bg-slate-800 text-gray-600 dark:text-slate-400 border-transparent focus-visible:ring-blue-500',
  link:      'bg-transparent text-blue-600 dark:text-blue-400 hover:underline border-transparent p-0 h-auto focus-visible:ring-blue-500',
};

const BUTTON_SIZES = {
  xs: 'h-7  px-2.5 text-xs  gap-1.5',
  sm: 'h-8  px-3   text-sm  gap-1.5',
  md: 'h-9  px-4   text-sm  gap-2',
  lg: 'h-10 px-5   text-base gap-2',
};

export const Button = forwardRef(function Button({
  variant = 'primary',
  size = 'md',
  loading = false,
  disabled = false,
  leftIcon: LeftIcon,
  rightIcon: RightIcon,
  children,
  className = '',
  ...props
}, ref) {
  const isDisabled = disabled || loading;
  return (
    <button
      ref={ref}
      disabled={isDisabled}
      aria-busy={loading || undefined}
      className={[
        'inline-flex items-center justify-center font-medium border rounded-md transition-colors',
        'focus:outline-none focus-visible:ring-2 focus-visible:ring-offset-2',
        'disabled:opacity-50 disabled:cursor-not-allowed',
        BUTTON_VARIANTS[variant],
        BUTTON_SIZES[size],
        className,
      ].join(' ')}
      {...props}
    >
      {loading ? (
        <Loader2 className="w-4 h-4 animate-spin flex-shrink-0" aria-hidden="true" />
      ) : LeftIcon ? (
        <LeftIcon className="w-4 h-4 flex-shrink-0" aria-hidden="true" />
      ) : null}
      {children}
      {!loading && RightIcon && (
        <RightIcon className="w-4 h-4 flex-shrink-0" aria-hidden="true" />
      )}
    </button>
  );
});

// ─── Input ────────────────────────────────────────────────────────────────────

export const Input = forwardRef(function Input({
  label,
  id,
  error,
  hint,
  leftAddon,
  rightAddon,
  required,
  className = '',
  wrapperClassName = '',
  ...props
}, ref) {
  const inputId   = id || label?.toLowerCase().replace(/\s+/g, '-');
  const errorId   = error  ? `${inputId}-error`  : undefined;
  const hintId    = hint   ? `${inputId}-hint`   : undefined;
  const describedBy = [errorId, hintId].filter(Boolean).join(' ') || undefined;

  return (
    <div className={`flex flex-col gap-1 ${wrapperClassName}`}>
      {label && (
        <label
          htmlFor={inputId}
          className="text-sm font-medium text-gray-700 dark:text-slate-300"
        >
          {label}
          {required && <span className="text-red-500 ml-0.5" aria-hidden="true">*</span>}
          {required && <span className="sr-only"> (required)</span>}
        </label>
      )}
      <div className="relative flex items-center">
        {leftAddon && (
          <span className="absolute left-3 text-gray-400 dark:text-slate-500 pointer-events-none">
            {leftAddon}
          </span>
        )}
        <input
          ref={ref}
          id={inputId}
          required={required}
          aria-required={required}
          aria-invalid={error ? 'true' : undefined}
          aria-describedby={describedBy}
          className={[
            'w-full rounded-md border bg-white dark:bg-slate-800 text-gray-900 dark:text-white',
            'text-sm px-3 py-2 transition-colors placeholder-gray-400 dark:placeholder-slate-500',
            'focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500',
            error
              ? 'border-red-400 dark:border-red-500 focus:ring-red-500 focus:border-red-500'
              : 'border-gray-300 dark:border-slate-600',
            leftAddon  ? 'pl-9'  : '',
            rightAddon ? 'pr-9'  : '',
            className,
          ].join(' ')}
          {...props}
        />
        {rightAddon && (
          <span className="absolute right-3 text-gray-400 dark:text-slate-500">
            {rightAddon}
          </span>
        )}
      </div>
      {hint && !error && (
        <p id={hintId} className="text-xs text-gray-500 dark:text-slate-400">{hint}</p>
      )}
      {error && (
        <p id={errorId} role="alert" className="text-xs text-red-600 dark:text-red-400 flex items-center gap-1">
          {error}
        </p>
      )}
    </div>
  );
});

// ─── Select ───────────────────────────────────────────────────────────────────

export const Select = forwardRef(function Select({
  label,
  id,
  error,
  hint,
  required,
  options = [],       // [{ value, label }] or optgroups [{ group, items: [{value,label}] }]
  placeholder,
  className = '',
  wrapperClassName = '',
  ...props
}, ref) {
  const selectId  = id || label?.toLowerCase().replace(/\s+/g, '-');
  const errorId   = error ? `${selectId}-error` : undefined;
  const hintId    = hint  ? `${selectId}-hint`  : undefined;
  const describedBy = [errorId, hintId].filter(Boolean).join(' ') || undefined;

  const renderOptions = (opts) =>
    opts.map(opt =>
      opt.group ? (
        <optgroup key={opt.group} label={opt.group}>
          {opt.items.map(o => <option key={o.value} value={o.value}>{o.label}</option>)}
        </optgroup>
      ) : (
        <option key={opt.value} value={opt.value}>{opt.label}</option>
      )
    );

  return (
    <div className={`flex flex-col gap-1 ${wrapperClassName}`}>
      {label && (
        <label htmlFor={selectId} className="text-sm font-medium text-gray-700 dark:text-slate-300">
          {label}
          {required && <span className="text-red-500 ml-0.5" aria-hidden="true">*</span>}
          {required && <span className="sr-only"> (required)</span>}
        </label>
      )}
      <select
        ref={ref}
        id={selectId}
        required={required}
        aria-required={required}
        aria-invalid={error ? 'true' : undefined}
        aria-describedby={describedBy}
        className={[
          'w-full rounded-md border bg-white dark:bg-slate-800 text-gray-900 dark:text-white',
          'text-sm px-3 py-2 transition-colors appearance-none',
          'focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500',
          error
            ? 'border-red-400 dark:border-red-500'
            : 'border-gray-300 dark:border-slate-600',
          className,
        ].join(' ')}
        {...props}
      >
        {placeholder && <option value="">{placeholder}</option>}
        {renderOptions(options)}
      </select>
      {hint && !error && (
        <p id={hintId} className="text-xs text-gray-500 dark:text-slate-400">{hint}</p>
      )}
      {error && (
        <p id={errorId} role="alert" className="text-xs text-red-600 dark:text-red-400">{error}</p>
      )}
    </div>
  );
});

// ─── Textarea ─────────────────────────────────────────────────────────────────

export const Textarea = forwardRef(function Textarea({
  label,
  id,
  error,
  hint,
  required,
  rows = 4,
  className = '',
  wrapperClassName = '',
  ...props
}, ref) {
  const areaId    = id || label?.toLowerCase().replace(/\s+/g, '-');
  const errorId   = error ? `${areaId}-error` : undefined;
  const hintId    = hint  ? `${areaId}-hint`  : undefined;
  const describedBy = [errorId, hintId].filter(Boolean).join(' ') || undefined;

  return (
    <div className={`flex flex-col gap-1 ${wrapperClassName}`}>
      {label && (
        <label htmlFor={areaId} className="text-sm font-medium text-gray-700 dark:text-slate-300">
          {label}
          {required && <span className="text-red-500 ml-0.5" aria-hidden="true">*</span>}
        </label>
      )}
      <textarea
        ref={ref}
        id={areaId}
        rows={rows}
        required={required}
        aria-required={required}
        aria-invalid={error ? 'true' : undefined}
        aria-describedby={describedBy}
        className={[
          'w-full rounded-md border bg-white dark:bg-slate-800 text-gray-900 dark:text-white',
          'text-sm px-3 py-2 transition-colors resize-y placeholder-gray-400',
          'focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-blue-500',
          error
            ? 'border-red-400 dark:border-red-500'
            : 'border-gray-300 dark:border-slate-600',
          className,
        ].join(' ')}
        {...props}
      />
      {hint && !error && (
        <p id={hintId} className="text-xs text-gray-500 dark:text-slate-400">{hint}</p>
      )}
      {error && (
        <p id={errorId} role="alert" className="text-xs text-red-600 dark:text-red-400">{error}</p>
      )}
    </div>
  );
});

// ─── Card ─────────────────────────────────────────────────────────────────────

export function Card({ title, description, actions, children, className = '', padding = true, noBorder = false }) {
  return (
    <div className={[
      'bg-white dark:bg-slate-800 rounded-xl',
      noBorder ? '' : 'border border-gray-200 dark:border-slate-700',
      'shadow-sm',
      className,
    ].join(' ')}>
      {(title || actions) && (
        <div className="flex items-center justify-between px-5 py-4 border-b border-gray-100 dark:border-slate-700">
          <div>
            {title && <h3 className="text-sm font-semibold text-gray-900 dark:text-white">{title}</h3>}
            {description && <p className="text-xs text-gray-500 dark:text-slate-400 mt-0.5">{description}</p>}
          </div>
          {actions && <div className="flex items-center gap-2">{actions}</div>}
        </div>
      )}
      <div className={padding ? 'p-5' : ''}>{children}</div>
    </div>
  );
}

// ─── Table ────────────────────────────────────────────────────────────────────

/**
 * Table — consistent data table across all modules.
 *
 * columns: [{ key, header, render?, align?, width? }]
 * rows: array of data objects
 * onRowClick?: called with the row object
 * selectable: show checkboxes
 * selectedIds: Set of selected IDs
 * onSelectRow: (id, checked) => void
 * onSelectAll: (checked) => void
 */
export function Table({
  columns = [],
  rows = [],
  keyField = 'id',
  loading = false,
  onRowClick,
  selectable = false,
  selectedIds,
  onSelectRow,
  onSelectAll,
  emptyState,
  className = '',
  stickyHeader = false,
}) {
  const allSelected = rows.length > 0 && rows.every(r => selectedIds?.has(r[keyField]));
  const someSelected = rows.some(r => selectedIds?.has(r[keyField]));

  return (
    <div className={`overflow-x-auto rounded-lg border border-gray-200 dark:border-slate-700 ${className}`}>
      <table
        className="min-w-full text-sm"
        role="grid"
        aria-rowcount={rows.length}
      >
        <thead className={`bg-gray-50 dark:bg-slate-900 text-gray-600 dark:text-slate-400 text-xs uppercase tracking-wide ${stickyHeader ? 'sticky top-0 z-10' : ''}`}>
          <tr>
            {selectable && (
              <th scope="col" className="w-10 px-3 py-3">
                <input
                  type="checkbox"
                  checked={allSelected}
                  ref={el => { if (el) el.indeterminate = someSelected && !allSelected; }}
                  onChange={e => onSelectAll?.(e.target.checked)}
                  aria-label="Select all rows"
                  className="rounded border-gray-300 dark:border-slate-600 text-blue-600 focus:ring-blue-500"
                />
              </th>
            )}
            {columns.map(col => (
              <th
                key={col.key}
                scope="col"
                style={col.width ? { width: col.width } : {}}
                className={`px-4 py-3 font-semibold text-left ${col.align === 'right' ? 'text-right' : col.align === 'center' ? 'text-center' : ''}`}
              >
                {col.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-gray-100 dark:divide-slate-700 bg-white dark:bg-slate-800">
          {loading ? (
            Array.from({ length: 5 }).map((_, i) => (
              <tr key={i} aria-hidden="true">
                {selectable && <td className="px-3 py-3"><div className="h-4 w-4 bg-gray-200 dark:bg-slate-700 rounded animate-pulse" /></td>}
                {columns.map(col => (
                  <td key={col.key} className="px-4 py-3">
                    <div className="h-4 bg-gray-200 dark:bg-slate-700 rounded animate-pulse" style={{ width: `${60 + Math.random() * 30}%` }} />
                  </td>
                ))}
              </tr>
            ))
          ) : rows.length === 0 ? (
            <tr>
              <td
                colSpan={columns.length + (selectable ? 1 : 0)}
                className="px-4 py-16 text-center"
              >
                {emptyState || <DefaultTableEmpty />}
              </td>
            </tr>
          ) : (
            rows.map((row, rowIdx) => {
              const rowId  = row[keyField];
              const isSelected = selectedIds?.has(rowId);
              return (
                <tr
                  key={rowId ?? rowIdx}
                  aria-selected={selectable ? isSelected : undefined}
                  onClick={onRowClick ? () => onRowClick(row) : undefined}
                  className={[
                    onRowClick ? 'cursor-pointer' : '',
                    isSelected ? 'bg-blue-50 dark:bg-blue-900/10' : 'hover:bg-gray-50 dark:hover:bg-slate-700/50',
                    'transition-colors',
                  ].join(' ')}
                >
                  {selectable && (
                    <td className="px-3 py-3" onClick={e => e.stopPropagation()}>
                      <input
                        type="checkbox"
                        checked={!!isSelected}
                        onChange={e => onSelectRow?.(rowId, e.target.checked)}
                        aria-label={`Select row ${rowIdx + 1}`}
                        className="rounded border-gray-300 dark:border-slate-600 text-blue-600 focus:ring-blue-500"
                      />
                    </td>
                  )}
                  {columns.map(col => (
                    <td
                      key={col.key}
                      className={`px-4 py-3 text-gray-800 dark:text-slate-200 ${col.align === 'right' ? 'text-right' : col.align === 'center' ? 'text-center' : ''}`}
                    >
                      {col.render ? col.render(row[col.key], row) : (row[col.key] ?? '—')}
                    </td>
                  ))}
                </tr>
              );
            })
          )}
        </tbody>
      </table>
    </div>
  );
}

function DefaultTableEmpty() {
  return (
    <div className="flex flex-col items-center gap-2 text-gray-400 dark:text-slate-500">
      <span className="text-2xl text-gray-300 dark:text-slate-600" aria-hidden="true">--</span>
      <p className="text-sm font-medium">No records found</p>
    </div>
  );
}

// ─── EmptyState ───────────────────────────────────────────────────────────────

/**
 * EmptyState — consistent zero-data state for all list/table pages.
 *
 * Usage:
 *   <EmptyState
 *     icon={Wrench}
 *     title="No work orders yet"
 *     description="Create your first work order to start tracking maintenance."
 *     action={<Button onClick={onNew} leftIcon={Plus}>New Work Order</Button>}
 *   />
 */
export function EmptyState({ icon: Icon, title, description, action, className = '' }) {
  return (
    <div
      className={`flex flex-col items-center justify-center py-20 px-6 text-center ${className}`}
      role="status"
      aria-label={title}
    >
      {Icon && (
        <div className="w-16 h-16 rounded-full bg-gray-100 dark:bg-slate-700 flex items-center justify-center mb-5">
          <Icon className="w-8 h-8 text-gray-400 dark:text-slate-500" aria-hidden="true" />
        </div>
      )}
      <h3 className="text-base font-semibold text-gray-800 dark:text-slate-200 mb-1">{title}</h3>
      {description && (
        <p className="text-sm text-gray-500 dark:text-slate-400 max-w-sm mb-6">{description}</p>
      )}
      {action && <div>{action}</div>}
    </div>
  );
}

// ─── FormRow ──────────────────────────────────────────────────────────────────

/** Two-column form layout helper */
export function FormRow({ children, cols = 2 }) {
  return (
    <div className={`grid gap-4 ${cols === 2 ? 'grid-cols-1 sm:grid-cols-2' : cols === 3 ? 'grid-cols-1 sm:grid-cols-3' : 'grid-cols-1'}`}>
      {children}
    </div>
  );
}

// ─── ConfirmDialog ────────────────────────────────────────────────────────────

import AccessibleModal from './AccessibleModal';

export function ConfirmDialog({ isOpen, onClose, onConfirm, title, message, confirmLabel = 'Confirm', confirmVariant = 'danger', loading = false }) {
  return (
    <AccessibleModal isOpen={isOpen} onClose={onClose} title={title} titleId="confirm-dialog" size="sm">
      <div className="space-y-4">
        <p className="text-sm text-gray-600 dark:text-slate-300">{message}</p>
        <div className="flex justify-end gap-3 pt-2">
          <Button variant="secondary" onClick={onClose} disabled={loading}>Cancel</Button>
          <Button variant={confirmVariant} onClick={onConfirm} loading={loading}>{confirmLabel}</Button>
        </div>
      </div>
    </AccessibleModal>
  );
}

// ─── SectionCard ──────────────────────────────────────────────────────────────

/**
 * Shared section card used across Dashboard, Analytics, Settings, and other
 * pages. Replaces 4 locally-duplicated definitions with a single primitive.
 *
 * Props:
 *   title      — card heading (required)
 *   subtitle   — secondary description beneath the heading
 *   action     — label for a right-aligned action button/link
 *   onAction   — click handler for action (function)
 *   className  — extra classes applied to the outer wrapper
 *   children   — card body content
 */
export function SectionCard({ title, subtitle, children, action, onAction, className = '' }) {
  return (
    <div className={`bg-white dark:bg-slate-800 rounded-xl border border-gray-200 dark:border-slate-700 ${className}`}>
      <div className="px-5 py-4 border-b border-gray-100 dark:border-slate-700 flex items-center justify-between">
        <div>
          <h3 className="text-sm font-bold text-gray-800 dark:text-white">{title}</h3>
          {subtitle && <p className="text-xs text-gray-400 dark:text-slate-500 mt-0.5">{subtitle}</p>}
        </div>
        {action && (
          <button
            onClick={onAction}
            className="text-xs text-blue-600 dark:text-blue-400 hover:underline font-medium focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 rounded"
          >
            {action}
          </button>
        )}
      </div>
      <div className="p-5">{children}</div>
    </div>
  );
}
