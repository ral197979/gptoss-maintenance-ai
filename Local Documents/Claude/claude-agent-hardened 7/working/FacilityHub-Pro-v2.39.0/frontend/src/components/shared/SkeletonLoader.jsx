/**
 * Skeleton loaders — replace spinners with layout-matching placeholders
 *
 * ACC / UX FIX: Skeleton screens reduce layout shift and create a
 * smoother perceived loading experience compared to spinners.
 *
 * Components:
 *   <SkeletonLine width? />           — single text line
 *   <SkeletonCard rows? />            — card with header + lines
 *   <SkeletonTable rows? cols? />     — table with header + data rows
 *   <SkeletonStat />                  — dashboard KPI stat card
 *   <SkeletonList items? />           — list of rows
 */

const shimmer = 'animate-pulse bg-gray-200 rounded';

// ── Primitives ────────────────────────────────────────────────
export function SkeletonLine({ width = 'w-full', height = 'h-4', className = '' }) {
  return (
    <div
      className={`${shimmer} ${width} ${height} ${className}`}
      role="presentation"
      aria-hidden="true"
    />
  );
}

export function SkeletonBlock({ width = 'w-full', height = 'h-24', className = '' }) {
  return (
    <div
      className={`${shimmer} ${width} ${height} ${className}`}
      role="presentation"
      aria-hidden="true"
    />
  );
}

// ── Compositions ──────────────────────────────────────────────
export function SkeletonCard({ rows = 3, className = '' }) {
  return (
    <div
      className={`bg-white rounded-xl border border-gray-200 p-5 space-y-3 ${className}`}
      role="status"
      aria-label="Loading…"
      aria-busy="true"
    >
      <SkeletonLine width="w-1/3" height="h-5" />
      <SkeletonLine width="w-1/2" height="h-3" className="mt-1" />
      <div className="pt-2 space-y-2">
        {Array.from({ length: rows }).map((_, i) => (
          <SkeletonLine key={i} width={i % 2 === 0 ? 'w-full' : 'w-4/5'} height="h-3" />
        ))}
      </div>
    </div>
  );
}

export function SkeletonStat({ className = '' }) {
  return (
    <div
      className={`bg-white rounded-xl border border-gray-200 p-5 ${className}`}
      role="status"
      aria-label="Loading stat…"
      aria-busy="true"
    >
      <div className="flex items-center gap-3">
        <SkeletonBlock width="w-10" height="h-10" className="rounded-lg flex-shrink-0" />
        <div className="flex-1 space-y-2">
          <SkeletonLine width="w-1/2" height="h-3" />
          <SkeletonLine width="w-1/3" height="h-6" />
        </div>
      </div>
    </div>
  );
}

export function SkeletonTable({ rows = 5, cols = 5, className = '' }) {
  return (
    <div
      className={`bg-white rounded-xl border border-gray-200 overflow-hidden ${className}`}
      role="status"
      aria-label="Loading table…"
      aria-busy="true"
    >
      {/* Header */}
      <div className="px-4 py-3 border-b border-gray-100 flex gap-4">
        {Array.from({ length: cols }).map((_, i) => (
          <SkeletonLine key={i} width="flex-1" height="h-3" />
        ))}
      </div>
      {/* Rows */}
      {Array.from({ length: rows }).map((_, r) => (
        <div key={r} className="px-4 py-3.5 border-b border-gray-50 flex gap-4 items-center">
          {Array.from({ length: cols }).map((_, c) => (
            <SkeletonLine
              key={c}
              width={c === 0 ? 'w-8' : 'flex-1'}
              height={c === 0 ? 'h-8' : 'h-3'}
              className={c === 0 ? 'rounded-full flex-shrink-0' : ''}
            />
          ))}
        </div>
      ))}
    </div>
  );
}

export function SkeletonList({ items = 5, className = '' }) {
  return (
    <div
      className={`space-y-2 ${className}`}
      role="status"
      aria-label="Loading list…"
      aria-busy="true"
    >
      {Array.from({ length: items }).map((_, i) => (
        <div key={i} className="flex items-center gap-3 p-3 bg-white rounded-lg border border-gray-100">
          <SkeletonBlock width="w-9" height="h-9" className="rounded-lg flex-shrink-0" />
          <div className="flex-1 space-y-1.5">
            <SkeletonLine width={i % 3 === 0 ? 'w-1/3' : 'w-1/2'} height="h-3.5" />
            <SkeletonLine width="w-2/3" height="h-2.5" />
          </div>
          <SkeletonLine width="w-16" height="h-5" className="rounded-full flex-shrink-0" />
        </div>
      ))}
    </div>
  );
}

// ── Dashboard grid skeleton ───────────────────────────────────
export function SkeletonDashboard() {
  return (
    <div aria-label="Loading dashboard…" aria-busy="true" role="status">
      {/* Stat row */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
        {Array.from({ length: 4 }).map((_, i) => (
          <SkeletonStat key={i} />
        ))}
      </div>
      {/* Charts row */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-6">
        <SkeletonBlock width="w-full" height="h-64" className="rounded-xl" />
        <SkeletonBlock width="w-full" height="h-64" className="rounded-xl" />
      </div>
      {/* Table */}
      <SkeletonTable rows={6} cols={5} />
    </div>
  );
}

export default {
  Line: SkeletonLine,
  Block: SkeletonBlock,
  Card: SkeletonCard,
  Stat: SkeletonStat,
  Table: SkeletonTable,
  List: SkeletonList,
  Dashboard: SkeletonDashboard,
};
