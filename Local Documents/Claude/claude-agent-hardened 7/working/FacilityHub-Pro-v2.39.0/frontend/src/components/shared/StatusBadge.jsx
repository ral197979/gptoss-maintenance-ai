/**
 * StatusBadge — WCAG 2.1 AA compliant status indicator
 *
 * Replaces colour-only indicators with colour + text + optional icon.
 * Screen readers read the text label; sighted users see colour + text.
 *
 * ACC FIX: Never conveys status through colour alone.
 *
 * Usage:
 *   <StatusBadge status="open" />
 *   <StatusBadge status="completed" size="sm" />
 *   <StatusBadge status="emergency" variant="priority" />
 */
import { CheckCircle, Clock, AlertTriangle, XCircle, Circle, Pause, Wrench } from 'lucide-react';

// ── Work Order / Generic Status ───────────────────────────────
const STATUS_MAP = {
  // Work order statuses
  open:        { label: 'Open',        color: 'bg-blue-100 text-blue-800',       icon: Circle       },
  in_progress: { label: 'In Progress', color: 'bg-amber-100 text-amber-800',     icon: Wrench       },
  on_hold:     { label: 'On Hold',     color: 'bg-gray-100 text-gray-700',       icon: Pause        },
  completed:   { label: 'Completed',   color: 'bg-emerald-100 text-emerald-800', icon: CheckCircle  },
  closed:      { label: 'Closed',      color: 'bg-gray-100 text-gray-600',       icon: CheckCircle  },
  cancelled:   { label: 'Cancelled',   color: 'bg-red-100 text-red-700',         icon: XCircle      },

  // Asset statuses
  operational:  { label: 'Operational',  color: 'bg-emerald-100 text-emerald-800', icon: CheckCircle },
  maintenance:  { label: 'Maintenance',  color: 'bg-amber-100 text-amber-800',     icon: Wrench      },
  out_of_service:{ label: 'Out of Service',color: 'bg-red-100 text-red-700',       icon: XCircle     },
  decommissioned:{ label: 'Decommissioned',color:'bg-gray-100 text-gray-600',      icon: XCircle     },

  // Compliance
  compliant:    { label: 'Compliant',   color: 'bg-emerald-100 text-emerald-800', icon: CheckCircle },
  non_compliant:{ label: 'Non-Compliant',color:'bg-red-100 text-red-700',          icon: XCircle     },
  due_soon:     { label: 'Due Soon',    color: 'bg-amber-100 text-amber-800',     icon: Clock       },
  overdue:      { label: 'Overdue',     color: 'bg-red-100 text-red-800 font-semibold', icon: AlertTriangle },

  // Generic
  active:       { label: 'Active',      color: 'bg-emerald-100 text-emerald-800', icon: CheckCircle },
  inactive:     { label: 'Inactive',    color: 'bg-gray-100 text-gray-600',       icon: Circle      },
  pending:      { label: 'Pending',     color: 'bg-yellow-100 text-yellow-800',   icon: Clock       },
  approved:     { label: 'Approved',    color: 'bg-emerald-100 text-emerald-800', icon: CheckCircle },
  rejected:     { label: 'Rejected',    color: 'bg-red-100 text-red-700',         icon: XCircle     },
};

// ── Priority Map ──────────────────────────────────────────────
const PRIORITY_MAP = {
  low:       { label: 'Low',       color: 'bg-gray-100 text-gray-600'       },
  medium:    { label: 'Medium',    color: 'bg-blue-100 text-blue-700'       },
  high:      { label: 'High',      color: 'bg-amber-100 text-amber-800'     },
  critical:  { label: 'Critical',  color: 'bg-orange-100 text-orange-800'   },
  emergency: { label: 'Emergency', color: 'bg-red-100 text-red-800 font-semibold' },
};

const SIZES = {
  xs: 'text-xs px-1.5 py-0.5 gap-1',
  sm: 'text-xs px-2 py-0.5 gap-1',
  md: 'text-sm px-2.5 py-1 gap-1.5',
};
const ICON_SIZES = { xs: 'w-3 h-3', sm: 'w-3 h-3', md: 'w-3.5 h-3.5' };

export default function StatusBadge({
  status,
  variant = 'status',   // 'status' | 'priority'
  size    = 'sm',
  showIcon = true,
  className = '',
}) {
  const map  = variant === 'priority' ? PRIORITY_MAP : STATUS_MAP;
  const key  = (status || '').toLowerCase().replace(/ /g, '_').replace(/-/g, '_');
  const meta = map[key] || {
    label: status || '—',
    color: 'bg-gray-100 text-gray-600',
    icon:  Circle,
  };

  const Icon = meta.icon;

  return (
    <span
      className={`inline-flex items-center rounded-full font-medium ${meta.color} ${SIZES[size] || SIZES.sm} ${className}`}
      role="status"
      aria-label={`${variant === 'priority' ? 'Priority' : 'Status'}: ${meta.label}`}
    >
      {showIcon && Icon && (
        <Icon className={`flex-shrink-0 ${ICON_SIZES[size] || ICON_SIZES.sm}`} aria-hidden="true" />
      )}
      {meta.label}
    </span>
  );
}
