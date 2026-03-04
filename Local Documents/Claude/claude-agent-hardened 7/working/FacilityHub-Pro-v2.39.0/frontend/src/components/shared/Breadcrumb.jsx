/**
 * Breadcrumb — WCAG 2.1 AA compliant navigation breadcrumb.
 * Auto-builds trail from current pathname using the NAV map.
 * Renders as <nav aria-label="Breadcrumb"> with structured <ol>.
 */
import { useLocation, Link } from 'react-router-dom';
import { ChevronRight, Home } from 'lucide-react';

// Route → label map derived from AppShell NAV
const ROUTE_LABELS = {
  '/dashboard':    'Dashboard',
  '/assets':       'Assets',
  '/workorders':   'Work Orders',
  '/pmschedules':  'PM Schedules',
  '/requests':     'Service Requests',
  '/inventory':    'Inventory',
  '/vendors':      'Vendors',
  '/procurement':  'Procurement',
  '/keys':         'Keys',
  '/compliance':   'Compliance',
  '/warranties':   'Warranties',
  '/leases':       'Leases',
  '/calendar':     'Calendar',
  '/capital':      'Capital Plan',
  '/iot':          'IoT Monitoring',
  '/analytics':    'Analytics',
  '/reports':      'Reports',
  '/notifications':'Notifications',
  '/settings':     'Settings',
};

export default function Breadcrumb() {
  const { pathname } = useLocation();

  // Build trail — split pathname, map each segment to a cumulative path
  const segments = pathname.split('/').filter(Boolean);
  if (segments.length === 0) return null;

  const trail = segments.reduce((acc, seg, idx) => {
    const path  = '/' + segments.slice(0, idx + 1).join('/');
    const label = ROUTE_LABELS[path] || seg.replace(/-/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
    acc.push({ path, label });
    return acc;
  }, []);

  // Single-segment trails only show the page title — no breadcrumb needed
  if (trail.length < 2) return null;

  return (
    <nav aria-label="Breadcrumb" className="flex items-center text-xs text-gray-500 dark:text-slate-400">
      <ol className="flex items-center gap-1 list-none p-0 m-0">
        <li>
          <Link
            to="/dashboard"
            className="flex items-center hover:text-blue-600 dark:hover:text-blue-400 transition-colors"
            aria-label="Home — Dashboard"
          >
            <Home className="w-3 h-3" aria-hidden="true" />
          </Link>
        </li>
        {trail.map((crumb, idx) => {
          const isLast = idx === trail.length - 1;
          return (
            <li key={crumb.path} className="flex items-center gap-1">
              <ChevronRight className="w-3 h-3 flex-shrink-0 text-gray-300 dark:text-slate-600" aria-hidden="true" />
              {isLast ? (
                <span
                  aria-current="page"
                  className="font-medium text-gray-700 dark:text-slate-300 truncate max-w-[160px]"
                >
                  {crumb.label}
                </span>
              ) : (
                <Link
                  to={crumb.path}
                  className="hover:text-blue-600 dark:hover:text-blue-400 transition-colors truncate max-w-[120px]"
                >
                  {crumb.label}
                </Link>
              )}
            </li>
          );
        })}
      </ol>
    </nav>
  );
}
