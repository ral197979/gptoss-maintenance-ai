import { useEffect, lazy, Suspense } from 'react';
import ErrorBoundary from './components/shared/ErrorBoundary';
import { BrowserRouter, Routes, Route, Navigate, useNavigate } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { useAuthStore } from './context/authStore';
import { ToastProvider } from './components/shared/Toast';
import AppShell from './components/layout/AppShell';
import LoginPage from './pages/Login/LoginPage';
// ── Route-level code splitting ────────────────────────────────
// Each page is loaded on demand, reducing initial bundle size
const Dashboard         = lazy(() => import('./pages/Dashboard/Dashboard'));
const AssetsPage        = lazy(() => import('./pages/Assets/AssetsPage'));
const WorkOrdersPage    = lazy(() => import('./pages/WorkOrders/WorkOrdersPage'));
const InventoryPage     = lazy(() => import('./pages/Inventory/InventoryPage'));
const VendorsPage       = lazy(() => import('./pages/Vendors/VendorsPage'));
const ServiceRequestsPage = lazy(() => import('./pages/ServiceRequests/ServiceRequestsPage'));
const CompliancePage    = lazy(() => import('./pages/Compliance/CompliancePage'));
const AnalyticsPage     = lazy(() => import('./pages/Analytics/AnalyticsPage'));
const ReportsPage       = lazy(() => import('./pages/Reports/ReportsPage'));
const SettingsPage      = lazy(() => import('./pages/Settings/SettingsPage'));
const PMSchedulesPage   = lazy(() => import('./pages/PMSchedules/PMSchedulesPage'));
const IoTPage           = lazy(() => import('./pages/IoT/IoTPage'));
const WarrantiesPage    = lazy(() => import('./pages/Warranties/WarrantiesPage'));
const LeasesPage        = lazy(() => import('./pages/Leases/LeasesPage'));
const CapitalPlanPage   = lazy(() => import('./pages/CapitalPlan/CapitalPlanPage'));
const ProcurementPage   = lazy(() => import('./pages/Procurement/ProcurementPage'));
const KeysPage          = lazy(() => import('./pages/Keys/KeysPage'));
const CalendarPage        = lazy(() => import('./pages/Calendar/CalendarPage'));
const NotificationsPage   = lazy(() => import('./pages/Notifications/NotificationsPage'));
const ForgotPasswordPage  = lazy(() => import('./pages/Login/ForgotPasswordPage'));
const ResetPasswordPage   = lazy(() => import('./pages/Login/ResetPasswordPage'));

// ── Lazy-load fallback ────────────────────────────────────────
const PageLoader = () => (
  <div className="flex items-center justify-center h-full py-20">
    <div className="animate-spin rounded-full h-10 w-10 border-4 border-blue-600 border-t-transparent" />
  </div>
);

import AccessDenied from './components/shared/AccessDenied';
import NotFound from './components/shared/NotFound';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 30_000,
      retry: (failCount, err) => err?.response?.status !== 401 && failCount < 2,
    },
  },
});

// Protected route — checks auth and optional permission
const Protected = ({ children, module }) => {
  const { isAuthenticated, isLoading, can } = useAuthStore();
  if (isLoading) return <div className="flex items-center justify-center h-screen"><div className="animate-spin rounded-full h-10 w-10 border-4 border-blue-600 border-t-transparent"/></div>;
  if (!isAuthenticated) return <Navigate to="/login" replace />;
  if (module && !can(module)) return <AccessDenied module={module} />;
  return children;
};

// Session expiry handler
const SessionExpiryHandler = () => {
  const { logout } = useAuthStore();
  const navigate = useNavigate();
  useEffect(() => {
    const handler = () => { logout(); navigate('/login', { state: { expired: true } }); };
    window.addEventListener('fh:session-expired', handler);
    return () => window.removeEventListener('fh:session-expired', handler);
  }, []);
  return null;
};

export default function App() {
  const { init } = useAuthStore();
  useEffect(() => { init(); }, []);

  return (
    <ErrorBoundary>
    <QueryClientProvider client={queryClient}>
      <ToastProvider>
        <BrowserRouter>
          <SessionExpiryHandler />
          <Suspense fallback={<PageLoader />}>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
            <Route path="/forgot-password" element={<ForgotPasswordPage />} />
            <Route path="/reset-password" element={<ResetPasswordPage />} />
            <Route path="/" element={<Protected><AppShell /></Protected>}>
              <Route index element={<Navigate to="/dashboard" replace />} />
              <Route path="dashboard"  element={<Protected module="dashboard"><Dashboard /></Protected>} />
              <Route path="assets"     element={<Protected module="assets"><AssetsPage /></Protected>} />
              <Route path="workorders" element={<Protected module="workorders"><WorkOrdersPage /></Protected>} />
              <Route path="inventory"  element={<Protected module="inventory"><InventoryPage /></Protected>} />
              <Route path="vendors"    element={<Protected module="vendors"><VendorsPage /></Protected>} />
              <Route path="requests"   element={<Protected module="requests"><ServiceRequestsPage /></Protected>} />
              <Route path="compliance" element={<Protected module="compliance"><CompliancePage /></Protected>} />
              <Route path="analytics"  element={<Protected module="analytics"><AnalyticsPage /></Protected>} />
              {/* LOW-01 FIX: Reports uses its own permission, not analytics */}
              <Route path="reports"    element={<Protected module="reports"><ReportsPage /></Protected>} />
              <Route path="settings"    element={<Protected module="settings"><SettingsPage /></Protected>} />
              <Route path="pmschedules" element={<Protected module="pmschedules"><PMSchedulesPage /></Protected>} />
              <Route path="iot"         element={<Protected module="iot"><IoTPage /></Protected>} />
              <Route path="warranties"  element={<Protected module="warranty"><WarrantiesPage /></Protected>} />
              <Route path="leases"      element={<Protected module="leases"><LeasesPage /></Protected>} />
              <Route path="capital"     element={<Protected module="capitalplan"><CapitalPlanPage /></Protected>} />
              <Route path="procurement" element={<Protected module="procurement"><ProcurementPage /></Protected>} />
              <Route path="keys"        element={<Protected module="keys"><KeysPage /></Protected>} />
              <Route path="calendar"       element={<Protected module="calendar"><CalendarPage /></Protected>} />
              <Route path="notifications" element={<Protected module="notifications"><NotificationsPage /></Protected>} />
            </Route>
            <Route path="*" element={<NotFound />} />
          </Routes>
          </Suspense>
        </BrowserRouter>
      </ToastProvider>
    </QueryClientProvider>
    </ErrorBoundary>
  );
}
