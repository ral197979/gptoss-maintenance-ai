import React, { useEffect, useState, Suspense, lazy } from 'react';
import { HashRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import { ToastContainer } from 'react-toastify';
import 'react-toastify/dist/ReactToastify.css';
import './styles/globals.css';

// Contexts
import { AuthProvider } from './contexts/AuthContext';
import { WebSocketProvider } from './contexts/WebSocketContext';
import { AnalyticsProvider } from './contexts/AnalyticsContext';
import { ThemeProvider } from './contexts/ThemeContext';
import { NetworkStatusProvider } from './contexts/NetworkStatusContext';

// Monitoring & Support
import PerformanceMonitor from './components/monitoring/PerformanceMonitor';
import ChatWidget from './components/chat/ChatWidget';

// API Services
import { marketplaceAPI } from './services/api';

// Layout (eagerly loaded - always visible)
import Navbar from './components/layout/Navbar';
import Footer from './components/layout/Footer';
import PrivateRoute from './components/common/PrivateRoute';
import AdminRoute from './components/common/AdminRoute';
import OfflineIndicator from './components/common/OfflineIndicator';

// Pages - eagerly load the landing page
import HomePage from './pages/HomePage';

// Pages - lazy loaded for code splitting
const LoginPage = lazy(() => import('./pages/LoginPage'));
const RegisterPage = lazy(() => import('./pages/RegisterPage'));
const ForgotPasswordPage = lazy(() => import('./pages/ForgotPasswordPage'));
const ResetPasswordPage = lazy(() => import('./pages/ResetPasswordPage'));
const VerifyEmailPage = lazy(() => import('./pages/VerifyEmailPage'));
const NotFoundPage = lazy(() => import('./pages/NotFoundPage'));
const ListingsPage = lazy(() => import('./pages/ListingsPage'));
const ListingDetailPage = lazy(() => import('./pages/ListingDetailPage'));
const CreateListingPage = lazy(() => import('./pages/CreateListingPage'));
const EditListingPage = lazy(() => import('./pages/EditListingPage'));
const DashboardPage = lazy(() => import('./pages/DashboardPage'));
const ProfilePage = lazy(() => import('./pages/ProfilePage'));
const ProfileEditPage = lazy(() => import('./pages/ProfileEditPage'));
const SettingsPage = lazy(() => import('./pages/SettingsPage'));
const NotificationsPage = lazy(() => import('./pages/NotificationsPage'));
const MessagesPage = lazy(() => import('./pages/MessagesPage'));
const ConversationDetailPage = lazy(() => import('./pages/ConversationDetailPage'));
const TransactionsPage = lazy(() => import('./pages/TransactionsPage'));
const TransactionDetailPage = lazy(() => import('./pages/TransactionDetailPage'));
const AdminDashboardPage = lazy(() => import('./pages/admin/AdminDashboardPage'));
const AdminUsersPage = lazy(() => import('./pages/admin/AdminUsersPage'));
const AdminListingsPage = lazy(() => import('./pages/admin/AdminListingsPage'));
const AdminTransactionsPage = lazy(() => import('./pages/admin/AdminTransactionsPage'));
const AdminDisputesPage = lazy(() => import('./pages/admin/AdminDisputesPage'));
const AdminAnalyticsPage = lazy(() => import('./pages/admin/AdminAnalyticsPage'));

function App() {
  const [marketplaceInfo, setMarketplaceInfo] = useState(null);

  useEffect(() => {
    // Load marketplace configuration using proper API service
    // This fixes the mobile API bug - now uses configured base URL
    marketplaceAPI.getInfo()
      .then(res => {
        setMarketplaceInfo(res.data);
        document.title = res.data.marketplace_name || 'CoachConnect';
      })
      .catch(err => {
        // Set fallback values if marketplace info unavailable
        setMarketplaceInfo({
          marketplace_name: 'CoachConnect',
          marketplace_description: 'Global Coaching Marketplace'
        });
        document.title = 'CoachConnect';
      });
  }, []);

  return (
    <Router>
      <ThemeProvider>
        <AuthProvider>
          <NetworkStatusProvider>
            <AnalyticsProvider>
              <WebSocketProvider>
                <PerformanceMonitor />
                
                <div className="min-h-screen flex flex-col bg-gray-50">
                  <Navbar marketplaceInfo={marketplaceInfo} />
                  <OfflineIndicator />
                  
                  <main className="flex-grow">
                    <Suspense fallback={<div className="flex items-center justify-center p-12 text-gray-500">Loading...</div>}>
                    <Routes>
                      {/* Public Routes */}
                      <Route path="/" element={<HomePage />} />
                      <Route path="/login" element={<LoginPage />} />
                      <Route path="/register" element={<RegisterPage />} />
                      <Route path="/forgot-password" element={<ForgotPasswordPage />} />
                      <Route path="/reset-password/:token" element={<ResetPasswordPage />} />
                      <Route path="/verify-email/:token" element={<VerifyEmailPage />} />
                      
                      {/* Listings */}
                      <Route path="/listings" element={<ListingsPage />} />
                      <Route path="/listings/:id" element={<ListingDetailPage />} />
                      
                      {/* Protected Routes */}
                      <Route path="/dashboard" element={<PrivateRoute><DashboardPage /></PrivateRoute>} />
                      <Route path="/profile" element={<PrivateRoute><ProfilePage /></PrivateRoute>} />
                      <Route path="/profile/edit" element={<PrivateRoute><ProfileEditPage /></PrivateRoute>} />
                      <Route path="/profile/:userId" element={<ProfilePage />} />
                      <Route path="/settings" element={<PrivateRoute><SettingsPage /></PrivateRoute>} />
                      <Route path="/messages" element={<PrivateRoute><MessagesPage /></PrivateRoute>} />
                      <Route path="/messages/:conversationId" element={<PrivateRoute><ConversationDetailPage /></PrivateRoute>} />
                      <Route path="/notifications" element={<PrivateRoute><NotificationsPage /></PrivateRoute>} />
                      
                      {/* Transactions */}
                      <Route path="/transactions" element={<PrivateRoute><TransactionsPage /></PrivateRoute>} />
                      <Route path="/transactions/:id" element={<PrivateRoute><TransactionDetailPage /></PrivateRoute>} />
                      
                      {/* Listing Management */}
                      <Route path="/listings/create" element={<PrivateRoute><CreateListingPage /></PrivateRoute>} />
                      <Route path="/listings/:id/edit" element={<PrivateRoute><EditListingPage /></PrivateRoute>} />
                      
                      {/* Admin Routes */}
                      <Route path="/admin" element={<AdminRoute><AdminDashboardPage /></AdminRoute>} />
                      <Route path="/admin/users" element={<AdminRoute><AdminUsersPage /></AdminRoute>} />
                      <Route path="/admin/listings" element={<AdminRoute><AdminListingsPage /></AdminRoute>} />
                      <Route path="/admin/transactions" element={<AdminRoute><AdminTransactionsPage /></AdminRoute>} />
                      <Route path="/admin/disputes" element={<AdminRoute><AdminDisputesPage /></AdminRoute>} />
                      <Route path="/admin/analytics" element={<AdminRoute><AdminAnalyticsPage /></AdminRoute>} />
                      
                      {/* 404 */}
                      <Route path="/404" element={<NotFoundPage />} />
                      <Route path="*" element={<Navigate to="/404" replace />} />
                    </Routes>
                    </Suspense>
                  </main>
                  
                  <Footer marketplaceInfo={marketplaceInfo} />
                </div>
                
                {/* Live Chat Widget */}
                <ChatWidget />
                
                <ToastContainer
                  position="top-right"
                  autoClose={3000}
                  hideProgressBar={false}
                  newestOnTop
                  closeOnClick
                  rtl={false}
                  pauseOnFocusLoss
                  draggable
                  pauseOnHover
                  theme="light"
                />
              </WebSocketProvider>
            </AnalyticsProvider>
          </NetworkStatusProvider>
        </AuthProvider>
      </ThemeProvider>
    </Router>
  );
}

export default App;