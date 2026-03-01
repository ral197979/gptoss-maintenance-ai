/**
 * Main App Component
 * Version: 4.0.0 - with Analytics & Monitoring
 * 
 * Complete marketplace frontend with routing, state management, and analytics
 */

import React, { useEffect, useState, Suspense } from 'react';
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

// Layout
import Navbar from './components/layout/Navbar';
import Footer from './components/layout/Footer';
import PrivateRoute from './components/common/PrivateRoute';
import AdminRoute from './components/common/AdminRoute';
import OfflineIndicator from './components/common/OfflineIndicator';

// Pages - Lazy loaded for code splitting
const HomePage = React.lazy(() => import('./pages/HomePage'));
const LoginPage = React.lazy(() => import('./pages/LoginPage'));
const RegisterPage = React.lazy(() => import('./pages/RegisterPage'));
const ForgotPasswordPage = React.lazy(() => import('./pages/ForgotPasswordPage'));
const ResetPasswordPage = React.lazy(() => import('./pages/ResetPasswordPage'));
const VerifyEmailPage = React.lazy(() => import('./pages/VerifyEmailPage'));
const NotFoundPage = React.lazy(() => import('./pages/NotFoundPage'));
const ListingsPage = React.lazy(() => import('./pages/ListingsPage'));
const ListingDetailPage = React.lazy(() => import('./pages/ListingDetailPage'));
const CreateListingPage = React.lazy(() => import('./pages/CreateListingPage'));
const EditListingPage = React.lazy(() => import('./pages/EditListingPage'));
const DashboardPage = React.lazy(() => import('./pages/DashboardPage'));
const ProfilePage = React.lazy(() => import('./pages/ProfilePage'));
const ProfileEditPage = React.lazy(() => import('./pages/ProfileEditPage'));
const SettingsPage = React.lazy(() => import('./pages/SettingsPage'));
const NotificationsPage = React.lazy(() => import('./pages/NotificationsPage'));
const MessagesPage = React.lazy(() => import('./pages/MessagesPage'));
const ConversationDetailPage = React.lazy(() => import('./pages/ConversationDetailPage'));
const TransactionsPage = React.lazy(() => import('./pages/TransactionsPage'));
const TransactionDetailPage = React.lazy(() => import('./pages/TransactionDetailPage'));
const AdminDashboardPage = React.lazy(() => import('./pages/admin/AdminDashboardPage'));
const AdminUsersPage = React.lazy(() => import('./pages/admin/AdminUsersPage'));
const AdminListingsPage = React.lazy(() => import('./pages/admin/AdminListingsPage'));
const AdminTransactionsPage = React.lazy(() => import('./pages/admin/AdminTransactionsPage'));
const AdminDisputesPage = React.lazy(() => import('./pages/admin/AdminDisputesPage'));
const AdminAnalyticsPage = React.lazy(() => import('./pages/admin/AdminAnalyticsPage'));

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
                
                <div className="min-h-screen flex flex-col bg-gray-50 dark:bg-gray-900">
                  <Navbar marketplaceInfo={marketplaceInfo} />
                  <OfflineIndicator />
                  
                  <main className="flex-grow">
                    <Suspense fallback={<div className="p-6">Loading…</div>}><Routes>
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
                    </Routes></Suspense>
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