/**
 * API Service Layer
 * Version: 3.0.0
 * 
 * Centralized API communication for the marketplace frontend
 */

import axios from 'axios';

const API_BASE = process.env.REACT_APP_API_URL || 'http://localhost:5000/api/v1';

// Create axios instance with default config
const api = axios.create({
  baseURL: API_BASE,
  headers: {
    'Content-Type': 'application/json',
  },
});

// Request interceptor to add auth token
api.interceptors.request.use(
  (config) => {
    const token = localStorage.getItem('access_token');
    if (token) {
      config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
  },
  (error) => Promise.reject(error)
);

// Response interceptor to handle token refresh
api.interceptors.response.use(
  (response) => response,
  async (error) => {
    const originalRequest = error.config;
    
    if (error.response?.status === 401 && !originalRequest._retry) {
      originalRequest._retry = true;
      
      const refreshToken = localStorage.getItem('refresh_token');
      if (refreshToken) {
        try {
          const response = await axios.post(`${API_BASE}/auth/refresh`, {
            refresh_token: refreshToken,
          });
          
          const { access_token } = response.data;
          localStorage.setItem('access_token', access_token);
          
          originalRequest.headers.Authorization = `Bearer ${access_token}`;
          return api(originalRequest);
        } catch (refreshError) {
          localStorage.removeItem('access_token');
          localStorage.removeItem('refresh_token');
          window.location.href = '/login';
          return Promise.reject(refreshError);
        }
      }
    }
    
    return Promise.reject(error);
  }
);

// Auth API
export const authAPI = {
  register: (data) => api.post('/auth/register', data),
  login: (data) => api.post('/auth/login', data),
  logout: () => api.post('/auth/logout'),
  refresh: (refreshToken) => api.post('/auth/refresh', { refresh_token: refreshToken }),
  forgotPassword: (email) => api.post('/auth/forgot-password', { email }),
  resetPassword: (data) => api.post('/auth/reset-password', data),
  verifyEmail: (token) => api.post('/auth/verify-email', { token }),
  resendVerification: () => api.post('/auth/resend-verification'),
  enable2FA: () => api.post('/auth/enable-2fa'),
  verify2FA: (code) => api.post('/auth/verify-2fa', { code }),
  disable2FA: (code) => api.post('/auth/disable-2fa', { code }),
  generateBackupCodes: () => api.post('/auth/generate-backup-codes'),
};

// User API
export const userAPI = {
  getProfile: () => api.get('/users/profile'),
  updateProfile: (data) => api.put('/users/profile', data),
  uploadAvatar: (formData) => api.post('/files/upload-avatar', formData, {
    headers: { 'Content-Type': 'multipart/form-data' }
  }),
  getUser: (id) => api.get(`/users/${id}`),
  updateNotificationPreferences: (preferences) => api.put('/users/notifications/preferences', preferences),
};

// Listing API
export const listingAPI = {
  getListings: (params) => api.get('/listings', { params }),
  getListing: (id) => api.get(`/listings/${id}`),
  createListing: (data) => api.post('/listings', data),
  updateListing: (id, data) => api.put(`/listings/${id}`, data),
  deleteListing: (id) => api.delete(`/listings/${id}`),
  getMyListings: (params) => api.get('/listings/my-listings', { params }),
  getCategories: () => api.get('/listings/categories'),
  uploadImages: (listingId, formData) => api.post(`/listings/${listingId}/images`, formData, {
    headers: { 'Content-Type': 'multipart/form-data' }
  }),
};

// Transaction API
export const transactionAPI = {
  getTransactions: (params) => api.get('/transactions', { params }),
  getTransaction: (id) => api.get(`/transactions/${id}`),
  createTransaction: (data) => api.post('/transactions', data),
  updateStatus: (id, status, data) => api.put(`/transactions/${id}/status`, { status, ...data }),
  cancelTransaction: (id, reason) => api.post(`/transactions/${id}/cancel`, { reason }),
  completeTransaction: (id) => api.post(`/transactions/${id}/complete`),
  rateTransaction: (id, rating, review) => api.post(`/transactions/${id}/rate`, { rating, review }),
};

// Payment API
export const paymentAPI = {
  createPaymentIntent: (data) => api.post('/payments/create-intent', data),
  confirmPayment: (intentId) => api.post('/payments/confirm', { payment_intent_id: intentId }),
  requestRefund: (transactionId, reason) => api.post('/payments/refund', { transaction_id: transactionId, reason }),
  setupProvider: () => api.post('/payments/setup-provider'),
  getPaymentMethods: () => api.get('/payments/methods'),
  addPaymentMethod: (data) => api.post('/payments/methods', data),
  removePaymentMethod: (id) => api.delete(`/payments/methods/${id}`),
};

// Message API
export const messageAPI = {
  getConversations: () => api.get('/messages/conversations'),
  getMessages: (conversationId, params) => api.get(`/messages/${conversationId}`, { params }),
  sendMessage: (data) => api.post('/messages', data),
  markAsRead: (conversationId) => api.post(`/messages/${conversationId}/read`),
};

// Review API
export const reviewAPI = {
  getReviews: (userId, params) => api.get(`/reviews/${userId}`, { params }),
  createReview: (data) => api.post('/reviews', data),
  updateReview: (id, data) => api.put(`/reviews/${id}`, data),
  deleteReview: (id) => api.delete(`/reviews/${id}`),
  reportReview: (id, reason) => api.post(`/reviews/${id}/report`, { reason }),
};

// Notification API
export const notificationAPI = {
  getNotifications: (params) => api.get('/notifications', { params }),
  getUnreadCount: () => api.get('/notifications/unread'),
  markAsRead: (id) => api.post(`/notifications/${id}/read`),
  markAllAsRead: () => api.post('/notifications/mark-all-read'),
  deleteNotification: (id) => api.delete(`/notifications/${id}`),
};

// Search API
export const searchAPI = {
  search: (query, params) => api.get('/search', { params: { q: query, ...params } }),
  advancedSearch: (filters) => api.post('/search/advanced', filters),
  getSuggestions: (query) => api.get('/search/suggestions', { params: { q: query } }),
};

// Analytics API
export const analyticsAPI = {
  getDashboard: () => api.get('/analytics/dashboard'),
  getRevenue: (params) => api.get('/analytics/revenue', { params }),
  getTopProviders: (params) => api.get('/analytics/top-providers', { params }),
  getUserActivity: (params) => api.get('/analytics/user-activity', { params }),
};

// Admin API
export const adminAPI = {
  getUsers: (params) => api.get('/admin/users', { params }),
  updateUserStatus: (id, status) => api.put(`/admin/users/${id}/status`, { status }),
  verifyProvider: (id) => api.post(`/admin/users/${id}/verify`),
  getListings: (params) => api.get('/admin/listings', { params }),
  moderateListing: (id, action, reason) => api.post(`/admin/listings/${id}/moderate`, { action, reason }),
  getTransactions: (params) => api.get('/admin/transactions', { params }),
  resolveDispute: (id, resolution) => api.post(`/admin/disputes/${id}/resolve`, resolution),
  getAuditLogs: (params) => api.get('/admin/audit-logs', { params }),
  getSecurityEvents: (params) => api.get('/admin/security-events', { params }),
  getAnalytics: (params) => api.get('/admin/analytics', { params }),
};

// Dispute API
export const disputeAPI = {
  createDispute: (data) => api.post('/disputes', data),
  getDispute: (id) => api.get(`/disputes/${id}`),
  getMyDisputes: (params) => api.get('/disputes/my-disputes', { params }),
  updateDispute: (id, data) => api.put(`/disputes/${id}`, data),
  addEvidence: (id, formData) => api.post(`/disputes/${id}/evidence`, formData, {
    headers: { 'Content-Type': 'multipart/form-data' }
  }),
};

// File API
export const fileAPI = {
  upload: (formData) => api.post('/files/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' }
  }),
  getFile: (id) => api.get(`/files/${id}`),
  deleteFile: (id) => api.delete(`/files/${id}`),
};

// Marketplace Config API
export const marketplaceAPI = {
  getInfo: () => api.get('/marketplace/info'),
  getConfig: () => api.get('/marketplace/config'),
};

export default api;
