/**
 * Stripe Connect API Service
 * CoachConnect v6.0.0
 * 
 * Handles all Stripe Connect API calls
 */

import api from './api';

const stripeConnectAPI = {
  /**
   * Start onboarding process
   */
  startOnboarding: async (country = 'US') => {
    const response = await api.post('/api/stripe/onboard', { country });
    return response.data;
  },

  /**
   * Get onboarding link
   */
  getOnboardingLink: async () => {
    const response = await api.get('/api/stripe/onboarding-link');
    return response.data;
  },

  /**
   * Get dashboard link
   */
  getDashboardLink: async () => {
    const response = await api.get('/api/stripe/dashboard-link');
    return response.data;
  },

  /**
   * Get account details
   */
  getAccount: async () => {
    const response = await api.get('/api/stripe/account');
    return response.data;
  },

  /**
   * Get balance
   */
  getBalance: async () => {
    const response = await api.get('/api/stripe/balance');
    return response.data;
  },

  /**
   * List payouts
   */
  listPayouts: async (limit = 10) => {
    const response = await api.get('/api/stripe/payouts', { params: { limit } });
    return response.data;
  },

  /**
   * Get earnings statistics
   */
  getEarningsStats: async () => {
    const response = await api.get('/api/stripe/stats');
    return response.data;
  }
};

export default stripeConnectAPI;
