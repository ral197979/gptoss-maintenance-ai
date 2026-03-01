/**
 * Promo Code API Service
 * CoachConnect v6.0.0
 * 
 * Handles all promo code related API calls
 */

import api from './api';

const promoAPI = {
  /**
   * List all promo codes (admin only)
   */
  listPromoCodes: async (page = 1, perPage = 20, activeOnly = false) => {
    const response = await api.get('/api/promo/codes', {
      params: { page, per_page: perPage, active_only: activeOnly }
    });
    return response.data;
  },

  /**
   * Create new promo code (admin only)
   */
  createPromoCode: async (codeData) => {
    const response = await api.post('/api/promo/codes', codeData);
    return response.data;
  },

  /**
   * Update promo code (admin only)
   */
  updatePromoCode: async (codeId, updates) => {
    const response = await api.put(`/api/promo/codes/${codeId}`, updates);
    return response.data;
  },

  /**
   * Delete promo code (admin only)
   */
  deletePromoCode: async (codeId) => {
    const response = await api.delete(`/api/promo/codes/${codeId}`);
    return response.data;
  },

  /**
   * Validate promo code
   */
  validatePromoCode: async (code, amount = 0) => {
    const response = await api.post('/api/promo/validate', { code, amount });
    return response.data;
  },

  /**
   * Redeem promo code
   */
  redeemPromoCode: async (code, amount, transactionId = null, bookingId = null) => {
    const response = await api.post('/api/promo/redeem', {
      code,
      amount,
      transaction_id: transactionId,
      booking_id: bookingId
    });
    return response.data;
  },

  /**
   * Get user's redemptions
   */
  getMyRedemptions: async () => {
    const response = await api.get('/api/promo/my-redemptions');
    return response.data;
  },

  /**
   * Get promo code statistics (admin only)
   */
  getPromoStats: async () => {
    const response = await api.get('/api/promo/stats');
    return response.data;
  },

  /**
   * Generate random promo code
   */
  generateCode: (length = 8) => {
    const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789';
    let code = '';
    for (let i = 0; i < length; i++) {
      code += chars.charAt(Math.floor(Math.random() * chars.length));
    }
    return code;
  }
};

export default promoAPI;
