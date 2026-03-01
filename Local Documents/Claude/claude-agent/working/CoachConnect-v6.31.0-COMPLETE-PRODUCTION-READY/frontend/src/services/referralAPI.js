/**
 * Referral API Service
 * CoachConnect v6.0.0
 * 
 * Handles all referral program API calls
 */

import api from './api';

const referralAPI = {
  /**
   * Get user's referral code and stats
   */
  getMyReferralCode: async () => {
    const response = await api.get('/api/referral/my-code');
    return response.data;
  },

  /**
   * Get user's referral history
   */
  getMyReferrals: async (page = 1, perPage = 20) => {
    const response = await api.get('/api/referral/my-referrals', {
      params: { page, per_page: perPage }
    });
    return response.data;
  },

  /**
   * Apply referral code during signup
   */
  applyReferralCode: async (code, email) => {
    const response = await api.post('/api/referral/apply', { code, email });
    return response.data;
  },

  /**
   * Mark referral as converted (first purchase)
   */
  markConverted: async (amount) => {
    const response = await api.post('/api/referral/convert', { amount });
    return response.data;
  },

  /**
   * Get user's referral rewards
   */
  getMyRewards: async () => {
    const response = await api.get('/api/referral/rewards');
    return response.data;
  },

  /**
   * Validate referral code (public)
   */
  validateCode: async (code) => {
    const response = await api.get(`/api/referral/validate-code/${code}`);
    return response.data;
  },

  /**
   * Get referral statistics (admin only)
   */
  getReferralStats: async () => {
    const response = await api.get('/api/referral/stats');
    return response.data;
  },

  /**
   * Copy referral URL to clipboard
   */
  copyReferralUrl: async (code) => {
    const url = `https://coachconnect.com/signup?ref=${code}`;
    try {
      await navigator.clipboard.writeText(url);
      return { success: true, url };
    } catch (err) {
      return { success: false, error: err.message };
    }
  },

  /**
   * Share referral code via Web Share API
   */
  shareReferralCode: async (code) => {
    const url = `https://coachconnect.com/signup?ref=${code}`;
    const text = `Join CoachConnect with my referral code ${code} and get $10 off your first booking!`;
    
    if (navigator.share) {
      try {
        await navigator.share({
          title: 'Join CoachConnect',
          text: text,
          url: url
        });
        return { success: true };
      } catch (err) {
        return { success: false, error: err.message };
      }
    } else {
      return { success: false, error: 'Web Share API not supported' };
    }
  }
};

export default referralAPI;
