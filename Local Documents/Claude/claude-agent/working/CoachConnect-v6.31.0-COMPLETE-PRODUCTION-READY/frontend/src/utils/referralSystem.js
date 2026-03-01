/**
 * Referral System - CoachConnect v5.7.0
 * Generate codes, track referrals, calculate rewards
 */

import api from '../services/api';

class ReferralSystem {
  constructor() {
    this.userCode = null;
    this.referrals = [];
    this.rewards = [];
  }

  // Generate unique referral code
  generateCode(userId, username) {
    // Create code from username + random string
    const base = username.replace(/[^a-z0-9]/gi, '').toUpperCase().substring(0, 6);
    const random = Math.random().toString(36).substring(2, 6).toUpperCase();
    return `${base}${random}`;
  }

  // Initialize user's referral code
  async initializeReferralCode(userId, username) {
    try {
      // Check if user already has a code
      const response = await api.get('/referrals/my-code');
      
      if (response.data.code) {
        this.userCode = response.data.code;
        return this.userCode;
      }

      // Generate new code
      const code = this.generateCode(userId, username);
      
      // Save to backend
      const createResponse = await api.post('/referrals/create-code', { code });
      
      if (createResponse.data.success) {
        this.userCode = code;
        return code;
      }

      throw new Error('Failed to create referral code');
    } catch (error) {
      console.error('Error initializing referral code:', error);
      throw error;
    }
  }

  // Get user's referral code
  async getReferralCode() {
    if (this.userCode) {
      return this.userCode;
    }

    try {
      const response = await api.get('/referrals/my-code');
      this.userCode = response.data.code;
      return this.userCode;
    } catch (error) {
      console.error('Error getting referral code:', error);
      return null;
    }
  }

  // Get referral stats
  async getReferralStats() {
    try {
      const response = await api.get('/referrals/stats');
      return response.data;
    } catch (error) {
      console.error('Error getting referral stats:', error);
      return {
        total_referrals: 0,
        active_referrals: 0,
        total_earned: 0,
        pending_rewards: 0
      };
    }
  }

  // Get list of referrals
  async getReferrals(limit = 50) {
    try {
      const response = await api.get('/referrals/list', {
        params: { limit }
      });
      this.referrals = response.data.referrals || [];
      return this.referrals;
    } catch (error) {
      console.error('Error getting referrals:', error);
      return [];
    }
  }

  // Track referral signup
  async trackReferral(code) {
    try {
      const response = await api.post('/referrals/track', { code });
      return response.data;
    } catch (error) {
      console.error('Error tracking referral:', error);
      return { success: false, error: error.message };
    }
  }

  // Calculate reward amount
  calculateReward(referralData) {
    // Default reward structure
    const REWARD_STRUCTURE = {
      signup_bonus: 500, // $5 (cents)
      first_booking_bonus: 1000, // $10
      percentage_commission: 0.05 // 5% of referral's bookings
    };

    let reward = 0;

    // Signup bonus
    if (referralData.status === 'completed') {
      reward += REWARD_STRUCTURE.signup_bonus;
    }

    // First booking bonus
    if (referralData.has_made_booking) {
      reward += REWARD_STRUCTURE.first_booking_bonus;
    }

    // Commission on bookings
    if (referralData.total_spent) {
      reward += Math.round(referralData.total_spent * REWARD_STRUCTURE.percentage_commission);
    }

    return reward;
  }

  // Get available rewards
  async getRewards() {
    try {
      const response = await api.get('/referrals/rewards');
      this.rewards = response.data.rewards || [];
      return this.rewards;
    } catch (error) {
      console.error('Error getting rewards:', error);
      return [];
    }
  }

  // Redeem reward
  async redeemReward(rewardId) {
    try {
      const response = await api.post(`/referrals/rewards/${rewardId}/redeem`);
      return response.data;
    } catch (error) {
      console.error('Error redeeming reward:', error);
      return { success: false, error: error.message };
    }
  }

  // Generate share URL
  getShareUrl(code) {
    const baseUrl = window.location.origin;
    return `${baseUrl}/register?ref=${code}`;
  }

  // Generate share text
  getShareText(code, platform = 'generic') {
    const shareUrl = this.getShareUrl(code);
    
    const messages = {
      generic: `Join CoachConnect with my referral code ${code} and we both get rewards! ${shareUrl}`,
      email: `I'm using CoachConnect for coaching and thought you might be interested! Use my referral code ${code} when signing up and we'll both get rewards.\n\n${shareUrl}`,
      sms: `Check out CoachConnect! Use code ${code} to sign up: ${shareUrl}`,
      social: `🎯 Find your perfect coach on CoachConnect! Use my code ${code} to get started. ${shareUrl} #Coaching #PersonalDevelopment`
    };

    return messages[platform] || messages.generic;
  }

  // Share via Email
  shareViaEmail(code) {
    const subject = encodeURIComponent('Join me on CoachConnect!');
    const body = encodeURIComponent(this.getShareText(code, 'email'));
    window.location.href = `mailto:?subject=${subject}&body=${body}`;
  }

  // Share via SMS
  shareViaSMS(code) {
    const text = encodeURIComponent(this.getShareText(code, 'sms'));
    window.location.href = `sms:?&body=${text}`;
  }

  // Copy to clipboard
  async copyToClipboard(code) {
    const shareUrl = this.getShareUrl(code);
    
    try {
      await navigator.clipboard.writeText(shareUrl);
      return { success: true };
    } catch (error) {
      console.error('Copy to clipboard failed:', error);
      return { success: false, error: error.message };
    }
  }

  // Generate QR code data URL
  async generateQRCode(code) {
    const shareUrl = this.getShareUrl(code);
    
    // Use QR code library (qrcode.react is already in dependencies)
    // This returns data for the QR code component
    return shareUrl;
  }

  // Format currency
  formatReward(amount) {
    return new Intl.NumberFormat('en-US', {
      style: 'currency',
      currency: 'USD'
    }).format(amount / 100);
  }

  // Check if user came from referral
  checkReferralParam() {
    const urlParams = new URLSearchParams(window.location.search);
    const refCode = urlParams.get('ref');
    
    if (refCode) {
      // Store in localStorage for use during signup
      localStorage.setItem('referral_code', refCode);
      return refCode;
    }

    return localStorage.getItem('referral_code');
  }

  // Clear stored referral code
  clearReferralParam() {
    localStorage.removeItem('referral_code');
  }

  // Apply referral code during signup
  async applyReferralOnSignup(newUserId) {
    const refCode = this.checkReferralParam();
    
    if (refCode) {
      await this.trackReferral(refCode);
      this.clearReferralParam();
      return true;
    }

    return false;
  }

  // Get leaderboard (top referrers)
  async getLeaderboard(limit = 10) {
    try {
      const response = await api.get('/referrals/leaderboard', {
        params: { limit }
      });
      return response.data.leaderboard || [];
    } catch (error) {
      console.error('Error getting leaderboard:', error);
      return [];
    }
  }
}

// Export singleton instance
export const referralSystem = new ReferralSystem();
export default ReferralSystem;
