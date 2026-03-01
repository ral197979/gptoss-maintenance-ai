/**
 * Stripe Connect Integration - CoachConnect v5.6.0
 * Onboarding flow, account linking, direct payouts
 */

import api from '../services/api';

class StripeConnectAPI {
  constructor() {
    this.stripe = null;
    this.isInitialized = false;
  }

  // Initialize Stripe
  async init() {
    if (this.isInitialized) {
      return;
    }

    // Load Stripe.js
    if (!window.Stripe) {
      const script = document.createElement('script');
      script.src = 'https://js.stripe.com/v3/';
      script.async = true;
      document.head.appendChild(script);

      await new Promise((resolve) => {
        script.onload = resolve;
      });
    }

    const publishableKey = process.env.REACT_APP_STRIPE_PUBLISHABLE_KEY;
    this.stripe = window.Stripe(publishableKey);
    this.isInitialized = true;
  }

  // Create Stripe Connect account for coach
  async createConnectAccount(userData) {
    try {
      const response = await api.post('/stripe-connect/account', {
        email: userData.email,
        country: userData.country || 'US',
        business_type: userData.business_type || 'individual'
      });

      return response.data;
    } catch (error) {
      throw error;
    }
  }

  // Get account onboarding link
  async getOnboardingLink(accountId, returnUrl, refreshUrl) {
    try {
      const response = await api.post('/stripe-connect/account-link', {
        account_id: accountId,
        return_url: returnUrl || `${window.location.origin}/settings?stripe_onboarding=success`,
        refresh_url: refreshUrl || `${window.location.origin}/settings?stripe_onboarding=refresh`,
        type: 'account_onboarding'
      });

      return response.data.url;
    } catch (error) {
      throw error;
    }
  }

  // Get account status
  async getAccountStatus(accountId) {
    try {
      const response = await api.get(`/stripe-connect/account/${accountId}`);
      return response.data;
    } catch (error) {
      throw error;
    }
  }

  // Get Express Dashboard link
  async getDashboardLink(accountId) {
    try {
      const response = await api.post('/stripe-connect/dashboard-link', {
        account_id: accountId
      });

      return response.data.url;
    } catch (error) {
      throw error;
    }
  }

  // Check if account is fully onboarded
  isAccountComplete(account) {
    if (!account) return false;
    
    return (
      account.charges_enabled &&
      account.payouts_enabled &&
      account.details_submitted
    );
  }

  // Get requirements for account completion
  getRequirements(account) {
    if (!account || !account.requirements) {
      return [];
    }

    return {
      currently_due: account.requirements.currently_due || [],
      eventually_due: account.requirements.eventually_due || [],
      past_due: account.requirements.past_due || [],
      pending_verification: account.requirements.pending_verification || []
    };
  }

  // Calculate platform fee (CoachConnect's commission)
  calculatePlatformFee(amount, feePercentage = 10) {
    return Math.round(amount * (feePercentage / 100));
  }

  // Create transfer to connected account
  async createTransfer(coachAccountId, amount, currency = 'usd', bookingId) {
    try {
      const response = await api.post('/stripe-connect/transfer', {
        destination: coachAccountId,
        amount: amount,
        currency: currency,
        metadata: {
          booking_id: bookingId,
          type: 'coach_payout'
        }
      });

      return response.data;
    } catch (error) {
      throw error;
    }
  }

  // Get payout history for coach
  async getPayoutHistory(accountId, limit = 20) {
    try {
      const response = await api.get(`/stripe-connect/payouts/${accountId}`, {
        params: { limit }
      });

      return response.data.payouts || [];
    } catch (error) {
      throw error;
    }
  }

  // Get balance for connected account
  async getBalance(accountId) {
    try {
      const response = await api.get(`/stripe-connect/balance/${accountId}`);
      return response.data;
    } catch (error) {
      throw error;
    }
  }

  // Disconnect account
  async disconnectAccount(accountId) {
    try {
      const response = await api.delete(`/stripe-connect/account/${accountId}`);
      return response.data;
    } catch (error) {
      throw error;
    }
  }

  // Format currency amount
  formatAmount(amount, currency = 'usd') {
    return new Intl.NumberFormat('en-US', {
      style: 'currency',
      currency: currency.toUpperCase()
    }).format(amount / 100);
  }

  // Get supported countries
  getSupportedCountries() {
    return [
      { code: 'US', name: 'United States' },
      { code: 'CA', name: 'Canada' },
      { code: 'GB', name: 'United Kingdom' },
      { code: 'AU', name: 'Australia' },
      { code: 'NZ', name: 'New Zealand' },
      { code: 'IE', name: 'Ireland' },
      { code: 'FR', name: 'France' },
      { code: 'DE', name: 'Germany' },
      { code: 'ES', name: 'Spain' },
      { code: 'IT', name: 'Italy' },
      { code: 'NL', name: 'Netherlands' },
      { code: 'BE', name: 'Belgium' },
      { code: 'AT', name: 'Austria' },
      { code: 'CH', name: 'Switzerland' },
      { code: 'SE', name: 'Sweden' },
      { code: 'DK', name: 'Denmark' },
      { code: 'NO', name: 'Norway' },
      { code: 'FI', name: 'Finland' },
      { code: 'PL', name: 'Poland' },
      { code: 'PT', name: 'Portugal' },
      { code: 'SG', name: 'Singapore' },
      { code: 'HK', name: 'Hong Kong' },
      { code: 'JP', name: 'Japan' }
    ];
  }
}

// Export singleton instance
export const stripeConnect = new StripeConnectAPI();
export default StripeConnectAPI;
