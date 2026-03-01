/**
 * Promo Code Engine - CoachConnect v5.7.0
 * Validate codes, calculate discounts, track usage
 */

import api from '../services/api';

class PromoCodeEngine {
  constructor() {
    this.appliedCode = null;
    this.discount = 0;
  }

  // Validate promo code
  async validateCode(code) {
    try {
      const response = await api.post('/promo-codes/validate', { code });
      
      if (response.data.valid) {
        return {
          valid: true,
          code: response.data.code,
          discount_type: response.data.discount_type,
          discount_value: response.data.discount_value,
          min_purchase: response.data.min_purchase,
          max_discount: response.data.max_discount,
          expires_at: response.data.expires_at
        };
      }

      return {
        valid: false,
        error: response.data.error || 'Invalid promo code'
      };
    } catch (error) {
      // Validation failed — return error to caller
      return {
        valid: false,
        error: error.response?.data?.error || 'Failed to validate code'
      };
    }
  }

  // Calculate discount amount
  calculateDiscount(codeData, orderAmount) {
    const { discount_type, discount_value, min_purchase, max_discount } = codeData;

    // Check minimum purchase requirement
    if (min_purchase && orderAmount < min_purchase) {
      return {
        applicable: false,
        reason: `Minimum purchase of ${this.formatCurrency(min_purchase)} required`
      };
    }

    let discountAmount = 0;

    // Calculate based on discount type
    switch (discount_type) {
      case 'percentage':
        discountAmount = Math.round(orderAmount * (discount_value / 100));
        break;
      
      case 'fixed':
        discountAmount = discount_value;
        break;
      
      case 'free_shipping':
        discountAmount = 0; // Handled separately
        break;
      
      default:
        return {
          applicable: false,
          reason: 'Unknown discount type'
        };
    }

    // Apply maximum discount cap if set
    if (max_discount && discountAmount > max_discount) {
      discountAmount = max_discount;
    }

    // Ensure discount doesn't exceed order amount
    if (discountAmount > orderAmount) {
      discountAmount = orderAmount;
    }

    return {
      applicable: true,
      discount_amount: discountAmount,
      final_amount: orderAmount - discountAmount,
      savings: discountAmount
    };
  }

  // Apply promo code to cart/order
  async applyCode(code, orderId) {
    try {
      // First validate the code
      const validation = await this.validateCode(code);
      
      if (!validation.valid) {
        return {
          success: false,
          error: validation.error
        };
      }

      // Apply to order
      const response = await api.post(`/orders/${orderId}/apply-promo`, {
        code: code
      });

      if (response.data.success) {
        this.appliedCode = code;
        this.discount = response.data.discount_amount;

        return {
          success: true,
          discount_amount: response.data.discount_amount,
          final_amount: response.data.final_amount
        };
      }

      return {
        success: false,
        error: response.data.error || 'Failed to apply promo code'
      };
    } catch (error) {
      // Apply failed — return error to caller
      return {
        success: false,
        error: error.response?.data?.error || 'Failed to apply code'
      };
    }
  }

  // Remove applied promo code
  async removeCode(orderId) {
    try {
      const response = await api.delete(`/orders/${orderId}/promo`);
      
      if (response.data.success) {
        this.appliedCode = null;
        this.discount = 0;

        return {
          success: true,
          final_amount: response.data.final_amount
        };
      }

      return {
        success: false,
        error: 'Failed to remove promo code'
      };
    } catch (error) {
      // Remove failed — return error to caller
      return {
        success: false,
        error: error.response?.data?.error || 'Failed to remove code'
      };
    }
  }

  // Get current applied code
  getAppliedCode() {
    return this.appliedCode;
  }

  // Get current discount
  getDiscount() {
    return this.discount;
  }

  // Admin: Create new promo code
  async createPromoCode(codeData) {
    try {
      const response = await api.post('/admin/promo-codes', codeData);
      
      if (response.data.success) {
        return {
          success: true,
          code: response.data.code
        };
      }

      return {
        success: false,
        error: response.data.error || 'Failed to create promo code'
      };
    } catch (error) {
      // Create failed — return error to caller
      return {
        success: false,
        error: error.response?.data?.error || 'Failed to create code'
      };
    }
  }

  // Admin: List all promo codes
  async listPromoCodes(filters = {}) {
    try {
      const response = await api.get('/admin/promo-codes', {
        params: filters
      });

      return response.data.codes || [];
    } catch (error) {
      // List failed — return empty array
      return [];
    }
  }

  // Admin: Update promo code
  async updatePromoCode(codeId, updates) {
    try {
      const response = await api.put(`/admin/promo-codes/${codeId}`, updates);
      
      return {
        success: response.data.success,
        error: response.data.error
      };
    } catch (error) {
      // Update failed — return error to caller
      return {
        success: false,
        error: error.response?.data?.error || 'Failed to update code'
      };
    }
  }

  // Admin: Deactivate promo code
  async deactivatePromoCode(codeId) {
    try {
      const response = await api.post(`/admin/promo-codes/${codeId}/deactivate`);
      
      return {
        success: response.data.success,
        error: response.data.error
      };
    } catch (error) {
      // Deactivation failed — return error to caller
      return {
        success: false,
        error: error.response?.data?.error || 'Failed to deactivate code'
      };
    }
  }

  // Admin: Get code analytics
  async getCodeAnalytics(codeId) {
    try {
      const response = await api.get(`/admin/promo-codes/${codeId}/analytics`);
      
      return response.data.analytics || {
        total_uses: 0,
        total_revenue: 0,
        total_discount: 0,
        unique_users: 0
      };
    } catch (error) {
      // Analytics fetch failed — return defaults
      return {
        total_uses: 0,
        total_revenue: 0,
        total_discount: 0,
        unique_users: 0
      };
    }
  }

  // Generate random promo code
  generateRandomCode(length = 8) {
    const chars = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
    let code = '';
    
    for (let i = 0; i < length; i++) {
      code += chars.charAt(Math.floor(Math.random() * chars.length));
    }

    return code;
  }

  // Format currency
  formatCurrency(amount) {
    return new Intl.NumberFormat('en-US', {
      style: 'currency',
      currency: 'USD'
    }).format(amount / 100);
  }

  // Format discount display
  formatDiscount(discountType, discountValue) {
    if (discountType === 'percentage') {
      return `${discountValue}% OFF`;
    } else if (discountType === 'fixed') {
      return `${this.formatCurrency(discountValue)} OFF`;
    } else if (discountType === 'free_shipping') {
      return 'FREE SHIPPING';
    }

    return 'DISCOUNT';
  }

  // Check if code is expired
  isExpired(expiresAt) {
    if (!expiresAt) return false;
    return new Date(expiresAt) < new Date();
  }

  // Validate code format
  isValidCodeFormat(code) {
    // Alphanumeric, 4-20 characters
    return /^[A-Z0-9]{4,20}$/.test(code);
  }
}

// Export singleton instance
export const promoCodeEngine = new PromoCodeEngine();
export default PromoCodeEngine;
