import axios from 'axios';

export interface GCashPaymentRequest {
  amount: number;
  currency: string;
  description: string;
  mobileNumber: string;
  referenceId: string;
  redirectUrl: {
    success: string;
    failed: string;
    cancel: string;
  };
}

export interface GCashPaymentResponse {
  id: string;
  status: 'pending' | 'success' | 'failed' | 'expired';
  checkoutUrl: string;
  referenceId: string;
  amount: number;
  createdAt: string;
}

export class GCashService {
  private apiUrl: string;
  private apiKey: string;
  private secretKey: string;

  constructor() {
    this.apiUrl = process.env.GCASH_API_URL || 'https://api.gcash.com/v1';
    this.apiKey = process.env.GCASH_API_KEY || '';
    this.secretKey = process.env.GCASH_SECRET_KEY || '';
    if (!this.apiKey || !this.secretKey) {
      console.warn('GCash API keys not configured — payment operations will fail');
    }
  }

  private ensureConfigured(): void {
    if (!this.apiKey || !this.secretKey) {
      throw new Error('GCash API keys not configured');
    }
  }

  /**
   * Create GCash payment
   */
  async createPayment(data: GCashPaymentRequest): Promise<GCashPaymentResponse> {
    this.ensureConfigured();
    try {
      const response = await axios.post(
        `${this.apiUrl}/payments`,
        {
          data: {
            attributes: {
              amount: data.amount * 100, // Convert to cents
              currency: data.currency.toUpperCase(),
              description: data.description,
              redirect: data.redirectUrl,
              metadata: {
                mobile_number: data.mobileNumber,
                reference_id: data.referenceId,
              },
            },
          },
        },
        {
          headers: {
            'Content-Type': 'application/json',
            'Authorization': `Basic ${Buffer.from(this.apiKey + ':').toString('base64')}`,
          },
        }
      );

      return {
        id: response.data.data.id,
        status: response.data.data.attributes.status,
        checkoutUrl: response.data.data.attributes.checkout_url,
        referenceId: data.referenceId,
        amount: data.amount,
        createdAt: response.data.data.attributes.created_at,
      };
    } catch (error: any) {
      console.error('GCash payment creation failed:', error.response?.data || error.message);
      throw new Error('Failed to create GCash payment');
    }
  }

  /**
   * Verify GCash payment status
   */
  async verifyPayment(paymentId: string): Promise<GCashPaymentResponse> {
    this.ensureConfigured();
    try {
      const response = await axios.get(
        `${this.apiUrl}/payments/${paymentId}`,
        {
          headers: {
            'Authorization': `Basic ${Buffer.from(this.apiKey + ':').toString('base64')}`,
          },
        }
      );

      return {
        id: response.data.data.id,
        status: response.data.data.attributes.status,
        checkoutUrl: response.data.data.attributes.checkout_url || '',
        referenceId: response.data.data.attributes.metadata?.reference_id || '',
        amount: response.data.data.attributes.amount / 100, // Convert from cents
        createdAt: response.data.data.attributes.created_at,
      };
    } catch (error: any) {
      console.error('GCash payment verification failed:', error.response?.data || error.message);
      throw new Error('Failed to verify GCash payment');
    }
  }

  /**
   * Handle GCash webhook
   */
  async handleWebhook(payload: any, signature: string): Promise<boolean> {
    // Verify webhook signature
    const crypto = require('crypto');
    const expectedSignature = crypto
      .createHmac('sha256', this.secretKey)
      .update(JSON.stringify(payload))
      .digest('hex');

    if (signature !== expectedSignature) {
      console.error('Invalid GCash webhook signature');
      return false;
    }

    // Process webhook event
    const eventType = payload.data.attributes.type;
    const paymentId = payload.data.id;

    console.log(`GCash webhook received: ${eventType} for payment ${paymentId}`);

    return true;
  }

  /**
   * Refund GCash payment
   */
  async refundPayment(paymentId: string, amount?: number): Promise<any> {
    this.ensureConfigured();
    try {
      const response = await axios.post(
        `${this.apiUrl}/refunds`,
        {
          data: {
            attributes: {
              payment_id: paymentId,
              amount: amount ? amount * 100 : undefined, // Partial refund if amount specified
              reason: 'requested_by_customer',
            },
          },
        },
        {
          headers: {
            'Content-Type': 'application/json',
            'Authorization': `Basic ${Buffer.from(this.apiKey + ':').toString('base64')}`,
          },
        }
      );

      return response.data;
    } catch (error: any) {
      console.error('GCash refund failed:', error.response?.data || error.message);
      throw new Error('Failed to process GCash refund');
    }
  }
}

export default new GCashService();
