import axios from 'axios';
import crypto from 'crypto';
import logger from '../../utils/logger';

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
      logger.warn('GCash API keys not configured — payment operations will fail');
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
    } catch (error) {
      logger.error('GCash payment creation failed:', axios.isAxiosError(error) ? error.response?.data : (error instanceof Error ? error.message : String(error)));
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
    } catch (error) {
      logger.error('GCash payment verification failed:', axios.isAxiosError(error) ? error.response?.data : (error instanceof Error ? error.message : String(error)));
      throw new Error('Failed to verify GCash payment');
    }
  }

  /**
   * Handle GCash webhook
   */
  async handleWebhook(payload: Record<string, unknown>, signature: string): Promise<boolean> {
    // Verify webhook signature
    const expectedSignature = crypto
      .createHmac('sha256', this.secretKey)
      .update(JSON.stringify(payload))
      .digest('hex');

    const sigBuffer = Buffer.from(signature || '');
    const expectedBuffer = Buffer.from(expectedSignature);
    if (sigBuffer.length !== expectedBuffer.length || !crypto.timingSafeEqual(sigBuffer, expectedBuffer)) {
      logger.error('Invalid GCash webhook signature', { received: signature?.substring(0, 8) });
      return false;
    }

    // Process webhook event
    const payloadData = payload.data as Record<string, unknown>;
    const attributes = payloadData.attributes as Record<string, unknown>;
    const eventType = attributes.type as string;
    const paymentId = payloadData.id as string;

    logger.info(`GCash webhook received: ${eventType} for payment ${paymentId}`);

    return true;
  }

  /**
   * Refund GCash payment
   */
  async refundPayment(paymentId: string, amount?: number): Promise<Record<string, unknown>> {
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
    } catch (error) {
      logger.error('GCash refund failed:', axios.isAxiosError(error) ? error.response?.data : (error instanceof Error ? error.message : String(error)));
      throw new Error('Failed to process GCash refund');
    }
  }
}

export default new GCashService();
