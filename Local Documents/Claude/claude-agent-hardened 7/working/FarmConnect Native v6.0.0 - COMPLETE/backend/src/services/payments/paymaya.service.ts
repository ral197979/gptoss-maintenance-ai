import axios from 'axios';
import logger from '../../utils/logger';

export interface PayMayaPaymentRequest {
  amount: number;
  currency: string;
  description: string;
  buyer: {
    firstName: string;
    lastName: string;
    email: string;
    phone: string;
  };
  items: Array<{
    name: string;
    quantity: number;
    amount: {
      value: number;
    };
  }>;
  redirectUrl: {
    success: string;
    failure: string;
    cancel: string;
  };
  requestReferenceNumber: string;
}

export interface PayMayaPaymentResponse {
  checkoutId: string;
  redirectUrl: string;
  status: string;
  referenceNumber: string;
}

export class PayMayaService {
  private apiUrl: string;
  private publicKey: string;
  private secretKey: string;

  constructor() {
    this.apiUrl = process.env.PAYMAYA_API_URL || 'https://pg-sandbox.paymaya.com';
    this.publicKey = process.env.PAYMAYA_PUBLIC_KEY || '';
    this.secretKey = process.env.PAYMAYA_SECRET_KEY || '';
  }

  /**
   * Create PayMaya checkout
   */
  async createCheckout(data: PayMayaPaymentRequest): Promise<PayMayaPaymentResponse> {
    try {
      const payload = {
        totalAmount: {
          value: data.amount,
          currency: data.currency,
          details: {
            discount: 0,
            serviceCharge: 0,
            shippingFee: 0,
            tax: 0,
            subtotal: data.amount,
          },
        },
        buyer: {
          firstName: data.buyer.firstName,
          middleName: '',
          lastName: data.buyer.lastName,
          contact: {
            phone: data.buyer.phone,
            email: data.buyer.email,
          },
        },
        items: data.items.map(item => ({
          name: item.name,
          quantity: item.quantity,
          code: 'ITEM',
          description: item.name,
          amount: {
            value: item.amount.value,
          },
          totalAmount: {
            value: item.amount.value * item.quantity,
          },
        })),
        redirectUrl: data.redirectUrl,
        requestReferenceNumber: data.requestReferenceNumber,
        metadata: {
          description: data.description,
        },
      };

      const response = await axios.post(
        `${this.apiUrl}/checkout/v1/checkouts`,
        payload,
        {
          headers: {
            'Content-Type': 'application/json',
            'Authorization': `Basic ${Buffer.from(this.publicKey + ':').toString('base64')}`,
          },
        }
      );

      return {
        checkoutId: response.data.checkoutId,
        redirectUrl: response.data.redirectUrl,
        status: 'pending',
        referenceNumber: data.requestReferenceNumber,
      };
    } catch (error: any) {
      logger.error('PayMaya checkout creation failed:', error.response?.data || error.message);
      throw new Error('Failed to create PayMaya checkout');
    }
  }

  /**
   * Get checkout status
   */
  async getCheckoutStatus(checkoutId: string): Promise<any> {
    try {
      const response = await axios.get(
        `${this.apiUrl}/checkout/v1/checkouts/${checkoutId}`,
        {
          headers: {
            'Authorization': `Basic ${Buffer.from(this.secretKey + ':').toString('base64')}`,
          },
        }
      );

      return response.data;
    } catch (error: any) {
      logger.error('PayMaya status check failed:', error.response?.data || error.message);
      throw new Error('Failed to get PayMaya checkout status');
    }
  }

  /**
   * Create PayMaya payment (direct charge)
   */
  async createPayment(data: any): Promise<any> {
    try {
      const response = await axios.post(
        `${this.apiUrl}/payments/v1/payments`,
        data,
        {
          headers: {
            'Content-Type': 'application/json',
            'Authorization': `Basic ${Buffer.from(this.secretKey + ':').toString('base64')}`,
          },
        }
      );

      return response.data;
    } catch (error: any) {
      logger.error('PayMaya payment failed:', error.response?.data || error.message);
      throw new Error('Failed to create PayMaya payment');
    }
  }

  /**
   * Refund PayMaya payment
   */
  async refundPayment(paymentId: string, amount?: number): Promise<any> {
    try {
      const payload = amount ? { totalAmount: { amount, currency: 'PHP' } } : {};

      const response = await axios.post(
        `${this.apiUrl}/payments/v1/payments/${paymentId}/refunds`,
        payload,
        {
          headers: {
            'Content-Type': 'application/json',
            'Authorization': `Basic ${Buffer.from(this.secretKey + ':').toString('base64')}`,
          },
        }
      );

      return response.data;
    } catch (error: any) {
      logger.error('PayMaya refund failed:', error.response?.data || error.message);
      throw new Error('Failed to process PayMaya refund');
    }
  }

  /**
   * Handle PayMaya webhook
   */
  async handleWebhook(payload: any): Promise<boolean> {
    try {
      const eventType = payload.name; // PAYMENT_SUCCESS, PAYMENT_FAILED, PAYMENT_EXPIRED
      const paymentId = payload.id;

      logger.info(`PayMaya webhook received: ${eventType} for payment ${paymentId}`);

      // Process webhook based on event type
      switch (eventType) {
        case 'PAYMENT_SUCCESS':
          // Update order status to paid
          break;
        case 'PAYMENT_FAILED':
          // Update order status to failed
          break;
        case 'PAYMENT_EXPIRED':
          // Update order status to expired
          break;
        default:
          logger.info(`Unknown PayMaya webhook event: ${eventType}`);
      }

      return true;
    } catch (error: any) {
      logger.error('PayMaya webhook processing failed:', error.message);
      return false;
    }
  }

  /**
   * Void/Cancel payment
   */
  async voidPayment(paymentId: string): Promise<any> {
    try {
      const response = await axios.post(
        `${this.apiUrl}/payments/v1/payments/${paymentId}/voids`,
        {},
        {
          headers: {
            'Content-Type': 'application/json',
            'Authorization': `Basic ${Buffer.from(this.secretKey + ':').toString('base64')}`,
          },
        }
      );

      return response.data;
    } catch (error: any) {
      logger.error('PayMaya void failed:', error.response?.data || error.message);
      throw new Error('Failed to void PayMaya payment');
    }
  }
}

export default new PayMayaService();
