import Stripe from 'stripe';
import gcashService from './gcash.service';
import paymayaService from './paymaya.service';

export type PaymentMethod = 
  | 'stripe' 
  | 'gcash' 
  | 'paymaya' 
  | 'grabpay' 
  | 'alipay' 
  | 'wechatpay' 
  | 'bank_transfer' 
  | 'cash_on_delivery';

export interface UnifiedPaymentRequest {
  method: PaymentMethod;
  amount: number;
  currency: string;
  description: string;
  orderId: string;
  customer: {
    email: string;
    firstName: string;
    lastName: string;
    phone?: string;
  };
  items?: Array<{
    name: string;
    quantity: number;
    price: number;
  }>;
  redirectUrls?: {
    success: string;
    failure: string;
    cancel: string;
  };
}

export interface UnifiedPaymentResponse {
  id: string;
  method: PaymentMethod;
  status: 'pending' | 'success' | 'failed' | 'expired' | 'requires_action';
  amount: number;
  currency: string;
  checkoutUrl?: string;
  clientSecret?: string;
  referenceNumber: string;
  metadata?: Record<string, string>;
}

export class UnifiedPaymentService {
  private stripe: Stripe;

  constructor() {
    this.stripe = new Stripe(process.env.STRIPE_SECRET_KEY || '', {
      apiVersion: '2023-10-16',
    });
  }

  /**
   * Create payment with any supported method
   */
  async createPayment(data: UnifiedPaymentRequest): Promise<UnifiedPaymentResponse> {
    switch (data.method) {
      case 'stripe':
        return this.createStripePayment(data);
      case 'gcash':
        return this.createGCashPayment(data);
      case 'paymaya':
        return this.createPayMayaPayment(data);
      case 'grabpay':
        return this.createGrabPayPayment(data);
      case 'alipay':
        return this.createAlipayPayment(data);
      case 'wechatpay':
        return this.createWeChatPayment(data);
      case 'bank_transfer':
        return this.createBankTransferPayment(data);
      case 'cash_on_delivery':
        return this.createCashOnDeliveryPayment(data);
      default:
        throw new Error(`Unsupported payment method: ${data.method}`);
    }
  }

  /**
   * Stripe payment
   */
  private async createStripePayment(data: UnifiedPaymentRequest): Promise<UnifiedPaymentResponse> {
    const paymentIntent = await this.stripe.paymentIntents.create({
      amount: Math.round(data.amount * 100), // Convert to cents
      currency: data.currency,
      description: data.description,
      metadata: {
        orderId: data.orderId,
        customerEmail: data.customer.email,
      },
    });

    return {
      id: paymentIntent.id,
      method: 'stripe',
      status: paymentIntent.status === 'succeeded' ? 'success' : 'requires_action',
      amount: data.amount,
      currency: data.currency,
      clientSecret: paymentIntent.client_secret || undefined,
      referenceNumber: data.orderId,
    };
  }

  /**
   * GCash payment
   */
  private async createGCashPayment(data: UnifiedPaymentRequest): Promise<UnifiedPaymentResponse> {
    const gcashPayment = await gcashService.createPayment({
      amount: data.amount,
      currency: data.currency,
      description: data.description,
      mobileNumber: data.customer.phone || '',
      referenceId: data.orderId,
      redirectUrl: data.redirectUrls || {
        success: `${process.env.FRONTEND_URL}/payment/success`,
        failed: `${process.env.FRONTEND_URL}/payment/failed`,
        cancel: `${process.env.FRONTEND_URL}/payment/cancel`,
      },
    });

    return {
      id: gcashPayment.id,
      method: 'gcash',
      status: 'pending',
      amount: data.amount,
      currency: data.currency,
      checkoutUrl: gcashPayment.checkoutUrl,
      referenceNumber: data.orderId,
    };
  }

  /**
   * PayMaya payment
   */
  private async createPayMayaPayment(data: UnifiedPaymentRequest): Promise<UnifiedPaymentResponse> {
    const paymayaCheckout = await paymayaService.createCheckout({
      amount: data.amount,
      currency: data.currency,
      description: data.description,
      buyer: {
        firstName: data.customer.firstName,
        lastName: data.customer.lastName,
        email: data.customer.email,
        phone: data.customer.phone || '',
      },
      items: data.items?.map(item => ({
        name: item.name,
        quantity: item.quantity,
        amount: { value: item.price },
      })) || [],
      redirectUrl: data.redirectUrls || {
        success: `${process.env.FRONTEND_URL}/payment/success`,
        failure: `${process.env.FRONTEND_URL}/payment/failed`,
        cancel: `${process.env.FRONTEND_URL}/payment/cancel`,
      },
      requestReferenceNumber: data.orderId,
    });

    return {
      id: paymayaCheckout.checkoutId,
      method: 'paymaya',
      status: 'pending',
      amount: data.amount,
      currency: data.currency,
      checkoutUrl: paymayaCheckout.redirectUrl,
      referenceNumber: data.orderId,
    };
  }

  /**
   * GrabPay payment (via Stripe)
   */
  private async createGrabPayPayment(data: UnifiedPaymentRequest): Promise<UnifiedPaymentResponse> {
    const paymentIntent = await this.stripe.paymentIntents.create({
      amount: Math.round(data.amount * 100),
      currency: data.currency,
      payment_method_types: ['grabpay'],
      description: data.description,
      metadata: {
        orderId: data.orderId,
      },
    });

    return {
      id: paymentIntent.id,
      method: 'grabpay',
      status: 'requires_action',
      amount: data.amount,
      currency: data.currency,
      clientSecret: paymentIntent.client_secret || undefined,
      referenceNumber: data.orderId,
    };
  }

  /**
   * Alipay payment (via Stripe)
   */
  private async createAlipayPayment(data: UnifiedPaymentRequest): Promise<UnifiedPaymentResponse> {
    const paymentIntent = await this.stripe.paymentIntents.create({
      amount: Math.round(data.amount * 100),
      currency: data.currency,
      payment_method_types: ['alipay'],
      description: data.description,
      metadata: {
        orderId: data.orderId,
      },
    });

    return {
      id: paymentIntent.id,
      method: 'alipay',
      status: 'requires_action',
      amount: data.amount,
      currency: data.currency,
      clientSecret: paymentIntent.client_secret || undefined,
      referenceNumber: data.orderId,
    };
  }

  /**
   * WeChat Pay payment (via Stripe)
   */
  private async createWeChatPayment(data: UnifiedPaymentRequest): Promise<UnifiedPaymentResponse> {
    const paymentIntent = await this.stripe.paymentIntents.create({
      amount: Math.round(data.amount * 100),
      currency: data.currency,
      payment_method_types: ['wechat_pay'],
      description: data.description,
      metadata: {
        orderId: data.orderId,
      },
    });

    return {
      id: paymentIntent.id,
      method: 'wechatpay',
      status: 'requires_action',
      amount: data.amount,
      currency: data.currency,
      clientSecret: paymentIntent.client_secret || undefined,
      referenceNumber: data.orderId,
    };
  }

  /**
   * Bank Transfer payment
   */
  private async createBankTransferPayment(data: UnifiedPaymentRequest): Promise<UnifiedPaymentResponse> {
    // Generate bank transfer instructions
    const referenceNumber = `BT-${data.orderId}-${Date.now()}`;

    return {
      id: referenceNumber,
      method: 'bank_transfer',
      status: 'pending',
      amount: data.amount,
      currency: data.currency,
      referenceNumber,
      metadata: {
        instructions: 'Please transfer to the following account and use the reference number',
        bankName: process.env.BANK_NAME || 'Bank Name',
        accountName: process.env.BANK_ACCOUNT_NAME || 'FarmConnect Inc.',
        accountNumber: (process.env.BANK_ACCOUNT_NUMBER || '1234567890').replace(/.(?=.{4})/g, '*'),
      },
    };
  }

  /**
   * Cash on Delivery
   */
  private async createCashOnDeliveryPayment(data: UnifiedPaymentRequest): Promise<UnifiedPaymentResponse> {
    const referenceNumber = `COD-${data.orderId}-${Date.now()}`;

    return {
      id: referenceNumber,
      method: 'cash_on_delivery',
      status: 'pending',
      amount: data.amount,
      currency: data.currency,
      referenceNumber,
      metadata: {
        instructions: 'Payment will be collected upon delivery',
      },
    };
  }

  /**
   * Verify payment status
   */
  async verifyPayment(method: PaymentMethod, paymentId: string): Promise<Record<string, unknown>> {
    switch (method) {
      case 'stripe':
        return await this.stripe.paymentIntents.retrieve(paymentId);
      case 'gcash':
        return await gcashService.verifyPayment(paymentId);
      case 'paymaya':
        return await paymayaService.getCheckoutStatus(paymentId);
      default:
        throw new Error(`Payment verification not supported for ${method}`);
    }
  }

  /**
   * Refund payment
   */
  async refundPayment(method: PaymentMethod, paymentId: string, amount?: number): Promise<Record<string, unknown>> {
    switch (method) {
      case 'stripe':
        return await this.stripe.refunds.create({
          payment_intent: paymentId,
          amount: amount ? Math.round(amount * 100) : undefined,
        });
      case 'gcash':
        return await gcashService.refundPayment(paymentId, amount);
      case 'paymaya':
        return await paymayaService.refundPayment(paymentId, amount);
      default:
        throw new Error(`Refunds not supported for ${method}`);
    }
  }
}

export default new UnifiedPaymentService();
