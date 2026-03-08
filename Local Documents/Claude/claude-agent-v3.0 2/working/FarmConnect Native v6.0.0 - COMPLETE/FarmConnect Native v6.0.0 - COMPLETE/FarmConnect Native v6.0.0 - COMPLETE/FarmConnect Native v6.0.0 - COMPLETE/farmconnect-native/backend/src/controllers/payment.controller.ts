import { Request, Response } from 'express';
import { PrismaClient } from '@prisma/client';
import unifiedPaymentService, { PaymentMethod } from '../services/payments/unified-payment.service';
import gcashService from '../services/payments/gcash.service';
import paymayaService from '../services/payments/paymaya.service';

const prisma = new PrismaClient();

interface AuthRequest extends Request {
  user?: {
    userId: string;
    email: string;
    role: string;
  };
}

// @desc    Create payment with selected method
export const createPayment = async (req: AuthRequest, res: Response) => {
  try {
    const {
      method,
      amount,
      currency = 'PHP',
      orderId,
      items,
      redirectUrls,
    } = req.body;

    // Verify order exists and belongs to user
    const order = await prisma.order.findUnique({
      where: { id: orderId },
      include: {
        customer: true,
        items: {
          include: {
            product: true,
          },
        },
      },
    });

    if (!order) {
      return res.status(404).json({
        success: false,
        message: 'Order not found',
      });
    }

    if (order.customerId !== req.user!.userId) {
      return res.status(403).json({
        success: false,
        message: 'Not authorized to pay for this order',
      });
    }

    // Create payment
    const payment = await unifiedPaymentService.createPayment({
      method: method as PaymentMethod,
      amount,
      currency,
      description: `Payment for Order #${order.orderNumber}`,
      orderId: order.id,
      customer: {
        email: order.customer.email,
        firstName: order.customer.firstName,
        lastName: order.customer.lastName,
        phone: order.customer.phone || undefined,
      },
      items: order.items.map(item => ({
        name: item.product.name,
        quantity: item.quantity,
        price: Number(item.price),
      })),
      redirectUrls,
    });

    // Store payment in database
    await prisma.payment.create({
      data: {
        orderId: order.id,
        amount: order.total,
        currency,
        status: 'PENDING',
        stripePaymentId: payment.id,
        paymentMethod: method,
      },
    });

    // Update order with payment info
    await prisma.order.update({
      where: { id: order.id },
      data: {
        paymentIntentId: payment.id,
        paymentMethod: method,
      },
    });

    res.json({
      success: true,
      message: 'Payment created successfully',
      data: payment,
    });
  } catch (error: any) {
    console.error('Payment creation error:', error);
    res.status(500).json({
      success: false,
      message: error.message || 'Failed to create payment',
    });
  }
};

// @desc    Verify payment status
export const verifyPayment = async (req: AuthRequest, res: Response) => {
  try {
    const { paymentId } = req.params;

    // Get payment from database
    const payment = await prisma.payment.findFirst({
      where: { stripePaymentId: paymentId },
      include: {
        order: true,
      },
    });

    if (!payment) {
      return res.status(404).json({
        success: false,
        message: 'Payment not found',
      });
    }

    // Verify with payment provider
    const providerStatus = await unifiedPaymentService.verifyPayment(
      payment.paymentMethod as PaymentMethod,
      paymentId
    );

    res.json({
      success: true,
      data: {
        payment,
        providerStatus,
      },
    });
  } catch (error: any) {
    console.error('Payment verification error:', error);
    res.status(500).json({
      success: false,
      message: 'Failed to verify payment',
    });
  }
};

// @desc    Handle Stripe webhook
export const handleStripeWebhook = async (req: Request, res: Response) => {
  try {
    const sig = req.headers['stripe-signature'] as string;
    const stripe = require('stripe')(process.env.STRIPE_SECRET_KEY);

    let event;
    try {
      // SECURITY: Use raw body buffer for signature verification
      const rawBody = (req as Request & { rawBody?: Buffer }).rawBody;
      if (!rawBody) {
        console.error('Raw body not available for webhook signature verification');
        return res.status(500).json({
          success: false,
          message: 'Webhook processing error',
        });
      }
      event = stripe.webhooks.constructEvent(
        rawBody,
        sig,
        process.env.STRIPE_WEBHOOK_SECRET
      );
    } catch (err: any) {
      return res.status(400).json({
        success: false,
        message: 'Webhook signature verification failed',
      });
    }

    // Handle the event
    switch (event.type) {
      case 'payment_intent.succeeded':
        const paymentIntent = event.data.object;
        await handlePaymentSuccess(paymentIntent.id, 'stripe');
        break;

      case 'payment_intent.payment_failed':
        const failedPayment = event.data.object;
        await handlePaymentFailure(failedPayment.id, 'stripe');
        break;

      default:
        console.log(`Unhandled Stripe event type: ${event.type}`);
    }

    res.json({ received: true });
  } catch (error: any) {
    console.error('Stripe webhook error:', error);
    res.status(500).json({
      success: false,
      message: 'Webhook processing failed',
    });
  }
};

// @desc    Handle GCash webhook
export const handleGCashWebhook = async (req: Request, res: Response) => {
  try {
    const signature = req.headers['x-gcash-signature'] as string;
    const isValid = await gcashService.handleWebhook(req.body, signature);

    if (!isValid) {
      return res.status(400).json({
        success: false,
        message: 'Invalid webhook signature',
      });
    }

    const paymentId = req.body.data.id;
    const status = req.body.data.attributes.status;

    if (status === 'success') {
      await handlePaymentSuccess(paymentId, 'gcash');
    } else if (status === 'failed') {
      await handlePaymentFailure(paymentId, 'gcash');
    }

    res.json({ received: true });
  } catch (error: any) {
    console.error('GCash webhook error:', error);
    res.status(500).json({
      success: false,
      message: 'Webhook processing failed',
    });
  }
};

// @desc    Handle PayMaya webhook
export const handlePayMayaWebhook = async (req: Request, res: Response) => {
  try {
    const isValid = await paymayaService.handleWebhook(req.body);

    if (!isValid) {
      return res.status(400).json({
        success: false,
        message: 'Invalid webhook',
      });
    }

    const eventType = req.body.name;
    const paymentId = req.body.id;

    if (eventType === 'PAYMENT_SUCCESS') {
      await handlePaymentSuccess(paymentId, 'paymaya');
    } else if (eventType === 'PAYMENT_FAILED') {
      await handlePaymentFailure(paymentId, 'paymaya');
    }

    res.json({ received: true });
  } catch (error: any) {
    console.error('PayMaya webhook error:', error);
    res.status(500).json({
      success: false,
      message: 'Webhook processing failed',
    });
  }
};

// @desc    Refund a payment
export const refundPayment = async (req: AuthRequest, res: Response) => {
  try {
    const { paymentId } = req.params;
    const { amount } = req.body;

    // Get payment from database
    const payment = await prisma.payment.findFirst({
      where: { stripePaymentId: paymentId },
    });

    if (!payment) {
      return res.status(404).json({
        success: false,
        message: 'Payment not found',
      });
    }

    // Process refund
    const refund = await unifiedPaymentService.refundPayment(
      payment.paymentMethod as PaymentMethod,
      paymentId,
      amount
    );

    // Update payment status
    await prisma.payment.update({
      where: { id: payment.id },
      data: { status: 'REFUNDED' },
    });

    res.json({
      success: true,
      message: 'Refund processed successfully',
      data: refund,
    });
  } catch (error: any) {
    console.error('Refund error:', error);
    res.status(500).json({
      success: false,
      message: 'Failed to process refund',
    });
  }
};

// Helper: Handle successful payment
async function handlePaymentSuccess(paymentId: string, method: string) {
  const payment = await prisma.payment.findFirst({
    where: { stripePaymentId: paymentId },
  });

  if (payment) {
    await prisma.payment.update({
      where: { id: payment.id },
      data: { status: 'SUCCEEDED' },
    });

    await prisma.order.update({
      where: { id: payment.orderId },
      data: { status: 'CONFIRMED' },
    });

    console.log(`Payment ${paymentId} (${method}) succeeded`);
  }
}

// Helper: Handle failed payment
async function handlePaymentFailure(paymentId: string, method: string) {
  const payment = await prisma.payment.findFirst({
    where: { stripePaymentId: paymentId },
  });

  if (payment) {
    await prisma.payment.update({
      where: { id: payment.id },
      data: { status: 'FAILED' },
    });

    console.log(`Payment ${paymentId} (${method}) failed`);
  }
}
