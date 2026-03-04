import { Router } from 'express';
import { body } from 'express-validator';
import { authenticate } from '../middleware/auth.middleware';
import { validate } from '../middleware/validate.middleware';
import {
  createPayment,
  verifyPayment,
  handleStripeWebhook,
  handleGCashWebhook,
  handlePayMayaWebhook,
  refundPayment,
} from '../controllers/payment.controller';

const router = Router();

// Payment creation validation
const createPaymentValidation = [
  body('method')
    .isIn(['stripe', 'gcash', 'paymaya', 'grabpay', 'alipay', 'wechatpay', 'bank_transfer', 'cash_on_delivery'])
    .withMessage('Invalid payment method'),
  body('amount').isFloat({ min: 0.01 }).withMessage('Amount must be greater than 0'),
  body('currency').optional().isString().withMessage('Invalid currency'),
  body('orderId').notEmpty().withMessage('Order ID is required'),
];

// @route   POST /api/payments/create
// @desc    Create payment with selected method
// @access  Private
router.post('/create', authenticate, createPaymentValidation, validate, createPayment);

// @route   GET /api/payments/verify/:paymentId
// @desc    Verify payment status
// @access  Private
router.get('/verify/:paymentId', authenticate, verifyPayment);

// @route   POST /api/payments/refund/:paymentId
// @desc    Refund a payment
// @access  Private (Admin only - add authorization middleware)
router.post('/refund/:paymentId', authenticate, refundPayment);

// @route   POST /api/payments/webhook/stripe
// @desc    Stripe webhook handler
// @access  Public (verified by signature)
router.post('/webhook/stripe', handleStripeWebhook);

// @route   POST /api/payments/webhook/gcash
// @desc    GCash webhook handler
// @access  Public (verified by signature)
router.post('/webhook/gcash', handleGCashWebhook);

// @route   POST /api/payments/webhook/paymaya
// @desc    PayMaya webhook handler
// @access  Public (verified by signature)
router.post('/webhook/paymaya', handlePayMayaWebhook);

export default router;
