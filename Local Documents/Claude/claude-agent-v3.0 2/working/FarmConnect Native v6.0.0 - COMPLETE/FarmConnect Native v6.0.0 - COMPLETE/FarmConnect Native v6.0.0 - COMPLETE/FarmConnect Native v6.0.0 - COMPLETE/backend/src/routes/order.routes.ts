import { Router } from 'express';
import { body, param } from 'express-validator';
import { authenticate } from '../middleware/auth.middleware';
import { validate } from '../middleware/validate.middleware';
import { orderController } from '../controllers/order.controller';

const router = Router();

const createOrderValidation = [
  body('items').isArray({ min: 1, max: 50 }).withMessage('Items must be an array (1-50 items)'),
  body('items.*.productId').isString().notEmpty().withMessage('Each item requires a productId'),
  body('items.*.quantity').isInt({ min: 1, max: 10000 }).withMessage('Quantity must be 1-10000'),
  body('shippingAddress').isObject().withMessage('Shipping address is required'),
  body('notes').optional().isString().isLength({ max: 1000 }).withMessage('Notes max 1000 chars'),
];

// POST /api/orders - Create new order
router.post('/', authenticate, createOrderValidation, validate, orderController.createOrder.bind(orderController));

// GET /api/orders - Get user orders
router.get('/', authenticate, orderController.getOrders.bind(orderController));

// GET /api/orders/:id - Get order details
router.get('/:id', authenticate, orderController.getOrder.bind(orderController));

// PATCH /api/orders/:id/status - Update order status
router.patch('/:id/status', authenticate, orderController.updateOrderStatus.bind(orderController));

// POST /api/orders/:id/cancel - Cancel order
router.post('/:id/cancel', authenticate, orderController.cancelOrder.bind(orderController));

export default router;
