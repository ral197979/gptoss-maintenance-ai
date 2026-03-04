import { Router } from 'express';
import { authenticate } from '../middleware/auth.middleware';
import { orderController } from '../controllers/order.controller';

const router = Router();

// POST /api/orders - Create new order
router.post('/', authenticate, orderController.createOrder.bind(orderController));

// GET /api/orders - Get user orders
router.get('/', authenticate, orderController.getOrders.bind(orderController));

// GET /api/orders/:id - Get order details
router.get('/:id', authenticate, orderController.getOrder.bind(orderController));

// PATCH /api/orders/:id/status - Update order status
router.patch('/:id/status', authenticate, orderController.updateOrderStatus.bind(orderController));

// POST /api/orders/:id/cancel - Cancel order
router.post('/:id/cancel', authenticate, orderController.cancelOrder.bind(orderController));

export default router;
