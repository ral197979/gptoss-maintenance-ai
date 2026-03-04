import { Request, Response } from 'express';
import crypto from 'crypto';
import prisma from '../lib/prisma';
import { sendOrderConfirmation } from '../services/email.service';
import logger from '../utils/logger';

interface AuthRequest extends Request {
  user?: {
    userId: string;
    email: string;
    role: string;
  };
}

export class OrderController {
  /**
   * Create new order
   * POST /api/orders
   */
  async createOrder(req: AuthRequest, res: Response) {
    try {
      const customerId = req.user?.userId;
      const {
        items,
        shippingAddress,
        paymentMethod,
        notes
      } = req.body;

      // Validate input
      if (!items || !Array.isArray(items) || items.length === 0) {
        return res.status(400).json({
          success: false,
          error: 'Order items are required'
        });
      }

      if (!shippingAddress) {
        return res.status(400).json({
          success: false,
          error: 'Shipping address is required'
        });
      }

      // Calculate totals
      let subtotal = 0;
      const orderItems = [];

      for (const item of items) {
        if (!item.productId || typeof item.productId !== 'string') {
          return res.status(400).json({
            success: false,
            error: 'Each item must have a valid productId'
          });
        }

        const parsedQuantity = parseInt(item.quantity, 10);
        if (isNaN(parsedQuantity) || parsedQuantity < 1) {
          return res.status(400).json({
            success: false,
            error: 'Each item must have a valid quantity (at least 1)'
          });
        }

        const product = await prisma.product.findUnique({
          where: { id: item.productId }
        });

        if (!product) {
          return res.status(404).json({
            success: false,
            error: `Product ${item.productId} not found`
          });
        }

        if (!product.isActive) {
          return res.status(400).json({
            success: false,
            error: `Product ${product.name} is not available`
          });
        }

        if (product.stock < parsedQuantity) {
          return res.status(400).json({
            success: false,
            error: `Insufficient stock for ${product.name}`
          });
        }

        const itemSubtotal = Number(product.price) * parsedQuantity;
        subtotal += itemSubtotal;

        orderItems.push({
          productId: product.id,
          quantity: parsedQuantity,
          price: product.price,
          subtotal: itemSubtotal
        });
      }

      // Calculate tax and shipping (simplified)
      const tax = subtotal * 0.08; // 8% tax
      const shippingCost = subtotal > 50 ? 0 : 10; // Free shipping over $50
      const total = subtotal + tax + shippingCost;

      // Generate order number
      const orderNumber = `ORD-${Date.now()}-${crypto.randomBytes(5).toString('hex').toUpperCase()}`;

      // Create order
      const order = await prisma.order.create({
        data: {
          orderNumber,
          customerId: customerId!,
          status: 'PENDING',
          subtotal,
          tax,
          shippingCost,
          total,
          paymentMethod,
          shippingAddress,
          notes,
          items: {
            create: orderItems
          }
        },
        include: {
          items: {
            include: {
              product: {
                select: {
                  id: true,
                  name: true,
                  images: true,
                  unit: true
                }
              }
            }
          },
          customer: {
            select: {
              id: true,
              email: true,
              firstName: true,
              lastName: true
            }
          }
        }
      });

      // Update product stock
      for (const item of orderItems) {
        await prisma.product.update({
          where: { id: item.productId },
          data: {
            stock: {
              decrement: item.quantity
            }
          }
        });
      }

      // Send confirmation email
      try {
        await sendOrderConfirmation(
          order.customer.email,
          `${order.customer.firstName} ${order.customer.lastName}`,
          order.orderNumber,
          Number(order.total)
        );
      } catch (emailError) {
        logger.error('Failed to send order confirmation email:', emailError);
      }

      res.status(201).json({
        success: true,
        message: 'Order created successfully',
        data: { order }
      });

    } catch (error) {
      logger.error('Create order error:', error);
      res.status(500).json({
        success: false,
        error: 'Failed to create order'
      });
    }
  }

  /**
   * Get all orders for user
   * GET /api/orders
   */
  async getOrders(req: AuthRequest, res: Response) {
    try {
      const userId = req.user?.userId;
      const { status, page = 1, limit = 10 } = req.query;

      const pageNum = Math.max(1, parseInt(String(page), 10) || 1);
      const limitNum = Math.min(100, Math.max(1, parseInt(String(limit), 10) || 10));
      const skip = (pageNum - 1) * limitNum;

      // Build where clause
      const where: Record<string, unknown> = {};

      // Check user role
      const user = await prisma.user.findUnique({
        where: { id: userId }
      });

      if (user?.role === 'CUSTOMER') {
        where.customerId = userId;
      } else if (user?.role === 'FARMER') {
        // For farmers, show orders containing their products
        where.items = {
          some: {
            product: {
              farmerId: userId
            }
          }
        };
      }
      // Admin can see all orders

      if (status) {
        where.status = status;
      }

      // Get orders
      const [orders, total] = await Promise.all([
        prisma.order.findMany({
          where,
          include: {
            items: {
              include: {
                product: {
                  select: {
                    id: true,
                    name: true,
                    images: true,
                    unit: true,
                    farmer: {
                      select: {
                        id: true,
                        firstName: true,
                        lastName: true
                      }
                    }
                  }
                }
              }
            },
            customer: {
              select: {
                id: true,
                firstName: true,
                lastName: true,
                email: true
              }
            }
          },
          skip,
          take: limitNum,
          orderBy: {
            createdAt: 'desc'
          }
        }),
        prisma.order.count({ where })
      ]);

      res.json({
        success: true,
        data: {
          orders,
          pagination: {
            page: pageNum,
            limit: limitNum,
            total,
            pages: Math.ceil(total / limitNum)
          }
        }
      });

    } catch (error) {
      logger.error('Get orders error:', error);
      res.status(500).json({
        success: false,
        error: 'Failed to fetch orders'
      });
    }
  }

  /**
   * Get single order
   * GET /api/orders/:id
   */
  async getOrder(req: AuthRequest, res: Response) {
    try {
      const { id } = req.params;
      const userId = req.user?.userId;

      const order = await prisma.order.findUnique({
        where: { id },
        include: {
          items: {
            include: {
              product: {
                select: {
                  id: true,
                  name: true,
                  description: true,
                  images: true,
                  unit: true,
                  farmer: {
                    select: {
                      id: true,
                      firstName: true,
                      lastName: true,
                      email: true,
                      phone: true
                    }
                  }
                }
              }
            }
          },
          customer: {
            select: {
              id: true,
              firstName: true,
              lastName: true,
              email: true,
              phone: true
            }
          },
          payment: true
        }
      });

      if (!order) {
        return res.status(404).json({
          success: false,
          error: 'Order not found'
        });
      }

      // Check authorization
      const user = await prisma.user.findUnique({
        where: { id: userId }
      });

      const isCustomer = order.customerId === userId;
      const isFarmer = order.items.some(item => item.product.farmer.id === userId);
      const isAdmin = user?.role === 'ADMIN';

      if (!isCustomer && !isFarmer && !isAdmin) {
        return res.status(403).json({
          success: false,
          error: 'Not authorized to view this order'
        });
      }

      res.json({
        success: true,
        data: { order }
      });

    } catch (error) {
      logger.error('Get order error:', error);
      res.status(500).json({
        success: false,
        error: 'Failed to fetch order'
      });
    }
  }

  /**
   * Update order status
   * PATCH /api/orders/:id/status
   */
  async updateOrderStatus(req: AuthRequest, res: Response) {
    try {
      const { id } = req.params;
      const { status } = req.body;
      const userId = req.user?.userId;

      // Validate status
      const validStatuses = ['PENDING', 'CONFIRMED', 'PROCESSING', 'SHIPPED', 'DELIVERED', 'CANCELLED', 'REFUNDED'];
      if (!validStatuses.includes(status)) {
        return res.status(400).json({
          success: false,
          error: 'Invalid order status'
        });
      }

      // Check order exists
      const order = await prisma.order.findUnique({
        where: { id },
        include: {
          items: {
            include: {
              product: {
                select: {
                  farmerId: true
                }
              }
            }
          }
        }
      });

      if (!order) {
        return res.status(404).json({
          success: false,
          error: 'Order not found'
        });
      }

      // Check authorization
      const user = await prisma.user.findUnique({
        where: { id: userId }
      });

      const isFarmer = order.items.some(item => item.product.farmerId === userId);
      const isAdmin = user?.role === 'ADMIN';
      const isCustomer = order.customerId === userId;

      // Customers can only cancel
      if (isCustomer && status !== 'CANCELLED') {
        return res.status(403).json({
          success: false,
          error: 'Customers can only cancel orders'
        });
      }

      if (!isFarmer && !isAdmin && !(isCustomer && status === 'CANCELLED')) {
        return res.status(403).json({
          success: false,
          error: 'Not authorized to update this order'
        });
      }

      // Update order
      const updatedOrder = await prisma.order.update({
        where: { id },
        data: { status },
        include: {
          items: {
            include: {
              product: true
            }
          },
          customer: true
        }
      });

      // If cancelled, restore stock
      if (status === 'CANCELLED' && order.status !== 'CANCELLED') {
        for (const item of order.items) {
          await prisma.product.update({
            where: { id: item.productId },
            data: {
              stock: {
                increment: item.quantity
              }
            }
          });
        }
      }

      res.json({
        success: true,
        message: 'Order status updated successfully',
        data: { order: updatedOrder }
      });

    } catch (error) {
      logger.error('Update order status error:', error);
      res.status(500).json({
        success: false,
        error: 'Failed to update order status'
      });
    }
  }

  /**
   * Cancel order
   * POST /api/orders/:id/cancel
   */
  async cancelOrder(req: AuthRequest, res: Response) {
    try {
      const { id } = req.params;
      const userId = req.user?.userId;

      // Check order exists
      const order = await prisma.order.findUnique({
        where: { id },
        include: {
          items: {
            include: {
              product: true
            }
          }
        }
      });

      if (!order) {
        return res.status(404).json({
          success: false,
          error: 'Order not found'
        });
      }

      // Only customer can cancel their own order
      if (order.customerId !== userId) {
        return res.status(403).json({
          success: false,
          error: 'Not authorized to cancel this order'
        });
      }

      // Can only cancel if not already shipped
      if (['SHIPPED', 'DELIVERED'].includes(order.status)) {
        return res.status(400).json({
          success: false,
          error: 'Cannot cancel order that has been shipped or delivered'
        });
      }

      // Update order status
      const updatedOrder = await prisma.order.update({
        where: { id },
        data: { status: 'CANCELLED' }
      });

      // Restore stock
      for (const item of order.items) {
        await prisma.product.update({
          where: { id: item.productId },
          data: {
            stock: {
              increment: item.quantity
            }
          }
        });
      }

      res.json({
        success: true,
        message: 'Order cancelled successfully',
        data: { order: updatedOrder }
      });

    } catch (error) {
      logger.error('Cancel order error:', error);
      res.status(500).json({
        success: false,
        error: 'Failed to cancel order'
      });
    }
  }
}

export const orderController = new OrderController();
