// Subscription & Recurring Orders Service
import prisma from '@/lib/prisma';
import { addDays, addWeeks, addMonths, isBefore } from 'date-fns';
import logger from '../utils/logger';

interface SubscriptionPlan {
  id: string;
  name: string;
  description: string;
  price: number;
  currency: string;
  interval: 'daily' | 'weekly' | 'biweekly' | 'monthly';
  productIds: string[];
  discount: number; // percentage
}

interface RecurringOrder {
  id: string;
  userId: string;
  subscriptionId?: string;
  items: Array<{
    productId: string;
    quantity: number;
  }>;
  frequency: 'daily' | 'weekly' | 'biweekly' | 'monthly';
  nextDeliveryDate: Date;
  status: 'active' | 'paused' | 'cancelled';
  discount: number;
  shippingAddressId: string;
  paymentMethodId: string;
}

interface SubscriptionWithPlan {
  userId: string;
  planId: string;
  paymentMethodId: string;
  shippingAddressId?: string;
  currentPeriodStart: Date;
  plan: {
    productIds: string[];
    interval: 'daily' | 'weekly' | 'biweekly' | 'monthly';
    discount: number;
  };
}

interface SubscriptionAnalytics {
  total: number;
  active: number;
  paused: number;
  cancelled: number;
  activeRate: number;
}

class SubscriptionService {
  /**
   * Create subscription plan
   */
  async createSubscriptionPlan(data: Omit<SubscriptionPlan, 'id'>): Promise<SubscriptionPlan> {
    const plan = await prisma.subscriptionPlan.create({
      data: {
        name: data.name,
        description: data.description,
        price: data.price,
        currency: data.currency,
        interval: data.interval,
        productIds: data.productIds,
        discount: data.discount,
        isActive: true,
      },
    });

    return plan as SubscriptionPlan;
  }

  /**
   * Subscribe user to plan
   */
  async subscribe(
    userId: string,
    planId: string,
    paymentMethodId: string,
    startDate?: Date
  ): Promise<Record<string, unknown>> {
    const plan = await prisma.subscriptionPlan.findUnique({
      where: { id: planId },
    });

    if (!plan) {
      throw new Error('Subscription plan not found');
    }

    const nextBillingDate = startDate || this.calculateNextBillingDate(new Date(), plan.interval);

    const subscription = await prisma.subscription.create({
      data: {
        userId,
        planId,
        paymentMethodId,
        status: 'active',
        currentPeriodStart: new Date(),
        currentPeriodEnd: nextBillingDate,
        nextBillingDate,
        discount: plan.discount,
      },
      include: {
        plan: true,
      },
    });

    // Create first recurring order
    await this.createRecurringOrderFromSubscription(subscription);

    return subscription;
  }

  /**
   * Create standalone recurring order (not tied to subscription)
   */
  async createRecurringOrder(data: {
    userId: string;
    items: Array<{ productId: string; quantity: number }>;
    frequency: 'daily' | 'weekly' | 'biweekly' | 'monthly';
    startDate?: Date;
    shippingAddressId: string;
    paymentMethodId: string;
    discount?: number;
  }): Promise<Record<string, unknown>> {
    const nextDeliveryDate = this.calculateNextBillingDate(
      data.startDate || new Date(),
      data.frequency
    );

    const recurringOrder = await prisma.recurringOrder.create({
      data: {
        userId: data.userId,
        items: data.items,
        frequency: data.frequency,
        nextDeliveryDate,
        status: 'active',
        shippingAddressId: data.shippingAddressId,
        paymentMethodId: data.paymentMethodId,
        discount: data.discount || 0,
      },
    });

    return recurringOrder;
  }

  /**
   * Process due recurring orders (run as cron job)
   */
  async processDueRecurringOrders(): Promise<void> {
    const now = new Date();

    // Get all active recurring orders due for processing
    const dueOrders = await prisma.recurringOrder.findMany({
      where: {
        status: 'active',
        nextDeliveryDate: {
          lte: now,
        },
      },
      include: {
        user: true,
      },
    });

    logger.info(`Processing ${dueOrders.length} due recurring orders`);

    for (const recurringOrder of dueOrders) {
      try {
        await this.processRecurringOrder(recurringOrder);
      } catch (error) {
        logger.error(`Failed to process recurring order ${recurringOrder.id}:`, error);
        // Log error but continue processing other orders
        await this.handleFailedRecurringOrder(recurringOrder.id, error);
      }
    }
  }

  /**
   * Process single recurring order
   */
  private async processRecurringOrder(recurringOrder: RecurringOrder): Promise<void> {
    // Calculate order total
    const items = recurringOrder.items as Array<{ productId: string; quantity: number }>;
    let subtotal = 0;

    const orderItems = [];

    for (const item of items) {
      const product = await prisma.product.findUnique({
        where: { id: item.productId },
      });

      if (!product) {
        throw new Error(`Product ${item.productId} not found`);
      }

      if (product.stock < item.quantity) {
        throw new Error(`Insufficient stock for product ${product.name}`);
      }

      const itemTotal = Number(product.price) * item.quantity;
      subtotal += itemTotal;

      orderItems.push({
        productId: item.productId,
        quantity: item.quantity,
        price: product.price,
      });
    }

    // Apply discount
    const discount = (subtotal * recurringOrder.discount) / 100;
    const total = subtotal - discount;

    // Create order
    const order = await prisma.order.create({
      data: {
        userId: recurringOrder.userId,
        items: orderItems,
        subtotal,
        discount,
        total,
        status: 'pending',
        paymentMethod: 'subscription',
        paymentStatus: 'pending',
        shippingAddressId: recurringOrder.shippingAddressId,
        recurringOrderId: recurringOrder.id,
        isRecurring: true,
      },
    });

    // Process payment
    await this.processSubscriptionPayment(recurringOrder.paymentMethodId, total);

    // Update product stock
    for (const item of orderItems) {
      await prisma.product.update({
        where: { id: item.productId },
        data: {
          stock: {
            decrement: item.quantity,
          },
        },
      });
    }

    // Update recurring order next delivery date
    const nextDeliveryDate = this.calculateNextBillingDate(
      recurringOrder.nextDeliveryDate,
      recurringOrder.frequency
    );

    await prisma.recurringOrder.update({
      where: { id: recurringOrder.id },
      data: {
        nextDeliveryDate,
        lastProcessedAt: new Date(),
        ordersCount: {
          increment: 1,
        },
      },
    });

    // Update order status to confirmed
    await prisma.order.update({
      where: { id: order.id },
      data: {
        status: 'confirmed',
        paymentStatus: 'paid',
      },
    });

    logger.info(`Processed recurring order ${recurringOrder.id} -> Order ${order.id}`);
  }

  /**
   * Create recurring order from subscription
   */
  private async createRecurringOrderFromSubscription(subscription: SubscriptionWithPlan): Promise<void> {
    const plan = subscription.plan;
    const items = plan.productIds.map((productId: string) => ({
      productId,
      quantity: 1, // Default quantity, can be customized
    }));

    await this.createRecurringOrder({
      userId: subscription.userId,
      items,
      frequency: plan.interval,
      startDate: subscription.currentPeriodStart,
      shippingAddressId: subscription.shippingAddressId || '',
      paymentMethodId: subscription.paymentMethodId,
      discount: plan.discount,
    });
  }

  /**
   * Pause subscription/recurring order
   */
  async pauseRecurringOrder(orderId: string, userId: string): Promise<void> {
    await prisma.recurringOrder.update({
      where: {
        id: orderId,
        userId,
      },
      data: {
        status: 'paused',
        pausedAt: new Date(),
      },
    });
  }

  /**
   * Resume subscription/recurring order
   */
  async resumeRecurringOrder(orderId: string, userId: string): Promise<void> {
    const recurringOrder = await prisma.recurringOrder.findUnique({
      where: { id: orderId },
    });

    if (!recurringOrder) {
      throw new Error('Recurring order not found');
    }

    const nextDeliveryDate = this.calculateNextBillingDate(new Date(), recurringOrder.frequency);

    await prisma.recurringOrder.update({
      where: {
        id: orderId,
        userId,
      },
      data: {
        status: 'active',
        nextDeliveryDate,
        pausedAt: null,
      },
    });
  }

  /**
   * Cancel subscription/recurring order
   */
  async cancelRecurringOrder(orderId: string, userId: string): Promise<void> {
    await prisma.recurringOrder.update({
      where: {
        id: orderId,
        userId,
      },
      data: {
        status: 'cancelled',
        cancelledAt: new Date(),
      },
    });
  }

  /**
   * Update recurring order items
   */
  async updateRecurringOrderItems(
    orderId: string,
    userId: string,
    items: Array<{ productId: string; quantity: number }>
  ): Promise<void> {
    await prisma.recurringOrder.update({
      where: {
        id: orderId,
        userId,
      },
      data: {
        items,
      },
    });
  }

  /**
   * Get user's recurring orders
   */
  async getUserRecurringOrders(userId: string): Promise<Record<string, unknown>[]> {
    return await prisma.recurringOrder.findMany({
      where: { userId },
      include: {
        orders: {
          orderBy: { createdAt: 'desc' },
          take: 5,
        },
      },
      orderBy: { createdAt: 'desc' },
    });
  }

  /**
   * Calculate next billing date based on interval
   */
  private calculateNextBillingDate(
    currentDate: Date,
    interval: 'daily' | 'weekly' | 'biweekly' | 'monthly'
  ): Date {
    switch (interval) {
      case 'daily':
        return addDays(currentDate, 1);
      case 'weekly':
        return addWeeks(currentDate, 1);
      case 'biweekly':
        return addWeeks(currentDate, 2);
      case 'monthly':
        return addMonths(currentDate, 1);
      default:
        return addWeeks(currentDate, 1);
    }
  }

  /**
   * Process payment for subscription
   */
  private async processSubscriptionPayment(paymentMethodId: string, amount: number): Promise<void> {
    // This would integrate with actual payment processor
    // For now, we'll simulate successful payment
    logger.info(`Processing subscription payment: $${amount}`);
    
    // In production, call payment gateway API here
    // const paymentResult = await paymentGateway.charge(paymentMethodId, amount);
    
    return Promise.resolve();
  }

  /**
   * Handle failed recurring order
   */
  private async handleFailedRecurringOrder(orderId: string, error: unknown): Promise<void> {
    await prisma.recurringOrder.update({
      where: { id: orderId },
      data: {
        failedAttempts: {
          increment: 1,
        },
        lastError: error instanceof Error ? error.message : String(error),
      },
    });

    // If too many failures, pause the subscription
    const recurringOrder = await prisma.recurringOrder.findUnique({
      where: { id: orderId },
    });

    if (recurringOrder && recurringOrder.failedAttempts >= 3) {
      await this.pauseRecurringOrder(orderId, recurringOrder.userId);
      
      // Notify user
      await prisma.notification.create({
        data: {
          userId: recurringOrder.userId,
          type: 'subscription_failed',
          title: 'Recurring Order Paused',
          message: 'Your recurring order has been paused due to multiple failed attempts. Please update your payment method.',
        },
      });
    }
  }

  /**
   * Get subscription analytics
   */
  async getSubscriptionAnalytics(userId?: string): Promise<SubscriptionAnalytics> {
    const where = userId ? { userId } : {};

    const [total, active, paused, cancelled] = await Promise.all([
      prisma.recurringOrder.count({ where }),
      prisma.recurringOrder.count({ where: { ...where, status: 'active' } }),
      prisma.recurringOrder.count({ where: { ...where, status: 'paused' } }),
      prisma.recurringOrder.count({ where: { ...where, status: 'cancelled' } }),
    ]);

    return {
      total,
      active,
      paused,
      cancelled,
      activeRate: total > 0 ? (active / total) * 100 : 0,
    };
  }
}

export default new SubscriptionService();
