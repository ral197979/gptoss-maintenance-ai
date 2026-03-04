import { PrismaClient } from '@prisma/client';
// import { Server as SocketServer } from 'socket.io';
// import { createClient } from 'redis';

const prisma = new PrismaClient();

export type NotificationType =
  | 'ORDER_PLACED'
  | 'ORDER_SHIPPED'
  | 'ORDER_DELIVERED'
  | 'PAYMENT_RECEIVED'
  | 'LOAN_APPROVED'
  | 'LOAN_REJECTED'
  | 'INSURANCE_CLAIM_APPROVED'
  | 'KYC_APPROVED'
  | 'KYC_REJECTED'
  | 'PRICE_ALERT'
  | 'HARVEST_REMINDER'
  | 'SYSTEM_ANNOUNCEMENT';

export interface NotificationPayload {
  type: NotificationType;
  title: string;
  message: string;
  data?: Record<string, unknown>;
  actionUrl?: string;
  priority?: 'LOW' | 'NORMAL' | 'HIGH' | 'URGENT';
}

export class NotificationService {
  // private io?: SocketServer;
  // private redisClient?: any;

  constructor() {
    // Initialize WebSocket when configured
    // this.initializeWebSocket();
    // this.initializeRedis();
  }

  /**
   * Send notification to user
   */
  async sendNotification(userId: string, payload: NotificationPayload) {
    // Save to database
    const notification = await prisma.notification.create({
      data: {
        userId,
        type: payload.type,
        title: payload.title,
        message: payload.message,
        data: payload.data,
        actionUrl: payload.actionUrl,
        priority: payload.priority || 'NORMAL',
        read: false
      }
    });

    // Send via WebSocket if user is online
    // this.sendViaWebSocket(userId, notification);

    // Send push notification if enabled
    // await this.sendPushNotification(userId, payload);

    // Send email if urgent or user preferences
    if (payload.priority === 'URGENT') {
      await this.sendEmailNotification(userId, payload);
    }

    return notification;
  }

  /**
   * Send bulk notifications
   */
  async sendBulkNotifications(
    userIds: string[],
    payload: NotificationPayload
  ) {
    const notifications = userIds.map(userId => ({
      userId,
      type: payload.type,
      title: payload.title,
      message: payload.message,
      data: payload.data,
      actionUrl: payload.actionUrl,
      priority: payload.priority || 'NORMAL',
      read: false
    }));

    await prisma.notification.createMany({
      data: notifications
    });

    // Send via WebSocket
    // userIds.forEach(userId => this.sendViaWebSocket(userId, payload));
  }

  /**
   * Get user notifications
   */
  async getUserNotifications(
    userId: string,
    options: {
      unreadOnly?: boolean;
      limit?: number;
      offset?: number;
    } = {}
  ) {
    const { unreadOnly = false, limit = 50, offset = 0 } = options;

    const where: Record<string, unknown> = { userId };
    if (unreadOnly) {
      where.read = false;
    }

    const [notifications, total, unreadCount] = await Promise.all([
      prisma.notification.findMany({
        where,
        orderBy: { createdAt: 'desc' },
        take: limit,
        skip: offset
      }),
      prisma.notification.count({ where }),
      prisma.notification.count({ where: { userId, read: false } })
    ]);

    return {
      notifications,
      total,
      unreadCount,
      hasMore: total > offset + limit
    };
  }

  /**
   * Mark notification as read
   */
  async markAsRead(notificationId: string, userId: string) {
    await prisma.notification.updateMany({
      where: {
        id: notificationId,
        userId
      },
      data: {
        read: true,
        readAt: new Date()
      }
    });
  }

  /**
   * Mark all as read
   */
  async markAllAsRead(userId: string) {
    await prisma.notification.updateMany({
      where: {
        userId,
        read: false
      },
      data: {
        read: true,
        readAt: new Date()
      }
    });
  }

  /**
   * Delete notification
   */
  async deleteNotification(notificationId: string, userId: string) {
    await prisma.notification.deleteMany({
      where: {
        id: notificationId,
        userId
      }
    });
  }

  /**
   * Get notification preferences
   */
  async getPreferences(userId: string) {
    let prefs = await prisma.notificationPreference.findUnique({
      where: { userId }
    });

    if (!prefs) {
      // Create default preferences
      prefs = await prisma.notificationPreference.create({
        data: {
          userId,
          email: true,
          push: true,
          sms: false,
          inApp: true,
          orderUpdates: true,
          loanUpdates: true,
          priceAlerts: true,
          marketing: false
        }
      });
    }

    return prefs;
  }

  /**
   * Update notification preferences
   */
  async updatePreferences(userId: string, preferences: Record<string, unknown>) {
    return await prisma.notificationPreference.upsert({
      where: { userId },
      update: preferences,
      create: {
        userId,
        ...preferences
      }
    });
  }

  /**
   * Send email notification
   */
  private async sendEmailNotification(userId: string, payload: NotificationPayload) {
    const user = await prisma.user.findUnique({
      where: { id: userId },
      select: { email: true, firstName: true }
    });

    if (!user) return;

    const prefs = await this.getPreferences(userId);
    if (!prefs.email) return;

    // Use email service
    // await emailService.send({
    //   to: user.email,
    //   subject: payload.title,
    //   template: 'notification',
    //   data: {
    //     name: user.firstName,
    //     ...payload
    //   }
    // });
  }

  /**
   * Send WebSocket notification
   */
  private sendViaWebSocket(userId: string, data: Record<string, unknown>) {
    // When WebSocket is configured
    /*
    if (this.io) {
      this.io.to(`user:${userId}`).emit('notification', data);
    }
    */
  }

  /**
   * Send push notification
   */
  private async sendPushNotification(userId: string, payload: NotificationPayload) {
    // Get push tokens for user
    const tokens = await prisma.pushToken.findMany({
      where: {
        userId,
        active: true
      }
    });

    if (tokens.length === 0) return;

    // Send via Firebase Cloud Messaging or similar
    /*
    const message = {
      notification: {
        title: payload.title,
        body: payload.message
      },
      data: payload.data,
      tokens: tokens.map(t => t.token)
    };

    await firebaseAdmin.messaging().sendMulticast(message);
    */
  }

  /**
   * Predefined notification templates
   */
  async sendOrderNotification(
    userId: string,
    orderId: string,
    status: 'PLACED' | 'SHIPPED' | 'DELIVERED'
  ) {
    const templates = {
      PLACED: {
        type: 'ORDER_PLACED' as const,
        title: 'Order Placed Successfully',
        message: `Your order #${orderId} has been placed successfully.`,
        actionUrl: `/orders/${orderId}`
      },
      SHIPPED: {
        type: 'ORDER_SHIPPED' as const,
        title: 'Order Shipped',
        message: `Your order #${orderId} has been shipped and is on its way!`,
        actionUrl: `/orders/${orderId}`
      },
      DELIVERED: {
        type: 'ORDER_DELIVERED' as const,
        title: 'Order Delivered',
        message: `Your order #${orderId} has been delivered. Enjoy your purchase!`,
        actionUrl: `/orders/${orderId}`
      }
    };

    await this.sendNotification(userId, templates[status]);
  }

  async sendLoanNotification(
    userId: string,
    loanId: string,
    approved: boolean,
    amount?: number
  ) {
    const payload: NotificationPayload = approved
      ? {
          type: 'LOAN_APPROVED',
          title: 'Loan Approved',
          message: `Congratulations! Your loan of $${amount} has been approved.`,
          actionUrl: `/fintech/loans/${loanId}`,
          priority: 'HIGH'
        }
      : {
          type: 'LOAN_REJECTED',
          title: 'Loan Application Update',
          message: 'Your loan application requires additional review.',
          actionUrl: `/fintech/loans/${loanId}`,
          priority: 'NORMAL'
        };

    await this.sendNotification(userId, payload);
  }

  async sendKYCNotification(userId: string, approved: boolean) {
    const payload: NotificationPayload = approved
      ? {
          type: 'KYC_APPROVED',
          title: 'KYC Verified ✓',
          message: 'Your identity has been verified successfully!',
          actionUrl: '/profile/kyc',
          priority: 'HIGH'
        }
      : {
          type: 'KYC_REJECTED',
          title: 'KYC Verification Failed',
          message: 'Additional information is required for verification.',
          actionUrl: '/profile/kyc',
          priority: 'HIGH'
        };

    await this.sendNotification(userId, payload);
  }

  async sendPriceAlert(userId: string, productName: string, price: number) {
    await this.sendNotification(userId, {
      type: 'PRICE_ALERT',
      title: 'Price Alert',
      message: `${productName} is now available at $${price}`,
      actionUrl: '/products',
      priority: 'NORMAL'
    });
  }

  async sendSystemAnnouncement(userIds: string[], title: string, message: string) {
    await this.sendBulkNotifications(userIds, {
      type: 'SYSTEM_ANNOUNCEMENT',
      title,
      message,
      priority: 'NORMAL'
    });
  }
}

export const notificationService = new NotificationService();
