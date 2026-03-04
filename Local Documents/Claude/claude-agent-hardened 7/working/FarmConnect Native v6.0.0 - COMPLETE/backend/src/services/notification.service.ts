import prisma from '../lib/prisma';
import { sendEmail, sendHarvestAlert } from './email.service';
import { sendSMS } from './sms.service';
import logger from '../utils/logger';

interface NotificationData {
  userId: string;
  type: 'email' | 'sms' | 'push' | 'all';
  subject: string;
  message: string;
  data?: Record<string, unknown>;
}

export class NotificationService {
  /**
   * Send notification to user
   */
  async send(notificationData: NotificationData): Promise<boolean> {
    const { userId, type, subject, message, data } = notificationData;

    try {
      // Get user details
      const user = await prisma.user.findUnique({
        where: { id: userId },
        select: {
          email: true,
          phone: true,
          firstName: true,
          lastName: true
        }
      });

      if (!user) {
        logger.error('User not found:', userId);
        return false;
      }

      let emailSent = false;
      let smsSent = false;

      // Send email
      if (type === 'email' || type === 'all') {
        try {
          await sendEmail({
            to: user.email,
            subject,
            text: message,
            html: `<p>${message}</p>`
          });
          emailSent = true;

          // Log email notification
          await prisma.notification.create({
            data: {
              userId,
              type: 'email',
              subject,
              message,
              data,
              status: 'SENT',
              sentAt: new Date()
            }
          });
        } catch (error) {
          logger.error('Email notification failed:', error);
          await prisma.notification.create({
            data: {
              userId,
              type: 'email',
              subject,
              message,
              data,
              status: 'FAILED',
              error: error instanceof Error ? error.message : 'Unknown error'
            }
          });
        }
      }

      // Send SMS
      if ((type === 'sms' || type === 'all') && user.phone) {
        try {
          await sendSMS(user.phone, message);
          smsSent = true;

          // Log SMS notification
          await prisma.notification.create({
            data: {
              userId,
              type: 'sms',
              subject,
              message,
              data,
              status: 'SENT',
              sentAt: new Date()
            }
          });
        } catch (error) {
          logger.error('SMS notification failed:', error);
          await prisma.notification.create({
            data: {
              userId,
              type: 'sms',
              subject,
              message,
              data,
              status: 'FAILED',
              error: error instanceof Error ? error.message : 'Unknown error'
            }
          });
        }
      }

      return emailSent || smsSent;
    } catch (error) {
      logger.error('Notification service error:', error);
      return false;
    }
  }

  /**
   * Send order confirmation notification
   */
  async sendOrderConfirmation(userId: string, orderId: string, orderNumber: string, total: number) {
    const user = await prisma.user.findUnique({
      where: { id: userId },
      select: { email: true, firstName: true, phone: true }
    });

    if (!user) return false;

    const subject = `Order Confirmation - #${orderNumber}`;
    const message = `Hello ${user.firstName}, your order #${orderNumber} for $${total.toFixed(2)} has been confirmed!`;

    return this.send({
      userId,
      type: 'all',
      subject,
      message,
      data: { orderId, orderNumber, total }
    });
  }

  /**
   * Send harvest alert notification
   */
  async sendHarvestAlertNotification(userId: string, alertType: string, alertTitle: string, alertMessage: string) {
    const user = await prisma.user.findUnique({
      where: { id: userId },
      select: { email: true, firstName: true, phone: true }
    });

    if (!user) return false;

    // Send email with better formatting
    try {
      await sendHarvestAlert(user.email, user.firstName, alertTitle, alertMessage);
    } catch (error) {
      logger.error('Failed to send harvest alert email:', error);
    }

    // Send SMS for urgent alerts
    if (alertType === 'URGENT' || alertType === 'PRICE_SPIKE' || alertType === 'BEST_TIME_SELL') {
      const smsMessage = `${alertTitle}: ${alertMessage.substring(0, 100)}`;
      try {
        if (user.phone) {
          await sendSMS(user.phone, smsMessage);
        }
      } catch (error) {
        logger.error('Failed to send harvest alert SMS:', error);
      }
    }

    return true;
  }

  /**
   * Send order status update notification
   */
  async sendOrderStatusUpdate(userId: string, orderNumber: string, oldStatus: string, newStatus: string) {
    const statusMessages: { [key: string]: string } = {
      'CONFIRMED': 'Your order has been confirmed and is being prepared.',
      'PROCESSING': 'Your order is being processed.',
      'SHIPPED': 'Your order has been shipped and is on its way!',
      'DELIVERED': 'Your order has been delivered. Enjoy your fresh produce!',
      'CANCELLED': 'Your order has been cancelled.',
      'REFUNDED': 'Your order has been refunded.'
    };

    const subject = `Order ${orderNumber} - ${newStatus}`;
    const message = statusMessages[newStatus] || `Your order status has been updated to ${newStatus}`;

    return this.send({
      userId,
      type: 'all',
      subject,
      message,
      data: { orderNumber, oldStatus, newStatus }
    });
  }

  /**
   * Send aggregation group invitation
   */
  async sendAggregationInvite(userId: string, groupName: string, cropType: string, priceIncrease: number) {
    const subject = 'Join Collective Bargaining Group';
    const message = `You've been invited to join "${groupName}" for ${cropType}. Expected price increase: ${priceIncrease}%`;

    return this.send({
      userId,
      type: 'all',
      subject,
      message,
      data: { groupName, cropType, priceIncrease }
    });
  }

  /**
   * Get user's notifications
   */
  async getUserNotifications(userId: string, limit: number = 20) {
    return prisma.notification.findMany({
      where: { userId },
      orderBy: { createdAt: 'desc' },
      take: limit
    });
  }

  /**
   * Get notification statistics
   */
  async getStats(userId: string) {
    const [total, sent, failed, pending] = await Promise.all([
      prisma.notification.count({ where: { userId } }),
      prisma.notification.count({ where: { userId, status: 'SENT' } }),
      prisma.notification.count({ where: { userId, status: 'FAILED' } }),
      prisma.notification.count({ where: { userId, status: 'PENDING' } })
    ]);

    return { total, sent, failed, pending };
  }
}

export const notificationService = new NotificationService();
