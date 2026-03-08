// Real-time WebSocket Service
import { Server as SocketIOServer, Socket } from 'socket.io';
import { Server as HTTPServer } from 'http';
import jwt from 'jsonwebtoken';
import prisma from '@/lib/prisma';
import logger from '../utils/logger';

type AuthSocket = Socket & {
  userId: string;
  role: string;
  farmId?: string;
};

interface ChatMessageData {
  chatId: string;
  message: string;
  recipientId: string;
}

interface AuctionBidData {
  auctionId: string;
  amount: number;
}

interface QueuedNotification {
  type: string;
  title: string;
  body: string;
  data?: Record<string, unknown>;
}

class WebSocketService {
  private io: SocketIOServer | null = null;
  private userSockets: Map<string, string[]> = new Map(); // userId -> socketIds[]

  /**
   * Initialize WebSocket server
   */
  initialize(httpServer: HTTPServer): SocketIOServer {
    this.io = new SocketIOServer(httpServer, {
      cors: {
        origin: process.env.FRONTEND_URL || 'http://localhost:3000',
        credentials: true,
      },
      pingTimeout: 60000,
      pingInterval: 25000,
    });

    // Authentication middleware
    this.io.use(async (socket, next) => {
      try {
        const token = socket.handshake.auth.token;
        
        if (!token) {
          return next(new Error('Authentication error'));
        }

        // SECURITY: Specify algorithm to prevent algorithm confusion attacks
        const decoded = jwt.verify(token, process.env.JWT_SECRET!, { algorithms: ['HS256'] }) as { userId: string; role: string };
        (socket as unknown as { userId: string; role: string }).userId = decoded.userId;
        (socket as unknown as { userId: string; role: string }).role = decoded.role;
        
        next();
      } catch (error) {
        logger.warn('WebSocket auth failed:', error);
        next(new Error('Authentication error'));
      }
    });

    // Connection handling
    this.io.on('connection', (socket) => {
      this.handleConnection(socket as AuthSocket);
    });

    logger.info('WebSocket service initialized');
    return this.io;
  }

  /**
   * Handle new socket connection
   */
  private handleConnection(socket: AuthSocket): void {
    const userId = socket.userId;
    logger.info(`User connected: ${userId}`);

    // Track user sockets
    if (!this.userSockets.has(userId)) {
      this.userSockets.set(userId, []);
    }
    this.userSockets.get(userId)!.push(socket.id);

    // Join user's personal room
    socket.join(`user:${userId}`);

    // Handle events
    this.setupEventHandlers(socket);

    // Handle disconnection
    socket.on('disconnect', () => {
      this.handleDisconnection(socket);
    });
  }

  /**
   * Setup event handlers for socket
   */
  private setupEventHandlers(socket: AuthSocket): void {
    const userId = socket.userId;

    // Cart updates
    socket.on('cart:update', (data: Record<string, unknown>) => {
      this.broadcastToUser(userId, 'cart:updated', data);
    });

    // SECURITY: Verify user authorization before joining rooms
    // Order status updates — only order owner or admin
    socket.on('order:subscribe', async (orderId: string) => {
      const order = await prisma.order.findUnique({ where: { id: orderId }, select: { customerId: true } });
      if (order && (order.customerId === userId || socket.role === 'ADMIN')) {
        socket.join(`order:${orderId}`);
      } else {
        socket.emit('error', { message: 'Not authorized to subscribe to this order' });
      }
    });

    socket.on('order:unsubscribe', (orderId: string) => {
      socket.leave(`order:${orderId}`);
    });

    // Product updates — public, no auth needed
    socket.on('product:subscribe', (productId: string) => {
      socket.join(`product:${productId}`);
    });

    // Chat messages
    socket.on('chat:message', async (data: ChatMessageData) => {
      await this.handleChatMessage(socket, data);
    });

    // SECURITY: Verify user is a participant in the chat
    socket.on('chat:join', async (chatId: string) => {
      const chat = await prisma.chatMessage.findFirst({
        where: { chatId, OR: [{ senderId: userId }, { recipientId: userId }] },
      });
      if (chat) {
        socket.join(`chat:${chatId}`);
      } else {
        socket.emit('error', { message: 'Not authorized to join this chat' });
      }
    });

    // Auction updates — public, no auth needed
    socket.on('auction:subscribe', (auctionId: string) => {
      socket.join(`auction:${auctionId}`);
    });

    socket.on('auction:bid', async (data: AuctionBidData) => {
      await this.handleAuctionBid(socket, data);
    });

    // Weather alerts
    socket.on('weather:subscribe', (location: string) => {
      socket.join(`weather:${location}`);
    });

    // Market prices
    socket.on('market:subscribe', (cropType: string) => {
      socket.join(`market:${cropType}`);
    });

    // Typing indicators
    socket.on('typing:start', (chatId: string) => {
      socket.to(`chat:${chatId}`).emit('user:typing', { userId, chatId });
    });

    socket.on('typing:stop', (chatId: string) => {
      socket.to(`chat:${chatId}`).emit('user:stopped-typing', { userId, chatId });
    });

    // Presence
    socket.on('presence:update', (status: 'online' | 'away' | 'busy') => {
      this.broadcastToUser(userId, 'presence:updated', { userId, status });
    });
  }

  /**
   * Handle socket disconnection
   */
  private handleDisconnection(socket: AuthSocket): void {
    const userId = socket.userId;
    logger.info(`User disconnected: ${userId}`);

    // Remove from tracking
    const userSocketIds = this.userSockets.get(userId);
    if (userSocketIds) {
      const index = userSocketIds.indexOf(socket.id);
      if (index > -1) {
        userSocketIds.splice(index, 1);
      }
      if (userSocketIds.length === 0) {
        this.userSockets.delete(userId);
      }
    }
  }

  /**
   * Handle chat message
   */
  private async handleChatMessage(socket: AuthSocket, data: ChatMessageData): Promise<void> {
    const { chatId, message, recipientId } = data;
    const senderId = socket.userId;

    // Sanitize message content to prevent stored XSS
    const sanitizedMessage = String(message || '')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .slice(0, 5000); // enforce max length

    // Save message to database
    const savedMessage = await prisma.chatMessage.create({
      data: {
        chatId,
        senderId,
        recipientId,
        message: sanitizedMessage,
        timestamp: new Date(),
      },
      include: {
        sender: {
          select: {
            id: true,
            firstName: true,
            lastName: true,
            avatar: true,
          },
        },
      },
    });

    // Emit to chat room
    this.io!.to(`chat:${chatId}`).emit('chat:new-message', savedMessage);

    // Send notification to recipient if offline
    const recipientOnline = this.userSockets.has(recipientId);
    if (!recipientOnline) {
      // Queue notification
      await this.queueNotification(recipientId, {
        type: 'chat_message',
        title: 'New Message',
        body: `${savedMessage.sender.firstName}: ${message}`,
        data: { chatId, messageId: savedMessage.id },
      });
    }
  }

  /**
   * Handle auction bid
   */
  private async handleAuctionBid(socket: AuthSocket, data: AuctionBidData): Promise<void> {
    const { auctionId, amount } = data;
    const bidderId = socket.userId;

    try {
      // Atomic bid creation + price update in a transaction
      const bid = await prisma.$transaction(async (tx) => {
        const newBid = await tx.auctionBid.create({
          data: {
            auctionId,
            bidderId,
            amount,
            timestamp: new Date(),
          },
          include: {
            bidder: {
              select: {
                id: true,
                firstName: true,
                lastName: true,
              },
            },
            auction: true,
          },
        });

        await tx.auction.update({
          where: { id: auctionId },
          data: {
            currentPrice: amount,
            lastBidAt: new Date(),
          },
        });

        return newBid;
      });

      // Broadcast to auction room
      this.io!.to(`auction:${auctionId}`).emit('auction:new-bid', {
        auctionId,
        bid: {
          id: bid.id,
          amount: bid.amount,
          bidder: bid.bidder,
          timestamp: bid.timestamp,
        },
      });

      // Notify previous highest bidder
      const previousBids = await prisma.auctionBid.findMany({
        where: { auctionId },
        orderBy: { amount: 'desc' },
        take: 2,
      });

      if (previousBids.length > 1) {
        const previousBidderId = previousBids[1].bidderId;
        this.notifyUser(previousBidderId, 'auction:outbid', {
          auctionId,
          newAmount: amount,
        });
      }
    } catch (error) {
      logger.error('Auction bid failed:', error);
      socket.emit('auction:bid-error', { error: 'Failed to place bid' });
    }
  }

  /**
   * Broadcast to specific user (all their sockets)
   */
  broadcastToUser(userId: string, event: string, data: Record<string, unknown>): void {
    if (this.io) {
      this.io.to(`user:${userId}`).emit(event, data);
    }
  }

  /**
   * Notify specific user
   */
  notifyUser(userId: string, event: string, data: Record<string, unknown>): void {
    this.broadcastToUser(userId, event, data);
  }

  /**
   * Broadcast to room
   */
  broadcastToRoom(room: string, event: string, data: Record<string, unknown>): void {
    if (this.io) {
      this.io.to(room).emit(event, data);
    }
  }

  /**
   * Broadcast order update
   */
  broadcastOrderUpdate(orderId: string, status: string, data: Record<string, unknown>): void {
    this.broadcastToRoom(`order:${orderId}`, 'order:status-changed', {
      orderId,
      status,
      ...data,
    });
  }

  /**
   * Broadcast product stock update
   */
  broadcastProductUpdate(productId: string, stock: number): void {
    this.broadcastToRoom(`product:${productId}`, 'product:stock-updated', {
      productId,
      stock,
    });
  }

  /**
   * Broadcast weather alert
   */
  broadcastWeatherAlert(location: string, alert: Record<string, unknown>): void {
    this.broadcastToRoom(`weather:${location}`, 'weather:alert', alert);
  }

  /**
   * Broadcast market price update
   */
  broadcastMarketPrice(cropType: string, price: Record<string, unknown>): void {
    this.broadcastToRoom(`market:${cropType}`, 'market:price-updated', price);
  }

  /**
   * Get online users count
   */
  getOnlineUsersCount(): number {
    return this.userSockets.size;
  }

  /**
   * Check if user is online
   */
  isUserOnline(userId: string): boolean {
    return this.userSockets.has(userId);
  }

  /**
   * Queue notification for offline user
   */
  private async queueNotification(userId: string, notification: QueuedNotification): Promise<void> {
    await prisma.notification.create({
      data: {
        userId,
        type: notification.type,
        title: notification.title,
        message: notification.body,
        data: notification.data,
        read: false,
      },
    });
  }

  /**
   * Shutdown WebSocket server gracefully
   */
  async shutdown(): Promise<void> {
    if (this.io) {
      await new Promise<void>((resolve) => {
        this.io!.close(() => {
          logger.info('WebSocket service shut down');
          resolve();
        });
      });
    }
  }
}

export default new WebSocketService();
