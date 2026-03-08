// Auction System with Real-time Bidding
import prisma from '@/lib/prisma';
import websocketService from './websocket.service';
import { addHours, addDays, isBefore, isAfter } from 'date-fns';
import logger from '../utils/logger';

interface AuctionData {
  productId: string;
  farmerId: string;
  startingPrice: number;
  reservePrice?: number;
  duration: number; // hours
  startTime: Date;
  endTime: Date;
  autoExtend?: boolean; // extend if bid in last 5 minutes
  buyNowPrice?: number;
}

interface BidData {
  auctionId: string;
  bidderId: string;
  amount: number;
}

interface AuctionRecord {
  id: string;
  farmerId: string;
  productId: string;
  product?: { name: string } | null;
}

class AuctionService {
  /**
   * Create new auction
   */
  async createAuction(data: AuctionData): Promise<Record<string, unknown>> {
    const product = await prisma.product.findUnique({
      where: { id: data.productId },
    });

    if (!product) {
      throw new Error('Product not found');
    }

    if (product.farmerId !== data.farmerId) {
      throw new Error('Not authorized to auction this product');
    }

    const auction = await prisma.auction.create({
      data: {
        productId: data.productId,
        farmerId: data.farmerId,
        startingPrice: data.startingPrice,
        currentPrice: data.startingPrice,
        reservePrice: data.reservePrice,
        buyNowPrice: data.buyNowPrice,
        startTime: data.startTime,
        endTime: data.endTime,
        status: 'pending',
        autoExtend: data.autoExtend || false,
        bidCount: 0,
        viewCount: 0,
      },
      include: {
        product: true,
        farmer: {
          select: {
            id: true,
            firstName: true,
            lastName: true,
            avatar: true,
          },
        },
      },
    });

    // Mark product as in auction
    await prisma.product.update({
      where: { id: data.productId },
      data: { inAuction: true },
    });

    return auction;
  }

  /**
   * Place bid on auction
   */
  async placeBid(data: BidData): Promise<Record<string, unknown>> {
    // SECURITY: Wrap bid validation + creation + price update in a transaction
    // to prevent race conditions where concurrent bids both pass validation
    const result = await prisma.$transaction(async (tx) => {
      const auction = await tx.auction.findUnique({
        where: { id: data.auctionId },
        include: {
          bids: {
            orderBy: { amount: 'desc' },
            take: 1,
          },
        },
      });

      if (!auction) {
        throw new Error('Auction not found');
      }

      // Validate auction status
      if (auction.status !== 'active') {
        throw new Error('Auction is not active');
      }

      // Check if auction has ended
      if (isAfter(new Date(), auction.endTime)) {
        throw new Error('Auction has ended');
      }

      // Validate bid amount
      const minBidAmount = auction.currentPrice + auction.minimumBidIncrement;
      if (data.amount < minBidAmount) {
        throw new Error(`Bid must be at least ${minBidAmount}`);
      }

      // Check if user is not the seller
      if (data.bidderId === auction.farmerId) {
        throw new Error('Cannot bid on your own auction');
      }

      // Check if user is outbidding themselves
      if (auction.bids.length > 0 && auction.bids[0].bidderId === data.bidderId) {
        throw new Error('You are already the highest bidder');
      }

      // Create bid
      const bid = await tx.auctionBid.create({
        data: {
          auctionId: data.auctionId,
          bidderId: data.bidderId,
          amount: data.amount,
          timestamp: new Date(),
        },
        include: {
          bidder: {
            select: {
              id: true,
              firstName: true,
              lastName: true,
              avatar: true,
            },
          },
        },
      });

      // Update auction
      await tx.auction.update({
        where: { id: data.auctionId },
        data: {
          currentPrice: data.amount,
          highestBidderId: data.bidderId,
          bidCount: {
            increment: 1,
          },
          lastBidAt: new Date(),
        },
      });

      return { bid, auction };
    });

    const { bid, auction } = result;

    // Auto-extend if bid placed in last 5 minutes
    if (auction.autoExtend) {
      const timeRemaining = auction.endTime.getTime() - new Date().getTime();
      const fiveMinutes = 5 * 60 * 1000;

      if (timeRemaining < fiveMinutes) {
        const newEndTime = addHours(auction.endTime, 0.5); // extend by 30 minutes
        await prisma.auction.update({
          where: { id: data.auctionId },
          data: { endTime: newEndTime },
        });
      }
    }

    // Notify previous highest bidder
    if (auction.bids.length > 0) {
      const previousBidder = auction.bids[0];
      await this.notifyBidder(
        previousBidder.bidderId,
        'outbid',
        auction,
        data.amount
      );
    }

    // Broadcast via WebSocket
    websocketService.broadcastToRoom(`auction:${data.auctionId}`, 'auction:new-bid', {
      auctionId: data.auctionId,
      bid,
      currentPrice: data.amount,
    });

    return bid;
  }

  /**
   * Buy now (if option available)
   */
  async buyNow(auctionId: string, buyerId: string): Promise<Record<string, unknown>> {
    // Wrap in transaction to prevent concurrent buy-now race conditions
    const { order, auction } = await prisma.$transaction(async (tx) => {
      const auc = await tx.auction.findUnique({
        where: { id: auctionId },
        include: {
          product: true,
        },
      });

      if (!auc) {
        throw new Error('Auction not found');
      }

      if (!auc.buyNowPrice) {
        throw new Error('Buy now option not available');
      }

      if (auc.status !== 'active') {
        throw new Error('Auction is not active');
      }

      // End auction atomically within transaction
      await tx.auction.update({
        where: { id: auctionId },
        data: {
          status: 'ended',
          winnerId: buyerId,
          finalPrice: auc.buyNowPrice,
          endedAt: new Date(),
        },
      });

      // Create order within same transaction
      const ord = await tx.order.create({
        data: {
          userId: buyerId,
          items: [{
            productId: auc.productId,
            quantity: 1,
            price: auc.buyNowPrice,
          }],
          subtotal: auc.buyNowPrice,
          total: auc.buyNowPrice,
          status: 'pending',
          paymentStatus: 'pending',
          auctionId,
        },
      });

      return { order: ord, auction: auc };
    });

    // Notify seller
    await this.notifyBidder(
      auction.farmerId,
      'buy_now',
      auction,
      auction.buyNowPrice
    );

    return order;
  }

  /**
   * End auction (run as cron job)
   */
  async endExpiredAuctions(): Promise<void> {
    const now = new Date();

    const expiredAuctions = await prisma.auction.findMany({
      where: {
        status: 'active',
        endTime: {
          lte: now,
        },
      },
      include: {
        bids: {
          orderBy: { amount: 'desc' },
          take: 1,
        },
      },
    });

    logger.info(`Ending ${expiredAuctions.length} expired auctions`);

    for (const auction of expiredAuctions) {
      try {
        if (auction.bids.length > 0) {
          const winningBid = auction.bids[0];
          await this.endAuction(
            auction.id,
            winningBid.bidderId,
            winningBid.amount
          );
        } else {
          // No bids - mark as ended without winner
          await prisma.auction.update({
            where: { id: auction.id },
            data: {
              status: 'ended',
              endedAt: new Date(),
            },
          });

          // Mark product as available again
          await prisma.product.update({
            where: { id: auction.productId },
            data: { inAuction: false },
          });
        }
      } catch (error) {
        logger.error(`Failed to end auction ${auction.id}:`, error);
      }
    }
  }

  /**
   * End auction with winner
   */
  private async endAuction(
    auctionId: string,
    winnerId: string,
    winningAmount: number
  ): Promise<void> {
    await prisma.auction.update({
      where: { id: auctionId },
      data: {
        status: 'ended',
        winnerId,
        finalPrice: winningAmount,
        endedAt: new Date(),
      },
    });

    const auction = await prisma.auction.findUnique({
      where: { id: auctionId },
      include: {
        product: true,
      },
    });

    // Notify winner
    await this.notifyBidder(winnerId, 'won', auction!, winningAmount);

    // Notify seller
    await this.notifyBidder(auction!.farmerId, 'sold', auction!, winningAmount);

    // Broadcast end
    websocketService.broadcastToRoom(`auction:${auctionId}`, 'auction:ended', {
      auctionId,
      winnerId,
      finalPrice: winningAmount,
    });
  }

  /**
   * Start pending auctions (run as cron job)
   */
  async startPendingAuctions(): Promise<void> {
    const now = new Date();

    const pendingAuctions = await prisma.auction.findMany({
      where: {
        status: 'pending',
        startTime: {
          lte: now,
        },
      },
    });

    logger.info(`Starting ${pendingAuctions.length} pending auctions`);

    for (const auction of pendingAuctions) {
      await prisma.auction.update({
        where: { id: auction.id },
        data: {
          status: 'active',
          startedAt: new Date(),
        },
      });

      // Broadcast start
      websocketService.broadcastToRoom(`auction:${auction.id}`, 'auction:started', {
        auctionId: auction.id,
      });
    }
  }

  /**
   * Get active auctions
   */
  async getActiveAuctions(filters?: {
    category?: string;
    minPrice?: number;
    maxPrice?: number;
    location?: string;
  }): Promise<Record<string, unknown>[]> {
    const where: Record<string, unknown> = {
      status: 'active',
    };

    if (filters?.minPrice) {
      where.currentPrice = { gte: filters.minPrice };
    }

    if (filters?.maxPrice) {
      where.currentPrice = {
        ...where.currentPrice,
        lte: filters.maxPrice,
      };
    }

    const auctions = await prisma.auction.findMany({
      where,
      include: {
        product: true,
        farmer: {
          select: {
            id: true,
            firstName: true,
            lastName: true,
            avatar: true,
          },
        },
        bids: {
          orderBy: { amount: 'desc' },
          take: 1,
        },
        _count: {
          select: { bids: true },
        },
      },
      orderBy: { endTime: 'asc' },
    });

    return auctions;
  }

  /**
   * Get auction details
   */
  async getAuctionDetails(auctionId: string): Promise<Record<string, unknown>> {
    const auction = await prisma.auction.findUnique({
      where: { id: auctionId },
      include: {
        product: true,
        farmer: {
          select: {
            id: true,
            firstName: true,
            lastName: true,
            avatar: true,
          },
        },
        bids: {
          include: {
            bidder: {
              select: {
                id: true,
                firstName: true,
                lastName: true,
                avatar: true,
              },
            },
          },
          orderBy: { amount: 'desc' },
          take: 10,
        },
        winner: {
          select: {
            id: true,
            firstName: true,
            lastName: true,
            avatar: true,
          },
        },
      },
    });

    if (!auction) {
      throw new Error('Auction not found');
    }

    // Increment view count
    await prisma.auction.update({
      where: { id: auctionId },
      data: {
        viewCount: {
          increment: 1,
        },
      },
    });

    return auction;
  }

  /**
   * Get user's bid history
   */
  async getUserBidHistory(userId: string): Promise<Record<string, unknown>[]> {
    return await prisma.auctionBid.findMany({
      where: { bidderId: userId },
      include: {
        auction: {
          include: {
            product: true,
          },
        },
      },
      orderBy: { timestamp: 'desc' },
    });
  }

  /**
   * Get user's won auctions
   */
  async getUserWonAuctions(userId: string): Promise<Record<string, unknown>[]> {
    return await prisma.auction.findMany({
      where: {
        winnerId: userId,
        status: 'ended',
      },
      include: {
        product: true,
        farmer: {
          select: {
            id: true,
            firstName: true,
            lastName: true,
          },
        },
      },
      orderBy: { endedAt: 'desc' },
    });
  }

  /**
   * Cancel auction (only if no bids)
   */
  async cancelAuction(auctionId: string, farmerId: string): Promise<void> {
    const auction = await prisma.auction.findUnique({
      where: { id: auctionId },
      include: {
        _count: {
          select: { bids: true },
        },
      },
    });

    if (!auction) {
      throw new Error('Auction not found');
    }

    if (auction.farmerId !== farmerId) {
      throw new Error('Not authorized');
    }

    if (auction._count.bids > 0) {
      throw new Error('Cannot cancel auction with existing bids');
    }

    await prisma.auction.update({
      where: { id: auctionId },
      data: {
        status: 'cancelled',
        endedAt: new Date(),
      },
    });

    // Mark product as available
    await prisma.product.update({
      where: { id: auction.productId },
      data: { inAuction: false },
    });
  }

  /**
   * Notify bidder
   */
  private async notifyBidder(
    userId: string,
    type: 'outbid' | 'won' | 'sold' | 'buy_now',
    auction: AuctionRecord,
    amount: number
  ): Promise<void> {
    const messages = {
      outbid: `You've been outbid on ${auction.product?.name}. Current price: $${amount}`,
      won: `Congratulations! You won the auction for ${auction.product?.name} at $${amount}`,
      sold: `Your auction for ${auction.product?.name} sold for $${amount}`,
      buy_now: `Your item ${auction.product?.name} was purchased via Buy Now for $${amount}`,
    };

    await prisma.notification.create({
      data: {
        userId,
        type: `auction_${type}`,
        title: 'Auction Update',
        message: messages[type],
        data: {
          auctionId: auction.id,
          amount,
        },
      },
    });

    // Send real-time notification
    websocketService.notifyUser(userId, 'notification', {
      type: `auction_${type}`,
      message: messages[type],
      auctionId: auction.id,
    });
  }
}

export default new AuctionService();
