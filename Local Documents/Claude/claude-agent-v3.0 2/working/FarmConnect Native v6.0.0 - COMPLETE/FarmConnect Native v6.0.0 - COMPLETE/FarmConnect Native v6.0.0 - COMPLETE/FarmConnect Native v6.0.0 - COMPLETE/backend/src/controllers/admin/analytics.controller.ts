import { Request, Response } from 'express';
import prisma from '../../lib/prisma';
import logger from '../../utils/logger';

export class AnalyticsController {
  /**
   * Get comprehensive dashboard statistics
   */
  async getDashboardStats(req: Request, res: Response) {
    try {
      const [
        totalUsers,
        totalProducts,
        totalOrders,
        totalRevenue,
        activeLoans,
        activePolicies,
        recentOrders,
        topProducts,
        userGrowth,
        revenueByMonth
      ] = await Promise.all([
        // Total users
        prisma.user.count(),
        
        // Total products
        prisma.product.count(),
        
        // Total orders
        prisma.order.count(),
        
        // Total revenue
        prisma.order.aggregate({
          where: { status: { in: ['DELIVERED', 'COMPLETED'] } },
          _sum: { total: true }
        }),
        
        // Active loans
        prisma.loan.count({
          where: { status: 'ACTIVE' }
        }),
        
        // Active insurance policies
        prisma.insurancePolicy.count({
          where: { status: 'ACTIVE' }
        }),
        
        // Recent orders (last 10)
        prisma.order.findMany({
          take: 10,
          orderBy: { createdAt: 'desc' },
          include: {
            user: { select: { firstName: true, lastName: true, email: true } }
          }
        }),
        
        // Top selling products
        prisma.orderItem.groupBy({
          by: ['productId'],
          _sum: { quantity: true },
          orderBy: { _sum: { quantity: 'desc' } },
          take: 10
        }),
        
        // User growth (last 12 months)
        prisma.$queryRaw`
          SELECT 
            DATE_TRUNC('month', "createdAt") as month,
            COUNT(*) as count
          FROM "User"
          WHERE "createdAt" >= NOW() - INTERVAL '12 months'
          GROUP BY DATE_TRUNC('month', "createdAt")
          ORDER BY month
        `,
        
        // Revenue by month (last 12 months)
        prisma.$queryRaw`
          SELECT 
            DATE_TRUNC('month', "createdAt") as month,
            SUM(total) as revenue,
            COUNT(*) as order_count
          FROM "Order"
          WHERE "createdAt" >= NOW() - INTERVAL '12 months'
            AND status IN ('DELIVERED', 'COMPLETED')
          GROUP BY DATE_TRUNC('month', "createdAt")
          ORDER BY month
        `
      ]);

      // Get product details for top products
      const topProductIds = topProducts.map(p => p.productId);
      const productDetails = await prisma.product.findMany({
        where: { id: { in: topProductIds } },
        select: { id: true, name: true, price: true, images: true }
      });

      const topProductsWithDetails = topProducts.map(tp => ({
        ...productDetails.find(pd => pd.id === tp.productId),
        totalSold: tp._sum.quantity
      }));

      res.json({
        summary: {
          totalUsers,
          totalProducts,
          totalOrders,
          totalRevenue: totalRevenue._sum.total || 0,
          activeLoans,
          activePolicies,
          averageOrderValue: totalOrders > 0 
            ? (totalRevenue._sum.total || 0) / totalOrders 
            : 0
        },
        recentOrders: recentOrders.map(order => ({
          id: order.id,
          customer: `${order.user.firstName} ${order.user.lastName}`,
          email: order.user.email,
          total: order.total,
          status: order.status,
          createdAt: order.createdAt
        })),
        topProducts: topProductsWithDetails,
        charts: {
          userGrowth,
          revenueByMonth
        }
      });
    } catch (error) {
      logger.error('Analytics error:', error);
      res.status(500).json({ error: 'Failed to fetch analytics' });
    }
  }

  /**
   * Get user analytics
   */
  async getUserAnalytics(req: Request, res: Response) {
    try {
      const [
        usersByRole,
        usersByStatus,
        newUsersToday,
        newUsersThisWeek,
        newUsersThisMonth
      ] = await Promise.all([
        prisma.user.groupBy({
          by: ['role'],
          _count: true
        }),
        
        prisma.user.groupBy({
          by: ['status'],
          _count: true
        }),
        
        prisma.user.count({
          where: {
            createdAt: {
              gte: new Date(new Date().setHours(0, 0, 0, 0))
            }
          }
        }),
        
        prisma.user.count({
          where: {
            createdAt: {
              gte: new Date(Date.now() - 7 * 24 * 60 * 60 * 1000)
            }
          }
        }),
        
        prisma.user.count({
          where: {
            createdAt: {
              gte: new Date(new Date().getFullYear(), new Date().getMonth(), 1)
            }
          }
        })
      ]);

      res.json({
        distribution: {
          byRole: usersByRole,
          byStatus: usersByStatus
        },
        growth: {
          today: newUsersToday,
          thisWeek: newUsersThisWeek,
          thisMonth: newUsersThisMonth
        }
      });
    } catch (error) {
      logger.error('User analytics error:', error);
      res.status(500).json({ error: 'Failed to fetch user analytics' });
    }
  }

  /**
   * Get fintech analytics
   */
  async getFintechAnalytics(req: Request, res: Response) {
    try {
      const [
        loanStats,
        insuranceStats,
        loansByStatus,
        avgCreditScore,
        totalDisbursed,
        totalOutstanding
      ] = await Promise.all([
        prisma.loan.aggregate({
          _count: true,
          _sum: { amount: true, amountPaid: true }
        }),
        
        prisma.insurancePolicy.aggregate({
          _count: true,
          _sum: { premium: true, coverageAmount: true }
        }),
        
        prisma.loan.groupBy({
          by: ['status'],
          _count: true,
          _sum: { amount: true }
        }),
        
        prisma.creditProfile.aggregate({
          _avg: { creditScore: true }
        }),
        
        prisma.loan.aggregate({
          where: { status: { in: ['ACTIVE', 'COMPLETED'] } },
          _sum: { amount: true }
        }),
        
        prisma.loan.aggregate({
          where: { status: 'ACTIVE' },
          _sum: { 
            amount: true,
            amountPaid: true
          }
        })
      ]);

      const outstandingAmount = (totalOutstanding._sum.amount || 0) - 
                               (totalOutstanding._sum.amountPaid || 0);

      res.json({
        loans: {
          total: loanStats._count,
          totalDisbursed: totalDisbursed._sum.amount || 0,
          totalOutstanding: outstandingAmount,
          totalRepaid: loanStats._sum.amountPaid || 0,
          byStatus: loansByStatus
        },
        insurance: {
          totalPolicies: insuranceStats._count,
          totalPremiums: insuranceStats._sum.premium || 0,
          totalCoverage: insuranceStats._sum.coverageAmount || 0
        },
        creditScores: {
          average: avgCreditScore._avg.creditScore || 0
        }
      });
    } catch (error) {
      logger.error('Fintech analytics error:', error);
      res.status(500).json({ error: 'Failed to fetch fintech analytics' });
    }
  }

  /**
   * Get sales analytics
   */
  async getSalesAnalytics(req: Request, res: Response) {
    try {
      const { startDate, endDate } = req.query;
      
      const whereClause: Record<string, unknown> = {
        status: { in: ['DELIVERED', 'COMPLETED'] }
      };
      
      if (startDate && endDate) {
        const start = new Date(startDate as string);
        const end = new Date(endDate as string);
        if (isNaN(start.getTime()) || isNaN(end.getTime())) {
          return res.status(400).json({ error: 'Invalid date range' });
        }
        whereClause.createdAt = {
          gte: start,
          lte: end
        };
      }

      // SECURITY: Use pre-validated Date objects with Prisma's tagged template
      // parameterization — never interpolate raw query strings into SQL
      const validatedStart = startDate && endDate ? new Date(startDate as string) : null;
      const validatedEnd = startDate && endDate ? new Date(endDate as string) : null;

      const [
        salesByDay,
        salesByCategory,
        topCustomers,
        conversionRate
      ] = await Promise.all([
        validatedStart && validatedEnd
          ? prisma.$queryRaw`
              SELECT
                DATE("createdAt") as date,
                COUNT(*) as orders,
                SUM(total) as revenue
              FROM "Order"
              WHERE status IN ('DELIVERED', 'COMPLETED')
                AND "createdAt" BETWEEN ${validatedStart} AND ${validatedEnd}
              GROUP BY DATE("createdAt")
              ORDER BY date DESC
              LIMIT 30
            `
          : prisma.$queryRaw`
              SELECT
                DATE("createdAt") as date,
                COUNT(*) as orders,
                SUM(total) as revenue
              FROM "Order"
              WHERE status IN ('DELIVERED', 'COMPLETED')
              GROUP BY DATE("createdAt")
              ORDER BY date DESC
              LIMIT 30
            `,
        
        prisma.orderItem.groupBy({
          by: ['productId'],
          _sum: { quantity: true, price: true }
        }),
        
        prisma.order.groupBy({
          by: ['userId'],
          where: whereClause,
          _count: true,
          _sum: { total: true },
          orderBy: { _sum: { total: 'desc' } },
          take: 10
        }),
        
        // Calculate conversion rate
        Promise.all([
          prisma.user.count(),
          prisma.order.count({ where: { status: { not: 'CANCELLED' } } })
        ]).then(([users, orders]) => ({
          totalUsers: users,
          totalOrders: orders,
          rate: users > 0 ? (orders / users) * 100 : 0
        }))
      ]);

      res.json({
        salesByDay,
        salesByCategory,
        topCustomers,
        conversionRate
      });
    } catch (error) {
      logger.error('Sales analytics error:', error);
      res.status(500).json({ error: 'Failed to fetch sales analytics' });
    }
  }

  /**
   * Export analytics data
   */
  async exportData(req: Request, res: Response) {
    try {
      const { type, format } = req.query;

      // Audit log PII data export
      const authReq = req as AuthRequest;
      logger.info('Admin data export requested', {
        userId: authReq.user?.userId,
        exportType: type,
        format,
        ip: req.ip,
        timestamp: new Date().toISOString(),
      });

      let data: unknown;

      const exportLimit = 10000;

      switch (type) {
        case 'users':
          data = await prisma.user.findMany({
            select: {
              id: true,
              email: true,
              firstName: true,
              lastName: true,
              role: true,
              status: true,
              createdAt: true
            },
            take: exportLimit
          });
          break;

        case 'orders':
          data = await prisma.order.findMany({
            include: {
              user: { select: { email: true, firstName: true, lastName: true } },
              items: { include: { product: { select: { name: true } } } }
            },
            take: exportLimit
          });
          break;

        case 'products':
          data = await prisma.product.findMany({
            take: exportLimit
          });
          break;
          
        default:
          return res.status(400).json({ error: 'Invalid export type' });
      }

      if (format === 'csv') {
        // Convert to CSV
        const csv = this.convertToCSV(data as Record<string, unknown>[]);
        res.setHeader('Content-Type', 'text/csv');
        // Sanitize type to prevent header injection (allow only alphanumeric/hyphen/underscore)
        const safeType = String(type).replace(/[^a-zA-Z0-9_-]/g, '');
        res.setHeader('Content-Disposition', `attachment; filename="${safeType}-export.csv"`);
        res.send(csv);
      } else {
        // Return JSON
        res.json(data);
      }
    } catch (error) {
      logger.error('Export error:', error);
      res.status(500).json({ error: 'Failed to export data' });
    }
  }

  private escapeCSVValue(value: unknown): string {
    if (value === null || value === undefined) return '""';
    const str = typeof value === 'object' ? JSON.stringify(value) : String(value);
    // Prevent CSV injection: prefix formula-triggering characters
    const sanitized = /^[=+\-@\t\r]/.test(str) ? `'${str}` : str;
    // Wrap in double quotes, escape internal double quotes
    return `"${sanitized.replace(/"/g, '""')}"`;
  }

  private convertToCSV(data: Record<string, unknown>[]): string {
    if (data.length === 0) return '';

    const headers = Object.keys(data[0]);
    const headerRow = headers.map(h => this.escapeCSVValue(h)).join(',');
    const rows = data.map(row =>
      headers.map(header => this.escapeCSVValue(row[header])).join(',')
    );

    return [headerRow, ...rows].join('\n');
  }
}
