// Advanced Analytics Service
import prisma from '@/lib/prisma';
import { startOfDay, endOfDay, subDays, subMonths, startOfMonth, endOfMonth } from 'date-fns';

class AnalyticsService {
  async getDashboardMetrics(userId?: string, role?: string) {
    const isAdmin = role === 'ADMIN';
    const where = isAdmin ? {} : { userId };

    const [
      totalRevenue,
      totalOrders,
      totalProducts,
      totalUsers,
      recentOrders,
      topProducts,
      revenueByMonth,
    ] = await Promise.all([
      this.getTotalRevenue(where),
      this.getTotalOrders(where),
      this.getTotalProducts(where),
      isAdmin ? this.getTotalUsers() : Promise.resolve(1),
      this.getRecentOrders(where),
      this.getTopProducts(where),
      this.getRevenueByMonth(where),
    ]);

    return {
      totalRevenue,
      totalOrders,
      totalProducts,
      totalUsers,
      recentOrders,
      topProducts,
      revenueByMonth,
      growthRate: await this.calculateGrowthRate(where),
    };
  }

  private async getTotalRevenue(where: Record<string, unknown>) {
    const result = await prisma.order.aggregate({
      where: { ...where, paymentStatus: 'paid' },
      _sum: { total: true },
    });
    return Number(result._sum.total || 0);
  }

  private async getTotalOrders(where: Record<string, unknown>) {
    return await prisma.order.count({ where });
  }

  private async getTotalProducts(where: Record<string, unknown>) {
    return await prisma.product.count({ where: where.userId ? { farmerId: where.userId } : {} });
  }

  private async getTotalUsers() {
    return await prisma.user.count();
  }

  private async getRecentOrders(where: Record<string, unknown>, limit = 10) {
    return await prisma.order.findMany({
      where,
      take: limit,
      orderBy: { createdAt: 'desc' },
      include: { user: { select: { firstName: true, lastName: true, email: true } } },
    });
  }

  private async getTopProducts(where: Record<string, unknown>, limit = 10) {
    const orders = await prisma.order.findMany({
      where,
      include: { items: true },
    });

    const productSales = new Map<string, number>();
    orders.forEach(order => {
      order.items.forEach((item: { productId: string; quantity: number }) => {
        productSales.set(item.productId, (productSales.get(item.productId) || 0) + item.quantity);
      });
    });

    const topProductIds = Array.from(productSales.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, limit)
      .map(([id]) => id);

    return await prisma.product.findMany({
      where: { id: { in: topProductIds } },
      include: { farmer: { select: { firstName: true, lastName: true } } },
    });
  }

  private async getRevenueByMonth(where: Record<string, unknown>, months = 12) {
    const result = [];
    for (let i = months - 1; i >= 0; i--) {
      const date = subMonths(new Date(), i);
      const start = startOfMonth(date);
      const end = endOfMonth(date);

      const revenue = await prisma.order.aggregate({
        where: {
          ...where,
          paymentStatus: 'paid',
          createdAt: { gte: start, lte: end },
        },
        _sum: { total: true },
      });

      result.push({
        month: date.toLocaleString('default', { month: 'short', year: 'numeric' }),
        revenue: Number(revenue._sum.total || 0),
      });
    }
    return result;
  }

  private async calculateGrowthRate(where: Record<string, unknown>) {
    const now = new Date();
    const lastMonth = subMonths(now, 1);
    const twoMonthsAgo = subMonths(now, 2);

    const [currentRevenue, previousRevenue] = await Promise.all([
      prisma.order.aggregate({
        where: { ...where, paymentStatus: 'paid', createdAt: { gte: lastMonth } },
        _sum: { total: true },
      }),
      prisma.order.aggregate({
        where: { ...where, paymentStatus: 'paid', createdAt: { gte: twoMonthsAgo, lt: lastMonth } },
        _sum: { total: true },
      }),
    ]);

    const current = Number(currentRevenue._sum.total || 0);
    const previous = Number(previousRevenue._sum.total || 0);
    return previous > 0 ? ((current - previous) / previous) * 100 : 0;
  }

  async getCustomerAnalytics(userId?: string) {
    const where = userId ? { id: userId } : {};
    
    const [customerCount, activeCustomers, newCustomers, repeatCustomers, customerLifetimeValue] = await Promise.all([
      prisma.user.count({ where: { ...where, role: 'CUSTOMER' } }),
      this.getActiveCustomers(where),
      this.getNewCustomers(where),
      this.getRepeatCustomers(where),
      this.getCustomerLifetimeValue(where),
    ]);

    return {
      customerCount,
      activeCustomers,
      newCustomers,
      repeatCustomers,
      customerLifetimeValue,
      retentionRate: customerCount > 0 ? (repeatCustomers / customerCount) * 100 : 0,
    };
  }

  private async getActiveCustomers(where: Record<string, unknown>) {
    const thirtyDaysAgo = subDays(new Date(), 30);
    return await prisma.user.count({
      where: {
        ...where,
        role: 'CUSTOMER',
        orders: { some: { createdAt: { gte: thirtyDaysAgo } } },
      },
    });
  }

  private async getNewCustomers(where: Record<string, unknown>) {
    const thirtyDaysAgo = subDays(new Date(), 30);
    return await prisma.user.count({
      where: { ...where, role: 'CUSTOMER', createdAt: { gte: thirtyDaysAgo } },
    });
  }

  private async getRepeatCustomers(where: Record<string, unknown>) {
    const users = await prisma.user.findMany({
      where: { ...where, role: 'CUSTOMER' },
      include: { _count: { select: { orders: true } } },
    });
    return users.filter(u => u._count.orders > 1).length;
  }

  private async getCustomerLifetimeValue(where: Record<string, unknown>) {
    const result = await prisma.user.findMany({
      where: { ...where, role: 'CUSTOMER' },
      include: {
        orders: {
          where: { paymentStatus: 'paid' },
          select: { total: true },
        },
      },
    });

    const totalValue = result.reduce((sum, user) => {
      const userTotal = user.orders.reduce((s, o) => s + Number(o.total), 0);
      return sum + userTotal;
    }, 0);

    return result.length > 0 ? totalValue / result.length : 0;
  }

  async getProductPerformance(productId?: string) {
    const where = productId ? { id: productId } : {};
    
    return await prisma.product.findMany({
      where,
      select: {
        id: true,
        name: true,
        price: true,
        stock: true,
        _count: { select: { orderItems: true, reviews: true } },
        reviews: {
          select: { rating: true },
        },
      },
    });
  }

  async getFintechMetrics(userId?: string) {
    const where = userId ? { userId } : {};

    const [totalLoans, activeLoans, totalDisbursed, totalRepaid, defaultRate, insurancePolicies] = await Promise.all([
      prisma.loan.count({ where }),
      prisma.loan.count({ where: { ...where, status: 'active' } }),
      prisma.loan.aggregate({ where, _sum: { amount: true } }),
      prisma.loanPayment.aggregate({ where: {}, _sum: { amount: true } }),
      this.calculateDefaultRate(where),
      prisma.insurancePolicy.count({ where }),
    ]);

    return {
      totalLoans,
      activeLoans,
      totalDisbursed: Number(totalDisbursed._sum.amount || 0),
      totalRepaid: Number(totalRepaid._sum.amount || 0),
      defaultRate,
      insurancePolicies,
    };
  }

  private async calculateDefaultRate(where: Record<string, unknown>) {
    const [total, defaulted] = await Promise.all([
      prisma.loan.count({ where }),
      prisma.loan.count({ where: { ...where, status: 'defaulted' } }),
    ]);
    return total > 0 ? (defaulted / total) * 100 : 0;
  }
}

export default new AnalyticsService();
