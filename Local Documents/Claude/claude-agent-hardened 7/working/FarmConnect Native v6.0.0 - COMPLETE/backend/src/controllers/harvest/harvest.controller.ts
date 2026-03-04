import { Response } from 'express';
import { AuthRequest } from '../../middleware/auth.middleware';
import prisma from '../../lib/prisma';
import { priceForecastingService } from '../../services/ai/price-forecasting.service';
import { aggregationService } from '../../services/ai/aggregation.service';
import logger from '../../utils/logger';

export class HarvestController {
  
  /**
   * Create new harvest entry
   * POST /api/harvests
   */
  async createHarvest(req: AuthRequest, res: Response) {
    try {
      const farmerId = req.user!.userId; // From auth middleware
      const harvestData = req.body;

      // Validate input
      if (!harvestData.cropType || !harvestData.quantity || !harvestData.expectedDate) {
        return res.status(400).json({
          error: 'Missing required fields: cropType, quantity, expectedDate'
        });
      }

      // Validate quantity
      const parsedQuantity = parseFloat(harvestData.quantity);
      if (isNaN(parsedQuantity) || parsedQuantity <= 0) {
        return res.status(400).json({ error: 'Invalid quantity' });
      }

      // Validate expectedDate
      const parsedExpectedDate = new Date(harvestData.expectedDate);
      if (isNaN(parsedExpectedDate.getTime())) {
        return res.status(400).json({ error: 'Invalid expectedDate' });
      }

      // Sanitize string fields
      const cropType = String(harvestData.cropType).slice(0, 100);
      const cropVariety = harvestData.cropVariety ? String(harvestData.cropVariety).slice(0, 100) : undefined;
      const farmLocation = harvestData.farmLocation ? String(harvestData.farmLocation).slice(0, 200) : undefined;
      const quality = harvestData.quality ? String(harvestData.quality).slice(0, 50) : undefined;
      const unit = harvestData.unit ? String(harvestData.unit).slice(0, 20) : 'kg';
      const certifications = Array.isArray(harvestData.certifications) ? harvestData.certifications : [];

      // Create harvest record (using Prisma)
      const harvest = await prisma.harvest.create({
        data: {
          farmerId,
          cropType,
          cropVariety,
          quantity: parsedQuantity,
          unit,
          expectedDate: parsedExpectedDate,
          farmLocation,
          latitude: harvestData.latitude,
          longitude: harvestData.longitude,
          quality,
          certifications,
          status: 'PLANNED'
        }
      });

      // Generate initial price forecast
      const forecast = await priceForecastingService.generateForecast({
        cropType: harvest.cropType,
        quantity: harvest.quantity,
        expectedDate: harvest.expectedDate,
        farmLocation: harvest.farmLocation,
        quality: harvest.quality || undefined
      });

      // Save forecast
      await prisma.priceForecast.create({
        data: {
          harvestId: harvest.id,
          forecastDate: harvest.expectedDate,
          cropType: harvest.cropType,
          predictedPrice: forecast.predictedPrice,
          minPrice: forecast.minPrice,
          maxPrice: forecast.maxPrice,
          confidence: forecast.confidence,
          bestSellDate: forecast.bestSellDate,
          bestMarkets: forecast.bestMarkets,
          targetBuyers: forecast.targetBuyers,
          seasonalTrend: forecast.seasonalTrend
        }
      });

      // Check for aggregation opportunities
      const aggregationOpportunity = await aggregationService.findAggregationOpportunity(harvest);
      
      if (aggregationOpportunity) {
        await this.createMarketAlert({
          type: 'AGGREGATION_OPPORTUNITY',
          priority: 'HIGH',
          title: 'Join Collective Selling Group',
          message: `${aggregationOpportunity.farmerCount} farmers growing ${harvest.cropType}. Join to increase bargaining power by ${aggregationOpportunity.priceIncrease}%`,
          targetFarmers: [farmerId],
          cropType: harvest.cropType,
          affectedRegions: [harvest.farmLocation]
        });
      }

      // Alert potential buyers
      await this.notifyBuyers(harvest, forecast);

      res.status(201).json({
        harvest,
        forecast: {
          ...forecast,
          recommendations: forecast.recommendations
        },
        aggregationOpportunity
      });

    } catch (error) {
      logger.error('Create harvest error:', error);
      res.status(500).json({ error: 'Failed to create harvest' });
    }
  }

  /**
   * Get all harvests for farmer
   * GET /api/harvests
   */
  async getHarvests(req: AuthRequest, res: Response) {
    try {
      const farmerId = req.user!.userId;
      const { status, cropType, page = 1, limit = 20 } = req.query;

      const pageNum = Math.max(1, parseInt(String(page), 10) || 1);
      const limitNum = Math.min(100, Math.max(1, parseInt(String(limit), 10) || 20));
      const skip = (pageNum - 1) * limitNum;

      const where: Record<string, unknown> = { farmerId };
      if (status) where.status = status;
      if (cropType) where.cropType = cropType;

      const [harvests, total] = await Promise.all([
        prisma.harvest.findMany({
          where,
          include: {
            priceForecasts: {
              orderBy: { generatedAt: 'desc' },
              take: 1
            },
            marketAlerts: {
              where: { read: false }
            }
          },
          orderBy: { expectedDate: 'asc' },
          skip,
          take: limitNum
        }),
        prisma.harvest.count({ where })
      ]);

      res.json({
        harvests,
        pagination: {
          page: pageNum,
          limit: limitNum,
          total,
          pages: Math.ceil(total / limitNum)
        }
      });
    } catch (error) {
      logger.error('Get harvests error:', error);
      res.status(500).json({ error: 'Failed to fetch harvests' });
    }
  }

  /**
   * Get detailed forecast for specific harvest
   * GET /api/harvests/:id/forecast
   */
  async getForecast(req: AuthRequest, res: Response) {
    try {
      const { id } = req.params;
      const farmerId = req.user!.userId;

      const harvest = await prisma.harvest.findFirst({
        where: { id, farmerId },
        include: {
          priceForecasts: {
            orderBy: { generatedAt: 'desc' }
          }
        }
      });

      if (!harvest) {
        return res.status(404).json({ error: 'Harvest not found' });
      }

      // Generate updated forecast
      const updatedForecast = await priceForecastingService.generateForecast({
        cropType: harvest.cropType,
        quantity: harvest.quantity,
        expectedDate: harvest.expectedDate,
        farmLocation: harvest.farmLocation,
        quality: harvest.quality || undefined
      });

      // Save new forecast
      await prisma.priceForecast.create({
        data: {
          harvestId: harvest.id,
          forecastDate: new Date(),
          cropType: harvest.cropType,
          predictedPrice: updatedForecast.predictedPrice,
          minPrice: updatedForecast.minPrice,
          maxPrice: updatedForecast.maxPrice,
          confidence: updatedForecast.confidence,
          bestSellDate: updatedForecast.bestSellDate,
          bestMarkets: updatedForecast.bestMarkets,
          targetBuyers: updatedForecast.targetBuyers,
          seasonalTrend: updatedForecast.seasonalTrend
        }
      });

      res.json({
        harvest,
        currentForecast: updatedForecast,
        historicalForecasts: harvest.priceForecasts
      });

    } catch (error) {
      logger.error('Get forecast error:', error);
      res.status(500).json({ error: 'Failed to fetch forecast' });
    }
  }

  /**
   * Join aggregation group
   * POST /api/harvests/:id/join-aggregation
   */
  async joinAggregation(req: AuthRequest, res: Response) {
    try {
      const { id } = req.params;
      const farmerId = req.user!.userId;

      const harvest = await prisma.harvest.findFirst({
        where: { id, farmerId }
      });

      if (!harvest) {
        return res.status(404).json({ error: 'Harvest not found' });
      }

      // Find or create aggregation group
      const group = await aggregationService.findOrCreateGroup(harvest);

      // Add harvest to group
      await prisma.aggregationGroup.update({
        where: { id: group.id },
        data: {
          harvests: { connect: { id: harvest.id } },
          farmerIds: { push: farmerId },
          totalQuantity: { increment: harvest.quantity }
        }
      });

      res.json({
        message: 'Successfully joined aggregation group',
        group: {
          id: group.id,
          name: group.name,
          totalFarmers: group.farmerIds.length + 1,
          totalQuantity: group.totalQuantity + harvest.quantity,
          estimatedPriceIncrease: aggregationService.calculatePriceIncrease(group)
        }
      });

    } catch (error) {
      logger.error('Join aggregation error:', error);
      res.status(500).json({ error: 'Failed to join aggregation group' });
    }
  }

  /**
   * Get market alerts
   * GET /api/harvests/alerts
   */
  async getAlerts(req: AuthRequest, res: Response) {
    try {
      const farmerId = req.user!.userId;

      const alerts = await prisma.marketAlert.findMany({
        where: {
          OR: [
            { targetFarmers: { has: farmerId } },
            { targetFarmers: { isEmpty: true } }
          ],
          archived: false
        },
        orderBy: [
          { priority: 'desc' },
          { createdAt: 'desc' }
        ],
        take: 100
      });

      res.json({ alerts });
    } catch (error) {
      logger.error('Get alerts error:', error);
      res.status(500).json({ error: 'Failed to fetch alerts' });
    }
  }

  /**
   * Get aggregation opportunities
   * GET /api/harvests/aggregation-opportunities
   */
  async getAggregationOpportunities(req: AuthRequest, res: Response) {
    try {
      const farmerId = req.user!.userId;

      // Get farmer's harvests
      const harvests = await prisma.harvest.findMany({
        where: {
          farmerId,
          status: { in: ['PLANNED', 'GROWING'] }
        },
        take: 50
      });

      // Find opportunities for each harvest
      const opportunities = await Promise.all(
        harvests.map(async (harvest) => {
          const opportunity = await aggregationService.findAggregationOpportunity(harvest);
          return { harvest, opportunity };
        })
      );

      const validOpportunities = opportunities
        .filter(o => o.opportunity !== null)
        .map(o => ({
          harvestId: o.harvest.id,
          cropType: o.harvest.cropType,
          quantity: o.harvest.quantity,
          ...o.opportunity
        }));

      res.json({ opportunities: validOpportunities });
    } catch (error) {
      logger.error('Get opportunities error:', error);
      res.status(500).json({ error: 'Failed to fetch opportunities' });
    }
  }

  /**
   * Update harvest status
   * PATCH /api/harvests/:id/status
   */
  async updateStatus(req: AuthRequest, res: Response) {
    try {
      const { id } = req.params;
      const { status, actualDate } = req.body;
      const farmerId = req.user!.userId;

      // Validate status against allowlist
      const validStatuses = ['PLANNED', 'GROWING', 'READY', 'HARVESTED', 'SOLD', 'CANCELLED'];
      if (!status || !validStatuses.includes(status)) {
        return res.status(400).json({ error: 'Invalid status value' });
      }

      // Validate actualDate if provided
      if (actualDate) {
        const parsedDate = new Date(actualDate);
        if (isNaN(parsedDate.getTime())) {
          return res.status(400).json({ error: 'Invalid actualDate' });
        }
      }

      const harvest = await prisma.harvest.findFirst({
        where: { id, farmerId }
      });

      if (!harvest) {
        return res.status(404).json({ error: 'Harvest not found' });
      }

      const updated = await prisma.harvest.update({
        where: { id },
        data: {
          status,
          actualDate: actualDate ? new Date(actualDate) : undefined,
          updatedAt: new Date()
        }
      });

      // If sold, update forecast accuracy with validated price
      if (status === 'SOLD' && req.body.actualPrice) {
        const parsedActualPrice = parseFloat(req.body.actualPrice);
        if (!isNaN(parsedActualPrice) && parsedActualPrice > 0) {
          await this.updateForecastAccuracy(id, parsedActualPrice);
        }
      }

      res.json({ harvest: updated });
    } catch (error) {
      logger.error('Update status error:', error);
      res.status(500).json({ error: 'Failed to update harvest status' });
    }
  }

  // Helper methods
  
  private async createMarketAlert(alertData: Record<string, unknown>) {
    return prisma.marketAlert.create({
      data: {
        ...alertData,
        createdAt: new Date()
      }
    });
  }

  private async notifyBuyers(harvest: Record<string, unknown>, forecast: Record<string, unknown>) {
    // Find buyers interested in this crop type
    const interestedBuyers = await prisma.buyerRequest.findMany({
      where: {
        cropType: harvest.cropType,
        status: 'OPEN',
        quantity: { lte: harvest.quantity },
        neededBy: { gte: harvest.expectedDate }
      }
    });

    // Send alerts to matching buyers
    for (const buyer of interestedBuyers) {
      await this.createMarketAlert({
        type: 'NEW_SUPPLY',
        priority: 'MEDIUM',
        title: `New ${harvest.cropType} Available`,
        message: `${harvest.quantity} ${harvest.unit} of ${harvest.quality || ''} ${harvest.cropType} available on ${new Date(harvest.expectedDate as string).toLocaleDateString()}`,
        targetBuyers: [buyer.buyerId],
        cropType: harvest.cropType,
        affectedRegions: [harvest.farmLocation],
        actionUrl: `/marketplace/harvest/${harvest.id}`
      });
    }
  }

  private async updateForecastAccuracy(harvestId: string, actualPrice: number) {
    const forecasts = await prisma.priceForecast.findMany({
      where: { harvestId },
      orderBy: { generatedAt: 'desc' }
    });

    for (const forecast of forecasts) {
      const accuracy = 100 - Math.abs((actualPrice - forecast.predictedPrice) / actualPrice * 100);
      
      await prisma.priceForecast.update({
        where: { id: forecast.id },
        data: { accuracy: Math.max(0, accuracy) }
      });
    }
  }
}

export const harvestController = new HarvestController();
