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

      // Create harvest record (using Prisma)
      const harvest = await prisma.harvest.create({
        data: {
          farmerId,
          cropType: harvestData.cropType,
          cropVariety: harvestData.cropVariety,
          quantity: parsedQuantity,
          unit: harvestData.unit || 'kg',
          expectedDate: new Date(harvestData.expectedDate),
          farmLocation: harvestData.farmLocation,
          latitude: harvestData.latitude,
          longitude: harvestData.longitude,
          quality: harvestData.quality,
          certifications: harvestData.certifications || [],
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
      const { status, cropType } = req.query;

      const where: Record<string, unknown> = { farmerId };
      if (status) where.status = status;
      if (cropType) where.cropType = cropType;

      const harvests = await prisma.harvest.findMany({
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
        orderBy: { expectedDate: 'asc' }
      });

      res.json({ harvests });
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
        ]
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
        }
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

      // If harvested or sold, update forecast accuracy
      if (status === 'SOLD' && req.body.actualPrice) {
        await this.updateForecastAccuracy(id, req.body.actualPrice);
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
        message: `${harvest.quantity} ${harvest.unit} of ${harvest.quality || ''} ${harvest.cropType} available on ${harvest.expectedDate.toLocaleDateString()}`,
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
