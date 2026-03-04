import express from 'express';
import { harvestController } from '../controllers/harvest/harvest.controller';
import { authenticate, AuthRequest } from '../middleware/auth.middleware';
import prisma from '../lib/prisma';
import logger from '../utils/logger';

const router = express.Router();

// All routes require authentication
router.use(authenticate);

/**
 * Harvest Management
 */

// Create new harvest
router.post('/', harvestController.createHarvest.bind(harvestController));

// Get all harvests for authenticated farmer
router.get('/', harvestController.getHarvests.bind(harvestController));

// Get detailed forecast for specific harvest
router.get('/:id/forecast', harvestController.getForecast.bind(harvestController));

// Update harvest status
router.patch('/:id/status', harvestController.updateStatus.bind(harvestController));

// Join aggregation group
router.post('/:id/join-aggregation', harvestController.joinAggregation.bind(harvestController));

/**
 * Market Intelligence
 */

// Get market alerts
router.get('/alerts', harvestController.getAlerts.bind(harvestController));

// Get aggregation opportunities
router.get('/aggregation-opportunities', harvestController.getAggregationOpportunities.bind(harvestController));

/**
 * Price Analytics
 */

// Get price history for crop type
router.get('/prices/:cropType/history', async (req, res) => {
  try {
    const { cropType } = req.params;
    const rawDays = Number(req.query.days) || 90;
    const days = Math.min(Math.max(1, rawDays), 365);

    const history = await prisma.marketData.findMany({
      where: {
        cropType: String(cropType).slice(0, 100),
        date: {
          gte: new Date(Date.now() - days * 24 * 60 * 60 * 1000)
        }
      },
      orderBy: { date: 'asc' },
      take: 1000
    });

    res.json({ history });
  } catch (error) {
    logger.error('Failed to fetch price history:', error);
    res.status(500).json({ error: 'Failed to fetch price history' });
  }
});

// Get market trends
router.get('/market/trends', async (req, res) => {
  try {
    const { cropType, region } = req.query;

    const where: Record<string, string> = {};
    if (cropType) where.cropType = String(cropType).slice(0, 100);
    if (region) where.region = String(region).slice(0, 100);

    const trends = await prisma.marketData.findMany({
      where,
      orderBy: { date: 'desc' },
      take: 30
    });

    res.json({ trends });
  } catch (error) {
    logger.error('Failed to fetch market trends:', error);
    res.status(500).json({ error: 'Failed to fetch market trends' });
  }
});

/**
 * Buyer Matching
 */

// Get matching buyer requests
router.get('/:id/buyers', async (req: AuthRequest, res) => {
  try {
    const { id } = req.params;
    const farmerId = req.user!.userId;

    const harvest = await prisma.harvest.findFirst({
      where: { id, farmerId }
    });

    if (!harvest) {
      return res.status(404).json({ error: 'Harvest not found' });
    }

    const buyers = await prisma.buyerRequest.findMany({
      where: {
        cropType: harvest.cropType,
        quantity: { lte: harvest.quantity * 1.2 },
        status: 'OPEN',
        neededBy: { gte: harvest.expectedDate }
      },
      include: {
        buyer: {
          select: {
            id: true,
            name: true,
            email: true,
            phone: true
          }
        }
      }
    });

    res.json({ buyers });
  } catch (error) {
    logger.error('Failed to fetch buyers:', error);
    res.status(500).json({ error: 'Failed to fetch buyers' });
  }
});

export default router;
