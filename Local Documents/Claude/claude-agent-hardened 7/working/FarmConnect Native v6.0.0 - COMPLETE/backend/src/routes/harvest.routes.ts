import express from 'express';
import { harvestController } from '../controllers/harvest/harvest.controller';
import { authenticate } from '../middleware/auth.middleware';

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
    const { days = 90 } = req.query;

    const history = await prisma.marketData.findMany({
      where: {
        cropType,
        date: {
          gte: new Date(Date.now() - Number(days) * 24 * 60 * 60 * 1000)
        }
      },
      orderBy: { date: 'asc' }
    });

    res.json({ history });
  } catch (error) {
    res.status(500).json({ error: 'Failed to fetch price history' });
  }
});

// Get market trends
router.get('/market/trends', async (req, res) => {
  try {
    const { cropType, region } = req.query;

    const where: any = {};
    if (cropType) where.cropType = cropType;
    if (region) where.region = region;

    const trends = await prisma.marketData.findMany({
      where,
      orderBy: { date: 'desc' },
      take: 30
    });

    res.json({ trends });
  } catch (error) {
    res.status(500).json({ error: 'Failed to fetch market trends' });
  }
});

/**
 * Buyer Matching
 */

// Get matching buyer requests
router.get('/:id/buyers', async (req, res) => {
  try {
    const { id } = req.params;
    const farmerId = req.user.id;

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
    res.status(500).json({ error: 'Failed to fetch buyers' });
  }
});

export default router;
