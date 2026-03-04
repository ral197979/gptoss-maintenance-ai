import { Router } from 'express';
import { authenticate, authorize } from '../middleware/auth.middleware';
import { AnalyticsController } from '../controllers/admin/analytics.controller';

const router = Router();
const analyticsController = new AnalyticsController();

// All admin routes require authentication + ADMIN role
router.use(authenticate, authorize('ADMIN'));

// GET /api/v1/admin/dashboard - Dashboard stats
router.get('/dashboard', (req, res) => analyticsController.getDashboardStats(req, res));

// GET /api/v1/admin/users - User analytics
router.get('/users', (req, res) => analyticsController.getUserAnalytics(req, res));

// GET /api/v1/admin/fintech - Fintech analytics
router.get('/fintech', (req, res) => analyticsController.getFintechAnalytics(req, res));

// GET /api/v1/admin/sales - Sales analytics
router.get('/sales', (req, res) => analyticsController.getSalesAnalytics(req, res));

// GET /api/v1/admin/export - Export data
router.get('/export', (req, res) => analyticsController.exportData(req, res));

export default router;
