import { Router } from 'express';
import { authenticate } from '../middleware/auth.middleware';

const router = Router();

// GET /api/users/me - Get current user
router.get('/me', authenticate, async (req, res) => {
  res.json({ success: true, data: {} });
});

export default router;
