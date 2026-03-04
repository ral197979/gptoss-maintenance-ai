import { Request, Response } from 'express';
import { twoFactorAuthService } from '../../services/auth/two-factor.service';
import logger from '../../utils/logger';

export class TwoFactorController {
  /**
   * Setup 2FA - Generate QR code
   */
  async setup(req: Request, res: Response) {
    try {
      const userId = req.user?.userId;
      const email = req.user?.email;

      if (!userId || !email) {
        return res.status(401).json({ error: 'Unauthorized' });
      }

      const result = await twoFactorAuthService.generateSecret(userId, email);

      res.json({
        message: 'Scan the QR code with your authenticator app',
        qrCode: result.qrCode,
        secret: result.secret,
        manualEntryKey: result.manualEntryKey
      });
    } catch (error) {
      logger.error('2FA setup error:', error);
      res.status(500).json({ error: 'Failed to setup 2FA' });
    }
  }

  /**
   * Verify and enable 2FA
   */
  async verify(req: Request, res: Response) {
    try {
      const userId = req.user?.userId;
      const { token } = req.body;

      if (!userId) {
        return res.status(401).json({ error: 'Unauthorized' });
      }

      if (!token) {
        return res.status(400).json({ error: 'Token required' });
      }

      const verified = await twoFactorAuthService.verifyAndEnable(userId, token);

      if (verified) {
        res.json({
          message: '2FA enabled successfully',
          enabled: true
        });
      } else {
        res.status(400).json({ error: 'Invalid token' });
      }
    } catch (error) {
      logger.error('2FA verification error:', error);
      res.status(500).json({ error: 'Failed to verify 2FA' });
    }
  }

  /**
   * Verify 2FA token during login
   */
  async validateToken(req: Request, res: Response) {
    try {
      const { userId, token, backupCode } = req.body;

      if (!userId) {
        return res.status(400).json({ error: 'User ID required' });
      }

      let verified = false;

      if (token) {
        verified = await twoFactorAuthService.verifyToken(userId, token);
      } else if (backupCode) {
        verified = await twoFactorAuthService.verifyBackupCode(userId, backupCode);
      } else {
        return res.status(400).json({ error: 'Token or backup code required' });
      }

      if (verified) {
        res.json({ verified: true });
      } else {
        res.status(400).json({ error: 'Invalid token or backup code' });
      }
    } catch (error) {
      logger.error('2FA validation error:', error);
      res.status(500).json({ error: 'Failed to validate 2FA token' });
    }
  }

  /**
   * Disable 2FA
   */
  async disable(req: Request, res: Response) {
    try {
      const userId = req.user?.userId;
      const { password } = req.body;

      if (!userId) {
        return res.status(401).json({ error: 'Unauthorized' });
      }

      if (!password) {
        return res.status(400).json({ error: 'Password required' });
      }

      await twoFactorAuthService.disable(userId, password);

      res.json({
        message: '2FA disabled successfully',
        enabled: false
      });
    } catch (error) {
      logger.error('2FA disable error:', error);
      res.status(500).json({ error: 'Failed to disable 2FA' });
    }
  }

  /**
   * Regenerate backup codes
   */
  async regenerateBackupCodes(req: Request, res: Response) {
    try {
      const userId = req.user?.userId;

      if (!userId) {
        return res.status(401).json({ error: 'Unauthorized' });
      }

      const backupCodes = await twoFactorAuthService.regenerateBackupCodes(userId);

      res.json({
        message: 'Backup codes regenerated. Save these codes securely!',
        backupCodes
      });
    } catch (error) {
      logger.error('Backup codes regeneration error:', error);
      res.status(500).json({ error: 'Failed to regenerate backup codes' });
    }
  }

  /**
   * Get 2FA status
   */
  async getStatus(req: Request, res: Response) {
    try {
      const userId = req.user?.userId;

      if (!userId) {
        return res.status(401).json({ error: 'Unauthorized' });
      }

      const [enabled, backupCodesStatus] = await Promise.all([
        twoFactorAuthService.isEnabled(userId),
        twoFactorAuthService.getBackupCodesStatus(userId)
      ]);

      res.json({
        enabled,
        backupCodes: backupCodesStatus
      });
    } catch (error) {
      logger.error('2FA status error:', error);
      res.status(500).json({ error: 'Failed to get 2FA status' });
    }
  }
}
