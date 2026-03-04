import * as speakeasy from 'speakeasy';
import * as QRCode from 'qrcode';
import { PrismaClient } from '@prisma/client';

const prisma = new PrismaClient();

export class TwoFactorAuthService {
  /**
   * Generate 2FA secret for user
   */
  async generateSecret(userId: string, email: string) {
    const secret = speakeasy.generateSecret({
      name: `FarmConnect (${email})`,
      issuer: 'FarmConnect'
    });

    // Save secret to database
    await prisma.user.update({
      where: { id: userId },
      data: {
        twoFactorSecret: secret.base32,
        twoFactorEnabled: false // Not enabled until verified
      }
    });

    // Generate QR code
    const qrCodeUrl = await QRCode.toDataURL(secret.otpauth_url!);

    return {
      secret: secret.base32,
      qrCode: qrCodeUrl,
      manualEntryKey: secret.base32
    };
  }

  /**
   * Verify 2FA token and enable 2FA
   */
  async verifyAndEnable(userId: string, token: string): Promise<boolean> {
    const user = await prisma.user.findUnique({
      where: { id: userId },
      select: { twoFactorSecret: true }
    });

    if (!user || !user.twoFactorSecret) {
      throw new Error('2FA not set up for this user');
    }

    const verified = speakeasy.totp.verify({
      secret: user.twoFactorSecret,
      encoding: 'base32',
      token,
      window: 2 // Allow 2 time steps before/after
    });

    if (verified) {
      // Enable 2FA
      await prisma.user.update({
        where: { id: userId },
        data: { twoFactorEnabled: true }
      });
      
      // Generate backup codes
      const backupCodes = this.generateBackupCodes();
      await prisma.twoFactorBackupCode.createMany({
        data: backupCodes.map(code => ({
          userId,
          code,
          used: false
        }))
      });

      return true;
    }

    return false;
  }

  /**
   * Verify 2FA token during login
   */
  async verifyToken(userId: string, token: string): Promise<boolean> {
    const user = await prisma.user.findUnique({
      where: { id: userId },
      select: { twoFactorSecret: true, twoFactorEnabled: true }
    });

    if (!user || !user.twoFactorEnabled || !user.twoFactorSecret) {
      return false;
    }

    return speakeasy.totp.verify({
      secret: user.twoFactorSecret,
      encoding: 'base32',
      token,
      window: 2
    });
  }

  /**
   * Verify backup code
   */
  async verifyBackupCode(userId: string, code: string): Promise<boolean> {
    const backupCode = await prisma.twoFactorBackupCode.findFirst({
      where: {
        userId,
        code,
        used: false
      }
    });

    if (backupCode) {
      // Mark as used
      await prisma.twoFactorBackupCode.update({
        where: { id: backupCode.id },
        data: { used: true }
      });
      return true;
    }

    return false;
  }

  /**
   * Disable 2FA for user
   */
  async disable(userId: string, password: string): Promise<void> {
    // In production, verify password first
    await prisma.user.update({
      where: { id: userId },
      data: {
        twoFactorEnabled: false,
        twoFactorSecret: null
      }
    });

    // Delete backup codes
    await prisma.twoFactorBackupCode.deleteMany({
      where: { userId }
    });
  }

  /**
   * Regenerate backup codes
   */
  async regenerateBackupCodes(userId: string): Promise<string[]> {
    // Delete old codes
    await prisma.twoFactorBackupCode.deleteMany({
      where: { userId }
    });

    // Generate new codes
    const backupCodes = this.generateBackupCodes();
    await prisma.twoFactorBackupCode.createMany({
      data: backupCodes.map(code => ({
        userId,
        code,
        used: false
      }))
    });

    return backupCodes;
  }

  /**
   * Generate random backup codes
   */
  private generateBackupCodes(count: number = 10): string[] {
    const codes: string[] = [];
    for (let i = 0; i < count; i++) {
      const code = Math.random().toString(36).substring(2, 10).toUpperCase();
      codes.push(code);
    }
    return codes;
  }

  /**
   * Check if user has 2FA enabled
   */
  async isEnabled(userId: string): Promise<boolean> {
    const user = await prisma.user.findUnique({
      where: { id: userId },
      select: { twoFactorEnabled: true }
    });
    return user?.twoFactorEnabled || false;
  }

  /**
   * Get backup codes status
   */
  async getBackupCodesStatus(userId: string) {
    const codes = await prisma.twoFactorBackupCode.findMany({
      where: { userId },
      select: { used: true }
    });

    return {
      total: codes.length,
      used: codes.filter(c => c.used).length,
      remaining: codes.filter(c => !c.used).length
    };
  }
}

export const twoFactorAuthService = new TwoFactorAuthService();
