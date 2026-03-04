import { PrismaClient, Prisma } from '@prisma/client';
import { fileUploadService } from '../upload/file-upload.service';
import logger from '../../utils/logger';

const prisma = new PrismaClient();

export interface KYCDocument {
  type: 'ID_CARD' | 'PASSPORT' | 'DRIVERS_LICENSE' | 'BUSINESS_REGISTRATION' | 'TAX_ID' | 'PROOF_OF_ADDRESS';
  frontImage: string;
  backImage?: string;
  number: string;
  expiryDate?: Date;
}

export interface KYCData {
  userId: string;
  fullName: string;
  dateOfBirth: Date;
  nationality: string;
  address: {
    street: string;
    city: string;
    state: string;
    postalCode: string;
    country: string;
  };
  phone: string;
  email: string;
  documents: KYCDocument[];
  businessInfo?: {
    name: string;
    registrationNumber: string;
    type: string;
    address: string;
  };
}

export type KYCStatus = 
  | 'PENDING' 
  | 'IN_REVIEW' 
  | 'APPROVED' 
  | 'REJECTED' 
  | 'REQUIRES_ADDITIONAL_INFO';

export type KYCLevel = 
  | 'BASIC'      // Email verified only
  | 'STANDARD'   // ID + Address verification
  | 'ENHANCED'   // Standard + Additional docs
  | 'BUSINESS';  // Business verification

export class KYCVerificationService {
  /**
   * Submit KYC application
   */
  async submitKYC(data: KYCData): Promise<{
    id: string;
    status: KYCStatus;
    message: string;
  }> {
    try {
      // Create KYC record
      const kyc = await prisma.kYCVerification.create({
        data: {
          userId: data.userId,
          fullName: data.fullName,
          dateOfBirth: data.dateOfBirth,
          nationality: data.nationality,
          address: data.address,
          phone: data.phone,
          email: data.email,
          documents: data.documents as Prisma.InputJsonValue,
          businessInfo: data.businessInfo as Prisma.InputJsonValue,
          status: 'PENDING',
          level: data.businessInfo ? 'BUSINESS' : 'STANDARD',
          submittedAt: new Date()
        }
      });

      // Auto-verify basic checks
      const autoVerificationResult = await this.performAutoVerification(kyc.id);

      return {
        id: kyc.id,
        status: autoVerificationResult.approved ? 'IN_REVIEW' : 'REQUIRES_ADDITIONAL_INFO',
        message: autoVerificationResult.approved
          ? 'KYC submitted successfully. Under review.'
          : autoVerificationResult.reason || 'Additional information required.'
      };
    } catch (error) {
      logger.error('KYC submission error:', error);
      throw new Error('Failed to submit KYC');
    }
  }

  /**
   * Perform automatic verification checks
   */
  private async performAutoVerification(kycId: string): Promise<{
    approved: boolean;
    reason?: string;
    checks: Record<string, boolean>;
  }> {
    const kyc = await prisma.kYCVerification.findUnique({
      where: { id: kycId }
    });

    if (!kyc) {
      return { approved: false, reason: 'KYC not found', checks: {} };
    }

    const checks: Record<string, boolean> = {};

    // Check 1: Age verification (must be 18+)
    const age = this.calculateAge(kyc.dateOfBirth);
    checks.ageVerification = age >= 18;

    // Check 2: Required documents present
    const documents = kyc.documents as unknown as KYCDocument[];
    checks.documentsPresent = documents && documents.length > 0;

    // Check 3: Document not expired
    checks.documentsValid = documents.every(doc => {
      if (!doc.expiryDate) return true;
      return new Date(doc.expiryDate) > new Date();
    });

    // Check 4: Name consistency
    checks.nameConsistency = this.checkNameConsistency(kyc.fullName);

    // Check 5: Address format valid
    const address = kyc.address as Record<string, string>;
    checks.addressValid = !!(
      address.street &&
      address.city &&
      address.country
    );

    // Check 6: Phone format valid
    checks.phoneValid = this.validatePhoneNumber(kyc.phone);

    // Check 7: Email format valid
    checks.emailValid = this.validateEmail(kyc.email);

    // Overall approval
    const allPassed = Object.values(checks).every(check => check);

    // Save verification checks
    await prisma.kYCVerification.update({
      where: { id: kycId },
      data: {
        verificationChecks: checks as Prisma.InputJsonValue,
        status: allPassed ? 'IN_REVIEW' : 'REQUIRES_ADDITIONAL_INFO'
      }
    });

    return {
      approved: allPassed,
      reason: allPassed ? undefined : this.getFailureReason(checks),
      checks
    };
  }

  /**
   * Manual review and approval
   */
  async reviewKYC(
    kycId: string,
    adminId: string,
    decision: 'APPROVED' | 'REJECTED',
    notes?: string
  ): Promise<void> {
    await prisma.kYCVerification.update({
      where: { id: kycId },
      data: {
        status: decision,
        reviewedBy: adminId,
        reviewedAt: new Date(),
        reviewNotes: notes
      }
    });

    // Update user status
    const kyc = await prisma.kYCVerification.findUnique({
      where: { id: kycId },
      select: { userId: true, level: true }
    });

    if (kyc && decision === 'APPROVED') {
      await prisma.user.update({
        where: { id: kyc.userId },
        data: {
          kycStatus: 'VERIFIED',
          kycLevel: kyc.level
        }
      });

      // Send approval notification
      // await notificationService.sendKYCApproval(kyc.userId);
    } else if (kyc && decision === 'REJECTED') {
      await prisma.user.update({
        where: { id: kyc.userId },
        data: {
          kycStatus: 'REJECTED'
        }
      });

      // Send rejection notification
      // await notificationService.sendKYCRejection(kyc.userId, notes);
    }
  }

  /**
   * Get KYC status for user
   */
  async getKYCStatus(userId: string) {
    const kyc = await prisma.kYCVerification.findFirst({
      where: { userId },
      orderBy: { submittedAt: 'desc' }
    });

    if (!kyc) {
      return {
        status: 'NOT_SUBMITTED',
        level: 'BASIC',
        canTransact: false
      };
    }

    return {
      id: kyc.id,
      status: kyc.status,
      level: kyc.level,
      submittedAt: kyc.submittedAt,
      reviewedAt: kyc.reviewedAt,
      canTransact: kyc.status === 'APPROVED',
      verificationChecks: kyc.verificationChecks
    };
  }

  /**
   * Request additional information
   */
  async requestAdditionalInfo(
    kycId: string,
    adminId: string,
    requiredInfo: string[]
  ): Promise<void> {
    await prisma.kYCVerification.update({
      where: { id: kycId },
      data: {
        status: 'REQUIRES_ADDITIONAL_INFO',
        reviewedBy: adminId,
        reviewedAt: new Date(),
        additionalInfoRequired: requiredInfo as Prisma.InputJsonValue
      }
    });

    // Send notification to user
    const kyc = await prisma.kYCVerification.findUnique({
      where: { id: kycId },
      select: { userId: true }
    });

    if (kyc) {
      // await notificationService.sendKYCAdditionalInfoRequest(kyc.userId, requiredInfo);
    }
  }

  /**
   * Update KYC with additional information
   */
  async updateKYC(
    kycId: string,
    updates: Partial<KYCData>
  ): Promise<void> {
    await prisma.kYCVerification.update({
      where: { id: kycId },
      data: {
        ...updates,
        status: 'IN_REVIEW',
        updatedAt: new Date()
      } as Record<string, unknown>
    });

    // Re-run auto verification
    await this.performAutoVerification(kycId);
  }

  /**
   * Get pending KYC applications for admin review
   */
  async getPendingKYCs(limit: number = 50) {
    return await prisma.kYCVerification.findMany({
      where: {
        status: { in: ['PENDING', 'IN_REVIEW'] }
      },
      include: {
        user: {
          select: {
            id: true,
            email: true,
            firstName: true,
            lastName: true,
            role: true
          }
        }
      },
      orderBy: { submittedAt: 'asc' },
      take: limit
    });
  }

  /**
   * Get KYC statistics
   */
  async getKYCStats() {
    const [total, pending, approved, rejected, inReview] = await Promise.all([
      prisma.kYCVerification.count(),
      prisma.kYCVerification.count({ where: { status: 'PENDING' } }),
      prisma.kYCVerification.count({ where: { status: 'APPROVED' } }),
      prisma.kYCVerification.count({ where: { status: 'REJECTED' } }),
      prisma.kYCVerification.count({ where: { status: 'IN_REVIEW' } })
    ]);

    return {
      total,
      pending,
      approved,
      rejected,
      inReview,
      approvalRate: total > 0 ? (approved / total) * 100 : 0
    };
  }

  /**
   * Verify transaction limits based on KYC level
   */
  async checkTransactionLimit(
    userId: string,
    amount: number
  ): Promise<{ allowed: boolean; limit: number; reason?: string }> {
    const user = await prisma.user.findUnique({
      where: { id: userId },
      select: { kycLevel: true, kycStatus: true }
    });

    if (!user) {
      return { allowed: false, limit: 0, reason: 'User not found' };
    }

    const limits: Record<string, number> = {
      BASIC: 100,      // $100 limit
      STANDARD: 5000,  // $5,000 limit
      ENHANCED: 50000, // $50,000 limit
      BUSINESS: 200000 // $200,000 limit
    };

    const limit = limits[user.kycLevel || 'BASIC'] || 0;

    if (user.kycStatus !== 'VERIFIED') {
      return {
        allowed: false,
        limit,
        reason: 'KYC verification required'
      };
    }

    if (amount > limit) {
      return {
        allowed: false,
        limit,
        reason: `Transaction exceeds ${user.kycLevel} level limit of $${limit}`
      };
    }

    return { allowed: true, limit };
  }

  // Helper methods

  private calculateAge(dateOfBirth: Date): number {
    const today = new Date();
    const birthDate = new Date(dateOfBirth);
    let age = today.getFullYear() - birthDate.getFullYear();
    const monthDiff = today.getMonth() - birthDate.getMonth();
    
    if (monthDiff < 0 || (monthDiff === 0 && today.getDate() < birthDate.getDate())) {
      age--;
    }
    
    return age;
  }

  private checkNameConsistency(fullName: string): boolean {
    // Basic check: name should have at least first and last name
    const parts = fullName.trim().split(/\s+/);
    return parts.length >= 2 && parts.every(part => part.length > 0);
  }

  private validatePhoneNumber(phone: string): boolean {
    // Basic phone validation (international format)
    const phoneRegex = /^\+?[1-9]\d{1,14}$/;
    return phoneRegex.test(phone.replace(/[\s-()]/g, ''));
  }

  private validateEmail(email: string): boolean {
    const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
    return emailRegex.test(email);
  }

  private getFailureReason(checks: Record<string, boolean>): string {
    const failed = Object.entries(checks)
      .filter(([_, passed]) => !passed)
      .map(([check]) => check);

    if (failed.length === 0) return 'Unknown error';

    const reasons: Record<string, string> = {
      ageVerification: 'Must be 18 years or older',
      documentsPresent: 'Identity documents required',
      documentsValid: 'Documents expired or invalid',
      nameConsistency: 'Full name must include first and last name',
      addressValid: 'Complete address required',
      phoneValid: 'Valid phone number required',
      emailValid: 'Valid email address required'
    };

    return failed.map(check => reasons[check] || check).join('; ');
  }
}

export const kycVerificationService = new KYCVerificationService();
