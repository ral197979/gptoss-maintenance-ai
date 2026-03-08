import { Response } from 'express';
import crypto from 'crypto';
import { AuthRequest } from '../middleware/auth.middleware';
import loanService from '../services/fintech/loan-management.service';
import insuranceService from '../services/fintech/parametric-insurance.service';
import creditScoringService from '../services/ai/credit-scoring.service';
import prisma from '../lib/prisma';
import logger from '../utils/logger';

export const fintechController = {
  // ==========================================
  // CREDIT PROFILE & SCORING
  // ==========================================

  /**
   * Get farmer's credit profile
   */
  getCreditProfile: async (req: AuthRequest, res: Response) => {
    try {
      const farmerId = req.user!.userId;

      let profile = await prisma.farmCreditProfile.findUnique({
        where: { farmerId },
        include: {
          riskAssessments: {
            orderBy: { assessedAt: 'desc' },
            take: 5,
          },
        },
      });

      if (!profile) {
        // Create new profile
        const farmer = await prisma.user.findUnique({
          where: { id: farmerId },
          include: { products: true, harvests: true },
        });

        const creditScore = await creditScoringService.calculateCreditScore({
          farmerId,
          cropTypes: farmer?.products?.map(p => p.category) || [],
          historicalYields: farmer?.harvests?.map(h => h.quantity) || [],
        });

        profile = await prisma.farmCreditProfile.create({
          data: {
            farmerId,
            creditScore: creditScore.creditScore,
            riskCategory: creditScore.riskCategory,
            riskScore: creditScore.riskScore,
            defaultProbability: creditScore.defaultProbability,
            maxLoanAmount: creditScore.maxLoanAmount,
            maxInsuranceCoverage: creditScore.maxInsuranceCoverage,
          },
        });
      }

      res.json({ success: true, profile });
    } catch (error) {
      logger.error('Get credit profile error:', error);
      res.status(500).json({ error: 'Internal server error' });
    }
  },

  /**
   * Request credit score update
   */
  updateCreditScore: async (req: AuthRequest, res: Response) => {
    try {
      const farmerId = req.user!.userId;

      // Get farmer data
      const farmer = await prisma.user.findUnique({
        where: { id: farmerId },
        include: {
          products: true,
          harvests: true,
        },
      });

      // Calculate new score
      const result = await creditScoringService.calculateCreditScore({
        farmerId,
        farmSize: req.body.farmSize,
        yearsOfFarming: req.body.yearsOfFarming,
        cropTypes: farmer?.products?.map(p => p.category) || [],
        historicalYields: farmer?.harvests?.map(h => h.quantity) || [],
        avgRevenue: req.body.avgRevenue,
        location: req.body.location,
      });

      // Update profile
      const profile = await prisma.farmCreditProfile.upsert({
        where: { farmerId },
        update: {
          creditScore: result.creditScore,
          riskCategory: result.riskCategory,
          riskScore: result.riskScore,
          defaultProbability: result.defaultProbability,
          maxLoanAmount: result.maxLoanAmount,
          maxInsuranceCoverage: result.maxInsuranceCoverage,
          farmSize: req.body.farmSize,
          yearsOfFarming: req.body.yearsOfFarming,
          avgProfitMargin: req.body.avgProfitMargin,
        },
        create: {
          farmerId,
          creditScore: result.creditScore,
          riskCategory: result.riskCategory,
          riskScore: result.riskScore,
          defaultProbability: result.defaultProbability,
          maxLoanAmount: result.maxLoanAmount,
          maxInsuranceCoverage: result.maxInsuranceCoverage,
        },
      });

      res.json({ success: true, profile, analysis: result });
    } catch (error) {
      logger.error('Update credit score error:', error);
      res.status(500).json({ error: 'Internal server error' });
    }
  },

  // ==========================================
  // LOANS
  // ==========================================

  /**
   * Apply for a loan
   */
  applyForLoan: async (req: AuthRequest, res: Response) => {
    try {
      const farmerId = req.user!.userId;
      const { purpose, purposeDetails, amount, termMonths } = req.body;

      if (!purpose || !amount || !termMonths) {
        return res.status(400).json({ error: 'Missing required fields' });
      }

      const parsedAmount = parseFloat(amount);
      const parsedTermMonths = parseInt(termMonths, 10);
      if (isNaN(parsedAmount) || parsedAmount <= 0 || isNaN(parsedTermMonths) || parsedTermMonths <= 0) {
        return res.status(400).json({ error: 'Invalid amount or term' });
      }

      const result = await loanService.applyForLoan({
        farmerId,
        purpose,
        purposeDetails,
        amount: parsedAmount,
        termMonths: parsedTermMonths,
      });

      res.json({ success: true, ...result });
    } catch (error) {
      logger.error('Loan application error:', error);
      res.status(500).json({ error: 'Internal server error' });
    }
  },

  /**
   * Get all farmer's loans
   */
  getLoans: async (req: AuthRequest, res: Response) => {
    try {
      const farmerId = req.user!.userId;

      const summary = await loanService.getFarmerLoanSummary(farmerId);

      res.json({ success: true, ...summary });
    } catch (error) {
      logger.error('Get loans error:', error);
      res.status(500).json({ error: 'Internal server error' });
    }
  },

  /**
   * Get loan details
   */
  getLoanDetails: async (req: AuthRequest, res: Response) => {
    try {
      const { loanId } = req.params;
      const farmerId = req.user!.userId;

      const details = await loanService.getLoanDetails(loanId);

      // Verify ownership
      if (details.loan.farmerId !== farmerId) {
        return res.status(403).json({ error: 'Unauthorized' });
      }

      res.json({ success: true, ...details });
    } catch (error) {
      logger.error('Get loan details error:', error);
      res.status(500).json({ error: 'Internal server error' });
    }
  },

  /**
   * Make loan payment
   */
  makeLoanPayment: async (req: AuthRequest, res: Response) => {
    try {
      const { loanId } = req.params;
      const { amount, paymentMethod } = req.body;
      const farmerId = req.user!.userId;

      const parsedAmount = parseFloat(amount);
      if (isNaN(parsedAmount) || parsedAmount <= 0) {
        return res.status(400).json({ error: 'Invalid payment amount' });
      }

      // Verify ownership
      const loan = await prisma.loan.findUnique({ where: { id: loanId } });
      if (!loan || loan.farmerId !== farmerId) {
        return res.status(403).json({ error: 'Unauthorized' });
      }

      const payment = await loanService.processPayment(
        loanId,
        parsedAmount,
        paymentMethod
      );

      res.json({ success: true, payment });
    } catch (error) {
      logger.error('Loan payment error:', error);
      res.status(500).json({ error: 'Internal server error' });
    }
  },

  // ==========================================
  // INSURANCE
  // ==========================================

  /**
   * Get insurance quote
   */
  getInsuranceQuote: async (req: AuthRequest, res: Response) => {
    try {
      const farmerId = req.user!.userId;
      const { cropType, farmSize, coverageAmount, location } = req.body;

      if (!cropType || !farmSize || !coverageAmount) {
        return res.status(400).json({ error: 'Missing required fields' });
      }

      const parsedFarmSize = parseFloat(farmSize);
      const parsedCoverage = parseFloat(coverageAmount);
      if (isNaN(parsedFarmSize) || parsedFarmSize <= 0 || isNaN(parsedCoverage) || parsedCoverage <= 0) {
        return res.status(400).json({ error: 'Invalid farm size or coverage amount' });
      }

      const quote = await insuranceService.getInsuranceQuote({
        farmerId,
        cropType,
        farmSize: parsedFarmSize,
        coverageAmount: parsedCoverage,
        location,
      });

      res.json({ success: true, quote });
    } catch (error) {
      logger.error('Insurance quote error:', error);
      res.status(500).json({ error: 'Internal server error' });
    }
  },

  /**
   * Purchase insurance policy
   */
  purchaseInsurance: async (req: AuthRequest, res: Response) => {
    try {
      const farmerId = req.user!.userId;
      const {
        cropType,
        farmLocation,
        farmSize,
        coverageAmount,
        premium,
        startDate,
        endDate,
        triggers,
      } = req.body;

      // Validate numeric fields
      const parsedFarmSize = parseFloat(farmSize);
      const parsedCoverage = parseFloat(coverageAmount);
      const parsedPremium = parseFloat(premium);
      if (isNaN(parsedFarmSize) || parsedFarmSize <= 0 || isNaN(parsedCoverage) || parsedCoverage <= 0 || isNaN(parsedPremium) || parsedPremium <= 0) {
        return res.status(400).json({ error: 'Invalid farm size, coverage amount, or premium' });
      }

      // Get credit profile
      const profile = await prisma.farmCreditProfile.findUnique({
        where: { farmerId },
      });

      if (!profile) {
        return res.status(400).json({ error: 'Credit profile required' });
      }

      // Validate premium against server-calculated quote to prevent client-side manipulation
      const serverQuote = await insuranceService.getInsuranceQuote({
        farmerId,
        cropType,
        farmSize: parsedFarmSize,
        coverageAmount: parsedCoverage,
        location: farmLocation,
      });
      const expectedPremium = parseFloat(String(serverQuote.premium || serverQuote.monthlyPremium || 0));
      if (expectedPremium > 0 && parsedPremium < expectedPremium * 0.95) {
        return res.status(400).json({ error: 'Premium amount is below the minimum calculated quote' });
      }

      const policy = await insuranceService.createInsurancePolicy({
        farmerId,
        creditProfileId: profile.id,
        cropType,
        farmLocation,
        farmSize: parsedFarmSize,
        coverageAmount: parsedCoverage,
        premium: parsedPremium,
        startDate: new Date(startDate),
        endDate: new Date(endDate),
        triggers: triggers || [],
      });

      // Record revenue
      await prisma.fintechRevenue.create({
        data: {
          revenueType: 'INSURANCE_PREMIUM_COMMISSION',
          sourceId: policy.id,
          amount: parseFloat(policy.platformFee.toString()),
          description: `Insurance premium commission for ${policy.policyNumber}`,
          farmerId,
        },
      });

      res.json({ success: true, policy });
    } catch (error) {
      logger.error('Purchase insurance error:', error);
      res.status(500).json({ error: 'Internal server error' });
    }
  },

  /**
   * Get all insurance policies
   */
  getInsurancePolicies: async (req: AuthRequest, res: Response) => {
    try {
      const farmerId = req.user!.userId;

      const policies = await prisma.insurancePolicy.findMany({
        where: { farmerId },
        include: {
          triggers: true,
          claims: true,
        },
        orderBy: { createdAt: 'desc' },
      });

      const activePolicies = policies.filter(p => p.status === 'ACTIVE');
      const totalCoverage = activePolicies.reduce(
        (sum, p) => sum + parseFloat(p.coverageAmount.toString()),
        0
      );
      const totalPremiums = policies.reduce(
        (sum, p) => sum + parseFloat(p.premium.toString()),
        0
      );

      res.json({
        success: true,
        policies,
        summary: {
          totalPolicies: policies.length,
          activePolicies: activePolicies.length,
          totalCoverage,
          totalPremiums,
        },
      });
    } catch (error) {
      logger.error('Get insurance policies error:', error);
      res.status(500).json({ error: 'Internal server error' });
    }
  },

  /**
   * Get policy details
   */
  getPolicyDetails: async (req: AuthRequest, res: Response) => {
    try {
      const { policyId } = req.params;
      const farmerId = req.user!.userId;

      const policy = await prisma.insurancePolicy.findUnique({
        where: { id: policyId },
        include: {
          triggers: true,
          claims: {
            orderBy: { createdAt: 'desc' },
          },
        },
      });

      if (!policy || policy.farmerId !== farmerId) {
        return res.status(403).json({ error: 'Unauthorized' });
      }

      res.json({ success: true, policy });
    } catch (error) {
      logger.error('Get policy details error:', error);
      res.status(500).json({ error: 'Internal server error' });
    }
  },

  /**
   * File insurance claim (manual)
   */
  fileInsuranceClaim: async (req: AuthRequest, res: Response) => {
    try {
      const { policyId } = req.params;
      const farmerId = req.user!.userId;
      const { claimReason, evidenceDescription, photos } = req.body;

      if (!claimReason || typeof claimReason !== 'string' || claimReason.trim().length === 0) {
        return res.status(400).json({ error: 'Claim reason is required' });
      }

      if (claimReason.length > 1000) {
        return res.status(400).json({ error: 'Claim reason must be under 1000 characters' });
      }

      if (evidenceDescription && typeof evidenceDescription === 'string' && evidenceDescription.length > 2000) {
        return res.status(400).json({ error: 'Evidence description must be under 2000 characters' });
      }

      if (photos && !Array.isArray(photos)) {
        return res.status(400).json({ error: 'Photos must be an array' });
      }

      // Verify ownership
      const policy = await prisma.insurancePolicy.findUnique({
        where: { id: policyId },
      });

      if (!policy || policy.farmerId !== farmerId) {
        return res.status(403).json({ error: 'Unauthorized' });
      }

      const claimNumber = `CLM-${Date.now()}-${crypto.randomBytes(5).toString('hex').toUpperCase()}`;

      const claim = await prisma.insuranceClaim.create({
        data: {
          claimNumber,
          policyId,
          claimType: 'PARAMETRIC_MANUAL',
          claimReason,
          claimAmount: parseFloat(policy.coverageAmount.toString()),
          farmerReport: evidenceDescription,
          photos: photos || [],
          status: 'PENDING',
        },
      });

      res.json({ success: true, claim });
    } catch (error) {
      logger.error('File insurance claim error:', error);
      res.status(500).json({ error: 'Internal server error' });
    }
  },

  /**
   * Get claims
   */
  getClaims: async (req: AuthRequest, res: Response) => {
    try {
      const farmerId = req.user!.userId;

      const claims = await prisma.insuranceClaim.findMany({
        where: {
          policy: { farmerId },
        },
        include: {
          policy: true,
        },
        orderBy: { createdAt: 'desc' },
      });

      const pendingClaims = claims.filter(c => c.status === 'PENDING').length;
      const approvedClaims = claims.filter(c => c.status === 'APPROVED' || c.status === 'PAID').length;
      const totalPaid = claims
        .filter(c => c.status === 'PAID')
        .reduce((sum, c) => sum + parseFloat(c.approvedAmount?.toString() || '0'), 0);

      res.json({
        success: true,
        claims,
        summary: {
          totalClaims: claims.length,
          pendingClaims,
          approvedClaims,
          totalPaid,
        },
      });
    } catch (error) {
      logger.error('Get claims error:', error);
      res.status(500).json({ error: 'Internal server error' });
    }
  },

  // ==========================================
  // ADMIN / MONITORING
  // ==========================================

  /**
   * Trigger monitoring (admin or cron job)
   */
  monitorTriggers: async (req: AuthRequest, res: Response) => {
    try {
      // In production, this would be protected and only callable by admin or cron
      await insuranceService.monitorAllTriggers();

      res.json({ success: true, message: 'Trigger monitoring completed' });
    } catch (error) {
      logger.error('Monitor triggers error:', error);
      res.status(500).json({ error: 'Internal server error' });
    }
  },

  /**
   * Check overdue loans (admin or cron job)
   */
  checkOverdueLoans: async (req: AuthRequest, res: Response) => {
    try {
      await loanService.checkOverdueLoans();

      res.json({ success: true, message: 'Overdue loans checked' });
    } catch (error) {
      logger.error('Check overdue loans error:', error);
      res.status(500).json({ error: 'Internal server error' });
    }
  },

  /**
   * Get fintech statistics (admin)
   */
  getStatistics: async (req: AuthRequest, res: Response) => {
    try {
      // Loan statistics
      const totalLoans = await prisma.loan.count();
      const activeLoans = await prisma.loan.count({
        where: { status: { in: ['ACTIVE', 'REPAYING'] } },
      });
      const totalLoanAmount = await prisma.loan.aggregate({
        _sum: { amount: true },
      });

      // Insurance statistics
      const totalPolicies = await prisma.insurancePolicy.count();
      const activePolicies = await prisma.insurancePolicy.count({
        where: { status: 'ACTIVE' },
      });
      const totalCoverage = await prisma.insurancePolicy.aggregate({
        _sum: { coverageAmount: true },
        where: { status: 'ACTIVE' },
      });

      // Claims statistics
      const totalClaims = await prisma.insuranceClaim.count();
      const paidClaims = await prisma.insuranceClaim.count({
        where: { status: 'PAID' },
      });
      const totalClaimsPaid = await prisma.insuranceClaim.aggregate({
        _sum: { approvedAmount: true },
        where: { status: 'PAID' },
      });

      // Revenue statistics
      const totalRevenue = await prisma.fintechRevenue.aggregate({
        _sum: { amount: true },
      });
      const revenueByType = await prisma.fintechRevenue.groupBy({
        by: ['revenueType'],
        _sum: { amount: true },
      });

      res.json({
        success: true,
        statistics: {
          loans: {
            total: totalLoans,
            active: activeLoans,
            totalAmount: totalLoanAmount._sum.amount || 0,
          },
          insurance: {
            total: totalPolicies,
            active: activePolicies,
            totalCoverage: totalCoverage._sum.coverageAmount || 0,
          },
          claims: {
            total: totalClaims,
            paid: paidClaims,
            totalPaid: totalClaimsPaid._sum.approvedAmount || 0,
          },
          revenue: {
            total: totalRevenue._sum.amount || 0,
            byType: revenueByType,
          },
        },
      });
    } catch (error) {
      logger.error('Get fintech statistics error:', error);
      res.status(500).json({ error: 'Internal server error' });
    }
  },
};
