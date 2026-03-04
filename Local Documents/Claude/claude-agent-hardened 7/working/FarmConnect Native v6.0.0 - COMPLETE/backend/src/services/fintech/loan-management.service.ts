import crypto from 'crypto';
import prisma from '../../lib/prisma';
import creditScoringService from '../ai/credit-scoring.service';
import logger from '../../utils/logger';

interface LoanApplicationData {
  farmerId: string;
  purpose: string;
  purposeDetails: string;
  amount: number;
  termMonths: number;
}

interface LoanApprovalResult {
  approved: boolean;
  loanId?: string;
  amount?: number;
  interestRate?: number;
  monthlyPayment?: number;
  reason?: string;
  recommendations?: string[];
}

interface CreditProfileData {
  creditScore: number;
  riskScore: number;
  riskCategory: string;
  maxLoanAmount: { toString(): string };
  farmerId: string;
}

class LoanManagementService {
  /**
   * Apply for a micro-loan
   */
  async applyForLoan(data: LoanApplicationData): Promise<LoanApprovalResult> {
    // Get or create credit profile
    let creditProfile = await prisma.farmCreditProfile.findUnique({
      where: { farmerId: data.farmerId },
    });

    if (!creditProfile) {
      creditProfile = await this.createCreditProfile(data.farmerId);
    }

    // Check if farmer is eligible
    const eligibility = await this.checkEligibility(creditProfile, data.amount);
    
    if (!eligibility.eligible) {
      return {
        approved: false,
        reason: eligibility.reason,
        recommendations: eligibility.recommendations,
      };
    }

    // Calculate interest rate based on credit score and risk
    const interestRate = this.calculateInterestRate(
      creditProfile.creditScore,
      creditProfile.riskScore
    );

    // Calculate repayment amounts
    const { totalInterest, totalRepayment, monthlyPayment } = this.calculateRepayment(
      data.amount,
      interestRate,
      data.termMonths
    );

    // Create loan application
    const loanNumber = `LN-${Date.now()}-${crypto.randomBytes(5).toString('hex').toUpperCase()}`;

    const loan = await prisma.loan.create({
      data: {
        loanNumber,
        farmerId: data.farmerId,
        creditProfileId: creditProfile.id,
        purpose: data.purpose,
        purposeDetails: data.purposeDetails,
        amount: data.amount,
        interestRate,
        termMonths: data.termMonths,
        totalInterest,
        totalRepayment,
        monthlyPayment,
        riskScore: creditProfile.riskScore,
        amountRemaining: totalRepayment,
        dueDate: this.calculateDueDate(data.termMonths),
        nextPaymentDue: this.calculateNextPaymentDate(),
        platformFee: data.amount * 0.03, // 3% origination fee
        status: 'PENDING',
      },
    });

    // Auto-approve loans under certain conditions
    if (this.shouldAutoApprove(creditProfile, data.amount)) {
      await this.approveLoan(loan.id);
    }

    return {
      approved: loan.status === 'APPROVED',
      loanId: loan.id,
      amount: data.amount,
      interestRate,
      monthlyPayment: parseFloat(monthlyPayment.toString()),
    };
  }

  /**
   * Create credit profile for new farmer
   */
  private async createCreditProfile(farmerId: string): Promise<CreditProfileData> {
    // Get farmer data
    const farmer = await prisma.user.findUnique({
      where: { id: farmerId },
      include: {
        harvests: true,
        products: true,
      },
    });

    if (!farmer) throw new Error('Farmer not found');

    // Calculate initial credit score using AI
    const creditScore = await creditScoringService.calculateCreditScore({
      farmerId,
      farmSize: undefined, // would get from profile
      yearsOfFarming: undefined,
      cropTypes: farmer.products?.map(p => p.category) || [],
      historicalYields: farmer.harvests?.map(h => h.quantity) || [],
      avgRevenue: undefined,
    });

    // Create profile
    const profile = await prisma.farmCreditProfile.create({
      data: {
        farmerId,
        creditScore: creditScore.creditScore,
        riskCategory: creditScore.riskCategory,
        riskScore: creditScore.riskScore,
        defaultProbability: creditScore.defaultProbability,
        maxLoanAmount: creditScore.maxLoanAmount,
        maxInsuranceCoverage: creditScore.maxInsuranceCoverage,
        totalHarvests: farmer.harvests?.length || 0,
        successfulHarvests: farmer.harvests?.filter(h => h.status === 'SOLD').length || 0,
      },
    });

    return profile;
  }

  /**
   * Check loan eligibility
   */
  private async checkEligibility(creditProfile: CreditProfileData, requestedAmount: number) {
    const reasons = [];
    const recommendations = [];

    // Check credit score minimum (500+)
    if (creditProfile.creditScore < 500) {
      reasons.push('Credit score below minimum threshold (500)');
      recommendations.push('Improve farm performance and complete more successful harvests');
      recommendations.push('Consider a smaller loan amount to build credit history');
    }

    // Check if amount exceeds maximum
    const maxLoan = parseFloat(creditProfile.maxLoanAmount.toString());
    if (requestedAmount > maxLoan) {
      reasons.push(`Requested amount ($${requestedAmount}) exceeds maximum eligible ($${maxLoan})`);
      recommendations.push(`Apply for a loan up to $${maxLoan}`);
      recommendations.push('Build credit history with smaller loans first');
    }

    // Check for existing defaulted loans
    const defaultedLoans = await prisma.loan.count({
      where: {
        farmerId: creditProfile.farmerId,
        status: 'DEFAULTED',
      },
    });

    if (defaultedLoans > 0) {
      reasons.push('Previous loan defaults on record');
      recommendations.push('Contact support to discuss repayment options');
      return { eligible: false, reason: reasons.join('; '), recommendations };
    }

    // Check for active loans (limit to 2 concurrent loans)
    const activeLoans = await prisma.loan.count({
      where: {
        farmerId: creditProfile.farmerId,
        status: { in: ['ACTIVE', 'REPAYING'] },
      },
    });

    if (activeLoans >= 2) {
      reasons.push('Maximum concurrent loans (2) already active');
      recommendations.push('Complete existing loan payments before applying');
      return { eligible: false, reason: reasons.join('; '), recommendations };
    }

    // High risk category check
    if (creditProfile.riskCategory === 'VERY_HIGH') {
      reasons.push('Risk assessment indicates very high default probability');
      recommendations.push('Improve farm metrics before reapplying');
      recommendations.push('Consider parametric insurance to reduce risk');
    }

    const eligible = reasons.length === 0;
    return {
      eligible,
      reason: reasons.join('; ') || 'Eligible for loan',
      recommendations: recommendations.length > 0 ? recommendations : ['You qualify for competitive rates!'],
    };
  }

  /**
   * Calculate interest rate based on credit score and risk
   */
  private calculateInterestRate(creditScore: number, riskScore: number): number {
    // Base rate: 8%
    let rate = 8.0;

    // Credit score adjustment (-3% to +7%)
    if (creditScore >= 750) rate -= 3;
    else if (creditScore >= 700) rate -= 2;
    else if (creditScore >= 650) rate -= 1;
    else if (creditScore >= 600) rate += 0;
    else if (creditScore >= 550) rate += 2;
    else if (creditScore >= 500) rate += 4;
    else rate += 7;

    // Risk score adjustment
    if (riskScore > 60) rate += 3;
    else if (riskScore > 40) rate += 1;
    else if (riskScore < 20) rate -= 1;

    // Cap between 5% and 20%
    rate = Math.max(5, Math.min(20, rate));

    return Math.round(rate * 100) / 100;
  }

  /**
   * Calculate loan repayment schedule
   */
  private calculateRepayment(amount: number, interestRate: number, termMonths: number) {
    const monthlyRate = interestRate / 100 / 12;
    const totalPayments = termMonths;

    // Monthly payment formula: P * [r(1+r)^n] / [(1+r)^n - 1]
    const monthlyPayment = amount * 
      (monthlyRate * Math.pow(1 + monthlyRate, totalPayments)) / 
      (Math.pow(1 + monthlyRate, totalPayments) - 1);

    const totalRepayment = monthlyPayment * termMonths;
    const totalInterest = totalRepayment - amount;

    return {
      monthlyPayment: Math.round(monthlyPayment * 100) / 100,
      totalRepayment: Math.round(totalRepayment * 100) / 100,
      totalInterest: Math.round(totalInterest * 100) / 100,
    };
  }

  /**
   * Calculate loan due date
   */
  private calculateDueDate(termMonths: number): Date {
    const dueDate = new Date();
    dueDate.setMonth(dueDate.getMonth() + termMonths);
    return dueDate;
  }

  /**
   * Calculate next payment date (30 days from now)
   */
  private calculateNextPaymentDate(): Date {
    const nextDate = new Date();
    nextDate.setDate(nextDate.getDate() + 30);
    return nextDate;
  }

  /**
   * Determine if loan should be auto-approved
   */
  private shouldAutoApprove(creditProfile: CreditProfileData, amount: number): boolean {
    // Auto-approve criteria:
    // 1. Credit score >= 700
    // 2. Risk category LOW or VERY_LOW
    // 3. Amount <= 50% of max loan amount
    
    const maxAmount = parseFloat(creditProfile.maxLoanAmount.toString());
    
    return (
      creditProfile.creditScore >= 700 &&
      ['LOW', 'VERY_LOW'].includes(creditProfile.riskCategory) &&
      amount <= maxAmount * 0.5
    );
  }

  /**
   * Approve a loan
   */
  async approveLoan(loanId: string): Promise<void> {
    await prisma.loan.update({
      where: { id: loanId },
      data: {
        status: 'APPROVED',
        approvedAt: new Date(),
      },
    });

    // In production, would integrate with lender API to disburse funds
    await this.disburseLoan(loanId);
  }

  /**
   * Disburse loan funds
   */
  async disburseLoan(loanId: string): Promise<void> {
    const loan = await prisma.loan.findUnique({
      where: { id: loanId },
      include: { farmer: true },
    });

    if (!loan || loan.status !== 'APPROVED') {
      throw new Error('Loan not approved');
    }

    // Update status
    await prisma.loan.update({
      where: { id: loanId },
      data: {
        status: 'DISBURSED',
        disbursedAt: new Date(),
      },
    });

    // Record revenue
    await prisma.fintechRevenue.create({
      data: {
        revenueType: 'LOAN_ORIGINATION_FEE',
        sourceId: loanId,
        amount: parseFloat(loan.platformFee.toString()),
        description: `Loan origination fee for ${loan.loanNumber}`,
        farmerId: loan.farmerId,
      },
    });

    // Notify farmer
    logger.info(`Loan ${loan.loanNumber} disbursed: $${loan.amount} to ${loan.farmer.email}`);
  }

  /**
   * Process loan payment
   */
  async processPayment(loanId: string, amount: number, method: string = 'bank_transfer'): Promise<Record<string, unknown>> {
    const loan = await prisma.loan.findUnique({
      where: { id: loanId },
    });

    if (!loan) throw new Error('Loan not found');
    if (!['DISBURSED', 'ACTIVE', 'REPAYING'].includes(loan.status)) {
      throw new Error('Loan not active');
    }

    // Calculate principal and interest split
    const remainingPrincipal = parseFloat(loan.amount.toString());
    const remainingTotal = parseFloat(loan.amountRemaining.toString());
    const totalInterest = parseFloat(loan.totalInterest.toString());
    
    const interestPortion = Math.min(amount, remainingTotal - remainingPrincipal);
    const principalPortion = amount - interestPortion;

    // Create payment record
    const payment = await prisma.loanPayment.create({
      data: {
        loanId,
        amount,
        paymentMethod: method,
        principalAmount: principalPortion,
        interestAmount: interestPortion,
        status: 'COMPLETED',
      },
    });

    // Update loan
    const newAmountPaid = parseFloat(loan.amountPaid.toString()) + amount;
    const newAmountRemaining = remainingTotal - amount;
    
    let newStatus = loan.status;
    if (newAmountRemaining <= 0) {
      newStatus = 'COMPLETED';
    } else if (loan.status === 'DISBURSED') {
      newStatus = 'REPAYING';
    }

    await prisma.loan.update({
      where: { id: loanId },
      data: {
        amountPaid: newAmountPaid,
        amountRemaining: Math.max(0, newAmountRemaining),
        status: newStatus,
        nextPaymentDue: newStatus === 'COMPLETED' ? null : this.calculateNextPaymentDate(),
        daysOverdue: 0, // reset overdue counter on payment
      },
    });

    // Update credit profile positively
    await this.updateCreditProfileOnPayment(loan.farmerId, true);

    return payment;
  }

  /**
   * Update credit profile based on payment history
   */
  private async updateCreditProfileOnPayment(farmerId: string, onTime: boolean): Promise<void> {
    const profile = await prisma.farmCreditProfile.findUnique({
      where: { farmerId },
    });

    if (!profile) return;

    // Improve credit score for on-time payments
    let newScore = profile.creditScore;
    if (onTime) {
      newScore += 2; // +2 points for on-time payment
      newScore = Math.min(850, newScore); // cap at 850
    } else {
      newScore -= 5; // -5 points for late payment
      newScore = Math.max(300, newScore);
    }

    await prisma.farmCreditProfile.update({
      where: { farmerId },
      data: {
        creditScore: newScore,
        lastUpdated: new Date(),
      },
    });
  }

  /**
   * Check for overdue loans and process late fees
   */
  async checkOverdueLoans(): Promise<void> {
    const today = new Date();
    
    const overdueLoans = await prisma.loan.findMany({
      where: {
        status: { in: ['ACTIVE', 'REPAYING'] },
        nextPaymentDue: { lt: today },
      },
    });

    for (const loan of overdueLoans) {
      const daysOverdue = Math.floor(
        (today.getTime() - loan.nextPaymentDue!.getTime()) / (1000 * 60 * 60 * 24)
      );

      await prisma.loan.update({
        where: { id: loan.id },
        data: { daysOverdue },
      });

      // Charge late fee after 7 days
      if (daysOverdue >= 7 && daysOverdue < 8) {
        await this.chargeLateFee(loan.id);
      }

      // Mark as defaulted after 90 days
      if (daysOverdue >= 90) {
        await this.markAsDefaulted(loan.id);
      }
    }
  }

  /**
   * Charge late fee
   */
  private async chargeLateFee(loanId: string): Promise<void> {
    const loan = await prisma.loan.findUnique({ where: { id: loanId } });
    if (!loan) return;

    const lateFee = parseFloat(loan.monthlyPayment.toString()) * 0.05; // 5% late fee

    await prisma.loan.update({
      where: { id: loanId },
      data: {
        amountRemaining: parseFloat(loan.amountRemaining.toString()) + lateFee,
      },
    });

    // Record revenue
    await prisma.fintechRevenue.create({
      data: {
        revenueType: 'LATE_PAYMENT_FEE',
        sourceId: loanId,
        amount: lateFee,
        description: `Late fee for loan ${loan.loanNumber}`,
        farmerId: loan.farmerId,
      },
    });

    logger.info(`Late fee charged: ${loan.loanNumber} - $${lateFee}`);
  }

  /**
   * Mark loan as defaulted
   */
  private async markAsDefaulted(loanId: string): Promise<void> {
    await prisma.loan.update({
      where: { id: loanId },
      data: {
        status: 'DEFAULTED',
        defaulted: true,
        defaultedAt: new Date(),
      },
    });

    // Severely impact credit score
    const loan = await prisma.loan.findUnique({ where: { id: loanId } });
    if (loan) {
      await this.updateCreditProfileOnPayment(loan.farmerId, false);
      
      const profile = await prisma.farmCreditProfile.findUnique({
        where: { farmerId: loan.farmerId },
      });
      
      if (profile) {
        await prisma.farmCreditProfile.update({
          where: { farmerId: loan.farmerId },
          data: {
            creditScore: Math.max(300, profile.creditScore - 100), // -100 points
            riskCategory: 'VERY_HIGH',
            maxLoanAmount: 0, // no more loans until resolved
          },
        });
      }
    }

    logger.info(`Loan defaulted: ${loan?.loanNumber}`);
  }

  /**
   * Get loan details with repayment schedule
   */
  async getLoanDetails(loanId: string) {
    const loan = await prisma.loan.findUnique({
      where: { id: loanId },
      include: {
        payments: { orderBy: { paymentDate: 'desc' } },
        creditProfile: true,
        farmer: true,
      },
    });

    if (!loan) throw new Error('Loan not found');

    // Generate repayment schedule
    const schedule = this.generateRepaymentSchedule(
      parseFloat(loan.amount.toString()),
      parseFloat(loan.interestRate.toString()),
      loan.termMonths,
      loan.disbursedAt || new Date()
    );

    return {
      loan,
      schedule,
      paymentHistory: loan.payments,
    };
  }

  /**
   * Generate repayment schedule
   */
  private generateRepaymentSchedule(
    amount: number,
    interestRate: number,
    termMonths: number,
    startDate: Date
  ) {
    const monthlyRate = interestRate / 100 / 12;
    const monthlyPayment = amount * 
      (monthlyRate * Math.pow(1 + monthlyRate, termMonths)) / 
      (Math.pow(1 + monthlyRate, termMonths) - 1);

    const schedule = [];
    let remainingBalance = amount;

    for (let month = 1; month <= termMonths; month++) {
      const interestPayment = remainingBalance * monthlyRate;
      const principalPayment = monthlyPayment - interestPayment;
      remainingBalance -= principalPayment;

      const dueDate = new Date(startDate);
      dueDate.setMonth(dueDate.getMonth() + month);

      schedule.push({
        month,
        dueDate,
        payment: Math.round(monthlyPayment * 100) / 100,
        principal: Math.round(principalPayment * 100) / 100,
        interest: Math.round(interestPayment * 100) / 100,
        remainingBalance: Math.max(0, Math.round(remainingBalance * 100) / 100),
      });
    }

    return schedule;
  }

  /**
   * Get farmer's loan summary
   */
  async getFarmerLoanSummary(farmerId: string) {
    const loans = await prisma.loan.findMany({
      where: { farmerId },
      include: {
        payments: true,
      },
      orderBy: { createdAt: 'desc' },
    });

    const totalBorrowed = loans.reduce((sum, l) => sum + parseFloat(l.amount.toString()), 0);
    const totalRepaid = loans.reduce((sum, l) => sum + parseFloat(l.amountPaid.toString()), 0);
    const totalRemaining = loans.reduce((sum, l) => sum + parseFloat(l.amountRemaining.toString()), 0);
    
    const activeLoans = loans.filter(l => ['ACTIVE', 'REPAYING'].includes(l.status));
    const completedLoans = loans.filter(l => l.status === 'COMPLETED');
    const defaultedLoans = loans.filter(l => l.status === 'DEFAULTED');

    return {
      totalLoans: loans.length,
      activeLoans: activeLoans.length,
      completedLoans: completedLoans.length,
      defaultedLoans: defaultedLoans.length,
      totalBorrowed,
      totalRepaid,
      totalRemaining,
      loans,
    };
  }
}

export default new LoanManagementService();
