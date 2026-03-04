import prisma from '../../lib/prisma';
import axios from 'axios';
import logger from '../../utils/logger';

interface TriggerCheckResult {
  hasTriggered: boolean;
  currentValue: number;
  threshold: number;
  description: string;
  shouldPayout: boolean;
  payoutAmount?: number;
}

interface WeatherMonitoringData {
  rainfall: number;        // mm
  temperature: number;     // celsius
  humidity: number;        // %
  windSpeed: number;       // km/h
  date: Date;
}

interface InsuranceTriggerRecord {
  id: string;
  triggerName: string;
  triggerType: string;
  dataSource: string;
  metric: string;
  threshold: number;
  comparisonType: string;
  duration?: number;
  payoutAmount?: { toString(): string } | null;
  payoutPercentage?: number | null;
  policyId: string;
  policy: {
    policyNumber: string;
    farmLocation: string;
    coverageAmount: { toString(): string };
    farmer: { email: string; firstName: string };
  };
}

class ParametricInsuranceService {
  /**
   * Monitor all active triggers and process automatic payouts
   * This should run as a cron job every 6-24 hours
   */
  async monitorAllTriggers(): Promise<void> {
    logger.info('Starting parametric trigger monitoring...');

    const activeTriggers = await prisma.insuranceTrigger.findMany({
      where: {
        isActive: true,
        hasTriggered: false,
        policy: {
          status: 'ACTIVE',
        },
      },
      include: {
        policy: {
          include: {
            farmer: true,
          },
        },
      },
    });

    logger.info(`Found ${activeTriggers.length} active triggers to monitor`);

    for (const trigger of activeTriggers) {
      try {
        await this.checkAndProcessTrigger(trigger);
      } catch (error) {
        logger.error(`Error processing trigger ${trigger.id}:`, error);
      }
    }

    logger.info('Trigger monitoring complete');
  }

  /**
   * Check a specific trigger and process if conditions are met
   */
  private async checkAndProcessTrigger(trigger: InsuranceTriggerRecord): Promise<void> {
    const checkResult = await this.checkTriggerCondition(trigger);

    // Update current value
    await prisma.insuranceTrigger.update({
      where: { id: trigger.id },
      data: {
        lastChecked: new Date(),
        currentValue: checkResult.currentValue,
      },
    });

    // If triggered, process automatic payout
    if (checkResult.shouldPayout) {
      logger.info(`Trigger activated: ${trigger.triggerName} for policy ${trigger.policy.policyNumber}`);
      await this.processAutomaticPayout(trigger, checkResult);
    }
  }

  /**
   * Check if a trigger condition is met
   */
  private async checkTriggerCondition(trigger: InsuranceTriggerRecord): Promise<TriggerCheckResult> {
    const { triggerType, dataSource, metric, threshold, comparisonType } = trigger;

    let currentValue = 0;
    let description = '';

    switch (triggerType) {
      case 'DROUGHT':
        currentValue = await this.checkDroughtCondition(trigger);
        description = `Drought index: ${currentValue.toFixed(2)}`;
        break;

      case 'FLOOD':
      case 'EXCESS_RAIN':
        currentValue = await this.checkRainfallCondition(trigger);
        description = `Rainfall: ${currentValue.toFixed(1)}mm`;
        break;

      case 'INSUFFICIENT_RAIN':
        currentValue = await this.checkRainfallCondition(trigger);
        description = `Rainfall deficit: ${currentValue.toFixed(1)}mm`;
        break;

      case 'TEMPERATURE_HIGH':
      case 'TEMPERATURE_LOW':
        currentValue = await this.checkTemperatureCondition(trigger);
        description = `Temperature: ${currentValue.toFixed(1)}°C`;
        break;

      case 'FROST':
        currentValue = await this.checkFrostCondition(trigger);
        description = `Frost events: ${currentValue}`;
        break;

      case 'VEGETATION_INDEX':
        currentValue = await this.checkVegetationIndex(trigger);
        description = `NDVI: ${currentValue.toFixed(3)}`;
        break;

      default:
        currentValue = 0;
        description = 'Unknown trigger type';
    }

    // Check if condition is met
    const hasTriggered = this.evaluateCondition(currentValue, threshold, comparisonType);
    
    // Check duration requirement
    const shouldPayout = hasTriggered && 
      (await this.checkDurationRequirement(trigger, hasTriggered));

    return {
      hasTriggered,
      currentValue,
      threshold,
      description,
      shouldPayout,
      payoutAmount: shouldPayout ? this.calculatePayoutAmount(trigger) : undefined,
    };
  }

  /**
   * Check drought condition using satellite data (NDVI + rainfall)
   */
  private async checkDroughtCondition(trigger: InsuranceTriggerRecord): Promise<number> {
    const location = trigger.policy.farmLocation;
    
    // Get satellite data (NDVI)
    const ndvi = await this.getSatelliteNDVI(location);
    
    // Get rainfall data
    const rainfall = await this.getRecentRainfall(location, 30); // last 30 days
    
    // Calculate drought index (0-100, higher = more drought)
    // Combine low NDVI and low rainfall
    const ndviScore = (1 - ndvi) * 100; // invert: low vegetation = high score
    const rainfallScore = Math.max(0, 100 - rainfall); // low rainfall = high score
    
    const droughtIndex = (ndviScore * 0.6) + (rainfallScore * 0.4);
    
    return droughtIndex;
  }

  /**
   * Check rainfall condition
   */
  private async checkRainfallCondition(trigger: InsuranceTriggerRecord): Promise<number> {
    const location = trigger.policy.farmLocation;
    const days = trigger.duration || 30;
    
    const totalRainfall = await this.getRecentRainfall(location, days);
    
    return totalRainfall;
  }

  /**
   * Check temperature condition
   */
  private async checkTemperatureCondition(trigger: InsuranceTriggerRecord): Promise<number> {
    const location = trigger.policy.farmLocation;
    const days = trigger.duration || 7;
    
    const temps = await this.getRecentTemperatures(location, days);
    
    // Return average or max depending on trigger type
    if (trigger.triggerType === 'TEMPERATURE_HIGH') {
      return Math.max(...temps);
    } else {
      return Math.min(...temps);
    }
  }

  /**
   * Check frost condition
   */
  private async checkFrostCondition(trigger: InsuranceTriggerRecord): Promise<number> {
    const location = trigger.policy.farmLocation;
    const days = trigger.duration || 14;
    
    const temps = await this.getRecentTemperatures(location, days);
    
    // Count days with temperature below 0°C
    const frostDays = temps.filter(t => t <= 0).length;
    
    return frostDays;
  }

  /**
   * Check vegetation index (NDVI)
   */
  private async checkVegetationIndex(trigger: InsuranceTriggerRecord): Promise<number> {
    const location = trigger.policy.farmLocation;
    
    const ndvi = await this.getSatelliteNDVI(location);
    
    return ndvi;
  }

  /**
   * Evaluate if condition is met based on comparison type
   */
  private evaluateCondition(current: number, threshold: number, comparison: string): boolean {
    switch (comparison.toLowerCase()) {
      case 'below':
      case 'less_than':
        return current < threshold;
      
      case 'above':
      case 'greater_than':
        return current > threshold;
      
      case 'between':
        // For 'between', threshold is stored as "min,max"
        const [min, max] = threshold.toString().split(',').map(Number);
        return current >= min && current <= max;
      
      case 'equals':
        return Math.abs(current - threshold) < 0.01;
      
      default:
        return false;
    }
  }

  /**
   * Check if duration requirement is met
   */
  private async checkDurationRequirement(trigger: InsuranceTriggerRecord, isTriggered: boolean): Promise<boolean> {
    if (!trigger.duration || trigger.duration <= 1) {
      return isTriggered; // no duration requirement
    }

    // Check if condition has been met for required duration
    // Would need historical monitoring data in production
    // For now, simplified check
    return isTriggered;
  }

  /**
   * Calculate payout amount based on trigger
   */
  private calculatePayoutAmount(trigger: InsuranceTriggerRecord): number {
    if (trigger.payoutAmount) {
      return parseFloat(trigger.payoutAmount.toString());
    }

    if (trigger.payoutPercentage && trigger.policy) {
      const coverage = parseFloat(trigger.policy.coverageAmount.toString());
      return coverage * (trigger.payoutPercentage / 100);
    }

    return 0;
  }

  /**
   * Process automatic payout when trigger is activated
   */
  private async processAutomaticPayout(trigger: InsuranceTriggerRecord, checkResult: TriggerCheckResult): Promise<void> {
    // Mark trigger as activated
    await prisma.insuranceTrigger.update({
      where: { id: trigger.id },
      data: {
        hasTriggered: true,
        triggeredAt: new Date(),
        triggeredValue: checkResult.currentValue,
        isActive: false, // deactivate after triggering
      },
    });

    // Create automatic claim
    const claim = await prisma.insuranceClaim.create({
      data: {
        claimNumber: `CLM-${Date.now()}-${Math.random().toString(36).substr(2, 9).toUpperCase()}`,
        policyId: trigger.policyId,
        claimType: 'PARAMETRIC_AUTO',
        claimReason: `Automatic payout: ${trigger.triggerName} - ${checkResult.description}`,
        claimAmount: checkResult.payoutAmount!,
        triggerIds: [trigger.id],
        evidenceData: {
          triggerType: trigger.triggerType,
          currentValue: checkResult.currentValue,
          threshold: checkResult.threshold,
          comparisonType: trigger.comparisonType,
          monitoredDate: new Date(),
        },
        aiVerified: true,
        aiConfidence: 0.95,
        aiRecommendation: 'approve',
        status: 'AI_VERIFIED',
      },
    });

    logger.info(`Automatic claim created: ${claim.claimNumber} for $${checkResult.payoutAmount}`);

    // Auto-approve and process payout for parametric claims
    await this.approveAndPayClaim(claim.id, checkResult.payoutAmount!);

    // Send notification to farmer
    await this.notifyFarmerOfPayout(trigger.policy.farmer, claim, checkResult);
  }

  /**
   * Approve and pay a claim
   */
  private async approveAndPayClaim(claimId: string, amount: number): Promise<void> {
    await prisma.insuranceClaim.update({
      where: { id: claimId },
      data: {
        status: 'APPROVED',
        approvedAt: new Date(),
        approvedAmount: amount,
        reviewedBy: 'SYSTEM_AUTO',
      },
    });

    // Process payment (would integrate with actual payment processor)
    const transactionId = `TXN-${Date.now()}-${Math.random().toString(36).substr(2, 9).toUpperCase()}`;

    await prisma.insuranceClaim.update({
      where: { id: claimId },
      data: {
        status: 'PAID',
        paidAt: new Date(),
        payoutMethod: 'bank_transfer',
        transactionId,
      },
    });

    logger.info(`Claim paid: ${transactionId} - $${amount}`);
  }

  /**
   * Notify farmer of automatic payout
   */
  private async notifyFarmerOfPayout(farmer: { email: string }, claim: { claimNumber: string }, checkResult: TriggerCheckResult): Promise<void> {
    // Would integrate with email/SMS service
    logger.info(`Notifying ${farmer.email} of automatic payout: $${checkResult.payoutAmount}`);
    
    // TODO: Send actual email/SMS
    // await emailService.sendInsurancePayoutNotification(farmer, claim, checkResult);
  }

  // ==========================================
  // DATA INTEGRATION HELPERS
  // ==========================================

  /**
   * Get satellite NDVI data
   * In production, integrate with: Sentinel Hub, Google Earth Engine, Planet Labs
   */
  private async getSatelliteNDVI(location: string): Promise<number> {
    // Mock implementation - would call real satellite API
    // Example: Sentinel Hub API, Google Earth Engine
    
    try {
      // Parse location coordinates
      // const [lat, lng] = location.split(',').map(Number);
      
      // Call satellite API
      // const response = await axios.get('https://services.sentinel-hub.com/...', {
      //   params: { lat, lng, date: new Date() }
      // });
      
      // For now, return mock data
      return 0.65 + (Math.random() * 0.2 - 0.1); // 0.55-0.75 range
    } catch (error) {
      logger.error('Error fetching NDVI:', error);
      return 0.6; // default value
    }
  }

  /**
   * Get recent rainfall data
   * In production, integrate with: OpenWeatherMap, NOAA, local weather stations
   */
  private async getRecentRainfall(location: string, days: number): Promise<number> {
    try {
      // Mock implementation - would call real weather API
      // Example: OpenWeatherMap Historical API
      
      // const [lat, lng] = location.split(',').map(Number);
      // const response = await axios.get('https://api.openweathermap.org/data/2.5/onecall/timemachine', {
      //   params: {
      //     lat, lng,
      //     dt: Math.floor(Date.now() / 1000) - (days * 86400),
      //     appid: process.env.OPENWEATHER_API_KEY
      //   }
      // });
      
      // Aggregate rainfall
      // const totalRainfall = response.data.hourly.reduce((sum, h) => sum + (h.rain?.['1h'] || 0), 0);
      
      // For now, return mock data
      const avgDaily = 2.5; // mm per day
      return avgDaily * days + (Math.random() * 20 - 10); // some variation
    } catch (error) {
      logger.error('Error fetching rainfall:', error);
      return 50; // default value
    }
  }

  /**
   * Get recent temperature data
   */
  private async getRecentTemperatures(location: string, days: number): Promise<number[]> {
    try {
      // Mock implementation
      const temps: number[] = [];
      const baseTemp = 22; // celsius
      
      for (let i = 0; i < days; i++) {
        temps.push(baseTemp + (Math.random() * 10 - 5)); // 17-27°C range
      }
      
      return temps;
    } catch (error) {
      logger.error('Error fetching temperatures:', error);
      return Array(days).fill(20);
    }
  }

  /**
   * Create insurance policy with parametric triggers
   */
  async createInsurancePolicy(data: {
    farmerId: string;
    creditProfileId: string;
    cropType: string;
    farmLocation: string;
    farmSize: number;
    coverageAmount: number;
    premium: number;
    startDate: Date;
    endDate: Date;
    triggers: {
      triggerType: string;
      triggerName: string;
      metric: string;
      threshold: number;
      comparisonType: string;
      duration?: number;
      payoutAmount?: number;
      payoutPercentage?: number;
    }[];
  }) {
    const policyNumber = `POL-${Date.now()}-${Math.random().toString(36).substr(2, 9).toUpperCase()}`;

    const policy = await prisma.insurancePolicy.create({
      data: {
        policyNumber,
        farmerId: data.farmerId,
        creditProfileId: data.creditProfileId,
        cropType: data.cropType,
        farmLocation: data.farmLocation,
        farmSize: data.farmSize,
        coverageAmount: data.coverageAmount,
        premium: data.premium,
        startDate: data.startDate,
        endDate: data.endDate,
        growingSeason: this.determineGrowingSeason(data.startDate),
        riskScore: 30, // would be calculated
        weatherRisk: 25,
        pestRisk: 20,
        marketRisk: 15,
        platformFee: data.premium * 0.15, // 15% commission
        triggers: {
          create: data.triggers.map(t => ({
            triggerType: t.triggerType,
            triggerName: t.triggerName,
            dataSource: 'satellite',
            metric: t.metric,
            threshold: t.threshold,
            comparisonType: t.comparisonType,
            duration: t.duration,
            payoutAmount: t.payoutAmount,
            payoutPercentage: t.payoutPercentage,
          })),
        },
      },
      include: {
        triggers: true,
      },
    });

    return policy;
  }

  /**
   * Determine growing season from date
   */
  private determineGrowingSeason(date: Date): string {
    const month = date.getMonth();
    const year = date.getFullYear();

    if (month >= 2 && month <= 5) return `Spring ${year}`;
    if (month >= 6 && month <= 8) return `Summer ${year}`;
    if (month >= 9 && month <= 11) return `Fall ${year}`;
    return `Winter ${year}`;
  }

  /**
   * Get insurance quote
   */
  async getInsuranceQuote(data: {
    farmerId: string;
    cropType: string;
    farmSize: number;
    coverageAmount: number;
    location: string;
  }) {
    // Calculate risk-based premium
    const riskScore = await this.calculateInsuranceRisk(data);
    
    // Base rate: $10 per acre per season
    const baseRate = 10;
    const sizePremium = data.farmSize * baseRate;
    
    // Risk adjustment (1.0 = no adjustment, 2.0 = double premium)
    const riskMultiplier = 1 + (riskScore / 100);
    
    // Coverage adjustment
    const coverageMultiplier = data.coverageAmount / (data.farmSize * 500); // $500 per acre baseline
    
    const premium = sizePremium * riskMultiplier * coverageMultiplier;
    
    return {
      premium: Math.round(premium * 100) / 100,
      coverageAmount: data.coverageAmount,
      riskScore,
      riskLevel: riskScore < 30 ? 'Low' : riskScore < 60 ? 'Medium' : 'High',
      recommendedTriggers: this.recommendTriggers(data.cropType, data.location, riskScore),
    };
  }

  /**
   * Calculate insurance risk score
   */
  private async calculateInsuranceRisk(data: { location: string; cropType: string; farmSize: number }): Promise<number> {
    // Would use AI model in production
    // For now, simple calculation
    
    let riskScore = 50; // baseline
    
    // Weather risk
    const weatherRisk = await this.getHistoricalWeatherRisk(data.location);
    riskScore += weatherRisk * 0.3;
    
    // Crop risk
    const cropRisk = this.getCropRisk(data.cropType);
    riskScore += cropRisk * 0.3;
    
    // Size risk (very small or very large = more risk)
    if (data.farmSize < 10 || data.farmSize > 500) {
      riskScore += 10;
    }
    
    return Math.min(95, Math.max(10, riskScore));
  }

  /**
   * Get historical weather risk for location
   */
  private async getHistoricalWeatherRisk(location: string): Promise<number> {
    // Mock - would analyze historical weather data
    return Math.random() * 30; // 0-30 risk points
  }

  /**
   * Get crop-specific risk
   */
  private getCropRisk(cropType: string): number {
    const riskMap: { [key: string]: number } = {
      'corn': 20,
      'wheat': 15,
      'rice': 25,
      'tomatoes': 30,
      'lettuce': 35,
      'potatoes': 20,
    };
    
    return riskMap[cropType.toLowerCase()] || 25;
  }

  /**
   * Recommend triggers based on crop and location
   */
  private recommendTriggers(cropType: string, location: string, riskScore: number) {
    const triggers = [];
    
    // Always recommend drought protection
    triggers.push({
      triggerType: 'DROUGHT',
      triggerName: 'Drought Protection',
      threshold: 70, // drought index > 70
      payoutPercentage: 50,
      description: 'Automatic payout if drought index exceeds 70 for 14 days',
    });
    
    // Recommend flood protection for high-risk areas
    if (riskScore > 50) {
      triggers.push({
        triggerType: 'EXCESS_RAIN',
        triggerName: 'Flood Protection',
        threshold: 150, // > 150mm in 7 days
        payoutPercentage: 40,
        description: 'Automatic payout if rainfall exceeds 150mm in 7 days',
      });
    }
    
    // Recommend frost protection for sensitive crops
    if (['tomatoes', 'lettuce'].includes(cropType.toLowerCase())) {
      triggers.push({
        triggerType: 'FROST',
        triggerName: 'Frost Protection',
        threshold: 2, // 2+ frost events
        payoutPercentage: 30,
        description: 'Automatic payout if 2 or more frost events occur',
      });
    }
    
    return triggers;
  }
}

export default new ParametricInsuranceService();
