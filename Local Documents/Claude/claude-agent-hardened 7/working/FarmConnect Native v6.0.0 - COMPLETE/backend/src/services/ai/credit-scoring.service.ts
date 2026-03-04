import prisma from '../../lib/prisma';

interface FarmData {
  farmerId: string;
  farmSize?: number;
  yearsOfFarming?: number;
  cropTypes?: string[];
  historicalYields?: number[];
  avgRevenue?: number;
  location?: { lat: number; lng: number };
}

interface SatelliteData {
  ndvi: number; // Normalized Difference Vegetation Index (0-1)
  evi: number;  // Enhanced Vegetation Index (0-1)
  soilMoisture: number; // 0-100%
  surfaceTemp: number;  // Celsius
}

interface WeatherData {
  avgRainfall: number;    // mm per month
  temperature: number;     // Celsius
  extremeWeatherEvents: number; // count
}

interface CreditScoreResult {
  creditScore: number;        // 300-850 range
  riskCategory: string;       // VERY_LOW to VERY_HIGH
  riskScore: number;          // 0-100
  defaultProbability: number; // 0-1
  maxLoanAmount: number;
  maxInsuranceCoverage: number;
  factors: CreditFactor[];
  recommendations: string[];
}

interface CreditFactor {
  name: string;
  value: number;
  weight: number;
  impact: string;
}

interface FarmHistory {
  totalHarvests: number;
  successfulHarvests: number;
  totalRevenue?: number;
  loanHistory?: {
    totalLoans: number;
    repaidOnTime: number;
    defaulted: number;
  };
}

class AICreditScoringService {
  /**
   * Calculate comprehensive credit score for a farmer
   * Uses AI/ML model based on multiple data sources
   */
  async calculateCreditScore(farmData: FarmData): Promise<CreditScoreResult> {
    // Get additional data
    const satelliteData = await this.getSatelliteData(farmData.location);
    const weatherData = await this.getWeatherData(farmData.location);
    const farmHistory = await this.getFarmHistory(farmData.farmerId);
    const marketData = await this.getMarketData(farmData.cropTypes);

    // Calculate individual factor scores
    const factors = [
      this.calculateFarmSizeScore(farmData.farmSize),
      this.calculateExperienceScore(farmData.yearsOfFarming),
      this.calculateDiversificationScore(farmData.cropTypes),
      this.calculateYieldConsistencyScore(farmData.historicalYields),
      this.calculateVegetationHealthScore(satelliteData),
      this.calculateSoilQualityScore(satelliteData),
      this.calculateWeatherRiskScore(weatherData),
      this.calculateHistoricalPerformanceScore(farmHistory),
      this.calculateMarketExposureScore(marketData),
      this.calculateRepaymentHistoryScore(farmHistory),
    ];

    // Weighted average to get final credit score
    const weightedScore = this.calculateWeightedScore(factors);
    const creditScore = this.mapToFICORange(weightedScore);

    // Calculate risk metrics
    const riskScore = this.calculateRiskScore(factors);
    const riskCategory = this.determineRiskCategory(riskScore);
    const defaultProbability = this.calculateDefaultProbability(riskScore, factors);

    // Determine credit limits
    const maxLoanAmount = this.calculateMaxLoanAmount(creditScore, farmData.avgRevenue);
    const maxInsuranceCoverage = this.calculateMaxCoverage(farmData.farmSize, farmData.avgRevenue);

    // Generate recommendations
    const recommendations = this.generateRecommendations(factors, riskScore);

    return {
      creditScore,
      riskCategory,
      riskScore,
      defaultProbability,
      maxLoanAmount,
      maxInsuranceCoverage,
      factors,
      recommendations,
    };
  }

  /**
   * Farm size score (larger = more stable)
   */
  private calculateFarmSizeScore(farmSize?: number) {
    if (!farmSize) return { name: 'Farm Size', value: 50, weight: 0.10, impact: 'neutral' };
    
    // Optimal range: 10-100 acres for small-medium farms
    let score = 0;
    if (farmSize < 5) score = 40;
    else if (farmSize < 10) score = 60;
    else if (farmSize < 50) score = 80;
    else if (farmSize < 100) score = 90;
    else score = 85; // very large farms have different risks

    return {
      name: 'Farm Size',
      value: score,
      weight: 0.10,
      impact: score >= 70 ? 'positive' : score >= 50 ? 'neutral' : 'negative'
    };
  }

  /**
   * Farming experience score
   */
  private calculateExperienceScore(years?: number) {
    if (!years) return { name: 'Experience', value: 50, weight: 0.15, impact: 'neutral' };

    let score = 0;
    if (years < 2) score = 40;
    else if (years < 5) score = 60;
    else if (years < 10) score = 75;
    else if (years < 20) score = 90;
    else score = 95;

    return {
      name: 'Farming Experience',
      value: score,
      weight: 0.15,
      impact: score >= 70 ? 'positive' : score >= 50 ? 'neutral' : 'negative'
    };
  }

  /**
   * Crop diversification score (diversity reduces risk)
   */
  private calculateDiversificationScore(crops?: string[]) {
    if (!crops || crops.length === 0) {
      return { name: 'Diversification', value: 50, weight: 0.12, impact: 'neutral' };
    }

    let score = 0;
    if (crops.length === 1) score = 50;      // monoculture - risky
    else if (crops.length === 2) score = 70; // some diversity
    else if (crops.length === 3) score = 85; // good diversity
    else score = 90;                         // excellent diversity

    return {
      name: 'Crop Diversification',
      value: score,
      weight: 0.12,
      impact: score >= 70 ? 'positive' : score >= 50 ? 'neutral' : 'negative'
    };
  }

  /**
   * Yield consistency score (consistent yields = reliable farmer)
   */
  private calculateYieldConsistencyScore(yields?: number[]) {
    if (!yields || yields.length < 2) {
      return { name: 'Yield Consistency', value: 50, weight: 0.15, impact: 'neutral' };
    }

    // Calculate coefficient of variation (lower = more consistent)
    const mean = yields.reduce((a, b) => a + b, 0) / yields.length;
    const variance = yields.reduce((sum, y) => sum + Math.pow(y - mean, 2), 0) / yields.length;
    const stdDev = Math.sqrt(variance);
    const cv = (stdDev / mean) * 100; // coefficient of variation

    let score = 0;
    if (cv < 10) score = 95;      // very consistent
    else if (cv < 20) score = 85; // consistent
    else if (cv < 30) score = 70; // moderate
    else if (cv < 40) score = 55; // variable
    else score = 40;              // highly variable

    return {
      name: 'Yield Consistency',
      value: score,
      weight: 0.15,
      impact: score >= 70 ? 'positive' : score >= 50 ? 'neutral' : 'negative'
    };
  }

  /**
   * Vegetation health score from satellite data (NDVI)
   */
  private calculateVegetationHealthScore(satelliteData?: SatelliteData) {
    if (!satelliteData) {
      return { name: 'Vegetation Health', value: 50, weight: 0.12, impact: 'neutral' };
    }

    // NDVI ranges: 0.2-0.4 (sparse), 0.4-0.6 (moderate), 0.6-0.8 (healthy), 0.8-1.0 (very healthy)
    const ndvi = satelliteData.ndvi;
    let score = 0;

    if (ndvi < 0.2) score = 30;
    else if (ndvi < 0.4) score = 50;
    else if (ndvi < 0.6) score = 70;
    else if (ndvi < 0.8) score = 85;
    else score = 95;

    return {
      name: 'Current Vegetation Health',
      value: score,
      weight: 0.12,
      impact: score >= 70 ? 'positive' : score >= 50 ? 'neutral' : 'negative'
    };
  }

  /**
   * Soil quality score from satellite data
   */
  private calculateSoilQualityScore(satelliteData?: SatelliteData) {
    if (!satelliteData) {
      return { name: 'Soil Quality', value: 50, weight: 0.10, impact: 'neutral' };
    }

    // Soil moisture: 30-60% is optimal
    const moisture = satelliteData.soilMoisture;
    let score = 0;

    if (moisture < 20) score = 40;      // too dry
    else if (moisture < 30) score = 60;
    else if (moisture < 60) score = 90; // optimal
    else if (moisture < 80) score = 70;
    else score = 50;                    // too wet

    return {
      name: 'Soil Quality',
      value: score,
      weight: 0.10,
      impact: score >= 70 ? 'positive' : score >= 50 ? 'neutral' : 'negative'
    };
  }

  /**
   * Weather risk score (extreme weather = higher risk)
   */
  private calculateWeatherRiskScore(weatherData?: WeatherData) {
    if (!weatherData) {
      return { name: 'Weather Risk', value: 50, weight: 0.08, impact: 'neutral' };
    }

    let score = 80; // start optimistic

    // Deduct for extreme events
    score -= weatherData.extremeWeatherEvents * 10;

    // Adjust for rainfall (optimal: 50-150mm per month)
    if (weatherData.avgRainfall < 30) score -= 20;       // drought risk
    else if (weatherData.avgRainfall > 200) score -= 15; // flood risk

    // Temperature extremes
    if (weatherData.temperature < 10 || weatherData.temperature > 35) {
      score -= 10;
    }

    score = Math.max(20, Math.min(95, score)); // clamp to 20-95

    return {
      name: 'Weather Risk Assessment',
      value: score,
      weight: 0.08,
      impact: score >= 70 ? 'positive' : score >= 50 ? 'neutral' : 'negative'
    };
  }

  /**
   * Historical performance score
   */
  private calculateHistoricalPerformanceScore(farmHistory: FarmHistory) {
    if (!farmHistory || !farmHistory.totalHarvests) {
      return { name: 'Historical Performance', value: 50, weight: 0.10, impact: 'neutral' };
    }

    const successRate = (farmHistory.successfulHarvests / farmHistory.totalHarvests) * 100;
    
    let score = 0;
    if (successRate >= 90) score = 95;
    else if (successRate >= 80) score = 85;
    else if (successRate >= 70) score = 75;
    else if (successRate >= 60) score = 60;
    else score = 40;

    return {
      name: 'Historical Performance',
      value: score,
      weight: 0.10,
      impact: score >= 70 ? 'positive' : score >= 50 ? 'neutral' : 'negative'
    };
  }

  /**
   * Market exposure score (crop prices stability)
   */
  private calculateMarketExposureScore(marketData: Record<string, unknown>) {
    // Simplified - would integrate real market volatility data
    return {
      name: 'Market Exposure',
      value: 70,
      weight: 0.05,
      impact: 'neutral'
    };
  }

  /**
   * Repayment history score (if any previous loans)
   */
  private calculateRepaymentHistoryScore(farmHistory: FarmHistory) {
    if (!farmHistory || !farmHistory.loanHistory) {
      return { name: 'Repayment History', value: 50, weight: 0.13, impact: 'neutral' };
    }

    const { totalLoans, repaidOnTime, defaulted } = farmHistory.loanHistory;
    
    if (totalLoans === 0) {
      return { name: 'Repayment History', value: 50, weight: 0.13, impact: 'neutral' };
    }

    if (defaulted > 0) {
      return { name: 'Repayment History', value: 30, weight: 0.13, impact: 'negative' };
    }

    const onTimeRate = (repaidOnTime / totalLoans) * 100;
    let score = 0;
    
    if (onTimeRate >= 95) score = 95;
    else if (onTimeRate >= 85) score = 85;
    else if (onTimeRate >= 75) score = 70;
    else score = 50;

    return {
      name: 'Repayment History',
      value: score,
      weight: 0.13,
      impact: score >= 70 ? 'positive' : score >= 50 ? 'neutral' : 'negative'
    };
  }

  /**
   * Calculate weighted average score
   */
  private calculateWeightedScore(factors: CreditFactor[]): number {
    const totalWeight = factors.reduce((sum, f) => sum + f.weight, 0);
    const weightedSum = factors.reduce((sum, f) => sum + (f.value * f.weight), 0);
    return weightedSum / totalWeight;
  }

  /**
   * Map 0-100 score to FICO-like range (300-850)
   */
  private mapToFICORange(score: number): number {
    // Linear mapping: 0 -> 300, 100 -> 850
    return Math.round(300 + (score * 5.5));
  }

  /**
   * Calculate overall risk score (inverse of credit score)
   */
  private calculateRiskScore(factors: CreditFactor[]): number {
    const avgScore = this.calculateWeightedScore(factors);
    return 100 - avgScore; // higher risk score = more risk
  }

  /**
   * Determine risk category
   */
  private determineRiskCategory(riskScore: number): string {
    if (riskScore < 15) return 'VERY_LOW';
    if (riskScore < 30) return 'LOW';
    if (riskScore < 50) return 'MEDIUM';
    if (riskScore < 70) return 'HIGH';
    return 'VERY_HIGH';
  }

  /**
   * Calculate probability of default (0-1)
   */
  private calculateDefaultProbability(riskScore: number, factors: CreditFactor[]): number {
    // Base probability from risk score
    let probability = riskScore / 100;

    // Adjust based on critical factors
    const repaymentFactor = factors.find(f => f.name === 'Repayment History');
    if (repaymentFactor && repaymentFactor.value < 40) {
      probability *= 1.5; // increase if poor repayment history
    }

    const yieldFactor = factors.find(f => f.name === 'Yield Consistency');
    if (yieldFactor && yieldFactor.value < 50) {
      probability *= 1.2; // increase if inconsistent yields
    }

    return Math.min(0.95, probability); // cap at 95%
  }

  /**
   * Calculate maximum loan amount
   */
  private calculateMaxLoanAmount(creditScore: number, avgRevenue?: number): number {
    const baseAmount = 1000; // minimum loan
    
    // Credit score factor (300-850 range)
    const creditFactor = (creditScore - 300) / 550; // normalize to 0-1
    
    // Revenue factor (up to 30% of annual revenue)
    const revenueFactor = avgRevenue ? avgRevenue * 0.3 : baseAmount;
    
    const maxAmount = Math.max(baseAmount, Math.min(50000, creditFactor * revenueFactor));
    
    return Math.round(maxAmount);
  }

  /**
   * Calculate maximum insurance coverage
   */
  private calculateMaxCoverage(farmSize?: number, avgRevenue?: number): number {
    if (!farmSize && !avgRevenue) return 5000;
    
    // Base coverage on farm size (per acre) or revenue
    const sizeBased = farmSize ? farmSize * 500 : 0; // $500 per acre
    const revenueBased = avgRevenue ? avgRevenue * 0.8 : 0; // 80% of revenue
    
    const maxCoverage = Math.max(sizeBased, revenueBased);
    
    return Math.round(Math.min(maxCoverage, 200000)); // cap at $200k
  }

  /**
   * Generate personalized recommendations
   */
  private generateRecommendations(factors: CreditFactor[], riskScore: number): string[] {
    const recommendations: string[] = [];

    // Check each factor and provide specific advice
    factors.forEach(factor => {
      if (factor.value < 50) {
        switch (factor.name) {
          case 'Farm Size':
            recommendations.push('Consider expanding farm size gradually to improve creditworthiness');
            break;
          case 'Farming Experience':
            recommendations.push('Complete agricultural training courses to demonstrate expertise');
            break;
          case 'Crop Diversification':
            recommendations.push('Diversify crops to reduce risk and improve credit score');
            break;
          case 'Yield Consistency':
            recommendations.push('Focus on consistent farming practices to stabilize yields');
            break;
          case 'Current Vegetation Health':
            recommendations.push('Improve crop health through better irrigation and fertilization');
            break;
          case 'Repayment History':
            recommendations.push('Make timely loan payments to rebuild credit history');
            break;
        }
      }
    });

    // General recommendations based on risk
    if (riskScore > 50) {
      recommendations.push('Consider parametric insurance to protect against weather risks');
      recommendations.push('Start with a smaller loan amount to build credit history');
    }

    if (recommendations.length === 0) {
      recommendations.push('You have a strong credit profile - eligible for competitive rates');
      recommendations.push('Consider larger coverage amounts for better protection');
    }

    return recommendations;
  }

  /**
   * Helper: Get satellite data (mock - would integrate real API)
   */
  private async getSatelliteData(location?: { lat: number; lng: number }): Promise<SatelliteData | undefined> {
    if (!location) return undefined;
    
    // Mock data - would call real satellite API (Sentinel, Landsat)
    return {
      ndvi: 0.65 + (Math.random() * 0.2 - 0.1), // 0.55-0.75
      evi: 0.60 + (Math.random() * 0.15 - 0.075),
      soilMoisture: 45 + (Math.random() * 20 - 10), // 35-55%
      surfaceTemp: 22 + (Math.random() * 10 - 5),   // 17-27°C
    };
  }

  /**
   * Helper: Get weather data (mock - would integrate real API)
   */
  private async getWeatherData(location?: { lat: number; lng: number }): Promise<WeatherData | undefined> {
    if (!location) return undefined;
    
    // Mock data - would call real weather API
    return {
      avgRainfall: 80 + (Math.random() * 40 - 20), // 60-100mm
      temperature: 23 + (Math.random() * 6 - 3),    // 20-26°C
      extremeWeatherEvents: Math.floor(Math.random() * 3), // 0-2 events
    };
  }

  /**
   * Helper: Get farm history from database
   */
  private async getFarmHistory(farmerId: string) {
    const harvests = await prisma.harvest.findMany({
      where: { farmerId },
    });

    const loans = await prisma.loan.findMany({
      where: { farmerId },
    });

    const successfulHarvests = harvests.filter(h => h.status === 'SOLD').length;
    const repaidLoans = loans.filter(l => l.status === 'COMPLETED').length;
    const defaultedLoans = loans.filter(l => l.status === 'DEFAULTED').length;

    return {
      totalHarvests: harvests.length,
      successfulHarvests,
      totalRevenue: harvests.reduce((sum, h) => sum + (h.quantity || 0), 0),
      loanHistory: {
        totalLoans: loans.length,
        repaidOnTime: repaidLoans,
        defaulted: defaultedLoans,
      },
    };
  }

  /**
   * Helper: Get market data (mock)
   */
  private async getMarketData(crops?: string[]) {
    // Mock - would integrate real commodity price APIs
    return {
      volatility: 0.15, // 15% price volatility
      trend: 'stable',
    };
  }
}

export default new AICreditScoringService();
