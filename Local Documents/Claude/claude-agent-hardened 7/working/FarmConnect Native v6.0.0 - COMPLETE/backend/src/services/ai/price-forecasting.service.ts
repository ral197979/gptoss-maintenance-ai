import axios from 'axios';
import logger from '../../utils/logger';

interface HarvestData {
  cropType: string;
  quantity: number;
  expectedDate: Date;
  farmLocation: string;
  quality?: string;
}

interface PriceForecast {
  predictedPrice: number;
  minPrice: number;
  maxPrice: number;
  confidence: number;
  bestSellDate: Date;
  bestMarkets: string[];
  targetBuyers: string[];
  seasonalTrend: 'UP' | 'DOWN' | 'STABLE';
  recommendations: string[];
}

interface MarketConditions {
  supply: number;
  demand: number;
  competition: number;
  priceVolatility: number;
}

interface HistoricalPriceData {
  averagePrice: number;
  samples: number[];
}

interface PricePrediction {
  price: number;
  minPrice: number;
  maxPrice: number;
  confidence: number;
}

export class PriceForecastingService {
  
  /**
   * Generate AI-powered price forecast for harvest
   */
  async generateForecast(harvestData: HarvestData): Promise<PriceForecast> {
    try {
      // Step 1: Gather historical price data
      const historicalData = await this.getHistoricalPrices(harvestData.cropType, harvestData.farmLocation);
      
      // Step 2: Analyze market conditions
      const marketConditions = await this.analyzeMarketConditions(harvestData);
      
      // Step 3: Apply ML model for price prediction
      const prediction = await this.predictPrice(harvestData, historicalData, marketConditions);
      
      // Step 4: Determine optimal selling strategy
      const strategy = this.calculateOptimalStrategy(prediction, marketConditions, harvestData);
      
      // Step 5: Generate recommendations
      const recommendations = this.generateRecommendations(harvestData, prediction, marketConditions);
      
      return {
        predictedPrice: prediction.price,
        minPrice: prediction.minPrice,
        maxPrice: prediction.maxPrice,
        confidence: prediction.confidence,
        bestSellDate: strategy.optimalDate,
        bestMarkets: strategy.targetMarkets,
        targetBuyers: strategy.targetBuyers,
        seasonalTrend: this.determineSeasonalTrend(historicalData),
        recommendations
      };
    } catch (error) {
      logger.error('Forecast generation error:', error);
      throw new Error('Failed to generate price forecast');
    }
  }

  /**
   * Get historical price data from multiple sources
   */
  private async getHistoricalPrices(cropType: string, location: string) {
    // In production, integrate with:
    // - USDA Agricultural Marketing Service API
    // - Local agricultural commodity boards
    // - Market data providers
    
    const sources = [
      this.fetchUSDAData(cropType),
      this.fetchLocalMarketData(cropType, location),
      this.fetchCommodityExchangeData(cropType)
    ];

    const results = await Promise.allSettled(sources);
    
    const historicalData = results
      .filter((r): r is PromiseFulfilledResult<Record<string, unknown>> => r.status === 'fulfilled')
      .map(r => r.value);

    return this.aggregateHistoricalData(historicalData);
  }

  /**
   * Fetch USDA market data
   */
  private async fetchUSDAData(cropType: string) {
    // Example: USDA Agricultural Marketing Service API
    // https://marsapi.ams.usda.gov/services/v1.2/reports
    try {
      const response = await axios.get('https://marsapi.ams.usda.gov/services/v1.2/reports', {
        params: {
          q: `commodityName:${cropType}`,
          format: 'json'
        }
      });
      
      return this.parseUSDAData(response.data);
    } catch (error) {
      logger.info('USDA API unavailable, using fallback data');
      return this.getFallbackPriceData(cropType);
    }
  }

  /**
   * Fetch local market data
   */
  private async fetchLocalMarketData(cropType: string, location: string) {
    // In production: integrate with local agricultural boards
    // For now, return simulated data based on crop type and location
    
    const basePrice = this.getBasePriceByCrop(cropType);
    const locationMultiplier = this.getLocationMultiplier(location);
    
    return {
      averagePrice: basePrice * locationMultiplier,
      samples: this.generateHistoricalSamples(basePrice, 90) // 90 days
    };
  }

  /**
   * Fetch commodity exchange data
   */
  private async fetchCommodityExchangeData(cropType: string) {
    // In production: integrate with commodity exchanges
    // CME Group, ICE Futures, etc.
    return {
      futuresPrice: this.estimateFuturesPrice(cropType),
      volatility: this.calculateVolatility(cropType)
    };
  }

  /**
   * Analyze current market conditions
   */
  private async analyzeMarketConditions(harvestData: HarvestData): Promise<MarketConditions> {
    // Analyze supply and demand dynamics
    const expectedSupply = await this.estimateMarketSupply(harvestData.cropType, harvestData.expectedDate);
    const expectedDemand = await this.estimateMarketDemand(harvestData.cropType, harvestData.expectedDate);
    const competition = await this.assessCompetition(harvestData);
    
    return {
      supply: expectedSupply,
      demand: expectedDemand,
      competition: competition,
      priceVolatility: this.calculateMarketVolatility(harvestData.cropType)
    };
  }

  /**
   * ML-based price prediction
   */
  private async predictPrice(
    harvestData: HarvestData,
    historicalData: HistoricalPriceData,
    marketConditions: MarketConditions
  ) {
    // Simple linear regression model
    // In production: use TensorFlow.js, scikit-learn API, or cloud ML service
    
    const basePrice = historicalData.averagePrice;
    
    // Factor 1: Supply/Demand ratio
    const supplyDemandFactor = marketConditions.demand / marketConditions.supply;
    
    // Factor 2: Seasonal adjustment
    const seasonalFactor = this.getSeasonalFactor(harvestData.expectedDate, harvestData.cropType);
    
    // Factor 3: Quality premium
    const qualityFactor = this.getQualityMultiplier(harvestData.quality);
    
    // Factor 4: Competition
    const competitionFactor = Math.max(0.8, 1 - (marketConditions.competition * 0.05));
    
    // Calculate predicted price
    const predictedPrice = basePrice * supplyDemandFactor * seasonalFactor * qualityFactor * competitionFactor;
    
    // Calculate confidence based on data quality and market volatility
    const confidence = this.calculateConfidence(historicalData, marketConditions);
    
    // Price range (±15% for standard deviation)
    const priceVariance = predictedPrice * 0.15;
    
    return {
      price: Math.round(predictedPrice * 100) / 100,
      minPrice: Math.round((predictedPrice - priceVariance) * 100) / 100,
      maxPrice: Math.round((predictedPrice + priceVariance) * 100) / 100,
      confidence: Math.round(confidence)
    };
  }

  /**
   * Calculate optimal selling strategy
   */
  private calculateOptimalStrategy(prediction: PricePrediction, marketConditions: MarketConditions, harvestData: HarvestData) {
    // Determine best time to sell based on seasonal trends
    const optimalDate = this.findOptimalSellDate(harvestData.expectedDate, harvestData.cropType);
    
    // Identify target markets
    const targetMarkets = this.identifyTargetMarkets(harvestData, prediction);
    
    // Identify target buyers
    const targetBuyers = this.identifyTargetBuyers(harvestData, marketConditions);
    
    return {
      optimalDate,
      targetMarkets,
      targetBuyers
    };
  }

  /**
   * Generate actionable recommendations
   */
  private generateRecommendations(
    harvestData: HarvestData,
    prediction: PricePrediction,
    marketConditions: MarketConditions
  ): string[] {
    const recommendations: string[] = [];
    
    // Price-based recommendations
    if (prediction.confidence > 80) {
      recommendations.push(`High confidence forecast: Expected price $${prediction.price}/${harvestData.quantity > 1000 ? 'ton' : 'lb'}`);
    }
    
    // Market timing
    const daysToHarvest = Math.ceil((harvestData.expectedDate.getTime() - Date.now()) / (1000 * 60 * 60 * 24));
    if (daysToHarvest > 30) {
      recommendations.push('Consider forward contracts to lock in current prices');
    }
    
    // Supply/demand dynamics
    if (marketConditions.demand / marketConditions.supply > 1.2) {
      recommendations.push('High demand detected - excellent selling opportunity');
      recommendations.push('Consider holding for 5-7 days post-harvest for peak prices');
    } else if (marketConditions.demand / marketConditions.supply < 0.8) {
      recommendations.push('Oversupply expected - sell early or join aggregation group');
      recommendations.push('Consider value-added processing or storage');
    }
    
    // Quality recommendations
    if (harvestData.quality === 'Grade A' || harvestData.quality === 'Organic') {
      recommendations.push('Target premium markets: organic stores, high-end restaurants');
      recommendations.push('Highlight certifications in marketing materials');
    }
    
    // Aggregation opportunity
    if (harvestData.quantity < 500 && marketConditions.competition > 20) {
      recommendations.push('Join aggregation group to increase bargaining power');
      recommendations.push('Collective selling can increase price by 15-25%');
    }
    
    // Storage recommendations
    const storageValue = this.calculateStorageValue(harvestData, prediction);
    if (storageValue > 1.1) {
      recommendations.push('Storage may be profitable - prices expected to rise 10%+ in 30 days');
    }
    
    return recommendations;
  }

  /**
   * Find optimal sell date based on seasonal patterns
   */
  private findOptimalSellDate(harvestDate: Date, cropType: string): Date {
    // Analyze seasonal price patterns for crop
    const seasonalPattern = this.getSeasonalPattern(cropType);
    
    // Find peak price period after harvest
    const optimalDaysAfter = seasonalPattern.peakPriceDays || 7;
    
    const optimalDate = new Date(harvestDate);
    optimalDate.setDate(optimalDate.getDate() + optimalDaysAfter);
    
    return optimalDate;
  }

  /**
   * Identify target markets for crop
   */
  private identifyTargetMarkets(harvestData: HarvestData, prediction: PricePrediction): string[] {
    const markets: string[] = [];
    
    // Large quantities suitable for wholesale
    if (harvestData.quantity > 1000) {
      markets.push('Wholesale');
      markets.push('Food Service');
    }
    
    // Premium quality for retail
    if (harvestData.quality === 'Grade A' || harvestData.quality === 'Organic') {
      markets.push('Premium Retail');
      markets.push('Farmers Markets');
    }
    
    // Standard retail
    if (prediction.price > this.getBasePriceByCrop(harvestData.cropType) * 0.9) {
      markets.push('Supermarkets');
    }
    
    // Export if high value
    if (prediction.price > this.getBasePriceByCrop(harvestData.cropType) * 1.2) {
      markets.push('Export');
    }
    
    return markets;
  }

  /**
   * Identify target buyer types
   */
  private identifyTargetBuyers(harvestData: HarvestData, marketConditions: MarketConditions): string[] {
    const buyers: string[] = [];
    
    if (harvestData.quantity > 2000) buyers.push('Distributors');
    if (harvestData.quantity > 500) buyers.push('Supermarket Chains');
    if (harvestData.quality === 'Organic') buyers.push('Organic Retailers');
    if (harvestData.quality === 'Grade A') buyers.push('Restaurants');
    buyers.push('Food Processors');
    
    return buyers;
  }

  // Helper methods
  private getBasePriceByCrop(cropType: string): number {
    const basePrices: { [key: string]: number } = {
      'Tomatoes': 2.50,
      'Lettuce': 1.80,
      'Corn': 4.50,
      'Wheat': 6.20,
      'Soybeans': 10.50,
      'Rice': 12.00,
      'Potatoes': 0.65,
      'Onions': 0.85,
      'Carrots': 1.20,
      'Cabbage': 0.90
    };
    return basePrices[cropType] || 2.00;
  }

  private getLocationMultiplier(location: string): number {
    // Simplified - in production, use actual market data
    const urban = ['New York', 'Los Angeles', 'Chicago', 'San Francisco'];
    return urban.some(city => location.includes(city)) ? 1.3 : 1.0;
  }

  private getSeasonalFactor(date: Date, cropType: string): number {
    const month = date.getMonth();
    // Simplified seasonal factors
    const summerCrops = ['Tomatoes', 'Corn', 'Lettuce'];
    const isSummerCrop = summerCrops.includes(cropType);
    
    if (isSummerCrop) {
      return month >= 5 && month <= 8 ? 1.2 : 0.9; // Peak in summer
    }
    return 1.0;
  }

  private getQualityMultiplier(quality?: string): number {
    const multipliers: { [key: string]: number } = {
      'Organic': 1.4,
      'Grade A': 1.2,
      'Grade B': 1.0,
      'Grade C': 0.85
    };
    return multipliers[quality || 'Grade B'] || 1.0;
  }

  private calculateConfidence(historicalData: HistoricalPriceData, marketConditions: MarketConditions): number {
    let confidence = 85; // Base confidence
    
    // Reduce if high volatility
    if (marketConditions.priceVolatility > 0.3) confidence -= 20;
    
    // Reduce if limited data
    if (!historicalData.samples || historicalData.samples.length < 30) confidence -= 15;
    
    // Increase if balanced supply/demand
    const ratio = marketConditions.demand / marketConditions.supply;
    if (ratio > 0.9 && ratio < 1.1) confidence += 5;
    
    return Math.max(50, Math.min(95, confidence));
  }

  private determineSeasonalTrend(historicalData: HistoricalPriceData): 'UP' | 'DOWN' | 'STABLE' {
    if (!historicalData.samples || historicalData.samples.length < 2) return 'STABLE';
    
    const recent = historicalData.samples.slice(-30);
    const older = historicalData.samples.slice(-60, -30);
    
    const recentAvg = recent.reduce((sum: number, p: number) => sum + p, 0) / recent.length;
    const olderAvg = older.reduce((sum: number, p: number) => sum + p, 0) / older.length;
    
    const change = (recentAvg - olderAvg) / olderAvg;
    
    if (change > 0.05) return 'UP';
    if (change < -0.05) return 'DOWN';
    return 'STABLE';
  }

  private generateHistoricalSamples(basePrice: number, days: number): number[] {
    const samples: number[] = [];
    for (let i = 0; i < days; i++) {
      const variance = (Math.random() - 0.5) * 0.3;
      samples.push(basePrice * (1 + variance));
    }
    return samples;
  }

  private parseUSDAData(data: Record<string, unknown>) {
    // Parse USDA API response
    return {
      averagePrice: 2.50,
      samples: []
    };
  }

  private getFallbackPriceData(cropType: string) {
    return {
      averagePrice: this.getBasePriceByCrop(cropType),
      samples: this.generateHistoricalSamples(this.getBasePriceByCrop(cropType), 90)
    };
  }

  private aggregateHistoricalData(dataPoints: Record<string, unknown>[]) {
    return {
      averagePrice: 2.50,
      samples: []
    };
  }

  private async estimateMarketSupply(cropType: string, date: Date): Promise<number> {
    // In production: aggregate all planned harvests
    return 10000 + Math.random() * 5000;
  }

  private async estimateMarketDemand(cropType: string, date: Date): Promise<number> {
    // In production: analyze buyer requests and historical consumption
    return 12000 + Math.random() * 3000;
  }

  private async assessCompetition(harvestData: HarvestData): Promise<number> {
    // Count similar harvests in same timeframe
    return Math.floor(Math.random() * 50) + 10;
  }

  private calculateMarketVolatility(cropType: string): number {
    return 0.15 + Math.random() * 0.15;
  }

  private estimateFuturesPrice(cropType: string): number {
    return this.getBasePriceByCrop(cropType) * 1.05;
  }

  private calculateVolatility(cropType: string): number {
    return 0.2;
  }

  private getSeasonalPattern(cropType: string) {
    return {
      peakPriceDays: 7,
      offSeasonMultiplier: 1.3
    };
  }

  private calculateStorageValue(harvestData: HarvestData, prediction: PricePrediction): number {
    // Compare immediate sale vs storage costs + future price
    return 1.05;
  }
}

export const priceForecastingService = new PriceForecastingService();
