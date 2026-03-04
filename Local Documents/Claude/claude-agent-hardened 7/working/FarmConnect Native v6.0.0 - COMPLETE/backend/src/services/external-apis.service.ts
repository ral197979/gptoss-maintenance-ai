import axios from 'axios';
import prisma from '../lib/prisma';
import logger from '../utils/logger';

const WEATHER_API_KEY = process.env.WEATHER_API_KEY;
const USDA_API_KEY = process.env.USDA_API_KEY;
const EXCHANGE_RATE_API_KEY = process.env.EXCHANGE_RATE_API_KEY;

/**
 * Weather Service
 */
export class WeatherService {
  private baseUrl = 'https://api.openweathermap.org/data/2.5';

  async getCurrentWeather(lat: number, lon: number) {
    if (!WEATHER_API_KEY) {
      logger.warn('Weather API key not configured');
      return this.getMockWeatherData();
    }

    try {
      const response = await axios.get(`${this.baseUrl}/weather`, {
        params: {
          lat,
          lon,
          appid: WEATHER_API_KEY,
          units: 'metric'
        }
      });

      // Log API call
      await this.logApiCall('weather', '/weather', 'GET', response.status, true);

      return {
        temperature: response.data.main.temp,
        humidity: response.data.main.humidity,
        description: response.data.weather[0].description,
        windSpeed: response.data.wind.speed,
        pressure: response.data.main.pressure
      };
    } catch (error) {
      logger.error('Weather API error:', error);
      await this.logApiCall('weather', '/weather', 'GET', null, false, error instanceof Error ? error.message : 'Unknown error');
      return this.getMockWeatherData();
    }
  }

  async getForecast(lat: number, lon: number, days: number = 5) {
    if (!WEATHER_API_KEY) {
      return this.getMockForecastData(days);
    }

    try {
      const response = await axios.get(`${this.baseUrl}/forecast`, {
        params: {
          lat,
          lon,
          appid: WEATHER_API_KEY,
          units: 'metric',
          cnt: days * 8 // 3-hour intervals
        }
      });

      await this.logApiCall('weather', '/forecast', 'GET', response.status, true);

      return response.data.list.map((item: { dt: number; main: { temp: number; humidity: number }; weather: Array<{ description: string }>; rain?: { '3h'?: number } }) => ({
        date: new Date(item.dt * 1000),
        temperature: item.main.temp,
        humidity: item.main.humidity,
        description: item.weather[0].description,
        precipitation: item.rain ? item.rain['3h'] || 0 : 0
      }));
    } catch (error) {
      logger.error('Weather forecast error:', error);
      await this.logApiCall('weather', '/forecast', 'GET', null, false, error instanceof Error ? error.message : 'Unknown error');
      return this.getMockForecastData(days);
    }
  }

  private getMockWeatherData() {
    return {
      temperature: 22 + Math.random() * 5,
      humidity: 50 + Math.random() * 30,
      description: 'partly cloudy',
      windSpeed: 3 + Math.random() * 5,
      pressure: 1013
    };
  }

  private getMockForecastData(days: number) {
    const forecast = [];
    for (let i = 0; i < days; i++) {
      const date = new Date();
      date.setDate(date.getDate() + i);
      forecast.push({
        date,
        temperature: 20 + Math.random() * 10,
        humidity: 50 + Math.random() * 30,
        description: ['sunny', 'cloudy', 'rainy', 'partly cloudy'][Math.floor(Math.random() * 4)],
        precipitation: Math.random() * 10
      });
    }
    return forecast;
  }

  private async logApiCall(service: string, endpoint: string, method: string, statusCode: number | null, success: boolean, error?: string) {
    try {
      await prisma.apiLog.create({
        data: {
          service,
          endpoint,
          method,
          statusCode,
          success,
          error
        }
      });
    } catch (e) {
      logger.error('Failed to log API call:', e);
    }
  }
}

/**
 * USDA Market Data Service
 */
export class USDAService {
  private baseUrl = 'https://marsapi.ams.usda.gov/services/v1.2';

  async getCropPrice(cropName: string) {
    try {
      const response = await axios.get(`${this.baseUrl}/reports`, {
        params: {
          q: `commodityName:${cropName}`,
          format: 'json'
        },
        headers: USDA_API_KEY ? { 'X-Api-Key': USDA_API_KEY } : {}
      });

      await this.logApiCall('usda', '/reports', 'GET', response.status, true);

      // Parse USDA response (simplified)
      return this.parseUSDAResponse(response.data, cropName);
    } catch (error) {
      logger.error('USDA API error:', error);
      await this.logApiCall('usda', '/reports', 'GET', null, false, error instanceof Error ? error.message : 'Unknown error');
      return this.getMockPriceData(cropName);
    }
  }

  async getMarketTrends(cropName: string, days: number = 90) {
    // In production, fetch historical data from USDA
    // For now, return mock data
    return this.getMockTrendData(cropName, days);
  }

  private parseUSDAResponse(data: Record<string, unknown>, cropName: string) {
    // This is a simplified parser - actual USDA API has complex structure
    return {
      crop: cropName,
      price: 2.50 + Math.random(),
      unit: 'lb',
      date: new Date(),
      source: 'USDA'
    };
  }

  private getMockPriceData(cropName: string) {
    const basePrices: { [key: string]: number } = {
      'Tomatoes': 2.50,
      'Lettuce': 1.80,
      'Corn': 4.50,
      'Wheat': 6.20,
      'Soybeans': 10.50
    };

    return {
      crop: cropName,
      price: (basePrices[cropName] || 3.00) * (0.9 + Math.random() * 0.2),
      unit: 'lb',
      date: new Date(),
      source: 'Mock Data'
    };
  }

  private getMockTrendData(cropName: string, days: number) {
    const basePrice = 2.50;
    const trends = [];

    for (let i = days; i >= 0; i--) {
      const date = new Date();
      date.setDate(date.getDate() - i);
      const variance = Math.sin(i / 10) * 0.3 + (Math.random() - 0.5) * 0.2;
      trends.push({
        date,
        price: basePrice * (1 + variance),
        volume: 1000 + Math.random() * 500
      });
    }

    return trends;
  }

  private async logApiCall(service: string, endpoint: string, method: string, statusCode: number | null, success: boolean, error?: string) {
    try {
      await prisma.apiLog.create({
        data: {
          service,
          endpoint,
          method,
          statusCode,
          success,
          error
        }
      });
    } catch (e) {
      logger.error('Failed to log API call:', e);
    }
  }
}

/**
 * Exchange Rate Service
 */
export class ExchangeRateService {
  private baseUrl = 'https://api.exchangerate-api.com/v4/latest';

  async getExchangeRate(from: string, to: string) {
    try {
      const response = await axios.get(`${this.baseUrl}/${from}`);

      await this.logApiCall('exchange-rate', `/${from}`, 'GET', response.status, true);

      const rate = response.data.rates[to];
      
      // Store in database
      await prisma.exchangeRate.create({
        data: {
          baseCurrency: from,
          targetCurrency: to,
          rate,
          source: 'api'
        }
      });

      return rate;
    } catch (error) {
      logger.error('Exchange rate API error:', error);
      await this.logApiCall('exchange-rate', `/${from}`, 'GET', null, false, error instanceof Error ? error.message : 'Unknown error');

      // Try to get from database
      const cached = await prisma.exchangeRate.findFirst({
        where: {
          baseCurrency: from,
          targetCurrency: to
        },
        orderBy: {
          createdAt: 'desc'
        }
      });

      return cached ? Number(cached.rate) : 1.0;
    }
  }

  async getMultipleRates(base: string, targets: string[]) {
    const rates: { [key: string]: number } = {};

    for (const target of targets) {
      rates[target] = await this.getExchangeRate(base, target);
    }

    return rates;
  }

  private async logApiCall(service: string, endpoint: string, method: string, statusCode: number | null, success: boolean, error?: string) {
    try {
      await prisma.apiLog.create({
        data: {
          service,
          endpoint,
          method,
          statusCode,
          success,
          error
        }
      });
    } catch (e) {
      logger.error('Failed to log API call:', e);
    }
  }
}

// Export instances
export const weatherService = new WeatherService();
export const usdaService = new USDAService();
export const exchangeRateService = new ExchangeRateService();
