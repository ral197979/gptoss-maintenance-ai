import axios from 'axios';
import Redis from 'redis';
import logger from '../../utils/logger';

export interface ExchangeRate {
  base: string;
  rates: Record<string, number>;
  timestamp: Date;
}

export interface ConversionResult {
  from: string;
  to: string;
  amount: number;
  convertedAmount: number;
  rate: number;
  timestamp: Date;
}

export class CurrencyService {
  private redis: ReturnType<typeof Redis.createClient> | null = null;
  private apiKey: string;
  private apiUrl: string;
  private cacheTTL: number = 3600; // 1 hour in seconds

  constructor() {
    this.apiKey = process.env.EXCHANGE_RATE_API_KEY || '';
    this.apiUrl = process.env.EXCHANGE_RATE_API_URL || 'https://api.exchangerate-api.com/v4/latest';

    // Initialize Redis client
    if (process.env.REDIS_URL) {
      this.redis = Redis.createClient({
        url: process.env.REDIS_URL,
      });
      this.redis.connect().catch((err: unknown) => {
        logger.error('Redis connection error:', err);
      });
    }
  }

  /**
   * Get exchange rates for a base currency
   */
  async getExchangeRates(baseCurrency: string = 'USD'): Promise<ExchangeRate> {
    const cacheKey = `exchange_rates:${baseCurrency}`;

    // Try to get from cache first
    if (this.redis) {
      try {
        const cached = await this.redis.get(cacheKey);
        if (cached) {
          const data = JSON.parse(cached);
          return {
            ...data,
            timestamp: new Date(data.timestamp),
          };
        }
      } catch (error) {
        logger.error('Redis get error:', error);
      }
    }

    // Fetch from API
    try {
      const response = await axios.get(`${this.apiUrl}/${baseCurrency}`);
      
      const exchangeRate: ExchangeRate = {
        base: response.data.base,
        rates: response.data.rates,
        timestamp: new Date(response.data.time_last_updated || Date.now()),
      };

      // Cache the result
      if (this.redis) {
        try {
          await this.redis.setEx(
            cacheKey,
            this.cacheTTL,
            JSON.stringify(exchangeRate)
          );
        } catch (error) {
          logger.error('Redis set error:', error);
        }
      }

      return exchangeRate;
    } catch (error) {
      logger.error('Exchange rate API error:', error instanceof Error ? error.message : String(error));
      
      // Return fallback rates if API fails
      return this.getFallbackRates(baseCurrency);
    }
  }

  /**
   * Convert amount from one currency to another
   */
  async convert(
    amount: number,
    fromCurrency: string,
    toCurrency: string
  ): Promise<ConversionResult> {
    if (fromCurrency === toCurrency) {
      return {
        from: fromCurrency,
        to: toCurrency,
        amount,
        convertedAmount: amount,
        rate: 1,
        timestamp: new Date(),
      };
    }

    const rates = await this.getExchangeRates(fromCurrency);
    const rate = rates.rates[toCurrency];

    if (!rate) {
      throw new Error(`Exchange rate not found for ${toCurrency}`);
    }

    const convertedAmount = amount * rate;

    return {
      from: fromCurrency,
      to: toCurrency,
      amount,
      convertedAmount: Number(convertedAmount.toFixed(2)),
      rate,
      timestamp: rates.timestamp,
    };
  }

  /**
   * Get multiple conversions at once
   */
  async convertToMultiple(
    amount: number,
    fromCurrency: string,
    toCurrencies: string[]
  ): Promise<ConversionResult[]> {
    const rates = await this.getExchangeRates(fromCurrency);
    
    return toCurrencies.map(toCurrency => {
      const rate = rates.rates[toCurrency] || 1;
      const convertedAmount = amount * rate;

      return {
        from: fromCurrency,
        to: toCurrency,
        amount,
        convertedAmount: Number(convertedAmount.toFixed(2)),
        rate,
        timestamp: rates.timestamp,
      };
    });
  }

  /**
   * Format currency amount
   */
  formatCurrency(amount: number, currency: string, locale?: string): string {
    const localeMap: Record<string, string> = {
      USD: 'en-US',
      EUR: 'de-DE',
      GBP: 'en-GB',
      JPY: 'ja-JP',
      CNY: 'zh-CN',
      PHP: 'en-PH',
      INR: 'en-IN',
    };

    const currencyLocale = locale || localeMap[currency] || 'en-US';

    return new Intl.NumberFormat(currencyLocale, {
      style: 'currency',
      currency,
    }).format(amount);
  }

  /**
   * Get currency symbol
   */
  getCurrencySymbol(currency: string): string {
    const symbols: Record<string, string> = {
      USD: '$',
      EUR: '€',
      GBP: '£',
      JPY: '¥',
      CNY: '¥',
      PHP: '₱',
      INR: '₹',
      KRW: '₩',
      AUD: 'A$',
      CAD: 'C$',
      SGD: 'S$',
      MXN: 'MX$',
      BRL: 'R$',
      ZAR: 'R',
      THB: '฿',
      VND: '₫',
      IDR: 'Rp',
      MYR: 'RM',
    };

    return symbols[currency] || currency;
  }

  /**
   * Get list of supported currencies
   */
  getSupportedCurrencies(): Array<{ code: string; name: string; symbol: string }> {
    return [
      { code: 'USD', name: 'US Dollar', symbol: '$' },
      { code: 'EUR', name: 'Euro', symbol: '€' },
      { code: 'GBP', name: 'British Pound', symbol: '£' },
      { code: 'JPY', name: 'Japanese Yen', symbol: '¥' },
      { code: 'CNY', name: 'Chinese Yuan', symbol: '¥' },
      { code: 'PHP', name: 'Philippine Peso', symbol: '₱' },
      { code: 'INR', name: 'Indian Rupee', symbol: '₹' },
      { code: 'KRW', name: 'Korean Won', symbol: '₩' },
      { code: 'AUD', name: 'Australian Dollar', symbol: 'A$' },
      { code: 'CAD', name: 'Canadian Dollar', symbol: 'C$' },
      { code: 'SGD', name: 'Singapore Dollar', symbol: 'S$' },
      { code: 'MXN', name: 'Mexican Peso', symbol: 'MX$' },
      { code: 'BRL', name: 'Brazilian Real', symbol: 'R$' },
      { code: 'ZAR', name: 'South African Rand', symbol: 'R' },
      { code: 'THB', name: 'Thai Baht', symbol: '฿' },
      { code: 'VND', name: 'Vietnamese Dong', symbol: '₫' },
      { code: 'IDR', name: 'Indonesian Rupiah', symbol: 'Rp' },
      { code: 'MYR', name: 'Malaysian Ringgit', symbol: 'RM' },
    ];
  }

  /**
   * Validate currency code
   */
  isValidCurrency(currency: string): boolean {
    const supported = this.getSupportedCurrencies();
    return supported.some(c => c.code === currency);
  }

  /**
   * Get fallback rates (static rates for when API fails)
   */
  private getFallbackRates(baseCurrency: string): ExchangeRate {
    // Static fallback rates (USD as base)
    const staticRates: Record<string, number> = {
      USD: 1.0,
      EUR: 0.92,
      GBP: 0.79,
      JPY: 149.50,
      CNY: 7.24,
      PHP: 56.50,
      INR: 83.12,
      KRW: 1329.00,
      AUD: 1.53,
      CAD: 1.36,
      SGD: 1.34,
      MXN: 17.20,
      BRL: 4.97,
      ZAR: 18.65,
      THB: 35.80,
      VND: 24500.00,
      IDR: 15800.00,
      MYR: 4.70,
    };

    // If base is not USD, convert rates
    if (baseCurrency !== 'USD') {
      const baseRate = staticRates[baseCurrency] || 1;
      const convertedRates: Record<string, number> = {};
      
      Object.entries(staticRates).forEach(([currency, rate]) => {
        convertedRates[currency] = rate / baseRate;
      });

      return {
        base: baseCurrency,
        rates: convertedRates,
        timestamp: new Date(),
      };
    }

    return {
      base: 'USD',
      rates: staticRates,
      timestamp: new Date(),
    };
  }

  /**
   * Clear exchange rate cache
   */
  async clearCache(baseCurrency?: string): Promise<void> {
    if (!this.redis) return;

    try {
      if (baseCurrency) {
        await this.redis.del(`exchange_rates:${baseCurrency}`);
      } else {
        const keys = await this.redis.keys('exchange_rates:*');
        if (keys.length > 0) {
          await this.redis.del(keys);
        }
      }
    } catch (error) {
      logger.error('Redis cache clear error:', error);
    }
  }
}

export default new CurrencyService();
