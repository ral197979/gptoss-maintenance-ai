import axios from 'axios';
import Redis from 'redis';
import logger from '../../utils/logger';

// ================================================================================
// FarmConnect v4.7.0 - FREE Weather Service
// ================================================================================
// Uses Open-Meteo.com - Completely FREE (no API key, unlimited requests)
// Powered by national weather services (NOAA, DWD, Met Office, etc.)
// SAVINGS: $18,000-24,000/year compared to OpenWeatherMap paid tier
// ================================================================================

export interface WeatherCurrent {
  temperature: number; // Celsius
  temperatureF: number; // Fahrenheit
  humidity: number; // Percentage
  precipitation: number; // mm
  windSpeed: number; // km/h
  windDirection: number; // Degrees
  pressure: number; // hPa
  cloudCover: number; // Percentage
  visibility: number; // meters
  uvIndex: number;
  weatherCode: number; // WMO Weather interpretation code
  weatherDescription: string;
  timestamp: Date;
  location: {
    latitude: number;
    longitude: number;
    name?: string;
    country?: string;
  };
}

export interface WeatherForecast {
  date: string; // YYYY-MM-DD
  temperatureMax: number;
  temperatureMin: number;
  precipitation: number;
  precipitationProbability: number; // Percentage
  windSpeed: number;
  weatherCode: number;
  weatherDescription: string;
  sunrise: string;
  sunset: string;
}

export interface WeatherAlert {
  event: string;
  severity: 'extreme' | 'severe' | 'moderate' | 'minor';
  description: string;
  start: Date;
  end: Date;
}

export interface AgriculturalWeather {
  soilTemperature: number; // Celsius at 10cm depth
  soilMoisture: number; // m³/m³
  evapotranspiration: number; // mm/day
  growingDegreeDays: number;
  frostRisk: boolean;
  heatStressRisk: boolean;
  irrigationNeeded: boolean;
  recommendations: string[];
}

// WMO Weather interpretation codes
const WEATHER_CODES: Record<number, string> = {
  0: 'Clear sky',
  1: 'Mainly clear',
  2: 'Partly cloudy',
  3: 'Overcast',
  45: 'Foggy',
  48: 'Depositing rime fog',
  51: 'Light drizzle',
  53: 'Moderate drizzle',
  55: 'Dense drizzle',
  61: 'Slight rain',
  63: 'Moderate rain',
  65: 'Heavy rain',
  71: 'Slight snow',
  73: 'Moderate snow',
  75: 'Heavy snow',
  77: 'Snow grains',
  80: 'Slight rain showers',
  81: 'Moderate rain showers',
  82: 'Violent rain showers',
  85: 'Slight snow showers',
  86: 'Heavy snow showers',
  95: 'Thunderstorm',
  96: 'Thunderstorm with slight hail',
  99: 'Thunderstorm with heavy hail',
};

export class FreeWeatherService {
  private redis: ReturnType<typeof Redis.createClient> | null = null;
  private cacheTTL: number = 1800; // 30 minutes cache for weather
  private apiUrl = 'https://api.open-meteo.com/v1'; // FREE - No API key required
  private geocodingUrl = 'https://geocoding-api.open-meteo.com/v1/search'; // FREE geocoding

  constructor() {
    // Initialize Redis client for caching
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
   * Get current weather by coordinates
   */
  async getCurrentWeather(
    latitude: number,
    longitude: number,
    locationName?: string
  ): Promise<WeatherCurrent> {
    const cacheKey = `weather_current:${latitude}:${longitude}`;

    // Try cache first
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

    // Fetch from FREE API
    try {
      const response = await axios.get(`${this.apiUrl}/forecast`, {
        params: {
          latitude,
          longitude,
          current: 'temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m,surface_pressure,cloud_cover,visibility,uv_index,weather_code',
          temperature_unit: 'celsius',
          wind_speed_unit: 'kmh',
          precipitation_unit: 'mm',
          timezone: 'auto'
        },
        timeout: 5000
      });

      const current = response.data.current;
      
      const weather: WeatherCurrent = {
        temperature: current.temperature_2m,
        temperatureF: this.celsiusToFahrenheit(current.temperature_2m),
        humidity: current.relative_humidity_2m,
        precipitation: current.precipitation,
        windSpeed: current.wind_speed_10m,
        windDirection: current.wind_direction_10m,
        pressure: current.surface_pressure,
        cloudCover: current.cloud_cover,
        visibility: current.visibility,
        uvIndex: current.uv_index,
        weatherCode: current.weather_code,
        weatherDescription: WEATHER_CODES[current.weather_code] || 'Unknown',
        timestamp: new Date(current.time),
        location: {
          latitude,
          longitude,
          name: locationName,
        }
      };

      // Cache the result
      if (this.redis) {
        try {
          await this.redis.setEx(
            cacheKey,
            this.cacheTTL,
            JSON.stringify(weather)
          );
        } catch (error) {
          logger.error('Redis set error:', error);
        }
      }

      return weather;
    } catch (error) {
      logger.error('Weather API error:', error instanceof Error ? error.message : String(error));
      throw new Error('Unable to fetch current weather');
    }
  }

  /**
   * Get weather forecast (7-day)
   */
  async getWeatherForecast(
    latitude: number,
    longitude: number,
    days: number = 7
  ): Promise<WeatherForecast[]> {
    const cacheKey = `weather_forecast:${latitude}:${longitude}:${days}`;

    // Try cache first
    if (this.redis) {
      try {
        const cached = await this.redis.get(cacheKey);
        if (cached) {
          return JSON.parse(cached);
        }
      } catch (error) {
        logger.error('Redis get error:', error);
      }
    }

    // Fetch from FREE API
    try {
      const response = await axios.get(`${this.apiUrl}/forecast`, {
        params: {
          latitude,
          longitude,
          daily: 'temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,wind_speed_10m_max,weather_code,sunrise,sunset',
          temperature_unit: 'celsius',
          wind_speed_unit: 'kmh',
          precipitation_unit: 'mm',
          timezone: 'auto',
          forecast_days: days
        },
        timeout: 5000
      });

      const daily = response.data.daily;
      
      const forecast: WeatherForecast[] = daily.time.map((date: string, index: number) => ({
        date,
        temperatureMax: daily.temperature_2m_max[index],
        temperatureMin: daily.temperature_2m_min[index],
        precipitation: daily.precipitation_sum[index],
        precipitationProbability: daily.precipitation_probability_max[index],
        windSpeed: daily.wind_speed_10m_max[index],
        weatherCode: daily.weather_code[index],
        weatherDescription: WEATHER_CODES[daily.weather_code[index]] || 'Unknown',
        sunrise: daily.sunrise[index],
        sunset: daily.sunset[index],
      }));

      // Cache the result
      if (this.redis) {
        try {
          await this.redis.setEx(
            cacheKey,
            this.cacheTTL,
            JSON.stringify(forecast)
          );
        } catch (error) {
          logger.error('Redis set error:', error);
        }
      }

      return forecast;
    } catch (error) {
      logger.error('Forecast API error:', error instanceof Error ? error.message : String(error));
      throw new Error('Unable to fetch weather forecast');
    }
  }

  /**
   * Get agricultural weather data (for farmers)
   */
  async getAgriculturalWeather(
    latitude: number,
    longitude: number
  ): Promise<AgriculturalWeather> {
    const cacheKey = `weather_agriculture:${latitude}:${longitude}`;

    // Try cache first
    if (this.redis) {
      try {
        const cached = await this.redis.get(cacheKey);
        if (cached) {
          return JSON.parse(cached);
        }
      } catch (error) {
        logger.error('Redis get error:', error);
      }
    }

    // Fetch from FREE API
    try {
      const response = await axios.get(`${this.apiUrl}/forecast`, {
        params: {
          latitude,
          longitude,
          current: 'temperature_2m,soil_temperature_6cm,soil_moisture_3_to_9cm',
          daily: 'et0_fao_evapotranspiration,temperature_2m_max,temperature_2m_min',
          temperature_unit: 'celsius',
          timezone: 'auto',
          forecast_days: 1
        },
        timeout: 5000
      });

      const current = response.data.current;
      const daily = response.data.daily;

      // Calculate growing degree days (base 10°C)
      const avgTemp = (daily.temperature_2m_max[0] + daily.temperature_2m_min[0]) / 2;
      const gdd = Math.max(0, avgTemp - 10);

      // Assess risks
      const frostRisk = daily.temperature_2m_min[0] < 2;
      const heatStressRisk = daily.temperature_2m_max[0] > 35;
      const irrigationNeeded = current.soil_moisture_3_to_9cm < 0.15 || 
                              daily.et0_fao_evapotranspiration[0] > 5;

      // Generate recommendations
      const recommendations: string[] = [];
      if (frostRisk) {
        recommendations.push('Frost risk detected. Consider frost protection measures.');
      }
      if (heatStressRisk) {
        recommendations.push('Heat stress risk. Ensure adequate irrigation and shade.');
      }
      if (irrigationNeeded) {
        recommendations.push('Soil moisture low. Irrigation recommended.');
      }
      if (gdd > 0) {
        recommendations.push(`Growing degree days: ${gdd.toFixed(1)}. Good conditions for growth.`);
      }

      const agWeather: AgriculturalWeather = {
        soilTemperature: current.soil_temperature_6cm || 0,
        soilMoisture: current.soil_moisture_3_to_9cm || 0,
        evapotranspiration: daily.et0_fao_evapotranspiration[0] || 0,
        growingDegreeDays: gdd,
        frostRisk,
        heatStressRisk,
        irrigationNeeded,
        recommendations
      };

      // Cache the result
      if (this.redis) {
        try {
          await this.redis.setEx(
            cacheKey,
            this.cacheTTL,
            JSON.stringify(agWeather)
          );
        } catch (error) {
          logger.error('Redis set error:', error);
        }
      }

      return agWeather;
    } catch (error) {
      logger.error('Agricultural weather API error:', error instanceof Error ? error.message : String(error));
      throw new Error('Unable to fetch agricultural weather data');
    }
  }

  /**
   * Get historical weather data (up to 90 days back)
   */
  async getHistoricalWeather(
    latitude: number,
    longitude: number,
    startDate: string, // YYYY-MM-DD
    endDate: string // YYYY-MM-DD
  ): Promise<Record<string, unknown>> {
    try {
      const response = await axios.get(`${this.apiUrl}/forecast`, {
        params: {
          latitude,
          longitude,
          start_date: startDate,
          end_date: endDate,
          daily: 'temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max,weather_code',
          temperature_unit: 'celsius',
          wind_speed_unit: 'kmh',
          precipitation_unit: 'mm',
          timezone: 'auto'
        },
        timeout: 5000
      });

      return response.data.daily;
    } catch (error) {
      logger.error('Historical weather API error:', error instanceof Error ? error.message : String(error));
      throw new Error('Unable to fetch historical weather data');
    }
  }

  /**
   * Get weather by city name (uses FREE geocoding)
   */
  async getWeatherByCity(cityName: string): Promise<WeatherCurrent> {
    // First, geocode the city name
    try {
      const geoResponse = await axios.get(this.geocodingUrl, {
        params: {
          name: cityName,
          count: 1,
          language: 'en',
          format: 'json'
        },
        timeout: 5000
      });

      if (!geoResponse.data.results || geoResponse.data.results.length === 0) {
        throw new Error(`City not found: ${cityName}`);
      }

      const location = geoResponse.data.results[0];
      
      // Get weather for the location
      return await this.getCurrentWeather(
        location.latitude,
        location.longitude,
        location.name
      );
    } catch (error) {
      logger.error('Geocoding error:', error instanceof Error ? error.message : String(error));
      throw new Error(`Unable to get weather for city: ${cityName}`);
    }
  }

  /**
   * Detect weather alerts based on forecast
   */
  async getWeatherAlerts(
    latitude: number,
    longitude: number
  ): Promise<WeatherAlert[]> {
    const forecast = await this.getWeatherForecast(latitude, longitude, 3);
    const alerts: WeatherAlert[] = [];

    forecast.forEach((day, index) => {
      // Extreme temperature alerts
      if (day.temperatureMax > 40) {
        alerts.push({
          event: 'Extreme Heat',
          severity: 'extreme',
          description: `Extreme heat expected. Temperature may reach ${day.temperatureMax}°C.`,
          start: new Date(day.date),
          end: new Date(new Date(day.date).setHours(23, 59, 59))
        });
      }

      if (day.temperatureMin < -10) {
        alerts.push({
          event: 'Extreme Cold',
          severity: 'extreme',
          description: `Extreme cold expected. Temperature may drop to ${day.temperatureMin}°C.`,
          start: new Date(day.date),
          end: new Date(new Date(day.date).setHours(23, 59, 59))
        });
      }

      // Heavy precipitation alerts
      if (day.precipitation > 50) {
        alerts.push({
          event: 'Heavy Rain',
          severity: 'severe',
          description: `Heavy rainfall expected. ${day.precipitation}mm of rain.`,
          start: new Date(day.date),
          end: new Date(new Date(day.date).setHours(23, 59, 59))
        });
      }

      // Storm alerts
      if (day.weatherCode >= 95) {
        alerts.push({
          event: 'Thunderstorm',
          severity: 'severe',
          description: 'Thunderstorms expected. Take necessary precautions.',
          start: new Date(day.date),
          end: new Date(new Date(day.date).setHours(23, 59, 59))
        });
      }

      // High wind alerts
      if (day.windSpeed > 60) {
        alerts.push({
          event: 'High Winds',
          severity: 'moderate',
          description: `Strong winds expected. Wind speeds up to ${day.windSpeed} km/h.`,
          start: new Date(day.date),
          end: new Date(new Date(day.date).setHours(23, 59, 59))
        });
      }
    });

    return alerts;
  }

  /**
   * Get weather summary for farmers
   */
  async getFarmerWeatherSummary(
    latitude: number,
    longitude: number
  ): Promise<{
    current: WeatherCurrent;
    forecast: WeatherForecast[];
    agricultural: AgriculturalWeather;
    alerts: WeatherAlert[];
    summary: string;
  }> {
    const [current, forecast, agricultural, alerts] = await Promise.all([
      this.getCurrentWeather(latitude, longitude),
      this.getWeatherForecast(latitude, longitude, 7),
      this.getAgriculturalWeather(latitude, longitude),
      this.getWeatherAlerts(latitude, longitude)
    ]);

    // Generate human-readable summary
    let summary = `Current conditions: ${current.weatherDescription}, ${current.temperature}°C. `;
    
    if (alerts.length > 0) {
      summary += `${alerts.length} weather alert(s) active. `;
    }
    
    if (agricultural.irrigationNeeded) {
      summary += `Irrigation recommended. `;
    }
    
    if (agricultural.frostRisk) {
      summary += `Frost risk tonight. `;
    }

    const avgTemp = forecast.slice(0, 7).reduce((sum, day) => 
      sum + (day.temperatureMax + day.temperatureMin) / 2, 0) / 7;
    summary += `7-day average: ${avgTemp.toFixed(1)}°C.`;

    return {
      current,
      forecast,
      agricultural,
      alerts,
      summary
    };
  }

  /**
   * Helper: Convert Celsius to Fahrenheit
   */
  private celsiusToFahrenheit(celsius: number): number {
    return Number(((celsius * 9/5) + 32).toFixed(1));
  }

  /**
   * Clear cache
   */
  async clearCache(latitude?: number, longitude?: number): Promise<void> {
    if (!this.redis) return;

    try {
      if (latitude !== undefined && longitude !== undefined) {
        const patterns = [
          `weather_current:${latitude}:${longitude}`,
          `weather_forecast:${latitude}:${longitude}:*`,
          `weather_agriculture:${latitude}:${longitude}`
        ];
        
        for (const pattern of patterns) {
          const keys = await this.redis.keys(pattern);
          if (keys.length > 0) {
            await this.redis.del(keys);
          }
        }
      } else {
        const keys = await this.redis.keys('weather_*');
        if (keys.length > 0) {
          await this.redis.del(keys);
        }
      }
    } catch (error) {
      logger.error('Redis cache clear error:', error);
    }
  }

  /**
   * Health check
   */
  async healthCheck(): Promise<{healthy: boolean; source: string; latency: number}> {
    const start = Date.now();
    try {
      // Test with known coordinates (London)
      await this.getCurrentWeather(51.5074, -0.1278, 'London');
      return {
        healthy: true,
        source: 'Open-Meteo.com',
        latency: Date.now() - start
      };
    } catch (error) {
      return {
        healthy: false,
        source: 'Error',
        latency: Date.now() - start
      };
    }
  }
}

export default new FreeWeatherService();
