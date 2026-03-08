import Redis from 'ioredis';
import { logger } from '../utils/logger';

class CacheService {
  private client: Redis | null = null;
  private isEnabled: boolean = false;

  constructor() {
    this.initialize();
  }

  private initialize() {
    try {
      if (process.env.REDIS_URL) {
        this.client = new Redis(process.env.REDIS_URL, {
          retryStrategy: (times) => {
            const delay = Math.min(times * 50, 2000);
            return delay;
          },
          maxRetriesPerRequest: 3,
          enableReadyCheck: true,
          lazyConnect: true,
        });

        this.client.on('connect', () => {
          logger.info('Redis cache connected');
          this.isEnabled = true;
        });

        this.client.on('error', (err) => {
          logger.error('Redis cache error:', err);
          this.isEnabled = false;
        });

        this.client.on('close', () => {
          logger.warn('Redis cache connection closed');
          this.isEnabled = false;
        });

        // Connect lazily
        this.client.connect().catch((err) => {
          logger.error('Failed to connect to Redis:', err);
          this.isEnabled = false;
        });
      } else {
        logger.warn('Redis URL not configured - caching disabled');
      }
    } catch (error) {
      logger.error('Failed to initialize Redis:', error);
      this.isEnabled = false;
    }
  }

  async get<T>(key: string): Promise<T | null> {
    if (!this.isEnabled || !this.client) return null;

    try {
      const value = await this.client.get(key);
      if (!value) return null;

      return JSON.parse(value) as T;
    } catch (error) {
      logger.error(`Cache GET error for key ${key}:`, error);
      return null;
    }
  }

  async set(key: string, value: unknown, ttlSeconds: number = 3600): Promise<boolean> {
    if (!this.isEnabled || !this.client) return false;

    try {
      const serialized = JSON.stringify(value);
      await this.client.setex(key, ttlSeconds, serialized);
      return true;
    } catch (error) {
      logger.error(`Cache SET error for key ${key}:`, error);
      return false;
    }
  }

  async del(key: string | string[]): Promise<boolean> {
    if (!this.isEnabled || !this.client) return false;

    try {
      const keys = Array.isArray(key) ? key : [key];
      await this.client.del(...keys);
      return true;
    } catch (error) {
      logger.error(`Cache DELETE error:`, error);
      return false;
    }
  }

  async exists(key: string): Promise<boolean> {
    if (!this.isEnabled || !this.client) return false;

    try {
      const result = await this.client.exists(key);
      return result === 1;
    } catch (error) {
      logger.error(`Cache EXISTS error for key ${key}:`, error);
      return false;
    }
  }

  async invalidatePattern(pattern: string): Promise<number> {
    if (!this.isEnabled || !this.client) return 0;

    try {
      // Use SCAN instead of KEYS to avoid blocking Redis
      let cursor = '0';
      let deletedCount = 0;
      do {
        const [nextCursor, keys] = await this.client.scan(cursor, 'MATCH', pattern, 'COUNT', 100);
        cursor = nextCursor;
        if (keys.length > 0) {
          await this.client.del(...keys);
          deletedCount += keys.length;
        }
      } while (cursor !== '0');
      return deletedCount;
    } catch (error) {
      logger.error(`Cache INVALIDATE PATTERN error for ${pattern}:`, error);
      return 0;
    }
  }

  async flush(): Promise<boolean> {
    if (!this.isEnabled || !this.client) return false;

    try {
      await this.client.flushdb();
      return true;
    } catch (error) {
      logger.error('Cache FLUSH error:', error);
      return false;
    }
  }

  async getOrSet<T>(
    key: string,
    fetchFn: () => Promise<T>,
    ttlSeconds: number = 3600
  ): Promise<T> {
    // Try to get from cache first
    const cached = await this.get<T>(key);
    if (cached !== null) {
      return cached;
    }

    // Fetch fresh data
    const fresh = await fetchFn();

    // Cache the result
    await this.set(key, fresh, ttlSeconds);

    return fresh;
  }

  async increment(key: string, amount: number = 1): Promise<number> {
    if (!this.isEnabled || !this.client) return 0;

    try {
      return await this.client.incrby(key, amount);
    } catch (error) {
      logger.error(`Cache INCREMENT error for key ${key}:`, error);
      return 0;
    }
  }

  async setWithExpiry(key: string, value: unknown, expiryMs: number): Promise<boolean> {
    if (!this.isEnabled || !this.client) return false;

    try {
      const serialized = JSON.stringify(value);
      await this.client.psetex(key, expiryMs, serialized);
      return true;
    } catch (error) {
      logger.error(`Cache SET WITH EXPIRY error for key ${key}:`, error);
      return false;
    }
  }

  async ttl(key: string): Promise<number> {
    if (!this.isEnabled || !this.client) return -2;

    try {
      return await this.client.ttl(key);
    } catch (error) {
      logger.error(`Cache TTL error for key ${key}:`, error);
      return -2;
    }
  }

  isConnected(): boolean {
    return this.isEnabled && this.client !== null && this.client.status === 'ready';
  }

  async disconnect(): Promise<void> {
    if (this.client) {
      await this.client.quit();
      this.isEnabled = false;
    }
  }

  // Utility method to generate cache keys
  static generateKey(...parts: (string | number)[]): string {
    return parts.join(':');
  }

  // Cache warming for frequently accessed data
  async warmCache(warmingFunctions: Array<{ key: string; fn: () => Promise<unknown>; ttl: number }>) {
    logger.info('Warming cache...');
    
    const results = await Promise.allSettled(
      warmingFunctions.map(async ({ key, fn, ttl }) => {
        try {
          const data = await fn();
          await this.set(key, data, ttl);
          return { key, success: true };
        } catch (error) {
          logger.error(`Failed to warm cache for ${key}:`, error);
          return { key, success: false };
        }
      })
    );

    const succeeded = results.filter((r) => r.status === 'fulfilled').length;
    logger.info(`Cache warming complete: ${succeeded}/${results.length} succeeded`);
  }
}

export const cacheService = new CacheService();
export default cacheService;
