import { Request, Response, NextFunction } from 'express';
import { cacheService } from '../services/cache.service';
import { logger } from '../utils/logger';
import crypto from 'crypto';

interface CacheOptions {
  ttl?: number; // Time to live in seconds
  keyPrefix?: string;
  excludeQuery?: string[]; // Query params to exclude from cache key
  varyBy?: string[]; // Request properties to include in cache key (e.g., ['user.id', 'headers.accept-language'])
  condition?: (req: Request) => boolean; // Conditional caching
}

/**
 * Middleware to cache API responses
 * Usage: router.get('/products', cacheMiddleware({ ttl: 300 }), handler)
 */
export const cacheMiddleware = (options: CacheOptions = {}) => {
  const {
    ttl = 300, // 5 minutes default
    keyPrefix = 'api',
    excludeQuery = [],
    varyBy = [],
    condition = () => true,
  } = options;

  return async (req: Request, res: Response, next: NextFunction) => {
    // Only cache GET requests
    if (req.method !== 'GET') {
      return next();
    }

    // Check condition
    if (!condition(req)) {
      return next();
    }

    // Check if cache is enabled
    if (!cacheService.isConnected()) {
      return next();
    }

    try {
      // Generate cache key
      const cacheKey = generateCacheKey(req, keyPrefix, excludeQuery, varyBy);

      // Try to get cached response
      const cachedResponse = await cacheService.get<{
        status: number;
        headers: Record<string, string>;
        body: unknown;
      }>(cacheKey);

      if (cachedResponse) {
        // Return cached response
        logger.debug(`Cache HIT: ${cacheKey}`);
        
        // Set cached headers
        Object.entries(cachedResponse.headers).forEach(([key, value]) => {
          res.setHeader(key, value);
        });
        
        // Add cache header
        res.setHeader('X-Cache', 'HIT');
        // X-Cache-Key intentionally omitted — exposes internal cache structure
        
        return res.status(cachedResponse.status).json(cachedResponse.body);
      }

      logger.debug(`Cache MISS: ${cacheKey}`);

      // Override res.json to cache the response
      const originalJson = res.json.bind(res);
      
      res.json = function (body: unknown) {
        // Cache the response
        const responseData = {
          status: res.statusCode,
          headers: {
            'content-type': res.getHeader('content-type') as string || 'application/json',
          },
          body,
        };

        // Only cache successful responses
        if (res.statusCode >= 200 && res.statusCode < 300) {
          cacheService.set(cacheKey, responseData, ttl).catch((err) => {
            logger.error('Failed to cache response:', err);
          });
        }

        // Add cache headers
        res.setHeader('X-Cache', 'MISS');
        // X-Cache-Key intentionally omitted — exposes internal cache structure

        return originalJson(body);
      };

      next();
    } catch (error) {
      logger.error('Cache middleware error:', error);
      next();
    }
  };
};

/**
 * Middleware to invalidate cache based on patterns
 */
export const invalidateCacheMiddleware = (patterns: string[]) => {
  return async (req: Request, res: Response, next: NextFunction) => {
    try {
      // Store original send function
      const originalSend = res.send.bind(res);

      res.send = function (body: unknown) {
        // Invalidate cache after successful write operations
        if (res.statusCode >= 200 && res.statusCode < 300) {
          Promise.all(
            patterns.map(pattern => cacheService.invalidatePattern(pattern))
          ).catch((err) => {
            logger.error('Failed to invalidate cache:', err);
          });
        }

        return originalSend(body);
      };

      next();
    } catch (error) {
      logger.error('Cache invalidation middleware error:', error);
      next();
    }
  };
};

/**
 * Generate a deterministic cache key from request
 */
function generateCacheKey(
  req: Request,
  prefix: string,
  excludeQuery: string[],
  varyBy: string[]
): string {
  const parts = [prefix, req.path];

  // Add query parameters (excluding specified ones)
  const queryParams = { ...req.query };
  excludeQuery.forEach(param => delete queryParams[param]);
  
  if (Object.keys(queryParams).length > 0) {
    const sortedQuery = Object.keys(queryParams)
      .sort()
      .map(key => `${key}=${queryParams[key]}`)
      .join('&');
    parts.push(sortedQuery);
  }

  // Add vary-by properties
  varyBy.forEach(prop => {
    const value = getNestedProperty(req, prop);
    if (value) {
      parts.push(`${prop}:${value}`);
    }
  });

  // Create hash for long keys
  const key = parts.join('|');
  if (key.length > 200) {
    const hash = crypto.createHash('md5').update(key).digest('hex');
    return `${prefix}:${hash}`;
  }

  return key.replace(/[^a-zA-Z0-9:_-]/g, '_');
}

/**
 * Get nested property from object using dot notation
 */
function getNestedProperty(obj: Record<string, unknown>, path: string): unknown {
  return path.split('.').reduce((current, prop) => current?.[prop], obj);
}

/**
 * Cache warming utility
 */
export const warmAPICache = async (routes: Array<{
  path: string;
  query?: Record<string, string>;
  ttl: number;
}>) => {
  logger.info('Warming API cache...');
  
  // This would typically make internal requests to warm the cache
  // Implementation depends on your specific needs
  
  logger.info('API cache warming complete');
};

export default cacheMiddleware;
