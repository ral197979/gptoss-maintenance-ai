import { Request, Response, NextFunction } from 'express';
import { AuthRequest } from './auth.middleware';
import { cacheService } from '../services/cache.service';
import { logger } from '../utils/logger';

interface RateLimitOptions {
  windowMs: number; // Time window in milliseconds
  maxRequests: number; // Maximum requests per window
  message?: string;
  statusCode?: number;
  skipFailedRequests?: boolean;
  skipSuccessfulRequests?: boolean;
  keyGenerator?: (req: Request) => string;
  handler?: (req: Request, res: Response) => void;
  skip?: (req: Request) => boolean;
}

/**
 * Advanced rate limiter with Redis backend
 */
export class RateLimiter {
  private options: Required<RateLimitOptions>;

  constructor(options: RateLimitOptions) {
    this.options = {
      windowMs: options.windowMs,
      maxRequests: options.maxRequests,
      message: options.message || 'Too many requests, please try again later.',
      statusCode: options.statusCode || 429,
      skipFailedRequests: options.skipFailedRequests || false,
      skipSuccessfulRequests: options.skipSuccessfulRequests || false,
      keyGenerator: options.keyGenerator || this.defaultKeyGenerator,
      handler: options.handler || this.defaultHandler,
      skip: options.skip || (() => false),
    };
  }

  private defaultKeyGenerator(req: Request): string {
    // Use IP address and user ID if authenticated
    const ip = req.ip || req.socket.remoteAddress || 'unknown';
    const userId = (req as AuthRequest).user?.userId;
    return userId ? `ratelimit:user:${userId}` : `ratelimit:ip:${ip}`;
  }

  private defaultHandler(req: Request, res: Response): void {
    res.status(this.options.statusCode).json({
      success: false,
      message: this.options.message,
      retryAfter: Math.ceil(this.options.windowMs / 1000),
    });
  }

  middleware() {
    return async (req: Request, res: Response, next: NextFunction) => {
      // Skip if condition is met
      if (this.options.skip(req)) {
        return next();
      }

      try {
        const key = this.options.keyGenerator(req);
        const now = Date.now();
        const windowStart = now - this.options.windowMs;

        // Use Redis if available, otherwise use in-memory
        if (cacheService.isConnected()) {
          await this.handleRedisRateLimit(key, now, windowStart, req, res, next);
        } else {
          await this.handleInMemoryRateLimit(key, now, windowStart, req, res, next);
        }
      } catch (error) {
        logger.error('Rate limiter error:', error);
        // SECURITY: Fail closed — deny request on error to prevent brute-force during outages
        res.status(503).json({
          success: false,
          message: 'Service temporarily unavailable. Please try again later.',
        });
      }
    };
  }

  private async handleRedisRateLimit(
    key: string,
    now: number,
    windowStart: number,
    req: Request,
    res: Response,
    next: NextFunction
  ) {
    // Increment request count
    const count = await cacheService.increment(key);
    
    // Set expiry on first request
    if (count === 1) {
      await cacheService.setWithExpiry(key, count, this.options.windowMs);
    }

    // Set rate limit headers
    res.setHeader('X-RateLimit-Limit', this.options.maxRequests);
    res.setHeader('X-RateLimit-Remaining', Math.max(0, this.options.maxRequests - count));
    res.setHeader('X-RateLimit-Reset', new Date(now + this.options.windowMs).toISOString());

    // Check if limit exceeded
    if (count > this.options.maxRequests) {
      res.setHeader('Retry-After', Math.ceil(this.options.windowMs / 1000));
      logger.warn(`Rate limit exceeded for ${key}: ${count}/${this.options.maxRequests}`);
      return this.options.handler(req, res);
    }

    // Handle response to update counters
    if (this.options.skipFailedRequests || this.options.skipSuccessfulRequests) {
      this.wrapResponse(res, key, count, next);
    } else {
      next();
    }
  }

  private inMemoryStore = new Map<string, Array<number>>();

  private async handleInMemoryRateLimit(
    key: string,
    now: number,
    windowStart: number,
    req: Request,
    res: Response,
    next: NextFunction
  ) {
    // Get existing requests
    let requests = this.inMemoryStore.get(key) || [];
    
    // Filter out old requests
    requests = requests.filter(timestamp => timestamp > windowStart);
    
    // Add current request
    requests.push(now);
    this.inMemoryStore.set(key, requests);

    // Set rate limit headers
    res.setHeader('X-RateLimit-Limit', this.options.maxRequests);
    res.setHeader('X-RateLimit-Remaining', Math.max(0, this.options.maxRequests - requests.length));
    res.setHeader('X-RateLimit-Reset', new Date(now + this.options.windowMs).toISOString());

    // Check if limit exceeded
    if (requests.length > this.options.maxRequests) {
      res.setHeader('Retry-After', Math.ceil(this.options.windowMs / 1000));
      logger.warn(`Rate limit exceeded for ${key}: ${requests.length}/${this.options.maxRequests}`);
      return this.options.handler(req, res);
    }

    next();
  }

  private wrapResponse(res: Response, key: string, count: number, next: NextFunction) {
    const originalSend = res.send.bind(res);

    res.send = function (body: unknown) {
      const shouldSkip =
        (this.statusCode >= 400 && this.statusCode < 600 && this.skipFailedRequests) ||
        (this.statusCode < 400 && this.skipSuccessfulRequests);

      if (shouldSkip) {
        // Decrement counter
        cacheService.increment(key, -1).catch((err) => {
          logger.debug('Rate limiter decrement failed:', err);
        });
      }

      return originalSend(body);
    }.bind({ statusCode: res.statusCode, skipFailedRequests: this.options.skipFailedRequests, skipSuccessfulRequests: this.options.skipSuccessfulRequests });

    next();
  }

  // Clean up in-memory store periodically
  startCleanup() {
    setInterval(() => {
      const now = Date.now();
      const windowStart = now - this.options.windowMs;

      for (const [key, requests] of this.inMemoryStore.entries()) {
        const filtered = requests.filter(timestamp => timestamp > windowStart);
        
        if (filtered.length === 0) {
          this.inMemoryStore.delete(key);
        } else {
          this.inMemoryStore.set(key, filtered);
        }
      }
    }, this.options.windowMs);
  }
}

// Start cleanup for all pre-configured limiters to prevent memory leaks
const startAllCleanups = (limiters: Record<string, RateLimiter>) => {
  Object.values(limiters).forEach(limiter => limiter.startCleanup());
};

// Pre-configured rate limiters for common use cases
export const rateLimiters = {
  // General API - 100 requests per 15 minutes
  api: new RateLimiter({
    windowMs: 15 * 60 * 1000,
    maxRequests: 100,
    message: 'Too many requests from this IP, please try again later.',
  }),

  // Authentication - 5 requests per 15 minutes
  auth: new RateLimiter({
    windowMs: 15 * 60 * 1000,
    maxRequests: 5,
    message: 'Too many login attempts, please try again later.',
    skipSuccessfulRequests: true,
  }),

  // Strict - 10 requests per minute for sensitive endpoints
  strict: new RateLimiter({
    windowMs: 60 * 1000,
    maxRequests: 10,
    message: 'Rate limit exceeded for this endpoint.',
  }),

  // Generous - 1000 requests per hour for high-volume endpoints
  generous: new RateLimiter({
    windowMs: 60 * 60 * 1000,
    maxRequests: 1000,
  }),

  // File upload - 10 requests per hour
  upload: new RateLimiter({
    windowMs: 60 * 60 * 1000,
    maxRequests: 10,
    message: 'Too many file uploads, please try again later.',
  }),
};

// Start periodic cleanup for all in-memory stores
startAllCleanups(rateLimiters);

// Export default rate limiter
export const rateLimiter = rateLimiters.api.middleware();

// Export for custom configurations
export default RateLimiter;
