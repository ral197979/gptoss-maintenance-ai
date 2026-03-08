import { Request, Response, NextFunction } from 'express';
import crypto from 'crypto';
import helmet from 'helmet';
import { AuthRequest } from './auth.middleware';
import logger from '../utils/logger';

/**
 * Enhanced security headers configuration
 */
export const enhancedSecurityHeaders = () => {
  return helmet({
    // Content Security Policy
    contentSecurityPolicy: {
      directives: {
        defaultSrc: ["'self'"],
        scriptSrc: [
          "'self'",
          'https://cdn.jsdelivr.net',
          'https://unpkg.com',
        ],
        styleSrc: [
          "'self'",
          "'unsafe-inline'",
          'https://fonts.googleapis.com',
        ],
        fontSrc: [
          "'self'",
          'https://fonts.gstatic.com',
        ],
        imgSrc: [
          "'self'",
          'data:',
          'https:',
          'blob:',
        ],
        connectSrc: [
          "'self'",
          process.env.API_URL || 'http://localhost:4000',
        ],
        frameSrc: ["'none'"],
        objectSrc: ["'none'"],
        upgradeInsecureRequests: process.env.NODE_ENV === 'production' ? [] : null,
      },
    },

    // Cross-Origin policies
    crossOriginEmbedderPolicy: false, // May break third-party embeds
    crossOriginOpenerPolicy: { policy: 'same-origin' },
    crossOriginResourcePolicy: { policy: 'cross-origin' },

    // DNS Prefetch Control
    dnsPrefetchControl: { allow: false },

    // Frameguard (prevent clickjacking)
    frameguard: { action: 'deny' },

    // Hide Powered-By header
    hidePoweredBy: true,

    // HTTP Strict Transport Security
    hsts: {
      maxAge: 31536000, // 1 year
      includeSubDomains: true,
      preload: true,
    },

    // IE No Open
    ieNoOpen: true,

    // Don't sniff MIME types
    noSniff: true,

    // Origin Agent Cluster
    originAgentCluster: true,

    // Permitted Cross-Domain Policies
    permittedCrossDomainPolicies: { permittedPolicies: 'none' },

    // Referrer Policy
    referrerPolicy: { policy: 'strict-origin-when-cross-origin' },

    // X-Content-Type-Options
    xssFilter: true,
  });
};

/**
 * Additional custom security headers
 */
export const customSecurityHeaders = (req: Request, res: Response, next: NextFunction) => {
  // Permissions Policy (formerly Feature Policy)
  res.setHeader(
    'Permissions-Policy',
    'geolocation=(self), camera=(self), microphone=(self), payment=(self)'
  );

  // X-Request-ID for tracking
  if (!req.headers['x-request-id']) {
    res.setHeader('X-Request-ID', crypto.randomUUID());
  }

  // Server header (hide version info)
  res.removeHeader('X-Powered-By');
  res.setHeader('X-Server', 'FarmConnect');

  // Cache control for API responses
  if (req.path.startsWith('/api/')) {
    res.setHeader('Cache-Control', 'no-store, no-cache, must-revalidate, private');
    res.setHeader('Pragma', 'no-cache');
    res.setHeader('Expires', '0');
  }

  next();
};

/**
 * CORS configuration with security in mind
 */
export const secureCorsOptions = {
  origin: (origin: string | undefined, callback: (err: Error | null, allow?: boolean) => void) => {
    const allowedOrigins = process.env.ALLOWED_ORIGINS?.split(',') || [
      'http://localhost:3000',
      'http://localhost:3001',
    ];

    // Allow requests with no origin (mobile apps, server-to-server)
    // but reject the literal string 'null' which comes from sandboxed iframes/data: URIs
    if (!origin) {
      return callback(null, true);
    }

    if (origin === 'null') {
      return callback(new Error('Not allowed by CORS'));
    }

    if (allowedOrigins.includes(origin)) {
      callback(null, true);
    } else {
      callback(new Error('Not allowed by CORS'));
    }
  },
  credentials: true,
  methods: ['GET', 'POST', 'PUT', 'DELETE', 'PATCH', 'OPTIONS'],
  allowedHeaders: [
    'Content-Type',
    'Authorization',
    'X-Requested-With',
    'Accept',
    'X-API-Version',
  ],
  exposedHeaders: [
    'X-RateLimit-Limit',
    'X-RateLimit-Remaining',
    'X-RateLimit-Reset',
    'X-API-Version',
  ],
  maxAge: 86400, // 24 hours
};

/**
 * Request sanitization middleware
 */
export const sanitizeRequest = (req: Request, res: Response, next: NextFunction) => {
  // Sanitize string inputs: remove null bytes, strip HTML tags, reject NoSQL operators
  const sanitizeObject = (obj: unknown): unknown => {
    if (typeof obj === 'string') {
      return obj
        .replace(/\0/g, '')                    // null bytes
        .replace(/<\/?[^>]+(>|$)/g, '')        // HTML tags (XSS)
        .replace(/[\x00-\x08\x0B\x0C\x0E-\x1F]/g, ''); // control characters
    }
    if (Array.isArray(obj)) {
      return obj.map(sanitizeObject);
    }
    if (obj && typeof obj === 'object') {
      const sanitized: Record<string, unknown> = {};
      const record = obj as Record<string, unknown>;
      for (const key in record) {
        // Reject keys starting with $ (NoSQL injection operators)
        if (key.startsWith('$')) continue;
        sanitized[key] = sanitizeObject(record[key]);
      }
      return sanitized;
    }
    return obj;
  };

  if (req.body) {
    req.body = sanitizeObject(req.body);
  }
  if (req.query) {
    req.query = sanitizeObject(req.query);
  }
  if (req.params) {
    req.params = sanitizeObject(req.params);
  }

  next();
};

/**
 * Security audit logging
 */
export const securityAuditLog = (req: Request, res: Response, next: NextFunction) => {
  // Log security-sensitive operations
  const sensitiveRoutes = ['/api/auth', '/api/users', '/api/admin'];
  const isSensitive = sensitiveRoutes.some(route => req.path.startsWith(route));

  if (isSensitive) {
    const auditData = {
      timestamp: new Date().toISOString(),
      method: req.method,
      path: req.path,
      ip: req.ip,
      userAgent: req.get('user-agent'),
      userId: (req as AuthRequest).user?.userId,
    };

    logger.info('Security audit event', auditData);
  }

  next();
};

export default {
  enhancedSecurityHeaders,
  customSecurityHeaders,
  secureCorsOptions,
  sanitizeRequest,
  securityAuditLog,
};
