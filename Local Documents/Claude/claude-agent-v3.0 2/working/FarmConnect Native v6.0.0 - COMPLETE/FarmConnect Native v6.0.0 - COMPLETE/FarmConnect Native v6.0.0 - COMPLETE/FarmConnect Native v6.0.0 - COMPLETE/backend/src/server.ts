import express, { Application, Request, Response, NextFunction } from 'express';
import cors from 'cors';
import compression from 'compression';
import cookieParser from 'cookie-parser';
import 'express-async-errors';
import dotenv from 'dotenv';

// Import routes
import authRoutes from './routes/auth.routes';
import productRoutes from './routes/product.routes';
import orderRoutes from './routes/order.routes';
import paymentRoutes from './routes/payment.routes';
import userRoutes from './routes/user.routes';
import currencyRoutes from './routes/currency.routes';
import harvestRoutes from './routes/harvest.routes';
import fintechRoutes from './routes/fintech.routes';
import adminRoutes from './routes/admin.routes';

// Import middleware
import { errorHandler } from './middleware/errorHandler';
import { rateLimiters } from './middleware/rateLimiter-enhanced';
import { logger } from './utils/logger';
import { performanceMonitor } from './utils/performance';
import { apiVersioning } from './middleware/apiVersioning.middleware';
import {
  enhancedSecurityHeaders,
  customSecurityHeaders,
  secureCorsOptions,
  sanitizeRequest,
  securityAuditLog,
} from './middleware/security.middleware';
import { authenticate, authorize } from './middleware/auth.middleware';

// Import services
import { cacheService } from './services/cache.service';
import { checkDatabaseHealth } from './lib/prisma-optimized';

// Load environment variables
dotenv.config();

const app: Application = express();
const PORT = process.env.PORT || 4000;

// ========================================
// SECURITY MIDDLEWARE
// ========================================

// Enhanced security headers (Helmet)
app.use(enhancedSecurityHeaders());

// Custom security headers
app.use(customSecurityHeaders);

// CORS configuration with security
app.use(cors(secureCorsOptions));

// Request sanitization
app.use(sanitizeRequest);

// Security audit logging
app.use(securityAuditLog);

// ========================================
// BODY PARSING MIDDLEWARE
// ========================================

// SECURITY: Preserve raw body on webhook routes for signature verification
// Stripe, GCash, PayMaya webhooks need raw Buffer to verify HMAC signatures
app.use(express.json({
  limit: '10mb',
  verify: (req: Request, _res, buf) => {
    if (req.url?.includes('/webhook/')) {
      (req as Request & { rawBody?: Buffer }).rawBody = buf;
    }
  },
}));
app.use(express.urlencoded({ extended: true, limit: '10mb' }));
app.use(cookieParser());

// ========================================
// COMPRESSION
// ========================================

app.use(compression({
  threshold: 1024, // Only compress responses > 1KB
  level: 6, // Compression level (0-9)
}));

// ========================================
// PERFORMANCE MONITORING
// ========================================

app.use(performanceMonitor.middleware());

// Start periodic monitoring
performanceMonitor.startPeriodicLogging(60000); // Every minute
performanceMonitor.startSystemMonitoring(300000); // Every 5 minutes

// ========================================
// API VERSIONING
// ========================================

app.use(apiVersioning.middleware());

// ========================================
// RATE LIMITING
// ========================================

// Apply different rate limiters to different route groups
app.use('/api/v1/auth', rateLimiters.auth.middleware());
app.use('/api/auth', rateLimiters.auth.middleware());
app.use('/api', rateLimiters.api.middleware());

// ========================================
// HEALTH CHECK ENDPOINTS
// ========================================

// Basic health check
app.get('/health', async (req: Request, res: Response) => {
  const dbHealthy = await checkDatabaseHealth();
  const cacheHealthy = cacheService.isConnected();

  const status = dbHealthy && cacheHealthy ? 'healthy' : 'degraded';

  res.status(status === 'healthy' ? 200 : 503).json({
    status,
    timestamp: new Date().toISOString(),
    uptime: process.uptime(),
    environment: process.env.NODE_ENV,
    services: {
      database: dbHealthy ? 'up' : 'down',
      cache: cacheHealthy ? 'up' : 'down',
    },
  });
});

// Detailed health check (admin only)
app.get('/health/detailed', authenticate, authorize('ADMIN'), async (req: Request, res: Response) => {
  const healthStatus = performanceMonitor.getHealthStatus();
  const dbHealthy = await checkDatabaseHealth();
  const cacheHealthy = cacheService.isConnected();

  res.json({
    ...healthStatus,
    services: {
      database: { status: dbHealthy ? 'up' : 'down' },
      cache: { status: cacheHealthy ? 'up' : 'down' },
    },
  });
});

// Readiness check (K8s)
app.get('/ready', async (req: Request, res: Response) => {
  const dbHealthy = await checkDatabaseHealth();
  
  if (dbHealthy) {
    res.status(200).json({ ready: true });
  } else {
    res.status(503).json({ ready: false });
  }
});

// Liveness check (K8s)
app.get('/live', (req: Request, res: Response) => {
  res.status(200).json({ alive: true });
});

// Metrics endpoint for Prometheus (admin only)
app.get('/metrics', authenticate, authorize('ADMIN'), async (req: Request, res: Response) => {
  const metrics = performanceMonitor.getMetrics();
  const systemMetrics = performanceMonitor.getSystemMetrics();

  res.json({
    application: metrics,
    system: systemMetrics,
  });
});

// ========================================
// API ROUTES (v1)
// ========================================

app.use('/api/v1/auth', authRoutes);
app.use('/api/v1/products', productRoutes);
app.use('/api/v1/orders', orderRoutes);
app.use('/api/v1/payments', paymentRoutes);
app.use('/api/v1/users', userRoutes);
app.use('/api/v1/currency', currencyRoutes);
app.use('/api/v1/harvests', harvestRoutes);
app.use('/api/v1/fintech', fintechRoutes);
app.use('/api/v1/admin', adminRoutes);

// Backward compatibility - redirect /api/* to /api/v1/*
app.use('/api/auth', authRoutes);
app.use('/api/products', productRoutes);
app.use('/api/orders', orderRoutes);
app.use('/api/payments', paymentRoutes);
app.use('/api/users', userRoutes);
app.use('/api/currency', currencyRoutes);
app.use('/api/harvests', harvestRoutes);
app.use('/api/fintech', fintechRoutes);
app.use('/api/admin', adminRoutes);

// ========================================
// ERROR HANDLING
// ========================================

// 404 handler
app.use((req: Request, res: Response) => {
  res.status(404).json({
    success: false,
    message: 'Route not found',
    availableVersions: ['v1'],
  });
});

// Global error handler
app.use(errorHandler);

// ========================================
// GRACEFUL SHUTDOWN
// ========================================

const gracefulShutdown = async (signal: string) => {
  logger.info(`${signal} signal received: starting graceful shutdown`);

  // Stop accepting new connections
  server.close(async () => {
    logger.info('HTTP server closed');

    try {
      // Close database connections
      logger.info('Closing database connections...');
      const prisma = (await import('./lib/prisma')).default;
      await prisma.$disconnect();

      // Close cache connections
      if (cacheService.isConnected()) {
        logger.info('Closing cache connections...');
        await cacheService.disconnect();
      }

      logger.info('Graceful shutdown completed');
      process.exit(0);
    } catch (error) {
      logger.error('Error during graceful shutdown:', error);
      process.exit(1);
    }
  });

  // Force shutdown after 30 seconds
  setTimeout(() => {
    logger.error('Forced shutdown after timeout', { signal, timeoutMs: 30000 });
    process.exit(1);
  }, 30000);
};

process.on('SIGTERM', () => gracefulShutdown('SIGTERM'));
process.on('SIGINT', () => gracefulShutdown('SIGINT'));

// ========================================
// UNHANDLED REJECTIONS & EXCEPTIONS
// ========================================

process.on('unhandledRejection', (reason: unknown, promise: Promise<unknown>) => {
  logger.error('Unhandled Rejection at:', promise, 'reason:', reason);
});

process.on('uncaughtException', (error: Error) => {
  logger.error('Uncaught Exception:', error);
  gracefulShutdown('UNCAUGHT_EXCEPTION');
});

// ========================================
// START SERVER
// ========================================

const server = app.listen(PORT, () => {
  logger.info('=================================');
  logger.info('FarmConnect Server Started');
  logger.info('=================================');
  logger.info(`Port: ${PORT}`);
  logger.info(`Environment: ${process.env.NODE_ENV || 'development'}`);
  logger.info(`API: http://localhost:${PORT}/api/v1`);
  logger.info(`Health: http://localhost:${PORT}/health`);
  logger.info(`Metrics: http://localhost:${PORT}/metrics`);
  logger.info(`Cache: ${cacheService.isConnected() ? 'Connected' : 'Disabled'}`);
  logger.info('=================================');
});

server.on('error', (error: NodeJS.ErrnoException) => {
  if (error.code === 'EADDRINUSE') {
    logger.error(`Port ${PORT} is already in use. Please free the port or use a different one.`);
  } else if (error.code === 'EACCES') {
    logger.error(`Port ${PORT} requires elevated privileges.`);
  } else {
    logger.error('Server error:', error);
  }
  process.exit(1);
});

export default app;

