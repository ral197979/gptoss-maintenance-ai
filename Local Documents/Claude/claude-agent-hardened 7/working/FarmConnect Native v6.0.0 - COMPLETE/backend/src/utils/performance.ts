import { Request, Response, NextFunction } from 'express';
import { logger } from '../utils/logger';
import os from 'os';

interface PerformanceMark {
  name: string;
  timestamp: number;
}

interface PerformanceData {
  startTime: number;
  marks: PerformanceMark[];
}

interface InstrumentedRequest extends Request {
  requestId?: string;
  performance?: PerformanceData;
}

interface PerformanceMetrics {
  requestCount: number;
  errorCount: number;
  totalResponseTime: number;
  slowRequests: number;
  activeRequests: number;
  peakActiveRequests: number;
}

class PerformanceMonitor {
  private metrics: PerformanceMetrics = {
    requestCount: 0,
    errorCount: 0,
    totalResponseTime: 0,
    slowRequests: 0,
    activeRequests: 0,
    peakActiveRequests: 0,
  };

  private slowRequestThreshold = 1000; // ms
  private requestTimings = new Map<string, number>();

  /**
   * Middleware to track request performance
   */
  middleware() {
    return (req: Request, res: Response, next: NextFunction) => {
      const requestId = `${Date.now()}-${Math.random()}`;
      const startTime = Date.now();
      
      // Track active requests
      this.metrics.activeRequests++;
      if (this.metrics.activeRequests > this.metrics.peakActiveRequests) {
        this.metrics.peakActiveRequests = this.metrics.activeRequests;
      }

      // Store start time
      this.requestTimings.set(requestId, startTime);

      // Add request ID to request object
      (req as InstrumentedRequest).requestId = requestId;

      // Attach performance data to request
      (req as InstrumentedRequest).performance = {
        startTime,
        marks: [] as Array<{ name: string; timestamp: number }>,
      };

      // Override res.end to capture timing
      const originalEnd = res.end.bind(res);
      
      res.end = ((...args: unknown[]) => {
        const duration = Date.now() - startTime;

        // Update metrics
        this.metrics.requestCount++;
        this.metrics.totalResponseTime += duration;
        this.metrics.activeRequests--;

        if (res.statusCode >= 400) {
          this.metrics.errorCount++;
        }

        if (duration > this.slowRequestThreshold) {
          this.metrics.slowRequests++;
          logger.warn(`Slow request: ${req.method} ${req.path} took ${duration}ms`, {
            duration,
            method: req.method,
            path: req.path,
            statusCode: res.statusCode,
            requestId,
          });
        }

        // Clean up
        this.requestTimings.delete(requestId);

        // Log request completion
        logger.http(`${req.method} ${req.path}`, {
          duration: `${duration}ms`,
          statusCode: res.statusCode,
          requestId,
        });

        return originalEnd(...(args as Parameters<typeof originalEnd>));
      }) as typeof res.end;

      next();
    };
  }

  /**
   * Mark a performance checkpoint
   */
  mark(req: Request, name: string) {
    const perf = (req as InstrumentedRequest).performance;
    if (perf) {
      perf.marks.push({
        name,
        timestamp: Date.now(),
      });
    }
  }

  /**
   * Measure time between marks
   */
  measure(req: Request, startMark: string, endMark: string): number | null {
    const perf = (req as InstrumentedRequest).performance;
    if (!perf) return null;

    const start = perf.marks.find((m: PerformanceMark) => m.name === startMark);
    const end = perf.marks.find((m: PerformanceMark) => m.name === endMark);

    if (start && end) {
      return end.timestamp - start.timestamp;
    }

    return null;
  }

  /**
   * Get current metrics
   */
  getMetrics() {
    const avgResponseTime = this.metrics.requestCount > 0
      ? this.metrics.totalResponseTime / this.metrics.requestCount
      : 0;

    return {
      ...this.metrics,
      averageResponseTime: Math.round(avgResponseTime),
      errorRate: this.metrics.requestCount > 0
        ? parseFloat(((this.metrics.errorCount / this.metrics.requestCount) * 100).toFixed(2))
        : 0,
      slowRequestRate: this.metrics.requestCount > 0
        ? parseFloat(((this.metrics.slowRequests / this.metrics.requestCount) * 100).toFixed(2))
        : 0,
    };
  }

  /**
   * Get system metrics
   */
  getSystemMetrics() {
    const totalMem = os.totalmem();
    const freeMem = os.freemem();
    const usedMem = totalMem - freeMem;

    return {
      cpu: {
        count: os.cpus().length,
        model: os.cpus()[0]?.model || 'Unknown',
        loadAverage: os.loadavg(),
      },
      memory: {
        total: Math.round(totalMem / 1024 / 1024),
        used: Math.round(usedMem / 1024 / 1024),
        free: Math.round(freeMem / 1024 / 1024),
        usagePercent: ((usedMem / totalMem) * 100).toFixed(2),
      },
      process: {
        uptime: Math.round(process.uptime()),
        memoryUsage: {
          rss: Math.round(process.memoryUsage().rss / 1024 / 1024),
          heapTotal: Math.round(process.memoryUsage().heapTotal / 1024 / 1024),
          heapUsed: Math.round(process.memoryUsage().heapUsed / 1024 / 1024),
          external: Math.round(process.memoryUsage().external / 1024 / 1024),
        },
      },
      platform: {
        os: os.platform(),
        arch: os.arch(),
        version: os.release(),
        hostname: os.hostname(),
      },
    };
  }

  /**
   * Get combined health status
   */
  getHealthStatus() {
    const metrics = this.getMetrics();
    const system = this.getSystemMetrics();

    // Determine health status
    const isHealthy =
      metrics.errorRate < 5 && // Less than 5% error rate
      metrics.activeRequests < 100 && // Not too many concurrent requests
      parseFloat(system.memory.usagePercent) < 90; // Memory usage below 90%

    return {
      status: isHealthy ? 'healthy' : 'degraded',
      timestamp: new Date().toISOString(),
      checks: {
        errorRate: {
          value: `${metrics.errorRate}%`,
          healthy: metrics.errorRate < 5,
        },
        activeRequests: {
          value: metrics.activeRequests,
          healthy: metrics.activeRequests < 100,
        },
        memoryUsage: {
          value: `${system.memory.usagePercent}%`,
          healthy: parseFloat(system.memory.usagePercent) < 90,
        },
      },
      metrics,
      system,
    };
  }

  /**
   * Reset metrics (useful for testing or periodic resets)
   */
  resetMetrics() {
    this.metrics = {
      requestCount: 0,
      errorCount: 0,
      totalResponseTime: 0,
      slowRequests: 0,
      activeRequests: this.metrics.activeRequests, // Keep active requests
      peakActiveRequests: 0,
    };
  }

  /**
   * Start periodic metric logging
   */
  startPeriodicLogging(intervalMs: number = 60000) {
    setInterval(() => {
      const metrics = this.getMetrics();
      logger.info('Performance Metrics', metrics);
    }, intervalMs);
  }

  /**
   * Start periodic system monitoring
   */
  startSystemMonitoring(intervalMs: number = 300000) {
    setInterval(() => {
      const system = this.getSystemMetrics();
      
      // Log warnings for high resource usage
      if (parseFloat(system.memory.usagePercent) > 80) {
        logger.warn('High memory usage detected', {
          usagePercent: system.memory.usagePercent,
        });
      }

      if (system.cpu.loadAverage[0] > system.cpu.count) {
        logger.warn('High CPU load detected', {
          loadAverage: system.cpu.loadAverage,
          cpuCount: system.cpu.count,
        });
      }
    }, intervalMs);
  }
}

// Create singleton instance
export const performanceMonitor = new PerformanceMonitor();

// Utility function for timing async operations
export async function timeAsync<T>(
  operation: () => Promise<T>,
  name: string
): Promise<{ result: T; duration: number }> {
  const start = Date.now();
  const result = await operation();
  const duration = Date.now() - start;

  if (duration > 100) {
    logger.debug(`${name} took ${duration}ms`);
  }

  return { result, duration };
}

// Utility function for timing sync operations
export function timeSync<T>(
  operation: () => T,
  name: string
): { result: T; duration: number } {
  const start = Date.now();
  const result = operation();
  const duration = Date.now() - start;

  if (duration > 100) {
    logger.debug(`${name} took ${duration}ms`);
  }

  return { result, duration };
}

export default performanceMonitor;
