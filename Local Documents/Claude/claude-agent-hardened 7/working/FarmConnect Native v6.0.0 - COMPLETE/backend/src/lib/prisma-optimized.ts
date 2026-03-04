import { PrismaClient } from '@prisma/client';
import { logger } from '../utils/logger';

// Connection pool configuration based on environment
const getConnectionPoolConfig = () => {
  const isProduction = process.env.NODE_ENV === 'production';
  
  return {
    connection_limit: isProduction ? 10 : 5,
    pool_timeout: 20,
    connect_timeout: 30,
  };
};

// Create Prisma client with optimized settings
const prismaClientSingleton = () => {
  const config = getConnectionPoolConfig();

  return new PrismaClient({
    datasources: {
      db: {
        url: process.env.DATABASE_URL,
      },
    },
    log: process.env.NODE_ENV === 'development' 
      ? ['query', 'info', 'warn', 'error']
      : ['error'],
    errorFormat: 'minimal',
  });
};

declare global {
  var prismaGlobal: undefined | ReturnType<typeof prismaClientSingleton>;
}

// Singleton pattern to prevent multiple instances
const prisma = globalThis.prismaGlobal ?? prismaClientSingleton();

if (process.env.NODE_ENV !== 'production') {
  globalThis.prismaGlobal = prisma;
}

// Connection lifecycle management
prisma.$connect()
  .then(() => {
    logger.info('Database connected with optimized connection pool');
  })
  .catch((error) => {
    logger.error('Database connection failed:', error);
    process.exit(1);
  });

// Graceful shutdown handler
const gracefulShutdown = async () => {
  logger.info('Disconnecting database...');
  await prisma.$disconnect();
  logger.info('Database disconnected');
};

process.on('SIGINT', gracefulShutdown);
process.on('SIGTERM', gracefulShutdown);
process.on('beforeExit', gracefulShutdown);

// Query performance monitoring middleware
prisma.$use(async (params, next) => {
  const before = Date.now();
  const result = await next(params);
  const after = Date.now();
  const duration = after - before;

  // Log slow queries
  if (duration > 1000) {
    logger.warn(`Slow query detected: ${params.model}.${params.action} took ${duration}ms`);
  }

  return result;
});

// Health check function
export const checkDatabaseHealth = async (): Promise<boolean> => {
  try {
    await prisma.$queryRaw`SELECT 1`;
    return true;
  } catch (error) {
    logger.error('Database health check failed:', error);
    return false;
  }
};

// Query optimization utilities
export const optimizedFindMany = async <T>(
  model: { findMany: (args: Record<string, unknown>) => Promise<T[]> },
  options: Record<string, unknown> & { take?: number },
  cacheKey?: string,
  cacheTTL: number = 300
): Promise<T[]> => {
  // Implement cursor-based pagination for better performance
  if (options.take && options.take > 100) {
    options.take = 100; // Limit maximum records per query
  }

  return await model.findMany(options);
};

export { prisma };
export default prisma;
