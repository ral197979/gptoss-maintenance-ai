/**
 * Test environment bootstrap.
 * Loaded via Jest setupFiles before any test module imports.
 * Keeps secrets out of source and prevents accidental real-DB hits.
 */
process.env.NODE_ENV       = 'test';
process.env.JWT_SECRET     = 'test-secret-do-not-use-in-production-32chars';
process.env.JWT_EXPIRES_IN = '15m';
process.env.JWT_REFRESH_EXPIRES_IN = '1d';
process.env.PORT           = '0'; // OS-assigned port for integration tests
process.env.DB_HOST        = 'localhost';
process.env.DB_PORT        = '5432';
process.env.DB_NAME        = 'facilityhub_test';
process.env.DB_USER        = 'facilityhub';
process.env.DB_PASSWORD    = 'test';
process.env.LOG_LEVEL      = 'silent'; // suppress log output during tests
