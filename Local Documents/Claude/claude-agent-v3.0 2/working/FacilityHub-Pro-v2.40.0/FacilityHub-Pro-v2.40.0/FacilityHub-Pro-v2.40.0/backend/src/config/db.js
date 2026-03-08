const { Pool } = require('pg');
const logger = require('./logger');

// DB-01 FIX: Pool settings are configurable via environment variables.
// Defaults are conservative for single-instance deployments.
// Production with high load: DB_POOL_MAX=50, DB_POOL_IDLE_MS=30000
const pool = new Pool({
  host:     process.env.DB_HOST     || 'localhost',
  port:     parseInt(process.env.DB_PORT || '5432'),
  database: process.env.DB_NAME     || 'facilityhub',
  user:     process.env.DB_USER     || 'facilityhub',
  // HIGH-SEC FIX: No empty password fallback. All environments must set
  // DB_PASSWORD explicitly. Production startup guard in server.js aborts
  // if unset; dev environments must configure it via .env file.
  password: process.env.DB_PASSWORD,
  max:                     parseInt(process.env.DB_POOL_MAX     || '20'),
  idleTimeoutMillis:       parseInt(process.env.DB_POOL_IDLE_MS || '30000'),
  connectionTimeoutMillis: parseInt(process.env.DB_POOL_CONN_TIMEOUT_MS || '5000'),
  ssl: process.env.DB_SSL === 'true' ? { rejectUnauthorized: process.env.DB_SSL_REJECT_UNAUTH !== 'false' } : false,
});

pool.on('error', (err) => {
  logger.error('[DB] Unexpected pool error:', { message: err.message });
});

pool.on('connect', () => {
  logger.debug('[DB] New client connected to pool');
});

// Helper: run a query with error tagging
const query = (text, params) => pool.query(text, params);

// Helper: get a client for transactions
const getClient = () => pool.connect();

// Helper: run a transaction with automatic rollback on error
const withTransaction = async (fn) => {
  const client = await pool.connect();
  try {
    await client.query('BEGIN');
    const result = await fn(client);
    await client.query('COMMIT');
    return result;
  } catch (err) {
    await client.query('ROLLBACK');
    throw err;
  } finally {
    client.release();
  }
};

module.exports = { pool, query, getClient, withTransaction };
