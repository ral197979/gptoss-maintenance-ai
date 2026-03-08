// OBS: OpenTelemetry MUST be initialised before any other require()
// so it can patch http, pg, express at load time.
const { initTracing } = require('./config/tracing');
initTracing();

require('dotenv').config();
const express    = require('express');
const helmet     = require('helmet');
const cors       = require('cors');
const morgan     = require('morgan');
const rateLimit  = require('express-rate-limit');
const cookieParser = require('cookie-parser'); // SEC-01: HttpOnly cookie support

// OBS-01 FIX: read version from package.json — no more hardcoded strings
const { version: APP_VERSION } = require('../package.json');

const logger = require('./config/logger');
const { pool } = require('./config/db');
const { requireMfaForAdmins } = require('./middleware/auth');
const { requireOrg } = require('./middleware/tenancy');
const { errorHandler, notFound } = require('./middleware/errorHandler');

// Routes
const authRouter  = require('./routes/auth');
const apiKeysRouter = require('./routes/apikeys');
const importRouter   = require('./routes/import');
const reportsRouter  = require('./routes/reports');
const mfaRouter      = require('./routes/mfa');
const searchRouter   = require('./routes/search');
const assetsRouter = require('./routes/assets');
const workordersRouter = require('./routes/workorders');
const pmSchedulesRouter = require('./routes/pmschedules');
const procurementRouter = require('./routes/procurement');
const {
  inventoryRouter, vendorsRouter, srRouter,
  complianceRouter, keysRouter, auditRouter,
  buildingsRouter, dashboardRouter, usersRouter,
} = require('./routes/combined');
const calendarRouter = require('./routes/calendar');
const { iotRouter, warrantiesRouter, leasesRouter, capitalRouter, analyticsRouter, notifRouter } = require('./routes/extended');
const adminRouter    = require('./routes/admin');
const prefsRouter    = require('./routes/preferences');
const billingRouter  = require('./routes/billing');

// ── serviceX Feature Port (v2.40.0) ───────────────────────────
const safetyRouter       = require('./routes/safety');
const trainingRouter     = require('./routes/training');
const timeLaborRouter    = require('./routes/timelabor');
const changeOrdersRouter = require('./routes/changeorders');
const fieldReportsRouter = require('./routes/fieldreports');
const { plRouter: punchListRouter, qRouter: quotesRouter, intRouter: integrationsRouter, portalRouter, progressRouter } = require('./routes/sx_combined');
const vendorVisitsRouter = require('./routes/vendorvisits');
const sowRfqRouter       = require('./routes/sowrfq');

const app = express();
const PORT = parseInt(process.env.PORT || '4000');
// CRIT-02 FIX: IS_PROD was referenced but never defined. Without this,
// the /metrics endpoint security guard in production was bypassed.
const IS_PROD = process.env.NODE_ENV === 'production';

// ── Security ──────────────────────────────────────────────────
// CRIT-03 FIX: Fatal startup guard — refuse to start without a real JWT secret.
// This eliminates the hardcoded 'dev_secret_change_in_production' fallback
// that previously allowed token forgery when the env var was missing.
if (!process.env.JWT_SECRET) {
  if (IS_PROD) {
    logger.error('FATAL: JWT_SECRET is not set. Cannot start in production without it. Generate one with: node -e "console.log(require(\'crypto\').randomBytes(64).toString(\'hex\'))"');
    // eslint-disable-next-line no-process-exit
    process.exit(1);
  }
  logger.warn('JWT_SECRET not set — using insecure dev placeholder. Set this env var in production.');
  process.env.JWT_SECRET = require('crypto').randomBytes(64).toString('hex');
}
// HIGH-03 FIX: Fatal startup guard for DB_PASSWORD in production.
if (IS_PROD && (!process.env.DB_PASSWORD || process.env.DB_PASSWORD === 'change_this_in_production')) {
  logger.error('FATAL: DB_PASSWORD is not set or still has the default value. Cannot start in production.');
  // eslint-disable-next-line no-process-exit
  process.exit(1);
}

app.use(helmet());
// LOW-SEC FIX: Only trust proxy when TRUST_PROXY is set (indicates deployment behind reverse proxy).
// Without a proxy, trusting X-Forwarded-For allows IP spoofing in rate limiters and audit logs.
if (process.env.TRUST_PROXY) {
  app.set('trust proxy', parseInt(process.env.TRUST_PROXY) || 1);
}

// ── CORS ──────────────────────────────────────────────────────
app.use(cors({
  origin: process.env.CORS_ORIGIN || 'http://localhost:5173',
  credentials: true,
  methods: ['GET','POST','PATCH','PUT','DELETE','OPTIONS'],
  allowedHeaders: ['Content-Type','Authorization','X-API-Key'],
}));

// ── Rate Limiting ─────────────────────────────────────────────
// ── Rate Limiter store ────────────────────────────────────
// Uses Redis store when REDIS_URL is set (required for multi-instance deployments).
// Falls back to in-memory store for single-instance / dev environments.
let rateLimitStore;
if (process.env.REDIS_URL) {
  try {
    const { createClient } = require('redis');
    const { RedisStore } = require('rate-limit-redis');
    const redisClient = createClient({ url: process.env.REDIS_URL });
    redisClient.connect().catch(err => logger.warn('Redis connect failed, using in-memory rate limiter', { err: err.message }));
    rateLimitStore = new RedisStore({ sendCommand: (...args) => redisClient.sendCommand(args) });
    logger.info('Rate limiter using Redis store');
  } catch {
    logger.warn('rate-limit-redis not installed; using in-memory store. Run: npm install rate-limit-redis redis');
  }
} else {
  logger.info('REDIS_URL not set — rate limiter using in-memory store (not suitable for multi-instance)');
}

// ── Rate Limiters ─────────────────────────────────────────────
// In test env, use a pass-through middleware to avoid rate-limit interference.
const IS_TEST = process.env.NODE_ENV === 'test';
const noopLimiter = (_req, _res, next) => next();

// Auth limiter: governs /api/auth/login and /api/auth/refresh
// Production: 10 attempts / 15 min. Demo/staging: 60 / 15 min via env override.
// Env: RATE_LIMIT_AUTH_MAX (default 10), RATE_LIMIT_AUTH_WINDOW_MIN (default 15)
const AUTH_MAX    = parseInt(process.env.RATE_LIMIT_AUTH_MAX    || '10');
const AUTH_WINDOW = parseInt(process.env.RATE_LIMIT_AUTH_WINDOW_MIN || '15');
const authLimiter = IS_TEST ? noopLimiter : rateLimit({
  windowMs: AUTH_WINDOW * 60 * 1000,
  max:      AUTH_MAX,
  message:  { error: `Too many login attempts. Try again in ${AUTH_WINDOW} minutes.` },
  standardHeaders: true,
  legacyHeaders:   false,
  ...(rateLimitStore && { store: rateLimitStore }),
});

// Password reset limiter: tighter than auth — 5 reqs / 60 min per IP
const pwResetLimiter = IS_TEST ? noopLimiter : rateLimit({
  windowMs: 60 * 60 * 1000,
  max:      5,
  message:  { error: 'Too many password reset requests. Try again in an hour.' },
  standardHeaders: true,
  legacyHeaders:   false,
  ...(rateLimitStore && { store: rateLimitStore }),
});

// General API limiter: 300 req/min
const apiLimiter = IS_TEST ? noopLimiter : rateLimit({
  windowMs: 60 * 1000,
  max:      300,
  message:  { error: 'Rate limit exceeded. Slow down.' },
  standardHeaders: true,
  legacyHeaders:   false,
  ...(rateLimitStore && { store: rateLimitStore }),
});

// MEDIUM-SEC FIX: AI generation rate limiter — 10 req / 15 min per user.
// Prevents authenticated users from rapidly consuming Anthropic API quota.
const aiLimiter = IS_TEST ? noopLimiter : rateLimit({
  windowMs: 15 * 60 * 1000,
  max:      10,
  message:  { error: 'Too many AI generation requests. Try again in 15 minutes.' },
  keyGenerator: (req) => req.user?.id || req.ip,
  standardHeaders: true,
  legacyHeaders:   false,
  ...(rateLimitStore && { store: rateLimitStore }),
});

if (!IS_TEST) logger.info(`Rate limits — auth: ${AUTH_MAX}/${AUTH_WINDOW}min, api: 300/min, pwreset: 5/60min, ai: 10/15min`);

// ── Parsing ───────────────────────────────────────────────────
app.use(cookieParser()); // SEC-01: required to read HttpOnly refresh token cookie

// BILLING-FIX: Stripe webhook requires the raw, un-parsed request body to
// verify the signature. global express.json() would consume and discard the
// stream before billing.js sees it. We capture the raw buffer on the webhook
// route FIRST, then apply json() to every other route.
app.use((req, res, next) => {
  if (req.originalUrl === '/api/billing/webhook') {
    const chunks = [];
    req.on('data', c => chunks.push(c));
    req.on('end', () => { req.rawBody = Buffer.concat(chunks); next(); });
    req.on('error', next);
  } else {
    express.json({ limit: '10mb' })(req, res, next);
  }
});
app.use((req, res, next) => {
  if (req.rawBody) return next(); // webhook route: already consumed
  express.urlencoded({ extended: true })(req, res, next);
});

// ── LOW-SEC FIX: Validate UUID path segments ─────────────────
// All entity IDs are UUID v4. Reject malformed UUIDs early to prevent
// unnecessary DB roundtrips and PostgreSQL type-cast errors.
const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
app.use('/api', (req, res, next) => {
  for (const seg of req.path.split('/')) {
    if (seg.length === 36 && seg.includes('-') && !UUID_RE.test(seg)) {
      return res.status(400).json({ error: 'Invalid ID format' });
    }
  }
  next();
});

// ── Logging ───────────────────────────────────────────────────
app.use(morgan('combined', {
  stream: { write: (msg) => logger.info(msg.trim()) },
  skip: (req) => req.url === '/health',
}));


// ── Request Metrics ───────────────────────────────────────
const metrics = {
  requests_total:          0,
  requests_success:        0,
  requests_error_4xx:      0,
  requests_error_5xx:      0,
  active_requests:         0,
  process_start_time_ms:   Date.now(),
};

app.use((req, res, next) => {
  if (req.url === '/metrics' || req.url === '/health') return next();
  metrics.requests_total++;
  metrics.active_requests++;
  res.on('finish', () => {
    metrics.active_requests = Math.max(0, metrics.active_requests - 1);
    if (res.statusCode < 400)       metrics.requests_success++;
    else if (res.statusCode < 500)  metrics.requests_error_4xx++;
    else                            metrics.requests_error_5xx++;
  });
  next();
});

// ── Health Check ─────────────────────────────────────────────
app.get('/health', async (req, res) => {
  try {
    await pool.query('SELECT 1');
    res.json({ status: 'ok', db: 'connected', version: APP_VERSION, ts: new Date().toISOString() });
  } catch {
    res.status(503).json({ status: 'error', db: 'disconnected' });
  }
});


// ── Metrics (Prometheus text format) ────────────────────
// Protected: requires METRICS_TOKEN env var as Bearer token.
// In production, set METRICS_TOKEN to a secret and configure
// your Prometheus scraper to send: Authorization: Bearer <token>
app.get('/metrics', (req, res) => {
  const metricsToken = process.env.METRICS_TOKEN;
  // SEC-05 FIX: in production, METRICS_TOKEN is required — no open access.
  if (!metricsToken) {
    if (IS_PROD) {
      return res.status(401).json({ error: 'METRICS_TOKEN not configured. Set this env var in production.' });
    }
    // Dev/staging: warn and allow
    logger.warn('/metrics accessed without METRICS_TOKEN configured');
  } else {
    const auth = req.headers.authorization;
    if (!auth || auth !== `Bearer ${metricsToken}`) {
      return res.status(401).json({ error: 'Unauthorized' });
    }
  }
  const uptimeMs = Date.now() - metrics.process_start_time_ms;
  const memMB = (process.memoryUsage().rss / 1024 / 1024).toFixed(1);

  // Pull live job metrics
  const { jobMetrics } = require('./config/jobs');
  const jobFailureLines = [
    '# HELP facilityhub_job_failures_total Cumulative background job failures by job name',
    '# TYPE facilityhub_job_failures_total counter',
    ...Object.entries(jobMetrics.failures || {}).map(
      ([name, count]) => `facilityhub_job_failures_total{job_name="${name}"} ${count}`
    ),
  ];
  const jobLastSuccessLines = [
    '# HELP facilityhub_job_last_success_timestamp Unix timestamp of last successful job run',
    '# TYPE facilityhub_job_last_success_timestamp gauge',
    ...Object.entries(jobMetrics.lastSuccess || {}).map(
      ([name, ts]) => `facilityhub_job_last_success_timestamp{job_name="${name}"} ${ts}`
    ),
  ];

  const lines = [
    '# HELP facilityhub_requests_total Total HTTP requests processed',
    '# TYPE facilityhub_requests_total counter',
    `facilityhub_requests_total ${metrics.requests_total}`,
    '# HELP facilityhub_requests_success Successful (2xx/3xx) HTTP requests',
    '# TYPE facilityhub_requests_success counter',
    `facilityhub_requests_success ${metrics.requests_success}`,
    '# HELP facilityhub_requests_4xx Client error HTTP requests',
    '# TYPE facilityhub_requests_4xx counter',
    `facilityhub_requests_4xx ${metrics.requests_error_4xx}`,
    '# HELP facilityhub_requests_5xx Server error HTTP requests',
    '# TYPE facilityhub_requests_5xx counter',
    `facilityhub_requests_5xx ${metrics.requests_error_5xx}`,
    '# HELP facilityhub_active_requests Currently in-flight requests',
    '# TYPE facilityhub_active_requests gauge',
    `facilityhub_active_requests ${metrics.active_requests}`,
    '# HELP facilityhub_uptime_ms Process uptime in milliseconds',
    '# TYPE facilityhub_uptime_ms gauge',
    `facilityhub_uptime_ms ${uptimeMs}`,
    '# HELP facilityhub_memory_rss_mb Resident set size in MB',
    '# TYPE facilityhub_memory_rss_mb gauge',
    `facilityhub_memory_rss_mb ${memMB}`,
    '# HELP facilityhub_version Build version info',
    '# TYPE facilityhub_version gauge',
    `facilityhub_version{version="${APP_VERSION}"} 1`,
    ...jobFailureLines,
    ...jobLastSuccessLines,
  ];
  res.set('Content-Type', 'text/plain; version=0.0.4; charset=utf-8');
  res.send(lines.join('\n') + '\n');
});


// ── Frontend Error Logging ────────────────────────────────
// Receives error reports from the React ErrorBoundary / unhandledrejection handler.
// Intentionally unauthenticated (fires before login) but rate-limited to prevent log flooding.
const frontendErrorLimiter = rateLimit({
  windowMs: 60 * 1000,
  max: 30,
  message: { error: 'Frontend error rate limit exceeded.' },
  standardHeaders: true,
  legacyHeaders: false,
  ...(rateLimitStore && { store: rateLimitStore }),
});
app.post('/api/frontend-errors', frontendErrorLimiter, (req, res) => {
  const { message, stack, component, url, ts, ua } = req.body || {};
  logger.error('Frontend error', { message, stack, component, url, ts, ua });
  res.status(204).end();
});

// ── API Routes ────────────────────────────────────────────────
// Auth limiter covers all of /api/auth/* including login, refresh, logout, sessions
// Password reset endpoints get an additional, tighter limiter
app.use('/api/auth/mfa',                authLimiter, mfaRouter);
app.use('/api/auth/api-keys',           apiLimiter, apiKeysRouter);
app.use('/api/auth',                    authLimiter, authRouter);
app.post('/api/auth/forgot-password',   pwResetLimiter);
app.post('/api/auth/reset-password',    pwResetLimiter);

// SEC: All /api/* routes beyond auth get the global api limiter
// + MFA enforcement for admin/facility_manager roles
// + org isolation (requireOrg attaches req.orgId)
// NOTE: import, reports, and search are intentionally mounted AFTER this
// middleware so they receive requireMfaForAdmins + requireOrg enforcement.
app.use('/api',            apiLimiter, requireMfaForAdmins, requireOrg);
app.use('/api/dashboard',  dashboardRouter);
app.use('/api/buildings',  buildingsRouter);
app.use('/api/assets',     assetsRouter);
app.use('/api/workorders', workordersRouter);
app.use('/api/inventory',  inventoryRouter);
app.use('/api/vendors',    vendorsRouter);
app.use('/api/requests',   srRouter);
app.use('/api/compliance', complianceRouter);
app.use('/api/keys',       keysRouter);
app.use('/api/audit',      auditRouter);
app.use('/api/pmschedules',  pmSchedulesRouter);
app.use('/api/procurement',  procurementRouter);
app.use('/api/warranties',   warrantiesRouter);
app.use('/api/import',       apiLimiter, importRouter);
app.use('/api/reports',      apiLimiter, reportsRouter);
app.use('/api/search',       apiLimiter, searchRouter);
app.use('/api/iot',          iotRouter);
app.use('/api/leases',       leasesRouter);
app.use('/api/capital',      capitalRouter);
app.use('/api/analytics',    analyticsRouter);
app.use('/api/notifications', notifRouter);
app.use('/api/users',         usersRouter);
app.use('/api/calendar',      calendarRouter);
app.use('/api/admin',         adminRouter);
app.use('/api/preferences',   prefsRouter);
app.use('/api/billing',       billingRouter);

// ── serviceX Feature Port (v2.40.0) ───────────────────────────
app.use('/api/safety',        safetyRouter);
app.use('/api/training',      trainingRouter);
app.use('/api/timelabor',     timeLaborRouter);
app.use('/api/changeorders',  changeOrdersRouter);
app.use('/api/fieldreports',  fieldReportsRouter);
app.use('/api/punchlist',     punchListRouter);
app.use('/api/quotes',        quotesRouter);
app.use('/api/integrations',  integrationsRouter);
app.use('/api/portal',        portalRouter);
app.use('/api/progress',      progressRouter);
// MEDIUM-SEC FIX: AI rate limiter must be applied BEFORE route handlers
app.use('/api/vendorvisits/ai', aiLimiter);
app.use('/api/sowrfq/ai',       aiLimiter);
app.use('/api/vendorvisits',  vendorVisitsRouter);
app.use('/api/sowrfq',        sowRfqRouter);

// ── 404 & Error Handlers ──────────────────────────────────────
app.use(notFound);
app.use(errorHandler);

// ── Start ─────────────────────────────────────────────────────
const { startJobs, stopJobs } = require('./config/jobs');

const server = app.listen(PORT, '0.0.0.0', async () => {
  logger.info(`FacilityHub Pro API running on port ${PORT}`);
  logger.info(`Environment: ${process.env.NODE_ENV || 'development'}`);
  // Start background job queue
  try {
    await startJobs();
  } catch (err) {
    logger.error('Failed to start job queue', { err: err.message });
  }
});

// Graceful shutdown
const shutdown = async (signal) => {
  logger.info(`Received ${signal}. Shutting down gracefully...`);
  server.close(async () => {
    await stopJobs();
    await pool.end();
    logger.info('Database pool closed. Goodbye.');
    // eslint-disable-next-line no-process-exit
    process.exit(0);
  });
  // eslint-disable-next-line no-process-exit
  setTimeout(() => { logger.error('Force shutdown after 10s'); process.exit(1); }, 10000);
};

process.on('SIGTERM', () => shutdown('SIGTERM'));
process.on('SIGINT',  () => shutdown('SIGINT'));
process.on('unhandledRejection', (reason) => logger.error('Unhandled rejection', { reason }));

module.exports = app;
