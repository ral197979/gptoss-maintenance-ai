const logger = require('../config/logger');
const { query } = require('../config/db');

/**
 * Global error handler — must be last middleware in Express chain
 */
const errorHandler = (err, req, res, _next) => {
  const status = err.status || err.statusCode || 500;

  // HIGH-SEC FIX: Never return raw err.message for any status — it can leak
  // table names, column names, SQL fragments, and internal schema details.
  // Use a safe generic message; log the real error server-side only.
  const SAFE_MESSAGES = {
    400: 'Bad request',
    401: 'Unauthorized',
    403: 'Forbidden',
    404: 'Not found',
    409: 'Conflict',
    422: 'Unprocessable entity',
    429: 'Too many requests',
  };
  const message = SAFE_MESSAGES[status] || (status < 500 ? 'Request error' : 'Internal server error');

  logger.error('Unhandled error', {
    status,
    message: err.message,
    stack: process.env.NODE_ENV !== 'production' ? err.stack : undefined,
    method: req.method,
    url: req.originalUrl,
    user: req.user?.id,
  });

  res.status(status).json({
    error: message,
    ...(process.env.NODE_ENV !== 'production' && { detail: err.message }),
  });
};

/**
 * Write an entry to the persistent audit_log table
 */
const writeAuditLog = async ({ userId, userName, userRole, action, module, entityId, details, ipAddress, organizationId }) => {
  try {
    await query(
      `INSERT INTO audit_log (user_id, user_name, user_role, action, module, entity_id, details, ip_address, organization_id)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)`,
      [userId, userName, userRole, action, module, entityId || null, details || null, ipAddress || null, organizationId || null]
    );
  } catch (err) {
    logger.warn('Failed to write audit log', { err: err.message });
  }
};

/**
 * Middleware factory: auto-audit a route
 */
const auditMiddleware = (action, module) => async (req, res, next) => {
  res.on('finish', () => {
    if (res.statusCode < 400 && req.user) {
      writeAuditLog({
        userId:    req.user.id,
        userName:  req.user.name,
        userRole:  req.user.role,
        action,
        module,
        entityId:  req.params.id || res.locals.entityId,
        details:   res.locals.auditDetails,
        ipAddress: req.ip,
        organizationId: req.orgId,
      }).catch(() => {});
    }
  });
  next();
};

/**
 * MEDIUM-SEC FIX: Sanitize PATCH/PUT request bodies.
 * Rejects non-primitive field values (objects, arrays) to prevent type confusion.
 * Trims and truncates string values.
 * Skip this middleware on routes that legitimately accept complex types.
 */
const sanitizePatchBody = (req, res, next) => {
  if (!req.body || typeof req.body !== 'object') return next();
  for (const [key, val] of Object.entries(req.body)) {
    if (val !== null && typeof val === 'object') {
      return res.status(400).json({ error: `Field '${key}' must be a primitive value` });
    }
    if (typeof val === 'string') {
      req.body[key] = val.trim().slice(0, 10000);
    }
  }
  next();
};

/**
 * Not found handler
 */
const notFound = (req, res) => {
  // HIGH-SEC FIX: Do not reflect req.originalUrl — enables path enumeration
  // and leaks query params. Log the full URL server-side for debugging.
  logger.debug('404 not found', { method: req.method, url: req.originalUrl });
  res.status(404).json({ error: 'Not found' });
};

module.exports = { errorHandler, notFound, writeAuditLog, auditMiddleware, sanitizePatchBody };
