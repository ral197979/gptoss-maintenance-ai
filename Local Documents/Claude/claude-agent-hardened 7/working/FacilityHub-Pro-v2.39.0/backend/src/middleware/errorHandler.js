const logger = require('../config/logger');
const { query } = require('../config/db');

/**
 * Global error handler — must be last middleware in Express chain
 */
const errorHandler = (err, req, res, _next) => {
  const status = err.status || err.statusCode || 500;
  const message = status < 500 ? err.message : 'Internal server error';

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
const writeAuditLog = async ({ userId, userName, userRole, action, module, entityId, details, ipAddress }) => {
  try {
    await query(
      `INSERT INTO audit_log (user_id, user_name, user_role, action, module, entity_id, details, ip_address)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8)`,
      [userId, userName, userRole, action, module, entityId || null, details || null, ipAddress || null]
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
      }).catch(() => {});
    }
  });
  next();
};

/**
 * Not found handler
 */
const notFound = (req, res) => {
  res.status(404).json({ error: `Route ${req.method} ${req.originalUrl} not found` });
};

module.exports = { errorHandler, notFound, writeAuditLog, auditMiddleware };
