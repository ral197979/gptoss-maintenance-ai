/**
 * API Key Authentication Middleware
 *
 * SEC-04 FIX: API keys (fhp_*) are now a valid authentication mechanism.
 * Any route protected by `authenticateApiKey` will accept either:
 *   1. A standard JWT Bearer token  (existing behaviour via `authenticate`)
 *   2. An API key via header:  X-API-Key: fhp_<64hex>
 *      or query param:         ?api_key=fhp_<64hex>  (less preferred)
 *
 * Scope enforcement:
 *   - Read-only routes (GET) require the 'read' scope.
 *   - Mutating routes (POST/PATCH/PUT/DELETE) require 'write' or 'admin'.
 *   - Admin-only routes require 'admin'.
 *
 * Usage:
 *   const { authenticateApiKey, requireApiScope } = require('../middleware/apiKeyAuth');
 *
 *   router.get('/data', authenticateApiKey, requireApiScope('read'), handler);
 *   router.post('/data', authenticateApiKey, requireApiScope('write'), handler);
 *
 * The middleware sets req.user (same shape as JWT authenticate) and req.apiKey.
 */
const crypto = require('crypto');
const { query } = require('../config/db');
const logger  = require('../config/logger');

const hashKey = (rawKey) => crypto.createHash('sha256').update(rawKey).digest('hex');

/**
 * Dual-mode auth: accepts JWT Bearer token OR API key.
 * Falls through to the JWT `authenticate` middleware if no API key is present.
 */
const authenticateApiKey = async (req, res, next) => {
  // Detect API key — header takes precedence over query param
  const rawKey =
    req.headers['x-api-key'] ||
    (typeof req.query.api_key === 'string' ? req.query.api_key : null);

  // No API key present — delegate to JWT authenticate
  if (!rawKey) {
    const { authenticate } = require('./auth');
    return authenticate(req, res, next);
  }

  // Validate format: must start with fhp_ and be 68 chars total
  if (!/^fhp_[0-9a-f]{64}$/.test(rawKey)) {
    return res.status(401).json({ error: 'Invalid API key format' });
  }

  try {
    const keyHash = hashKey(rawKey);
    const { rows } = await query(
      `SELECT k.id, k.scopes, k.revoked_at, k.expires_at,
              u.id AS user_id, u.name, u.email, u.role, u.is_active,
              u.organization_id
         FROM api_keys k
         JOIN users    u ON k.user_id = u.id
        WHERE k.key_hash = $1`,
      [keyHash]
    );

    if (!rows.length) {
      return res.status(401).json({ error: 'Invalid API key' });
    }

    const key = rows[0];

    if (key.revoked_at) {
      return res.status(401).json({ error: 'API key has been revoked' });
    }
    if (key.expires_at && new Date(key.expires_at) < new Date()) {
      return res.status(401).json({ error: 'API key has expired' });
    }
    if (!key.is_active) {
      return res.status(401).json({ error: 'User account is inactive' });
    }

    // Update last_used_at asynchronously — do not block the request
    query('UPDATE api_keys SET last_used_at = NOW() WHERE id = $1', [key.id]).catch(() => {});

    // Attach user context (same shape as JWT authenticate)
    req.user = {
      id:              key.user_id,
      name:  key.name,
      email: key.email,
      role:            key.role,
      organization_id: key.organization_id,
    };
    req.apiKey = { id: key.id, scopes: key.scopes };

    logger.debug('API key authenticated', { keyId: key.id, userId: key.user_id });
    next();
  } catch (err) {
    next(err);
  }
};

/**
 * Scope enforcement middleware.
 * Must be called AFTER authenticateApiKey.
 *
 * If request was authenticated via JWT (no apiKey), scope is not checked —
 * JWT users operate with their full role-based permissions.
 *
 * @param {'read'|'write'|'admin'} requiredScope
 */
const requireApiScope = (requiredScope) => (req, res, next) => {
  // JWT auth — not an API key request; skip scope check
  if (!req.apiKey) return next();

  const scopes = req.apiKey.scopes || [];
  // 'admin' scope satisfies all requirements
  if (scopes.includes('admin')) return next();
  // 'write' satisfies 'write' and 'read'
  if (requiredScope === 'read'  && (scopes.includes('read')  || scopes.includes('write'))) return next();
  if (requiredScope === 'write' && scopes.includes('write'))  return next();
  if (requiredScope === 'admin' && scopes.includes('admin'))  return next();

  return res.status(403).json({
    error:    'Insufficient API key scope',
    required: requiredScope,
    granted:  scopes,
  });
};

module.exports = { authenticateApiKey, requireApiScope };
