/**
 * API Key Management  —  /api/auth/api-keys
 *
 * Keys are 32-byte random values formatted as:  fhp_<64-hex-chars>
 * Only the SHA-256 hash is stored; the raw key is returned once at creation.
 * Users can only access their own keys; admins see all.
 */
const router  = require('express').Router();
const crypto  = require('crypto');
const { body, validationResult } = require('express-validator');
const { query } = require('../config/db');
const { authenticate } = require('../middleware/auth');
const { writeAuditLog } = require('../middleware/errorHandler');
const logger  = require('../config/logger');

const VALID_SCOPES = ['read', 'write', 'admin'];

const hashKey  = (rawKey) => crypto.createHash('sha256').update(rawKey).digest('hex');
const genKey   = () => `fhp_${crypto.randomBytes(32).toString('hex')}`;

// ── GET /api/auth/api-keys ────────────────────────────────────
// List own API keys (admins can see other users' keys within same org)
router.get('/', authenticate, async (req, res, next) => {
  try {
    const isAdmin = ['admin', 'facility_manager'].includes(req.user.role);
    const targetUserId = (isAdmin && req.query.user_id) ? req.query.user_id : req.user.id;
    const orgId = req.user.organization_id;

    const { rows } = await query(
      `SELECT k.id, k.name, k.key_prefix, k.scopes, k.last_used_at,
              k.expires_at, k.revoked_at, k.created_at,
              u.name AS owner_name, u.email AS owner_email
       FROM api_keys k
       JOIN users u ON k.user_id = u.id
       WHERE k.user_id = $1
         AND u.organization_id = $2
       ORDER BY k.created_at DESC`,
      [targetUserId, orgId]
    );

    res.json({ data: rows, total: rows.length });
  } catch (err) { next(err); }
});

// ── POST /api/auth/api-keys ───────────────────────────────────
// Create a new API key — raw key returned once and never stored
router.post('/', authenticate,
  [
    body('name').notEmpty().trim().isLength({ max: 100 })
      .withMessage('Key name is required (max 100 chars)'),
    body('scopes').isArray({ min: 1 })
      .withMessage('At least one scope is required'),
    body('scopes.*').isIn(VALID_SCOPES)
      .withMessage(`Each scope must be one of: ${VALID_SCOPES.join(', ')}`),
    body('expires_at').optional().isISO8601()
      .withMessage('expires_at must be a valid ISO date'),
  ],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });

      const { name, scopes, expires_at } = req.body;
      const userId = req.user.id;

      // Rate limit: max 10 active keys per user
      const { rows: existing } = await query(
        `SELECT COUNT(*) FROM api_keys WHERE user_id = $1 AND revoked_at IS NULL`,
        [userId]
      );
      if (parseInt(existing[0].count) >= 10) {
        return res.status(429).json({ error: 'Maximum 10 active API keys per user. Revoke an existing key first.' });
      }

      const rawKey   = genKey();
      const keyHash  = hashKey(rawKey);
      const keyPrefix = rawKey.slice(0, 12); // fhp_<8 chars>

      const { rows } = await query(
        `INSERT INTO api_keys (user_id, name, key_hash, key_prefix, scopes, expires_at)
         VALUES ($1, $2, $3, $4, $5, $6)
         RETURNING id, name, key_prefix, scopes, expires_at, created_at`,
        [userId, name, keyHash, keyPrefix, scopes, expires_at || null]
      );

      await writeAuditLog({
        userId, userName: req.user.name, userRole: req.user.role,
        action: 'create', module: 'api_keys', entityId: rows[0].id,
        ipAddress: req.ip, details: `Created API key "${name}"`,
      });

      logger.info('API key created', { userId, keyId: rows[0].id, name });

      // Raw key returned exactly once — not stored, not recoverable
      res.status(201).json({
        ...rows[0],
        key: rawKey,
        warning: 'Store this key securely — it will not be shown again.',
      });
    } catch (err) { next(err); }
  }
);

// ── DELETE /api/auth/api-keys/:id ─────────────────────────────
// Revoke (soft-delete) an API key — users can revoke own; admins can revoke within same org
router.delete('/:id', authenticate, async (req, res, next) => {
  try {
    const isAdmin = ['admin', 'facility_manager'].includes(req.user.role);
    const orgId = req.user.organization_id;

    let rows;
    if (isAdmin) {
      // Admin: can revoke any key within their own organization
      ({ rows } = await query(
        `UPDATE api_keys SET revoked_at = NOW()
         FROM users u
         WHERE api_keys.id = $1 AND api_keys.revoked_at IS NULL
           AND api_keys.user_id = u.id AND u.organization_id = $2
         RETURNING api_keys.id, api_keys.name, api_keys.key_prefix`,
        [req.params.id, orgId]
      ));
    } else {
      // Non-admin: can only revoke own keys
      ({ rows } = await query(
        `UPDATE api_keys SET revoked_at = NOW()
         WHERE id = $1 AND user_id = $2 AND revoked_at IS NULL
         RETURNING id, name, key_prefix`,
        [req.params.id, req.user.id]
      ));
    }

    if (!rows.length) {
      return res.status(404).json({ error: 'API key not found or already revoked' });
    }

    await writeAuditLog({
      userId: req.user.id, userName: req.user.name, userRole: req.user.role,
      action: 'delete', module: 'api_keys', entityId: rows[0].id,
      ipAddress: req.ip, details: `Revoked API key "${rows[0].name}"`,
    });

    logger.info('API key revoked', { keyId: rows[0].id, revokedBy: req.user.id });
    res.json({ message: `API key "${rows[0].name}" revoked`, id: rows[0].id });
  } catch (err) { next(err); }
});

// ── PATCH /api/auth/api-keys/:id ──────────────────────────────
// Update key name only (cannot change scopes/expiry of issued keys)
router.patch('/:id', authenticate,
  [body('name').notEmpty().trim().isLength({ max: 100 })],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });

      const { rows } = await query(
        `UPDATE api_keys SET name = $1
         WHERE id = $2 AND user_id = $3 AND revoked_at IS NULL
         RETURNING id, name, key_prefix, scopes, expires_at, created_at`,
        [req.body.name, req.params.id, req.user.id]
      );

      if (!rows.length) return res.status(404).json({ error: 'API key not found' });
      res.json(rows[0]);
    } catch (err) { next(err); }
  }
);

module.exports = router;
