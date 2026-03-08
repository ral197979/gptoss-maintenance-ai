/**
 * requireOrg — Tenant Isolation Middleware
 *
 * MUST run after authenticate(). Reads req.user.organization_id (fetched
 * from DB during authenticate) and attaches it to req.orgId.
 *
 * All route handlers MUST use req.orgId in every query WHERE clause.
 * This is the primary data isolation mechanism for multi-tenancy.
 *
 * Usage in routes:
 *   router.get('/', [authenticate, requireOrg], async (req, res) => {
 *     const { rows } = await query(
 *       'SELECT * FROM assets WHERE organization_id = $1',
 *       [req.orgId]
 *     );
 *   });
 *
 * Superadmin bypass:
 *   For the superadmin console (cross-org queries), use the separate
 *   superadminRouter which does NOT apply requireOrg.
 */

const { query } = require('../config/db');
const logger = require('../config/logger');

/**
 * Attach organization_id to req.orgId.
 * Blocks the request if the user's organization is inactive or suspended.
 */
const requireOrg = async (req, res, next) => {
  try {
    // When used in the global middleware chain (server.js), requireOrg runs
    // BEFORE route-level authentication. If req.user is not set yet, skip —
    // the route's own auth middleware will handle 401 enforcement.
    // When used after authenticate in a route chain (e.g. billing.js),
    // req.user is always set so this branch is never hit.
    if (!req.user) return next();
    const orgId = req.user?.organization_id;

    if (!orgId) {
      logger.warn('requireOrg: user has no organization_id', {
        userId: req.user?.id,
        path: req.path,
      });
      return res.status(403).json({
        error: 'No organization assigned',
        code:  'NO_ORGANIZATION',
        detail: 'Your account is not associated with an organization. Contact your administrator.',
      });
    }

    // Validate org is active + check seat/plan limits (cached via short-lived query)
    const { rows } = await query(
      `SELECT id, name, plan, seat_limit, is_active, trial_ends_at
       FROM organizations WHERE id = $1`,
      [orgId]
    );

    if (!rows.length || !rows[0].is_active) {
      return res.status(403).json({
        error: 'Organization inactive',
        code:  'ORG_INACTIVE',
        detail: 'Your organization account is suspended. Contact support.',
      });
    }

    const org = rows[0];

    // Trial expiry check
    if (org.trial_ends_at && new Date(org.trial_ends_at) < new Date()) {
      // Allow read operations through; block mutations
      const isMutation = ['POST', 'PUT', 'PATCH', 'DELETE'].includes(req.method);
      if (isMutation) {
        return res.status(402).json({
          error: 'Trial expired',
          code:  'TRIAL_EXPIRED',
          detail: 'Your trial has ended. Upgrade your plan to continue.',
        });
      }
    }

    req.orgId = orgId;
    req.org   = org;
    next();
  } catch (err) {
    next(err);
  }
};

/**
 * Middleware factory: enforce seat limit at user-invite / user-create time.
 * Call as: requireSeatAvailable (applied to POST /api/users only)
 */
const requireSeatAvailable = async (req, res, next) => {
  try {
    const { rows } = await query(
      `SELECT
         o.seat_limit,
         COUNT(u.id) FILTER (WHERE u.is_active) AS current_seats
       FROM organizations o
       LEFT JOIN users u ON u.organization_id = o.id
       WHERE o.id = $1
       GROUP BY o.seat_limit`,
      [req.orgId]
    );

    if (!rows.length) return next(); // org not found — let requireOrg handle
    const { seat_limit, current_seats } = rows[0];

    if (parseInt(current_seats) >= parseInt(seat_limit)) {
      return res.status(402).json({
        error:  'Seat limit reached',
        code:   'SEAT_LIMIT_REACHED',
        detail: `Your plan allows ${seat_limit} active users. Upgrade to add more.`,
        current: parseInt(current_seats),
        limit:   parseInt(seat_limit),
      });
    }
    next();
  } catch (err) {
    next(err);
  }
};

module.exports = { requireOrg, requireSeatAvailable };
