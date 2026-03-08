const jwt = require('jsonwebtoken');
const { query } = require('../config/db');

// CRIT-03 FIX: No fallback. If JWT_SECRET is missing, the startup guard
// in server.js will abort before this middleware is ever reached.
const JWT_SECRET = process.env.JWT_SECRET;

// Role hierarchy — higher index = more permissions
const _ROLE_HIERARCHY = ['viewer', 'technician', 'operations_manager', 'facility_manager', 'admin'];

// Permission map per role
const ROLE_PERMISSIONS = {
  admin:               ['all'],
  facility_manager:    ['all'],
  operations_manager:  ['dashboard','assets','workorders','requests','pmschedules','scheduler',
                        'inventory','vendors','compliance','keys','warranty','procurement',
                        'leases','capitalplan','analytics','reports','settings',
                        'iot','calendar','notifications',
                        // serviceX port (v2.40.0)
                        'safety','training','timelabor','changeorders','fieldreports',
                        'punchlist','quotes','integrations','portal','progress',
                        // v2.41.0
                        'vendorvisits',
                        // v2.42.0
                        'sowrfq'],
  technician:          ['dashboard','assets','workorders','requests','pmschedules','scheduler',
                        'inventory','iot','keys','calendar','notifications',
                        // serviceX port (v2.40.0)
                        'safety','timelabor','fieldreports','punchlist','progress','training',
                        // v2.41.0
                        'vendorvisits',
                        // v2.42.0
                        'sowrfq'],
  viewer:              ['dashboard','assets','workorders','reports','analytics',
                        'calendar','notifications','progress','vendorvisits','sowrfq'],
};

/**
 * Middleware: require a valid JWT in Authorization header
 */
const authenticate = async (req, res, next) => {
  try {
    const authHeader = req.headers.authorization;
    if (!authHeader?.startsWith('Bearer ')) {
      return res.status(401).json({ error: 'No token provided' });
    }
    const token = authHeader.slice(7);
    const decoded = jwt.verify(token, JWT_SECRET);

    // HIGH-SEC FIX: Reject refresh tokens used as access tokens.
    // Refresh tokens have `type: 'refresh'` and a 7-day expiry — accepting them
    // here would defeat the 30-minute access token expiry.
    if (decoded.type === 'refresh') {
      return res.status(401).json({ error: 'Invalid token' });
    }

    // Fetch fresh user to catch deactivation mid-session.
    // FIX (v2.34.0): mfa_enabled included so requireMfaForAdmins can check
    // enrollment status. Previously missing, causing admin/FM to always
    // receive MFA_ENROLLMENT_REQUIRED (undefined → !undefined === true).
    // organization_id included for multi-tenant isolation (requireOrg middleware).
    const { rows } = await query(
      'SELECT id, name, email, role, is_active, mfa_enabled, organization_id FROM users WHERE id = $1',
      [decoded.sub]
    );
    if (!rows.length || !rows[0].is_active) {
      return res.status(401).json({ error: 'User account inactive or not found' });
    }
    req.user = rows[0];
    next();
  } catch (err) {
    if (err.name === 'TokenExpiredError') {
      return res.status(401).json({ error: 'Token expired', code: 'TOKEN_EXPIRED' });
    }
    return res.status(401).json({ error: 'Invalid token' });
  }
};

/**
 * Middleware: require a specific permission/module
 */
const requirePermission = (module) => (req, res, next) => {
  const perms = ROLE_PERMISSIONS[req.user.role] || [];
  if (perms.includes('all') || perms.includes(module)) return next();
  return res.status(403).json({ error: 'Access denied' });
};

/**
 * Middleware: require minimum role level
 */
const requireRole = (...roles) => (req, res, next) => {
  if (roles.includes(req.user.role)) return next();
  return res.status(403).json({ error: 'Insufficient privileges' });
};

/**
 * Generate access + refresh token pair
 */
const generateTokens = (user) => {
  const accessToken = jwt.sign(
    { sub: user.id, role: user.role },
    JWT_SECRET,
    { expiresIn: process.env.JWT_EXPIRES_IN || '30m' }
  );
  const refreshToken = jwt.sign(
    { sub: user.id, type: 'refresh' },
    JWT_SECRET,
    { expiresIn: process.env.JWT_REFRESH_EXPIRES_IN || '7d' }
  );
  return { accessToken, refreshToken };
};

/**
 * Middleware: require MFA to be enabled for high-privilege roles.
 *
 * If an admin or facility_manager has not enrolled in MFA, they are
 * blocked from accessing any protected endpoint until they enroll.
 *
 * This runs AFTER authenticate() in the middleware chain.
 * Apply to sensitive routes or use globally after authenticate.
 *
 * Exclusions: /api/auth/mfa/* routes are exempt (needed for enrollment).
 */
const requireMfaForAdmins = (req, res, next) => {
  const HIGH_PRIV_ROLES = ['admin', 'facility_manager'];
  if (!HIGH_PRIV_ROLES.includes(req.user?.role)) return next();
  // Allow MFA enrollment endpoints to pass through
  if (req.path.startsWith('/mfa')) return next();
  if (!req.user.mfa_enabled) {
    return res.status(403).json({
      error:  'MFA required',
      code:   'MFA_ENROLLMENT_REQUIRED',
      detail: 'Administrators must enable MFA before accessing this resource. Visit Settings → Security.',
    });
  }
  next();
};

module.exports = { authenticate, requirePermission, requireRole, generateTokens, ROLE_PERMISSIONS, requireMfaForAdmins };
