/**
 * Auth Routes — /api/auth
 *
 * SEC-01 FIX: Refresh tokens are now delivered via HttpOnly; Secure; SameSite cookies
 * (name: fh_rt) scoped to /api/auth. They are no longer returned in response bodies
 * or expected in request bodies. The browser sends the cookie automatically.
 *
 * Access tokens are still returned in response bodies (kept in-memory by the client,
 * never persisted to localStorage).
 */
const router  = require('express').Router();
const bcrypt  = require('bcryptjs');
const crypto  = require('crypto');
const { body, validationResult } = require('express-validator');
const { query } = require('../config/db');
const { authenticate, generateTokens } = require('../middleware/auth');
const { writeAuditLog } = require('../middleware/errorHandler');
const { REFRESH_COOKIE, refreshCookieOptions, clearCookieOptions, SESSION_TTL_MS } = require('../config/cookieOptions');
const logger  = require('../config/logger');

// ── Helpers ───────────────────────────────────────────────────
const hashToken = (t) => crypto.createHash('sha256').update(t).digest('hex');

const handleValidation = (req, res) => {
  const errors = validationResult(req);
  if (!errors.isEmpty()) { res.status(400).json({ errors: errors.array() }); return false; }
  return true;
};

const parseUA = (ua = '') => {
  if (!ua) return 'Unknown device';
  if (/iPhone|iPad/.test(ua)) return 'iOS device';
  if (/Android/.test(ua))     return 'Android device';
  if (/Windows/.test(ua))     return 'Windows PC';
  if (/Macintosh/.test(ua))   return 'Mac';
  if (/Linux/.test(ua))       return 'Linux';
  return ua.slice(0, 60);
};

// ── POST /api/auth/login ──────────────────────────────────────
router.post('/login', [
  body('email').isEmail().normalizeEmail(),
  // MED-01 FIX: Aligned with reset-password and change-password validation (min 8)
  body('password').notEmpty().isLength({ min: 8 }),
], async (req, res, next) => {
  try {
    if (!handleValidation(req, res)) return;
    const { email, password } = req.body;

    const { rows } = await query(
      'SELECT id, name, email, password_hash, role, is_active, mfa_enabled, locked_until, failed_login_attempts FROM users WHERE email = $1',
      [email]
    );
    const user = rows[0];

    // Account lockout check (SEC: per-user brute force protection)
    if (user?.locked_until && new Date(user.locked_until) > new Date()) {
      const remainingMs  = new Date(user.locked_until) - Date.now();
      const remainingMin = Math.ceil(remainingMs / 60000);
      return res.status(429).json({
        error: `Account temporarily locked. Try again in ${remainingMin} minute${remainingMin > 1 ? 's' : ''}.`,
      });
    }

    // Validate credentials
    const credentialsValid = user && user.is_active &&
      (await bcrypt.compare(password, user.password_hash));

    if (!credentialsValid) {
      // Increment failure counter; lock after 10 attempts within 15 min
      if (user) {
        const newCount = (user.failed_login_attempts || 0) + 1;
        const lockUntil = newCount >= 10
          ? new Date(Date.now() + 15 * 60 * 1000)
          : null;
        await query(
          `UPDATE users SET failed_login_attempts = $1, locked_until = $2 WHERE id = $3`,
          [newCount, lockUntil, user.id]
        );
        if (lockUntil) {
          logger.warn('Account locked after failed attempts', { userId: user.id, attempts: newCount });
        }
      }
      return res.status(401).json({ error: 'Invalid email or password' });
    }

    // Reset failure counter on successful credential check
    if (user.failed_login_attempts > 0 || user.locked_until) {
      await query(
        'UPDATE users SET failed_login_attempts = 0, locked_until = NULL WHERE id = $1',
        [user.id]
      );
    }

    // MFA check — return ephemeral challenge token; full JWT issued via /mfa/validate
    if (user.mfa_enabled) {
      const jwt = require('jsonwebtoken');
      const mfaToken = jwt.sign(
        { userId: user.id, purpose: 'mfa_challenge' },
        // CRIT-03 FIX: no fallback — startup guard ensures JWT_SECRET is set
        process.env.JWT_SECRET,
        { expiresIn: '5m' }
      );
      logger.info('MFA required for login', { userId: user.id });
      return res.status(200).json({ mfaRequired: true, mfaToken });
    }

    const { accessToken, refreshToken } = generateTokens(user);
    const expiresAt = new Date(Date.now() + SESSION_TTL_MS);
    const ua        = req.headers['user-agent'] || null;
    const ip        = req.ip || null;

    await query(
      `INSERT INTO refresh_tokens
         (user_id, token_hash, expires_at, user_agent, ip_address, last_used_at)
       VALUES ($1,$2,$3,$4,$5::inet,NOW())`,
      [user.id, hashToken(refreshToken), expiresAt, ua, ip]
    );
    await query('UPDATE users SET last_login = NOW() WHERE id = $1', [user.id]);
    await writeAuditLog({
      userId: user.id, userName: user.name, userRole: user.role,
      action: 'login', module: 'auth', ipAddress: ip,
    });

    // SEC-01: set refresh token as HttpOnly cookie; do NOT include it in body
    res.cookie(REFRESH_COOKIE, refreshToken, refreshCookieOptions());

    logger.info('User logged in', { userId: user.id, role: user.role });
    res.json({
      accessToken,
      user: { id: user.id, name: user.name, email: user.email, role: user.role },
    });
  } catch (err) { next(err); }
});

// ── POST /api/auth/refresh ────────────────────────────────────
router.post('/refresh', async (req, res, next) => {
  try {
    // SEC-01: read refresh token from HttpOnly cookie, not request body
    const refreshToken = req.cookies?.[REFRESH_COOKIE];
    if (!refreshToken) return res.status(401).json({ error: 'No refresh token' });

    const jwt = require('jsonwebtoken');
    let decoded;
    try {
      decoded = jwt.verify(refreshToken, process.env.JWT_SECRET);
    } catch {
      return res.status(401).json({ error: 'Invalid or expired refresh token' });
    }
    if (decoded.type !== 'refresh') return res.status(401).json({ error: 'Invalid token type' });

    const { rows: tokenRows } = await query(
      `SELECT rt.id, u.id AS user_id, u.name, u.email, u.role, u.is_active
         FROM refresh_tokens rt JOIN users u ON rt.user_id = u.id
        WHERE rt.token_hash = $1 AND rt.expires_at > NOW()`,
      [hashToken(refreshToken)]
    );
    if (!tokenRows.length || !tokenRows[0].is_active) {
      res.clearCookie(REFRESH_COOKIE, clearCookieOptions());
      return res.status(401).json({ error: 'Refresh token not found or user inactive' });
    }

    const { id: tokenRowId, user_id: userId, ...userRecord } = tokenRows[0];
    const tokens     = generateTokens(userRecord);
    const expiresAt  = new Date(Date.now() + SESSION_TTL_MS);
    const ua         = req.headers['user-agent'] || null;
    const ip         = req.ip || null;

    // Rotate: delete old, insert new
    await query('DELETE FROM refresh_tokens WHERE id = $1', [tokenRowId]);
    await query(
      `INSERT INTO refresh_tokens
         (user_id, token_hash, expires_at, user_agent, ip_address, last_used_at)
       VALUES ($1,$2,$3,$4,$5::inet,NOW())`,
      [userId, hashToken(tokens.refreshToken), expiresAt, ua, ip]
    );

    // SEC-01: rotate cookie
    res.cookie(REFRESH_COOKIE, tokens.refreshToken, refreshCookieOptions());
    res.json({ accessToken: tokens.accessToken });
  } catch (err) { next(err); }
});

// ── POST /api/auth/logout ─────────────────────────────────────
router.post('/logout', authenticate, async (req, res, next) => {
  try {
    const { allDevices } = req.body;
    // SEC-01: read cookie, not body
    const refreshToken = req.cookies?.[REFRESH_COOKIE];

    if (allDevices) {
      await query('DELETE FROM refresh_tokens WHERE user_id = $1', [req.user.id]);
    } else if (refreshToken) {
      await query('DELETE FROM refresh_tokens WHERE token_hash = $1', [hashToken(refreshToken)]);
    }

    await writeAuditLog({
      userId: req.user.id, userName: req.user.name, userRole: req.user.role,
      action: 'logout', module: 'auth', ipAddress: req.ip,
    });

    // SEC-01: clear the cookie
    res.clearCookie(REFRESH_COOKIE, clearCookieOptions());
    res.json({ message: 'Logged out successfully' });
  } catch (err) { next(err); }
});

// ── GET /api/auth/me ──────────────────────────────────────────
router.get('/me', authenticate, async (req, res, next) => {
  try {
    const { rows } = await query(
      'SELECT id, name, email, role, last_login, created_at FROM users WHERE id = $1',
      [req.user.id]
    );
    if (!rows.length) return res.status(404).json({ error: 'User not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

// ── GET /api/auth/sessions ───────────────────────────────────
router.get('/sessions', authenticate, async (req, res, next) => {
  try {
    const { rows } = await query(
      `SELECT id, user_agent, ip_address::text AS ip_address,
              created_at, last_used_at, expires_at
         FROM refresh_tokens
        WHERE user_id = $1 AND expires_at > NOW()
        ORDER BY last_used_at DESC NULLS LAST`,
      [req.user.id]
    );
    const sessions = rows.map(r => ({
      id:           r.id,
      device:       parseUA(r.user_agent),
      user_agent:   r.user_agent,
      ip_address:   r.ip_address,
      created_at:   r.created_at,
      last_used_at: r.last_used_at,
      expires_at:   r.expires_at,
    }));
    res.json({ sessions, count: sessions.length });
  } catch (err) { next(err); }
});

// ── DELETE /api/auth/sessions/:id ───────────────────────────
router.delete('/sessions/:id', authenticate, async (req, res, next) => {
  try {
    const { rows } = await query(
      'DELETE FROM refresh_tokens WHERE id = $1 AND user_id = $2 RETURNING id',
      [req.params.id, req.user.id]
    );
    if (!rows.length) return res.status(404).json({ error: 'Session not found' });
    await writeAuditLog({
      userId: req.user.id, userName: req.user.name, userRole: req.user.role,
      action: 'delete', module: 'auth', entityId: req.params.id, ipAddress: req.ip,
    });
    res.json({ message: 'Session revoked', id: req.params.id });
  } catch (err) { next(err); }
});

// ── DELETE /api/auth/sessions ────────────────────────────────
// Revoke all sessions except current
router.delete('/sessions', authenticate, async (req, res, next) => {
  try {
    // SEC-01: current session identified by cookie
    const refreshToken = req.cookies?.[REFRESH_COOKIE];
    let currentHash = null;
    if (refreshToken) currentHash = hashToken(refreshToken);

    let sql = 'DELETE FROM refresh_tokens WHERE user_id = $1';
    const params = [req.user.id];
    if (currentHash) {
      sql += ' AND token_hash != $2';
      params.push(currentHash);
    }
    const result = await query(sql, params);
    await writeAuditLog({
      userId: req.user.id, userName: req.user.name, userRole: req.user.role,
      action: 'delete', module: 'auth', ipAddress: req.ip,
    });
    res.json({ message: 'All other sessions revoked', revoked: result.rowCount });
  } catch (err) { next(err); }
});

// ── POST /api/auth/forgot-password ───────────────────────────
router.post('/forgot-password', [
  body('email').isEmail().normalizeEmail(),
], async (req, res, next) => {
  try {
    if (!handleValidation(req, res)) return;
    const { email } = req.body;

    const { rows } = await query(
      'SELECT id, name, email FROM users WHERE email = $1 AND is_active = true',
      [email]
    );

    const GENERIC_OK = { message: 'If that email is registered, a reset link has been sent.' };
    if (!rows.length) return res.json(GENERIC_OK);
    const user = rows[0];

    await query(
      'DELETE FROM password_reset_tokens WHERE user_id = $1 AND used_at IS NULL',
      [user.id]
    );

    const rawToken  = crypto.randomBytes(32).toString('hex');
    const tokenHash = hashToken(rawToken);
    const expiresAt = new Date(Date.now() + 60 * 60 * 1000);

    await query(
      `INSERT INTO password_reset_tokens (user_id, token_hash, expires_at, ip_address)
       VALUES ($1, $2, $3, $4::inet)`,
      [user.id, tokenHash, expiresAt, req.ip || null]
    );

    const resetUrl = `${process.env.FRONTEND_URL || 'http://localhost:5173'}/reset-password?token=${rawToken}`;

    // ── Email delivery ────────────────────────────────────────
    // Route the reset URL through the email service if configured.
    // Falls back to log-only in dev/staging.
    const emailService = require('../config/email');
    await emailService.sendPasswordReset({ to: user.email, name: user.name, resetUrl });

    logger.info('Password reset requested', {
      userId: user.id,
      email:  user.email,
      ...(process.env.NODE_ENV !== 'production' && { resetUrl }),
    });

    res.json(GENERIC_OK);
  } catch (err) { next(err); }
});

// ── POST /api/auth/reset-password ────────────────────────────
router.post('/reset-password', [
  body('token').notEmpty().isLength({ min: 64, max: 64 }).withMessage('Invalid reset token format'),
  body('password')
    .isLength({ min: 8 }).withMessage('Password must be at least 8 characters')
    .matches(/[A-Z]/).withMessage('Password must contain at least one uppercase letter')
    .matches(/[0-9]/).withMessage('Password must contain at least one number'),
], async (req, res, next) => {
  try {
    if (!handleValidation(req, res)) return;
    const { token, password } = req.body;
    const tokenHash = hashToken(token);

    const { rows } = await query(
      `SELECT prt.id, prt.user_id, u.name, u.email, u.role
         FROM password_reset_tokens prt
         JOIN users u ON prt.user_id = u.id
        WHERE prt.token_hash = $1
          AND prt.expires_at > NOW()
          AND prt.used_at IS NULL
          AND u.is_active = true`,
      [tokenHash]
    );
    if (!rows.length) {
      return res.status(400).json({ error: 'Invalid or expired reset token' });
    }

    const { id: tokenId, user_id: userId, name, email, role } = rows[0];
    const passwordHash = await bcrypt.hash(password, 12);

    await Promise.all([
      query('UPDATE users SET password_hash = $1, updated_at = NOW() WHERE id = $2', [passwordHash, userId]),
      query('UPDATE password_reset_tokens SET used_at = NOW() WHERE id = $1', [tokenId]),
      query('DELETE FROM refresh_tokens WHERE user_id = $1', [userId]),
    ]);

    await writeAuditLog({
      userId, userName: name, userRole: role,
      action: 'edit', module: 'auth', ipAddress: req.ip,
    });

    // Clear any active refresh cookie on this device
    res.clearCookie(REFRESH_COOKIE, clearCookieOptions());
    logger.info('Password reset completed', { userId, email });
    res.json({ message: 'Password updated successfully. Please log in with your new password.' });
  } catch (err) { next(err); }
});

// ── POST /api/auth/change-password ────────────────────────────
router.post('/change-password', authenticate, [
  body('currentPassword').notEmpty().withMessage('Current password is required'),
  body('newPassword')
    .isLength({ min: 8 }).withMessage('New password must be at least 8 characters')
    .matches(/[A-Z]/).withMessage('New password must contain at least one uppercase letter')
    .matches(/[0-9]/).withMessage('New password must contain at least one number'),
], async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });

    const { currentPassword, newPassword } = req.body;
    const userId = req.user.id;

    const { rows } = await query(
      'SELECT id, name, email, role, password_hash FROM users WHERE id = $1 AND is_active = true',
      [userId]
    );
    if (!rows.length) return res.status(404).json({ error: 'User not found' });

    const user = rows[0];
    if (!(await bcrypt.compare(currentPassword, user.password_hash))) {
      return res.status(401).json({ error: 'Current password is incorrect' });
    }
    if (currentPassword === newPassword) {
      return res.status(400).json({ error: 'New password must differ from current password' });
    }

    const newHash = await bcrypt.hash(newPassword, 12);
    await query('UPDATE users SET password_hash = $1, updated_at = NOW() WHERE id = $2', [newHash, userId]);

    await writeAuditLog({
      userId, userName: user.name, userRole: user.role,
      action: 'edit', module: 'auth', ipAddress: req.ip,
      details: 'Password changed by user',
    });

    logger.info('Password changed by authenticated user', { userId, email: user.email });
    res.json({ message: 'Password changed successfully' });
  } catch (err) { next(err); }
});

module.exports = router;
