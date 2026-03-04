/* eslint-disable no-await-in-loop */
/**
 * MFA Routes — /api/auth/mfa
 *
 * POST /api/auth/mfa/setup           — generate TOTP secret + QR
 * POST /api/auth/mfa/verify          — confirm code + enable MFA
 * POST /api/auth/mfa/disable         — disable MFA
 * POST /api/auth/mfa/validate        — validate TOTP during login
 * GET  /api/auth/mfa/status          — check MFA enabled status
 * POST /api/auth/mfa/backup/regenerate — new backup codes
 *
 * SEC-02 FIX: TOTP secrets are encrypted at rest using AES-256-GCM
 *             via the shared crypto utility (config/crypto.js).
 *             All reads decrypt before use; all writes encrypt before storage.
 */
const router    = require('express').Router();
const speakeasy = require('speakeasy');
const QRCode    = require('qrcode');
const bcrypt    = require('bcryptjs');
const crypto    = require('crypto');
const jwt       = require('jsonwebtoken');
const { query } = require('../config/db');
const { authenticate } = require('../middleware/auth');
const { writeAuditLog } = require('../middleware/errorHandler');
const { encrypt, decrypt } = require('../config/crypto');

const APP_NAME  = 'FacilityHub Pro';
const JWT_SECRET = process.env.JWT_SECRET;

// Verify a TOTP token against a raw (decrypted) base32 secret
const verifyTOTP = (rawSecret, token) => speakeasy.totp.verify({
  secret: rawSecret, encoding: 'base32',
  token:  String(token).replace(/\s/g, ''),
  window: 1,
});

const generateBackupCodes = () =>
  Array.from({ length: 8 }, () =>
    crypto.randomBytes(4).toString('hex').toUpperCase().replace(/(.{4})(.{4})/, '$1-$2')
  );

// ── GET /status ───────────────────────────────────────────────
router.get('/status', authenticate, async (req, res, next) => {
  try {
    const { rows } = await query(
      'SELECT mfa_enabled, array_length(mfa_backup_codes,1) AS backup_remaining FROM users WHERE id=$1',
      [req.user.id]
    );
    if (!rows.length) return res.status(404).json({ error: 'User not found' });
    res.json({ enabled: rows[0].mfa_enabled, backupCodesRemaining: rows[0].backup_remaining || 0 });
  } catch (e) { next(e); }
});

// ── POST /setup ───────────────────────────────────────────────
router.post('/setup', authenticate, async (req, res, next) => {
  try {
    const { rows } = await query('SELECT email, mfa_enabled FROM users WHERE id=$1', [req.user.id]);
    if (!rows.length) return res.status(404).json({ error: 'User not found' });
    if (rows[0].mfa_enabled) return res.status(400).json({ error: 'MFA already enabled' });

    const secret = speakeasy.generateSecret({ name: `${APP_NAME}:${rows[0].email}`, length: 20 });

    // SEC-02: encrypt secret before storing
    const encryptedSecret = encrypt(secret.base32);
    await query('UPDATE users SET mfa_secret=$1 WHERE id=$2', [encryptedSecret, req.user.id]);

    const qrCode = await QRCode.toDataURL(secret.otpauth_url);
    res.json({ secret: secret.base32, qrCode, email: rows[0].email });
  } catch (e) { next(e); }
});

// ── POST /verify ──────────────────────────────────────────────
router.post('/verify', authenticate, async (req, res, next) => {
  try {
    const { token } = req.body;
    if (!token) return res.status(400).json({ error: 'TOTP token required' });

    const { rows } = await query('SELECT mfa_secret, mfa_enabled FROM users WHERE id=$1', [req.user.id]);
    if (!rows.length || !rows[0].mfa_secret) return res.status(400).json({ error: 'Run /mfa/setup first' });
    if (rows[0].mfa_enabled) return res.status(400).json({ error: 'MFA already enabled' });

    // SEC-02: decrypt before verifying
    const rawSecret = decrypt(rows[0].mfa_secret);
    if (!verifyTOTP(rawSecret, token)) return res.status(400).json({ error: 'Invalid TOTP code' });

    const rawCodes = generateBackupCodes();
    const hashed   = await Promise.all(rawCodes.map(c => bcrypt.hash(c.replace('-', ''), 12)));
    await query('UPDATE users SET mfa_enabled=true, mfa_backup_codes=$1 WHERE id=$2', [hashed, req.user.id]);
    await writeAuditLog({
      userId: req.user.id, userName: req.user.name, userRole: req.user.role,
      action: 'edit', module: 'auth', ipAddress: req.ip, details: 'MFA enabled',
    });
    res.json({
      message: 'MFA enabled', backupCodes: rawCodes,
      warning: 'Store these codes safely — they will not be shown again.',
    });
  } catch (e) { next(e); }
});

// ── POST /disable ─────────────────────────────────────────────
router.post('/disable', authenticate, async (req, res, next) => {
  try {
    const { token, password } = req.body;
    if (!token || !password) return res.status(400).json({ error: 'TOTP token and password required' });

    const { rows } = await query(
      'SELECT mfa_secret, mfa_enabled, password_hash FROM users WHERE id=$1', [req.user.id]);
    if (!rows.length) return res.status(404).json({ error: 'User not found' });
    if (!rows[0].mfa_enabled) return res.status(400).json({ error: 'MFA is not enabled' });
    if (!await bcrypt.compare(password, rows[0].password_hash)) {
      return res.status(400).json({ error: 'Incorrect password' });
    }

    // SEC-02: decrypt before verifying
    const rawSecret = decrypt(rows[0].mfa_secret);
    if (!verifyTOTP(rawSecret, token)) return res.status(400).json({ error: 'Invalid TOTP code' });

    await query('UPDATE users SET mfa_enabled=false, mfa_secret=NULL, mfa_backup_codes=NULL WHERE id=$1', [req.user.id]);
    await writeAuditLog({
      userId: req.user.id, userName: req.user.name, userRole: req.user.role,
      action: 'edit', module: 'auth', ipAddress: req.ip, details: 'MFA disabled',
    });
    res.json({ message: 'MFA disabled' });
  } catch (e) { next(e); }
});

// ── POST /validate — called after login when mfa_required ─────
router.post('/validate', async (req, res, next) => {
  try {
    const { mfa_token, token } = req.body;
    if (!mfa_token || !token) return res.status(400).json({ error: 'mfa_token and token required' });

    let payload;
    try { payload = jwt.verify(mfa_token, JWT_SECRET); }
    catch { return res.status(401).json({ error: 'MFA session expired — log in again' }); }
    if (payload.purpose !== 'mfa_challenge') return res.status(401).json({ error: 'Invalid MFA token' });

    const { rows } = await query('SELECT * FROM users WHERE id=$1 AND is_active=true', [payload.userId]);
    if (!rows.length) return res.status(401).json({ error: 'User not found' });
    const user = rows[0];

    // SEC-02: decrypt secret before verifying
    const rawSecret = decrypt(user.mfa_secret);

    let valid = verifyTOTP(rawSecret, token);
    let usedBackup = false;

    if (!valid && user.mfa_backup_codes?.length) {
      const norm = String(token).replace(/[^A-F0-9]/gi, '').toUpperCase();
      for (let i = 0; i < user.mfa_backup_codes.length; i++) {
        if (await bcrypt.compare(norm, user.mfa_backup_codes[i])) {
          valid = true; usedBackup = true;
          const remaining = user.mfa_backup_codes.filter((_, j) => j !== i);
          await query('UPDATE users SET mfa_backup_codes=$1 WHERE id=$2', [remaining, user.id]);
          break;
        }
      }
    }
    if (!valid) return res.status(401).json({ error: 'Invalid TOTP or backup code' });

        const { generateTokens } = require('../middleware/auth');
    const { REFRESH_COOKIE, refreshCookieOptions, SESSION_TTL_MS } = require('../config/cookieOptions');
    const tokens     = generateTokens(user);
    const hashToken  = (t) => crypto.createHash('sha256').update(t).digest('hex');
    const expiresAt  = new Date(Date.now() + SESSION_TTL_MS);
    const ua         = req.headers['user-agent'] || null;
    const ip         = req.ip || null;

    await query(
      `INSERT INTO refresh_tokens (user_id, token_hash, expires_at, user_agent, ip_address, last_used_at)
       VALUES ($1,$2,$3,$4,$5::inet,NOW())`,
      [user.id, hashToken(tokens.refreshToken), expiresAt, ua, ip]
    );
    await query('UPDATE users SET last_login=NOW() WHERE id=$1', [user.id]);
    await writeAuditLog({
      userId: user.id, userName: user.name, userRole: user.role,
      action: 'login', module: 'auth', ipAddress: ip,
      details: `MFA login${usedBackup ? ' (backup code)' : ''}`,
    });

    // SEC-01: set refresh token as HttpOnly cookie; do NOT return in body
    res.cookie(REFRESH_COOKIE, tokens.refreshToken, refreshCookieOptions());

    res.json({
      accessToken: tokens.accessToken,
      user: { id: user.id, name: user.name, email: user.email, role: user.role },
      ...(usedBackup && { warning: 'Backup code used — regenerate remaining codes soon.' }),
    });
  } catch (e) { next(e); }
});

// ── POST /backup/regenerate ───────────────────────────────────
router.post('/backup/regenerate', authenticate, async (req, res, next) => {
  try {
    const { token } = req.body;
    if (!token) return res.status(400).json({ error: 'TOTP token required' });
    const { rows } = await query('SELECT mfa_secret, mfa_enabled FROM users WHERE id=$1', [req.user.id]);
    if (!rows[0]?.mfa_enabled) return res.status(400).json({ error: 'MFA not enabled' });

    // SEC-02: decrypt before verifying
    const rawSecret = decrypt(rows[0].mfa_secret);
    if (!verifyTOTP(rawSecret, token)) return res.status(400).json({ error: 'Invalid code' });

    const rawCodes = generateBackupCodes();
    const hashed   = await Promise.all(rawCodes.map(c => bcrypt.hash(c.replace('-', ''), 12)));
    await query('UPDATE users SET mfa_backup_codes=$1 WHERE id=$2', [hashed, req.user.id]);
    res.json({ backupCodes: rawCodes, warning: 'Previous codes invalidated.' });
  } catch (e) { next(e); }
});

module.exports = router;
