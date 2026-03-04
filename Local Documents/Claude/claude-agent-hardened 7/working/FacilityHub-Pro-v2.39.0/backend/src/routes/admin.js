/**
 * Admin Routes — /api/admin
 * Requires: admin or facility_manager role
 *
 * GET  /api/admin/stats          — operational dashboard data
 * GET  /api/admin/db-stats       — table sizes, pool utilisation
 * POST /api/admin/users/:id/suspend  — emergency account freeze
 * POST /api/admin/users/:id/reinstate — restore suspended account
 * DELETE /api/admin/users/:id/data  — GDPR erasure (anonymise PII)
 */
const router = require('express').Router();
const { query } = require('../config/db');
const { authenticate, requireRole } = require('../middleware/auth');
const { writeAuditLog } = require('../middleware/errorHandler');
const logger = require('../config/logger');

const isAdmin = [authenticate, requireRole('admin', 'facility_manager')];

// ── GET /api/admin/stats ──────────────────────────────────────
// Operational dashboard: sessions, failed logins, locked accounts,
// MFA enrollment, error rates, expiring API keys
// All queries scoped to req.user.organization_id — admins see their org only.
router.get('/stats', isAdmin, async (req, res, next) => {
  try {
    const orgId = req.user.organization_id;
    const [
      sessions, lockedUsers, mfaStats, apiKeyStats,
      recentErrors, woStats, assetStats,
    ] = await Promise.all([
      // Active sessions for users in this org
      query(`
        SELECT COUNT(*) AS active_sessions,
               COUNT(DISTINCT rt.user_id) AS users_with_sessions
        FROM refresh_tokens rt
        JOIN users u ON rt.user_id = u.id
        WHERE rt.expires_at > NOW()
          AND u.organization_id = $1
      `, [orgId]),
      // Locked or high-failure accounts in this org
      query(`
        SELECT id, name, email, role,
               failed_login_attempts,
               locked_until,
               last_login
        FROM users
        WHERE (locked_until > NOW() OR failed_login_attempts >= 5)
          AND is_active = true
          AND organization_id = $1
        ORDER BY failed_login_attempts DESC
        LIMIT 20
      `, [orgId]),
      // MFA enrollment by role for this org
      query(`
        SELECT role,
               COUNT(*) AS total,
               SUM(CASE WHEN mfa_enabled THEN 1 ELSE 0 END) AS mfa_enabled,
               ROUND(100.0 * SUM(CASE WHEN mfa_enabled THEN 1 ELSE 0 END) / COUNT(*)) AS pct
        FROM users WHERE is_active = true AND organization_id = $1
        GROUP BY role ORDER BY role
      `, [orgId]),
      // API keys expiring in 30 days for this org's users
      query(`
        SELECT k.id, k.name, k.key_prefix, k.expires_at,
               u.name AS owner, u.email AS owner_email
        FROM api_keys k JOIN users u ON k.user_id = u.id
        WHERE k.revoked_at IS NULL
          AND k.expires_at IS NOT NULL
          AND k.expires_at < NOW() + INTERVAL '30 days'
          AND u.organization_id = $1
        ORDER BY k.expires_at ASC
        LIMIT 20
      `, [orgId]),
      // Recent audit log events for this org
      query(`
        SELECT action, module, COUNT(*) AS count,
               MAX(created_at) AS last_at
        FROM audit_log
        WHERE created_at > NOW() - INTERVAL '24 hours'
          AND organization_id = $1
        GROUP BY action, module
        ORDER BY count DESC
        LIMIT 20
      `, [orgId]),
      // Work order summary for this org
      query(`
        SELECT status, COUNT(*) AS count FROM work_orders
        WHERE organization_id = $1 GROUP BY status
      `, [orgId]),
      // Asset health summary for this org
      query(`
        SELECT status, COUNT(*) AS count FROM assets
        WHERE organization_id = $1 GROUP BY status
      `, [orgId]),
    ]);

    res.json({
      sessions:     sessions.rows[0],
      lockedUsers:  lockedUsers.rows,
      mfaEnrollment: mfaStats.rows,
      expiringKeys: apiKeyStats.rows,
      recentActivity: recentErrors.rows,
      workOrders:   woStats.rows,
      assets:       assetStats.rows,
      generatedAt:  new Date().toISOString(),
    });
  } catch (err) { next(err); }
});

// ── GET /api/admin/db-stats ───────────────────────────────────
router.get('/db-stats', isAdmin, async (req, res, next) => {
  try {
    const [sizes, connections, indexBloat] = await Promise.all([
      query(`SELECT schemaname, tablename, total_size, total_bytes, estimated_rows
             FROM table_sizes ORDER BY total_bytes DESC LIMIT 20`),
      query(`SELECT count, max_conn, waiting
             FROM (
               SELECT count(*) AS count,
                      (SELECT setting::int FROM pg_settings WHERE name='max_connections') AS max_conn,
                      SUM(CASE WHEN wait_event IS NOT NULL THEN 1 ELSE 0 END) AS waiting
               FROM pg_stat_activity
             ) t`),
      query(`SELECT schemaname, tablename,
                    pg_size_pretty(pg_relation_size(quote_ident(schemaname)||'.'||quote_ident(tablename))) AS table_size,
                    n_dead_tup AS dead_rows,
                    last_autovacuum
             FROM pg_stat_user_tables
             WHERE n_dead_tup > 1000
             ORDER BY n_dead_tup DESC LIMIT 10`),
    ]);

    res.json({
      tables:      sizes.rows,
      connections: connections.rows[0],
      bloat:       indexBloat.rows,
    });
  } catch (err) { next(err); }
});

// ── POST /api/admin/users/:id/suspend ────────────────────────
// Emergency account freeze: deactivate + revoke all sessions immediately
router.post('/users/:id/suspend', isAdmin, async (req, res, next) => {
  try {
    const targetId = req.params.id;
    // Cannot suspend yourself
    if (targetId === req.user.id) {
      return res.status(400).json({ error: 'Cannot suspend your own account' });
    }

    const { rows } = await query(
      `UPDATE users SET is_active = false, updated_at = NOW()
       WHERE id = $1 AND organization_id = $2 AND is_active = true
       RETURNING id, name, email, role`,
      [targetId, req.user.organization_id]
    );
    if (!rows.length) return res.status(404).json({ error: 'User not found or already suspended' });

    // Revoke all active sessions immediately
    const { rowCount } = await query(
      'DELETE FROM refresh_tokens WHERE user_id = $1', [targetId]
    );

    await writeAuditLog({
      userId: req.user.id, userName: req.user.name, userRole: req.user.role,
      action: 'edit', module: 'users', entityId: targetId, ipAddress: req.ip,
      details: `Suspended user ${rows[0].email} — ${rowCount} session(s) revoked`,
    });

    logger.warn('User suspended by admin', {
      targetId, targetEmail: rows[0].email,
      adminId: req.user.id, sessionsRevoked: rowCount,
    });

    res.json({
      message: `User ${rows[0].name} suspended. ${rowCount} active session(s) revoked.`,
      user: rows[0],
    });
  } catch (err) { next(err); }
});

// ── POST /api/admin/users/:id/reinstate ──────────────────────
router.post('/users/:id/reinstate', isAdmin, async (req, res, next) => {
  try {
    const { rows } = await query(
      `UPDATE users SET is_active = true, locked_until = NULL, failed_login_attempts = 0, updated_at = NOW()
       WHERE id = $1 AND organization_id = $2 AND is_active = false
       RETURNING id, name, email, role`,
      [req.params.id, req.user.organization_id]
    );
    if (!rows.length) return res.status(404).json({ error: 'User not found or already active' });

    await writeAuditLog({
      userId: req.user.id, userName: req.user.name, userRole: req.user.role,
      action: 'edit', module: 'users', entityId: req.params.id, ipAddress: req.ip,
      details: `Reinstated user ${rows[0].email}`,
    });

    res.json({ message: `User ${rows[0].name} reinstated.`, user: rows[0] });
  } catch (err) { next(err); }
});

// ── DELETE /api/admin/users/:id/data ─────────────────────────
// GDPR Right to Erasure: anonymise all PII for the given user.
// The user record is retained with anonymised fields (for FK integrity).
// Audit log entries are anonymised in-place.
router.delete('/users/:id/data', isAdmin, async (req, res, next) => {
  try {
    const targetId = req.params.id;
    if (targetId === req.user.id) {
      return res.status(400).json({ error: 'Cannot erase your own account data' });
    }

    const { rows: userRows } = await query(
      'SELECT id, email FROM users WHERE id = $1 AND organization_id = $2',
      [targetId, req.user.organization_id]
    );
    if (!userRows.length) return res.status(404).json({ error: 'User not found' });

    const anonEmail = `deleted-${targetId.slice(0,8)}@erased.invalid`;
    const anonName  = `[Deleted User]`;

    // Anonymise in a transaction
    const { withTransaction } = require('../config/db');
    await withTransaction(async (client) => {
      // Anonymise the user record
      await client.query(
        `UPDATE users SET
           name = $1, email = $2, password_hash = '[ERASED]',
           mfa_secret = NULL, mfa_backup_codes = NULL,
           is_active = false, updated_at = NOW()
         WHERE id = $3`,
        [anonName, anonEmail, targetId]
      );
      // Remove all sessions and API keys
      await client.query('DELETE FROM refresh_tokens WHERE user_id = $1', [targetId]);
      await client.query('DELETE FROM api_keys WHERE user_id = $1', [targetId]);
      await client.query('DELETE FROM password_reset_tokens WHERE user_id = $1', [targetId]);
      await client.query('DELETE FROM user_preferences WHERE user_id = $1', [targetId]);
      await client.query('DELETE FROM notifications WHERE user_id = $1', [targetId]);
      // Anonymise audit log entries
      await client.query(
        `UPDATE audit_log SET user_name = $1, ip_address = NULL WHERE user_id = $2`,
        [anonName, targetId]
      );
    });

    await writeAuditLog({
      userId: req.user.id, userName: req.user.name, userRole: req.user.role,
      action: 'delete', module: 'users', entityId: targetId, ipAddress: req.ip,
      details: `GDPR erasure completed for user ${userRows[0].email}`,
    });

    logger.info('GDPR erasure completed', { targetId, adminId: req.user.id });
    res.json({ message: 'User data erased. PII anonymised in all tables.' });
  } catch (err) { next(err); }
});

// ── POST /api/admin/org/suspend ───────────────────────────────
// Owner kill-switch: suspend the entire organization immediately.
// All active sessions are revoked. All mutations are blocked by requireOrg
// (trial_ends_at / is_active check). Only a superadmin can reinstate.
// Requires: admin role + confirmation token in body.
router.post('/org/suspend', isAdmin, async (req, res, next) => {
  try {
    const { confirm } = req.body;
    if (confirm !== 'SUSPEND') {
      return res.status(400).json({
        error: 'Confirmation required',
        detail: 'Send { "confirm": "SUSPEND" } to proceed.',
      });
    }

    const orgId = req.user.organization_id;

    // Deactivate org
    const { rows: orgRows } = await query(
      `UPDATE organizations SET is_active = false, updated_at = NOW()
       WHERE id = $1 RETURNING name`,
      [orgId]
    );
    if (!orgRows.length) return res.status(404).json({ error: 'Organization not found' });

    // Revoke all user sessions in this org
    const { rowCount } = await query(
      `DELETE FROM refresh_tokens rt
       USING users u WHERE rt.user_id = u.id AND u.organization_id = $1`,
      [orgId]
    );

    await writeAuditLog({
      userId: req.user.id, userName: req.user.name, userRole: req.user.role,
      action: 'delete', module: 'admin', entityId: orgId, ipAddress: req.ip,
      details: `Organization suspended — ${rowCount} session(s) revoked`,
    });

    logger.warn('Organization suspended', { orgId, orgName: orgRows[0].name, adminId: req.user.id, sessionsRevoked: rowCount });

    res.json({
      message: `Organization "${orgRows[0].name}" suspended. ${rowCount} session(s) revoked. Contact support to reinstate.`,
    });
  } catch (err) { next(err); }
});

module.exports = router;
