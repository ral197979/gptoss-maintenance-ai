-- ============================================================
-- FacilityHub Pro — Migration 004: Data Retention Policies
-- ARCH-02 FIX: Add retention/archival support for high-growth tables.
-- ============================================================

-- ── audit_log: add index for time-range queries + prune procedure ──
-- Without this index, purging old rows is a full table scan.
CREATE INDEX IF NOT EXISTS idx_audit_log_created ON audit_log(created_at);

-- ── iot_readings: add time index for efficient rolling purge ──
CREATE INDEX IF NOT EXISTS idx_iot_readings_created ON iot_readings(created_at);

-- ── password_reset_tokens: index for cleanup queries ─────────
-- Already has idx_prt_expires from migration 003; this is a no-op guard.
CREATE INDEX IF NOT EXISTS idx_prt_expires_cleanup ON password_reset_tokens(expires_at)
  WHERE used_at IS NOT NULL OR expires_at < NOW();

-- ── Retention stored procedures ───────────────────────────────
-- Call these from a cron job (e.g. pg_cron, or an external scheduler).

-- Purge audit log entries older than N days (default 365).
-- Usage: SELECT purge_audit_log(180);  -- keep 6 months
CREATE OR REPLACE FUNCTION purge_audit_log(retain_days INTEGER DEFAULT 365)
RETURNS INTEGER AS $$
DECLARE
  deleted INTEGER;
BEGIN
  DELETE FROM audit_log
  WHERE created_at < NOW() - (retain_days || ' days')::INTERVAL;
  GET DIAGNOSTICS deleted = ROW_COUNT;
  RETURN deleted;
END;
$$ LANGUAGE plpgsql;

-- Purge IoT readings older than N days (default 90).
-- Usage: SELECT purge_iot_readings(30);  -- keep 30 days
CREATE OR REPLACE FUNCTION purge_iot_readings(retain_days INTEGER DEFAULT 90)
RETURNS INTEGER AS $$
DECLARE
  deleted INTEGER;
BEGIN
  DELETE FROM iot_readings
  WHERE created_at < NOW() - (retain_days || ' days')::INTERVAL;
  GET DIAGNOSTICS deleted = ROW_COUNT;
  RETURN deleted;
END;
$$ LANGUAGE plpgsql;

-- Purge expired/used password reset tokens (safe to run frequently).
CREATE OR REPLACE FUNCTION purge_expired_reset_tokens()
RETURNS INTEGER AS $$
DECLARE
  deleted INTEGER;
BEGIN
  DELETE FROM password_reset_tokens
  WHERE expires_at < NOW() - INTERVAL '7 days';
  GET DIAGNOSTICS deleted = ROW_COUNT;
  RETURN deleted;
END;
$$ LANGUAGE plpgsql;

-- ── MFA migration 003 cleanup: consolidate duplicate column blocks ─
-- The two ADD COLUMN IF NOT EXISTS blocks in 003 are idempotent,
-- but mfa_enabled_at was only in the first block. Add it cleanly here.
ALTER TABLE users
  ADD COLUMN IF NOT EXISTS mfa_enabled_at TIMESTAMPTZ;

COMMENT ON FUNCTION purge_audit_log     IS 'Purge audit_log rows older than N days. Schedule via pg_cron or external cron.';
COMMENT ON FUNCTION purge_iot_readings  IS 'Purge iot_readings rows older than N days. Schedule via pg_cron or external cron.';
COMMENT ON FUNCTION purge_expired_reset_tokens IS 'Purge expired password reset tokens. Safe to run daily.';
