-- ============================================================
-- Migration 005: pg-boss job queue schema + PM schedule fields
-- ============================================================

-- pg-boss manages its own schema ('pgboss') automatically on boss.start().
-- This migration adds supporting columns to pm_schedules.

ALTER TABLE pm_schedules
  ADD COLUMN IF NOT EXISTS last_triggered DATE,
  ADD COLUMN IF NOT EXISTS is_active      BOOLEAN NOT NULL DEFAULT true;

-- Index for the daily PM trigger query
CREATE INDEX IF NOT EXISTS idx_pm_schedules_active_due
  ON pm_schedules(is_active, next_due_date)
  WHERE is_active = true;

-- Job execution history view (queries pgboss schema after pg-boss initialises)
-- Use: SELECT * FROM job_history ORDER BY created_on DESC LIMIT 50;
CREATE OR REPLACE VIEW job_history AS
SELECT
  name,
  state,
  data,
  output,
  created_on,
  completed_on,
  EXTRACT(EPOCH FROM (completed_on - created_on))::INTEGER AS duration_s
FROM pgboss.job
WHERE created_on > NOW() - INTERVAL '7 days'
ORDER BY created_on DESC;

-- User preferences table (for server-persisted dashboard widget config)
CREATE TABLE IF NOT EXISTS user_preferences (
  user_id    UUID PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
  prefs      JSONB NOT NULL DEFAULT '{}',
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

COMMENT ON TABLE user_preferences IS
  'Per-user UI preferences (dashboard layout, etc.). JSONB for flexible schema.';

-- Admin stats: quick table-size view for the /admin/db-stats endpoint
CREATE OR REPLACE VIEW table_sizes AS
SELECT
  schemaname,
  tablename,
  pg_size_pretty(pg_total_relation_size(quote_ident(schemaname)||'.'||quote_ident(tablename))) AS total_size,
  pg_total_relation_size(quote_ident(schemaname)||'.'||quote_ident(tablename)) AS total_bytes,
  pg_size_pretty(pg_relation_size(quote_ident(schemaname)||'.'||quote_ident(tablename))) AS table_size,
  pg_size_pretty(pg_indexes_size(quote_ident(schemaname)||'.'||quote_ident(tablename))) AS index_size,
  (SELECT reltuples::bigint FROM pg_class WHERE oid =
    (quote_ident(schemaname)||'.'||quote_ident(tablename))::regclass) AS estimated_rows
FROM pg_tables
WHERE schemaname = 'public'
ORDER BY total_bytes DESC;

-- Account lockout columns (SEC: per-user brute force protection)
ALTER TABLE users
  ADD COLUMN IF NOT EXISTS failed_login_attempts INTEGER NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS locked_until          TIMESTAMPTZ;

CREATE INDEX IF NOT EXISTS idx_users_locked ON users(locked_until)
  WHERE locked_until IS NOT NULL;
