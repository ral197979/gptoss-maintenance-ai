-- Migration 003: Schema fixes for v2.24.0

-- Add deleted_at to service_requests (previously soft-delete was missing)
ALTER TABLE service_requests
  ADD COLUMN IF NOT EXISTS deleted_at TIMESTAMPTZ DEFAULT NULL,
  ADD COLUMN IF NOT EXISTS notes TEXT;

-- Add work_order_number join-friendly column view (already have linked_wo_id)
-- No change needed — query uses JOIN

-- Add notes to compliance_checklists if missing
ALTER TABLE compliance_checklists
  ADD COLUMN IF NOT EXISTS corrective_action TEXT,
  ADD COLUMN IF NOT EXISTS inspector_name    VARCHAR(100),
  ADD COLUMN IF NOT EXISTS responsible_party VARCHAR(100),
  ADD COLUMN IF NOT EXISTS description       TEXT;

-- Ensure vendors has deleted_at
ALTER TABLE vendors
  ADD COLUMN IF NOT EXISTS deleted_at TIMESTAMPTZ DEFAULT NULL;

-- Ensure inventory_items has deleted_at
ALTER TABLE inventory_items
  ADD COLUMN IF NOT EXISTS deleted_at TIMESTAMPTZ DEFAULT NULL;

-- v2.27.0: Add missing performance index on refresh_tokens.token_hash
-- Every token refresh previously did a full table scan.
CREATE INDEX IF NOT EXISTS idx_refresh_tokens_hash ON refresh_tokens(token_hash);

-- v2.28.0: Add standalone calendar_events table
CREATE TABLE IF NOT EXISTS calendar_events (
  id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  title       VARCHAR(255) NOT NULL,
  description TEXT,
  start_date  DATE NOT NULL,
  end_date    DATE,
  all_day     BOOLEAN DEFAULT true,
  color       VARCHAR(7),
  location    VARCHAR(255),
  building_id UUID REFERENCES buildings(id) ON DELETE SET NULL,
  created_by  UUID REFERENCES users(id) ON DELETE SET NULL,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_calendar_events_start ON calendar_events(start_date);
CREATE INDEX IF NOT EXISTS idx_calendar_events_building ON calendar_events(building_id);

-- v2.30.0: Session management — enrich refresh_tokens with device metadata
ALTER TABLE refresh_tokens
  ADD COLUMN IF NOT EXISTS user_agent  TEXT          DEFAULT NULL,
  ADD COLUMN IF NOT EXISTS ip_address  INET          DEFAULT NULL,
  ADD COLUMN IF NOT EXISTS last_used_at TIMESTAMPTZ  DEFAULT NULL;

-- Index for fast "list my sessions" query
CREATE INDEX IF NOT EXISTS idx_refresh_tokens_user ON refresh_tokens(user_id, expires_at);

-- v2.30.0: Password reset tokens table
CREATE TABLE IF NOT EXISTS password_reset_tokens (
  id          UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
  user_id     UUID        NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  token_hash  VARCHAR(255) NOT NULL,
  expires_at  TIMESTAMPTZ NOT NULL,
  used_at     TIMESTAMPTZ DEFAULT NULL,
  ip_address  INET        DEFAULT NULL,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_prt_hash    ON password_reset_tokens(token_hash);
CREATE INDEX IF NOT EXISTS idx_prt_user    ON password_reset_tokens(user_id);
CREATE INDEX IF NOT EXISTS idx_prt_expires ON password_reset_tokens(expires_at);

-- ── API Keys ──────────────────────────────────────────────────────────────────
-- Stored hashed — raw key shown once at creation and never again.
-- Format: fhp_<64 hex chars>  (prefix makes it identifiable in logs/code)
CREATE TABLE IF NOT EXISTS api_keys (
  id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id      UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  name         VARCHAR(100) NOT NULL,
  key_hash     VARCHAR(255) NOT NULL UNIQUE,
  key_prefix   VARCHAR(12) NOT NULL,   -- first 12 chars for display (e.g. fhp_a1b2c3...)
  scopes       TEXT[] NOT NULL DEFAULT '{}',
  last_used_at TIMESTAMPTZ,
  expires_at   TIMESTAMPTZ,
  revoked_at   TIMESTAMPTZ,
  created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_api_keys_user    ON api_keys(user_id, revoked_at);
CREATE INDEX IF NOT EXISTS idx_api_keys_hash    ON api_keys(key_hash);

-- ============================================================
-- v2.32.0 — MFA / TOTP fields on users
-- ============================================================
ALTER TABLE users
  ADD COLUMN IF NOT EXISTS mfa_enabled    BOOLEAN NOT NULL DEFAULT false,
  ADD COLUMN IF NOT EXISTS mfa_secret     VARCHAR(255),          -- encrypted TOTP secret
  ADD COLUMN IF NOT EXISTS mfa_backup_codes TEXT[],              -- hashed backup codes
  ADD COLUMN IF NOT EXISTS mfa_enabled_at TIMESTAMPTZ;

-- ============================================================
-- MFA / TOTP  (added v2.32.0)
-- ============================================================
ALTER TABLE users
  ADD COLUMN IF NOT EXISTS mfa_secret       VARCHAR(64),
  ADD COLUMN IF NOT EXISTS mfa_enabled      BOOLEAN NOT NULL DEFAULT false,
  ADD COLUMN IF NOT EXISTS mfa_backup_codes TEXT[];   -- hashed, comma-separated codes
