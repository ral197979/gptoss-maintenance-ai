-- ============================================================
-- Migration 007: Billing & Subscription Infrastructure
-- ============================================================
-- Adds billing_events audit table and enriches organizations
-- with Stripe subscription tracking fields.
-- ============================================================

-- ── 1. Billing plan ENUM ──────────────────────────────────────
CREATE TYPE billing_plan AS ENUM ('trial', 'starter', 'professional', 'enterprise');
CREATE TYPE billing_status AS ENUM ('active', 'past_due', 'canceled', 'trialing', 'paused');

-- ── 2. Subscription tracking on organizations ─────────────────
ALTER TABLE organizations
  ADD COLUMN IF NOT EXISTS stripe_customer_id   VARCHAR(255),
  ADD COLUMN IF NOT EXISTS stripe_sub_id        VARCHAR(255),
  ADD COLUMN IF NOT EXISTS billing_status       billing_status NOT NULL DEFAULT 'trialing',
  ADD COLUMN IF NOT EXISTS current_period_start TIMESTAMPTZ,
  ADD COLUMN IF NOT EXISTS current_period_end   TIMESTAMPTZ,
  ADD COLUMN IF NOT EXISTS cancel_at            TIMESTAMPTZ,
  ADD COLUMN IF NOT EXISTS payment_method_last4 VARCHAR(4),
  ADD COLUMN IF NOT EXISTS payment_method_brand VARCHAR(20);

CREATE UNIQUE INDEX IF NOT EXISTS idx_org_stripe_customer  ON organizations(stripe_customer_id) WHERE stripe_customer_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_org_stripe_sub       ON organizations(stripe_sub_id)       WHERE stripe_sub_id IS NOT NULL;
CREATE INDEX        IF NOT EXISTS idx_org_billing_status   ON organizations(billing_status);

-- ── 3. Billing events audit log ───────────────────────────────
CREATE TABLE IF NOT EXISTS billing_events (
  id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  organization_id UUID REFERENCES organizations(id) ON DELETE SET NULL,
  event_type      VARCHAR(100) NOT NULL,   -- e.g. 'subscription.created', 'payment.succeeded'
  stripe_event_id VARCHAR(255) UNIQUE,     -- idempotency: prevents duplicate processing
  payload         JSONB        NOT NULL DEFAULT '{}',
  processed_at    TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
  error           TEXT                     -- set if webhook processing failed
);

CREATE INDEX idx_billing_events_org  ON billing_events(organization_id);
CREATE INDEX idx_billing_events_type ON billing_events(event_type);
CREATE INDEX idx_billing_events_ts   ON billing_events(processed_at DESC);

COMMENT ON TABLE billing_events IS
  'Immutable audit log of all Stripe webhook events. stripe_event_id prevents duplicate processing.';

-- ── 4. Plan limits reference table ───────────────────────────
CREATE TABLE IF NOT EXISTS billing_plans (
  plan         billing_plan PRIMARY KEY,
  display_name VARCHAR(100) NOT NULL,
  seat_limit   INTEGER      NOT NULL,
  price_monthly_usd NUMERIC(10,2),
  price_yearly_usd  NUMERIC(10,2),
  stripe_monthly_price_id VARCHAR(255),
  stripe_yearly_price_id  VARCHAR(255),
  features     JSONB NOT NULL DEFAULT '[]',
  created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Seed plan definitions
INSERT INTO billing_plans (plan, display_name, seat_limit, price_monthly_usd, price_yearly_usd, features) VALUES
  ('trial',        'Trial',        5,    0,     0,     '["5 users", "Core CMMS", "30-day trial"]'),
  ('starter',      'Starter',      25,   199,   1990,  '["25 users", "Core CMMS", "PM Schedules", "CSV Import", "Email support"]'),
  ('professional', 'Professional', 100,  599,   5990,  '["100 users", "All Starter features", "IoT Integration", "Advanced Analytics", "API Access", "PDF Reports", "Priority support"]'),
  ('enterprise',   'Enterprise',   9999, NULL,  NULL,  '["Unlimited users", "All Professional features", "Custom SSO", "SLA guarantee", "Dedicated CSM", "Custom integrations"]')
ON CONFLICT (plan) DO NOTHING;

COMMENT ON TABLE billing_plans IS 'Plan definitions and pricing. Update stripe_*_price_id with actual Stripe Price IDs.';
