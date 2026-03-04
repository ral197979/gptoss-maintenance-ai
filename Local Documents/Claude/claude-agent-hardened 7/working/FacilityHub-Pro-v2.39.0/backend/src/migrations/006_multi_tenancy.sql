-- ============================================================
-- Migration 006: Multi-Tenancy — Organizations & Tenant Isolation
-- ============================================================
-- Adds `organizations` table and `organization_id` FK to all
-- data tables. Existing single-tenant data is migrated to a
-- default "Default Organization" record.
--
-- After this migration, ALL queries must include:
--   WHERE table.organization_id = $N
-- The requireOrg() middleware enforces this at the API layer.
-- ============================================================

-- ── 1. Organizations table ────────────────────────────────────
CREATE TABLE IF NOT EXISTS organizations (
  id               UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  name             VARCHAR(200) NOT NULL,
  slug             VARCHAR(100) UNIQUE NOT NULL,
  plan             VARCHAR(50)  NOT NULL DEFAULT 'trial',  -- trial | starter | professional | enterprise
  seat_limit       INTEGER      NOT NULL DEFAULT 5,
  is_active        BOOLEAN      NOT NULL DEFAULT true,
  trial_ends_at    TIMESTAMPTZ,
  subscription_id  VARCHAR(255),         -- external billing provider ID (e.g. Stripe subscription ID)
  billing_email    VARCHAR(255),
  settings         JSONB        NOT NULL DEFAULT '{}',
  created_at       TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
  updated_at       TIMESTAMPTZ  NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_organizations_slug     ON organizations(slug);
CREATE INDEX idx_organizations_active   ON organizations(is_active) WHERE is_active = true;
CREATE INDEX idx_organizations_plan     ON organizations(plan);

COMMENT ON TABLE organizations IS
  'Top-level tenant entity. Every user and data record belongs to exactly one organization.';
COMMENT ON COLUMN organizations.plan IS
  'Subscription plan: trial (5 seats, 30d), starter (25 seats), professional (100 seats), enterprise (unlimited).';
COMMENT ON COLUMN organizations.seat_limit IS
  'Maximum number of active users allowed. Enforced at user-invite time.';

-- ── 2. Seed: migrate existing data to a default organization ──
-- This ensures the database is valid immediately after migration
-- on existing single-tenant installations.
INSERT INTO organizations (id, name, slug, plan, seat_limit)
VALUES (
  '00000000-0000-0000-0000-000000000001',
  'Default Organization',
  'default',
  'enterprise',
  9999
) ON CONFLICT (id) DO NOTHING;

-- ── 3. Add organization_id to users ──────────────────────────
ALTER TABLE users
  ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id) ON DELETE CASCADE;

-- Back-fill existing users
UPDATE users SET organization_id = '00000000-0000-0000-0000-000000000001'
  WHERE organization_id IS NULL;

-- Make non-nullable now that all rows are filled
ALTER TABLE users
  ALTER COLUMN organization_id SET NOT NULL;

CREATE INDEX IF NOT EXISTS idx_users_org ON users(organization_id);

-- ── 4. Add organization_id to all data tables ─────────────────
-- Pattern: ADD COLUMN → back-fill → NOT NULL constraint

-- buildings
ALTER TABLE buildings
  ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id) ON DELETE CASCADE;
UPDATE buildings SET organization_id = '00000000-0000-0000-0000-000000000001' WHERE organization_id IS NULL;
ALTER TABLE buildings ALTER COLUMN organization_id SET NOT NULL;
CREATE INDEX IF NOT EXISTS idx_buildings_org ON buildings(organization_id);

-- assets
ALTER TABLE assets
  ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id) ON DELETE CASCADE;
UPDATE assets SET organization_id = '00000000-0000-0000-0000-000000000001' WHERE organization_id IS NULL;
ALTER TABLE assets ALTER COLUMN organization_id SET NOT NULL;
CREATE INDEX IF NOT EXISTS idx_assets_org ON assets(organization_id);

-- work_orders
ALTER TABLE work_orders
  ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id) ON DELETE CASCADE;
UPDATE work_orders SET organization_id = '00000000-0000-0000-0000-000000000001' WHERE organization_id IS NULL;
ALTER TABLE work_orders ALTER COLUMN organization_id SET NOT NULL;
CREATE INDEX IF NOT EXISTS idx_wo_org ON work_orders(organization_id);

-- inventory
ALTER TABLE inventory
  ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id) ON DELETE CASCADE;
UPDATE inventory SET organization_id = '00000000-0000-0000-0000-000000000001' WHERE organization_id IS NULL;
ALTER TABLE inventory ALTER COLUMN organization_id SET NOT NULL;
CREATE INDEX IF NOT EXISTS idx_inventory_org ON inventory(organization_id);

-- vendors
ALTER TABLE vendors
  ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id) ON DELETE CASCADE;
UPDATE vendors SET organization_id = '00000000-0000-0000-0000-000000000001' WHERE organization_id IS NULL;
ALTER TABLE vendors ALTER COLUMN organization_id SET NOT NULL;
CREATE INDEX IF NOT EXISTS idx_vendors_org ON vendors(organization_id);

-- service_requests
ALTER TABLE service_requests
  ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id) ON DELETE CASCADE;
UPDATE service_requests SET organization_id = '00000000-0000-0000-0000-000000000001' WHERE organization_id IS NULL;
ALTER TABLE service_requests ALTER COLUMN organization_id SET NOT NULL;
CREATE INDEX IF NOT EXISTS idx_sr_org ON service_requests(organization_id);

-- compliance_checklists
ALTER TABLE compliance_checklists
  ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id) ON DELETE CASCADE;
UPDATE compliance_checklists SET organization_id = '00000000-0000-0000-0000-000000000001' WHERE organization_id IS NULL;
ALTER TABLE compliance_checklists ALTER COLUMN organization_id SET NOT NULL;
CREATE INDEX IF NOT EXISTS idx_compliance_org ON compliance_checklists(organization_id);

-- pm_schedules
ALTER TABLE pm_schedules
  ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id) ON DELETE CASCADE;
UPDATE pm_schedules SET organization_id = '00000000-0000-0000-0000-000000000001' WHERE organization_id IS NULL;
ALTER TABLE pm_schedules ALTER COLUMN organization_id SET NOT NULL;
CREATE INDEX IF NOT EXISTS idx_pm_org ON pm_schedules(organization_id);

-- iot_devices
ALTER TABLE iot_devices
  ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id) ON DELETE CASCADE;
UPDATE iot_devices SET organization_id = '00000000-0000-0000-0000-000000000001' WHERE organization_id IS NULL;
ALTER TABLE iot_devices ALTER COLUMN organization_id SET NOT NULL;
CREATE INDEX IF NOT EXISTS idx_iot_org ON iot_devices(organization_id);

-- warranties
ALTER TABLE warranties
  ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id) ON DELETE CASCADE;
UPDATE warranties SET organization_id = '00000000-0000-0000-0000-000000000001' WHERE organization_id IS NULL;
ALTER TABLE warranties ALTER COLUMN organization_id SET NOT NULL;
CREATE INDEX IF NOT EXISTS idx_warranties_org ON warranties(organization_id);

-- leases
ALTER TABLE leases
  ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id) ON DELETE CASCADE;
UPDATE leases SET organization_id = '00000000-0000-0000-0000-000000000001' WHERE organization_id IS NULL;
ALTER TABLE leases ALTER COLUMN organization_id SET NOT NULL;
CREATE INDEX IF NOT EXISTS idx_leases_org ON leases(organization_id);

-- capital_projects (if exists)
DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'capital_projects') THEN
    ALTER TABLE capital_projects ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id) ON DELETE CASCADE;
    UPDATE capital_projects SET organization_id = '00000000-0000-0000-0000-000000000001' WHERE organization_id IS NULL;
    ALTER TABLE capital_projects ALTER COLUMN organization_id SET NOT NULL;
    CREATE INDEX IF NOT EXISTS idx_capital_org ON capital_projects(organization_id);
  END IF;
END $$;

-- purchase_orders
ALTER TABLE purchase_orders
  ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id) ON DELETE CASCADE;
UPDATE purchase_orders SET organization_id = '00000000-0000-0000-0000-000000000001' WHERE organization_id IS NULL;
ALTER TABLE purchase_orders ALTER COLUMN organization_id SET NOT NULL;
CREATE INDEX IF NOT EXISTS idx_po_org ON purchase_orders(organization_id);

-- audit_log — add org_id for cross-org superadmin queries
ALTER TABLE audit_log
  ADD COLUMN IF NOT EXISTS organization_id UUID REFERENCES organizations(id) ON DELETE SET NULL;
UPDATE audit_log SET organization_id = '00000000-0000-0000-0000-000000000001' WHERE organization_id IS NULL;
CREATE INDEX IF NOT EXISTS idx_audit_org ON audit_log(organization_id);

-- ── 5. Organization invitations table ────────────────────────
CREATE TABLE IF NOT EXISTS organization_invitations (
  id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
  email           VARCHAR(255) NOT NULL,
  role            user_role NOT NULL DEFAULT 'technician',
  token_hash      VARCHAR(255) NOT NULL,
  invited_by      UUID REFERENCES users(id) ON DELETE SET NULL,
  accepted_at     TIMESTAMPTZ,
  expires_at      TIMESTAMPTZ NOT NULL DEFAULT (NOW() + INTERVAL '7 days'),
  created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_invites_org   ON organization_invitations(organization_id);
CREATE INDEX idx_invites_email ON organization_invitations(email);
CREATE INDEX idx_invites_token ON organization_invitations(token_hash);

COMMENT ON TABLE organization_invitations IS
  'Pending user invitations. Token is emailed; hashed here. Expires in 7 days.';

-- ── 6. Row-Level Security (RLS) — optional but recommended ───
-- Enable RLS on the highest-sensitivity tables.
-- The application layer (requireOrg middleware) is the primary
-- isolation mechanism. RLS is an additional defense-in-depth layer
-- that prevents any query bypassing the middleware from leaking data.
--
-- To activate: uncomment and run after setting app.current_org_id
-- ALTER TABLE assets ENABLE ROW LEVEL SECURITY;
-- CREATE POLICY tenant_isolation ON assets
--   USING (organization_id = current_setting('app.current_org_id')::uuid);
--
-- The middleware sets: SET LOCAL app.current_org_id = '<uuid>'
-- This is opt-in because it requires the pg connection to set the
-- local GUC before every query — add to db.js transaction wrapper.

-- ── 7. Organization admin view for superadmin console ────────
CREATE OR REPLACE VIEW organization_summary AS
SELECT
  o.id,
  o.name,
  o.slug,
  o.plan,
  o.seat_limit,
  o.is_active,
  o.trial_ends_at,
  o.created_at,
  COUNT(DISTINCT u.id) FILTER (WHERE u.is_active) AS active_users,
  COUNT(DISTINCT a.id)  AS asset_count,
  COUNT(DISTINCT wo.id) AS workorder_count
FROM organizations o
LEFT JOIN users u      ON u.organization_id = o.id
LEFT JOIN assets a     ON a.organization_id = o.id
LEFT JOIN work_orders wo ON wo.organization_id = o.id
GROUP BY o.id, o.name, o.slug, o.plan, o.seat_limit, o.is_active, o.trial_ends_at, o.created_at
ORDER BY o.created_at DESC;

COMMENT ON VIEW organization_summary IS
  'Superadmin overview: all tenants with user/asset/WO counts.';
