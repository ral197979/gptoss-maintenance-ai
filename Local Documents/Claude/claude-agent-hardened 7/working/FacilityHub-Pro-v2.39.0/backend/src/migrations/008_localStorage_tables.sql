-- ============================================================
-- Migration 008: Server-backed storage for localStorage components
-- MED-02 FIX: Six v2.38.0 components persisted data in browser
-- localStorage only. This migration adds server-side tables for
-- the three components that lack any backend table.
--
-- Components already backed by DB tables (need frontend wiring only):
--   - WOChecklist       → wo_checklist_items (migration 001)
--   - PMJobPlan         → pm_job_plans (migration 002)
--   - IoTThresholds     → iot_devices.threshold_min/max (migration 001)
--
-- Components needing new tables (this migration):
--   - AssetDocuments    → asset_documents
--   - InventoryUsageLog → inventory_usage_logs
--   - KeyHistory        → key_checkout_log
-- ============================================================

-- 1. Asset Documents — file attachment metadata for assets
CREATE TABLE IF NOT EXISTS asset_documents (
  id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  asset_id        UUID NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
  file_name       VARCHAR(255) NOT NULL,
  file_type       VARCHAR(100),           -- MIME type
  file_size_bytes BIGINT,
  storage_path    TEXT,                    -- S3 key or local path
  uploaded_by     UUID REFERENCES users(id) ON DELETE SET NULL,
  notes           TEXT,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_asset_documents_asset ON asset_documents(asset_id);
CREATE INDEX IF NOT EXISTS idx_asset_documents_org   ON asset_documents(organization_id);

-- 2. Inventory Usage Logs — consumption tracking per inventory item
CREATE TABLE IF NOT EXISTS inventory_usage_logs (
  id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  inventory_id    UUID NOT NULL REFERENCES inventory(id) ON DELETE CASCADE,
  organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
  quantity_used   INTEGER NOT NULL,
  reason          VARCHAR(255),
  work_order_id   UUID REFERENCES work_orders(id) ON DELETE SET NULL,
  logged_by       UUID REFERENCES users(id) ON DELETE SET NULL,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_inv_usage_inventory ON inventory_usage_logs(inventory_id);
CREATE INDEX IF NOT EXISTS idx_inv_usage_org       ON inventory_usage_logs(organization_id);

-- 3. Key Checkout Log — audit trail for key checkout/return events
CREATE TABLE IF NOT EXISTS key_checkout_log (
  id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  key_id          UUID NOT NULL REFERENCES keys_inventory(id) ON DELETE CASCADE,
  organization_id UUID NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
  action          VARCHAR(20) NOT NULL CHECK (action IN ('checkout', 'return')),
  user_id         UUID REFERENCES users(id) ON DELETE SET NULL,
  performed_by    UUID REFERENCES users(id) ON DELETE SET NULL,
  notes           TEXT,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_key_checkout_key ON key_checkout_log(key_id);
CREATE INDEX IF NOT EXISTS idx_key_checkout_org ON key_checkout_log(organization_id);

-- 4. Enhance pm_job_plans with step_type column (frontend added task/safety/tool/part types)
DO $$ BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM information_schema.columns
    WHERE table_name = 'pm_job_plans' AND column_name = 'step_type'
  ) THEN
    ALTER TABLE pm_job_plans ADD COLUMN step_type VARCHAR(20) DEFAULT 'task'
      CHECK (step_type IN ('task', 'safety', 'tool', 'part'));
  END IF;
END $$;
