-- ============================================================
-- FacilityHub Pro — Initial Database Schema
-- Migration: 001_initial_schema.sql
-- Runs automatically via docker-entrypoint-initdb.d
-- ============================================================

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_trgm"; -- for fast text search

-- ============================================================
-- ENUMS
-- ============================================================
CREATE TYPE asset_status AS ENUM ('operational', 'maintenance', 'out-of-service');
CREATE TYPE asset_condition AS ENUM ('excellent', 'good', 'fair', 'poor');
CREATE TYPE wo_type AS ENUM ('preventive', 'corrective', 'inspection', 'emergency', 'project');
CREATE TYPE wo_priority AS ENUM ('low', 'medium', 'high', 'emergency');
CREATE TYPE wo_status AS ENUM ('open', 'assigned', 'in-progress', 'on-hold', 'completed', 'closed');
CREATE TYPE po_status AS ENUM ('draft', 'pending-approval', 'approved', 'ordered', 'received', 'invoiced', 'paid', 'closed');
CREATE TYPE compliance_status AS ENUM ('completed', 'pending', 'overdue');
CREATE TYPE key_status AS ENUM ('available', 'checked-out', 'lost');
CREATE TYPE user_role AS ENUM ('admin', 'facility_manager', 'operations_manager', 'technician', 'viewer');
CREATE TYPE iot_protocol AS ENUM ('MQTT', 'Modbus', 'BACnet', 'OPC-UA');
CREATE TYPE iot_status AS ENUM ('online', 'offline', 'warning');
CREATE TYPE sr_status AS ENUM ('new', 'assigned', 'in-progress', 'resolved', 'closed');
CREATE TYPE audit_action AS ENUM ('create', 'edit', 'delete', 'view', 'login', 'logout', 'export', 'approve', 'reject');

-- ============================================================
-- CORE TABLES
-- ============================================================

CREATE TABLE users (
  id            UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  name          VARCHAR(100) NOT NULL,
  email         VARCHAR(255) UNIQUE NOT NULL,
  password_hash VARCHAR(255) NOT NULL,
  role          user_role NOT NULL DEFAULT 'viewer',
  is_active     BOOLEAN NOT NULL DEFAULT true,
  last_login    TIMESTAMPTZ,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE refresh_tokens (
  id         UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  user_id    UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  token_hash VARCHAR(255) NOT NULL,
  expires_at TIMESTAMPTZ NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
-- Index required: every token refresh does a lookup by hash; without this
-- the table is full-scanned on every request.
CREATE INDEX idx_refresh_tokens_hash ON refresh_tokens(token_hash);

CREATE TABLE buildings (
  id         UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  name       VARCHAR(100) NOT NULL,
  address    VARCHAR(255),
  city       VARCHAR(100),
  state      VARCHAR(50),
  zip        VARCHAR(20),
  sqft       INTEGER,
  floors     INTEGER,
  type       VARCHAR(50),
  year_built INTEGER,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE assets (
  id                  UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  asset_tag           VARCHAR(50) UNIQUE NOT NULL,
  name                VARCHAR(200) NOT NULL,
  category            VARCHAR(100),
  building_id         UUID REFERENCES buildings(id) ON DELETE SET NULL,
  location            VARCHAR(200),
  manufacturer        VARCHAR(100),
  model               VARCHAR(100),
  serial_number       VARCHAR(100),
  install_date        DATE,
  condition           asset_condition DEFAULT 'good',
  status              asset_status DEFAULT 'operational',
  purchase_cost       NUMERIC(12,2),
  criticality_score   INTEGER CHECK (criticality_score BETWEEN 0 AND 100),
  health_score        INTEGER CHECK (health_score BETWEEN 0 AND 100) DEFAULT 100,
  mtbf                INTEGER, -- hours
  last_maintenance    DATE,
  next_maintenance    DATE,
  total_cost          NUMERIC(12,2) DEFAULT 0,
  failure_probability INTEGER CHECK (failure_probability BETWEEN 0 AND 100) DEFAULT 0,
  rul                 INTEGER, -- remaining useful life in hours
  notes               TEXT,
  created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_assets_building ON assets(building_id);
CREATE INDEX idx_assets_status ON assets(status);
CREATE INDEX idx_assets_category ON assets(category);
CREATE INDEX idx_assets_tag_trgm ON assets USING gin(asset_tag gin_trgm_ops);
CREATE INDEX idx_assets_name_trgm ON assets USING gin(name gin_trgm_ops);

CREATE TABLE work_orders (
  id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  wo_number       VARCHAR(30) UNIQUE NOT NULL,
  title           VARCHAR(255) NOT NULL,
  description     TEXT,
  asset_id        UUID REFERENCES assets(id) ON DELETE SET NULL,
  building_id     UUID REFERENCES buildings(id) ON DELETE SET NULL,
  location        VARCHAR(200),
  type            wo_type NOT NULL DEFAULT 'corrective',
  priority        wo_priority NOT NULL DEFAULT 'medium',
  status          wo_status NOT NULL DEFAULT 'open',
  assigned_to_id  UUID REFERENCES users(id) ON DELETE SET NULL,
  created_by_id   UUID REFERENCES users(id) ON DELETE SET NULL,
  due_date        DATE,
  completed_date  TIMESTAMPTZ,
  estimated_hours NUMERIC(5,1),
  actual_hours    NUMERIC(5,1),
  labor_cost      NUMERIC(10,2),
  parts_cost      NUMERIC(10,2),
  notes           TEXT,
  created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_wo_asset ON work_orders(asset_id);
CREATE INDEX idx_wo_building ON work_orders(building_id);
CREATE INDEX idx_wo_status ON work_orders(status);
CREATE INDEX idx_wo_priority ON work_orders(priority);
CREATE INDEX idx_wo_assigned ON work_orders(assigned_to_id);
CREATE INDEX idx_wo_due_date ON work_orders(due_date);
CREATE INDEX idx_wo_number_trgm ON work_orders USING gin(wo_number gin_trgm_ops);
CREATE INDEX idx_wo_title_trgm ON work_orders USING gin(title gin_trgm_ops);

CREATE TABLE wo_checklist_items (
  id           UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  work_order_id UUID NOT NULL REFERENCES work_orders(id) ON DELETE CASCADE,
  item         VARCHAR(255) NOT NULL,
  done         BOOLEAN DEFAULT false,
  sort_order   INTEGER DEFAULT 0
);

CREATE TABLE inventory (
  id            UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  part_number   VARCHAR(100) UNIQUE NOT NULL,
  name          VARCHAR(200) NOT NULL,
  description   TEXT,
  category      VARCHAR(100),
  manufacturer  VARCHAR(100),
  quantity      INTEGER NOT NULL DEFAULT 0,
  min_quantity  INTEGER DEFAULT 10,
  max_quantity  INTEGER DEFAULT 100,
  unit_cost     NUMERIC(10,2),
  location      VARCHAR(200),
  building_id   UUID REFERENCES buildings(id) ON DELETE SET NULL,
  uom           VARCHAR(20) DEFAULT 'Each',
  reorder_point INTEGER DEFAULT 15,
  lead_time_days INTEGER DEFAULT 7,
  last_ordered  DATE,
  supplier      VARCHAR(100),
  usage_rate    NUMERIC(5,1) DEFAULT 1,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_inventory_building ON inventory(building_id);
CREATE INDEX idx_inventory_category ON inventory(category);
CREATE INDEX idx_inventory_low_stock ON inventory(quantity, reorder_point);
CREATE INDEX idx_inventory_pn_trgm ON inventory USING gin(part_number gin_trgm_ops);
CREATE INDEX idx_inventory_name_trgm ON inventory USING gin(name gin_trgm_ops);

CREATE TABLE vendors (
  id               UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  name             VARCHAR(200) NOT NULL,
  contact_name     VARCHAR(100),
  email            VARCHAR(255),
  phone            VARCHAR(30),
  address          VARCHAR(255),
  city             VARCHAR(100),
  state            VARCHAR(50),
  specialty        VARCHAR(100),
  rating           NUMERIC(3,1) CHECK (rating BETWEEN 0 AND 5),
  response_time    NUMERIC(5,1), -- hours
  completion_rate  INTEGER CHECK (completion_rate BETWEEN 0 AND 100),
  is_active        BOOLEAN DEFAULT true,
  certifications   TEXT[], -- array of cert strings
  insurance_expiry DATE,
  total_contracts  INTEGER DEFAULT 0,
  total_spend      NUMERIC(12,2) DEFAULT 0,
  on_time_rate     INTEGER CHECK (on_time_rate BETWEEN 0 AND 100),
  quality_score    INTEGER CHECK (quality_score BETWEEN 0 AND 100),
  created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE purchase_orders (
  id                UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  po_number         VARCHAR(30) UNIQUE NOT NULL,
  vendor_id         UUID REFERENCES vendors(id) ON DELETE SET NULL,
  title             VARCHAR(255),
  status            po_status DEFAULT 'draft',
  total_amount      NUMERIC(12,2),
  created_date      DATE DEFAULT CURRENT_DATE,
  requester_id      UUID REFERENCES users(id) ON DELETE SET NULL,
  approver_id       UUID REFERENCES users(id) ON DELETE SET NULL,
  expected_delivery DATE,
  notes             TEXT,
  created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE service_requests (
  id             UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  sr_number      VARCHAR(30) UNIQUE NOT NULL,
  title          VARCHAR(255) NOT NULL,
  description    TEXT,
  submitted_by   VARCHAR(100),
  building_id    UUID REFERENCES buildings(id) ON DELETE SET NULL,
  location       VARCHAR(200),
  priority       wo_priority DEFAULT 'medium',
  status         sr_status DEFAULT 'new',
  assigned_to_id UUID REFERENCES users(id) ON DELETE SET NULL,
  linked_wo_id   UUID REFERENCES work_orders(id) ON DELETE SET NULL,
  created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE pm_schedules (
  id               UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  name             VARCHAR(255) NOT NULL,
  asset_id         UUID REFERENCES assets(id) ON DELETE CASCADE,
  trigger_type     VARCHAR(20) CHECK (trigger_type IN ('time','meter','condition')),
  frequency        VARCHAR(10), -- e.g. '30d', '90d'
  meter_type       VARCHAR(50),
  meter_threshold  INTEGER,
  condition_rule   TEXT,
  last_triggered   DATE,
  next_due         DATE,
  assigned_to_id   UUID REFERENCES users(id) ON DELETE SET NULL,
  estimated_hours  NUMERIC(4,1),
  compliance       INTEGER CHECK (compliance BETWEEN 0 AND 100),
  status           VARCHAR(20) DEFAULT 'active',
  wo_generated     INTEGER DEFAULT 0,
  created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE compliance_checklists (
  id                UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  regulation        VARCHAR(100) NOT NULL,
  building_id       UUID REFERENCES buildings(id) ON DELETE SET NULL,
  name              VARCHAR(255) NOT NULL,
  frequency         VARCHAR(30),
  last_inspection   DATE,
  next_inspection   DATE,
  status            compliance_status DEFAULT 'pending',
  score             INTEGER CHECK (score BETWEEN 0 AND 100),
  inspector_id      UUID REFERENCES users(id) ON DELETE SET NULL,
  findings          INTEGER DEFAULT 0,
  items             INTEGER DEFAULT 0,
  completed_items   INTEGER DEFAULT 0,
  created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE keys_inventory (
  id               UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  key_id           VARCHAR(30) UNIQUE NOT NULL,
  description      VARCHAR(255),
  type             VARCHAR(50),
  building_id      UUID REFERENCES buildings(id) ON DELETE SET NULL,
  status           key_status DEFAULT 'available',
  checked_out_to   UUID REFERENCES users(id) ON DELETE SET NULL,
  checked_out_date DATE,
  total_copies     INTEGER DEFAULT 1,
  access_level     VARCHAR(50),
  created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE warranties (
  id           UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  asset_id     UUID NOT NULL REFERENCES assets(id) ON DELETE CASCADE,
  vendor_id    UUID REFERENCES vendors(id) ON DELETE SET NULL,
  type         VARCHAR(50),
  coverage     VARCHAR(100),
  start_date   DATE,
  end_date     DATE,
  status       VARCHAR(20) DEFAULT 'active',
  cost         NUMERIC(10,2) DEFAULT 0,
  days_remaining INTEGER GENERATED ALWAYS AS (
    GREATEST(0, (end_date - CURRENT_DATE)::integer)
  ) STORED,
  created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE iot_devices (
  id               UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  device_id        VARCHAR(50) UNIQUE NOT NULL,
  name             VARCHAR(200) NOT NULL,
  type             VARCHAR(50),
  protocol         iot_protocol,
  asset_id         UUID REFERENCES assets(id) ON DELETE SET NULL,
  building_id      UUID REFERENCES buildings(id) ON DELETE SET NULL,
  location         VARCHAR(200),
  status           iot_status DEFAULT 'online',
  last_reading     NUMERIC(10,2),
  unit             VARCHAR(20),
  threshold_high   NUMERIC(10,2),
  threshold_low    NUMERIC(10,2),
  last_seen        TIMESTAMPTZ,
  battery_level    INTEGER CHECK (battery_level BETWEEN 0 AND 100),
  signal_strength  INTEGER,
  alert_count      INTEGER DEFAULT 0,
  created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE iot_readings (
  id           BIGSERIAL PRIMARY KEY,
  device_id    UUID NOT NULL REFERENCES iot_devices(id) ON DELETE CASCADE,
  value        NUMERIC(12,4) NOT NULL,
  unit         VARCHAR(20),
  recorded_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Partition iot_readings by month for scale
CREATE INDEX idx_iot_readings_device_time ON iot_readings(device_id, recorded_at DESC);

CREATE TABLE audit_log (
  id         UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  user_id    UUID REFERENCES users(id) ON DELETE SET NULL,
  user_name  VARCHAR(100),
  user_role  user_role,
  action     audit_action NOT NULL,
  module     VARCHAR(100) NOT NULL,
  entity_id  UUID,
  details    TEXT,
  ip_address INET,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_audit_user ON audit_log(user_id);
CREATE INDEX idx_audit_module ON audit_log(module);
CREATE INDEX idx_audit_created ON audit_log(created_at DESC);

-- ============================================================
-- SEQUENCES for human-readable IDs
-- ============================================================
CREATE SEQUENCE wo_number_seq START 1;
CREATE SEQUENCE po_number_seq START 1;
CREATE SEQUENCE sr_number_seq START 1;

-- ============================================================
-- UPDATED_AT trigger function
-- ============================================================
CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
  NEW.updated_at = NOW();
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Apply trigger to all relevant tables
DO $$
DECLARE
  t TEXT;
BEGIN
  FOREACH t IN ARRAY ARRAY['users','buildings','assets','work_orders','inventory',
    'vendors','purchase_orders','service_requests','pm_schedules',
    'compliance_checklists','keys_inventory','warranties','iot_devices']
  LOOP
    EXECUTE format(
      'CREATE TRIGGER trg_%I_updated_at BEFORE UPDATE ON %I
       FOR EACH ROW EXECUTE FUNCTION set_updated_at()', t, t
    );
  END LOOP;
END;
$$;
