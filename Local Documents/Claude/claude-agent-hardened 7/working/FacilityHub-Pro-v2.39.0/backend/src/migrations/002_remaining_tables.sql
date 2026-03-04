-- ============================================================
-- FacilityHub Pro — Migration 002: Remaining Tables
-- ============================================================

CREATE TYPE lease_type AS ENUM ('Operating','Finance','Ground');
CREATE TYPE lease_status AS ENUM ('active','expired','terminated');
CREATE TYPE po_line_status AS ENUM ('pending','received','cancelled');

CREATE TABLE pm_job_plans (
  id            UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  pm_schedule_id UUID NOT NULL REFERENCES pm_schedules(id) ON DELETE CASCADE,
  task          VARCHAR(255) NOT NULL,
  est_minutes   INTEGER DEFAULT 30,
  sort_order    INTEGER DEFAULT 0
);

CREATE TABLE po_line_items (
  id               UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  purchase_order_id UUID NOT NULL REFERENCES purchase_orders(id) ON DELETE CASCADE,
  inventory_id     UUID REFERENCES inventory(id) ON DELETE SET NULL,
  description      VARCHAR(255) NOT NULL,
  quantity         INTEGER NOT NULL DEFAULT 1,
  unit_cost        NUMERIC(10,2),
  total_cost       NUMERIC(10,2) GENERATED ALWAYS AS (quantity * unit_cost) STORED,
  status           po_line_status DEFAULT 'pending',
  received_qty     INTEGER DEFAULT 0
);

CREATE TABLE energy_meters (
  id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  building_id UUID REFERENCES buildings(id) ON DELETE CASCADE,
  name        VARCHAR(200) NOT NULL,
  type        VARCHAR(50) NOT NULL, -- electric, gas, water, steam
  unit        VARCHAR(20) DEFAULT 'kWh',
  created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE energy_readings (
  id          BIGSERIAL PRIMARY KEY,
  meter_id    UUID NOT NULL REFERENCES energy_meters(id) ON DELETE CASCADE,
  value       NUMERIC(12,2) NOT NULL,
  cost        NUMERIC(10,2),
  period_start DATE NOT NULL,
  period_end   DATE NOT NULL,
  created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_energy_readings_meter ON energy_readings(meter_id, period_start DESC);

CREATE TABLE leases (
  id             UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  lease_number   VARCHAR(30) UNIQUE NOT NULL,
  building_id    UUID REFERENCES buildings(id) ON DELETE SET NULL,
  tenant         VARCHAR(200) NOT NULL,
  type           lease_type DEFAULT 'Operating',
  start_date     DATE NOT NULL,
  end_date       DATE NOT NULL,
  monthly_rent   NUMERIC(12,2),
  sqft           INTEGER,
  status         lease_status DEFAULT 'active',
  renewal_option BOOLEAN DEFAULT false,
  escalation     VARCHAR(50),
  rou_asset      NUMERIC(12,2),
  lease_liability NUMERIC(12,2),
  notes          TEXT,
  created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE lease_critical_dates (
  id        UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  lease_id  UUID NOT NULL REFERENCES leases(id) ON DELETE CASCADE,
  type      VARCHAR(100),
  date      DATE,
  notes     TEXT
);

CREATE TABLE capital_projects (
  id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  name            VARCHAR(255) NOT NULL,
  description     TEXT,
  building_id     UUID REFERENCES buildings(id) ON DELETE SET NULL,
  category        VARCHAR(100),
  status          VARCHAR(50) DEFAULT 'planning',
  priority        VARCHAR(20) DEFAULT 'medium',
  budget          NUMERIC(12,2),
  spent           NUMERIC(12,2) DEFAULT 0,
  start_date      DATE,
  end_date        DATE,
  progress        INTEGER CHECK (progress BETWEEN 0 AND 100) DEFAULT 0,
  assigned_to_id  UUID REFERENCES users(id) ON DELETE SET NULL,
  roi             NUMERIC(5,1),
  risk_level      VARCHAR(20) DEFAULT 'low',
  created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE notifications (
  id          UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
  user_id     UUID REFERENCES users(id) ON DELETE CASCADE,
  title       VARCHAR(255) NOT NULL,
  message     TEXT,
  type        VARCHAR(30) DEFAULT 'info',
  module      VARCHAR(100),
  entity_id   UUID,
  is_read     BOOLEAN DEFAULT false,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_notif_user ON notifications(user_id, is_read, created_at DESC);

-- Lease sequence
CREATE SEQUENCE lease_number_seq START 1;

-- Capital project updated_at trigger
CREATE TRIGGER trg_capital_projects_updated_at BEFORE UPDATE ON capital_projects
  FOR EACH ROW EXECUTE FUNCTION set_updated_at();
CREATE TRIGGER trg_leases_updated_at BEFORE UPDATE ON leases
  FOR EACH ROW EXECUTE FUNCTION set_updated_at();
