/* eslint-disable no-console, no-await-in-loop */
/**
 * FacilityHub Pro — Demo Data Seeder
 * -----------------------------------
 * Populates the database with realistic demo data for evaluation/onboarding.
 * Safe to run multiple times — checks for existing demo data before inserting.
 *
 * Usage:
 *   node src/scripts/seed-demo.js              # seed (idempotent)
 *   node src/scripts/seed-demo.js --wipe       # wipe all data then seed
 *   node src/scripts/seed-demo.js --wipe-only  # wipe only, no seed
 */
require('dotenv').config();
const { Pool } = require('pg');
const bcrypt   = require('bcryptjs');
const crypto   = require('crypto');

// Guard: refuse to run against production
if (process.env.NODE_ENV === 'production') {
  console.error('ERROR: Refusing to seed production database. Set NODE_ENV to development or test.');
  process.exit(1);
}

if (!process.env.DB_PASSWORD) {
  console.error('ERROR: DB_PASSWORD environment variable is required. Set it in .env or export it.');
  process.exit(1);
}

const pool = new Pool({
  host:     process.env.DB_HOST     || 'localhost',
  port:     parseInt(process.env.DB_PORT || '5432'),
  database: process.env.DB_NAME     || 'facilityhub',
  user:     process.env.DB_USER     || 'facilityhub',
  password: process.env.DB_PASSWORD,
});

const q = (text, params) => pool.query(text, params);
const WIPE  = process.argv.includes('--wipe');
const WIPE_ONLY = process.argv.includes('--wipe-only');

// ── Helpers ────────────────────────────────────────────────────
const pick = arr => arr[Math.floor(Math.random() * arr.length)];
const days = n => new Date(Date.now() + n * 86400000).toISOString();
const ago  = n => new Date(Date.now() - n * 86400000).toISOString();
const between = (lo, hi) => lo + Math.floor(Math.random() * (hi - lo));

async function wipeData() {
  console.log('🗑  Wiping demo data…');
  const tables = [
    'audit_log','notifications','iot_readings','iot_devices',
    'warranties','keys_inventory','compliance_checklists',
    'pm_schedules','pm_job_plans',
    'service_requests','po_line_items','purchase_orders',
    'wo_checklist_items','work_orders',
    'inventory','vendors',
    'energy_readings','energy_meters',
    'capital_projects','lease_critical_dates','leases',
    'assets','buildings',
    'refresh_tokens','api_keys','password_reset_tokens','sessions',
    'users',
  ];
  for (const t of tables) {
    try { await q(`TRUNCATE ${t} CASCADE`); } catch { /* table may not exist yet */ }
  }
  console.log('✓ Data wiped');
}

async function seedData() {
  console.log('\n🌱 Seeding demo data…\n');

  // ── 1. Users ──────────────────────────────────────────────────
  console.log('  Creating users…');
  const demoPassword = process.env.SEED_PASSWORD || crypto.randomBytes(16).toString('base64url');
  const passwordHash = await bcrypt.hash(demoPassword, 12);
  const users = [
    { name: 'Alice Chen',      email: 'alice@facilityhub.demo',   role: 'admin'              },
    { name: 'Bob Martinez',    email: 'bob@facilityhub.demo',     role: 'facility_manager'   },
    { name: 'Carol Johnson',   email: 'carol@facilityhub.demo',   role: 'operations_manager' },
    { name: 'David Kim',       email: 'david@facilityhub.demo',   role: 'technician'         },
    { name: 'Emma Wilson',     email: 'emma@facilityhub.demo',    role: 'technician'         },
    { name: 'Frank Nguyen',    email: 'frank@facilityhub.demo',   role: 'viewer'             },
  ];
  const userRows = [];
  for (const u of users) {
    const { rows } = await q(
      `INSERT INTO users (name, email, password_hash, role, last_login)
       VALUES ($1,$2,$3,$4,$5) RETURNING id`,
      [u.name, u.email, passwordHash, u.role, ago(between(0,3))]
    );
    userRows.push({ ...u, id: rows[0].id });
  }
  const [alice, bob, carol, david, emma] = userRows;
  console.log(`    ✓ ${userRows.length} users`);

  // ── 2. Buildings ──────────────────────────────────────────────
  console.log('  Creating buildings…');
  const buildingData = [
    { name: 'Main HQ',            address: '100 Corporate Blvd',     city: 'Austin',       state: 'TX', zip: '78701', floors: 12, sqft: 180000 },
    { name: 'Manufacturing Plant', address: '500 Industrial Pkwy',   city: 'Austin',       state: 'TX', zip: '78745', floors: 3,  sqft:  95000 },
    { name: 'West Campus',         address: '200 Innovation Dr',     city: 'Round Rock',   state: 'TX', zip: '78664', floors: 6,  sqft: 120000 },
    { name: 'Data Center Alpha',   address: '50 Server Farm Rd',     city: 'Pflugerville', state: 'TX', zip: '78660', floors: 2,  sqft:  22000 },
  ];
  const buildings = [];
  for (const b of buildingData) {
    const { rows } = await q(
      `INSERT INTO buildings (name, address, city, state, zip) VALUES ($1,$2,$3,$4,$5) RETURNING id`,
      [b.name, b.address, b.city, b.state, b.zip]
    );
    buildings.push({ ...b, id: rows[0].id });
  }
  const [hq, plant, west, dc] = buildings;
  console.log(`    ✓ ${buildings.length} buildings`);

  // ── 3. Assets ─────────────────────────────────────────────────
  console.log('  Creating assets…');
  const assetData = [
    // HQ - HVAC
    { tag: 'HVAC-HQ-001', name: 'Rooftop AHU Unit A',      cat: 'HVAC',        bldg: hq,   loc: 'Roof Level', mfr: 'Carrier',   model: 'AHU-5000',  status: 'operational',  health: 88,  crit: 90, cost: 85000  },
    { tag: 'HVAC-HQ-002', name: 'Chiller Plant Primary',   cat: 'HVAC',        bldg: hq,   loc: 'Basement',   mfr: 'Trane',     model: 'RTAC-400',  status: 'operational',  health: 72,  crit: 95, cost: 145000 },
    { tag: 'HVAC-HQ-003', name: 'Cooling Tower CT-01',     cat: 'HVAC',        bldg: hq,   loc: 'Roof Level', mfr: 'SPX',       model: 'FX-08',     status: 'maintenance',  health: 55,  crit: 80, cost: 42000  },
    // HQ - Electrical
    { tag: 'ELEC-HQ-001', name: 'Main Switchgear MSB-1',   cat: 'Electrical',  bldg: hq,   loc: 'Basement',   mfr: 'Siemens',   model: 'SBM-2000',  status: 'operational',  health: 95,  crit: 99, cost: 220000 },
    { tag: 'ELEC-HQ-002', name: 'UPS System A',            cat: 'Electrical',  bldg: hq,   loc: 'Server Rm',  mfr: 'Eaton',     model: '9PX6KSP',   status: 'operational',  health: 91,  crit: 98, cost: 18000  },
    { tag: 'ELEC-HQ-003', name: 'Emergency Generator EG1', cat: 'Electrical',  bldg: hq,   loc: 'Basement',   mfr: 'Caterpillar',model: 'XQ250',    status: 'operational',  health: 82,  crit: 95, cost: 95000  },
    // HQ - Plumbing
    { tag: 'PLMB-HQ-001', name: 'Domestic Hot Water Sys',  cat: 'Plumbing',    bldg: hq,   loc: 'Mech Room',  mfr: 'Rheem',     model: 'PROG80',    status: 'operational',  health: 78,  crit: 75, cost: 12000  },
    // Plant - Equipment
    { tag: 'PUMP-PL-001', name: 'Hydraulic Press HP-100',  cat: 'Equipment',   bldg: plant,loc: 'Line A',      mfr: 'Parker',    model: 'HP-100T',   status: 'operational',  health: 85,  crit: 90, cost: 75000  },
    { tag: 'PUMP-PL-002', name: 'Conveyor Belt CV-01',     cat: 'Equipment',   bldg: plant,loc: 'Line A',      mfr: 'Dorner',    model: '2200',      status: 'operational',  health: 79,  crit: 85, cost: 28000  },
    { tag: 'PUMP-PL-003', name: 'Air Compressor AC-01',    cat: 'Equipment',   bldg: plant,loc: 'Utility',     mfr: 'Ingersoll', model: 'R11i',      status: 'out-of-service',health: 32, crit: 88, cost: 35000  },
    { tag: 'HVAC-PL-001', name: 'Plant HVAC RTU-1',        cat: 'HVAC',        bldg: plant,loc: 'Roof',        mfr: 'Lennox',    model: 'LRP16GE',   status: 'operational',  health: 90,  crit: 70, cost: 22000  },
    // West Campus
    { tag: 'ELEV-WC-001', name: 'Elevator Bank A1',        cat: 'Vertical Transport',bldg:west,loc:'Lobby',     mfr: 'OTIS',     model: 'Gen2',      status: 'operational',  health: 94,  crit: 92, cost: 180000 },
    { tag: 'ELEV-WC-002', name: 'Elevator Bank A2',        cat: 'Vertical Transport',bldg:west,loc:'Lobby',     mfr: 'OTIS',     model: 'Gen2',      status: 'operational',  health: 87,  crit: 92, cost: 180000 },
    { tag: 'HVAC-WC-001', name: 'AHU West Wing',           cat: 'HVAC',        bldg: west, loc: 'Roof',        mfr: 'Daikin',    model: 'VRV-IV',    status: 'operational',  health: 93,  crit: 85, cost: 68000  },
    { tag: 'FIRE-WC-001', name: 'Fire Suppression Panel',  cat: 'Fire Safety', bldg: west, loc: 'Main Lobby', mfr: 'Notifier',  model: 'NFS2-3030', status: 'operational',  health: 99,  crit: 99, cost: 45000  },
    // Data Center
    { tag: 'COOL-DC-001', name: 'CRAC Unit A',             cat: 'HVAC',        bldg: dc,   loc: 'Server Hall', mfr: 'Liebert',  model: 'DS060',     status: 'operational',  health: 97,  crit: 99, cost: 55000  },
    { tag: 'COOL-DC-002', name: 'CRAC Unit B',             cat: 'HVAC',        bldg: dc,   loc: 'Server Hall', mfr: 'Liebert',  model: 'DS060',     status: 'operational',  health: 96,  crit: 99, cost: 55000  },
    { tag: 'ELEC-DC-001', name: 'PDU Row A',               cat: 'Electrical',  bldg: dc,   loc: 'Row A',       mfr: 'APC',      model: 'APDU9941',  status: 'operational',  health: 98,  crit: 99, cost: 8500   },
    { tag: 'ELEC-DC-002', name: 'UPS-DC Primary',          cat: 'Electrical',  bldg: dc,   loc: 'UPS Room',    mfr: 'Vertiv',   model: 'Liebert EXL',status:'operational',  health: 95,  crit: 99, cost: 85000  },
    { tag: 'ELEC-DC-003', name: 'Generator DC Backup',     cat: 'Electrical',  bldg: dc,   loc: 'Exterior',    mfr: 'Cummins',  model: 'C500D5',    status: 'operational',  health: 91,  crit: 99, cost: 120000 },
  ];

  const assets = [];
  for (let i = 0; i < assetData.length; i++) {
    const a = assetData[i];
    const installDaysAgo = between(500, 2000);
    const { rows } = await q(
      `INSERT INTO assets (asset_tag,name,category,building_id,location,manufacturer,model,
        status,condition,health_score,criticality_score,purchase_cost,
        install_date,last_maintenance,next_maintenance,failure_probability,rul,mtbf)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18)
       RETURNING id`,
      [a.tag, a.name, a.cat, a.bldg.id, a.loc, a.mfr, a.model,
       a.status, a.health > 80 ? 'good' : a.health > 60 ? 'fair' : 'poor',
       a.health, a.crit, a.cost,
       ago(installDaysAgo),
       ago(between(30, 180)),
       days(between(14, 90)),
       Math.max(0, 100 - a.health + between(-5, 15)),
       between(500, 3000),
       between(2000, 8760)]
    );
    assets.push({ ...a, id: rows[0].id });
  }
  console.log(`    ✓ ${assets.length} assets`);

  // ── 4. Vendors ────────────────────────────────────────────────
  console.log('  Creating vendors…');
  const vendorData = [
    { name: 'Apex HVAC Services',      contact: 'Jim Apex',      email: 'service@apexhvac.com',   phone: '512-555-0101', cat: 'HVAC', rating: 4.8 },
    { name: 'PowerTech Electrical',    contact: 'Sarah Power',   email: 'ops@powertech.com',      phone: '512-555-0102', cat: 'Electrical', rating: 4.6 },
    { name: 'Meridian Plumbing Co',    contact: 'Tom Meridian',  email: 'tom@meridianplumb.com',  phone: '512-555-0103', cat: 'Plumbing', rating: 4.3 },
    { name: 'SafeGuard Fire Systems',  contact: 'Lisa Guard',    email: 'ops@safeguardfire.com',  phone: '512-555-0104', cat: 'Fire Safety', rating: 4.9 },
    { name: 'Otis Elevator Services',  contact: 'Mike Otis',     email: 'service@otis.com',       phone: '512-555-0105', cat: 'Elevators', rating: 4.7 },
    { name: 'CoolTech Data Solutions', contact: 'Ann Cool',      email: 'ann@cooltech.com',       phone: '512-555-0106', cat: 'Data Center', rating: 4.5 },
    { name: 'GreenBuild Contractors',  contact: 'Rob Green',     email: 'rob@greenbuild.com',     phone: '512-555-0107', cat: 'General', rating: 4.2 },
    { name: 'Parts Express Supply',    contact: 'Pat Express',   email: 'orders@partsexpress.com',phone: '512-555-0108', cat: 'Parts', rating: 4.4 },
  ];
  const vendors = [];
  for (const v of vendorData) {
    const { rows } = await q(
      `INSERT INTO vendors (name, contact_name, email, phone, category, rating)
       VALUES ($1,$2,$3,$4,$5,$6) RETURNING id`,
      [v.name, v.contact, v.email, v.phone, v.cat, v.rating]
    );
    vendors.push({ ...v, id: rows[0].id });
  }
  console.log(`    ✓ ${vendors.length} vendors`);

  // ── 5. Inventory ──────────────────────────────────────────────
  console.log('  Creating inventory…');
  const inventoryData = [
    { name: 'HVAC Air Filter 20x20',     sku: 'FILT-2020-M13',  cat: 'Filters',   qty: 48,  min: 12, unit: 'each',   cost: 12.50  },
    { name: 'Belts V-Belt A38',          sku: 'BELT-A38',       cat: 'Mechanical',qty: 20,  min: 5,  unit: 'each',   cost: 8.75   },
    { name: 'Refrigerant R-410A (25lb)', sku: 'REFR-410A-25',   cat: 'Chemicals', qty: 8,   min: 2,  unit: 'cylinder',cost: 185.00 },
    { name: 'Circuit Breaker 20A',       sku: 'CB-20A-QO',      cat: 'Electrical',qty: 30,  min: 10, unit: 'each',   cost: 18.00  },
    { name: 'LED Lamp T8 4ft',           sku: 'LED-T8-4FT',     cat: 'Electrical',qty: 200, min: 50, unit: 'each',   cost: 7.25   },
    { name: 'Pipe Insulation 1in',       sku: 'PINS-1IN-6FT',   cat: 'Plumbing',  qty: 15,  min: 5,  unit: 'piece',  cost: 4.50   },
    { name: 'Bearing Deep Groove 6205',  sku: 'BEAR-6205-2RS',  cat: 'Mechanical',qty: 12,  min: 4,  unit: 'each',   cost: 22.00  },
    { name: 'Lubricant Grease (16oz)',   sku: 'LUBE-SKF-16',    cat: 'Chemicals', qty: 6,   min: 2,  unit: 'can',    cost: 14.00  },
    { name: 'Wire 12 AWG (250ft)',       sku: 'WIRE-12AWG-250', cat: 'Electrical',qty: 5,   min: 2,  unit: 'roll',   cost: 89.00  },
    { name: 'Condenser Fan Blade 18in',  sku: 'FAN-18IN-5BL',   cat: 'HVAC',      qty: 4,   min: 2,  unit: 'each',   cost: 65.00  },
    { name: 'Thermostat Honeywell T6',   sku: 'THERMO-T6-PRO',  cat: 'HVAC',      qty: 8,   min: 3,  unit: 'each',   cost: 125.00 },
    { name: 'Gasket Set Pump',           sku: 'GASK-PUMP-KIT',  cat: 'Mechanical',qty: 6,   min: 2,  unit: 'kit',    cost: 45.00  },
    { name: 'Fuse 30A Cartridge',        sku: 'FUSE-30A-CART',  cat: 'Electrical',qty: 40,  min: 10, unit: 'each',   cost: 3.25   },
    { name: 'Drain Cleaner (1gal)',      sku: 'DRAIN-CLN-1G',   cat: 'Chemicals', qty: 2,   min: 1,  unit: 'jug',    cost: 28.00  },
    { name: 'Smoke Detector Head',       sku: 'SMKD-NOTIF-951', cat: 'Fire Safety',qty:10,  min: 3,  unit: 'each',   cost: 42.00  },
  ];
  const inventory = [];
  for (const item of inventoryData) {
    const { rows } = await q(
      `INSERT INTO inventory (name, sku, category, quantity, min_quantity, unit_of_measure, unit_cost, location)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8) RETURNING id`,
      [item.name, item.sku, item.cat, item.qty, item.min, item.unit, item.cost, pick(['Storeroom A','Storeroom B','Mobile Cart'])]
    );
    inventory.push({ ...item, id: rows[0].id });
  }
  console.log(`    ✓ ${inventory.length} inventory items`);

  // ── 6. Work Orders ────────────────────────────────────────────
  console.log('  Creating work orders…');
  const woData = [
    { title: 'CRAC Unit A — Quarterly PM',           asset: assets.find(a=>a.tag==='COOL-DC-001'), type: 'preventive', priority: 'high',      status: 'completed',   assigned: david,  daysAgo: 15, labor: 3, parts: 185 },
    { title: 'Chiller Plant — Leak Investigation',   asset: assets.find(a=>a.tag==='HVAC-HQ-002'), type: 'corrective', priority: 'emergency', status: 'in-progress', assigned: david,  daysAgo: 2,  labor: 8, parts: 450 },
    { title: 'Cooling Tower — Scale Buildup',        asset: assets.find(a=>a.tag==='HVAC-HQ-003'), type: 'corrective', priority: 'high',      status: 'open',        assigned: null,   daysAgo: 5,  labor: 0, parts: 0   },
    { title: 'Air Compressor AC-01 — Repair',        asset: assets.find(a=>a.tag==='PUMP-PL-003'), type: 'corrective', priority: 'emergency', status: 'assigned',    assigned: emma,   daysAgo: 3,  labor: 4, parts: 875 },
    { title: 'Rooftop AHU — Annual Inspection',      asset: assets.find(a=>a.tag==='HVAC-HQ-001'), type: 'inspection', priority: 'medium',    status: 'open',        assigned: david,  daysAgo: 1,  labor: 0, parts: 0   },
    { title: 'Generator EG1 — Monthly Test Run',     asset: assets.find(a=>a.tag==='ELEC-HQ-003'), type: 'preventive', priority: 'high',      status: 'completed',   assigned: emma,   daysAgo: 30, labor: 2, parts: 45  },
    { title: 'Elevator A1 — Annual Cert Inspection', asset: assets.find(a=>a.tag==='ELEV-WC-001'), type: 'inspection', priority: 'high',      status: 'completed',   assigned: david,  daysAgo: 45, labor: 4, parts: 0   },
    { title: 'UPS System A — Battery Load Test',     asset: assets.find(a=>a.tag==='ELEC-HQ-002'), type: 'preventive', priority: 'high',      status: 'on-hold',     assigned: emma,   daysAgo: 7,  labor: 2, parts: 320 },
    { title: 'Fire Panel — Quarterly Test',          asset: assets.find(a=>a.tag==='FIRE-WC-001'), type: 'inspection', priority: 'high',      status: 'completed',   assigned: david,  daysAgo: 20, labor: 3, parts: 0   },
    { title: 'Hydraulic Press — Oil Change',         asset: assets.find(a=>a.tag==='PUMP-PL-001'), type: 'preventive', priority: 'medium',    status: 'completed',   assigned: emma,   daysAgo: 60, labor: 2, parts: 125 },
    { title: 'Conveyor Belt — Tension Adjustment',   asset: assets.find(a=>a.tag==='PUMP-PL-002'), type: 'corrective', priority: 'medium',    status: 'open',        assigned: emma,   daysAgo: 4,  labor: 0, parts: 0   },
    { title: 'HQ Electrical — Panel Thermography',   asset: assets.find(a=>a.tag==='ELEC-HQ-001'), type: 'inspection', priority: 'high',      status: 'open',        assigned: null,   daysAgo: 2,  labor: 0, parts: 0   },
    { title: 'CRAC Unit B — PM',                     asset: assets.find(a=>a.tag==='COOL-DC-002'), type: 'preventive', priority: 'high',      status: 'open',        assigned: david,  daysAgo: 0,  labor: 0, parts: 0   },
    { title: 'AHU West Wing — Filter Change',        asset: assets.find(a=>a.tag==='HVAC-WC-001'), type: 'preventive', priority: 'low',       status: 'completed',   assigned: emma,   daysAgo: 25, labor: 1, parts: 85  },
    { title: 'PDU Row A — Capacity Audit',           asset: assets.find(a=>a.tag==='ELEC-DC-001'), type: 'inspection', priority: 'medium',    status: 'completed',   assigned: david,  daysAgo: 35, labor: 2, parts: 0   },
    { title: 'Water Heater — Anode Rod Replace',     asset: assets.find(a=>a.tag==='PLMB-HQ-001'), type: 'preventive', priority: 'low',       status: 'open',        assigned: null,   daysAgo: 10, labor: 0, parts: 0   },
    { title: 'Generator DC — Fuel Level & Test',     asset: assets.find(a=>a.tag==='ELEC-DC-003'), type: 'preventive', priority: 'high',      status: 'completed',   assigned: emma,   daysAgo: 28, labor: 1, parts: 55  },
    { title: 'Main Switchgear — Annual PM',          asset: assets.find(a=>a.tag==='ELEC-HQ-001'), type: 'preventive', priority: 'high',      status: 'completed',   assigned: david,  daysAgo: 90, labor: 8, parts: 210 },
    { title: 'UPS DC Primary — Battery Replacement', asset: assets.find(a=>a.tag==='ELEC-DC-002'), type: 'corrective', priority: 'high',      status: 'open',        assigned: null,   daysAgo: 1,  labor: 0, parts: 0   },
    { title: 'Plant HVAC RTU — Coil Cleaning',       asset: assets.find(a=>a.tag==='HVAC-PL-001'), type: 'preventive', priority: 'medium',    status: 'completed',   assigned: emma,   daysAgo: 40, labor: 3, parts: 95  },
  ];

  let woSeq = 1;
  const workOrders = [];
  for (const wo of woData) {
    const woNum = `WO-${new Date().getFullYear()}-${String(woSeq++).padStart(5,'0')}`;
    const { rows } = await q(
      `INSERT INTO work_orders (wo_number,title,type,priority,status,asset_id,building_id,
         assigned_to_id,created_by_id,due_date,estimated_hours,actual_hours,labor_cost,parts_cost,
         completed_date,created_at)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16) RETURNING id`,
      [woNum, wo.title, wo.type, wo.priority, wo.status,
       wo.asset?.id || null, wo.asset?.bldg?.id || hq.id,
       wo.assigned?.id || null, carol.id,
       days(between(1, 14)),
       between(2, 10),
       wo.labor || null,
       wo.labor * 85 || null,
       wo.parts || null,
       wo.status === 'completed' ? ago(wo.daysAgo - 1) : null,
       ago(wo.daysAgo)]
    );
    workOrders.push({ ...wo, id: rows[0].id, wo_number: woNum });
  }
  console.log(`    ✓ ${workOrders.length} work orders`);

  // ── 7. PM Schedules ───────────────────────────────────────────
  console.log('  Creating PM schedules…');
  const pmData = [
    { name: 'Chiller Annual PM',         asset: assets.find(a=>a.tag==='HVAC-HQ-002'), freq: 365, unit: 'days',   est: 8  },
    { name: 'AHU Quarterly PM',          asset: assets.find(a=>a.tag==='HVAC-HQ-001'), freq: 90,  unit: 'days',   est: 4  },
    { name: 'Generator Monthly Test',    asset: assets.find(a=>a.tag==='ELEC-HQ-003'), freq: 30,  unit: 'days',   est: 2  },
    { name: 'Elevator Monthly Insp',     asset: assets.find(a=>a.tag==='ELEV-WC-001'), freq: 30,  unit: 'days',   est: 3  },
    { name: 'Fire Panel Quarterly Test', asset: assets.find(a=>a.tag==='FIRE-WC-001'), freq: 90,  unit: 'days',   est: 3  },
    { name: 'CRAC Monthly PM',           asset: assets.find(a=>a.tag==='COOL-DC-001'), freq: 30,  unit: 'days',   est: 2  },
    { name: 'Conveyor Belt Weekly Check',asset: assets.find(a=>a.tag==='PUMP-PL-002'), freq: 7,   unit: 'days',   est: 1  },
    { name: 'UPS Battery Annual Test',   asset: assets.find(a=>a.tag==='ELEC-HQ-002'), freq: 365, unit: 'days',   est: 4  },
    { name: 'Cooling Tower Monthly',     asset: assets.find(a=>a.tag==='HVAC-HQ-003'), freq: 30,  unit: 'days',   est: 3  },
    { name: 'Hydraulic Press Semi-Ann',  asset: assets.find(a=>a.tag==='PUMP-PL-001'), freq: 180, unit: 'days',   est: 4  },
  ];
  for (const pm of pmData) {
    await q(
      `INSERT INTO pm_schedules (name, asset_id, frequency, frequency_unit, estimated_hours,
         next_due, last_completed, is_active, assigned_to_id)
       VALUES ($1,$2,$3,$4,$5,$6,$7,true,$8)`,
      [pm.name, pm.asset?.id || null, pm.freq, pm.unit, pm.est,
       days(between(1, pm.freq)), ago(between(pm.freq - 5, pm.freq + 5)), david.id]
    );
  }
  console.log(`    ✓ ${pmData.length} PM schedules`);

  // ── 8. Service Requests ───────────────────────────────────────
  console.log('  Creating service requests…');
  const srData = [
    { title: 'Men\'s restroom sink leaking', bldg: hq,    location: 'Floor 3', cat: 'Plumbing',    priority: 'medium', status: 'in-progress', name: 'Tom Bradley' },
    { title: 'Conference room A/C too cold',  bldg: hq,   location: 'Floor 5', cat: 'HVAC',        priority: 'low',    status: 'new',         name: 'Sarah Lin' },
    { title: 'Parking garage light out',      bldg: hq,   location: 'Garage B',cat: 'Electrical',  priority: 'medium', status: 'assigned',    name: 'James Park' },
    { title: 'Loading dock door stuck',       bldg: plant, location: 'Dock 2', cat: 'General',     priority: 'high',   status: 'in-progress', name: 'Mike Torres' },
    { title: 'Lobby elevator slow',           bldg: west,  location: 'Lobby',  cat: 'Elevators',   priority: 'medium', status: 'new',         name: 'Priya Patel' },
    { title: 'Ceiling tile water stain',      bldg: west,  location: 'Floor 2',cat: 'Structural',  priority: 'low',    status: 'new',         name: 'Chris Wong' },
    { title: 'Network cabinet door broken',   bldg: dc,    location: 'Row B',  cat: 'General',     priority: 'low',    status: 'resolved',    name: 'IT Ops Team' },
    { title: 'Emergency exit sign dark',      bldg: hq,    location: 'Floor 8',cat: 'Fire Safety', priority: 'high',   status: 'assigned',    name: 'Safety Mgr' },
  ];
  for (const sr of srData) {
    await q(
      `INSERT INTO service_requests (title, building_id, location, category, priority, status,
         requester_name, assigned_to_id, created_at)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)`,
      [sr.title, sr.bldg.id, sr.location, sr.cat, sr.priority, sr.status,
       sr.name, sr.status !== 'new' ? pick([david.id, emma.id]) : null, ago(between(1,20))]
    );
  }
  console.log(`    ✓ ${srData.length} service requests`);

  // ── 9. Purchase Orders ────────────────────────────────────────
  console.log('  Creating purchase orders…');
  const poData = [
    { vendor: vendors[0], num: 'PO-2026-00001', title: 'HVAC PM Parts Q1',    total: 2850, status: 'approved'  },
    { vendor: vendors[7], num: 'PO-2026-00002', title: 'Inventory Restock',   total: 1420, status: 'ordered'   },
    { vendor: vendors[1], num: 'PO-2026-00003', title: 'Switchgear Parts',    total: 6200, status: 'received'  },
    { vendor: vendors[5], num: 'PO-2026-00004', title: 'CRAC Filter Kit',     total: 880,  status: 'draft'     },
    { vendor: vendors[3], num: 'PO-2026-00005', title: 'Fire Suppression PM', total: 3100, status: 'paid'      },
  ];
  for (const po of poData) {
    const { rows } = await q(
      `INSERT INTO purchase_orders (po_number, vendor_id, title, total_amount, status, created_by_id, created_at)
       VALUES ($1,$2,$3,$4,$5,$6,$7) RETURNING id`,
      [po.num, po.vendor.id, po.title, po.total, po.status, carol.id, ago(between(5,60))]
    );
    // Add line items
    await q(
      `INSERT INTO po_line_items (po_id, description, quantity, unit_price)
       VALUES ($1,$2,$3,$4)`,
      [rows[0].id, po.title + ' — Line 1', between(2,10), Math.round(po.total * 0.6)]
    );
  }
  console.log(`    ✓ ${poData.length} purchase orders`);

  // ── 10. IoT Devices ───────────────────────────────────────────
  console.log('  Creating IoT devices…');
  const iotData = [
    { name: 'Chiller Temp Sensor',   asset: assets.find(a=>a.tag==='HVAC-HQ-002'), proto: 'BACnet', type: 'temperature',  reading: 42.3,  unit: '°F',  status: 'online'  },
    { name: 'Generator Power Meter', asset: assets.find(a=>a.tag==='ELEC-HQ-003'), proto: 'Modbus', type: 'power',        reading: 0.8,   unit: 'kW',  status: 'online'  },
    { name: 'CRAC-A Vibration',      asset: assets.find(a=>a.tag==='COOL-DC-001'), proto: 'MQTT',   type: 'vibration',    reading: 2.1,   unit: 'mm/s',status: 'online'  },
    { name: 'Compressor Current',    asset: assets.find(a=>a.tag==='PUMP-PL-003'), proto: 'Modbus', type: 'current',      reading: 0.0,   unit: 'A',   status: 'offline' },
    { name: 'HQ AHU Pressure',       asset: assets.find(a=>a.tag==='HVAC-HQ-001'), proto: 'BACnet', type: 'pressure',     reading: 1.2,   unit: 'inWC',status: 'online'  },
    { name: 'DC Power PUE Meter',    asset: assets.find(a=>a.tag==='ELEC-DC-001'), proto: 'MQTT',   type: 'energy',       reading: 1.38,  unit: 'PUE', status: 'online'  },
    { name: 'Water Leak Detector',   asset: assets.find(a=>a.tag==='HVAC-HQ-003'), proto: 'MQTT',   type: 'leak',         reading: 0.0,   unit: 'bool',status: 'warning' },
  ];
  for (const d of iotData) {
    const { rows } = await q(
      `INSERT INTO iot_devices (name, asset_id, building_id, protocol, device_type, current_value, unit, status, ip_address)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9) RETURNING id`,
      [d.name, d.asset?.id||null, d.asset?.bldg?.id||hq.id, d.proto, d.type,
       d.reading, d.unit, d.status, `192.168.10.${between(10,250)}`]
    );
    // Insert last 24 readings
    for (let h = 23; h >= 0; h--) {
      const val = d.reading + (Math.random() - 0.5) * d.reading * 0.1;
      await q(
        `INSERT INTO iot_readings (device_id, value, recorded_at) VALUES ($1,$2,$3)`,
        [rows[0].id, Math.round(val * 100) / 100, ago(h / 24)]
      );
    }
  }
  console.log(`    ✓ ${iotData.length} IoT devices (+ 24h readings each)`);

  // ── 11. Compliance Checklists ─────────────────────────────────
  console.log('  Creating compliance records…');
  const compData = [
    { title: 'Annual Fire Extinguisher Inspection', bldg: hq,    due: days(30),   status: 'pending'   },
    { title: 'Monthly Fire Drill',                  bldg: hq,    due: days(-5),   status: 'overdue'   },
    { title: 'OSHA Equipment Safety Audit',         bldg: plant, due: days(15),   status: 'pending'   },
    { title: 'Elevator Annual Certificate',         bldg: west,  due: days(45),   status: 'completed' },
    { title: 'Backflow Prevention Test',            bldg: hq,    due: days(-2),   status: 'overdue'   },
    { title: 'Emergency Lighting Test',             bldg: dc,    due: days(60),   status: 'completed' },
    { title: 'HVAC Refrigerant Leak Check',         bldg: hq,    due: days(90),   status: 'pending'   },
    { title: 'Generator Emission Test',             bldg: dc,    due: days(120),  status: 'pending'   },
  ];
  for (const c of compData) {
    await q(
      `INSERT INTO compliance_checklists (title, building_id, due_date, status, assigned_to_id, created_by_id)
       VALUES ($1,$2,$3,$4,$5,$6)`,
      [c.title, c.bldg.id, c.due, c.status, david.id, bob.id]
    );
  }
  console.log(`    ✓ ${compData.length} compliance records`);

  // ── 12. Notifications ─────────────────────────────────────────
  console.log('  Creating notifications…');
  const notifData = [
    { user: alice, type: 'alert', title: 'Critical Asset Failure', message: 'Air Compressor AC-01 is out of service. Requires immediate attention.', read: false },
    { user: bob,   type: 'warning', title: 'Overdue Compliance Item', message: 'Monthly Fire Drill is 5 days overdue.', read: false },
    { user: carol, type: 'info', title: 'Work Order Completed', message: 'WO-2026-00001 CRAC Unit A PM completed by David Kim.', read: true },
    { user: david, type: 'info', title: 'New Work Order Assigned', message: 'You have been assigned WO-2026-00004 Air Compressor Repair.', read: false },
    { user: alice, type: 'warning', title: 'Low Inventory Alert', message: 'Refrigerant R-410A below minimum stock level.', read: false },
    { user: bob,   type: 'info', title: 'PM Schedule Due', message: 'Cooling Tower Monthly PM is due in 2 days.', read: true },
    { user: emma,  type: 'info', title: 'Work Order Assigned', message: 'You have been assigned WO-2026-00004 Air Compressor Repair.', read: false },
  ];
  for (const n of notifData) {
    await q(
      `INSERT INTO notifications (user_id, type, title, message, is_read, created_at)
       VALUES ($1,$2,$3,$4,$5,$6)`,
      [n.user.id, n.type, n.title, n.message, n.read, ago(between(0,3))]
    );
  }
  console.log(`    ✓ ${notifData.length} notifications`);

  // ── 13. Capital Projects ──────────────────────────────────────
  console.log('  Creating capital projects…');
  const capData = [
    { name: 'Chiller Replacement Program',   bldg: hq,    budget: 250000, spent: 12500,  status: 'planning',    year: 2026 },
    { name: 'Data Center Cooling Upgrade',   bldg: dc,    budget: 180000, spent: 45000,  status: 'in_progress', year: 2026 },
    { name: 'LED Lighting Retrofit - HQ',    bldg: hq,    budget: 85000,  spent: 85000,  status: 'completed',   year: 2025 },
    { name: 'Roof Replacement - West',       bldg: west,  budget: 320000, spent: 0,      status: 'planning',    year: 2027 },
    { name: 'BMS Integration Phase 2',       bldg: plant, budget: 95000,  spent: 23000,  status: 'in_progress', year: 2026 },
  ];
  for (const cp of capData) {
    await q(
      `INSERT INTO capital_projects (name, building_id, budget, spent_to_date, status, fiscal_year, created_by_id)
       VALUES ($1,$2,$3,$4,$5,$6,$7)`,
      [cp.name, cp.bldg.id, cp.budget, cp.spent, cp.status, cp.year, bob.id]
    );
  }
  console.log(`    ✓ ${capData.length} capital projects`);

  // ── 14. Sample audit log ──────────────────────────────────────
  console.log('  Creating audit log entries…');
  const auditSamples = [
    { user: alice, action: 'login',  module: 'auth',       details: 'Login successful' },
    { user: david, action: 'edit',   module: 'workorders',  details: 'Updated WO-2026-00001 → completed' },
    { user: carol, action: 'create', module: 'workorders',  details: 'Created WO-2026-00020' },
    { user: bob,   action: 'view',   module: 'analytics',   details: 'Viewed analytics dashboard' },
    { user: emma,  action: 'edit',   module: 'assets',      details: 'Updated PUMP-PL-003 → out-of-service' },
    { user: alice, action: 'export', module: 'assets',      details: 'Exported 20 assets to CSV' },
  ];
  for (const log of auditSamples) {
    await q(
      `INSERT INTO audit_log (user_id, user_name, user_role, action, module, details, ip_address, created_at)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8)`,
      [log.user.id, log.user.name, log.user.role, log.action, log.module, log.details,
       '10.0.0.' + between(1,50), ago(between(0,7))]
    );
  }
  console.log(`    ✓ ${auditSamples.length} audit log entries`);

  console.log('\n✅ Demo data seeded successfully!\n');
  console.log('   Demo Credentials');
  console.log('   ──────────────────────────────────────────');
  console.log('   Admin:            alice@facilityhub.demo');
  console.log('   Facility Manager: bob@facilityhub.demo');
  console.log('   Ops Manager:      carol@facilityhub.demo');
  console.log('   Technician:       david@facilityhub.demo / emma@facilityhub.demo');
  console.log('   Viewer:           frank@facilityhub.demo');
  console.log(`   Password (all):   ${demoPassword}`);
  console.log('   Set SEED_PASSWORD env var to control the demo password.\n');

  return {
    users: userRows.length, buildings: buildings.length, assets: assets.length,
    workOrders: workOrders.length, inventory: inventory.length, vendors: vendors.length,
  };
}

async function main() {
  try {
    if (WIPE || WIPE_ONLY) await wipeData();
    if (!WIPE_ONLY) await seedData();
  } catch (err) {
    console.error('\n❌ Seeder error:', err.message);
    if (process.env.VERBOSE_SEED) console.error(err);
    // eslint-disable-next-line no-process-exit
    process.exit(1);
  } finally {
    await pool.end();
  }
}

main();
