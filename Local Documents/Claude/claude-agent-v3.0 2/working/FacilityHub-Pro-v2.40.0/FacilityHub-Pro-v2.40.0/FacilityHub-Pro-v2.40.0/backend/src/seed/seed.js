require('dotenv').config({ path: require('path').resolve(__dirname, '../../../.env') });
const bcrypt = require('bcryptjs');
const crypto = require('crypto');
const { v4: uuid } = require('uuid');
const { pool, withTransaction } = require('../config/db');

const SALT_ROUNDS = 12;

// Guard: refuse to run against production
if (process.env.NODE_ENV === 'production') {
  console.error('ERROR: Refusing to seed production database. Set NODE_ENV to development or test.');
  process.exit(1);
}

async function seed() {
  console.log('🌱 Starting FacilityHub Pro database seed...');

  // Generate a random password per run if SEED_PASSWORD is not set
  const seedPassword = process.env.SEED_PASSWORD || crypto.randomBytes(16).toString('base64url');

  try {
    await withTransaction(async (client) => {

      // ── Users ──────────────────────────────────────────────
      console.log('  Creating users...');
      const userInserts = [
        { name:'Admin User',       email:'admin@facilityhub.io',   role:'admin' },
        { name:'John Smith',       email:'tech@facilityhub.io',    role:'technician' },
        { name:'Sarah Johnson',    email:'viewer@facilityhub.io',  role:'viewer' },
        { name:'Mike Davis',       email:'manager@facilityhub.io', role:'operations_manager' },
        { name:'Lisa Anderson',    email:'lisa@facilityhub.io',    role:'technician' },
        { name:'Tom Wilson',       email:'tom@facilityhub.io',     role:'technician' },
        { name:'Emily Brown',      email:'emily@facilityhub.io',   role:'technician' },
      ];
      const userIds = {};
      for (const u of userInserts) {
        const hash = await bcrypt.hash(seedPassword, SALT_ROUNDS);
        const { rows } = await client.query(
          `INSERT INTO users (name,email,password_hash,role) VALUES ($1,$2,$3,$4)
           ON CONFLICT (email) DO UPDATE SET name=EXCLUDED.name, role=EXCLUDED.role
           RETURNING id, name`,
          [u.name, u.email, hash, u.role]
        );
        userIds[u.email] = rows[0].id;
        console.log(`    ✓ ${u.name} (${u.role})`);
      }

      // ── Buildings ──────────────────────────────────────────
      console.log('  Creating buildings...');
      const buildingData = [
        { name:'Main HQ',           address:'123 Main St',      city:'New York',  state:'NY', zip:'10001', sqft:150000, floors:12, type:'Office',     year_built:2005 },
        { name:'North Tower',       address:'456 North Ave',    city:'New York',  state:'NY', zip:'10002', sqft:200000, floors:20, type:'Mixed-Use',   year_built:2012 },
        { name:'Research Lab',      address:'789 Science Blvd', city:'Boston',    state:'MA', zip:'02101', sqft:75000,  floors:5,  type:'Laboratory',  year_built:2018 },
        { name:'Distribution Ctr',  address:'321 Storage Way',  city:'Newark',    state:'NJ', zip:'07102', sqft:300000, floors:2,  type:'Warehouse',   year_built:2010 },
      ];
      const buildingIds = [];
      for (const b of buildingData) {
        const { rows } = await client.query(
          `INSERT INTO buildings (name,address,city,state,zip,sqft,floors,type,year_built)
           VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
           ON CONFLICT DO NOTHING RETURNING id`,
          [b.name,b.address,b.city,b.state,b.zip,b.sqft,b.floors,b.type,b.year_built]
        );
        if (rows.length) buildingIds.push(rows[0].id);
      }
      console.log(`    ✓ ${buildingIds.length} buildings`);

      // ── Assets ─────────────────────────────────────────────
      console.log('  Creating assets (50)...');
      const categories = ['HVAC','Elevators','Pumps','Generators','Boilers','Chillers','Electrical','Plumbing','Fire Safety','Security'];
      const manufacturers = ['Carrier','Trane','Johnson Controls','Honeywell','Siemens','Daikin'];
      const assetIds = [];
      for (let i = 0; i < 50; i++) {
        const cat = categories[i % categories.length];
        const num = Math.floor(i / categories.length) + 1;
        const { rows } = await client.query(
          `INSERT INTO assets (asset_tag,name,category,building_id,location,manufacturer,model,
            serial_number,install_date,condition,status,purchase_cost,criticality_score,health_score,
            mtbf,last_maintenance,next_maintenance,failure_probability,rul)
           VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19)
           ON CONFLICT (asset_tag) DO NOTHING RETURNING id`,
          [
            `AST-${String(i+1).padStart(4,'0')}`,
            `${cat} Unit ${num}`,
            cat,
            buildingIds[i % buildingIds.length],
            `Floor ${(i%20)+1}, Room ${100+(i%80)}`,
            manufacturers[i % manufacturers.length],
            `Model-${1000+i}`,
            `SN-${Math.random().toString(36).slice(2,12).toUpperCase()}`,
            new Date(2015+(i%8),(i%12),1).toISOString().split('T')[0],
            ['excellent','good','fair','poor'][i%4],
            ['operational','operational','operational','maintenance','out-of-service'][i%5],
            5000 + (i * 100),
            Math.floor(Math.random()*100),
            Math.floor(50+Math.random()*50),
            5000+(i*50),
            new Date(Date.now()-i*86400000).toISOString().split('T')[0],
            new Date(Date.now()+((30-i%30)*86400000)).toISOString().split('T')[0],
            Math.floor(Math.random()*40),
            Math.floor(100+Math.random()*2000),
          ]
        );
        if (rows.length) assetIds.push(rows[0].id);
      }
      console.log(`    ✓ ${assetIds.length} assets`);

      // ── Work Orders ────────────────────────────────────────
      console.log('  Creating work orders (80)...');
      const woTypes = ['preventive','corrective','inspection','emergency','project'];
      const woPriorities = ['low','medium','high','emergency'];
      const woStatuses = ['open','assigned','in-progress','on-hold','completed','closed'];
      const techIds = [userIds['tech@facilityhub.io'],userIds['lisa@facilityhub.io'],userIds['tom@facilityhub.io'],userIds['emily@facilityhub.io']];

      for (let i = 0; i < 80; i++) {
        const type = woTypes[i%5];
        const status = woStatuses[i%6];
        const assetId = assetIds[i % assetIds.length];
        const num = `WO-${new Date().getFullYear()}-${String(i+1).padStart(5,'0')}`;
        const isComplete = status==='completed'||status==='closed';
        await client.query(
          `INSERT INTO work_orders (wo_number,title,description,asset_id,building_id,type,priority,status,
            assigned_to_id,created_by_id,due_date,completed_date,estimated_hours,actual_hours,labor_cost,parts_cost)
           VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16)
           ON CONFLICT (wo_number) DO NOTHING`,
          [
            num,
            `${type.charAt(0).toUpperCase()+type.slice(1)} — Asset ${i%assetIds.length+1}`,
            `Scheduled ${type} work order`,
            assetId,
            buildingIds[i % buildingIds.length],
            type, woPriorities[i%4], status,
            techIds[i%techIds.length],
            userIds['admin@facilityhub.io'],
            new Date(Date.now()+((i%30)*86400000)).toISOString().split('T')[0],
            isComplete ? new Date(Date.now()-(i*1800000)).toISOString() : null,
            2+(i%6),
            isComplete ? 2+(i%8) : null,
            isComplete ? (2+(i%8))*75 : null,
            isComplete ? 50+(i*3) : null,
          ]
        );
      }
      console.log('    ✓ 80 work orders');

      // ── Inventory ──────────────────────────────────────────
      console.log('  Creating inventory (60)...');
      const partCats = ['Filters','Belts','Motors','Bearings','Gaskets','Valves','Sensors'];
      const suppliers = ['Grainger','McMaster-Carr','MSC Industrial','Fastenal','3M'];
      for (let i = 0; i < 60; i++) {
        const qty = Math.floor(Math.random()*200);
        const reorder = 10+(i%20);
        await client.query(
          `INSERT INTO inventory (part_number,name,description,category,manufacturer,quantity,
            min_quantity,max_quantity,unit_cost,location,building_id,uom,reorder_point,lead_time_days,supplier)
           VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15)
           ON CONFLICT (part_number) DO NOTHING`,
          [
            `PN-${String(10000+i)}`,
            `${partCats[i%partCats.length]} ${String.fromCharCode(65+(i%26))}${i%100}`,
            `High-quality ${partCats[i%partCats.length].toLowerCase()}`,
            partCats[i%partCats.length], suppliers[i%suppliers.length],
            qty, 10+(i%20), 100+(i%200),
            parseFloat((10+(i%100)+(Math.random()*10)).toFixed(2)),
            `Bin ${String.fromCharCode(65+(i%26))}${Math.floor(i/26)+1}`,
            buildingIds[i%buildingIds.length],
            ['Each','Box','Case','Gallon','Pound'][i%5],
            reorder, 5+(i%20), suppliers[i%suppliers.length],
          ]
        );
      }
      console.log('    ✓ 60 inventory items');

      // ── Vendors ────────────────────────────────────────────
      console.log('  Creating vendors (20)...');
      const vendorTypes = ['HVAC','Electrical','Plumbing','General Maintenance','Fire Safety','Security','Elevator','Janitorial'];
      for (let i = 0; i < 20; i++) {
        await client.query(
          `INSERT INTO vendors (name,contact_name,email,phone,specialty,rating,response_time,
            completion_rate,is_active,insurance_expiry,on_time_rate,quality_score)
           VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
           ON CONFLICT DO NOTHING`,
          [
            `${vendorTypes[i%vendorTypes.length]} Solutions ${i+1}`,
            `Contact Person ${i+1}`,
            `contact@vendor${i+1}.com`,
            `555-${String(1000+i).slice(-4)}`,
            vendorTypes[i%vendorTypes.length],
            parseFloat((3+Math.random()*2).toFixed(1)),
            parseFloat((1+Math.random()*24).toFixed(1)),
            Math.floor(80+Math.random()*20),
            i%10!==0,
            new Date(Date.now()+(365*86400000)).toISOString().split('T')[0],
            Math.floor(70+Math.random()*30),
            Math.floor(60+Math.random()*40),
          ]
        );
      }
      console.log('    ✓ 20 vendors');

      // ── Service Requests ────────────────────────────────────
      console.log('  Creating service requests...');
      const srTitles = ['Broken faucet in restroom','AC not working','Flickering lights','Door lock jammed','Elevator noise','Parking lot pothole','Window crack','Leak in ceiling'];
      for (let i = 0; i < 15; i++) {
        await client.query(
          `INSERT INTO service_requests (sr_number,title,description,submitted_by,building_id,location,priority,status)
           VALUES ($1,$2,$3,$4,$5,$6,$7,$8) ON CONFLICT DO NOTHING`,
          [
            `SR-${new Date().getFullYear()}-${String(i+1).padStart(4,'0')}`,
            srTitles[i%srTitles.length],
            'Reported by building occupant via self-service portal',
            ['Tenant A','Employee B','Dept Head C'][i%3],
            buildingIds[i%buildingIds.length],
            `Floor ${(i%10)+1}`,
            woPriorities[i%4],
            ['new','assigned','in-progress','resolved','closed'][i%5],
          ]
        );
      }
      console.log('    ✓ 15 service requests');

      // ── Compliance Checklists ──────────────────────────────
      console.log('  Creating compliance checklists...');
      const regulations = ['OSHA 1910','EPA CAA','NFPA 25','ADA','Local Fire Code','ASHRAE'];
      for (let i = 0; i < 20; i++) {
        await client.query(
          `INSERT INTO compliance_checklists (regulation,building_id,name,frequency,last_inspection,next_inspection,status,score,findings,items,completed_items)
           VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11) ON CONFLICT DO NOTHING`,
          [
            regulations[i%regulations.length],
            buildingIds[i%buildingIds.length],
            `${regulations[i%regulations.length]} Inspection`,
            ['Annual','Semi-Annual','Quarterly','Monthly'][i%4],
            new Date(Date.now()-((i%12)*30*86400000)).toISOString().split('T')[0],
            new Date(Date.now()+(((12-i%12)*30)*86400000)).toISOString().split('T')[0],
            ['completed','completed','pending','overdue'][i%4],
            75+(i%25), i%4===3?Math.floor(1+Math.random()*5):0,
            Math.floor(10+Math.random()*40),
            i%4<2?Math.floor(10+Math.random()*40):Math.floor(5+Math.random()*15),
          ]
        );
      }
      console.log('    ✓ 20 compliance checklists');

      // ── IoT Devices ────────────────────────────────────────
      console.log('  Creating IoT devices...');
      const iotTypes = ['Temperature','Humidity','Pressure','Flow','Power','Vibration'];
      const protocols = ['MQTT','Modbus','BACnet','OPC-UA'];
      for (let i = 0; i < 30; i++) {
        await client.query(
          `INSERT INTO iot_devices (device_id,name,type,protocol,asset_id,building_id,status,last_reading,unit,threshold_high,threshold_low,battery_level,signal_strength,alert_count,last_seen)
           VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15) ON CONFLICT (device_id) DO NOTHING`,
          [
            `${protocols[i%4]}-${String(i+1).padStart(4,'0')}`,
            `${iotTypes[i%6]} Sensor ${Math.floor(i/6)+1}`,
            iotTypes[i%6], protocols[i%4],
            assetIds[i % assetIds.length],
            buildingIds[i%buildingIds.length],
            ['online','online','online','offline','warning'][i%5],
            parseFloat((40+Math.random()*60).toFixed(1)),
            ['°F','%','PSI','GPM','kW','mm/s'][i%6],
            80+(i%20), 20+(i%10),
            100-(i%100), 50+(i%50),
            Math.floor(Math.random()*10),
            new Date(Date.now()-(i*60000)).toISOString(),
          ]
        );
      }
      console.log('    ✓ 30 IoT devices');

      console.log('\n✅ Seed complete!');
      console.log('\nDemo credentials (password is the same for all users):');
      console.log(`  Password: ${seedPassword}`);
      console.log('  admin@facilityhub.io   (Admin)');
      console.log('  manager@facilityhub.io (Operations Manager)');
      console.log('  tech@facilityhub.io    (Technician)');
      console.log('  viewer@facilityhub.io  (Read-Only Viewer)');
      console.log('\n  Set SEED_PASSWORD env var to control the seed password.');
    });
  } catch (err) {
    console.error('❌ Seed failed:', err);
    throw err;
  } finally {
    await pool.end();
  }
}

seed().catch(() => process.exit(1));
