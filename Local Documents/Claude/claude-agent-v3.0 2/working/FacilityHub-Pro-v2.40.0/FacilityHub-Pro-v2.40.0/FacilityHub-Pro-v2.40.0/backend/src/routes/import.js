/* eslint-disable no-await-in-loop */
/**
 * CSV Import Routes  —  /api/import
 *
 * Supported targets:
 *   POST /api/import/assets       — import assets from CSV
 *   POST /api/import/workorders   — import work orders from CSV
 *   GET  /api/import/template/:type — download CSV template
 *
 * CSV is processed entirely in memory (no disk writes).
 * Max file size: 5MB. Max rows: 1000.
 */
const router  = require('express').Router();
const multer  = require('multer');
const { parse } = require('csv-parse/sync');
const { query } = require('../config/db');
const { authenticate, requireRole } = require('../middleware/auth');
const { writeAuditLog } = require('../middleware/errorHandler');
const logger  = require('../config/logger');

// Memory-only upload, CSV only, max 5MB
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 5 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    if (file.mimetype === 'text/csv' || file.originalname.endsWith('.csv')) {
      cb(null, true);
    } else {
      cb(new Error('Only .csv files are accepted'));
    }
  },
});

// Write access required
const writeRoles = requireRole('technician','operations_manager','facility_manager','admin');

// ── CSV Templates ─────────────────────────────────────────────
const TEMPLATES = {
  assets: {
    headers: ['asset_tag','name','category','building_id','location','manufacturer','model',
              'serial_number','status','condition','install_date','purchase_cost',
              'criticality_score','health_score','notes'],
    sample: [
      ['HVAC-001','Rooftop AHU Unit','HVAC','','Floor 3','Carrier','AHU-5000','SN123456',
       'operational','good','2020-01-15','75000','85','90','Main rooftop unit'],
    ],
  },
  workorders: {
    headers: ['title','type','priority','status','asset_tag','location','description',
              'due_date','estimated_hours','notes'],
    sample: [
      ['Replace HVAC Filter','preventive','medium','open','HVAC-001','Rooftop',
       'Monthly filter replacement','2026-03-15','2','Use MERV-13 filters'],
    ],
  },
};

const VALID = {
  asset: {
    status:    ['operational','maintenance','out-of-service'],
    condition: ['excellent','good','fair','poor'],
    category:  ['HVAC','Electrical','Plumbing','Mechanical','Fire Safety','Elevators',
                'Equipment','Vertical Transport','General','Other'],
  },
  workorder: {
    type:     ['preventive','corrective','inspection','emergency','project'],
    priority: ['low','medium','high','emergency'],
    status:   ['open','assigned','in-progress','on-hold','completed'],
  },
};

// ── GET /api/import/template/:type ────────────────────────────
router.get('/template/:type', authenticate, (req, res) => {
  const tmpl = TEMPLATES[req.params.type];
  if (!tmpl) return res.status(404).json({ error: 'Unknown template type. Use: assets, workorders' });

  const lines = [
    tmpl.headers.join(','),
    ...tmpl.sample.map(row => row.map(v => `"${v}"`).join(',')),
  ];
  res.setHeader('Content-Type', 'text/csv');
  res.setHeader('Content-Disposition', `attachment; filename="${req.params.type}-import-template.csv"`);
  res.send(lines.join('\r\n'));
});

// ── POST /api/import/assets ───────────────────────────────────
router.post('/assets', authenticate, writeRoles,
  upload.single('file'),
  async (req, res, next) => {
    if (!req.file) return res.status(400).json({ error: 'No file uploaded. Attach CSV as multipart/form-data field "file"' });

    try {
      const records = parse(req.file.buffer.toString('utf-8'), {
        columns: true, skip_empty_lines: true, trim: true, bom: true,
      });

      if (records.length === 0) return res.status(400).json({ error: 'CSV file is empty' });
      if (records.length > 1000) return res.status(400).json({ error: 'Maximum 1000 rows per import' });

      // Pre-load buildings for name→id resolution
      const { rows: bldgRows } = await query('SELECT id, name FROM buildings WHERE organization_id = $1', [req.orgId]);
      const bldgMap = Object.fromEntries([
        ...bldgRows.map(b => [b.name.toLowerCase(), b.id]),
        ...bldgRows.map(b => [b.id, b.id]),
      ]);

      const results = { imported: 0, skipped: 0, errors: [] };

      for (let i = 0; i < records.length; i++) {
        const row = records[i];
        const rowNum = i + 2; // 1-based + header row
        const rowErrors = [];

        // Required fields
        if (!row.asset_tag?.trim()) rowErrors.push('asset_tag is required');
        if (!row.name?.trim())      rowErrors.push('name is required');
        if (!row.category?.trim())  rowErrors.push('category is required');

        // Text field length limits (match API route validators)
        if (row.asset_tag?.trim().length > 100)      rowErrors.push('asset_tag exceeds 100 characters');
        if (row.name?.trim().length > 200)            rowErrors.push('name exceeds 200 characters');
        if (row.category?.trim().length > 100)        rowErrors.push('category exceeds 100 characters');
        if (row.location && row.location.length > 200)         rowErrors.push('location exceeds 200 characters');
        if (row.manufacturer && row.manufacturer.length > 200) rowErrors.push('manufacturer exceeds 200 characters');
        if (row.model && row.model.length > 200)               rowErrors.push('model exceeds 200 characters');
        if (row.serial_number && row.serial_number.length > 100) rowErrors.push('serial_number exceeds 100 characters');
        if (row.notes && row.notes.length > 2000)              rowErrors.push('notes exceeds 2000 characters');

        // Enum validation
        if (row.status && !VALID.asset.status.includes(row.status)) {
          rowErrors.push(`status "${row.status}" is invalid. Use: ${VALID.asset.status.join(', ')}`);
        }
        if (row.condition && !VALID.asset.condition.includes(row.condition)) {
          rowErrors.push(`condition "${row.condition}" is invalid. Use: ${VALID.asset.condition.join(', ')}`);
        }

        // Numeric validation
        const cost   = row.purchase_cost   ? parseFloat(row.purchase_cost)   : null;
        const crit   = row.criticality_score ? parseInt(row.criticality_score) : 50;
        const health = row.health_score     ? parseInt(row.health_score)       : 100;
        if (cost   !== null && isNaN(cost))    rowErrors.push('purchase_cost must be a number');
        if (isNaN(crit) || crit < 0 || crit > 100)   rowErrors.push('criticality_score must be 0-100');
        if (isNaN(health) || health < 0 || health > 100) rowErrors.push('health_score must be 0-100');

        if (rowErrors.length > 0) {
          results.errors.push({ row: rowNum, asset_tag: row.asset_tag || '(blank)', errors: rowErrors });
          results.skipped++;
          continue;
        }

        // Resolve building
        const buildingId = row.building_id ? (bldgMap[row.building_id.toLowerCase()] || null) : null;

        try {
          await query(
            `INSERT INTO assets (asset_tag,name,category,building_id,location,manufacturer,model,
               serial_number,status,condition,install_date,purchase_cost,criticality_score,health_score,notes,
               last_maintenance,next_maintenance,failure_probability,rul,organization_id)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,CURRENT_DATE,
               CURRENT_DATE + INTERVAL '30 days',0,2000,$16)
             ON CONFLICT (asset_tag,organization_id) DO UPDATE SET
               name=EXCLUDED.name, category=EXCLUDED.category, building_id=EXCLUDED.building_id,
               location=EXCLUDED.location, status=EXCLUDED.status, condition=EXCLUDED.condition,
               updated_at=NOW()`,
            [row.asset_tag.trim(), row.name.trim(), row.category.trim(),
             buildingId, row.location||null, row.manufacturer||null, row.model||null,
             row.serial_number||null, row.status||'operational', row.condition||'good',
             row.install_date||null, cost, crit, health, row.notes||null, req.orgId]
          );
          results.imported++;
        } catch (dbErr) {
          logger.warn('CSV asset import row error', { row: rowNum, error: dbErr.message });
          results.errors.push({ row: rowNum, asset_tag: row.asset_tag, errors: ['Database error — check asset_tag uniqueness and field formats'] });
          results.skipped++;
        }
      }

      await writeAuditLog({
        userId: req.user.id, userName: req.user.name, userRole: req.user.role,
        action: 'create', module: 'assets', ipAddress: req.ip,
        details: `CSV import: ${results.imported} assets imported, ${results.skipped} skipped`,
      });

      logger.info('Asset CSV import', { userId: req.user.id, ...results });
      const status = results.errors.length > 0 && results.imported === 0 ? 422 : 200;
      res.status(status).json({
        message: `Import complete: ${results.imported} imported, ${results.skipped} skipped`,
        ...results,
      });
    } catch (err) {
      if (err.message?.includes('Invalid Record Length')) {
        return res.status(400).json({ error: 'CSV format error: column count mismatch. Ensure all rows have the same number of columns.' });
      }
      next(err);
    }
  }
);

// ── POST /api/import/workorders ───────────────────────────────
router.post('/workorders', authenticate, writeRoles,
  upload.single('file'),
  async (req, res, next) => {
    if (!req.file) return res.status(400).json({ error: 'No file uploaded' });

    try {
      const records = parse(req.file.buffer.toString('utf-8'), {
        columns: true, skip_empty_lines: true, trim: true, bom: true,
      });

      if (records.length === 0) return res.status(400).json({ error: 'CSV file is empty' });
      if (records.length > 1000) return res.status(400).json({ error: 'Maximum 1000 rows per import' });

      // Pre-load asset tag→id mapping
      const { rows: assetRows } = await query('SELECT id, asset_tag FROM assets WHERE organization_id = $1', [req.orgId]);
      const assetMap = Object.fromEntries(assetRows.map(a => [a.asset_tag.toLowerCase(), a.id]));

      // Pre-load building name→id
      const { rows: bldgRows } = await query('SELECT id, name FROM buildings WHERE organization_id = $1', [req.orgId]);
      const bldgMap = Object.fromEntries([
        ...bldgRows.map(b => [b.name.toLowerCase(), b.id]),
        ...bldgRows.map(b => [b.id, b.id]),
      ]);

      // Get next WO sequence — parameterized to avoid SQL literal injection
      let { rows: [{ n: seqStart }] } = await query(
        `SELECT COALESCE(MAX(CAST(SPLIT_PART(wo_number, '-', 3) AS INTEGER)), 0) + 1 AS n
         FROM work_orders
         WHERE organization_id = $1
           AND wo_number LIKE 'WO-' || EXTRACT(YEAR FROM NOW()) || '-%'`,
        [req.orgId]
      );

      const results = { imported: 0, skipped: 0, errors: [] };

      for (let i = 0; i < records.length; i++) {
        const row = records[i];
        const rowNum = i + 2;
        const rowErrors = [];

        if (!row.title?.trim()) rowErrors.push('title is required');

        // Text field length limits (match API route validators)
        if (row.title?.trim().length > 200)           rowErrors.push('title exceeds 200 characters');
        if (row.description && row.description.length > 2000) rowErrors.push('description exceeds 2000 characters');
        if (row.notes && row.notes.length > 2000)     rowErrors.push('notes exceeds 2000 characters');
        if (row.location && row.location.length > 200) rowErrors.push('location exceeds 200 characters');

        if (row.type && !VALID.workorder.type.includes(row.type)) {
          rowErrors.push(`type "${row.type}" invalid. Use: ${VALID.workorder.type.join(', ')}`);
        }
        if (row.priority && !VALID.workorder.priority.includes(row.priority)) {
          rowErrors.push(`priority "${row.priority}" invalid. Use: ${VALID.workorder.priority.join(', ')}`);
        }

        const estHours = row.estimated_hours ? parseFloat(row.estimated_hours) : null;
        if (estHours !== null && isNaN(estHours)) rowErrors.push('estimated_hours must be a number');

        if (rowErrors.length > 0) {
          results.errors.push({ row: rowNum, title: row.title || '(blank)', errors: rowErrors });
          results.skipped++;
          continue;
        }

        const assetId = row.asset_tag ? (assetMap[row.asset_tag.toLowerCase()] || null) : null;
        const bldgId  = row.building_id ? (bldgMap[row.building_id.toLowerCase()] || null) : null;
        const woNum   = `WO-${new Date().getFullYear()}-${String(seqStart++).padStart(5,'0')}`;

        try {
          await query(
            `INSERT INTO work_orders (wo_number,title,type,priority,status,asset_id,building_id,
               description,due_date,estimated_hours,notes,created_by_id,organization_id)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)`,
            [woNum, row.title.trim(), row.type||'corrective', row.priority||'medium',
             row.status||'open', assetId, bldgId, row.description||null,
             row.due_date||null, estHours, row.notes||null, req.user.id, req.orgId]
          );
          results.imported++;
        } catch (dbErr) {
          logger.warn('CSV workorder import row error', { row: rowNum, error: dbErr.message });
          results.errors.push({ row: rowNum, title: row.title, errors: ['Database error — check field formats and constraints'] });
          results.skipped++;
        }
      }

      await writeAuditLog({
        userId: req.user.id, userName: req.user.name, userRole: req.user.role,
        action: 'create', module: 'workorders', ipAddress: req.ip,
        details: `CSV import: ${results.imported} work orders imported, ${results.skipped} skipped`,
      });

      const status = results.errors.length > 0 && results.imported === 0 ? 422 : 200;
      res.status(status).json({
        message: `Import complete: ${results.imported} imported, ${results.skipped} skipped`,
        ...results,
      });
    } catch (err) {
      if (err.message?.includes('Invalid Record Length')) {
        return res.status(400).json({ error: 'CSV format error: column count mismatch.' });
      }
      next(err);
    }
  }
);

// Handle multer errors
router.use((err, _req, res, _next) => {
  if (err.code === 'LIMIT_FILE_SIZE') return res.status(400).json({ error: 'File too large. Maximum 5MB.' });
  if (err.message?.includes('Only .csv')) return res.status(400).json({ error: 'Only .csv files are accepted' });
  logger.warn('CSV upload error', { error: err.message });
  res.status(500).json({ error: 'Upload error' });
});

module.exports = router;
