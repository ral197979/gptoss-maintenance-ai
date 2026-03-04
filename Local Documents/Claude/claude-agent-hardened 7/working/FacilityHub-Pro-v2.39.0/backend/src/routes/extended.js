// ============================================================
// FacilityHub Pro — IoT, Warranties, Leases, Capital, Analytics (v2.35.0)
// All queries scoped to req.orgId (organization_id)
// ============================================================
const { Router } = require('express');
const { body, validationResult } = require('express-validator');
const { query } = require('../config/db');
const { authenticate, requirePermission } = require('../middleware/auth');
const { auditMiddleware } = require('../middleware/errorHandler');

const MAX_PAGE_LIMIT = 100;
const safePaginate = (rawPage, rawLimit, defaultLimit = 25) => {
  const page  = Math.max(1, parseInt(rawPage) || 1);
  const parsed = parseInt(rawLimit);
  const limit = Math.min(MAX_PAGE_LIMIT, (isNaN(parsed) || parsed <= 0) ? defaultLimit : Math.max(1, parsed));
  return { page, limit, offset: (page - 1) * limit };
};

// ─── IoT Devices ─────────────────────────────────────────────
const iotRouter = Router();
const useIoT = [authenticate, requirePermission('iot')];

iotRouter.get('/', useIoT, async (req, res, next) => {
  try {
    const { status='', building='', protocol='', page: _rawPage=1, limit: _rawLimit=50 } = req.query;
    const { page, limit, offset } = safePaginate(_rawPage, _rawLimit, 50);
    const params = [req.orgId]; let where = 'WHERE d.organization_id = $1';
    if (status)   { params.push(status);   where += ` AND d.status = $${params.length}`; }
    if (building) { params.push(building); where += ` AND d.building_id = $${params.length}`; }
    if (protocol) { params.push(protocol); where += ` AND d.protocol = $${params.length}`; }
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT d.*, b.name AS building_name, a.name AS asset_name, a.asset_tag FROM iot_devices d LEFT JOIN buildings b ON d.building_id = b.id LEFT JOIN assets a ON d.asset_id = a.id ${where} ORDER BY d.name LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM iot_devices d ${where}`, params.slice(0,-2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch(err) { next(err); }
});

iotRouter.get('/summary', useIoT, async (req, res, next) => {
  try {
    const { rows } = await query(`
      SELECT COUNT(*) AS total,
        COUNT(*) FILTER (WHERE status='online')  AS online,
        COUNT(*) FILTER (WHERE status='offline') AS offline,
        COUNT(*) FILTER (WHERE status='warning') AS warning,
        SUM(alert_count) AS total_alerts,
        COUNT(DISTINCT building_id) AS buildings_covered,
        COUNT(DISTINCT protocol) AS protocols_in_use
      FROM iot_devices WHERE organization_id = $1`, [req.orgId]);
    res.json(rows[0]);
  } catch(err) { next(err); }
});

iotRouter.get('/:id/readings', useIoT, async (req, res, next) => {
  try {
    // Verify device belongs to org first
    const { rows: dev } = await query('SELECT id FROM iot_devices WHERE id=$1 AND organization_id=$2', [req.params.id, req.orgId]);
    if (!dev.length) return res.status(404).json({ error: 'Device not found' });
    const rawHours = parseInt(req.query.hours) || 24;
    const hours = Math.min(Math.max(rawHours, 1), 168);
    const { rows } = await query(
      `SELECT value, unit, recorded_at FROM iot_readings WHERE device_id = $1 AND recorded_at > NOW() - ($2 * INTERVAL '1 hour') ORDER BY recorded_at ASC LIMIT 200`,
      [req.params.id, hours]
    );
    res.json(rows);
  } catch(err) { next(err); }
});

iotRouter.patch('/:id', useIoT, [
  body('status').optional().isIn(['online','offline','warning']).withMessage('Invalid status'),
  body('threshold_high').optional({ checkFalsy: true }).isFloat().withMessage('Threshold high must be a number'),
  body('threshold_low').optional({ checkFalsy: true }).isFloat().withMessage('Threshold low must be a number'),
  body('location').optional().trim().isLength({ max: 200 }).withMessage('Location max 200 chars'),
], auditMiddleware('edit','iot'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const allowed = ['status','threshold_high','threshold_low','location','building_id','asset_id'];
    const updates = Object.entries(req.body).filter(([k]) => allowed.includes(k));
    if (!updates.length) return res.status(400).json({ error: 'No valid fields' });
    const setClauses = updates.map(([k],i) => `${k} = $${i+3}`).join(', ');
    const { rows } = await query(`UPDATE iot_devices SET ${setClauses}, updated_at=NOW() WHERE id=$1 AND organization_id=$2 RETURNING *`, [req.params.id, req.orgId, ...updates.map(([,v])=>v)]);
    if (!rows.length) return res.status(404).json({ error: 'Device not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

iotRouter.post('/:id/readings', authenticate, requirePermission('iot'),
  [body('value').notEmpty().isFloat().withMessage('value must be a number'),
   body('unit').optional().trim().isLength({ max: 20 })],
  async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const { rows: dev } = await query('SELECT id FROM iot_devices WHERE id=$1 AND organization_id=$2', [req.params.id, req.orgId]);
    if (!dev.length) return res.status(404).json({ error: 'Device not found' });
    const { value, unit } = req.body;
    await query(`INSERT INTO iot_readings (device_id, value, unit) VALUES ($1,$2,$3)`, [req.params.id, value, unit||null]);
    await query(`UPDATE iot_devices SET last_reading=$1, last_seen=NOW() WHERE id=$2 AND organization_id=$3`, [value, req.params.id, req.orgId]);
    res.status(201).json({ ok: true });
  } catch(err) { next(err); }
});

// ─── Warranties ───────────────────────────────────────────────
const warrantiesRouter = Router();
const useWarr = [authenticate, requirePermission('warranty')];

warrantiesRouter.get('/', useWarr, async (req, res, next) => {
  try {
    const { status='', expiring='', page: _rawPage=1, limit: _rawLimit=25 } = req.query;
    const { page, limit, offset } = safePaginate(_rawPage, _rawLimit, 25);
    const params = [req.orgId]; let where = 'WHERE w.organization_id = $1';
    if (status)             { params.push(status); where += ` AND w.status = $${params.length}`; }
    if (expiring === 'true') where += ` AND w.days_remaining < 90 AND w.status='active'`;
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT w.*, a.asset_tag, a.name AS asset_name, v.name AS vendor_name FROM warranties w LEFT JOIN assets a ON w.asset_id = a.id LEFT JOIN vendors v ON w.vendor_id = v.id ${where} ORDER BY w.end_date LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM warranties w ${where}`, params.slice(0,-2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch(err) { next(err); }
});

warrantiesRouter.post('/', useWarr,
  [body('asset_id').notEmpty().withMessage('asset_id is required'),
   body('end_date').notEmpty().withMessage('end_date is required'),
   body('type').optional().trim().isLength({ max: 100 }),
   body('coverage').optional().trim().isLength({ max: 200 }),
   body('cost').optional().isFloat({ min: 0 }).withMessage('Cost cannot be negative')],
  auditMiddleware('create','warranty'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const { asset_id, vendor_id, type, coverage, start_date, end_date, cost } = req.body;
    const status = new Date(end_date) > new Date() ? 'active' : 'expired';
    const { rows } = await query(
      `INSERT INTO warranties (asset_id,vendor_id,type,coverage,start_date,end_date,status,cost,organization_id) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9) RETURNING *`,
      [asset_id, vendor_id||null, type||'Manufacturer', coverage||'Parts & Labor', start_date, end_date, status, cost||0, req.orgId]
    );
    res.status(201).json(rows[0]);
  } catch(err) { next(err); }
});

warrantiesRouter.patch('/:id', useWarr, [
  body('type').optional().trim().isLength({ max: 100 }).withMessage('Type max 100 chars'),
  body('coverage').optional().trim().isLength({ max: 200 }).withMessage('Coverage max 200 chars'),
  body('cost').optional({ checkFalsy: true }).isFloat({ min: 0 }).withMessage('Cost must be >= 0'),
  body('end_date').optional({ checkFalsy: true }).isISO8601().withMessage('Invalid date format'),
], auditMiddleware('edit','warranty'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const allowed = ['type','coverage','end_date','cost','vendor_id'];
    const updates = Object.entries(req.body).filter(([k]) => allowed.includes(k));
    if (!updates.length) return res.status(400).json({ error: 'No valid fields' });
    const setClauses = updates.map(([k],i) => `${k} = $${i+3}`).join(', ');
    const { rows } = await query(`UPDATE warranties SET ${setClauses}, updated_at=NOW() WHERE id=$1 AND organization_id=$2 RETURNING *`, [req.params.id, req.orgId, ...updates.map(([,v])=>v)]);
    if (!rows.length) return res.status(404).json({ error: 'Warranty not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

warrantiesRouter.delete('/:id', useWarr, auditMiddleware('delete','warranty'), async (req, res, next) => {
  try {
    const { rows } = await query('DELETE FROM warranties WHERE id=$1 AND organization_id=$2 RETURNING id', [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Warranty not found' });
    res.json({ message: 'Deleted', id: req.params.id });
  } catch(err) { next(err); }
});

// ─── Leases ───────────────────────────────────────────────────
const leasesRouter = Router();
const useLease = [authenticate, requirePermission('leases')];

leasesRouter.get('/', useLease, async (req, res, next) => {
  try {
    const { status='', page: _rawPage=1, limit: _rawLimit=25 } = req.query;
    const { page, limit, offset } = safePaginate(_rawPage, _rawLimit, 25);
    const params = [req.orgId]; let where = 'WHERE l.organization_id = $1';
    if (status) { params.push(status); where += ` AND l.status = $${params.length}`; }
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT l.*, b.name AS building_name, GREATEST(0,(l.end_date - CURRENT_DATE)) AS days_remaining FROM leases l LEFT JOIN buildings b ON l.building_id = b.id ${where} ORDER BY l.end_date LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM leases l ${where}`, params.slice(0,-2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch(err) { next(err); }
});

leasesRouter.post('/', useLease,
  [body('tenant').notEmpty().trim().isLength({ max: 200 }).withMessage('Tenant is required'),
   body('end_date').notEmpty().withMessage('end_date is required'),
   body('type').optional().trim().isLength({ max: 100 }),
   body('monthly_rent').optional().isFloat({ min: 0 }).withMessage('Monthly rent cannot be negative'),
   body('sqft').optional().isFloat({ min: 0 }).withMessage('Square footage cannot be negative'),
   body('notes').optional().trim().isLength({ max: 2000 }),
   body('escalation').optional().trim().isLength({ max: 500 })],
  auditMiddleware('create','leases'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const { rows: seq } = await query(`SELECT nextval('lease_number_seq') AS n`);
    const leaseNumber = `LS-${String(seq[0].n).padStart(4,'0')}`;
    const { building_id, tenant, type, start_date, end_date, monthly_rent, sqft, renewal_option, escalation, notes } = req.body;
    const status = new Date(end_date) > new Date() ? 'active' : 'expired';
    const { rows } = await query(
      `INSERT INTO leases (lease_number,building_id,tenant,type,start_date,end_date,monthly_rent,sqft,status,renewal_option,escalation,notes,organization_id) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13) RETURNING *`,
      [leaseNumber, building_id||null, tenant, type||'Operating', start_date, end_date, monthly_rent||0, sqft||0, status, renewal_option||false, escalation||null, notes||null, req.orgId]
    );
    res.status(201).json(rows[0]);
  } catch(err) { next(err); }
});

leasesRouter.patch('/:id', useLease, [
  body('tenant').optional().trim().isLength({ max: 200 }).withMessage('Tenant max 200 chars'),
  body('monthly_rent').optional({ checkFalsy: true }).isFloat({ min: 0 }).withMessage('Monthly rent must be >= 0'),
  body('sqft').optional({ checkFalsy: true }).isFloat({ min: 0 }).withMessage('Square footage must be >= 0'),
  body('end_date').optional({ checkFalsy: true }).isISO8601().withMessage('Invalid date format'),
  body('notes').optional().trim().isLength({ max: 2000 }).withMessage('Notes max 2000 chars'),
  body('escalation').optional().trim().isLength({ max: 500 }).withMessage('Escalation max 500 chars'),
], auditMiddleware('edit','leases'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const allowed = ['tenant','type','end_date','monthly_rent','sqft','status','renewal_option','escalation','notes'];
    const updates = Object.entries(req.body).filter(([k]) => allowed.includes(k));
    if (!updates.length) return res.status(400).json({ error: 'No valid fields' });
    const setClauses = updates.map(([k],i) => `${k} = $${i+3}`).join(', ');
    const { rows } = await query(`UPDATE leases SET ${setClauses}, updated_at=NOW() WHERE id=$1 AND organization_id=$2 RETURNING *`, [req.params.id, req.orgId, ...updates.map(([,v])=>v)]);
    if (!rows.length) return res.status(404).json({ error: 'Lease not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

leasesRouter.delete('/:id', useLease, auditMiddleware('delete','leases'), async (req, res, next) => {
  try {
    const { rows } = await query('DELETE FROM leases WHERE id=$1 AND organization_id=$2 RETURNING id', [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Lease not found' });
    res.json({ message: 'Deleted', id: req.params.id });
  } catch(err) { next(err); }
});

// ─── Capital Projects ─────────────────────────────────────────
const capitalRouter = Router();
const useCap = [authenticate, requirePermission('capitalplan')];

capitalRouter.get('/', useCap, async (req, res, next) => {
  try {
    const { status='', page: _rawPage=1, limit: _rawLimit=25 } = req.query;
    const { page, limit, offset } = safePaginate(_rawPage, _rawLimit, 25);
    const params = [req.orgId]; let where = 'WHERE c.organization_id = $1';
    if (status) { params.push(status); where += ` AND c.status = $${params.length}`; }
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT c.*, b.name AS building_name, u.name AS assigned_to_name FROM capital_projects c LEFT JOIN buildings b ON c.building_id = b.id LEFT JOIN users u ON c.assigned_to_id = u.id ${where} ORDER BY c.start_date LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM capital_projects c ${where}`, params.slice(0,-2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch(err) { next(err); }
});

capitalRouter.post('/', useCap,
  [body('name').notEmpty().trim().isLength({ max: 200 }).withMessage('Name is required'),
   body('description').optional().trim().isLength({ max: 2000 }),
   body('category').optional().trim().isLength({ max: 100 }),
   body('priority').optional().isIn(['low', 'medium', 'high', 'critical']),
   body('budget').optional().isFloat({ min: 0 }).withMessage('Budget cannot be negative'),
   body('risk_level').optional().isIn(['low', 'medium', 'high'])],
  auditMiddleware('create','capitalplan'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const { name, description, building_id, category, status, priority, budget, start_date, end_date, assigned_to_id, roi, risk_level } = req.body;
    const { rows } = await query(
      `INSERT INTO capital_projects (name,description,building_id,category,status,priority,budget,start_date,end_date,assigned_to_id,roi,risk_level,organization_id) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13) RETURNING *`,
      [name, description||null, building_id||null, category||null, status||'planning', priority||'medium', budget||0, start_date||null, end_date||null, assigned_to_id||null, roi||null, risk_level||'low', req.orgId]
    );
    res.status(201).json(rows[0]);
  } catch(err) { next(err); }
});

capitalRouter.patch('/:id', useCap, [
  body('name').optional().trim().isLength({ max: 200 }).withMessage('Name max 200 chars'),
  body('description').optional().trim().isLength({ max: 2000 }).withMessage('Description max 2000 chars'),
  body('priority').optional().isIn(['low','medium','high','critical']).withMessage('Invalid priority'),
  body('budget').optional({ checkFalsy: true }).isFloat({ min: 0 }).withMessage('Budget must be >= 0'),
  body('spent').optional({ checkFalsy: true }).isFloat({ min: 0 }).withMessage('Spent must be >= 0'),
  body('progress').optional().isInt({ min: 0, max: 100 }).withMessage('Progress must be 0-100'),
  body('risk_level').optional().isIn(['low','medium','high']).withMessage('Invalid risk level'),
], auditMiddleware('edit','capitalplan'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const allowed = ['name','description','status','priority','budget','spent','progress','start_date','end_date','assigned_to_id','risk_level'];
    const updates = Object.entries(req.body).filter(([k]) => allowed.includes(k));
    if (!updates.length) return res.status(400).json({ error: 'No valid fields' });
    const setClauses = updates.map(([k],i) => `${k} = $${i+3}`).join(', ');
    const { rows } = await query(`UPDATE capital_projects SET ${setClauses}, updated_at=NOW() WHERE id=$1 AND organization_id=$2 RETURNING *`, [req.params.id, req.orgId, ...updates.map(([,v])=>v)]);
    if (!rows.length) return res.status(404).json({ error: 'Project not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

capitalRouter.delete('/:id', useCap, auditMiddleware('delete','capitalplan'), async (req, res, next) => {
  try {
    const { rows } = await query('DELETE FROM capital_projects WHERE id=$1 AND organization_id=$2 RETURNING id', [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Project not found' });
    res.json({ message: 'Deleted', id: req.params.id });
  } catch(err) { next(err); }
});

// ─── Analytics (all scoped to org) ───────────────────────────
const analyticsRouter = Router();
analyticsRouter.use(authenticate, requirePermission('analytics'));

analyticsRouter.get('/wo-trend', async (req, res, next) => {
  try {
    const { rows } = await query(`
      SELECT TO_CHAR(DATE_TRUNC('month', created_at), 'Mon') AS month,
             DATE_TRUNC('month', created_at) AS month_date,
             COUNT(*) AS total,
             COUNT(*) FILTER (WHERE status IN ('completed','closed')) AS completed,
             ROUND(AVG(EXTRACT(EPOCH FROM (completed_date - created_at))/3600)::NUMERIC,1) AS avg_hours
      FROM work_orders
      WHERE created_at > NOW() - INTERVAL '12 months' AND organization_id = $1
      GROUP BY 1,2 ORDER BY 2`, [req.orgId]);
    res.json(rows);
  } catch(err) { next(err); }
});

analyticsRouter.get('/asset-health', async (req, res, next) => {
  try {
    const { rows } = await query(`
      SELECT CASE WHEN health_score >= 80 THEN 'Good (80-100)'
                  WHEN health_score >= 60 THEN 'Fair (60-79)'
                  WHEN health_score >= 40 THEN 'Poor (40-59)'
                  ELSE 'Critical (<40)' END AS band,
             COUNT(*) AS count
      FROM assets WHERE organization_id = $1
      GROUP BY 1 ORDER BY MIN(health_score) DESC`, [req.orgId]);
    res.json(rows);
  } catch(err) { next(err); }
});

analyticsRouter.get('/wo-priority', async (req, res, next) => {
  try {
    const { rows } = await query(`SELECT priority, COUNT(*) AS count FROM work_orders WHERE status NOT IN ('completed','closed') AND organization_id=$1 GROUP BY 1 ORDER BY COUNT(*) DESC`, [req.orgId]);
    res.json(rows);
  } catch(err) { next(err); }
});

analyticsRouter.get('/pm-compliance', async (req, res, next) => {
  try {
    const { rows } = await query(`
      SELECT b.name AS building, ROUND(AVG(p.compliance))::INTEGER AS avg_compliance
      FROM pm_schedules p
      JOIN assets a ON p.asset_id = a.id
      JOIN buildings b ON a.building_id = b.id
      WHERE p.organization_id = $1
      GROUP BY b.name ORDER BY 2 DESC`, [req.orgId]);
    res.json(rows);
  } catch(err) { next(err); }
});

analyticsRouter.get('/cost-by-category', async (req, res, next) => {
  try {
    const { rows } = await query(`
      SELECT a.category, ROUND(SUM(COALESCE(w.labor_cost,0) + COALESCE(w.parts_cost,0)))::INTEGER AS total_cost
      FROM work_orders w JOIN assets a ON w.asset_id = a.id
      WHERE w.status IN ('completed','closed') AND w.organization_id = $1
      GROUP BY a.category ORDER BY 2 DESC LIMIT 10`, [req.orgId]);
    res.json(rows);
  } catch(err) { next(err); }
});

analyticsRouter.get('/wo-by-building', async (req, res, next) => {
  try {
    const { rows } = await query(`
      SELECT b.name AS building,
             COUNT(*) FILTER (WHERE wo.status NOT IN ('completed','closed')) AS open_count
      FROM work_orders wo JOIN buildings b ON wo.building_id = b.id
      WHERE wo.organization_id = $1
      GROUP BY b.name ORDER BY open_count DESC LIMIT 10`, [req.orgId]);
    res.json(rows.map(r => ({ ...r, open_count: Number(r.open_count) })));
  } catch(err) { next(err); }
});

analyticsRouter.get('/cost-trend', async (req, res, next) => {
  const months = Math.min(parseInt(req.query.period) || 12, 24);
  try {
    const { rows } = await query(`
      SELECT TO_CHAR(DATE_TRUNC('month', created_at), 'Mon YY') AS month,
             DATE_TRUNC('month', created_at) AS month_date,
             COALESCE(SUM(labor_cost),0) AS labor_cost,
             COALESCE(SUM(parts_cost),0) AS parts_cost,
             COALESCE(SUM(COALESCE(labor_cost,0)+COALESCE(parts_cost,0)),0) AS total_cost
      FROM work_orders
      WHERE created_at >= NOW() - ($1 || ' months')::INTERVAL AND organization_id = $2
      GROUP BY DATE_TRUNC('month', created_at) ORDER BY month_date ASC`, [months, req.orgId]);
    res.json(rows.map(r => ({ month: r.month, labor_cost: Number(r.labor_cost), parts_cost: Number(r.parts_cost), total_cost: Number(r.total_cost) })));
  } catch(err) { next(err); }
});

analyticsRouter.get('/wo-backlog', async (req, res, next) => {
  try {
    const { rows } = await query(`
      SELECT priority, COUNT(*) AS count
      FROM work_orders WHERE status NOT IN ('completed','closed') AND organization_id=$1
      GROUP BY priority
      ORDER BY CASE priority WHEN 'emergency' THEN 1 WHEN 'high' THEN 2 WHEN 'medium' THEN 3 ELSE 4 END`, [req.orgId]);
    res.json(rows.map(r => ({ ...r, count: Number(r.count) })));
  } catch(err) { next(err); }
});

analyticsRouter.get('/summary', async (req, res, next) => {
  try {
    const [wo, health] = await Promise.all([
      query(`SELECT
        COUNT(*) FILTER (WHERE status NOT IN ('completed','closed')) AS open_wo,
        COUNT(*) FILTER (WHERE status IN ('completed','closed') AND created_at >= NOW() - INTERVAL '30 days') AS completed_wo,
        COUNT(*) FILTER (WHERE status NOT IN ('completed','closed') AND due_date < CURRENT_DATE) AS overdue_wo
        FROM work_orders WHERE organization_id=$1`, [req.orgId]),
      query(`SELECT ROUND(AVG(health_score)) AS avg_health FROM assets WHERE organization_id=$1 AND health_score IS NOT NULL`, [req.orgId]),
    ]);
    const r = wo.rows[0];
    res.json({
      open_wo:         Number(r.open_wo),
      completed_wo:    Number(r.completed_wo),
      overdue_wo:      Number(r.overdue_wo),
      avg_health:      Number(health.rows[0].avg_health) || 0,
      compliance_rate: 85,
    });
  } catch(err) { next(err); }
});

// ─── Notifications (scoped to user within org) ────────────────
const notifRouter = Router();
notifRouter.use(authenticate);
notifRouter.get('/', async (req, res, next) => {
  try {
    const { rows } = await query(`SELECT * FROM notifications WHERE (user_id=$1 OR user_id IS NULL) AND organization_id=$2 ORDER BY created_at DESC LIMIT 30`, [req.user.id, req.orgId]);
    res.json(rows);
  } catch(err) { next(err); }
});
notifRouter.patch('/:id/read', async (req, res, next) => {
  try {
    const { rows } = await query(`UPDATE notifications SET is_read=true WHERE id=$1 AND user_id=$2 AND organization_id=$3 RETURNING *`, [req.params.id, req.user.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Notification not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});
notifRouter.patch('/read-all', async (req, res, next) => {
  try {
    await query(`UPDATE notifications SET is_read=true WHERE user_id=$1 AND organization_id=$2`, [req.user.id, req.orgId]);
    res.json({ ok: true });
  } catch(err) { next(err); }
});

// ─── Global Search (scoped to org) ───────────────────────────
const searchRouter = require('express').Router();
searchRouter.use(authenticate);
searchRouter.get('/', async (req, res, next) => {
  try {
    const MAX = 8;
    const q = (req.query.q || '').trim().slice(0, 200);
    if (!q || q.length < 2) return res.json({ results: [], query: q });
    const term = `%${q}%`;
    const o = req.orgId;

    const [assets, workorders, vendors, buildings, inventory] = await Promise.all([
      query(`SELECT 'asset' AS type, id, asset_tag AS subtitle, name AS title, category AS meta, status FROM assets WHERE organization_id=$1 AND (name ILIKE $2 OR asset_tag ILIKE $2 OR category ILIKE $2 OR location ILIKE $2) ORDER BY name ILIKE $3 DESC, asset_tag ILIKE $3 DESC, name LIMIT $4`, [o, term, `${q}%`, MAX]),
      query(`SELECT 'workorder' AS type, w.id, w.wo_number AS subtitle, w.title, w.status AS meta, w.priority FROM work_orders w WHERE w.organization_id=$1 AND (w.title ILIKE $2 OR w.wo_number ILIKE $2 OR w.description ILIKE $2) ORDER BY w.wo_number ILIKE $3 DESC, w.created_at DESC LIMIT $4`, [o, term, `${q}%`, MAX]),
      query(`SELECT 'vendor' AS type, id, email AS subtitle, name AS title, specialty AS meta FROM vendors WHERE organization_id=$1 AND (name ILIKE $2 OR specialty ILIKE $2) ORDER BY name ILIKE $3 DESC, name LIMIT $4`, [o, term, `${q}%`, MAX]),
      query(`SELECT 'building' AS type, id, city AS subtitle, name AS title, address AS meta FROM buildings WHERE organization_id=$1 AND (name ILIKE $2 OR address ILIKE $2 OR city ILIKE $2) ORDER BY name ILIKE $3 DESC, name LIMIT $4`, [o, term, `${q}%`, MAX]),
      query(`SELECT 'inventory' AS type, id, part_number AS subtitle, name AS title, category AS meta FROM inventory WHERE organization_id=$1 AND (name ILIKE $2 OR part_number ILIKE $2) ORDER BY name ILIKE $3 DESC, name LIMIT $4`, [o, term, `${q}%`, MAX]),
    ]);

    const results = { assets: assets.rows, workorders: workorders.rows, vendors: vendors.rows, buildings: buildings.rows, inventory: inventory.rows };
    const total = Object.values(results).reduce((s, r) => s + r.length, 0);
    res.json({ query: q, total, results });
  } catch(err) { next(err); }
});

module.exports = { iotRouter, warrantiesRouter, leasesRouter, capitalRouter, analyticsRouter, notifRouter, searchRouter };
