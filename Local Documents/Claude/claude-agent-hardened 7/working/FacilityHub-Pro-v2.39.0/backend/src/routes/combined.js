// ============================================================
// FacilityHub Pro — Combined CRUD Routes (v2.35.0)
// All queries scoped to req.orgId (organization_id)
// ============================================================
const { Router } = require('express');
const { body, validationResult } = require('express-validator');
const { query } = require('../config/db');
const { authenticate, requirePermission, requireRole } = require('../middleware/auth');
const { auditMiddleware } = require('../middleware/errorHandler');
const bcrypt = require('bcryptjs');

const MAX_PAGE_LIMIT = 100;
const safePaginate = (rawPage, rawLimit, defaultLimit = 25) => {
  const page  = Math.max(1, parseInt(rawPage) || 1);
  const parsed = parseInt(rawLimit);
  const limit = Math.min(MAX_PAGE_LIMIT, (isNaN(parsed) || parsed <= 0) ? defaultLimit : Math.max(1, parsed));
  return { page, limit, offset: (page - 1) * limit };
};

// ─── INVENTORY ──────────────────────────────────────────────
const inventoryRouter = Router();
const useInv = [authenticate, requirePermission('inventory')];

inventoryRouter.get('/', useInv, async (req, res, next) => {
  try {
    const { search='', category='', low_stock='', page: _rawPage=1, limit: _rawLimit=25 } = req.query;
    const { page, limit, offset } = safePaginate(_rawPage, _rawLimit, 25);
    const params = [req.orgId]; let where = 'WHERE i.organization_id = $1';
    if (search)   { params.push(`%${search}%`); where += ` AND (i.part_number ILIKE $${params.length} OR i.name ILIKE $${params.length})`; }
    if (category) { params.push(category); where += ` AND i.category = $${params.length}`; }
    if (low_stock === 'true') where += ` AND i.quantity <= i.reorder_point`;
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT i.*, b.name AS building_name FROM inventory i LEFT JOIN buildings b ON i.building_id = b.id AND b.organization_id = $1 ${where} ORDER BY i.part_number LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM inventory i ${where}`, params.slice(0,-2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch(err) { next(err); }
});

inventoryRouter.get('/:id', useInv, async (req, res, next) => {
  try {
    const { rows } = await query('SELECT i.*, b.name AS building_name FROM inventory i LEFT JOIN buildings b ON i.building_id = b.id WHERE i.id = $1 AND i.organization_id = $2', [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Part not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

const validateInventory = [
  body('part_number').notEmpty().trim().withMessage('Part number is required'),
  body('name').notEmpty().trim().withMessage('Name is required'),
  body('quantity').optional().isInt({ min: 0 }),
  body('unit_cost').optional().isFloat({ min: 0 }),
  body('reorder_point').optional().isInt({ min: 0 }),
  body('lead_time_days').optional().isInt({ min: 0 }),
];

inventoryRouter.post('/', useInv, validateInventory, auditMiddleware('create','inventory'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const { part_number, name, description, category, manufacturer, quantity, min_quantity,
            max_quantity, unit_cost, location, building_id, uom, reorder_point, lead_time_days, supplier } = req.body;
    const dup = await query('SELECT id FROM inventory WHERE part_number = $1 AND organization_id = $2', [part_number, req.orgId]);
    if (dup.rows.length) return res.status(409).json({ error: 'Part number already exists' });
    const { rows } = await query(
      `INSERT INTO inventory (part_number,name,description,category,manufacturer,quantity,min_quantity,max_quantity,unit_cost,location,building_id,uom,reorder_point,lead_time_days,supplier,organization_id)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16) RETURNING *`,
      [part_number, name, description||null, category||null, manufacturer||null,
       quantity||0, min_quantity||10, max_quantity||100, unit_cost||null,
       location||null, building_id||null, uom||'Each', reorder_point||15, lead_time_days||7, supplier||null, req.orgId]
    );
    res.status(201).json(rows[0]);
  } catch(err) {
    if (err.code === '23505') return res.status(409).json({ error: 'Part number already exists' });
    next(err);
  }
});

inventoryRouter.patch('/:id', useInv, [
  body('quantity').optional().isInt({ min: 0 }).withMessage('Quantity must be >= 0'),
  body('min_quantity').optional().isInt({ min: 0 }).withMessage('Min quantity must be >= 0'),
  body('max_quantity').optional().isInt({ min: 0 }).withMessage('Max quantity must be >= 0'),
  body('unit_cost').optional().isFloat({ min: 0 }).withMessage('Unit cost must be >= 0'),
  body('reorder_point').optional().isInt({ min: 0 }).withMessage('Reorder point must be >= 0'),
  body('lead_time_days').optional().isInt({ min: 0 }).withMessage('Lead time must be >= 0'),
  body('name').optional().trim().isLength({ max: 200 }).withMessage('Name too long'),
], auditMiddleware('edit','inventory'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const allowed = ['name','description','category','quantity','min_quantity','max_quantity',
                     'unit_cost','location','building_id','uom','reorder_point','lead_time_days','supplier'];
    const updates = Object.entries(req.body).filter(([k]) => allowed.includes(k));
    if (!updates.length) return res.status(400).json({ error: 'No valid fields' });
    const setClauses = updates.map(([k],i) => `${k} = $${i+3}`).join(', ');
    const { rows } = await query(`UPDATE inventory SET ${setClauses}, updated_at = NOW() WHERE id = $1 AND organization_id = $2 RETURNING *`, [req.params.id, req.orgId, ...updates.map(([,v])=>v)]);
    if (!rows.length) return res.status(404).json({ error: 'Part not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

inventoryRouter.delete('/:id', useInv, auditMiddleware('delete','inventory'), async (req, res, next) => {
  try {
    const { rows } = await query('DELETE FROM inventory WHERE id = $1 AND organization_id = $2 RETURNING id', [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Part not found' });
    res.json({ message: 'Deleted', id: req.params.id });
  } catch(err) { next(err); }
});

// ─── VENDORS ────────────────────────────────────────────────
const vendorsRouter = Router();
const useVend = [authenticate, requirePermission('vendors')];

vendorsRouter.get('/', useVend, async (req, res, next) => {
  try {
    const { search='', specialty='', active='', page: _rawPage=1, limit: _rawLimit=25 } = req.query;
    const { page, limit, offset } = safePaginate(_rawPage, _rawLimit, 25);
    const params = [req.orgId]; let where = 'WHERE organization_id = $1';
    if (search)    { params.push(`%${search}%`);  where += ` AND (name ILIKE $${params.length} OR email ILIKE $${params.length})`; }
    if (specialty) { params.push(specialty);       where += ` AND specialty = $${params.length}`; }
    if (active === 'true') where += ` AND is_active = true`;
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT * FROM vendors ${where} ORDER BY name LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM vendors ${where}`, params.slice(0,-2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch(err) { next(err); }
});

vendorsRouter.get('/:id', useVend, async (req, res, next) => {
  try {
    const { rows } = await query('SELECT * FROM vendors WHERE id = $1 AND organization_id = $2', [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Vendor not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

const validateVendor = [
  body('name').notEmpty().trim().withMessage('Vendor name is required'),
  body('email').optional({ checkFalsy: true }).isEmail().normalizeEmail(),
  body('rating').optional({ checkFalsy: true }).isFloat({ min: 0, max: 5 }),
  body('insurance_expiry').optional({ checkFalsy: true }).isISO8601(),
];

vendorsRouter.post('/', useVend, validateVendor, auditMiddleware('create','vendors'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const { name, contact_name, email, phone, address, city, state, specialty,
            rating, response_time, completion_rate, certifications, insurance_expiry } = req.body;
    const { rows } = await query(
      `INSERT INTO vendors (name,contact_name,email,phone,address,city,state,specialty,rating,response_time,completion_rate,certifications,insurance_expiry,organization_id)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14) RETURNING *`,
      [name, contact_name||null, email||null, phone||null, address||null, city||null, state||null,
       specialty||null, rating||null, response_time||null, completion_rate||null,
       certifications||[], insurance_expiry||null, req.orgId]
    );
    res.status(201).json(rows[0]);
  } catch(err) { next(err); }
});

vendorsRouter.patch('/:id', useVend, [
  body('name').optional().trim().isLength({ min: 1, max: 200 }).withMessage('Name must be 1-200 characters'),
  body('email').optional({ checkFalsy: true }).isEmail().normalizeEmail().withMessage('Invalid email'),
  body('rating').optional({ checkFalsy: true }).isFloat({ min: 0, max: 5 }).withMessage('Rating must be 0-5'),
  body('insurance_expiry').optional({ checkFalsy: true }).isISO8601().withMessage('Invalid date format'),
], auditMiddleware('edit','vendors'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const allowed = ['name','contact_name','email','phone','address','city','state','specialty',
                     'rating','response_time','completion_rate','is_active','certifications','insurance_expiry'];
    const updates = Object.entries(req.body).filter(([k]) => allowed.includes(k));
    if (!updates.length) return res.status(400).json({ error: 'No valid fields' });
    const setClauses = updates.map(([k],i) => `${k} = $${i+3}`).join(', ');
    const { rows } = await query(`UPDATE vendors SET ${setClauses}, updated_at = NOW() WHERE id = $1 AND organization_id = $2 RETURNING *`, [req.params.id, req.orgId, ...updates.map(([,v])=>v)]);
    if (!rows.length) return res.status(404).json({ error: 'Vendor not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

vendorsRouter.delete('/:id', useVend, auditMiddleware('delete','vendors'), async (req, res, next) => {
  try {
    const { rows } = await query('DELETE FROM vendors WHERE id = $1 AND organization_id = $2 RETURNING id', [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Vendor not found' });
    res.json({ message: 'Deleted', id: req.params.id });
  } catch(err) { next(err); }
});

// ─── SERVICE REQUESTS ───────────────────────────────────────
const srRouter = Router();
const useSR = [authenticate, requirePermission('requests')];
const nextSRNumber = async () => {
  const { rows } = await query(`SELECT nextval('sr_number_seq') AS n`);
  return `SR-${new Date().getFullYear()}-${String(rows[0].n).padStart(4,'0')}`;
};

srRouter.get('/', useSR, async (req, res, next) => {
  try {
    const { status='', priority='', building='', search='', page: _rawPage=1, limit: _rawLimit=25 } = req.query;
    const { page, limit, offset } = safePaginate(_rawPage, _rawLimit, 25);
    const params = [req.orgId]; let where = 'WHERE s.organization_id = $1';
    if (status)   { params.push(status);        where += ` AND s.status = $${params.length}`; }
    if (priority) { params.push(priority);      where += ` AND s.priority = $${params.length}`; }
    if (building) { params.push(building);      where += ` AND s.building_id = $${params.length}`; }
    if (search)   { params.push(`%${search}%`); where += ` AND (s.title ILIKE $${params.length} OR s.sr_number ILIKE $${params.length})`; }
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT s.*, b.name AS building_name, u.name AS assigned_to_name, wo.wo_number AS work_order_number FROM service_requests s LEFT JOIN buildings b ON s.building_id = b.id LEFT JOIN users u ON s.assigned_to_id = u.id LEFT JOIN work_orders wo ON s.linked_wo_id = wo.id ${where} ORDER BY s.created_at DESC LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM service_requests s ${where}`, params.slice(0,-2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch(err) { next(err); }
});

const validateSR = [
  body('title').notEmpty().trim().withMessage('Title is required'),
  body('priority').optional().isIn(['low','medium','high','emergency']),
];

srRouter.post('/', useSR, validateSR, auditMiddleware('create','requests'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const srNumber = await nextSRNumber();
    const { title, description, submitted_by, building_id, location, priority } = req.body;
    const { rows } = await query(
      `INSERT INTO service_requests (sr_number,title,description,submitted_by,building_id,location,priority,organization_id)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8) RETURNING *`,
      [srNumber, title, description||null, submitted_by||'Anonymous', building_id||null, location||null, priority||'medium', req.orgId]
    );
    res.status(201).json(rows[0]);
  } catch(err) { next(err); }
});

srRouter.patch('/:id', useSR, [
  body('status').optional().isIn(['new','assigned','in-progress','completed','cancelled']).withMessage('Invalid status'),
  body('priority').optional().isIn(['low','medium','high','emergency']).withMessage('Invalid priority'),
  body('description').optional().trim().isLength({ max: 2000 }).withMessage('Description too long'),
], auditMiddleware('edit','requests'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const allowed = ['status','priority','assigned_to_id','linked_wo_id','description'];
    const updates = Object.entries(req.body).filter(([k]) => allowed.includes(k));
    if (!updates.length) return res.status(400).json({ error: 'No valid fields' });
    const setClauses = updates.map(([k],i) => `${k} = $${i+3}`).join(', ');
    const { rows } = await query(`UPDATE service_requests SET ${setClauses}, updated_at = NOW() WHERE id = $1 AND organization_id = $2 RETURNING *`, [req.params.id, req.orgId, ...updates.map(([,v])=>v)]);
    if (!rows.length) return res.status(404).json({ error: 'Service request not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

srRouter.delete('/:id', useSR, auditMiddleware('delete','requests'), async (req, res, next) => {
  try {
    const { rows } = await query('DELETE FROM service_requests WHERE id = $1 AND organization_id = $2 RETURNING id', [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Service request not found' });
    res.json({ success: true, id: req.params.id });
  } catch(err) { next(err); }
});

srRouter.post('/:id/convert', useSR, auditMiddleware('edit','requests'), async (req, res, next) => {
  try {
    const { rows: [sr] } = await query('SELECT * FROM service_requests WHERE id = $1 AND organization_id = $2', [req.params.id, req.orgId]);
    if (!sr) return res.status(404).json({ error: 'Service request not found' });
    const { rows: [seq] } = await query(`SELECT nextval('wo_number_seq') AS n`);
    const woNumber = `WO-${new Date().getFullYear()}-${String(seq.n).padStart(5,'0')}`;
    const { rows: [wo] } = await query(
      `INSERT INTO work_orders (wo_number,title,description,type,priority,building_id,location,status,created_by_id,organization_id)
       VALUES ($1,$2,$3,'corrective',$4,$5,$6,'open',$7,$8) RETURNING *`,
      [woNumber, sr.title, sr.description, sr.priority, sr.building_id, sr.location, req.user.id, req.orgId]
    );
    await query('UPDATE service_requests SET status=$1, linked_wo_id=$2 WHERE id=$3 AND organization_id=$4', ['assigned', wo.id, sr.id, req.orgId]);
    res.json({ ...wo, sr_id: sr.id });
  } catch(err) { next(err); }
});

// ─── COMPLIANCE ─────────────────────────────────────────────
const complianceRouter = Router();
const useComp = [authenticate, requirePermission('compliance')];

complianceRouter.get('/', useComp, async (req, res, next) => {
  try {
    const { status='', building='', page: _rawPage=1, limit: _rawLimit=25 } = req.query;
    const { page, limit, offset } = safePaginate(_rawPage, _rawLimit, 25);
    const params = [req.orgId]; let where = 'WHERE c.organization_id = $1';
    if (status)   { params.push(status);   where += ` AND c.status = $${params.length}`; }
    if (building) { params.push(building); where += ` AND c.building_id = $${params.length}`; }
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT c.*, b.name AS building_name FROM compliance_checklists c LEFT JOIN buildings b ON c.building_id = b.id AND b.organization_id = $1 ${where} ORDER BY c.next_inspection LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM compliance_checklists c ${where}`, params.slice(0,-2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch(err) { next(err); }
});

complianceRouter.post('/', useComp, [
  body('regulation').notEmpty().trim().isLength({ max: 200 }).withMessage('Regulation required (max 200 chars)'),
  body('name').notEmpty().trim().isLength({ max: 200 }).withMessage('Name required (max 200 chars)'),
  body('items').optional().isInt({ min: 0 }).withMessage('Items must be >= 0'),
], auditMiddleware('create','compliance'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const { regulation, name, building_id, frequency, next_inspection, items } = req.body;
    const { rows } = await query(
      `INSERT INTO compliance_checklists (regulation,name,building_id,frequency,next_inspection,items,organization_id)
       VALUES ($1,$2,$3,$4,$5,$6,$7) RETURNING *`,
      [regulation, name, building_id||null, frequency||null, next_inspection||null, items||0, req.orgId]
    );
    res.status(201).json(rows[0]);
  } catch(err) { next(err); }
});

complianceRouter.patch('/:id', useComp, [
  body('status').optional().isIn(['pending','in-progress','passed','failed','overdue']).withMessage('Invalid status'),
  body('score').optional().isFloat({ min: 0, max: 100 }).withMessage('Score must be 0-100'),
  body('findings').optional().isInt({ min: 0 }).withMessage('Findings must be >= 0'),
  body('completed_items').optional().isInt({ min: 0 }).withMessage('Completed items must be >= 0'),
], auditMiddleware('edit','compliance'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const allowed = ['status','score','findings','completed_items','last_inspection','next_inspection','inspector_id'];
    const updates = Object.entries(req.body).filter(([k]) => allowed.includes(k));
    if (!updates.length) return res.status(400).json({ error: 'No valid fields' });
    const setClauses = updates.map(([k],i) => `${k} = $${i+3}`).join(', ');
    const { rows } = await query(`UPDATE compliance_checklists SET ${setClauses}, updated_at = NOW() WHERE id = $1 AND organization_id = $2 RETURNING *`, [req.params.id, req.orgId, ...updates.map(([,v])=>v)]);
    if (!rows.length) return res.status(404).json({ error: 'Checklist not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

complianceRouter.delete('/:id', useComp, requireRole('admin','facility_manager','operations_manager'), auditMiddleware('delete','compliance'), async (req, res, next) => {
  try {
    const { rows } = await query('DELETE FROM compliance_checklists WHERE id=$1 AND organization_id=$2 RETURNING id', [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Checklist not found' });
    res.json({ message: 'Deleted', id: req.params.id });
  } catch(err) { next(err); }
});

// ─── KEYS ────────────────────────────────────────────────────
const keysRouter = Router();
const useKeys = [authenticate, requirePermission('keys')];

keysRouter.get('/', useKeys, async (req, res, next) => {
  try {
    const { status='', building='', page: _rawPage=1, limit: _rawLimit=25 } = req.query;
    const { page, limit, offset } = safePaginate(_rawPage, _rawLimit, 25);
    const params = [req.orgId]; let where = 'WHERE k.organization_id = $1';
    if (status)   { params.push(status);   where += ` AND k.status = $${params.length}`; }
    if (building) { params.push(building); where += ` AND k.building_id = $${params.length}`; }
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT k.*, b.name AS building_name, u.name AS checked_out_to_name FROM keys_inventory k LEFT JOIN buildings b ON k.building_id = b.id LEFT JOIN users u ON k.checked_out_to = u.id ${where} ORDER BY k.key_id LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM keys_inventory k ${where}`, params.slice(0,-2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch(err) { next(err); }
});

keysRouter.patch('/:id/checkout', useKeys, [body('user_id').notEmpty().isUUID()], auditMiddleware('edit','keys'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const { rows } = await query(
      `UPDATE keys_inventory SET status='checked-out', checked_out_to=$1, checked_out_date=CURRENT_DATE WHERE id=$2 AND organization_id=$3 AND status='available' RETURNING *`,
      [req.body.user_id, req.params.id, req.orgId]
    );
    if (!rows.length) return res.status(409).json({ error: 'Key not available or not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

keysRouter.patch('/:id/return', useKeys, auditMiddleware('edit','keys'), async (req, res, next) => {
  try {
    const { rows } = await query(
      `UPDATE keys_inventory SET status='available', checked_out_to=NULL, checked_out_date=NULL WHERE id=$1 AND organization_id=$2 RETURNING *`,
      [req.params.id, req.orgId]
    );
    if (!rows.length) return res.status(404).json({ error: 'Key not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

// ─── AUDIT LOG ──────────────────────────────────────────────
const auditRouter = Router();
auditRouter.get('/', authenticate, requireRole('admin','facility_manager','operations_manager'), async (req, res, next) => {
  try {
    const { module: modFilter='', action: actionFilter='', page: _rawPage=1, limit: _rawLimit=50 } = req.query;
    const { page, limit, offset } = safePaginate(_rawPage, _rawLimit, 50);
    const params = [req.orgId]; let where = 'WHERE organization_id = $1';
    if (modFilter)    { params.push(modFilter);    where += ` AND module = $${params.length}`; }
    if (actionFilter) { params.push(actionFilter); where += ` AND action = $${params.length}`; }
    params.push(limit, offset);
    const { rows } = await query(`SELECT * FROM audit_log ${where} ORDER BY created_at DESC LIMIT $${params.length-1} OFFSET $${params.length}`, params);
    res.json({ data: rows, page, limit });
  } catch(err) { next(err); }
});

// ─── BUILDINGS ──────────────────────────────────────────────
const buildingsRouter = Router();
buildingsRouter.get('/', authenticate, async (req, res, next) => {
  try {
    const { rows } = await query('SELECT * FROM buildings WHERE organization_id = $1 ORDER BY name', [req.orgId]);
    res.json(rows);
  } catch(err) { next(err); }
});
buildingsRouter.post('/', authenticate, requireRole('admin','facility_manager','operations_manager'), [
  body('name').notEmpty().trim().isLength({ max: 200 }).withMessage('Building name required (max 200 chars)'),
  body('sqft').optional({ checkFalsy: true }).isFloat({ min: 0 }).withMessage('Square footage must be >= 0'),
  body('floors').optional({ checkFalsy: true }).isInt({ min: 0 }).withMessage('Floors must be >= 0'),
  body('year_built').optional({ checkFalsy: true }).isInt({ min: 1800, max: 2100 }).withMessage('Year must be 1800-2100'),
  body('type').optional().trim().isLength({ max: 100 }).withMessage('Type max 100 characters'),
], async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const { name, address, city, state, zip, sqft, floors, year_built, type } = req.body;
    const { rows } = await query(
      `INSERT INTO buildings (name,address,city,state,zip,sqft,floors,year_built,type,organization_id) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10) RETURNING *`,
      [name, address||null, city||null, state||null, zip||null, sqft||null, floors||null, year_built||null, type||null, req.orgId]
    );
    res.status(201).json(rows[0]);
  } catch(err) { next(err); }
});

// ─── DASHBOARD STATS ────────────────────────────────────────
const dashboardRouter = Router();
dashboardRouter.get('/stats', authenticate, async (req, res, next) => {
  try {
    const o = req.orgId;
    const [assets, wos, inv, iot, warranties, compliance, srs] = await Promise.all([
      query(`SELECT COUNT(*) as total, COUNT(*) FILTER (WHERE status='operational') as operational FROM assets WHERE organization_id=$1`, [o]),
      query(`SELECT COUNT(*) as open, COUNT(*) FILTER (WHERE due_date < CURRENT_DATE AND status NOT IN ('completed','closed')) as overdue FROM work_orders WHERE status NOT IN ('completed','closed') AND organization_id=$1`, [o]),
      query(`SELECT COUNT(*) as low_stock FROM inventory WHERE quantity <= reorder_point AND organization_id=$1`, [o]),
      query(`SELECT COUNT(*) as total, COUNT(*) FILTER (WHERE status='online') as online FROM iot_devices WHERE organization_id=$1`, [o]),
      query(`SELECT COUNT(*) as active, COUNT(*) FILTER (WHERE days_remaining < 90 AND status='active') as expiring FROM warranties WHERE organization_id=$1`, [o]),
      query(`SELECT COUNT(*) as overdue FROM compliance_checklists WHERE status='overdue' AND organization_id=$1`, [o]),
      query(`SELECT COUNT(*) as pending FROM service_requests WHERE status='new' AND organization_id=$1`, [o]),
    ]);
    res.json({
      assets:         assets.rows[0],
      workOrders:     wos.rows[0],
      inventory:      inv.rows[0],
      iot:            iot.rows[0],
      warranties:     warranties.rows[0],
      compliance:     compliance.rows[0],
      serviceRequests:srs.rows[0],
    });
  } catch(err) { next(err); }
});

// ─── USERS (Admin only, scoped to org) ──────────────────────
const usersRouter = Router();
usersRouter.use(authenticate);

usersRouter.get('/', requireRole('admin','facility_manager'), async (req, res, next) => {
  try {
    const { rows } = await query(
      `SELECT id, name, email, role, is_active, mfa_enabled, last_login_at, created_at
       FROM users WHERE organization_id = $1 ORDER BY created_at`,
      [req.orgId]
    );
    res.json({ data: rows, total: rows.length });
  } catch(err) { next(err); }
});

usersRouter.post('/', requireRole('admin'), [
  body('name').notEmpty().trim().isLength({ max: 200 }).withMessage('Name required (max 200 chars)'),
  body('email').notEmpty().isEmail().normalizeEmail().withMessage('Valid email required'),
  body('password').notEmpty().isLength({ min: 8, max: 128 }).withMessage('Password must be 8-128 characters')
    .matches(/[A-Z]/).withMessage('Password must contain at least one uppercase letter')
    .matches(/[0-9]/).withMessage('Password must contain at least one number'),
  body('role').optional().isIn(['admin','facility_manager','operations_manager','technician','staff','viewer']).withMessage('Invalid role'),
], async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const { name, email, role, password } = req.body;
    // Seat limit is enforced by requireSeatAvailable middleware — callers should add it
    const hash = await bcrypt.hash(password, 12);
    const { rows } = await query(
      `INSERT INTO users (name, email, role, password_hash, organization_id)
       VALUES ($1,$2,$3,$4,$5) RETURNING id, name, email, role, is_active, created_at`,
      [name, email, role || 'technician', hash, req.orgId]
    );
    res.status(201).json(rows[0]);
  } catch(err) {
    if (err.code === '23505') return res.status(409).json({ error: 'Email already exists' });
    next(err);
  }
});

usersRouter.patch('/:id', requireRole('admin'), [
  body('name').optional().trim().isLength({ min: 1, max: 200 }).withMessage('Name must be 1-200 chars'),
  body('email').optional().isEmail().normalizeEmail().withMessage('Invalid email'),
  body('role').optional().isIn(['admin','facility_manager','operations_manager','technician','staff','viewer']).withMessage('Invalid role'),
  body('password').optional().isLength({ min: 8, max: 128 }).withMessage('Password must be 8-128 characters')
    .matches(/[A-Z]/).withMessage('Password must contain at least one uppercase letter')
    .matches(/[0-9]/).withMessage('Password must contain at least one number'),
  body('is_active').optional().isBoolean().withMessage('is_active must be boolean'),
], async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    // Prevent admin from modifying users outside their org
    const { rows: check } = await query('SELECT id FROM users WHERE id=$1 AND organization_id=$2', [req.params.id, req.orgId]);
    if (!check.length) return res.status(404).json({ error: 'User not found' });

    const { name, email, role, password, is_active } = req.body;
    const updates = []; const params = []; let n = 1;
    if (name !== undefined)      { updates.push(`name=$${n++}`);      params.push(name); }
    if (email !== undefined)     { updates.push(`email=$${n++}`);     params.push(email); }
    if (role !== undefined)      { updates.push(`role=$${n++}`);      params.push(role); }
    if (is_active !== undefined) { updates.push(`is_active=$${n++}`); params.push(is_active); }
    if (password && password.length >= 8) {
      const hash = await bcrypt.hash(password, 12);
      updates.push(`password_hash=$${n++}`);
      params.push(hash);
    }
    if (!updates.length) return res.status(400).json({ error: 'No valid fields to update' });
    updates.push(`updated_at=NOW()`);
    params.push(req.params.id);
    const { rows } = await query(
      `UPDATE users SET ${updates.join(',')} WHERE id=$${n} RETURNING id, name, email, role, is_active`,
      params
    );
    if (!rows.length) return res.status(404).json({ error: 'User not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

usersRouter.delete('/:id', requireRole('admin'), async (req, res, next) => {
  try {
    if (req.params.id === String(req.user.id)) return res.status(400).json({ error: 'Cannot delete your own account' });
    const { rows } = await query('UPDATE users SET is_active=false, updated_at=NOW() WHERE id=$1 AND organization_id=$2 RETURNING id', [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'User not found' });
    res.json({ success: true });
  } catch(err) { next(err); }
});

module.exports = { inventoryRouter, vendorsRouter, srRouter, complianceRouter, keysRouter, auditRouter, buildingsRouter, dashboardRouter, usersRouter };
