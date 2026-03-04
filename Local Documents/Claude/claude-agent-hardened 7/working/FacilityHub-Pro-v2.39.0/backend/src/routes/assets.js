const router = require('express').Router();
const { body, validationResult } = require('express-validator');
const { query } = require('../config/db');
const { requirePermission, requireRole } = require('../middleware/auth');
const { authenticateApiKey } = require('../middleware/apiKeyAuth');
const { auditMiddleware } = require('../middleware/errorHandler');

const use         = authenticateApiKey;
const perm        = requirePermission('assets');
const writeRoles  = requireRole('technician','operations_manager','facility_manager','admin');
const deleteRoles = requireRole('operations_manager','facility_manager','admin');

const MAX_PAGE_LIMIT = 100;
const safePaginate = (rawPage, rawLimit, defaultLimit = 25) => {
  const page  = Math.max(1, parseInt(rawPage) || 1);
  const parsed = parseInt(rawLimit);
  const limit = Math.min(MAX_PAGE_LIMIT, (isNaN(parsed) || parsed <= 0) ? defaultLimit : Math.max(1, parsed));
  return { page, limit, offset: (page - 1) * limit };
};
const VALID_STATUSES   = ['operational','maintenance','out-of-service'];
const VALID_CONDITIONS = ['excellent','good','fair','poor'];

router.get('/', use, perm, async (req, res, next) => {
  try {
    const { search='', category='', status='', building='',
            page: _rawPage=1, limit: _rawLimit=25, sort='asset_tag', dir='asc' } = req.query;
    const { page, limit, offset } = safePaginate(_rawPage, _rawLimit, 25);
    const params = [req.orgId];
    let where = 'WHERE a.organization_id = $1';
    if (search)   { params.push(`%${search}%`); where += ` AND (a.asset_tag ILIKE $${params.length} OR a.name ILIKE $${params.length})`; }
    if (category) { params.push(category); where += ` AND a.category = $${params.length}`; }
    if (status)   { params.push(status);   where += ` AND a.status = $${params.length}`; }
    if (building) { params.push(building); where += ` AND a.building_id = $${params.length}`; }
    const allowedSort = ['asset_tag','name','category','status','health_score','next_maintenance'];
    const sortCol = allowedSort.includes(sort) ? sort : 'asset_tag';
    const sortDir = dir === 'desc' ? 'DESC' : 'ASC';
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT a.*, b.name AS building_name FROM assets a LEFT JOIN buildings b ON a.building_id = b.id AND b.organization_id = $1 ${where} ORDER BY a.${sortCol} ${sortDir} LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM assets a ${where}`, params.slice(0, -2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch (err) { next(err); }
});

router.get('/:id', use, perm, async (req, res, next) => {
  try {
    const { rows } = await query(
      `SELECT a.*, b.name AS building_name,
        (SELECT json_agg(w ORDER BY w.created_at DESC) FROM work_orders w WHERE w.asset_id = a.id AND w.organization_id = $2 LIMIT 10) AS work_order_history,
        (SELECT json_agg(p) FROM pm_schedules p WHERE p.asset_id = a.id AND p.organization_id = $2) AS pm_schedules
       FROM assets a LEFT JOIN buildings b ON a.building_id = b.id
       WHERE a.id = $1 AND a.organization_id = $2`,
      [req.params.id, req.orgId]
    );
    if (!rows.length) return res.status(404).json({ error: 'Asset not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

router.post('/', use, perm, writeRoles, auditMiddleware('create','assets'),
  [body('asset_tag').notEmpty().trim().isLength({max:100}),
   body('name').notEmpty().trim().isLength({max:200}),
   body('category').notEmpty().trim().isLength({max:100}),
   body('location').optional().trim().isLength({max:200}),
   body('manufacturer').optional().trim().isLength({max:200}),
   body('model').optional().trim().isLength({max:200}),
   body('serial_number').optional().trim().isLength({max:100}),
   body('notes').optional().trim().isLength({max:2000}),
   body('status').optional().isIn(VALID_STATUSES),
   body('condition').optional().isIn(VALID_CONDITIONS),
   body('health_score').optional().isInt({min:0,max:100}),
   body('purchase_cost').optional().isFloat({min:0}),
   body('criticality_score').optional().isInt({min:0,max:100}),
   body('mtbf').optional().isFloat({min:0})],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
      const { asset_tag, name, category, building_id, location, manufacturer, model,
              serial_number, install_date, condition, status, purchase_cost,
              criticality_score, health_score, mtbf, notes } = req.body;
      const dup = await query('SELECT id FROM assets WHERE asset_tag = $1 AND organization_id = $2', [asset_tag, req.orgId]);
      if (dup.rows.length) return res.status(409).json({ error: 'Duplicate asset tag — asset tag already in use' });
      const { rows } = await query(
        `INSERT INTO assets (asset_tag,name,category,building_id,location,manufacturer,model,serial_number,install_date,condition,status,purchase_cost,criticality_score,health_score,mtbf,notes,last_maintenance,next_maintenance,failure_probability,rul,organization_id)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,CURRENT_DATE,CURRENT_DATE+INTERVAL '30 days',0,2000,$17) RETURNING *`,
        [asset_tag,name,category||null,building_id||null,location||null,manufacturer||null,model||null,
         serial_number||null,install_date||null,condition||'good',status||'operational',purchase_cost||null,
         criticality_score||50,health_score||100,mtbf||5000,notes||null,req.orgId]
      );
      res.locals.entityId = rows[0].id; res.locals.auditDetails = `Created asset ${asset_tag}`;
      res.status(201).json(rows[0]);
    } catch (err) {
      if (err.code === '23505') return res.status(409).json({ error: 'Duplicate asset tag — asset tag already in use' });
      next(err);
    }
  }
);

router.patch('/:id', use, perm, writeRoles, auditMiddleware('edit','assets'),
  [body('name').optional().trim().isLength({min:1,max:200}),
   body('category').optional().trim().isLength({max:100}),
   body('location').optional().trim().isLength({max:200}),
   body('manufacturer').optional().trim().isLength({max:200}),
   body('model').optional().trim().isLength({max:200}),
   body('serial_number').optional().trim().isLength({max:100}),
   body('notes').optional().trim().isLength({max:2000}),
   body('status').optional().isIn(VALID_STATUSES),
   body('condition').optional().isIn(VALID_CONDITIONS),
   body('health_score').optional().isInt({min:0,max:100}),
   body('purchase_cost').optional().isFloat({min:0}),
   body('criticality_score').optional().isInt({min:0,max:100}),
   body('mtbf').optional().isFloat({min:0})],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
      const allowed = ['name','category','building_id','location','manufacturer','model','serial_number','install_date','condition','status','purchase_cost','criticality_score','health_score','mtbf','notes','next_maintenance','last_maintenance'];
      const updates = Object.entries(req.body).filter(([k]) => allowed.includes(k));
      if (!updates.length) return res.status(400).json({ error: 'No valid fields to update' });
      const setClauses = updates.map(([k],i) => `${k} = $${i+3}`).join(', ');
      const { rows } = await query(
        `UPDATE assets SET ${setClauses}, updated_at = NOW() WHERE id = $1 AND organization_id = $2 RETURNING *`,
        [req.params.id, req.orgId, ...updates.map(([,v]) => v)]
      );
      if (!rows.length) return res.status(404).json({ error: 'Asset not found' });
      res.locals.entityId = req.params.id; res.locals.auditDetails = `Updated asset ${rows[0].asset_tag}`;
      res.json(rows[0]);
    } catch (err) { next(err); }
  }
);

router.delete('/:id', use, perm, deleteRoles, auditMiddleware('delete','assets'), async (req, res, next) => {
  try {
    const { rows } = await query('DELETE FROM assets WHERE id = $1 AND organization_id = $2 RETURNING id, asset_tag', [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Asset not found' });
    res.locals.entityId = req.params.id; res.locals.auditDetails = `Deleted asset ${rows[0].asset_tag}`;
    res.json({ message: `Deleted asset ${rows[0].asset_tag}`, id: req.params.id });
  } catch (err) { next(err); }
});

module.exports = router;
