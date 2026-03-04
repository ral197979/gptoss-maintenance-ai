const router = require('express').Router();
const { body, validationResult } = require('express-validator');
const { query } = require('../config/db');
const { requirePermission, requireRole } = require('../middleware/auth');
const { authenticateApiKey } = require('../middleware/apiKeyAuth');
const { auditMiddleware } = require('../middleware/errorHandler');

const use         = authenticateApiKey;
const perm        = requirePermission('workorders');
const writeRoles  = requireRole('technician','operations_manager','facility_manager','admin');
const deleteRoles = requireRole('operations_manager','facility_manager','admin');

const MAX_PAGE_LIMIT = 100;
const safePaginate = (rawPage, rawLimit, defaultLimit = 25) => {
  const page  = Math.max(1, parseInt(rawPage) || 1);
  const parsed = parseInt(rawLimit);
  const limit = Math.min(MAX_PAGE_LIMIT, (isNaN(parsed) || parsed <= 0) ? defaultLimit : Math.max(1, parsed));
  return { page, limit, offset: (page - 1) * limit };
};
const VALID_STATUSES  = ['open','assigned','in-progress','on-hold','completed','closed'];
const VALID_TYPES     = ['preventive','corrective','inspection','emergency','project'];
const VALID_PRIORITIES= ['low','medium','high','emergency'];

router.get('/', use, perm, async (req, res, next) => {
  try {
    const { search='', status='', priority='', type='', building='', asset='',
            page: _rawPage=1, limit: _rawLimit=25, sort='created_at', dir='desc' } = req.query;
    const { page, limit, offset } = safePaginate(_rawPage, _rawLimit, 25);
    const params = [req.orgId];
    let where = 'WHERE w.organization_id = $1';
    if (search)   { params.push(`%${search}%`); where += ` AND (w.title ILIKE $${params.length} OR w.wo_number ILIKE $${params.length})`; }
    if (status)   { params.push(status);   where += ` AND w.status = $${params.length}`; }
    if (priority) { params.push(priority); where += ` AND w.priority = $${params.length}`; }
    if (type)     { params.push(type);     where += ` AND w.type = $${params.length}`; }
    if (building) { params.push(building); where += ` AND w.building_id = $${params.length}`; }
    if (asset)    { params.push(asset);    where += ` AND w.asset_id = $${params.length}`; }
    const allowedSort = ['created_at','due_date','wo_number','priority','status'];
    const sortCol = allowedSort.includes(sort) ? sort : 'created_at';
    const sortDir = dir === 'asc' ? 'ASC' : 'DESC';
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT w.*, a.asset_tag, a.name AS asset_name, b.name AS building_name,
               u.name AS assigned_to_name, c.name AS created_by_name
             FROM work_orders w
             LEFT JOIN assets a    ON w.asset_id      = a.id
             LEFT JOIN buildings b ON w.building_id   = b.id
             LEFT JOIN users u     ON w.assigned_to_id= u.id
             LEFT JOIN users c     ON w.created_by_id = c.id
             ${where} ORDER BY w.${sortCol} ${sortDir}
             LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM work_orders w ${where}`, params.slice(0,-2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch(err) { next(err); }
});

router.get('/:id', use, perm, async (req, res, next) => {
  try {
    const { rows } = await query(
      `SELECT w.*, a.asset_tag, a.name AS asset_name, b.name AS building_name,
              u.name AS assigned_to_name, c.name AS created_by_name,
              (SELECT json_agg(ci ORDER BY ci.sort_order) FROM wo_checklist_items ci WHERE ci.work_order_id = w.id) AS checklist,
              (SELECT json_agg(wt ORDER BY wt.recorded_at DESC) FROM wo_time_logs wt WHERE wt.work_order_id = w.id) AS time_logs
       FROM work_orders w
       LEFT JOIN assets a ON w.asset_id = a.id
       LEFT JOIN buildings b ON w.building_id = b.id
       LEFT JOIN users u ON w.assigned_to_id = u.id
       LEFT JOIN users c ON w.created_by_id = c.id
       WHERE w.id = $1 AND w.organization_id = $2`,
      [req.params.id, req.orgId]
    );
    if (!rows.length) return res.status(404).json({ error: 'Work order not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

router.post('/', use, perm, writeRoles, auditMiddleware('create','workorders'),
  [body('title').notEmpty().trim().isLength({max:200}).withMessage('title is required'),
   body('description').optional().trim().isLength({max:2000}),
   body('notes').optional().trim().isLength({max:2000}),
   body('location').optional().trim().isLength({max:200}),
   body('type').optional().isIn(VALID_TYPES),
   body('priority').optional().isIn(VALID_PRIORITIES),
   body('status').optional().isIn(VALID_STATUSES),
   body('estimated_hours').optional().isFloat({min:0}),
   body('labor_cost').optional().isFloat({min:0}),
   body('parts_cost').optional().isFloat({min:0})],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
      const { rows: seq } = await query(`SELECT nextval('wo_number_seq') AS n`);
      const woNumber = `WO-${new Date().getFullYear()}-${String(seq[0].n).padStart(5,'0')}`;
      const { title, description, type, priority, status, asset_id, building_id, location,
              assigned_to_id, due_date, estimated_hours, checklist, labor_cost, parts_cost, notes } = req.body;
      const { rows } = await query(
        `INSERT INTO work_orders (wo_number,title,description,type,priority,status,asset_id,building_id,location,assigned_to_id,created_by_id,due_date,estimated_hours,labor_cost,parts_cost,notes,organization_id)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17) RETURNING *`,
        [woNumber, title, description||null, type||'corrective', priority||'medium', status||'open',
         asset_id||null, building_id||null, location||null, assigned_to_id||null, req.user.id,
         due_date||null, estimated_hours||null, labor_cost||0, parts_cost||0, notes||null, req.orgId]
      );
      const wo = rows[0];
      if (checklist?.length) {
        for (let i=0; i<checklist.length; i++) {
          // eslint-disable-next-line no-await-in-loop
          await query('INSERT INTO wo_checklist_items (work_order_id, task, sort_order) VALUES ($1,$2,$3)',
            [wo.id, checklist[i].task, i]);
        }
      }
      res.locals.entityId = wo.id; res.locals.auditDetails = `Created WO ${woNumber}`;
      res.status(201).json(wo);
    } catch(err) { next(err); }
  }
);

router.patch('/:id', use, perm, writeRoles, auditMiddleware('edit','workorders'),
  [body('title').optional().trim().isLength({min:1,max:200}),
   body('description').optional().trim().isLength({max:2000}),
   body('notes').optional().trim().isLength({max:2000}),
   body('location').optional().trim().isLength({max:200}),
   body('status').optional().isIn(VALID_STATUSES),
   body('priority').optional().isIn(VALID_PRIORITIES),
   body('type').optional().isIn(VALID_TYPES),
   body('estimated_hours').optional().isFloat({min:0}),
   body('actual_hours').optional().isFloat({min:0}),
   body('labor_cost').optional().isFloat({min:0}),
   body('parts_cost').optional().isFloat({min:0})],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
      const allowed = ['title','description','type','priority','status','asset_id','building_id','location',
                       'assigned_to_id','due_date','estimated_hours','actual_hours','labor_cost','parts_cost',
                       'notes','completed_date','scheduled_date'];
      const updates = Object.entries(req.body).filter(([k]) => allowed.includes(k));
      if (!updates.length) return res.status(400).json({ error: 'No valid fields to update' });
      // Auto-set completed_date
      const statusUpdate = updates.find(([k]) => k === 'status');
      if (statusUpdate && statusUpdate[1] === 'completed' && !updates.find(([k]) => k === 'completed_date')) {
        updates.push(['completed_date', new Date().toISOString().split('T')[0]]);
      }
      const setClauses = updates.map(([k],i) => `${k} = $${i+3}`).join(', ');
      const { rows } = await query(
        `UPDATE work_orders SET ${setClauses}, updated_at=NOW() WHERE id=$1 AND organization_id=$2 RETURNING *`,
        [req.params.id, req.orgId, ...updates.map(([,v])=>v)]
      );
      if (!rows.length) return res.status(404).json({ error: 'Work order not found' });
      res.locals.entityId = req.params.id; res.locals.auditDetails = `Updated WO ${rows[0].wo_number}`;
      res.json(rows[0]);
    } catch(err) { next(err); }
  }
);

router.delete('/:id', use, perm, deleteRoles, auditMiddleware('delete','workorders'), async (req, res, next) => {
  try {
    const { rows } = await query('DELETE FROM work_orders WHERE id=$1 AND organization_id=$2 RETURNING id, wo_number', [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Work order not found' });
    res.locals.entityId = req.params.id; res.locals.auditDetails = `Deleted WO ${rows[0].wo_number}`;
    res.json({ message: `Deleted WO ${rows[0].wo_number}`, id: req.params.id });
  } catch(err) { next(err); }
});

// PATCH checklist item
router.patch('/:id/checklist/:itemId', use, perm, writeRoles, async (req, res, next) => {
  try {
    // Verify WO belongs to org
    const { rows: wo } = await query('SELECT id FROM work_orders WHERE id=$1 AND organization_id=$2', [req.params.id, req.orgId]);
    if (!wo.length) return res.status(404).json({ error: 'Work order not found' });
    const { is_completed } = req.body;
    if (is_completed === undefined) return res.status(400).json({ error: 'is_completed required' });
    const { rows } = await query(
      `UPDATE wo_checklist_items SET is_completed=$1, completed_at=$4 WHERE id=$2 AND work_order_id=$3 RETURNING *`,
      [is_completed, req.params.itemId, req.params.id, is_completed ? new Date() : null]
    );
    if (!rows.length) return res.status(404).json({ error: 'Checklist item not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

module.exports = router;
