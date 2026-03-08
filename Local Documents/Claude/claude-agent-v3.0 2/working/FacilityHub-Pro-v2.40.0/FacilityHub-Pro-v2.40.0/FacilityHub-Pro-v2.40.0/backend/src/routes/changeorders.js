/**
 * routes/changeorders.js — Change Order Management
 * Ported from serviceX v15.4 ChangeOrders module
 */
const router = require('express').Router();
const { body, validationResult } = require('express-validator');
const { query, buildPatchSets } = require('../config/db');
const { requirePermission, requireRole } = require('../middleware/auth');
const { authenticateApiKey } = require('../middleware/apiKeyAuth');
const { auditMiddleware, sanitizePatchBody } = require('../middleware/errorHandler');

const use   = authenticateApiKey;
const perm  = requirePermission('changeorders');
const write = requireRole('technician','operations_manager','facility_manager','admin');
const mgr   = requireRole('operations_manager','facility_manager','admin');

const VALID_STATUSES = ['pending','submitted','approved','rejected','voided'];
const VALID_REASONS  = [
  'scope_addition','scope_reduction','design_change','owner_directive',
  'differing_site_conditions','unforeseen_conditions','spec_clarification',
  'schedule_impact','other',
];

const safePaginate = (p, l, def = 25) => {
  const page  = Math.max(1, parseInt(p) || 1);
  const limit = Math.min(100, (parseInt(l) > 0 ? parseInt(l) : def));
  return { page, limit, offset: (page - 1) * limit };
};

// ── GET /changeorders ─────────────────────────────────────────
router.get('/', use, perm, async (req, res, next) => {
  try {
    const { search = '', status = '', work_order_id = '', page: _p, limit: _l } = req.query;
    const { page, limit, offset } = safePaginate(_p, _l);
    const params = [req.orgId];
    let where = 'WHERE co.organization_id = $1';
    if (status)        { params.push(status);        where += ` AND co.status = $${params.length}`; }
    if (work_order_id) { params.push(work_order_id); where += ` AND co.work_order_id = $${params.length}`; }
    if (search)        { params.push(`%${search}%`); where += ` AND (co.co_number ILIKE $${params.length} OR co.description ILIKE $${params.length})`; }
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT co.*, w.wo_number, w.title AS wo_title, a.name AS asset_name, u.name AS submitted_by_name_resolved
             FROM change_orders co
             LEFT JOIN work_orders w ON co.work_order_id = w.id
             LEFT JOIN assets a      ON co.asset_id      = a.id
             LEFT JOIN users u       ON co.submitted_by_id = u.id
             ${where} ORDER BY co.date DESC, co.created_at DESC
             LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*),
                    SUM(co_value)                                              AS total_value,
                    SUM(CASE WHEN status = 'approved' THEN co_value ELSE 0 END) AS approved_value,
                    SUM(CASE WHEN status IN ('pending','submitted') THEN co_value ELSE 0 END) AS pending_value
             FROM change_orders co ${where}`, params.slice(0,-2)),
    ]);
    const agg = count.rows[0];
    res.json({
      data: data.rows,
      total: parseInt(agg.count),
      total_value: parseFloat(agg.total_value) || 0,
      approved_value: parseFloat(agg.approved_value) || 0,
      pending_value: parseFloat(agg.pending_value) || 0,
      page,
      limit,
    });
  } catch (err) { next(err); }
});

// ── GET /changeorders/:id ─────────────────────────────────────
router.get('/:id', use, perm, async (req, res, next) => {
  try {
    const { rows } = await query(
      `SELECT co.*, w.wo_number, w.title AS wo_title, a.name AS asset_name
       FROM change_orders co
       LEFT JOIN work_orders w ON co.work_order_id = w.id
       LEFT JOIN assets a      ON co.asset_id      = a.id
       WHERE co.id = $1 AND co.organization_id = $2`, [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Change order not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

// ── POST /changeorders ────────────────────────────────────────
router.post('/', use, perm, write, auditMiddleware('create', 'change_orders'),
  [body('description').notEmpty().trim().isLength({ max: 2000 }),
   body('date').isISO8601().toDate(),
   body('reason').isIn(VALID_REASONS),
   body('co_value').isFloat({ min: -9999999 }),
   body('original_value').optional().isFloat()],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
      const { rows: seq } = await query(`SELECT nextval('change_order_seq') AS n`);
      const { work_order_id, asset_id, date, submit_date, reason, status, description,
              original_value, co_value, additional_days, approved_by, notes } = req.body;
      const orig = parseFloat(original_value) || 0;
      const cov  = parseFloat(co_value) || 0;
      const co_number = `CO-${new Date().getFullYear()}-${String(seq[0].n).padStart(4, '0')}`;
      const { rows } = await query(
        `INSERT INTO change_orders (co_number, organization_id, work_order_id, asset_id, date,
          submit_date, reason, status, description, original_value, co_value, revised_value,
          additional_days, submitted_by_id, submitted_by_name, approved_by, notes)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17) RETURNING *`,
        [co_number, req.orgId, work_order_id || null, asset_id || null, date,
         submit_date || null, reason, status || 'pending', description, orig, cov, orig + cov,
         additional_days || 0, req.user.id, req.user.name || null, approved_by || null, notes || null]);
      res.status(201).json(rows[0]);
    } catch (err) { next(err); }
  });

// ── PATCH /changeorders/:id ───────────────────────────────────
router.patch('/:id', use, perm, write, sanitizePatchBody, auditMiddleware('update', 'change_orders'),
  async (req, res, next) => {
    try {
      const allowed = ['description','reason','status','date','submit_date','approve_date',
        'original_value','co_value','additional_days','approved_by','notes'];
      const params = [req.orgId];
      const sets = buildPatchSets(allowed, req.body, params);
      sets.push('updated_at = NOW()');
      // Recalculate revised_value if either value changed
      if (req.body.original_value !== undefined || req.body.co_value !== undefined) {
        sets.push(`revised_value = COALESCE(original_value, 0) + COALESCE(co_value, 0)`);
      }
      params.push(req.params.id);
      const { rows } = await query(
        `UPDATE change_orders SET ${sets.join(', ')} WHERE organization_id = $1 AND id = $${params.length} RETURNING *`, params);
      if (!rows.length) return res.status(404).json({ error: 'Change order not found' });
      res.json(rows[0]);
    } catch (err) { next(err); }
  });

// ── DELETE /changeorders/:id ──────────────────────────────────
router.delete('/:id', use, perm, mgr, auditMiddleware('delete', 'change_orders'),
  async (req, res, next) => {
    try {
      const { rowCount } = await query(
        `DELETE FROM change_orders WHERE id = $1 AND organization_id = $2`, [req.params.id, req.orgId]);
      if (!rowCount) return res.status(404).json({ error: 'Change order not found' });
      res.status(204).send();
    } catch (err) { next(err); }
  });

module.exports = router;
