/**
 * routes/timelabor.js — Time & Labor Entry Tracking
 * Ported from serviceX v15.4 TimeLabor module
 */
const router = require('express').Router();
const { body, validationResult } = require('express-validator');
const { query, buildPatchSets } = require('../config/db');
const { requirePermission, requireRole } = require('../middleware/auth');
const { authenticateApiKey } = require('../middleware/apiKeyAuth');
const { auditMiddleware, sanitizePatchBody } = require('../middleware/errorHandler');

const use   = authenticateApiKey;
const perm  = requirePermission('timelabor');
const write = requireRole('technician','operations_manager','facility_manager','admin');
const mgr   = requireRole('operations_manager','facility_manager','admin');

const VALID_TASK_TYPES = [
  'inspection','repair','preventive','corrective','installation','commissioning',
  'training','documentation','travel','admin','other',
];

const safePaginate = (p, l, def = 50) => {
  const page  = Math.max(1, parseInt(p) || 1);
  const limit = Math.min(200, (parseInt(l) > 0 ? parseInt(l) : def));
  return { page, limit, offset: (page - 1) * limit };
};

// ── GET /timelabor ────────────────────────────────────────────
router.get('/', use, perm, async (req, res, next) => {
  try {
    const { work_order_id = '', user_id = '', task_type = '', billable = '',
            date_from = '', date_to = '', page: _p, limit: _l } = req.query;
    const { page, limit, offset } = safePaginate(_p, _l);
    const params = [req.orgId];
    let where = 'WHERE tl.organization_id = $1';
    if (work_order_id) { params.push(work_order_id); where += ` AND tl.work_order_id = $${params.length}`; }
    if (user_id)  { params.push(user_id);  where += ` AND tl.user_id = $${params.length}`; }
    if (task_type){ params.push(task_type); where += ` AND tl.task_type = $${params.length}`; }
    if (billable !== '') { params.push(billable === 'true'); where += ` AND tl.billable = $${params.length}`; }
    if (date_from){ params.push(date_from); where += ` AND tl.date >= $${params.length}`; }
    if (date_to)  { params.push(date_to);   where += ` AND tl.date <= $${params.length}`; }
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT tl.*, w.wo_number, w.title AS wo_title, a.name AS asset_name, u.name AS user_name_resolved
             FROM time_labor_entries tl
             LEFT JOIN work_orders w ON tl.work_order_id = w.id
             LEFT JOIN assets a      ON tl.asset_id      = a.id
             LEFT JOIN users u       ON tl.user_id       = u.id
             ${where} ORDER BY tl.date DESC, tl.created_at DESC
             LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*), SUM(hours) AS total_hours,
                    SUM(CASE WHEN billable THEN hours ELSE 0 END) AS billable_hours
             FROM time_labor_entries tl ${where}`, params.slice(0,-2)),
    ]);
    const agg = count.rows[0];
    res.json({
      data: data.rows,
      total: parseInt(agg.count),
      total_hours: parseFloat(agg.total_hours) || 0,
      billable_hours: parseFloat(agg.billable_hours) || 0,
      page,
      limit,
    });
  } catch (err) { next(err); }
});

// ── GET /timelabor/summary ────────────────────────────────────
router.get('/summary', use, perm, async (req, res, next) => {
  try {
    const { rows } = await query(`
      SELECT
        task_type,
        SUM(hours)                                        AS total_hours,
        SUM(CASE WHEN billable THEN hours ELSE 0 END)    AS billable_hours,
        COUNT(*)                                          AS entry_count
      FROM time_labor_entries
      WHERE organization_id = $1
        AND date >= NOW() - INTERVAL '30 days'
      GROUP BY task_type
      ORDER BY total_hours DESC`, [req.orgId]);
    res.json(rows);
  } catch (err) { next(err); }
});

// ── POST /timelabor ───────────────────────────────────────────
router.post('/', use, perm, write,
  [body('hours').isFloat({ min: 0.25, max: 24 }).withMessage('hours must be 0.25–24'),
   body('date').isISO8601().toDate(),
   body('task_type').optional().isIn(VALID_TASK_TYPES)],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
      const { work_order_id, asset_id, user_id, user_name, date, task_type,
              hours, description, billable, rate_per_hour, notes } = req.body;
      const { rows } = await query(
        `INSERT INTO time_labor_entries (organization_id, work_order_id, asset_id, user_id, user_name,
          date, task_type, hours, description, billable, rate_per_hour, notes)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12) RETURNING *`,
        [req.orgId, work_order_id || null, asset_id || null, user_id || req.user.id,
         user_name || null, date, task_type || 'other', hours,
         description || null, billable !== false, rate_per_hour || null, notes || null]);
      res.status(201).json(rows[0]);
    } catch (err) { next(err); }
  });

// ── PATCH /timelabor/:id ──────────────────────────────────────
router.patch('/:id', use, perm, write, sanitizePatchBody, async (req, res, next) => {
  try {
    const allowed = ['work_order_id','asset_id','user_id','user_name','date','task_type','hours','description','billable','rate_per_hour','notes'];
    const params = [req.orgId];
    const sets = buildPatchSets(allowed, req.body, params);
    sets.push('updated_at = NOW()');
    params.push(req.params.id);
    const { rows } = await query(
      `UPDATE time_labor_entries SET ${sets.join(', ')} WHERE organization_id = $1 AND id = $${params.length} RETURNING *`, params);
    if (!rows.length) return res.status(404).json({ error: 'Entry not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

// ── DELETE /timelabor/:id ─────────────────────────────────────
router.delete('/:id', use, perm, write, async (req, res, next) => {
  try {
    const { rowCount } = await query(
      `DELETE FROM time_labor_entries WHERE id = $1 AND organization_id = $2`, [req.params.id, req.orgId]);
    if (!rowCount) return res.status(404).json({ error: 'Entry not found' });
    res.status(204).send();
  } catch (err) { next(err); }
});

module.exports = router;
