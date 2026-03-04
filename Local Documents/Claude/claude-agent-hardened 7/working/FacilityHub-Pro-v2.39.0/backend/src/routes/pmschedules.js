const router = require('express').Router();
const { body, validationResult } = require('express-validator');
const { query } = require('../config/db');
const { authenticate, requirePermission } = require('../middleware/auth');
const { auditMiddleware } = require('../middleware/errorHandler');

const use = [authenticate, requirePermission('pmschedules')];
const MAX_PAGE_LIMIT = 100;
const safePaginate = (rawPage, rawLimit, defaultLimit = 25) => {
  const page  = Math.max(1, parseInt(rawPage) || 1);
  const parsed = parseInt(rawLimit);
  const limit = Math.min(MAX_PAGE_LIMIT, (isNaN(parsed) || parsed <= 0) ? defaultLimit : Math.max(1, parsed));
  return { page, limit, offset: (page - 1) * limit };
};

router.get('/', use, async (req, res, next) => {
  try {
    const { status='', asset='', page: _rawPage=1, limit: _rawLimit=25 } = req.query;
    const { page, limit, offset } = safePaginate(_rawPage, _rawLimit, 25);
    const params = [req.orgId]; let where = 'WHERE p.organization_id = $1';
    if (status) { params.push(status);       where += ` AND p.status = $${params.length}`; }
    if (asset)  { params.push(`%${asset}%`); where += ` AND (a.name ILIKE $${params.length} OR a.asset_tag ILIKE $${params.length})`; }
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT p.*, a.asset_tag, a.name AS asset_name, u.name AS assigned_to_name,
               (SELECT json_agg(jp ORDER BY jp.sort_order) FROM pm_job_plans jp WHERE jp.pm_schedule_id = p.id) AS job_plan
             FROM pm_schedules p LEFT JOIN assets a ON p.asset_id = a.id LEFT JOIN users u ON p.assigned_to_id = u.id
             ${where} ORDER BY p.next_due LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM pm_schedules p LEFT JOIN assets a ON p.asset_id = a.id ${where}`, params.slice(0,-2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch(err) { next(err); }
});

router.get('/:id', use, async (req, res, next) => {
  try {
    const { rows } = await query(`
      SELECT p.*, a.asset_tag, a.name AS asset_name, u.name AS assigned_to_name,
             (SELECT json_agg(jp ORDER BY jp.sort_order) FROM pm_job_plans jp WHERE jp.pm_schedule_id = p.id) AS job_plan
      FROM pm_schedules p LEFT JOIN assets a ON p.asset_id = a.id LEFT JOIN users u ON p.assigned_to_id = u.id
      WHERE p.id = $1 AND p.organization_id = $2`, [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'PM Schedule not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

router.post('/', use,
  [body('name').notEmpty().trim().isLength({max:200}),
   body('trigger_type').optional().isIn(['time','meter','condition']),
   body('estimated_hours').optional().isFloat({min:0}).withMessage('Estimated hours cannot be negative'),
   body('job_plan').optional().isArray(),
   body('job_plan.*.task').optional().trim().isLength({max:500}),
   body('job_plan.*.est_minutes').optional().isInt({min:1})],
  auditMiddleware('create','pmschedules'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const { name, asset_id, trigger_type, frequency, meter_type, meter_threshold,
            condition_rule, next_due, assigned_to_id, estimated_hours, job_plan } = req.body;
    const { rows } = await query(`
      INSERT INTO pm_schedules (name,asset_id,trigger_type,frequency,meter_type,meter_threshold,condition_rule,next_due,assigned_to_id,estimated_hours,organization_id)
      VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11) RETURNING *`,
      [name, asset_id||null, trigger_type||'time', frequency||'30d', meter_type||null,
       meter_threshold||null, condition_rule||null, next_due||null, assigned_to_id||null, estimated_hours||2, req.orgId]);
    const pm = rows[0];
    if (job_plan?.length) {
      for (let i = 0; i < job_plan.length; i++) {
        // eslint-disable-next-line no-await-in-loop
        await query('INSERT INTO pm_job_plans (pm_schedule_id,task,est_minutes,sort_order) VALUES ($1,$2,$3,$4)',
          [pm.id, job_plan[i].task, job_plan[i].est_minutes||30, i]);
      }
    }
    res.status(201).json(pm);
  } catch(err) { next(err); }
});

router.patch('/:id', use,
  [body('name').optional().trim().isLength({min:1, max:200}),
   body('status').optional().isIn(['active','inactive','paused']),
   body('frequency').optional().trim().isLength({max:50}),
   body('estimated_hours').optional().isFloat({min:0}),
   body('meter_threshold').optional().isFloat({min:0}),
   body('compliance').optional().isBoolean(),
   body('next_due').optional().isISO8601()],
  auditMiddleware('edit','pmschedules'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const allowed = ['name','status','frequency','meter_threshold','next_due','last_triggered','assigned_to_id','estimated_hours','compliance'];
    const updates = Object.entries(req.body).filter(([k]) => allowed.includes(k));
    if (!updates.length) return res.status(400).json({ error: 'No valid fields' });
    const setClauses = updates.map(([k],i) => `${k} = $${i+3}`).join(', ');
    const { rows } = await query(`UPDATE pm_schedules SET ${setClauses}, updated_at=NOW() WHERE id=$1 AND organization_id=$2 RETURNING *`, [req.params.id, req.orgId, ...updates.map(([,v])=>v)]);
    if (!rows.length) return res.status(404).json({ error: 'PM Schedule not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

router.delete('/:id', use, auditMiddleware('delete','pmschedules'), async (req, res, next) => {
  try {
    const { rows } = await query('DELETE FROM pm_schedules WHERE id=$1 AND organization_id=$2 RETURNING id', [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'PM Schedule not found' });
    res.json({ message: 'Deleted', id: req.params.id });
  } catch(err) { next(err); }
});

router.post('/:id/trigger', use, auditMiddleware('create','workorders'), async (req, res, next) => {
  try {
    const { rows: pm } = await query(
      'SELECT p.*, a.name AS asset_name FROM pm_schedules p LEFT JOIN assets a ON p.asset_id = a.id WHERE p.id=$1 AND p.organization_id=$2',
      [req.params.id, req.orgId]);
    if (!pm.length) return res.status(404).json({ error: 'PM Schedule not found' });
    const p = pm[0];
    const { rows: seq } = await query(`SELECT nextval('wo_number_seq') AS n`);
    const woNumber = `WO-${new Date().getFullYear()}-${String(seq[0].n).padStart(5,'0')}`;
    const { rows: wo } = await query(`
      INSERT INTO work_orders (wo_number,title,description,asset_id,type,priority,status,assigned_to_id,created_by_id,estimated_hours,organization_id)
      VALUES ($1,$2,$3,$4,'preventive','medium','open',$5,$6,$7,$8) RETURNING *`,
      [woNumber, `PM: ${p.name}`, `Auto-generated from PM Schedule ${p.name}`,
       p.asset_id||null, p.assigned_to_id||null, req.user.id, p.estimated_hours||2, req.orgId]);
    await query('UPDATE pm_schedules SET last_triggered=CURRENT_DATE, wo_generated=wo_generated+1 WHERE id=$1 AND organization_id=$2', [req.params.id, req.orgId]);
    res.status(201).json(wo[0]);
  } catch(err) { next(err); }
});

module.exports = router;
