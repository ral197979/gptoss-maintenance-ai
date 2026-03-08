/**
 * routes/safety.js — Safety Incident Reporting
 * Ported from serviceX v15.4 SafetyReporting module
 */
const router = require('express').Router();
const { body, validationResult } = require('express-validator');
const { query, withOrgContext } = require('../config/db');
const { requirePermission, requireRole } = require('../middleware/auth');
const { authenticateApiKey } = require('../middleware/apiKeyAuth');
const { auditMiddleware } = require('../middleware/errorHandler');

const use   = authenticateApiKey;
const perm  = requirePermission('safety');
const write = requireRole('technician','operations_manager','facility_manager','admin');
const mgr   = requireRole('operations_manager','facility_manager','admin');

const safePaginate = (p, l, def = 25) => {
  const page  = Math.max(1, parseInt(p) || 1);
  const limit = Math.min(100, (parseInt(l) > 0 ? parseInt(l) : def));
  return { page, limit, offset: (page - 1) * limit };
};

// ── GET /safety ───────────────────────────────────────────────
router.get('/', use, perm, async (req, res, next) => {
  try {
    const { search = '', severity = '', status = '', page: _p, limit: _l } = req.query;
    const { page, limit, offset } = safePaginate(_p, _l);
    const params = [req.orgId];
    let where = 'WHERE si.organization_id = $1';
    if (severity) { params.push(severity); where += ` AND si.severity = $${params.length}`; }
    if (status)   { params.push(status);   where += ` AND si.status = $${params.length}`; }
    if (search)   { params.push(`%${search}%`); where += ` AND (si.description ILIKE $${params.length} OR si.incident_number ILIKE $${params.length} OR si.location ILIKE $${params.length})`; }
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT si.*, u.name AS reported_by_name, b.name AS building_name,
               (SELECT json_agg(ca ORDER BY ca.created_at) FROM safety_corrective_actions ca WHERE ca.incident_id = si.id) AS corrective_actions
             FROM safety_incidents si
             LEFT JOIN users u     ON si.reported_by_id = u.id
             LEFT JOIN buildings b ON si.building_id    = b.id
             ${where} ORDER BY si.date DESC, si.created_at DESC
             LIMIT $${params.length - 1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM safety_incidents si ${where}`, params.slice(0, -2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch (err) { next(err); }
});

// ── GET /safety/kpis ─────────────────────────────────────────
router.get('/kpis', use, perm, async (req, res, next) => {
  try {
    const { rows } = await query(`
      SELECT
        COUNT(*)                                           AS total,
        COUNT(*) FILTER (WHERE severity = 'near_miss')    AS near_misses,
        COUNT(*) FILTER (WHERE severity IN ('medical','lost_time','fatality')) AS recordables,
        COUNT(*) FILTER (WHERE osha_recordable = true)    AS osha_recordable,
        SUM(days_lost)                                     AS total_days_lost,
        COUNT(*) FILTER (WHERE status NOT IN ('closed'))  AS open_incidents,
        MAX(date) FILTER (WHERE severity NOT IN ('near_miss')) AS last_incident_date
      FROM safety_incidents WHERE organization_id = $1`, [req.orgId]);
    const kpi = rows[0];
    const lastDate = kpi.last_incident_date ? new Date(kpi.last_incident_date) : null;
    const daysWithoutIncident = lastDate
      ? Math.floor((Date.now() - lastDate.getTime()) / 86400000)
      : 365;
    const { rows: caRows } = await query(
      `SELECT COUNT(*) AS open FROM safety_corrective_actions
       WHERE organization_id = $1 AND status IN ('open','in_progress')`, [req.orgId]);
    // TRIR: (recordables * 200000) / total_hours_worked — approximate with 2000h/person
    const recordables = parseInt(kpi.recordables) || 0;
    const trir = recordables > 0 ? ((recordables * 200000) / 20000).toFixed(2) : '0.00';
    res.json({ ...kpi, daysWithoutIncident, openCorrectiveActions: parseInt(caRows[0].open), trir });
  } catch (err) { next(err); }
});

// ── GET /safety/:id ──────────────────────────────────────────
router.get('/:id', use, perm, async (req, res, next) => {
  try {
    const { rows } = await query(
      `SELECT si.*, u.name AS reported_by_name, b.name AS building_name,
              (SELECT json_agg(ca ORDER BY ca.created_at) FROM safety_corrective_actions ca WHERE ca.incident_id = si.id) AS corrective_actions
       FROM safety_incidents si
       LEFT JOIN users u     ON si.reported_by_id = u.id
       LEFT JOIN buildings b ON si.building_id    = b.id
       WHERE si.id = $1 AND si.organization_id = $2`, [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Incident not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

// ── POST /safety ─────────────────────────────────────────────
router.post('/', use, perm, write, auditMiddleware('create', 'safety_incidents'),
  [body('description').notEmpty().trim().isLength({ max: 2000 }),
   body('severity').isIn(['near_miss','first_aid','medical','lost_time','fatality']),
   body('category').isIn(['slip_trip_fall','electrical','chemical','mechanical','ergonomic','vehicle','fire','environmental','other']),
   body('date').isISO8601().toDate()],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
      const { rows: seq } = await query(`SELECT nextval('safety_incident_seq') AS n`);
      const incidentNumber = `INC-${new Date().getFullYear()}-${String(seq[0].n).padStart(4, '0')}`;
      const {
        description, severity, category, date, time, location, building_id, work_order_id,
        immediate_actions, injury_desc, root_cause, investigator, investigator_notes,
        osha_recordable, days_lost, witnesses, status,
      } = req.body;
      const { rows } = await query(
        `INSERT INTO safety_incidents (incident_number, organization_id, description, severity, category,
          date, time, location, building_id, work_order_id, immediate_actions, injury_desc,
          root_cause, investigator, investigator_notes, reported_by_id, osha_recordable, days_lost,
          witnesses, status)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20) RETURNING *`,
        [incidentNumber, req.orgId, description, severity, category, date, time || null,
         location || null, building_id || null, work_order_id || null,
         immediate_actions || null, injury_desc || null, root_cause || null,
         investigator || null, investigator_notes || null, req.user.id,
         osha_recordable || false, days_lost || 0, witnesses || [], status || 'reported']);
      res.status(201).json(rows[0]);
    } catch (err) { next(err); }
  });

// ── PATCH /safety/:id ────────────────────────────────────────
router.patch('/:id', use, perm, write, auditMiddleware('update', 'safety_incidents'),
  async (req, res, next) => {
    try {
      const allowed = ['description','severity','category','date','time','location','building_id',
        'work_order_id','immediate_actions','injury_desc','root_cause','investigator',
        'investigator_notes','osha_recordable','days_lost','witnesses','status'];
      const sets = []; const params = [req.orgId];
      for (const k of allowed) {
        if (req.body[k] !== undefined) { params.push(req.body[k]); sets.push(`${k} = $${params.length}`); }
      }
      if (!sets.length) return res.status(400).json({ error: 'No fields to update' });
      if (req.body.status === 'closed') { sets.push(`closed_at = NOW()`); }
      sets.push(`updated_at = NOW()`);
      params.push(req.params.id);
      const { rows } = await query(
        `UPDATE safety_incidents SET ${sets.join(', ')} WHERE organization_id = $1 AND id = $${params.length} RETURNING *`,
        params);
      if (!rows.length) return res.status(404).json({ error: 'Incident not found' });
      res.json(rows[0]);
    } catch (err) { next(err); }
  });

// ── POST /safety/:id/corrective-actions ─────────────────────
router.post('/:id/corrective-actions', use, perm, write, async (req, res, next) => {
  try {
    const { description, assignee, assigned_to_id, due_date, status } = req.body;
    if (!description) return res.status(400).json({ error: 'description required' });
    const { rows } = await query(
      `INSERT INTO safety_corrective_actions (incident_id, organization_id, description, assignee, assigned_to_id, due_date, status)
       VALUES ($1,$2,$3,$4,$5,$6,$7) RETURNING *`,
      [req.params.id, req.orgId, description, assignee || null, assigned_to_id || null,
       due_date || null, status || 'open']);
    res.status(201).json(rows[0]);
  } catch (err) { next(err); }
});

// ── PATCH /safety/ca/:caId ───────────────────────────────────
router.patch('/ca/:caId', use, perm, write, async (req, res, next) => {
  try {
    const allowed = ['description','assignee','assigned_to_id','due_date','status'];
    const sets = []; const params = [req.orgId];
    for (const k of allowed) {
      if (req.body[k] !== undefined) { params.push(req.body[k]); sets.push(`${k} = $${params.length}`); }
    }
    if (req.body.status === 'complete') { sets.push(`completed_at = NOW()`); }
    sets.push(`updated_at = NOW()`);
    params.push(req.params.caId);
    const { rows } = await query(
      `UPDATE safety_corrective_actions SET ${sets.join(', ')}
       WHERE organization_id = $1 AND id = $${params.length} RETURNING *`, params);
    if (!rows.length) return res.status(404).json({ error: 'Action not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

// ── DELETE /safety/:id ───────────────────────────────────────
router.delete('/:id', use, perm, mgr, auditMiddleware('delete', 'safety_incidents'),
  async (req, res, next) => {
    try {
      const { rowCount } = await query(
        `DELETE FROM safety_incidents WHERE id = $1 AND organization_id = $2`, [req.params.id, req.orgId]);
      if (!rowCount) return res.status(404).json({ error: 'Incident not found' });
      res.status(204).send();
    } catch (err) { next(err); }
  });

module.exports = router;
