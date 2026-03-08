/**
 * routes/fieldreports.js — Field Inspection Reports
 * Ported from serviceX v15.4 FieldReports module
 */
const router = require('express').Router();
const { body, validationResult } = require('express-validator');
const { query, buildPatchSets } = require('../config/db');
const { requirePermission, requireRole } = require('../middleware/auth');
const { authenticateApiKey } = require('../middleware/apiKeyAuth');
const { auditMiddleware, sanitizePatchBody } = require('../middleware/errorHandler');

const use   = authenticateApiKey;
const perm  = requirePermission('fieldreports');
const write = requireRole('technician','operations_manager','facility_manager','admin');
const mgr   = requireRole('operations_manager','facility_manager','admin');

const VALID_TYPES    = ['inspection','maintenance','survey','incident','commissioning','other'];
const VALID_STATUSES = ['draft','submitted','approved','rejected'];

const safePaginate = (p, l, def = 25) => {
  const page  = Math.max(1, parseInt(p) || 1);
  const limit = Math.min(100, (parseInt(l) > 0 ? parseInt(l) : def));
  return { page, limit, offset: (page - 1) * limit };
};

// ── GET /fieldreports ─────────────────────────────────────────
router.get('/', use, perm, async (req, res, next) => {
  try {
    const { search = '', type = '', status = '', work_order_id = '', page: _p, limit: _l } = req.query;
    const { page, limit, offset } = safePaginate(_p, _l);
    const params = [req.orgId];
    let where = 'WHERE fr.organization_id = $1';
    if (type)          { params.push(type);          where += ` AND fr.type = $${params.length}`; }
    if (status)        { params.push(status);         where += ` AND fr.status = $${params.length}`; }
    if (work_order_id) { params.push(work_order_id);  where += ` AND fr.work_order_id = $${params.length}`; }
    if (search)        { params.push(`%${search}%`);  where += ` AND (fr.title ILIKE $${params.length} OR fr.report_number ILIKE $${params.length})`; }
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT fr.*, w.wo_number, a.name AS asset_name, b.name AS building_name, u.name AS submitted_by_name_resolved
             FROM field_reports fr
             LEFT JOIN work_orders w ON fr.work_order_id = w.id
             LEFT JOIN assets a      ON fr.asset_id      = a.id
             LEFT JOIN buildings b   ON fr.building_id   = b.id
             LEFT JOIN users u       ON fr.submitted_by_id = u.id
             ${where} ORDER BY fr.visit_date DESC, fr.created_at DESC
             LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM field_reports fr ${where}`, params.slice(0,-2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch (err) { next(err); }
});

// ── GET /fieldreports/:id ─────────────────────────────────────
router.get('/:id', use, perm, async (req, res, next) => {
  try {
    const { rows } = await query(
      `SELECT fr.*, w.wo_number, a.name AS asset_name, b.name AS building_name,
              (SELECT json_agg(ci ORDER BY ci.sort_order) FROM field_report_checklist_items ci WHERE ci.report_id = fr.id) AS checklist_items
       FROM field_reports fr
       LEFT JOIN work_orders w ON fr.work_order_id = w.id
       LEFT JOIN assets a      ON fr.asset_id      = a.id
       LEFT JOIN buildings b   ON fr.building_id   = b.id
       WHERE fr.id = $1 AND fr.organization_id = $2`, [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Report not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

// ── POST /fieldreports ────────────────────────────────────────
router.post('/', use, perm, write, auditMiddleware('create', 'field_reports'),
  [body('title').notEmpty().trim().isLength({ max: 200 }),
   body('type').isIn(VALID_TYPES),
   body('visit_date').isISO8601().toDate()],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
      const { rows: seq } = await query(`SELECT nextval('field_report_seq') AS n`);
      const report_number = `FR-${new Date().getFullYear()}-${String(seq[0].n).padStart(4, '0')}`;
      const { title, type, status, work_order_id, asset_id, building_id, visit_date,
              summary, findings, recommendations, next_visit_date, checklist_items } = req.body;
      const { rows } = await query(
        `INSERT INTO field_reports (report_number, organization_id, title, type, status,
          work_order_id, asset_id, building_id, visit_date, submitted_by_id, submitted_by_name,
          summary, findings, recommendations, next_visit_date)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15) RETURNING *`,
        [report_number, req.orgId, title, type, status || 'draft',
         work_order_id || null, asset_id || null, building_id || null, visit_date,
         req.user.id, req.user.name || null, summary || null, findings || null,
         recommendations || null, next_visit_date || null]);
      const report = rows[0];
      // Insert checklist items if provided
      if (Array.isArray(checklist_items) && checklist_items.length) {
        const values = checklist_items.map((ci, i) =>
          `('${report.id}', $1, ${query.escape ? '' : ''}$${i * 3 + 2}, $${i * 3 + 3}, ${i})`
        );
        // Simpler batch insert
        for (let i = 0; i < checklist_items.length; i++) {
          const ci = checklist_items[i];
          await query(
            `INSERT INTO field_report_checklist_items (report_id, organization_id, item_text, status, sort_order)
             VALUES ($1,$2,$3,$4,$5)`,
            [report.id, req.orgId, ci.item_text, ci.status || 'pending', i]);
        }
      }
      res.status(201).json(report);
    } catch (err) { next(err); }
  });

// ── PATCH /fieldreports/:id ───────────────────────────────────
router.patch('/:id', use, perm, write, sanitizePatchBody, auditMiddleware('update', 'field_reports'),
  async (req, res, next) => {
    try {
      const allowed = ['title','type','status','work_order_id','asset_id','building_id',
        'visit_date','summary','findings','recommendations','next_visit_date','signature'];
      const params = [req.orgId];
      const sets = buildPatchSets(allowed, req.body, params);
      sets.push('updated_at = NOW()');
      params.push(req.params.id);
      const { rows } = await query(
        `UPDATE field_reports SET ${sets.join(', ')} WHERE organization_id = $1 AND id = $${params.length} RETURNING *`, params);
      if (!rows.length) return res.status(404).json({ error: 'Report not found' });
      res.json(rows[0]);
    } catch (err) { next(err); }
  });

// ── PATCH /fieldreports/:id/checklist-items ───────────────────
router.patch('/:id/checklist-items/:itemId', use, perm, write, async (req, res, next) => {
  try {
    const { status, notes } = req.body;
    const { rows } = await query(
      `UPDATE field_report_checklist_items SET status = COALESCE($1, status), notes = COALESCE($2, notes)
       WHERE id = $3 AND report_id = $4 AND organization_id = $5 RETURNING *`,
      [status || null, notes || null, req.params.itemId, req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Item not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

// ── DELETE /fieldreports/:id ──────────────────────────────────
router.delete('/:id', use, perm, mgr, async (req, res, next) => {
  try {
    const { rowCount } = await query(
      `DELETE FROM field_reports WHERE id = $1 AND organization_id = $2`, [req.params.id, req.orgId]);
    if (!rowCount) return res.status(404).json({ error: 'Report not found' });
    res.status(204).send();
  } catch (err) { next(err); }
});

module.exports = router;
