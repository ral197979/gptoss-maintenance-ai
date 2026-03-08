/**
 * routes/training.js — Training Matrix & Certification Tracking
 * Ported from serviceX v15.4 TrainingMatrix module
 */
const router = require('express').Router();
const { body, validationResult } = require('express-validator');
const { query, buildPatchSets } = require('../config/db');
const { requirePermission, requireRole } = require('../middleware/auth');
const { authenticateApiKey } = require('../middleware/apiKeyAuth');

const use   = authenticateApiKey;
const perm  = requirePermission('training');
const write = requireRole('technician','operations_manager','facility_manager','admin');
const mgr   = requireRole('operations_manager','facility_manager','admin');

const safePaginate = (p, l, def = 50) => {
  const page  = Math.max(1, parseInt(p) || 1);
  const limit = Math.min(100, (parseInt(l) > 0 ? parseInt(l) : def));
  return { page, limit, offset: (page - 1) * limit };
};

// ── Cert Requirements ────────────────────────────────────────
router.get('/requirements', use, perm, async (req, res, next) => {
  try {
    const { rows } = await query(
      `SELECT * FROM cert_requirements WHERE organization_id = $1 ORDER BY name`, [req.orgId]);
    res.json(rows);
  } catch (err) { next(err); }
});

router.post('/requirements', use, perm, mgr,
  [body('name').notEmpty().trim().isLength({ max: 200 }),
   body('type').isIn(['certification','license','safety','oem_training','internal','ceu'])],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
      const { name, type, mandatory, notes } = req.body;
      const { rows } = await query(
        `INSERT INTO cert_requirements (organization_id, name, type, mandatory, notes)
         VALUES ($1,$2,$3,$4,$5) RETURNING *`,
        [req.orgId, name, type, mandatory !== false, notes || null]);
      res.status(201).json(rows[0]);
    } catch (err) { next(err); }
  });

router.delete('/requirements/:id', use, perm, mgr, async (req, res, next) => {
  try {
    const { rowCount } = await query(
      `DELETE FROM cert_requirements WHERE id = $1 AND organization_id = $2`, [req.params.id, req.orgId]);
    if (!rowCount) return res.status(404).json({ error: 'Not found' });
    res.status(204).send();
  } catch (err) { next(err); }
});

// ── Tech Certifications ──────────────────────────────────────
router.get('/certifications', use, perm, async (req, res, next) => {
  try {
    const { user_id = '', search = '', page: _p, limit: _l } = req.query;
    const { page, limit, offset } = safePaginate(_p, _l);
    const params = [req.orgId];
    let where = 'WHERE tc.organization_id = $1';
    if (user_id) { params.push(user_id); where += ` AND tc.user_id = $${params.length}`; }
    if (search)  { params.push(`%${search}%`); where += ` AND (tc.cert_name ILIKE $${params.length} OR tc.issuing_body ILIKE $${params.length})`; }
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT tc.*, u.name AS user_name_resolved FROM tech_certifications tc
             LEFT JOIN users u ON tc.user_id = u.id
             ${where} ORDER BY tc.expiry_date ASC NULLS LAST
             LIMIT $${params.length - 1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM tech_certifications tc ${where}`, params.slice(0, -2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch (err) { next(err); }
});

router.post('/certifications', use, perm, write,
  [body('cert_name').notEmpty().trim().isLength({ max: 200 }),
   body('type').isIn(['certification','license','safety','oem_training','internal','ceu'])],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
      const { user_id, user_name, cert_name, issuing_body, cert_number, type,
              issue_date, expiry_date, renewal_reminder_days, document_url } = req.body;
      const { rows } = await query(
        `INSERT INTO tech_certifications (organization_id, user_id, user_name, cert_name, issuing_body,
          cert_number, type, issue_date, expiry_date, renewal_reminder_days, document_url)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11) RETURNING *`,
        [req.orgId, user_id || null, user_name || null, cert_name, issuing_body || null,
         cert_number || null, type, issue_date || null, expiry_date || null,
         renewal_reminder_days || 90, document_url || null]);
      res.status(201).json(rows[0]);
    } catch (err) { next(err); }
  });

router.patch('/certifications/:id', use, perm, write, async (req, res, next) => {
  try {
    const allowed = ['cert_name','issuing_body','cert_number','type','issue_date','expiry_date','renewal_reminder_days','document_url','user_name'];
    const params = [req.orgId];
    const sets = buildPatchSets(allowed, req.body, params);
    sets.push('updated_at = NOW()');
    params.push(req.params.id);
    const { rows } = await query(
      `UPDATE tech_certifications SET ${sets.join(', ')} WHERE organization_id = $1 AND id = $${params.length} RETURNING *`, params);
    if (!rows.length) return res.status(404).json({ error: 'Not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

router.delete('/certifications/:id', use, perm, write, async (req, res, next) => {
  try {
    const { rowCount } = await query(
      `DELETE FROM tech_certifications WHERE id = $1 AND organization_id = $2`, [req.params.id, req.orgId]);
    if (!rowCount) return res.status(404).json({ error: 'Not found' });
    res.status(204).send();
  } catch (err) { next(err); }
});

// ── Training Records ─────────────────────────────────────────
router.get('/records', use, perm, async (req, res, next) => {
  try {
    const { user_id = '', search = '', page: _p, limit: _l } = req.query;
    const { page, limit, offset } = safePaginate(_p, _l);
    const params = [req.orgId];
    let where = 'WHERE organization_id = $1';
    if (user_id) { params.push(user_id); where += ` AND user_id = $${params.length}`; }
    if (search)  { params.push(`%${search}%`); where += ` AND (course_name ILIKE $${params.length} OR provider ILIKE $${params.length})`; }
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT * FROM training_records ${where} ORDER BY completed_date DESC NULLS LAST LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM training_records ${where}`, params.slice(0,-2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch (err) { next(err); }
});

router.post('/records', use, perm, write,
  [body('course_name').notEmpty().trim().isLength({ max: 200 })],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
      const { user_id, user_name, course_name, provider, completed_date, ceu_credits, notes } = req.body;
      const { rows } = await query(
        `INSERT INTO training_records (organization_id, user_id, user_name, course_name, provider, completed_date, ceu_credits, notes)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8) RETURNING *`,
        [req.orgId, user_id || null, user_name || null, course_name, provider || null,
         completed_date || null, ceu_credits || 0, notes || null]);
      res.status(201).json(rows[0]);
    } catch (err) { next(err); }
  });

router.patch('/records/:id', use, perm, write, async (req, res, next) => {
  try {
    const allowed = ['course_name','provider','completed_date','ceu_credits','notes','user_name'];
    const params = [req.orgId];
    const sets = buildPatchSets(allowed, req.body, params);
    if (!sets.length) return res.status(400).json({ error: 'No fields to update' });
    params.push(req.params.id);
    const { rows } = await query(
      `UPDATE training_records SET ${sets.join(', ')} WHERE organization_id = $1 AND id = $${params.length} RETURNING *`, params);
    if (!rows.length) return res.status(404).json({ error: 'Not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

router.delete('/records/:id', use, perm, write, async (req, res, next) => {
  try {
    await query(`DELETE FROM training_records WHERE id = $1 AND organization_id = $2`, [req.params.id, req.orgId]);
    res.status(204).send();
  } catch (err) { next(err); }
});

// ── GET /training/matrix — matrix view per user vs requirements ──
router.get('/matrix', use, perm, async (req, res, next) => {
  try {
    const [reqs, certs, users] = await Promise.all([
      query(`SELECT * FROM cert_requirements WHERE organization_id = $1 ORDER BY name`, [req.orgId]),
      query(`SELECT * FROM tech_certifications WHERE organization_id = $1`, [req.orgId]),
      query(`SELECT id, name, email FROM users WHERE organization_id = $1 AND role IN ('technician','operations_manager') ORDER BY name`, [req.orgId]),
    ]);
    res.json({ requirements: reqs.rows, certifications: certs.rows, users: users.rows });
  } catch (err) { next(err); }
});

// ── GET /training/expiring — certs expiring in N days ────────
router.get('/expiring', use, perm, async (req, res, next) => {
  try {
    const days = parseInt(req.query.days) || 90;
    const { rows } = await query(
      `SELECT tc.*, u.name AS user_name_resolved FROM tech_certifications tc
       LEFT JOIN users u ON tc.user_id = u.id
       WHERE tc.organization_id = $1
         AND tc.expiry_date IS NOT NULL
         AND tc.expiry_date <= NOW() + ($2 || ' days')::INTERVAL
         AND tc.expiry_date >= NOW()
       ORDER BY tc.expiry_date ASC`, [req.orgId, days]);
    res.json(rows);
  } catch (err) { next(err); }
});

module.exports = router;
