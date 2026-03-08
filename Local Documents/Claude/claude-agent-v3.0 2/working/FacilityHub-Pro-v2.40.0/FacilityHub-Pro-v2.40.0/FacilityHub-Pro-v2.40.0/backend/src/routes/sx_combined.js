/**
 * routes/sx_combined.js — Punch List, Quotes, Integrations, Client Portal, Live Progress
 * Ported from serviceX v15.4
 */
const router = require('express').Router();
const crypto = require('crypto');
const { body, validationResult } = require('express-validator');
const { query } = require('../config/db');
const { requirePermission, requireRole } = require('../middleware/auth');
const { authenticateApiKey } = require('../middleware/apiKeyAuth');
const { auditMiddleware } = require('../middleware/errorHandler');

const use   = authenticateApiKey;
const write = requireRole('technician','operations_manager','facility_manager','admin');
const mgr   = requireRole('operations_manager','facility_manager','admin');

const safePaginate = (p, l, def = 25) => {
  const page  = Math.max(1, parseInt(p) || 1);
  const limit = Math.min(100, (parseInt(l) > 0 ? parseInt(l) : def));
  return { page, limit, offset: (page - 1) * limit };
};

// ════════════════════════════════════════════════════════════
// PUNCH LISTS  /punchlist
// ════════════════════════════════════════════════════════════
const plRouter = require('express').Router();

plRouter.get('/', use, requirePermission('punchlist'), async (req, res, next) => {
  try {
    const { status = '', work_order_id = '', page: _p, limit: _l } = req.query;
    const { page, limit, offset } = safePaginate(_p, _l);
    const params = [req.orgId];
    let where = 'WHERE pl.organization_id = $1';
    if (status)        { params.push(status);        where += ` AND pl.status = $${params.length}`; }
    if (work_order_id) { params.push(work_order_id); where += ` AND pl.work_order_id = $${params.length}`; }
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT pl.*, w.wo_number, a.name AS asset_name, b.name AS building_name,
               (SELECT COUNT(*) FROM punch_list_items pli WHERE pli.punch_list_id = pl.id)            AS total_items,
               (SELECT COUNT(*) FROM punch_list_items pli WHERE pli.punch_list_id = pl.id AND pli.status = 'complete') AS complete_items
             FROM punch_lists pl
             LEFT JOIN work_orders w ON pl.work_order_id = w.id
             LEFT JOIN assets a      ON pl.asset_id      = a.id
             LEFT JOIN buildings b   ON pl.building_id   = b.id
             ${where} ORDER BY pl.created_at DESC
             LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM punch_lists pl ${where}`, params.slice(0,-2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch (err) { next(err); }
});

plRouter.get('/:id', use, requirePermission('punchlist'), async (req, res, next) => {
  try {
    const { rows } = await query(
      `SELECT pl.*, w.wo_number, a.name AS asset_name, b.name AS building_name,
              (SELECT json_agg(pli ORDER BY pli.sort_order) FROM punch_list_items pli WHERE pli.punch_list_id = pl.id) AS items
       FROM punch_lists pl
       LEFT JOIN work_orders w ON pl.work_order_id = w.id
       LEFT JOIN assets a      ON pl.asset_id      = a.id
       LEFT JOIN buildings b   ON pl.building_id   = b.id
       WHERE pl.id = $1 AND pl.organization_id = $2`, [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Punch list not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

plRouter.post('/', use, requirePermission('punchlist'), write,
  [body('title').notEmpty().trim().isLength({ max: 200 })],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
      const { title, work_order_id, asset_id, building_id, status, due_date, notes, items } = req.body;
      const { rows } = await query(
        `INSERT INTO punch_lists (organization_id, title, work_order_id, asset_id, building_id, status, due_date, created_by_id, notes)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9) RETURNING *`,
        [req.orgId, title, work_order_id || null, asset_id || null, building_id || null,
         status || 'open', due_date || null, req.user.id, notes || null]);
      const pl = rows[0];
      if (Array.isArray(items) && items.length) {
        for (let i = 0; i < items.length; i++) {
          const it = items[i];
          await query(
            `INSERT INTO punch_list_items (punch_list_id, organization_id, description, location, category, priority, status, sort_order)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8)`,
            [pl.id, req.orgId, it.description, it.location || null, it.category || 'general',
             it.priority || 'medium', it.status || 'open', i]);
        }
      }
      res.status(201).json(pl);
    } catch (err) { next(err); }
  });

plRouter.patch('/:id', use, requirePermission('punchlist'), write, async (req, res, next) => {
  try {
    const allowed = ['title','status','due_date','notes','work_order_id','asset_id','building_id'];
    const sets = ['updated_at = NOW()']; const params = [req.orgId];
    for (const k of allowed) {
      if (req.body[k] !== undefined) { params.push(req.body[k]); sets.push(`${k} = $${params.length}`); }
    }
    params.push(req.params.id);
    const { rows } = await query(
      `UPDATE punch_lists SET ${sets.join(', ')} WHERE organization_id = $1 AND id = $${params.length} RETURNING *`, params);
    if (!rows.length) return res.status(404).json({ error: 'Punch list not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

plRouter.patch('/:id/items/:itemId', use, requirePermission('punchlist'), write, async (req, res, next) => {
  try {
    const allowed = ['description','location','category','priority','status','notes','assigned_to_id','assigned_to_name','due_date'];
    const sets = []; const params = [req.orgId];
    for (const k of allowed) {
      if (req.body[k] !== undefined) { params.push(req.body[k]); sets.push(`${k} = $${params.length}`); }
    }
    if (req.body.status === 'complete') { sets.push(`completed_at = NOW()`); }
    if (!sets.length) return res.status(400).json({ error: 'No fields' });
    params.push(req.params.itemId, req.params.id);
    const { rows } = await query(
      `UPDATE punch_list_items SET ${sets.join(', ')} WHERE organization_id = $1 AND id = $${params.length-1} AND punch_list_id = $${params.length} RETURNING *`, params);
    if (!rows.length) return res.status(404).json({ error: 'Item not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

plRouter.delete('/:id', use, requirePermission('punchlist'), mgr, async (req, res, next) => {
  try {
    const { rowCount } = await query(
      `DELETE FROM punch_lists WHERE id = $1 AND organization_id = $2`, [req.params.id, req.orgId]);
    if (!rowCount) return res.status(404).json({ error: 'Not found' });
    res.status(204).send();
  } catch (err) { next(err); }
});

// ════════════════════════════════════════════════════════════
// QUOTES  /quotes
// ════════════════════════════════════════════════════════════
const qRouter = require('express').Router();

qRouter.get('/', use, requirePermission('quotes'), async (req, res, next) => {
  try {
    const { status = '', search = '', page: _p, limit: _l } = req.query;
    const { page, limit, offset } = safePaginate(_p, _l);
    const params = [req.orgId];
    let where = 'WHERE q.organization_id = $1';
    if (status) { params.push(status); where += ` AND q.status = $${params.length}`; }
    if (search) { params.push(`%${search}%`); where += ` AND (q.quote_number ILIKE $${params.length} OR q.title ILIKE $${params.length} OR q.contact_name ILIKE $${params.length})`; }
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT q.*, w.wo_number, a.name AS asset_name, u.name AS created_by_name
             FROM quotes q
             LEFT JOIN work_orders w ON q.work_order_id = w.id
             LEFT JOIN assets a      ON q.asset_id      = a.id
             LEFT JOIN users u       ON q.created_by_id = u.id
             ${where} ORDER BY q.created_at DESC
             LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*), SUM(grand_total) AS total_value FROM quotes q ${where}`, params.slice(0,-2)),
    ]);
    res.json({
      data: data.rows,
      total: parseInt(count.rows[0].count),
      total_value: parseFloat(count.rows[0].total_value) || 0,
      page,
      limit,
    });
  } catch (err) { next(err); }
});

qRouter.get('/:id', use, requirePermission('quotes'), async (req, res, next) => {
  try {
    const { rows } = await query(
      `SELECT q.*,
              (SELECT json_agg(li ORDER BY li.sort_order) FROM quote_line_items li WHERE li.quote_id = q.id) AS line_items
       FROM quotes q WHERE q.id = $1 AND q.organization_id = $2`, [req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Quote not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

qRouter.post('/', use, requirePermission('quotes'), write, auditMiddleware('create', 'quotes'),
  [body('title').notEmpty().trim().isLength({ max: 200 })],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
      const { rows: seq } = await query(`SELECT nextval('quote_seq') AS n`);
      const quote_number = `Q-${new Date().getFullYear()}-${String(seq[0].n).padStart(4,'0')}`;
      const { title, status, work_order_id, asset_id, contact_name, contact_email,
              valid_until, labor_total, parts_total, tax_rate, notes, terms, line_items } = req.body;
      const lt  = parseFloat(labor_total) || 0;
      const pt  = parseFloat(parts_total) || 0;
      const tr  = parseFloat(tax_rate) || 0;
      const subtotal = lt + pt;
      const tax = subtotal * tr;
      const grand = subtotal + tax;
      const { rows } = await query(
        `INSERT INTO quotes (quote_number, organization_id, title, status, work_order_id, asset_id,
          contact_name, contact_email, valid_until, labor_total, parts_total, tax_rate, tax_amount,
          grand_total, notes, terms, created_by_id)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17) RETURNING *`,
        [quote_number, req.orgId, title, status || 'draft', work_order_id || null, asset_id || null,
         contact_name || null, contact_email || null, valid_until || null, lt, pt, tr, tax, grand,
         notes || null, terms || null, req.user.id]);
      const q = rows[0];
      if (Array.isArray(line_items) && line_items.length) {
        for (let i = 0; i < line_items.length; i++) {
          const li = line_items[i];
          const total = (parseFloat(li.quantity) || 1) * (parseFloat(li.unit_price) || 0);
          await query(
            `INSERT INTO quote_line_items (quote_id, organization_id, type, description, quantity, unit_price, total_price, sort_order)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8)`,
            [q.id, req.orgId, li.type || 'labor', li.description, parseFloat(li.quantity) || 1,
             parseFloat(li.unit_price) || 0, total, i]);
        }
      }
      res.status(201).json(q);
    } catch (err) { next(err); }
  });

qRouter.patch('/:id', use, requirePermission('quotes'), write, async (req, res, next) => {
  try {
    const allowed = ['title','status','contact_name','contact_email','valid_until','labor_total',
      'parts_total','tax_rate','notes','terms','approved_by','work_order_id','asset_id'];
    const sets = ['updated_at = NOW()']; const params = [req.orgId];
    for (const k of allowed) {
      if (req.body[k] !== undefined) { params.push(req.body[k]); sets.push(`${k} = $${params.length}`); }
    }
    // Recalculate totals if values changed
    if (req.body.labor_total !== undefined || req.body.parts_total !== undefined || req.body.tax_rate !== undefined) {
      sets.push(`tax_amount = (COALESCE(labor_total,0) + COALESCE(parts_total,0)) * COALESCE(tax_rate,0)`);
      sets.push(`grand_total = (COALESCE(labor_total,0) + COALESCE(parts_total,0)) * (1 + COALESCE(tax_rate,0))`);
    }
    if (req.body.status === 'approved') { sets.push(`approved_at = NOW()`); }
    if (req.body.status === 'sent')     { sets.push(`sent_at = NOW()`); }
    params.push(req.params.id);
    const { rows } = await query(
      `UPDATE quotes SET ${sets.join(', ')} WHERE organization_id = $1 AND id = $${params.length} RETURNING *`, params);
    if (!rows.length) return res.status(404).json({ error: 'Quote not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

qRouter.delete('/:id', use, requirePermission('quotes'), mgr, async (req, res, next) => {
  try {
    const { rowCount } = await query(
      `DELETE FROM quotes WHERE id = $1 AND organization_id = $2`, [req.params.id, req.orgId]);
    if (!rowCount) return res.status(404).json({ error: 'Quote not found' });
    res.status(204).send();
  } catch (err) { next(err); }
});

// ════════════════════════════════════════════════════════════
// INTEGRATIONS  /integrations
// ════════════════════════════════════════════════════════════
const intRouter = require('express').Router();

intRouter.get('/', use, requirePermission('settings'), async (req, res, next) => {
  try {
    const { rows } = await query(
      `SELECT * FROM integration_settings WHERE organization_id = $1 ORDER BY integration_id`, [req.orgId]);
    res.json(rows);
  } catch (err) { next(err); }
});

intRouter.put('/:integrationId', use, requirePermission('settings'), mgr, async (req, res, next) => {
  try {
    const { enabled, config } = req.body;
    const { rows } = await query(
      `INSERT INTO integration_settings (organization_id, integration_id, enabled, config)
       VALUES ($1,$2,$3,$4)
       ON CONFLICT (organization_id, integration_id)
       DO UPDATE SET enabled = EXCLUDED.enabled, config = EXCLUDED.config, updated_at = NOW()
       RETURNING *`,
      [req.orgId, req.params.integrationId, enabled !== false, config || {}]);
    res.json(rows[0]);
  } catch (err) { next(err); }
});

intRouter.post('/:integrationId/sync', use, requirePermission('settings'), mgr, async (req, res, next) => {
  try {
    await query(
      `UPDATE integration_settings SET last_sync_at = NOW(), sync_status = 'syncing'
       WHERE organization_id = $1 AND integration_id = $2`, [req.orgId, req.params.integrationId]);
    // In production, would enqueue a job — here we just mark synced
    await query(
      `UPDATE integration_settings SET sync_status = 'ok'
       WHERE organization_id = $1 AND integration_id = $2`, [req.orgId, req.params.integrationId]);
    res.json({ synced: true });
  } catch (err) { next(err); }
});

intRouter.get('/webhooks', use, requirePermission('settings'), async (req, res, next) => {
  try {
    const { rows } = await query(
      `SELECT * FROM integration_webhooks WHERE organization_id = $1 ORDER BY created_at DESC`, [req.orgId]);
    res.json(rows);
  } catch (err) { next(err); }
});

intRouter.post('/webhooks', use, requirePermission('settings'), mgr,
  [body('integration_id').notEmpty(),
   body('event_type').notEmpty(),
   body('endpoint_url').isURL()],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
      const { integration_id, event_type, endpoint_url } = req.body;
      const { rows } = await query(
        `INSERT INTO integration_webhooks (organization_id, integration_id, event_type, endpoint_url)
         VALUES ($1,$2,$3,$4) RETURNING *`,
        [req.orgId, integration_id, event_type, endpoint_url]);
      res.status(201).json(rows[0]);
    } catch (err) { next(err); }
  });

intRouter.delete('/webhooks/:id', use, requirePermission('settings'), mgr, async (req, res, next) => {
  try {
    await query(`DELETE FROM integration_webhooks WHERE id = $1 AND organization_id = $2`, [req.params.id, req.orgId]);
    res.status(204).send();
  } catch (err) { next(err); }
});

// ════════════════════════════════════════════════════════════
// CLIENT PORTAL  /portal
// ════════════════════════════════════════════════════════════
const portalRouter = require('express').Router();

// Admin: manage tokens
portalRouter.get('/tokens', use, requirePermission('settings'), mgr, async (req, res, next) => {
  try {
    const { rows } = await query(
      `SELECT cpt.*, u.name AS created_by_name FROM client_portal_tokens cpt
       LEFT JOIN users u ON cpt.created_by_id = u.id
       WHERE cpt.organization_id = $1 ORDER BY cpt.created_at DESC`, [req.orgId]);
    res.json(rows);
  } catch (err) { next(err); }
});

portalRouter.post('/tokens', use, requirePermission('settings'), mgr,
  [body('label').notEmpty().trim()],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
      const { label, contact_name, contact_email, permissions, expires_at } = req.body;
      // HIGH-SEC FIX: Store SHA-256 hash instead of plaintext token.
      // Raw token returned once at creation; only hash is persisted.
      const rawToken = crypto.randomBytes(32).toString('hex');
      const tokenHash = crypto.createHash('sha256').update(rawToken).digest('hex');
      const { rows } = await query(
        `INSERT INTO client_portal_tokens (organization_id, token, label, contact_name, contact_email, permissions, expires_at, created_by_id)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8) RETURNING id, organization_id, label, contact_name, contact_email, permissions, expires_at, created_by_id, created_at`,
        [req.orgId, tokenHash, label, contact_name || null, contact_email || null,
         permissions || ['view_workorders','view_assets'], expires_at || null, req.user.id]);
      res.status(201).json({ ...rows[0], token: rawToken, warning: 'Store this token securely — it will not be shown again.' });
    } catch (err) { next(err); }
  });

portalRouter.patch('/tokens/:id', use, requirePermission('settings'), mgr, async (req, res, next) => {
  try {
    const { active, label, permissions } = req.body;
    const { rows } = await query(
      `UPDATE client_portal_tokens SET
         active = COALESCE($1, active),
         label  = COALESCE($2, label),
         permissions = COALESCE($3, permissions)
       WHERE id = $4 AND organization_id = $5 RETURNING *`,
      [active, label || null, permissions || null, req.params.id, req.orgId]);
    if (!rows.length) return res.status(404).json({ error: 'Token not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

portalRouter.delete('/tokens/:id', use, requirePermission('settings'), mgr, async (req, res, next) => {
  try {
    await query(`DELETE FROM client_portal_tokens WHERE id = $1 AND organization_id = $2`, [req.params.id, req.orgId]);
    res.status(204).send();
  } catch (err) { next(err); }
});

// Public portal view (token-authenticated)
// MEDIUM-SEC FIX: Accept token via Authorization header (preferred) or query param (deprecated).
// Tokens in URLs are logged by servers, proxies, and browser history.
portalRouter.get('/view', async (req, res, next) => {
  try {
    const authHeader = req.headers.authorization;
    const token = (authHeader?.startsWith('Bearer ') ? authHeader.slice(7) : null)
      || (typeof req.query.token === 'string' ? req.query.token : null);
    if (!token) return res.status(401).json({ error: 'Token required — pass via Authorization: Bearer header' });
    // HIGH-SEC FIX: Hash incoming token before DB lookup (tokens stored as SHA-256 hashes)
    const tokenHash = crypto.createHash('sha256').update(token).digest('hex');
    const { rows: tokenRows } = await query(
      `SELECT * FROM client_portal_tokens WHERE token = $1 AND active = true
       AND (expires_at IS NULL OR expires_at > NOW())`, [tokenHash]);
    if (!tokenRows.length) return res.status(403).json({ error: 'Invalid or expired token' });
    const pt = tokenRows[0];
    await query(`UPDATE client_portal_tokens SET last_used_at = NOW() WHERE id = $1`, [pt.id]);
    const perms = pt.permissions || [];
    const result = { organization_id: pt.organization_id, label: pt.label, contact_name: pt.contact_name };
    if (perms.includes('view_workorders')) {
      const { rows } = await query(
        `SELECT wo_number, title, status, priority, due_date, created_at FROM work_orders
         WHERE organization_id = $1 AND status NOT IN ('closed') ORDER BY due_date ASC LIMIT 50`, [pt.organization_id]);
      result.work_orders = rows;
    }
    if (perms.includes('view_assets')) {
      const { rows } = await query(
        `SELECT asset_tag, name, status, location FROM assets
         WHERE organization_id = $1 ORDER BY name LIMIT 100`, [pt.organization_id]);
      result.assets = rows;
    }
    res.json(result);
  } catch (err) { next(err); }
});

// ════════════════════════════════════════════════════════════
// LIVE PROGRESS  /progress
// ════════════════════════════════════════════════════════════
const progressRouter = require('express').Router();

progressRouter.get('/', use, requirePermission('workorders'), async (req, res, next) => {
  try {
    const { status = '' } = req.query;
    const params = [req.orgId];
    let where = 'WHERE lp.organization_id = $1';
    if (status) { params.push(status); where += ` AND lp.status = $${params.length}`; }
    const { rows } = await query(
      `SELECT lp.*, w.wo_number, a.name AS asset_name, u.name AS assigned_to_name_resolved
       FROM live_progress lp
       LEFT JOIN work_orders w ON lp.work_order_id = w.id
       LEFT JOIN assets a      ON lp.asset_id      = a.id
       LEFT JOIN users u       ON lp.assigned_to_id = u.id
       ${where} ORDER BY lp.updated_at DESC LIMIT 50`, params);
    res.json(rows);
  } catch (err) { next(err); }
});

progressRouter.post('/', use, requirePermission('workorders'), write,
  [body('title').notEmpty().trim()],
  async (req, res, next) => {
    try {
      const errors = validationResult(req);
      if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
      const { title, work_order_id, asset_id, assigned_to_id, assigned_to_name, eta, notes, steps } = req.body;
      const { rows } = await query(
        `INSERT INTO live_progress (organization_id, title, work_order_id, asset_id, assigned_to_id, assigned_to_name, eta, notes, steps)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9) RETURNING *`,
        [req.orgId, title, work_order_id || null, asset_id || null,
         assigned_to_id || null, assigned_to_name || null, eta || null, notes || null, JSON.stringify(steps || [])]);
      res.status(201).json(rows[0]);
    } catch (err) { next(err); }
  });

progressRouter.patch('/:id', use, requirePermission('workorders'), write, async (req, res, next) => {
  try {
    const allowed = ['status','progress_pct','current_step','steps','assigned_to_id','assigned_to_name','eta','notes','title'];
    const sets = ['updated_at = NOW()', 'updated_by_id = $2']; const params = [req.orgId, req.user.id];
    for (const k of allowed) {
      if (req.body[k] !== undefined) {
        const val = k === 'steps' ? JSON.stringify(req.body[k]) : req.body[k];
        params.push(val); sets.push(`${k} = $${params.length}`);
      }
    }
    if (req.body.status === 'in_progress' && !req.body.started_at) { sets.push(`started_at = NOW()`); }
    if (req.body.status === 'complete')                            { sets.push(`completed_at = NOW()`); }
    params.push(req.params.id);
    const { rows } = await query(
      `UPDATE live_progress SET ${sets.join(', ')} WHERE organization_id = $1 AND id = $${params.length} RETURNING *`, params);
    if (!rows.length) return res.status(404).json({ error: 'Progress record not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

progressRouter.delete('/:id', use, requirePermission('workorders'), mgr, async (req, res, next) => {
  try {
    await query(`DELETE FROM live_progress WHERE id = $1 AND organization_id = $2`, [req.params.id, req.orgId]);
    res.status(204).send();
  } catch (err) { next(err); }
});

module.exports = { plRouter, qRouter, intRouter, portalRouter, progressRouter };
