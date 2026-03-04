const router = require('express').Router();
const { body, validationResult } = require('express-validator');
const { query, withTransaction } = require('../config/db');
const { authenticate, requirePermission, requireRole } = require('../middleware/auth');
const { auditMiddleware } = require('../middleware/errorHandler');

const use = [authenticate, requirePermission('procurement')];
const MAX_PAGE_LIMIT = 100;
const safePaginate = (rawPage, rawLimit, defaultLimit = 25) => {
  const page  = Math.max(1, parseInt(rawPage) || 1);
  const parsed = parseInt(rawLimit);
  const limit = Math.min(MAX_PAGE_LIMIT, (isNaN(parsed) || parsed <= 0) ? defaultLimit : Math.max(1, parsed));
  return { page, limit, offset: (page - 1) * limit };
};
const nextPONumber = async () => {
  const { rows } = await query(`SELECT nextval('po_number_seq') AS n`);
  return `PO-${new Date().getFullYear()}-${String(rows[0].n).padStart(5,'0')}`;
};

router.get('/', use, async (req, res, next) => {
  try {
    const { status='', vendor='', page: _rawPage=1, limit: _rawLimit=25 } = req.query;
    const { page, limit, offset } = safePaginate(_rawPage, _rawLimit, 25);
    const params = [req.orgId]; let where = 'WHERE p.organization_id = $1';
    if (status) { params.push(status); where += ` AND p.status = $${params.length}`; }
    if (vendor) { params.push(vendor); where += ` AND p.vendor_id = $${params.length}`; }
    params.push(limit, offset);
    const [data, count] = await Promise.all([
      query(`SELECT p.*, v.name AS vendor_name, u.name AS requester_name, a.name AS approver_name,
               (SELECT COUNT(*) FROM po_line_items li WHERE li.purchase_order_id = p.id) AS line_count
             FROM purchase_orders p LEFT JOIN vendors v ON p.vendor_id = v.id LEFT JOIN users u ON p.requester_id = u.id LEFT JOIN users a ON p.approver_id = a.id
             ${where} ORDER BY p.created_at DESC LIMIT $${params.length-1} OFFSET $${params.length}`, params),
      query(`SELECT COUNT(*) FROM purchase_orders p ${where}`, params.slice(0,-2)),
    ]);
    res.json({ data: data.rows, total: parseInt(count.rows[0].count), page, limit });
  } catch(err) { next(err); }
});

router.get('/:id', use, async (req, res, next) => {
  try {
    const [po, lines] = await Promise.all([
      query(`SELECT p.*, v.name AS vendor_name, u.name AS requester_name FROM purchase_orders p LEFT JOIN vendors v ON p.vendor_id = v.id LEFT JOIN users u ON p.requester_id = u.id WHERE p.id=$1 AND p.organization_id=$2`, [req.params.id, req.orgId]),
      query(`SELECT li.*, i.name AS part_name, i.part_number FROM po_line_items li LEFT JOIN inventory i ON li.inventory_id = i.id WHERE li.purchase_order_id=$1 ORDER BY li.id`, [req.params.id]),
    ]);
    if (!po.rows.length) return res.status(404).json({ error: 'PO not found' });
    res.json({ ...po.rows[0], line_items: lines.rows });
  } catch(err) { next(err); }
});

router.post('/', use,
  [body('title').optional().trim().isLength({max:200}),
   body('notes').optional().trim().isLength({max:2000}),
   body('line_items').optional().isArray(),
   body('line_items.*.description').optional().trim().isLength({max:500}),
   body('line_items.*.quantity').optional().isInt({min:1}).withMessage('Quantity must be at least 1'),
   body('line_items.*.unit_cost').optional().isFloat({min:0}).withMessage('Unit cost cannot be negative')],
  auditMiddleware('create','procurement'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const result = await withTransaction(async (client) => {
      const poNumber = await nextPONumber();
      const { vendor_id, title, expected_delivery, notes, line_items } = req.body;
      const { rows } = await client.query(`
        INSERT INTO purchase_orders (po_number,vendor_id,title,status,requester_id,expected_delivery,notes,organization_id)
        VALUES ($1,$2,$3,'draft',$4,$5,$6,$7) RETURNING *`,
        [poNumber, vendor_id||null, title||`PO ${poNumber}`, req.user.id, expected_delivery||null, notes||null, req.orgId]);
      const po = rows[0];
      let total = 0;
      if (line_items?.length) {
        for (const li of line_items) {
          // eslint-disable-next-line no-await-in-loop
          await client.query(`INSERT INTO po_line_items (purchase_order_id,inventory_id,description,quantity,unit_cost) VALUES ($1,$2,$3,$4,$5)`,
            [po.id, li.inventory_id||null, li.description, li.quantity||1, li.unit_cost||0]);
          total += (li.quantity||1) * (li.unit_cost||0);
        }
        await client.query('UPDATE purchase_orders SET total_amount=$1 WHERE id=$2', [total, po.id]);
      }
      return { ...po, total_amount: total };
    });
    res.status(201).json(result);
  } catch(err) { next(err); }
});

router.patch('/:id', use,
  [body('status').optional().isIn(['draft','pending-approval','approved','ordered','received','cancelled']),
   body('title').optional().trim().isLength({min:1, max:200}),
   body('notes').optional().trim().isLength({max:2000})],
  auditMiddleware('edit','procurement'), async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const allowed = ['status','vendor_id','title','expected_delivery','notes','approver_id'];
    const updates = Object.entries(req.body).filter(([k]) => allowed.includes(k));
    if (!updates.length) return res.status(400).json({ error: 'No valid fields' });
    const setClauses = updates.map(([k],i) => `${k} = $${i+3}`).join(', ');
    const { rows } = await query(`UPDATE purchase_orders SET ${setClauses}, updated_at=NOW() WHERE id=$1 AND organization_id=$2 RETURNING *`, [req.params.id, req.orgId, ...updates.map(([,v])=>v)]);
    if (!rows.length) return res.status(404).json({ error: 'PO not found' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

router.post('/:id/approve', authenticate, requireRole('admin','facility_manager','operations_manager'), auditMiddleware('approve','procurement'), async (req, res, next) => {
  try {
    const { rows } = await query(`UPDATE purchase_orders SET status='approved', approver_id=$1, updated_at=NOW() WHERE id=$2 AND organization_id=$3 AND status='pending-approval' RETURNING *`, [req.user.id, req.params.id, req.orgId]);
    if (!rows.length) return res.status(409).json({ error: 'PO not found or not in pending-approval status' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

router.post('/:id/submit', use, auditMiddleware('edit','procurement'), async (req, res, next) => {
  try {
    const { rows } = await query(`UPDATE purchase_orders SET status='pending-approval', updated_at=NOW() WHERE id=$1 AND organization_id=$2 AND status='draft' RETURNING *`, [req.params.id, req.orgId]);
    if (!rows.length) return res.status(409).json({ error: 'PO not found or not in draft status' });
    res.json(rows[0]);
  } catch(err) { next(err); }
});

router.delete('/:id', use, requireRole('admin','facility_manager','operations_manager'), auditMiddleware('delete','procurement'), async (req, res, next) => {
  try {
    const { rows } = await query(`DELETE FROM purchase_orders WHERE id=$1 AND organization_id=$2 AND status='draft' RETURNING id`, [req.params.id, req.orgId]);
    if (!rows.length) return res.status(409).json({ error: 'PO not found or cannot delete non-draft PO' });
    res.json({ message: 'Deleted', id: req.params.id });
  } catch(err) { next(err); }
});

module.exports = router;
