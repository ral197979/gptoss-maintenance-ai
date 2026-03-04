/**
 * Global Search — GET /api/search?q=&limit= (v2.35.0)
 * All queries scoped to req.orgId
 */
const router = require('express').Router();
const { query } = require('../config/db');
const { authenticate } = require('../middleware/auth');

const MAX = 8;

router.get('/', authenticate, async (req, res, next) => {
  try {
    const q = (req.query.q || '').trim().slice(0, 200);
    if (!q || q.length < 2) return res.json({ results: [], query: q });

    const term = `%${q}%`;
    const o = req.orgId;

    const [assets, workorders, vendors, buildings, inventory] = await Promise.all([
      query(
        `SELECT 'asset' AS type, id, asset_tag AS subtitle, name AS title, category AS meta, status, building_id
         FROM assets WHERE organization_id=$1 AND (name ILIKE $2 OR asset_tag ILIKE $2 OR category ILIKE $2 OR location ILIKE $2 OR manufacturer ILIKE $2 OR model ILIKE $2)
         ORDER BY name ILIKE $3 DESC, asset_tag ILIKE $3 DESC, name LIMIT $4`,
        [o, term, `${q}%`, MAX]
      ),
      query(
        `SELECT 'workorder' AS type, w.id, w.wo_number AS subtitle, w.title, w.status AS meta, w.priority, b.name AS building_name
         FROM work_orders w LEFT JOIN buildings b ON w.building_id = b.id
         WHERE w.organization_id=$1 AND (w.title ILIKE $2 OR w.wo_number ILIKE $2 OR w.description ILIKE $2)
         ORDER BY w.wo_number ILIKE $3 DESC, w.title ILIKE $3 DESC, w.created_at DESC LIMIT $4`,
        [o, term, `${q}%`, MAX]
      ),
      query(
        `SELECT 'vendor' AS type, id, email AS subtitle, name AS title, specialty AS meta
         FROM vendors WHERE organization_id=$1 AND (name ILIKE $2 OR specialty ILIKE $2 OR contact_name ILIKE $2)
         ORDER BY name ILIKE $3 DESC, name LIMIT $4`,
        [o, term, `${q}%`, MAX]
      ),
      query(
        `SELECT 'building' AS type, id, city AS subtitle, name AS title, address AS meta
         FROM buildings WHERE organization_id=$1 AND (name ILIKE $2 OR address ILIKE $2 OR city ILIKE $2)
         ORDER BY name ILIKE $3 DESC, name LIMIT $4`,
        [o, term, `${q}%`, MAX]
      ),
      query(
        `SELECT 'inventory' AS type, id, part_number AS subtitle, name AS title, category AS meta
         FROM inventory WHERE organization_id=$1 AND (name ILIKE $2 OR part_number ILIKE $2)
         ORDER BY name ILIKE $3 DESC, name LIMIT $4`,
        [o, term, `${q}%`, MAX]
      ),
    ]);

    const results = {
      assets:     assets.rows,
      workorders: workorders.rows,
      vendors:    vendors.rows,
      buildings:  buildings.rows,
      inventory:  inventory.rows,
    };

    const total = Object.values(results).reduce((s, r) => s + r.length, 0);
    res.json({ query: q, total, results });
  } catch (err) { next(err); }
});

module.exports = router;
