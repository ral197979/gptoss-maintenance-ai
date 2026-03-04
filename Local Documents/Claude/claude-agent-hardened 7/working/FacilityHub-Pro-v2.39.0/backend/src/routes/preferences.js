/**
 * User Preferences — /api/preferences
 * Replaces localStorage dashboard widget config with server-side persistence.
 *
 * GET  /api/preferences     — fetch current user's preferences
 * PUT  /api/preferences     — save/merge current user's preferences
 */
const router = require('express').Router();
const { query } = require('../config/db');
const { authenticate } = require('../middleware/auth');

// GET /api/preferences
router.get('/', authenticate, async (req, res, next) => {
  try {
    const { rows } = await query(
      'SELECT prefs FROM user_preferences WHERE user_id = $1',
      [req.user.id]
    );
    res.json(rows[0]?.prefs || {});
  } catch (err) { next(err); }
});

// PUT /api/preferences
router.put('/', authenticate, async (req, res, next) => {
  try {
    const patch = req.body;
    if (typeof patch !== 'object' || Array.isArray(patch)) {
      return res.status(400).json({ error: 'Preferences must be a JSON object' });
    }
    if (Object.keys(patch).length > 50) {
      return res.status(400).json({ error: 'Too many preference keys (max 50)' });
    }

    const { rows } = await query(
      `INSERT INTO user_preferences (user_id, prefs, updated_at)
       VALUES ($1, $2::jsonb, NOW())
       ON CONFLICT (user_id) DO UPDATE
         SET prefs = user_preferences.prefs || $2::jsonb,
             updated_at = NOW()
       RETURNING prefs`,
      [req.user.id, JSON.stringify(patch)]
    );
    res.json(rows[0].prefs);
  } catch (err) { next(err); }
});

module.exports = router;
