// ============================================================
// FacilityHub Pro — Calendar Route (v2.35.0)
// All queries scoped to req.orgId (organization_id)
// ============================================================
const { Router } = require('express');
const { body, query: qv, validationResult } = require('express-validator');
const { query } = require('../config/db');
const { authenticate, requirePermission } = require('../middleware/auth');
const { auditMiddleware } = require('../middleware/errorHandler');

const calendarRouter = Router();
const useCalendar = [authenticate, requirePermission('calendar')];

const EVENT_TYPES = ['work_order','pm_schedule','compliance','lease','capital','event'];
const EVENT_COLORS = {
  work_order: '#3B82F6', pm_schedule: '#10B981', compliance: '#F59E0B',
  lease: '#8B5CF6', capital: '#EF4444', event: '#6B7280',
};

const handleValidation = (req, res) => {
  const errors = validationResult(req);
  if (!errors.isEmpty()) { res.status(400).json({ errors: errors.array() }); return false; }
  return true;
};

calendarRouter.get('/events', useCalendar, [
  qv('start').optional().isISO8601(),
  qv('end').optional().isISO8601(),
  qv('type').optional().isIn([...EVENT_TYPES, '']),
  qv('building').optional().isUUID(),
], async (req, res, next) => {
  try {
    if (!handleValidation(req, res)) return;
    const {
      start  = new Date(new Date().getFullYear(), new Date().getMonth(), 1).toISOString().split('T')[0],
      end    = new Date(new Date().getFullYear(), new Date().getMonth() + 2, 0).toISOString().split('T')[0],
      type   = '',
      building = '',
    } = req.query;

    const events = [];
    const o = req.orgId;

    if (!type || type === 'work_order') {
      const params = [start, end, o];
      let woWhere = `wo.organization_id = $3 AND wo.status NOT IN ('completed','cancelled')
        AND (wo.scheduled_date BETWEEN $1::date AND $2::date
          OR (wo.scheduled_date IS NULL AND wo.created_at::date BETWEEN $1::date AND $2::date))`;
      if (building) { params.push(building); woWhere += ` AND wo.building_id = $${params.length}`; }
      const { rows: wos } = await query(
        `SELECT wo.id, wo.wo_number, wo.title, wo.status, wo.priority, wo.type, wo.scheduled_date, wo.created_at, wo.building_id, b.name AS building_name, u.name AS assigned_to_name
         FROM work_orders wo LEFT JOIN buildings b ON wo.building_id = b.id LEFT JOIN users u ON wo.assigned_to_id = u.id
         WHERE ${woWhere} ORDER BY COALESCE(wo.scheduled_date, wo.created_at::date) LIMIT 200`, params);
      wos.forEach(wo => events.push({ id: `wo-${wo.id}`, source_id: wo.id, source_type: 'work_order', title: `${wo.wo_number}: ${wo.title}`, start: wo.scheduled_date || wo.created_at, allDay: true, color: EVENT_COLORS.work_order, meta: { status: wo.status, priority: wo.priority, type: wo.type, building: wo.building_name, assigned: wo.assigned_to_name }, url: `/workorders?highlight=${wo.id}` }));
    }

    if (!type || type === 'pm_schedule') {
      const params = [start, end, o];
      let pmWhere = `pm.organization_id = $3 AND pm.status = 'active' AND pm.next_due BETWEEN $1::date AND $2::date`;
      if (building) { params.push(building); pmWhere += ` AND a.building_id = $${params.length}`; }
      const { rows: pms } = await query(
        `SELECT pm.id, pm.name, pm.frequency, pm.next_due, pm.estimated_hours, a.asset_tag, a.name AS asset_name, b.name AS building_name
         FROM pm_schedules pm LEFT JOIN assets a ON pm.asset_id = a.id LEFT JOIN buildings b ON a.building_id = b.id
         WHERE ${pmWhere} ORDER BY pm.next_due LIMIT 200`, params);
      pms.forEach(pm => events.push({ id: `pm-${pm.id}`, source_id: pm.id, source_type: 'pm_schedule', title: `PM: ${pm.name}`, start: pm.next_due, allDay: true, color: EVENT_COLORS.pm_schedule, meta: { frequency: pm.frequency, asset: `${pm.asset_tag} — ${pm.asset_name}`, building: pm.building_name, est_hours: pm.estimated_hours }, url: `/pmschedules?highlight=${pm.id}` }));
    }

    if (!type || type === 'compliance') {
      const params = [start, end, o];
      let cWhere = `c.organization_id = $3 AND c.status IN ('pending','in_progress') AND c.next_inspection BETWEEN $1::date AND $2::date`;
      if (building) { params.push(building); cWhere += ` AND c.building_id = $${params.length}`; }
      const { rows: cs } = await query(
        `SELECT c.id, c.name AS title, c.next_inspection AS due_date, c.status, b.name AS building_name
         FROM compliance_checklists c LEFT JOIN buildings b ON c.building_id = b.id
         WHERE ${cWhere} ORDER BY c.next_inspection LIMIT 200`, params);
      cs.forEach(c => events.push({ id: `comp-${c.id}`, source_id: c.id, source_type: 'compliance', title: `Compliance: ${c.title}`, start: c.due_date, allDay: true, color: EVENT_COLORS.compliance, meta: { status: c.status, building: c.building_name }, url: `/compliance?highlight=${c.id}` }));
    }

    if (!type || type === 'lease') {
      const params = [start, end, o];
      let lWhere = `l.organization_id = $3 AND l.status = 'active' AND l.end_date BETWEEN $1::date AND $2::date`;
      if (building) { params.push(building); lWhere += ` AND l.building_id = $${params.length}`; }
      const { rows: ls } = await query(
        `SELECT l.id, l.lease_number, l.tenant AS tenant_name, l.end_date, b.name AS building_name
         FROM leases l LEFT JOIN buildings b ON l.building_id = b.id
         WHERE ${lWhere} ORDER BY l.end_date LIMIT 100`, params);
      ls.forEach(l => events.push({ id: `lease-expiry-${l.id}`, source_id: l.id, source_type: 'lease', title: `Lease Expiry: ${l.tenant_name}`, start: l.end_date, allDay: true, color: '#DC2626', meta: { lease_number: l.lease_number, building: l.building_name, subtype: 'expiry' }, url: `/leases?highlight=${l.id}` }));
    }

    if (!type || type === 'capital') {
      const params = [start, end, o];
      const capWhere = `cp.organization_id = $3 AND cp.status IN ('approved','in_progress') AND (cp.start_date BETWEEN $1::date AND $2::date OR cp.end_date BETWEEN $1::date AND $2::date)`;
      const { rows: caps } = await query(
        `SELECT cp.id, cp.name AS title, cp.start_date AS planned_start_date, cp.end_date AS planned_end_date, cp.budget, cp.status FROM capital_projects cp WHERE ${capWhere} ORDER BY cp.start_date LIMIT 100`, params);
      caps.forEach(cp => {
        if (cp.planned_start_date) events.push({ id: `cap-start-${cp.id}`, source_id: cp.id, source_type: 'capital', title: `▶ Start: ${cp.title}`, start: cp.planned_start_date, allDay: true, color: EVENT_COLORS.capital, meta: { status: cp.status, budget: cp.budget, subtype: 'start' }, url: `/capital?highlight=${cp.id}` });
        if (cp.planned_end_date) events.push({ id: `cap-end-${cp.id}`, source_id: cp.id, source_type: 'capital', title: `■ End: ${cp.title}`, start: cp.planned_end_date, allDay: true, color: '#B91C1C', meta: { status: cp.status, budget: cp.budget, subtype: 'end' }, url: `/capital?highlight=${cp.id}` });
      });
    }

    if (!type || type === 'event') {
      const params = [start, end, o];
      let evWhere = `ce.organization_id = $3 AND ce.start_date BETWEEN $1::date AND $2::date`;
      if (building) { params.push(building); evWhere += ` AND ce.building_id = $${params.length}`; }
      const { rows: evs } = await query(
        `SELECT ce.id, ce.title, ce.description, ce.start_date, ce.end_date, ce.all_day, ce.color, ce.location, u.name AS created_by_name, b.name AS building_name
         FROM calendar_events ce LEFT JOIN users u ON ce.created_by = u.id LEFT JOIN buildings b ON ce.building_id = b.id
         WHERE ${evWhere} ORDER BY ce.start_date LIMIT 200`, params);
      evs.forEach(ev => events.push({ id: `ev-${ev.id}`, source_id: ev.id, source_type: 'event', title: ev.title, start: ev.start_date, end: ev.end_date, allDay: ev.all_day, color: ev.color || EVENT_COLORS.event, meta: { description: ev.description, location: ev.location, building: ev.building_name, created_by: ev.created_by_name }, url: null }));
    }

    events.sort((a, b) => new Date(a.start) - new Date(b.start));
    res.json({ events, range: { start, end }, count: events.length, colors: EVENT_COLORS });
  } catch (err) { next(err); }
});

calendarRouter.post('/events', useCalendar, [
  body('title').trim().notEmpty().isLength({ max: 255 }),
  body('start_date').isISO8601(),
  body('end_date').optional({ nullable: true }).isISO8601(),
  body('all_day').optional().isBoolean(),
  body('description').optional({ nullable: true }).isLength({ max: 1000 }),
  body('location').optional({ nullable: true }).isLength({ max: 255 }),
  body('color').optional({ nullable: true }).matches(/^#[0-9A-Fa-f]{6}$/),
  body('building_id').optional({ nullable: true }).isUUID(),
], auditMiddleware('create', 'calendar'), async (req, res, next) => {
  try {
    if (!handleValidation(req, res)) return;
    const { title, start_date, end_date, all_day=true, description, location, color, building_id } = req.body;
    const { rows: [ev] } = await query(
      `INSERT INTO calendar_events (title,description,start_date,end_date,all_day,color,location,building_id,created_by,organization_id)
       VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10) RETURNING *`,
      [title, description||null, start_date, end_date||null, all_day, color||null, location||null, building_id||null, req.user.id, req.orgId]
    );
    res.status(201).json({ id: `ev-${ev.id}`, source_id: ev.id, source_type: 'event', title: ev.title, start: ev.start_date, end: ev.end_date, allDay: ev.all_day, color: ev.color || EVENT_COLORS.event, meta: { description: ev.description, location: ev.location } });
  } catch (err) { next(err); }
});

calendarRouter.patch('/events/:id', useCalendar, [
  body('title').optional().trim().notEmpty().isLength({ max: 255 }),
  body('start_date').optional().isISO8601(),
  body('end_date').optional({ nullable: true }).isISO8601(),
  body('all_day').optional().isBoolean(),
  body('description').optional({ nullable: true }).isLength({ max: 1000 }),
  body('location').optional({ nullable: true }).isLength({ max: 255 }),
  body('color').optional({ nullable: true }).matches(/^#[0-9A-Fa-f]{6}$/),
  body('building_id').optional({ nullable: true }).isUUID(),
], auditMiddleware('update', 'calendar'), async (req, res, next) => {
  try {
    if (!handleValidation(req, res)) return;
    const allowed = ['title','description','start_date','end_date','all_day','color','location','building_id'];
    const fields = Object.keys(req.body).filter(k => allowed.includes(k));
    if (!fields.length) return res.status(400).json({ error: 'No valid fields to update' });
    const sets = fields.map((f, i) => `${f} = $${i + 3}`).join(', ');
    const { rows: [ev] } = await query(
      `UPDATE calendar_events SET ${sets}, updated_at=NOW() WHERE id=$1 AND organization_id=$2 RETURNING *`,
      [req.params.id, req.orgId, ...fields.map(f => req.body[f])]
    );
    if (!ev) return res.status(404).json({ error: 'Event not found' });
    res.json(ev);
  } catch (err) { next(err); }
});

calendarRouter.delete('/events/:id', useCalendar, auditMiddleware('delete', 'calendar'), async (req, res, next) => {
  try {
    const { rows: [ev] } = await query('DELETE FROM calendar_events WHERE id=$1 AND organization_id=$2 RETURNING id', [req.params.id, req.orgId]);
    if (!ev) return res.status(404).json({ error: 'Event not found' });
    res.json({ message: 'Event deleted', id: ev.id });
  } catch (err) { next(err); }
});

calendarRouter.get('/summary', useCalendar, async (req, res, next) => {
  try {
    const today = new Date().toISOString().split('T')[0];
    const next7  = new Date(Date.now() + 7  * 86400000).toISOString().split('T')[0];
    const next30 = new Date(Date.now() + 30 * 86400000).toISOString().split('T')[0];
    const o = req.orgId;
    const [woDue, pmDue, compDue, leaseExp] = await Promise.all([
      query(`SELECT COUNT(*) FROM work_orders WHERE organization_id=$1 AND status NOT IN ('completed','cancelled') AND scheduled_date BETWEEN $2 AND $3`, [o, today, next7]),
      query(`SELECT COUNT(*) FROM pm_schedules WHERE organization_id=$1 AND status='active' AND next_due BETWEEN $2 AND $3`, [o, today, next30]),
      query(`SELECT COUNT(*) FROM compliance_checklists WHERE organization_id=$1 AND status IN ('pending','in_progress') AND next_inspection BETWEEN $2 AND $3`, [o, today, next30]),
      query(`SELECT COUNT(*) FROM leases WHERE organization_id=$1 AND status='active' AND end_date BETWEEN $2 AND $3`, [o, today, next30]),
    ]);
    res.json({ wo_due_7d: parseInt(woDue.rows[0].count), pm_due_30d: parseInt(pmDue.rows[0].count), compliance_30d: parseInt(compDue.rows[0].count), lease_exp_30d: parseInt(leaseExp.rows[0].count) });
  } catch (err) { next(err); }
});

module.exports = calendarRouter;
