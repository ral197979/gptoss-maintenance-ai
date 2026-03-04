/**
 * PDF Report Routes  —  /api/reports
 *
 * GET /api/reports/workorder/:id     — single work order PDF
 * GET /api/reports/assets            — asset register PDF
 * GET /api/reports/maintenance       — maintenance summary PDF (work orders)
 * GET /api/reports/compliance        — compliance status PDF
 */
const router = require('express').Router();
const PDFDocument = require('pdfkit');
const { query } = require('../config/db');
const { authenticate, requirePermission } = require('../middleware/auth');
const { query: checkQuery, validationResult } = require('express-validator');

// ── Design tokens ─────────────────────────────────────────────
const BRAND   = '#1D4ED8'; // blue-700
const ACCENT  = '#0F172A'; // slate-900
const MUTED   = '#64748B'; // slate-500
const BORDER  = '#E2E8F0'; // slate-200
const SUCCESS = '#16A34A'; // green-600
const WARN    = '#D97706'; // amber-600
const DANGER  = '#DC2626'; // red-600

// ── Helpers ───────────────────────────────────────────────────
const fmt = (v) => (v == null ? '—' : String(v));
const fmtDate = (d) => d ? new Date(d).toLocaleDateString('en-US', { year:'numeric', month:'short', day:'numeric' }) : '—';
const fmtCurrency = (n) => n == null ? '—' : `$${Number(n).toLocaleString('en-US', { minimumFractionDigits:2 })}`;
const statusColor = (s) => {
  if (!s) return MUTED;
  s = s.toLowerCase();
  if (['completed','closed','operational','online'].includes(s)) return SUCCESS;
  if (['in-progress','assigned','maintenance'].includes(s)) return WARN;
  if (['out-of-service','overdue','offline'].includes(s)) return DANGER;
  return MUTED;
};

// ── PDF builder helpers ───────────────────────────────────────
const initDoc = (_title) => {
  const doc = new PDFDocument({ size: 'LETTER', margins: { top:60, bottom:60, left:60, right:60 } });
  return doc;
};

const drawHeader = (doc, title, subtitle) => {
  const W = doc.page.width - 120;
  // Logo bar
  doc.rect(60, 40, W, 40).fill(BRAND);
  doc.fillColor('white').fontSize(16).font('Helvetica-Bold').text('FacilityHub Pro', 75, 52);
  // Title
  doc.fillColor(ACCENT).fontSize(18).font('Helvetica-Bold').text(title, 60, 100);
  if (subtitle) doc.fillColor(MUTED).fontSize(10).font('Helvetica').text(subtitle, 60, 124);
  doc.fillColor(MUTED).fontSize(8).text(`Generated: ${new Date().toLocaleString()}`, 60, subtitle ? 140 : 124, { align: 'right', width: W });
  doc.moveTo(60, subtitle ? 158 : 142).lineTo(60 + W, subtitle ? 158 : 142).stroke(BORDER);
  doc.y = subtitle ? 170 : 155;
};

const drawSectionTitle = (doc, text) => {
  doc.moveDown(0.8);
  doc.fillColor(BRAND).fontSize(11).font('Helvetica-Bold').text(text.toUpperCase(), { characterSpacing: 0.5 });
  const y = doc.y;
  doc.moveTo(60, y + 2).lineTo(doc.page.width - 60, y + 2).stroke(BRAND);
  doc.moveDown(0.5);
  doc.fillColor(ACCENT).font('Helvetica').fontSize(10);
};

const drawKV = (doc, label, value, color) => {
  const x = doc.x;
  doc.fillColor(MUTED).fontSize(9).text(label + ':', x, doc.y, { continued: false, width: 160 });
  const y = doc.y - doc.currentLineHeight();
  doc.fillColor(color || ACCENT).fontSize(9).text(fmt(value), x + 165, y, { width: 300 });
  doc.moveDown(0.3);
};

const drawTableHeader = (doc, cols) => {
  const W = doc.page.width - 120;
  const rowH = 18;
  const y = doc.y;
  doc.rect(60, y, W, rowH).fill('#F1F5F9');
  let x = 65;
  doc.fillColor(ACCENT).fontSize(8).font('Helvetica-Bold');
  cols.forEach(col => {
    doc.text(col.label.toUpperCase(), x, y + 4, { width: col.width, characterSpacing: 0.3 });
    x += col.width;
  });
  doc.y = y + rowH + 2;
  doc.font('Helvetica');
};

const drawTableRow = (doc, cols, values, stripe, rowHeight = 18) => {
  const W = doc.page.width - 120;
  const y = doc.y;

  if (y + rowHeight > doc.page.height - 80) {
    doc.addPage();
    doc.y = 60;
  }

  if (stripe) doc.rect(60, doc.y, W, rowHeight).fill('#F8FAFC');
  let x = 65;
  doc.fillColor(ACCENT).fontSize(8).font('Helvetica');
  cols.forEach((col, i) => {
    const val = fmt(values[i]);
    const color = col.colorFn ? col.colorFn(values[i]) : ACCENT;
    doc.fillColor(color).text(val, x, doc.y + 3, { width: col.width - 4, lineBreak: false });
    x += col.width;
  });
  const cur = doc.y;
  doc.y = cur + rowHeight;
  doc.moveTo(60, doc.y).lineTo(doc.page.width - 60, doc.y).stroke(BORDER);
};

const drawFooter = (doc) => {
  const y = doc.page.height - 45;
  doc.moveTo(60, y).lineTo(doc.page.width - 60, y).stroke(BORDER);
  doc.fillColor(MUTED).fontSize(8).font('Helvetica')
    .text('FacilityHub Pro — Confidential', 60, y + 8)
    .text(`Page ${doc.bufferedPageRange().count}`, 60, y + 8, { align: 'right', width: doc.page.width - 120 });
};

const pipeAndClose = (doc, res, filename) => {
  res.setHeader('Content-Type', 'application/pdf');
  res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);
  doc.pipe(res);
  drawFooter(doc);
  doc.end();
};

// ── GET /api/reports/workorder/:id ────────────────────────────
router.get('/workorder/:id', authenticate, requirePermission('workorders'), async (req, res, next) => {
  try {
    const { rows } = await query(`
      SELECT w.*,
             a.asset_tag, a.name AS asset_name, a.category AS asset_category,
             b.name AS building_name, b.address AS building_address,
             u.name AS assigned_to_name, u.email AS assigned_to_email,
             c.name AS created_by_name,
             (SELECT json_agg(ci ORDER BY ci.sort_order) FROM wo_checklist_items ci WHERE ci.work_order_id = w.id) AS checklist
      FROM work_orders w
      LEFT JOIN assets a ON w.asset_id = a.id
      LEFT JOIN buildings b ON w.building_id = b.id
      LEFT JOIN users u ON w.assigned_to_id = u.id
      LEFT JOIN users c ON w.created_by_id = c.id
      WHERE w.id = $1 AND w.organization_id = $2
    `, [req.params.id, req.orgId]);

    if (!rows.length) return res.status(404).json({ error: 'Work order not found' });
    const wo = rows[0];

    const doc = initDoc();
    drawHeader(doc, `Work Order: ${wo.wo_number}`, wo.title);

    drawSectionTitle(doc, 'Summary');
    drawKV(doc, 'Work Order #', wo.wo_number);
    drawKV(doc, 'Title', wo.title);
    drawKV(doc, 'Type', wo.type?.replace(/-/g,' ').replace(/\b\w/g, c => c.toUpperCase()));
    drawKV(doc, 'Priority', wo.priority?.toUpperCase(), wo.priority === 'emergency' ? DANGER : wo.priority === 'high' ? WARN : ACCENT);
    drawKV(doc, 'Status', wo.status?.replace(/-/g,' ').replace(/\b\w/g, c => c.toUpperCase()), statusColor(wo.status));
    drawKV(doc, 'Created', fmtDate(wo.created_at));
    drawKV(doc, 'Due Date', fmtDate(wo.due_date));
    if (wo.completed_date) drawKV(doc, 'Completed', fmtDate(wo.completed_date));

    if (wo.asset_tag) {
      drawSectionTitle(doc, 'Asset');
      drawKV(doc, 'Asset Tag', wo.asset_tag);
      drawKV(doc, 'Asset Name', wo.asset_name);
      drawKV(doc, 'Category', wo.asset_category);
    }

    if (wo.building_name) {
      drawSectionTitle(doc, 'Location');
      drawKV(doc, 'Building', wo.building_name);
      if (wo.location) drawKV(doc, 'Location', wo.location);
      if (wo.building_address) drawKV(doc, 'Address', wo.building_address);
    }

    drawSectionTitle(doc, 'Assignment');
    drawKV(doc, 'Assigned To', wo.assigned_to_name || 'Unassigned');
    if (wo.assigned_to_email) drawKV(doc, 'Assignee Email', wo.assigned_to_email);
    drawKV(doc, 'Created By', wo.created_by_name);

    if (wo.description) {
      drawSectionTitle(doc, 'Description');
      doc.fillColor(ACCENT).fontSize(9).text(wo.description, { width: doc.page.width - 120 });
    }

    if (wo.estimated_hours || wo.actual_hours || wo.labor_cost || wo.parts_cost) {
      drawSectionTitle(doc, 'Labor & Costs');
      if (wo.estimated_hours) drawKV(doc, 'Estimated Hours', `${wo.estimated_hours} hrs`);
      if (wo.actual_hours)    drawKV(doc, 'Actual Hours', `${wo.actual_hours} hrs`);
      if (wo.labor_cost)      drawKV(doc, 'Labor Cost', fmtCurrency(wo.labor_cost));
      if (wo.parts_cost)      drawKV(doc, 'Parts Cost', fmtCurrency(wo.parts_cost));
      const total = (Number(wo.labor_cost)||0) + (Number(wo.parts_cost)||0);
      if (total) drawKV(doc, 'Total Cost', fmtCurrency(total));
    }

    if (wo.checklist?.length) {
      drawSectionTitle(doc, 'Checklist');
      wo.checklist.forEach(item => {
        const mark = item.done ? '☑' : '☐';
        doc.fillColor(item.done ? SUCCESS : ACCENT).fontSize(9)
          .text(`${mark}  ${item.item}`, { indent: 10 });
        doc.moveDown(0.3);
      });
    }

    if (wo.notes) {
      drawSectionTitle(doc, 'Notes');
      doc.fillColor(ACCENT).fontSize(9).text(wo.notes);
    }

    pipeAndClose(doc, res, `WO-${wo.wo_number}.pdf`);
  } catch (err) { next(err); }
});

// ── GET /api/reports/assets ───────────────────────────────────
router.get('/assets', authenticate, requirePermission('assets'),
  [checkQuery('status').optional().trim().isLength({ max: 50 }),
   checkQuery('building').optional().trim().isLength({ max: 200 }),
   checkQuery('category').optional().trim().isLength({ max: 100 })],
  async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const { status = '', building = '', category = '' } = req.query;
    const params = [req.orgId];
    let where = 'WHERE a.organization_id = $1';
    if (status)   { params.push(status);   where += ` AND a.status = $${params.length}`; }
    if (building) { params.push(building); where += ` AND b.name ILIKE $${params.length}`; }
    if (category) { params.push(category); where += ` AND a.category = $${params.length}`; }

    const { rows: assets } = await query(`
      SELECT a.asset_tag, a.name, a.category, b.name AS building_name,
             a.location, a.manufacturer, a.model, a.status, a.condition,
             a.health_score, a.criticality_score, a.purchase_cost,
             a.install_date, a.last_maintenance, a.next_maintenance
      FROM assets a
      LEFT JOIN buildings b ON a.building_id = b.id
      ${where}
      ORDER BY a.category, a.asset_tag
      LIMIT 500
    `, params);

    const doc = initDoc();
    drawHeader(doc, 'Asset Register', `${assets.length} assets${status ? ` · Status: ${status}` : ''}${category ? ` · Category: ${category}` : ''}`);

    // Summary stats
    const byStatus = {};
    assets.forEach(a => { byStatus[a.status] = (byStatus[a.status]||0) + 1; });
    drawSectionTitle(doc, 'Summary');
    Object.entries(byStatus).forEach(([s, n]) => {
      drawKV(doc, s.replace(/-/g,' ').replace(/\b\w/g, c => c.toUpperCase()), `${n} asset${n!==1?'s':''}`, statusColor(s));
    });
    const totalValue = assets.reduce((s, a) => s + (Number(a.purchase_cost)||0), 0);
    drawKV(doc, 'Total Asset Value', fmtCurrency(totalValue));
    const avgHealth = assets.length ? Math.round(assets.reduce((s,a) => s+(a.health_score||0),0)/assets.length) : 0;
    drawKV(doc, 'Avg Health Score', `${avgHealth}/100`);

    drawSectionTitle(doc, 'Asset Listing');
    const cols = [
      { label: 'Tag',        width: 75 },
      { label: 'Name',       width: 130 },
      { label: 'Category',   width: 80 },
      { label: 'Building',   width: 80 },
      { label: 'Status',     width: 75, colorFn: statusColor },
      { label: 'Health',     width: 50 },
    ];
    drawTableHeader(doc, cols);
    assets.forEach((a, i) => {
      drawTableRow(doc, cols, [
        a.asset_tag, a.name, a.category, a.building_name||'—',
        a.status?.replace(/-/g,' '), `${a.health_score||'—'}/100`,
      ], i % 2 === 1);
    });

    pipeAndClose(doc, res, `asset-register-${new Date().toISOString().slice(0,10)}.pdf`);
  } catch (err) { next(err); }
});

// ── GET /api/reports/maintenance ──────────────────────────────
router.get('/maintenance', authenticate, requirePermission('workorders'),
  [checkQuery('days').optional().isInt({ min: 1, max: 365 })],
  async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const { days = '30' } = req.query;
    const d = Math.min(Math.max(parseInt(days) || 30, 1), 365);
    const { rows: wos } = await query(`
      SELECT w.wo_number, w.title, w.type, w.priority, w.status,
             a.asset_tag, b.name AS building_name,
             u.name AS assigned_to_name,
             w.labor_cost, w.parts_cost,
             w.created_at, w.completed_date, w.due_date
      FROM work_orders w
      LEFT JOIN assets a ON w.asset_id = a.id
      LEFT JOIN buildings b ON w.building_id = b.id
      LEFT JOIN users u ON w.assigned_to_id = u.id
      WHERE w.created_at >= NOW() - ($1 * INTERVAL '1 day') AND w.organization_id = $2
      ORDER BY w.created_at DESC
      LIMIT 500
    `, [d, req.orgId]);

    const doc = initDoc();
    drawHeader(doc, 'Maintenance Summary', `Work orders from the last ${d} days — ${wos.length} total`);

    // KPIs
    const completed = wos.filter(w => w.status === 'completed').length;
    const open      = wos.filter(w => ['open','assigned'].includes(w.status)).length;
    const inProg    = wos.filter(w => w.status === 'in-progress').length;
    const labor     = wos.reduce((s,w) => s+(Number(w.labor_cost)||0),0);
    const parts     = wos.reduce((s,w) => s+(Number(w.parts_cost)||0),0);
    const overdue   = wos.filter(w => !['completed','closed'].includes(w.status) && w.due_date && new Date(w.due_date) < new Date()).length;

    drawSectionTitle(doc, 'Key Metrics');
    drawKV(doc, 'Total Work Orders', wos.length);
    drawKV(doc, 'Completed', completed, SUCCESS);
    drawKV(doc, 'In Progress', inProg, WARN);
    drawKV(doc, 'Open', open);
    drawKV(doc, 'Overdue', overdue, overdue > 0 ? DANGER : SUCCESS);
    drawKV(doc, 'Total Labor Cost', fmtCurrency(labor));
    drawKV(doc, 'Total Parts Cost', fmtCurrency(parts));
    drawKV(doc, 'Total Maintenance Cost', fmtCurrency(labor + parts));

    drawSectionTitle(doc, 'Work Order Listing');
    const cols = [
      { label: 'WO #',       width: 80 },
      { label: 'Title',      width: 165 },
      { label: 'Priority',   width: 55, colorFn: v => v==='emergency'?DANGER:v==='high'?WARN:ACCENT },
      { label: 'Status',     width: 65, colorFn: statusColor },
      { label: 'Due Date',   width: 65 },
      { label: 'Total Cost', width: 62 },
    ];
    drawTableHeader(doc, cols);
    wos.forEach((w, i) => {
      const total = (Number(w.labor_cost)||0) + (Number(w.parts_cost)||0);
      drawTableRow(doc, cols, [
        w.wo_number, w.title, w.priority, w.status?.replace(/-/g,' '),
        fmtDate(w.due_date), total ? fmtCurrency(total) : '—',
      ], i % 2 === 1);
    });

    pipeAndClose(doc, res, `maintenance-summary-${new Date().toISOString().slice(0,10)}.pdf`);
  } catch (err) { next(err); }
});

// ── GET /api/reports/compliance ───────────────────────────────
router.get('/compliance', authenticate, requirePermission('assets'), async (req, res, next) => {
  try {
    const { rows: items } = await query(`
      SELECT cc.name AS title, cc.next_inspection AS due_date, cc.status, b.name AS building_name,
             cc.created_at
      FROM compliance_checklists cc
      LEFT JOIN buildings b ON cc.building_id = b.id
      WHERE cc.organization_id = $1
      ORDER BY cc.status DESC, cc.next_inspection ASC
    `, [req.orgId]);

    const doc = initDoc();
    drawHeader(doc, 'Compliance Status Report', `As of ${fmtDate(new Date())}`);

    const byStatus = { overdue: 0, pending: 0, completed: 0 };
    items.forEach(i => { if (byStatus[i.status] !== undefined) byStatus[i.status]++; });

    drawSectionTitle(doc, 'Summary');
    drawKV(doc, 'Overdue', byStatus.overdue, byStatus.overdue > 0 ? DANGER : SUCCESS);
    drawKV(doc, 'Pending', byStatus.pending, WARN);
    drawKV(doc, 'Completed', byStatus.completed, SUCCESS);

    drawSectionTitle(doc, 'Compliance Items');
    const cols = [
      { label: 'Item',        width: 210 },
      { label: 'Building',    width: 100 },
      { label: 'Due Date',    width: 75 },
      { label: 'Status',      width: 75, colorFn: v => v==='overdue'?DANGER:v==='pending'?WARN:SUCCESS },
      { label: 'Assigned To', width: 90 },
    ];
    drawTableHeader(doc, cols);
    items.forEach((item, i) => {
      drawTableRow(doc, cols, [
        item.title, item.building_name||'—',
        fmtDate(item.due_date),
        item.status?.replace(/\b\w/g, c=>c.toUpperCase()),
        item.assigned_to_name||'Unassigned',
      ], i % 2 === 1);
    });

    pipeAndClose(doc, res, `compliance-report-${new Date().toISOString().slice(0,10)}.pdf`);
  } catch (err) { next(err); }
});

module.exports = router;
