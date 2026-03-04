/**
 * Frontend component logic tests
 * (Component rendering tests require a full DOM setup — kept as pure logic here)
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';

// ── CSV import validation (mirrors backend logic) ──────────────
describe('CSV import row validation', () => {
  const VALID_STATUSES  = ['operational', 'maintenance', 'out-of-service'];
  const VALID_CONDS     = ['excellent', 'good', 'fair', 'poor'];

  const validateAssetRow = (row) => {
    const errors = [];
    if (!row.asset_tag?.trim()) errors.push('asset_tag required');
    if (!row.name?.trim())      errors.push('name required');
    if (!row.category?.trim())  errors.push('category required');
    if (row.status    && !VALID_STATUSES.includes(row.status))  errors.push(`invalid status: ${row.status}`);
    if (row.condition && !VALID_CONDS.includes(row.condition))  errors.push(`invalid condition: ${row.condition}`);
    const cost   = row.purchase_cost ? parseFloat(row.purchase_cost) : null;
    const health = row.health_score  ? parseInt(row.health_score)    : null;
    if (cost   !== null && isNaN(cost))                         errors.push('purchase_cost must be numeric');
    if (health !== null && (isNaN(health)||health<0||health>100)) errors.push('health_score must be 0-100');
    return errors;
  };

  it('accepts valid minimal row', () => {
    expect(validateAssetRow({ asset_tag:'HVAC-001', name:'AHU', category:'HVAC' })).toHaveLength(0);
  });
  it('rejects missing asset_tag', () => {
    expect(validateAssetRow({ name:'AHU', category:'HVAC' })).toContain('asset_tag required');
  });
  it('rejects missing name', () => {
    expect(validateAssetRow({ asset_tag:'A', category:'HVAC' })).toContain('name required');
  });
  it('rejects missing category', () => {
    expect(validateAssetRow({ asset_tag:'A', name:'B' })).toContain('category required');
  });
  it('rejects invalid status', () => {
    expect(validateAssetRow({ asset_tag:'A', name:'B', category:'C', status:'broken' }))
      .toContain('invalid status: broken');
  });
  it('accepts valid status', () => {
    expect(validateAssetRow({ asset_tag:'A', name:'B', category:'C', status:'operational' }))
      .toHaveLength(0);
  });
  it('rejects non-numeric cost', () => {
    expect(validateAssetRow({ asset_tag:'A', name:'B', category:'C', purchase_cost:'abc' }))
      .toContain('purchase_cost must be numeric');
  });
  it('rejects out-of-range health score', () => {
    expect(validateAssetRow({ asset_tag:'A', name:'B', category:'C', health_score:'150' }))
      .toContain('health_score must be 0-100');
  });
  it('accepts row with all valid optional fields', () => {
    expect(validateAssetRow({
      asset_tag:'HVAC-001', name:'AHU Unit', category:'HVAC',
      status:'operational', condition:'good', purchase_cost:'75000', health_score:'85'
    })).toHaveLength(0);
  });
});

// ── Work order CSV validation ───────────────────────────────────
describe('Work order CSV validation', () => {
  const VALID_TYPES     = ['preventive','corrective','inspection','emergency','project'];
  const VALID_PRIORITIES= ['low','medium','high','emergency'];
  const VALID_STATUSES  = ['open','assigned','in-progress','on-hold','completed'];

  const validateWORow = (row) => {
    const errors = [];
    if (!row.title?.trim()) errors.push('title required');
    if (row.type     && !VALID_TYPES.includes(row.type))         errors.push(`invalid type: ${row.type}`);
    if (row.priority && !VALID_PRIORITIES.includes(row.priority)) errors.push(`invalid priority: ${row.priority}`);
    if (row.status   && !VALID_STATUSES.includes(row.status))    errors.push(`invalid status: ${row.status}`);
    const est = row.estimated_hours ? parseFloat(row.estimated_hours) : null;
    if (est !== null && isNaN(est)) errors.push('estimated_hours must be numeric');
    return errors;
  };

  it('accepts valid minimal row', () => {
    expect(validateWORow({ title: 'Replace filter' })).toHaveLength(0);
  });
  it('rejects missing title', () => {
    expect(validateWORow({})).toContain('title required');
  });
  it('rejects invalid type', () => {
    expect(validateWORow({ title: 'Fix it', type: 'random' })).toContain('invalid type: random');
  });
  it('rejects invalid priority', () => {
    expect(validateWORow({ title: 'Fix it', priority: 'critical' })).toContain('invalid priority: critical');
  });
  it('accepts emergency priority', () => {
    expect(validateWORow({ title: 'Fix it', priority: 'emergency' })).toHaveLength(0);
  });
  it('rejects non-numeric hours', () => {
    expect(validateWORow({ title: 'Fix it', estimated_hours: 'two' })).toContain('estimated_hours must be numeric');
  });
});

// ── Dashboard widget customization ────────────────────────────
describe('Dashboard widget visibility', () => {
  const DEFAULTS = [
    { id: 'kpis', label: 'KPI Cards', visible: true },
    { id: 'chart', label: 'Chart', visible: true },
    { id: 'quickact', label: 'Quick Actions', visible: true },
  ];

  const toggleWidget = (ws, id) => ws.map(w => w.id === id ? { ...w, visible: !w.visible } : w);
  const isVisible    = (ws, id) => ws.find(w => w.id === id)?.visible !== false;
  const saveWidgets  = (ws) => JSON.stringify(ws);
  const loadWidgets  = (json, defaults) => {
    try {
      const saved = JSON.parse(json || 'null');
      if (!saved) return defaults;
      return defaults.map(w => ({ ...w, visible: saved.find(s => s.id === w.id)?.visible ?? w.visible }));
    } catch { return defaults; }
  };

  it('all widgets visible by default', () => {
    DEFAULTS.forEach(w => expect(isVisible(DEFAULTS, w.id)).toBe(true));
  });

  it('toggle hides a widget', () => {
    const after = toggleWidget(DEFAULTS, 'chart');
    expect(isVisible(after, 'chart')).toBe(false);
    expect(isVisible(after, 'kpis')).toBe(true);
  });

  it('toggle twice restores visibility', () => {
    let ws = toggleWidget(DEFAULTS, 'kpis');
    ws = toggleWidget(ws, 'kpis');
    expect(isVisible(ws, 'kpis')).toBe(true);
  });

  it('serialises and deserialises state correctly', () => {
    const modified = toggleWidget(DEFAULTS, 'quickact');
    const json     = saveWidgets(modified);
    const restored = loadWidgets(json, DEFAULTS);
    expect(isVisible(restored, 'quickact')).toBe(false);
    expect(isVisible(restored, 'kpis')).toBe(true);
  });

  it('merges new defaults not in saved state', () => {
    const oldSave = [{ id: 'kpis', visible: false }];
    const newDefaults = [...DEFAULTS, { id: 'newwidget', label: 'New', visible: true }];
    const restored = loadWidgets(JSON.stringify(oldSave), newDefaults);
    expect(isVisible(restored, 'newwidget')).toBe(true); // new widget inherits default
    expect(isVisible(restored, 'kpis')).toBe(false);     // saved state honoured
  });

  it('returns defaults for invalid JSON', () => {
    const result = loadWidgets('}{invalid', DEFAULTS);
    expect(result).toEqual(DEFAULTS);
  });
});

// ── Global search result processing ───────────────────────────
describe('Global search result normalisation', () => {
  const flattenResults = (data) => {
    if (!data?.results) return [];
    return Object.entries(data.results).flatMap(([type, items]) =>
      items.map(item => ({
        ...item, type,
        label: item.title,
        sub: [item.subtitle, item.meta].filter(Boolean).join(' · ')
      }))
    );
  };

  it('flattens multi-module results', () => {
    const data = { results: {
      assets:     [{ id:'a1', title:'AHU',      subtitle:'HVAC-001', meta:'HVAC' }],
      workorders: [{ id:'w1', title:'Fix pump', subtitle:'WO-00001', meta:'open' }],
    }};
    const flat = flattenResults(data);
    expect(flat).toHaveLength(2);
    expect(flat[0].type).toBe('assets');
    expect(flat[0].label).toBe('AHU');
    expect(flat[0].sub).toBe('HVAC-001 · HVAC');
    expect(flat[1].type).toBe('workorders');
  });

  it('handles empty results', () => {
    expect(flattenResults({ results: {} })).toHaveLength(0);
    expect(flattenResults(null)).toHaveLength(0);
  });

  it('omits null subtitle from sub string', () => {
    const data = { results: { assets: [{ id:'a1', title:'T', subtitle: null, meta: 'HVAC' }] } };
    const flat = flattenResults(data);
    expect(flat[0].sub).toBe('HVAC');
  });

  it('preserves all original fields', () => {
    const data = { results: { assets: [{ id:'a1', title:'T', subtitle:'S', status:'operational', health_score:85 }] } };
    const flat = flattenResults(data);
    expect(flat[0].status).toBe('operational');
    expect(flat[0].health_score).toBe(85);
  });
});

// ── Bulk operation result summarisation ────────────────────────
describe('Bulk operation result summarisation', () => {
  const summarise = (results) => {
    const ok  = results.filter(r => r.status === 'fulfilled').length;
    const bad = results.filter(r => r.status === 'rejected').length;
    return { ok, bad, type: bad === 0 ? 'success' : 'warning',
      message: bad === 0 ? `${ok} updated` : `${ok} updated, ${bad} failed` };
  };

  it('all success', () => {
    const r = summarise([{ status:'fulfilled' },{ status:'fulfilled' }]);
    expect(r.type).toBe('success'); expect(r.ok).toBe(2); expect(r.bad).toBe(0);
  });
  it('partial failure', () => {
    const r = summarise([{ status:'fulfilled' },{ status:'rejected' }]);
    expect(r.type).toBe('warning'); expect(r.ok).toBe(1); expect(r.bad).toBe(1);
  });
  it('all failures', () => {
    const r = summarise([{ status:'rejected' },{ status:'rejected' }]);
    expect(r.bad).toBe(2); expect(r.type).toBe('warning');
  });
  it('empty set', () => {
    const r = summarise([]);
    expect(r.ok).toBe(0); expect(r.bad).toBe(0); expect(r.type).toBe('success');
  });
});

// ── Password validation ────────────────────────────────────────
describe('Password strength validation', () => {
  const validate = (pw) => {
    const errors = [];
    if (pw.length < 8) errors.push('At least 8 characters');
    if (!/[A-Z]/.test(pw)) errors.push('At least one uppercase letter');
    if (!/[0-9]/.test(pw)) errors.push('At least one number');
    return errors;
  };

  it('accepts strong password',  () => expect(validate('Password1')).toHaveLength(0));
  it('rejects short',            () => expect(validate('P1')).toContain('At least 8 characters'));
  it('rejects no uppercase',     () => expect(validate('password1')).toContain('At least one uppercase letter'));
  it('rejects no number',        () => expect(validate('Password!')).toContain('At least one number'));
  it('returns multiple errors',  () => expect(validate('pw')).toHaveLength(3));
});

// ── Date formatting utilities ──────────────────────────────────
describe('Date formatting', () => {
  const fmtDate = (d) => d
    ? new Date(d).toLocaleDateString('en-US', { year:'numeric', month:'short', day:'numeric' })
    : '—';
  const fmtCurrency = (n) => n == null ? '—' :
    '$' + Number(n).toLocaleString('en-US', { minimumFractionDigits:2 });

  it('formats valid ISO date',    () => { expect(fmtDate('2026-01-15')).toMatch(/2026/); });
  it('returns dash for null',     () => { expect(fmtDate(null)).toBe('—'); });
  it('returns dash for undefined',() => { expect(fmtDate(undefined)).toBe('—'); });
  it('formats currency',          () => { expect(fmtCurrency(1234.5)).toBe('$1,234.50'); });
  it('formats zero currency',     () => { expect(fmtCurrency(0)).toBe('$0.00'); });
  it('returns dash for null cur', () => { expect(fmtCurrency(null)).toBe('—'); });
});

// ── MFA token recognition ─────────────────────────────────────
describe('MFA token formats', () => {
  const isTOTP   = (t) => /^\d{6}$/.test(String(t).replace(/\s/g,''));
  const isBackup = (t) => /^[A-F0-9]{4}-[A-F0-9]{4}$/i.test(String(t).trim());

  it('recognises 6-digit TOTP',       () => { expect(isTOTP('123456')).toBe(true); });
  it('allows spaces in TOTP',         () => { expect(isTOTP('123 456')).toBe(true); });
  it('rejects 5-digit code',          () => { expect(isTOTP('12345')).toBe(false); });
  it('rejects alpha TOTP',            () => { expect(isTOTP('ABCDEF')).toBe(false); });
  it('recognises backup code',        () => { expect(isBackup('A1B2-C3D4')).toBe(true); });
  it('backup codes are case-insensitive', () => { expect(isBackup('a1b2-c3d4')).toBe(true); });
  it('rejects backup without dash',   () => { expect(isBackup('A1B2C3D4')).toBe(false); });
});
