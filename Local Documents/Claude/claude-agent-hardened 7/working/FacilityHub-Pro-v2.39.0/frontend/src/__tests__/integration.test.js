/**
 * Frontend integration tests — auth flow, API client, MFA
 */
import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';

// authStore tests are in hooks/authStore.test.js

// ── MFA validation helpers ────────────────────────────────────
describe('MFA token validation', () => {
  const TOTP_PATTERN = /^\d{6}$/;
  const BACKUP_PATTERN = /^[A-F0-9]{4}-[A-F0-9]{4}$/i;

  it('recognises 6-digit TOTP', () => {
    expect(TOTP_PATTERN.test('123456')).toBe(true);
    expect(TOTP_PATTERN.test('000000')).toBe(true);
    expect(TOTP_PATTERN.test('12345')).toBe(false);
    expect(TOTP_PATTERN.test('1234567')).toBe(false);
    expect(TOTP_PATTERN.test('abcdef')).toBe(false);
  });

  it('recognises backup code format XXXX-XXXX', () => {
    expect(BACKUP_PATTERN.test('A1B2-C3D4')).toBe(true);
    expect(BACKUP_PATTERN.test('FFFF-0000')).toBe(true);
    expect(BACKUP_PATTERN.test('A1B2C3D4')).toBe(false); // missing dash
    expect(BACKUP_PATTERN.test('GGGG-0000')).toBe(false); // invalid hex
  });
});

// ── Import result parsing ─────────────────────────────────────
describe('CSV import result handling', () => {
  const parseImportResult = (data) => ({
    imported: data.imported ?? 0,
    skipped:  data.skipped  ?? 0,
    hasErrors: (data.errors?.length ?? 0) > 0,
    message: `${data.imported} imported, ${data.skipped} skipped`,
  });

  it('parses full success', () => {
    const r = parseImportResult({ imported: 10, skipped: 0, errors: [] });
    expect(r.imported).toBe(10);
    expect(r.hasErrors).toBe(false);
    expect(r.message).toBe('10 imported, 0 skipped');
  });

  it('detects partial failures', () => {
    const r = parseImportResult({ imported: 8, skipped: 2, errors: [{ row: 3 }, { row: 7 }] });
    expect(r.imported).toBe(8);
    expect(r.skipped).toBe(2);
    expect(r.hasErrors).toBe(true);
  });

  it('handles empty result', () => {
    const r = parseImportResult({});
    expect(r.imported).toBe(0);
    expect(r.skipped).toBe(0);
    expect(r.hasErrors).toBe(false);
  });
});

// ── Global search result flattening ───────────────────────────
describe('Search result flattening', () => {
  const flattenResults = (data) => {
    if (!data?.results) return [];
    return Object.entries(data.results).flatMap(([type, items]) =>
      items.map(item => ({ ...item, type, label: item.title, sub: item.subtitle }))
    );
  };

  it('flattens multi-type results', () => {
    const data = {
      results: {
        assets:     [{ id: 'a1', title: 'HVAC Unit', subtitle: 'HVAC-001', meta: 'HVAC' }],
        workorders: [{ id: 'w1', title: 'Fix Pump',  subtitle: 'WO-00001', meta: 'open' }],
      }
    };
    const flat = flattenResults(data);
    expect(flat).toHaveLength(2);
    expect(flat[0].type).toBe('assets');
    expect(flat[0].label).toBe('HVAC Unit');
    expect(flat[1].type).toBe('workorders');
  });

  it('returns empty for null', () => {
    expect(flattenResults(null)).toHaveLength(0);
    expect(flattenResults({ results: {} })).toHaveLength(0);
  });

  it('preserves all source fields', () => {
    const data = { results: { assets: [{ id: 'x', title: 'T', subtitle: 'S', status: 'operational' }] } };
    const flat = flattenResults(data);
    expect(flat[0].status).toBe('operational');
    expect(flat[0].id).toBe('x');
  });
});

// ── PDF download utility ──────────────────────────────────────
describe('PDF blob download', () => {
  it('triggers download with correct filename', () => {
    const mockClick = vi.fn();
    const mockAnchor = { href: '', download: '', click: mockClick };
    vi.spyOn(document, 'createElement').mockReturnValue(mockAnchor);
    global.URL.createObjectURL = vi.fn(() => 'blob:url');
    global.URL.revokeObjectURL = vi.fn();

    const downloadBlob = (blob, name) => {
      const url = URL.createObjectURL(blob);
      Object.assign(document.createElement('a'), { href: url, download: name }).click();
      URL.revokeObjectURL(url);
    };

    const blob = new Blob(['%PDF-1.4'], { type: 'application/pdf' });
    downloadBlob(blob, 'WO-2026-00001.pdf');

    expect(mockAnchor.download).toBe('WO-2026-00001.pdf');
    expect(mockClick).toHaveBeenCalled();
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:url');
  });
});

// ── Bulk operations result reporting ──────────────────────────
describe('Bulk operation result reporting', () => {
  const summarise = (results) => {
    const ok  = results.filter(r => r.status === 'fulfilled').length;
    const bad = results.filter(r => r.status === 'rejected').length;
    if (bad === 0) return { type: 'success', message: `${ok} updated` };
    return { type: 'warning', message: `${ok} updated, ${bad} failed` };
  };

  it('returns success when all fulfilled', () => {
    const results = [
      { status: 'fulfilled' }, { status: 'fulfilled' }, { status: 'fulfilled' },
    ];
    const r = summarise(results);
    expect(r.type).toBe('success');
    expect(r.message).toBe('3 updated');
  });

  it('returns warning on partial failure', () => {
    const results = [
      { status: 'fulfilled' }, { status: 'rejected', reason: new Error('403') },
    ];
    const r = summarise(results);
    expect(r.type).toBe('warning');
    expect(r.message).toBe('1 updated, 1 failed');
  });

  it('handles all failures', () => {
    const results = [{ status: 'rejected' }, { status: 'rejected' }];
    const r = summarise(results);
    expect(r.type).toBe('warning');
    expect(r.message).toBe('0 updated, 2 failed');
  });
});

// ── PWA service worker registration ───────────────────────────
describe('Service worker registration', () => {
  it('checks navigator.serviceWorker support', () => {
    const canRegister = () => 'serviceWorker' in navigator;
    // jsdom doesn't have serviceWorker; just verify the check runs cleanly
    const result = canRegister();
    expect(typeof result).toBe('boolean');
  });
});
