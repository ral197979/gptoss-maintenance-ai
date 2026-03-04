/**
 * Unit tests: safePaginate helper
 *
 * safePaginate is defined inline in each route file.
 * We test the canonical implementation here to guard regression.
 */

// Canonical implementation (must stay in sync with route files)
const MAX_PAGE_LIMIT = 100;
const safePaginate = (rawPage, rawLimit, defaultLimit = 25) => {
  const page  = Math.max(1, parseInt(rawPage)  || 1);
  const parsed = parseInt(rawLimit); const limit = Math.min(MAX_PAGE_LIMIT, (isNaN(parsed) || parsed <= 0) ? defaultLimit : Math.max(1, parsed));
  return { page, limit, offset: (page - 1) * limit };
};

describe('safePaginate()', () => {
  // ── Limit capping ──────────────────────────────────────────
  describe('limit capping', () => {
    test('caps limit at MAX_PAGE_LIMIT (100)', () => {
      expect(safePaginate(1, 999).limit).toBe(100);
      expect(safePaginate(1, 100000).limit).toBe(100);
      expect(safePaginate(1, '999999').limit).toBe(100);
    });

    test('accepts limit at exactly MAX_PAGE_LIMIT', () => {
      expect(safePaginate(1, 100).limit).toBe(100);
    });

    test('uses provided limit when within bounds', () => {
      expect(safePaginate(1, 25).limit).toBe(25);
      expect(safePaginate(1, 50).limit).toBe(50);
    });

    test('uses default limit when limit is 0', () => {
      expect(safePaginate(1, 0).limit).toBe(25);
    });

    test('uses default limit when limit is negative', () => {
      expect(safePaginate(1, -10).limit).toBe(25);
    });

    test('uses default limit when limit is NaN string', () => {
      expect(safePaginate(1, 'abc').limit).toBe(25);
    });

    test('uses default limit when limit is undefined', () => {
      expect(safePaginate(1, undefined).limit).toBe(25);
    });

    test('enforces minimum of 1', () => {
      // Can't get 0 rows — minimum is 1
      expect(safePaginate(1, 0).limit).toBeGreaterThanOrEqual(1);
    });

    test('custom defaultLimit is used when limit not provided', () => {
      expect(safePaginate(1, undefined, 50).limit).toBe(50);
    });
  });

  // ── Page clamping ──────────────────────────────────────────
  describe('page clamping', () => {
    test('page defaults to 1 when not provided', () => {
      expect(safePaginate(undefined, 25).page).toBe(1);
    });

    test('page minimum is 1', () => {
      expect(safePaginate(0, 25).page).toBe(1);
      expect(safePaginate(-5, 25).page).toBe(1);
      expect(safePaginate('abc', 25).page).toBe(1);
    });

    test('page is correctly parsed from string', () => {
      expect(safePaginate('3', 25).page).toBe(3);
    });

    test('large page numbers are accepted', () => {
      expect(safePaginate(1000, 25).page).toBe(1000);
    });
  });

  // ── Offset calculation ─────────────────────────────────────
  describe('offset calculation', () => {
    test('offset is 0 for page 1', () => {
      expect(safePaginate(1, 25).offset).toBe(0);
    });

    test('offset is correct for page 2', () => {
      expect(safePaginate(2, 25).offset).toBe(25);
    });

    test('offset is correct for page 3 with limit 10', () => {
      expect(safePaginate(3, 10).offset).toBe(20);
    });

    test('offset = (page-1) * limit invariant holds', () => {
      for (const [p, l] of [[1,25],[2,25],[5,50],[10,100],[3,10]]) {
        const { page, limit, offset } = safePaginate(p, l);
        expect(offset).toBe((page - 1) * limit);
      }
    });
  });

  // ── Security: SQL injection via limit ──────────────────────
  describe('security: prevents query amplification', () => {
    test('attacker cannot request >100 rows', () => {
      const { limit } = safePaginate(1, '999999');
      expect(limit).toBeLessThanOrEqual(100);
    });

    test('attacker cannot use negative limit to bypass', () => {
      const { limit } = safePaginate(1, '-1');
      expect(limit).toBeGreaterThan(0);
    });

    test('float limit is parsed correctly', () => {
      const { limit } = safePaginate(1, '24.9');
      expect(limit).toBe(24); // parseInt floors
    });
  });
});
