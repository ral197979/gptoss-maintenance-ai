/**
 * Unit tests: backend/src/middleware/tenancy.js
 *
 * Validates cross-tenant isolation via the requireOrg middleware.
 * Verifies that:
 *   - Each user is scoped to their own organization_id
 *   - Org A users cannot receive Org B's orgId
 *   - Inactive / missing orgs are blocked
 *   - Trial expiry blocks mutations but allows reads
 */

jest.mock('../../config/db', () => ({
  query: jest.fn(),
  pool:  { query: jest.fn(), end: jest.fn() },
}));
jest.mock('../../config/logger', () => ({
  info: jest.fn(), warn: jest.fn(), error: jest.fn(), debug: jest.fn(),
}));

const { query } = require('../../config/db');
const { requireOrg } = require('../../middleware/tenancy');
const { mockQueryResult } = require('../fixtures/helpers');

// ── Helpers ────────────────────────────────────────────────────
const mockReq = (user = null, method = 'GET') => ({ user, path: '/test', method });
const mockRes = () => {
  const res = {};
  res.status = jest.fn().mockReturnValue(res);
  res.json   = jest.fn().mockReturnValue(res);
  return res;
};
const next = jest.fn();

const activeOrg = (id, name, overrides = {}) => ({
  id, name, is_active: true, plan: 'pro', seat_limit: 50,
  trial_ends_at: null,
  ...overrides,
});

beforeEach(() => jest.clearAllMocks());

// ══════════════════════════════════════════════════════════════
// requireOrg() — authentication gate
// ══════════════════════════════════════════════════════════════
describe('requireOrg() — authentication gate', () => {
  test('skips when req.user is not set (global middleware runs before auth)', async () => {
    const req = mockReq(null);
    const res = mockRes();
    await requireOrg(req, res, next);
    expect(next).toHaveBeenCalledTimes(1);
    expect(res.status).not.toHaveBeenCalled();
    expect(req.orgId).toBeUndefined();
  });

  test('rejects user with no organization_id', async () => {
    const req = mockReq({ id: 'user-1', role: 'admin' });
    const res = mockRes();
    await requireOrg(req, res, next);
    expect(res.status).toHaveBeenCalledWith(403);
    expect(res.json).toHaveBeenCalledWith(
      expect.objectContaining({ code: 'NO_ORGANIZATION' })
    );
    expect(next).not.toHaveBeenCalled();
  });
});

// ══════════════════════════════════════════════════════════════
// requireOrg() — cross-tenant isolation
// ══════════════════════════════════════════════════════════════
describe('requireOrg() — cross-tenant isolation', () => {
  test('attaches org-a ID for user belonging to org-a', async () => {
    const req = mockReq({ id: 'user-a', role: 'admin', organization_id: 'org-a' });
    const res = mockRes();
    query.mockResolvedValueOnce(mockQueryResult([activeOrg('org-a', 'Alpha Corp')]));
    await requireOrg(req, res, next);
    expect(next).toHaveBeenCalledTimes(1);
    expect(req.orgId).toBe('org-a');
    expect(req.org.name).toBe('Alpha Corp');
  });

  test('attaches org-b ID for user belonging to org-b', async () => {
    const req = mockReq({ id: 'user-b', role: 'technician', organization_id: 'org-b' });
    const res = mockRes();
    query.mockResolvedValueOnce(mockQueryResult([activeOrg('org-b', 'Beta Inc')]));
    await requireOrg(req, res, next);
    expect(next).toHaveBeenCalledTimes(1);
    expect(req.orgId).toBe('org-b');
    expect(req.org.name).toBe('Beta Inc');
  });

  test('org-a user cannot receive org-b orgId', async () => {
    // Simulate two sequential requests from different orgs
    const reqA = mockReq({ id: 'user-a', role: 'admin', organization_id: 'org-a' });
    const resA = mockRes();
    query.mockResolvedValueOnce(mockQueryResult([activeOrg('org-a', 'Alpha Corp')]));
    await requireOrg(reqA, resA, next);

    const reqB = mockReq({ id: 'user-b', role: 'admin', organization_id: 'org-b' });
    const resB = mockRes();
    query.mockResolvedValueOnce(mockQueryResult([activeOrg('org-b', 'Beta Inc')]));
    await requireOrg(reqB, resB, next);

    // Each request scoped to its own org
    expect(reqA.orgId).toBe('org-a');
    expect(reqB.orgId).toBe('org-b');
    expect(reqA.orgId).not.toBe(reqB.orgId);
  });

  test('organization lookup uses user organization_id as query parameter', async () => {
    const req = mockReq({ id: 'user-a', role: 'admin', organization_id: 'org-a' });
    const res = mockRes();
    query.mockResolvedValueOnce(mockQueryResult([activeOrg('org-a', 'Alpha Corp')]));
    await requireOrg(req, res, next);
    expect(query).toHaveBeenCalledWith(
      expect.stringContaining('FROM organizations WHERE id = $1'),
      ['org-a']
    );
  });
});

// ══════════════════════════════════════════════════════════════
// requireOrg() — org status checks
// ══════════════════════════════════════════════════════════════
describe('requireOrg() — org status checks', () => {
  test('blocks user whose organization is inactive', async () => {
    const req = mockReq({ id: 'user-1', role: 'admin', organization_id: 'org-dead' });
    const res = mockRes();
    query.mockResolvedValueOnce(mockQueryResult([
      activeOrg('org-dead', 'Dead Org', { is_active: false }),
    ]));
    await requireOrg(req, res, next);
    expect(res.status).toHaveBeenCalledWith(403);
    expect(res.json).toHaveBeenCalledWith(
      expect.objectContaining({ code: 'ORG_INACTIVE' })
    );
    expect(next).not.toHaveBeenCalled();
  });

  test('blocks user whose organization does not exist in DB', async () => {
    const req = mockReq({ id: 'user-1', role: 'admin', organization_id: 'org-gone' });
    const res = mockRes();
    query.mockResolvedValueOnce(mockQueryResult([]));
    await requireOrg(req, res, next);
    expect(res.status).toHaveBeenCalledWith(403);
    expect(res.json).toHaveBeenCalledWith(
      expect.objectContaining({ code: 'ORG_INACTIVE' })
    );
    expect(next).not.toHaveBeenCalled();
  });

  test('blocks mutations when trial is expired', async () => {
    const req = mockReq(
      { id: 'user-1', role: 'admin', organization_id: 'org-trial' },
      'POST'
    );
    const res = mockRes();
    query.mockResolvedValueOnce(mockQueryResult([
      activeOrg('org-trial', 'Trial Org', { trial_ends_at: '2020-01-01' }),
    ]));
    await requireOrg(req, res, next);
    expect(res.status).toHaveBeenCalledWith(402);
    expect(res.json).toHaveBeenCalledWith(
      expect.objectContaining({ code: 'TRIAL_EXPIRED' })
    );
    expect(next).not.toHaveBeenCalled();
  });

  test('allows reads when trial is expired', async () => {
    const req = mockReq(
      { id: 'user-1', role: 'admin', organization_id: 'org-trial' },
      'GET'
    );
    const res = mockRes();
    query.mockResolvedValueOnce(mockQueryResult([
      activeOrg('org-trial', 'Trial Org', { trial_ends_at: '2020-01-01' }),
    ]));
    await requireOrg(req, res, next);
    expect(next).toHaveBeenCalledTimes(1);
    expect(req.orgId).toBe('org-trial');
  });
});
