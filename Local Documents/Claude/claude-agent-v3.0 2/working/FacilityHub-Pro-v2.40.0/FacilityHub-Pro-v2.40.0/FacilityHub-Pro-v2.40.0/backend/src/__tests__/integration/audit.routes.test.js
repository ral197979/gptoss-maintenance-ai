/**
 * Integration tests: /api/audit route
 *
 * Critical: verifies that viewer and technician are denied access
 * and that operations_manager and above are granted access.
 */
jest.mock('../../config/db', () => ({
  query: jest.fn(),
  pool:  { query: jest.fn().mockResolvedValue({ rows: [{ '?column?': 1 }] }), end: jest.fn() },
}));
jest.mock('../../config/logger', () => ({
  info: jest.fn(), warn: jest.fn(), error: jest.fn(),
}));

const request = require('supertest');
const { query } = require('../../config/db');
const { makeUser, makeAccessToken } = require('../fixtures/helpers');

let app;
beforeAll(() => { app = require('../../server'); });
beforeEach(() => jest.resetAllMocks());

const authedReq = (role) => {
  const user  = makeUser(role);
  const token = makeAccessToken(user);
  query.mockResolvedValueOnce({ rows: [user] }); // authenticate hydration
  return { header: { Authorization: `Bearer ${token}` } };
};

const mockAuditRows = () => [
  {
    id: 'log-1', user_name: 'Alice', user_role: 'admin',
    action: 'create', module: 'assets', entity_id: 'asset-1',
    ip_address: '127.0.0.1', created_at: new Date().toISOString(),
  },
];

// ══════════════════════════════════════════════════════════════
// RBAC enforcement
// ══════════════════════════════════════════════════════════════
describe('GET /api/audit — RBAC', () => {
  test('viewer is denied (403)', async () => {
    const { header } = authedReq('viewer');
    const res = await request(app).get('/api/audit').set(header);
    expect(res.status).toBe(403);
    expect(res.body.error).toBe('Insufficient privileges');
  });

  test('technician is denied (403)', async () => {
    const { header } = authedReq('technician');
    const res = await request(app).get('/api/audit').set(header);
    expect(res.status).toBe(403);
  });

  test('operations_manager is allowed (200)', async () => {
    const { header } = authedReq('operations_manager');
    query
      .mockResolvedValueOnce({ rows: mockAuditRows() })
      .mockResolvedValueOnce({ rows: [] }); // count or unused mock
    const res = await request(app).get('/api/audit').set(header);
    expect(res.status).toBe(200);
    expect(res.body.data).toHaveLength(1);
  });

  test('facility_manager is allowed (200)', async () => {
    const { header } = authedReq('facility_manager');
    query.mockResolvedValueOnce({ rows: mockAuditRows() });
    const res = await request(app).get('/api/audit').set(header);
    expect(res.status).toBe(200);
  });

  test('admin is allowed (200)', async () => {
    const { header } = authedReq('admin');
    query.mockResolvedValueOnce({ rows: mockAuditRows() });
    const res = await request(app).get('/api/audit').set(header);
    expect(res.status).toBe(200);
  });

  test('unauthenticated request is rejected (401)', async () => {
    const res = await request(app).get('/api/audit');
    expect(res.status).toBe(401);
  });
});

// ══════════════════════════════════════════════════════════════
// Pagination
// ══════════════════════════════════════════════════════════════
describe('GET /api/audit — pagination', () => {
  test('defaults to page=1 limit=50', async () => {
    const { header } = authedReq('admin');
    query.mockResolvedValueOnce({ rows: [] });
    const res = await request(app).get('/api/audit').set(header);
    expect(res.status).toBe(200);
    expect(res.body.page).toBe(1);
    expect(res.body.limit).toBe(50);
  });

  test('caps limit at 100', async () => {
    const { header } = authedReq('admin');
    query.mockResolvedValueOnce({ rows: [] });
    const res = await request(app).get('/api/audit?limit=9999').set(header);
    expect(res.status).toBe(200);
    expect(res.body.limit).toBeLessThanOrEqual(100);
  });
});

// ══════════════════════════════════════════════════════════════
// Filtering
// ══════════════════════════════════════════════════════════════
describe('GET /api/audit — filtering', () => {
  test('filters by module', async () => {
    const { header } = authedReq('admin');
    query.mockResolvedValueOnce({ rows: mockAuditRows() });
    const res = await request(app)
      .get('/api/audit?module=assets')
      .set(header);
    expect(res.status).toBe(200);
  });

  test('filters by action', async () => {
    const { header } = authedReq('admin');
    query.mockResolvedValueOnce({ rows: mockAuditRows() });
    const res = await request(app)
      .get('/api/audit?action=create')
      .set(header);
    expect(res.status).toBe(200);
  });
});
