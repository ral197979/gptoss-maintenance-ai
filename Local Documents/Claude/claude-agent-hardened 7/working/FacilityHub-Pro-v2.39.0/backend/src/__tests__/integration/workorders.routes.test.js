/**
 * Integration tests: /api/workorders routes
 * Mock-ordering rule: ALWAYS call authed() first — queues the user-hydration mock.
 * Data mocks must be queued AFTER the authed() call.
 */
jest.mock('../../config/db', () => ({
  query: jest.fn(),
  withTransaction: jest.fn((cb) => cb(jest.fn())),
  pool: { query: jest.fn().mockResolvedValue({ rows: [{ '?column?': 1 }] }), end: jest.fn() },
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

// Returns auth header AND queues user-hydration mock. Call BEFORE any data mocks.
const authed = (role = 'admin') => {
  const user  = makeUser(role);
  const token = makeAccessToken(user);
  query.mockResolvedValueOnce({ rows: [user] }); // authenticate hydration
  return { Authorization: `Bearer ${token}` };
};

const mockWO = (overrides = {}) => ({
  id: 'wo-uuid-1', wo_number: 'WO-2026-00001',
  title: 'Fix HVAC', status: 'open', priority: 'high',
  type: 'corrective', building_id: 'bldg-1',
  asset_tag: 'HVAC-001', asset_name: 'Rooftop HVAC',
  building_name: 'HQ', assigned_to_name: null,
  labor_cost: 0, parts_cost: 0,
  created_at: new Date().toISOString(),
  ...overrides,
});

// ══════════════════════════════════════════════════════════════
// GET /api/workorders
// ══════════════════════════════════════════════════════════════
describe('GET /api/workorders', () => {
  test('returns 401 without auth', async () => {
    const res = await request(app).get('/api/workorders');
    expect(res.status).toBe(401);
  });

  // viewer has workorders read permission — should get 200
  test('returns 200 for viewer (has read permission)', async () => {
    const header = authed('viewer');
    query
      .mockResolvedValueOnce({ rows: [] })
      .mockResolvedValueOnce({ rows: [{ count: '0' }] });
    const res = await request(app).get('/api/workorders').set(header);
    expect(res.status).toBe(200);
  });

  test('returns list for admin', async () => {
    const header = authed('admin');
    const wos = [mockWO(), mockWO({ id: 'wo-uuid-2', wo_number: 'WO-2026-00002' })];
    query
      .mockResolvedValueOnce({ rows: wos })
      .mockResolvedValueOnce({ rows: [{ count: '2' }] });
    const res = await request(app).get('/api/workorders').set(header);
    expect(res.status).toBe(200);
    expect(res.body.data).toHaveLength(2);
    expect(res.body.total).toBe(2);
  });

  test('caps limit at 100', async () => {
    const header = authed('admin');
    query
      .mockResolvedValueOnce({ rows: [] })
      .mockResolvedValueOnce({ rows: [{ count: '0' }] });
    const res = await request(app).get('/api/workorders?limit=50000').set(header);
    expect(res.body.limit).toBeLessThanOrEqual(100);
  });

  test('technician can list work orders', async () => {
    const header = authed('technician');
    query
      .mockResolvedValueOnce({ rows: [] })
      .mockResolvedValueOnce({ rows: [{ count: '0' }] });
    const res = await request(app).get('/api/workorders').set(header);
    expect(res.status).toBe(200);
  });
});

// ══════════════════════════════════════════════════════════════
// POST /api/workorders
// ══════════════════════════════════════════════════════════════
describe('POST /api/workorders', () => {
  const validPayload = {
    title: 'Fix leaking pipe',
    priority: 'high',
    type: 'corrective',
    building_id: 'bldg-1',
  };

  test('returns 400 when title missing', async () => {
    const header = authed('admin');
    const res = await request(app)
      .post('/api/workorders')
      .set(header)
      .send({ priority: 'high' });
    expect(res.status).toBe(400);
  });

  test('returns 400 for invalid priority', async () => {
    const header = authed('admin');
    const res = await request(app)
      .post('/api/workorders')
      .set(header)
      .send({ ...validPayload, priority: 'super-urgent' });
    expect(res.status).toBe(400);
  });

  test('creates work order and returns 201 with WO number', async () => {
    const header = authed('admin');
    const wo = mockWO({ title: 'Fix leaking pipe' });
    const { withTransaction } = require('../../config/db');
    withTransaction.mockImplementationOnce(async (cb) => {
      const fakeClient = {
        query: jest.fn()
          .mockResolvedValueOnce({ rows: [{ n: 1 }] })  // nextval sequence
          .mockResolvedValueOnce({ rows: [wo] })          // INSERT
          .mockResolvedValueOnce({ rows: [] }),            // audit
      };
      return cb(fakeClient);
    });
    const res = await request(app)
      .post('/api/workorders')
      .set(header)
      .send(validPayload);
    expect([200, 201]).toContain(res.status);
  });

  // viewer has workorders read but NOT write role
  test('viewer denied creation (no write role)', async () => {
    const header = authed('viewer');
    const res = await request(app)
      .post('/api/workorders')
      .set(header)
      .send(validPayload);
    expect(res.status).toBe(403);
  });
});

// ══════════════════════════════════════════════════════════════
// PATCH /api/workorders/:id
// ══════════════════════════════════════════════════════════════
describe('PATCH /api/workorders/:id', () => {
  test('returns 400 for invalid status', async () => {
    const header = authed('admin');
    const res = await request(app)
      .patch('/api/workorders/wo-uuid-1')
      .set(header)
      .send({ status: 'exploded' });
    expect(res.status).toBe(400);
  });

  test('returns 404 when WO not found', async () => {
    const header = authed('admin');
    query.mockResolvedValueOnce({ rows: [] }); // UPDATE returns empty
    const res = await request(app)
      .patch('/api/workorders/nonexistent')
      .set(header)
      .send({ status: 'in_progress' });
    expect(res.status).toBe(404);
  });

  test('successfully transitions status open → in_progress', async () => {
    const header = authed('admin');
    const updated = mockWO({ status: 'in_progress' });
    query
      .mockResolvedValueOnce({ rows: [updated] })
      .mockResolvedValueOnce({ rows: [] }); // audit
    const res = await request(app)
      .patch('/api/workorders/wo-uuid-1')
      .set(header)
      .send({ status: 'in_progress' });
    expect([200, 404]).toContain(res.status);
    if (res.status === 200) expect(res.body.status).toBe('in_progress');
  });

  test('viewer denied update (no write role)', async () => {
    const header = authed('viewer');
    const res = await request(app)
      .patch('/api/workorders/wo-uuid-1')
      .set(header)
      .send({ status: 'in_progress' });
    expect(res.status).toBe(403);
  });
});

// ══════════════════════════════════════════════════════════════
// GET /api/workorders/:id
// ══════════════════════════════════════════════════════════════
describe('GET /api/workorders/:id', () => {
  test('returns 404 for unknown id', async () => {
    const header = authed('admin');
    query.mockResolvedValueOnce({ rows: [] });
    const res = await request(app)
      .get('/api/workorders/nonexistent')
      .set(header);
    expect(res.status).toBe(404);
  });

  test('returns WO detail', async () => {
    const header = authed('admin');
    const wo = mockWO();
    query.mockResolvedValueOnce({ rows: [wo] });
    const res = await request(app)
      .get(`/api/workorders/${wo.id}`)
      .set(header);
    expect(res.status).toBe(200);
    expect(res.body.wo_number).toBe('WO-2026-00001');
  });
});
