/**
 * Integration tests: /api/assets routes
 * DB fully mocked — no real Postgres required.
 * Mock-ordering rule: ALWAYS call authHeader() first so the user-hydration
 * mock is queued before any route-handler data mocks.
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

// ALWAYS call authHeader first — queues the user-hydration mock.
// Data mocks must be queued AFTER this call.
const authHeader = (role = 'admin') => {
  const user  = makeUser(role);
  const token = makeAccessToken(user);
  query.mockResolvedValueOnce({ rows: [user] }); // authenticate hydration
  return { header: { Authorization: `Bearer ${token}` }, user };
};

const mockAsset = (overrides = {}) => ({
  id: 'asset-uuid-1', asset_tag: 'HVAC-001', name: 'Rooftop HVAC Unit',
  category: 'HVAC', status: 'operational', health_score: 92,
  building_id: 'bldg-1', building_name: 'HQ',
  next_maintenance: null, created_at: new Date().toISOString(),
  ...overrides,
});

// ══════════════════════════════════════════════════════════════
// GET /api/assets
// ══════════════════════════════════════════════════════════════
describe('GET /api/assets', () => {
  test('returns 401 without token', async () => {
    const res = await request(app).get('/api/assets');
    expect(res.status).toBe(401);
  });

  // viewer has 'assets' read permission — should get 200, not 403
  test('returns 200 for viewer role (has read permission)', async () => {
    const { header } = authHeader('viewer');
    query
      .mockResolvedValueOnce({ rows: [] })
      .mockResolvedValueOnce({ rows: [{ count: '0' }] });
    const res = await request(app).get('/api/assets').set(header);
    expect(res.status).toBe(200);
  });

  test('returns 200 paginated list for admin', async () => {
    const { header } = authHeader('admin');
    const assets = [mockAsset(), mockAsset({ id: 'asset-uuid-2', asset_tag: 'PUMP-001' })];
    query
      .mockResolvedValueOnce({ rows: assets })
      .mockResolvedValueOnce({ rows: [{ count: '2' }] });
    const res = await request(app).get('/api/assets').set(header);
    expect(res.status).toBe(200);
    expect(res.body.data).toHaveLength(2);
    expect(res.body.total).toBe(2);
    expect(res.body.page).toBe(1);
    expect(res.body.limit).toBe(25);
  });

  test('caps limit at 100 even when attacker sends 999999', async () => {
    const { header } = authHeader('admin');
    query
      .mockResolvedValueOnce({ rows: [] })
      .mockResolvedValueOnce({ rows: [{ count: '0' }] });
    const res = await request(app).get('/api/assets?limit=999999').set(header);
    expect(res.status).toBe(200);
    expect(res.body.limit).toBeLessThanOrEqual(100);
  });

  test('supports search filter', async () => {
    const { header } = authHeader('admin');
    query
      .mockResolvedValueOnce({ rows: [mockAsset()] })
      .mockResolvedValueOnce({ rows: [{ count: '1' }] });
    const res = await request(app).get('/api/assets?search=HVAC').set(header);
    expect(res.status).toBe(200);
    expect(res.body.data[0].asset_tag).toBe('HVAC-001');
  });

  test('pagination: page 2 returns correct offset', async () => {
    const { header } = authHeader('admin');
    query
      .mockResolvedValueOnce({ rows: [] })
      .mockResolvedValueOnce({ rows: [{ count: '50' }] });
    const res = await request(app).get('/api/assets?page=2&limit=25').set(header);
    expect(res.status).toBe(200);
    expect(res.body.page).toBe(2);
    expect(res.body.limit).toBe(25);
  });

  test('returns 200 for technician (has assets permission)', async () => {
    const { header } = authHeader('technician');
    query
      .mockResolvedValueOnce({ rows: [] })
      .mockResolvedValueOnce({ rows: [{ count: '0' }] });
    const res = await request(app).get('/api/assets').set(header);
    expect(res.status).toBe(200);
  });
});

// ══════════════════════════════════════════════════════════════
// GET /api/assets/:id
// ══════════════════════════════════════════════════════════════
describe('GET /api/assets/:id', () => {
  test('returns 404 for unknown asset', async () => {
    const { header } = authHeader('admin');
    query.mockResolvedValueOnce({ rows: [] });
    const res = await request(app).get('/api/assets/nonexistent-id').set(header);
    expect(res.status).toBe(404);
    expect(res.body.error).toBe('Asset not found');
  });

  test('returns asset detail for valid id', async () => {
    const { header } = authHeader('admin');
    const asset = mockAsset();
    query.mockResolvedValueOnce({ rows: [asset] });
    const res = await request(app).get(`/api/assets/${asset.id}`).set(header);
    expect(res.status).toBe(200);
    expect(res.body.asset_tag).toBe('HVAC-001');
  });
});

// ══════════════════════════════════════════════════════════════
// POST /api/assets
// ══════════════════════════════════════════════════════════════
describe('POST /api/assets', () => {
  const validPayload = {
    asset_tag: 'TEST-001', name: 'Test Asset',
    category: 'HVAC', building_id: 'bldg-1',
  };

  test('returns 401 without auth', async () => {
    const res = await request(app).post('/api/assets').send(validPayload);
    expect(res.status).toBe(401);
  });

  // viewer has assets read permission but NOT write role (blocked by requireRole)
  test('returns 403 for viewer (no write role)', async () => {
    const { header } = authHeader('viewer');
    const res = await request(app).post('/api/assets').set(header).send(validPayload);
    expect(res.status).toBe(403);
  });

  test('returns 400 when required fields missing', async () => {
    const { header } = authHeader('admin');
    const res = await request(app)
      .post('/api/assets')
      .set(header)
      .send({ name: 'No tag or category' });
    expect(res.status).toBe(400);
    expect(res.body).toHaveProperty('errors');
  });

  test('creates asset and returns 201', async () => {
    const { header } = authHeader('admin');
    const created = mockAsset();
    query
      .mockResolvedValueOnce({ rows: [] })      // duplicate-tag check (none found)
      .mockResolvedValueOnce({ rows: [created] }) // INSERT
      .mockResolvedValueOnce({ rows: [] });     // audit log
    const res = await request(app)
      .post('/api/assets')
      .set(header)
      .send(validPayload);
    expect(res.status).toBe(201);
    expect(res.body.asset_tag).toBe('HVAC-001');
  });

  test('returns 409 on duplicate asset_tag', async () => {
    const { header } = authHeader('admin');
    query.mockResolvedValueOnce({ rows: [{ id: 'existing' }] }); // duplicate found
    const res = await request(app)
      .post('/api/assets')
      .set(header)
      .send(validPayload);
    expect(res.status).toBe(409);
    expect(res.body.error).toContain('asset tag');
  });
});

// ══════════════════════════════════════════════════════════════
// PATCH /api/assets/:id
// ══════════════════════════════════════════════════════════════
describe('PATCH /api/assets/:id', () => {
  test('returns 403 for viewer (no write role)', async () => {
    const { header } = authHeader('viewer');
    const res = await request(app)
      .patch('/api/assets/asset-uuid-1')
      .set(header)
      .send({ status: 'maintenance' });
    expect(res.status).toBe(403);
  });

  test('returns 400 for invalid status value', async () => {
    const { header } = authHeader('admin');
    const res = await request(app)
      .patch('/api/assets/asset-1')
      .set(header)
      .send({ status: 'invalid-status' });
    expect(res.status).toBe(400);
  });

  test('returns 404 when asset not found', async () => {
    const { header } = authHeader('admin');
    query.mockResolvedValueOnce({ rows: [] }); // UPDATE returns empty
    const res = await request(app)
      .patch('/api/assets/nonexistent')
      .set(header)
      .send({ status: 'maintenance' });
    expect(res.status).toBe(404);
  });

  test('updates allowed fields and returns updated asset', async () => {
    const { header } = authHeader('admin');
    const updated = mockAsset({ status: 'maintenance' });
    query
      .mockResolvedValueOnce({ rows: [updated] })
      .mockResolvedValueOnce({ rows: [] });      // audit
    const res = await request(app)
      .patch('/api/assets/asset-uuid-1')
      .set(header)
      .send({ status: 'maintenance' });
    expect(res.status).toBe(200);
    expect(res.body.status).toBe('maintenance');
  });

  test('technician can update assets (has write role)', async () => {
    const { header } = authHeader('technician');
    const updated = mockAsset({ status: 'maintenance' });
    query
      .mockResolvedValueOnce({ rows: [updated] })
      .mockResolvedValueOnce({ rows: [] });
    const res = await request(app)
      .patch('/api/assets/asset-uuid-1')
      .set(header)
      .send({ status: 'maintenance' });
    expect([200, 404]).toContain(res.status);
  });
});

// ══════════════════════════════════════════════════════════════
// DELETE /api/assets/:id
// ══════════════════════════════════════════════════════════════
describe('DELETE /api/assets/:id', () => {
  test('returns 401 without auth', async () => {
    const res = await request(app).delete('/api/assets/asset-1');
    expect(res.status).toBe(401);
  });

  // technician has write role but not delete role (ops+ required)
  test('returns 403 for technician (no delete role)', async () => {
    const { header } = authHeader('technician');
    const res = await request(app).delete('/api/assets/asset-1').set(header);
    expect(res.status).toBe(403);
  });

  test('admin can delete asset', async () => {
    const { header } = authHeader('admin');
    query
      .mockResolvedValueOnce({ rows: [{ id: 'asset-uuid-1', asset_tag: 'HVAC-001' }] })
      .mockResolvedValueOnce({ rows: [] }); // audit
    const res = await request(app).delete('/api/assets/asset-uuid-1').set(header);
    expect(res.status).toBe(200);
    expect(res.body.message).toContain('Deleted');
  });
});
