/**
 * Integration tests: /api/auth routes
 *
 * The DB is fully mocked — no real Postgres required.
 * We mount the Express app and fire real HTTP requests via Supertest.
 */

// ── Mock DB and logger before server loads ─────────────────────
jest.mock('../../config/db', () => ({
  query: jest.fn(),
  pool:  { query: jest.fn().mockResolvedValue({ rows: [{ '?column?': 1 }] }), end: jest.fn() },
}));
jest.mock('../../config/logger', () => ({
  info: jest.fn(), warn: jest.fn(), error: jest.fn(),
}));

const request = require('supertest');
const bcrypt  = require('bcryptjs');
const crypto  = require('crypto');
const { query } = require('../../config/db');
const { makeUser, makeAccessToken, makeRefreshToken } = require('../fixtures/helpers');

// Import app after mocks are set
let app;
beforeAll(() => {
  app = require('../../server');
});

beforeEach(() => jest.resetAllMocks());

// Helpers
const hashPassword = (p) => bcrypt.hashSync(p, 4); // low cost for tests
const _tokenHash = (t) => crypto.createHash('sha256').update(t).digest('hex');

// ══════════════════════════════════════════════════════════════
// POST /api/auth/login
// ══════════════════════════════════════════════════════════════
describe('POST /api/auth/login', () => {
  test('returns 400 when email is missing', async () => {
    const res = await request(app)
      .post('/api/auth/login')
      .send({ password: 'secret123' });
    expect(res.status).toBe(400);
    expect(res.body).toHaveProperty('errors');
  });

  test('returns 400 when password is missing', async () => {
    const res = await request(app)
      .post('/api/auth/login')
      .send({ email: 'admin@test.com' });
    expect(res.status).toBe(400);
  });

  test('returns 400 when email is not a valid email', async () => {
    const res = await request(app)
      .post('/api/auth/login')
      .send({ email: 'not-an-email', password: 'secret123' });
    expect(res.status).toBe(400);
  });

  test('returns 401 when user not found in DB', async () => {
    query.mockResolvedValueOnce({ rows: [] });
    const res = await request(app)
      .post('/api/auth/login')
      .send({ email: 'nobody@test.com', password: 'secret123' });
    expect(res.status).toBe(401);
    expect(res.body.error).toBe('Invalid email or password');
  });

  test('returns 401 when password does not match', async () => {
    const user = makeUser('admin');
    query.mockResolvedValueOnce({
      rows: [{ ...user, password_hash: hashPassword('correct-password') }]
    });
    const res = await request(app)
      .post('/api/auth/login')
      .send({ email: user.email, password: 'wrong-password' });
    expect(res.status).toBe(401);
    expect(res.body.error).toBe('Invalid email or password');
  });

  test('returns 401 for inactive user (even with correct password)', async () => {
    const user = makeUser('admin');
    const password = 'correct-pass';
    query.mockResolvedValueOnce({
      rows: [{ ...user, is_active: false, password_hash: hashPassword(password) }]
    });
    const res = await request(app)
      .post('/api/auth/login')
      .send({ email: user.email, password });
    expect(res.status).toBe(401);
  });

  test('returns 200 with tokens and user on valid credentials', async () => {
    const user = makeUser('admin');
    const password = 'correct-pass';
    // login query, then insert refresh token, then update last_login, then audit log
    query
      .mockResolvedValueOnce({ rows: [{ ...user, password_hash: hashPassword(password) }] })
      .mockResolvedValueOnce({ rows: [] }) // INSERT refresh_token
      .mockResolvedValueOnce({ rows: [] }) // UPDATE last_login
      .mockResolvedValueOnce({ rows: [] }); // audit log

    const res = await request(app)
      .post('/api/auth/login')
      .send({ email: user.email, password });

    expect(res.status).toBe(200);
    expect(res.body).toHaveProperty('accessToken');
    expect(res.body).toHaveProperty('refreshToken');
    expect(res.body.user).toMatchObject({ id: user.id, role: 'admin' });
    // Password hash must never be returned
    expect(res.body.user).not.toHaveProperty('password_hash');
  });

  test('does not expose password_hash in response', async () => {
    const user = makeUser('admin');
    const password = 'correct-pass';
    query
      .mockResolvedValueOnce({ rows: [{ ...user, password_hash: hashPassword(password) }] })
      .mockResolvedValue({ rows: [] });
    const res = await request(app)
      .post('/api/auth/login')
      .send({ email: user.email, password });
    expect(JSON.stringify(res.body)).not.toContain('password_hash');
    expect(JSON.stringify(res.body)).not.toContain(hashPassword(password));
  });
});

// ══════════════════════════════════════════════════════════════
// POST /api/auth/refresh
// ══════════════════════════════════════════════════════════════
describe('POST /api/auth/refresh', () => {
  test('returns 400 when refreshToken is absent', async () => {
    const res = await request(app).post('/api/auth/refresh').send({});
    expect(res.status).toBe(400);
    expect(res.body.error).toContain('Refresh token required');
  });

  test('returns 401 for invalid/malformed refresh token', async () => {
    const res = await request(app)
      .post('/api/auth/refresh')
      .send({ refreshToken: 'not.a.real.token' });
    expect(res.status).toBe(401);
  });

  test('returns 401 for expired refresh token', async () => {
    const user  = makeUser('admin');
    const token = makeRefreshToken(user, { expiresIn: '-1s' });
    const res = await request(app)
      .post('/api/auth/refresh')
      .send({ refreshToken: token });
    expect(res.status).toBe(401);
  });

  test('returns 401 when token not found in DB', async () => {
    const user  = makeUser('admin');
    const token = makeRefreshToken(user);
    query.mockResolvedValueOnce({ rows: [] }); // token not found
    const res = await request(app)
      .post('/api/auth/refresh')
      .send({ refreshToken: token });
    expect(res.status).toBe(401);
  });

  test('returns 200 with new token pair on valid refresh', async () => {
    const user  = makeUser('admin');
    const token = makeRefreshToken(user);
    query
      .mockResolvedValueOnce({ rows: [{ id: 'token-row-id', user_id: user.id, ...user, is_active: true }] }) // token found
      .mockResolvedValueOnce({ rows: [] }) // DELETE old token
      .mockResolvedValueOnce({ rows: [] }); // INSERT new token
    const res = await request(app)
      .post('/api/auth/refresh')
      .send({ refreshToken: token });
    expect(res.status).toBe(200);
    expect(res.body).toHaveProperty('accessToken');
    expect(res.body).toHaveProperty('refreshToken');
    // New tokens must differ from the old one
    expect(res.body.refreshToken).not.toBe(token);
  });
});

// ══════════════════════════════════════════════════════════════
// GET /api/auth/me
// ══════════════════════════════════════════════════════════════
describe('GET /api/auth/me', () => {
  test('returns 401 without token', async () => {
    const res = await request(app).get('/api/auth/me');
    expect(res.status).toBe(401);
  });

  test('returns user profile for authenticated user', async () => {
    const user  = makeUser('facility_manager');
    const token = makeAccessToken(user);
    // authenticate query, then /me query
    query
      .mockResolvedValueOnce({ rows: [user] })              // authenticate
      .mockResolvedValueOnce({ rows: [{                     // /me profile
        id: user.id, name: user.name, email: user.email,
        role: user.role, last_login: null, created_at: new Date().toISOString(),
      }] });
    const res = await request(app)
      .get('/api/auth/me')
      .set('Authorization', `Bearer ${token}`);
    expect(res.status).toBe(200);
    expect(res.body.email).toBe(user.email);
    expect(res.body.role).toBe('facility_manager');
  });
});

// ══════════════════════════════════════════════════════════════
// POST /api/auth/logout
// ══════════════════════════════════════════════════════════════
describe('POST /api/auth/logout', () => {
  test('returns 401 without authentication', async () => {
    const res = await request(app).post('/api/auth/logout').send({});
    expect(res.status).toBe(401);
  });

  test('returns 200 and deletes refresh token', async () => {
    const user  = makeUser('admin');
    const token = makeAccessToken(user);
    const rt    = makeRefreshToken(user);
    query
      .mockResolvedValueOnce({ rows: [user] }) // authenticate
      .mockResolvedValueOnce({ rows: [] })     // DELETE refresh token
      .mockResolvedValueOnce({ rows: [] });    // audit log
    const res = await request(app)
      .post('/api/auth/logout')
      .set('Authorization', `Bearer ${token}`)
      .send({ refreshToken: rt });
    expect(res.status).toBe(200);
    expect(res.body.message).toContain('Logged out');
  });
});

// ══════════════════════════════════════════════════════════════
// GET /health
// ══════════════════════════════════════════════════════════════
describe('GET /health', () => {
  test('returns 200 with db:connected status', async () => {
    const res = await request(app).get('/health');
    expect(res.status).toBe(200);
    expect(res.body.status).toBe('ok');
    expect(res.body.version).toBe('2.30.0');
  });
});

// ══════════════════════════════════════════════════════════════
// GET /metrics — auth guard
// ══════════════════════════════════════════════════════════════
describe('GET /metrics', () => {
  test('returns 200 when METRICS_TOKEN not configured (dev mode)', async () => {
    delete process.env.METRICS_TOKEN;
    const res = await request(app).get('/metrics');
    expect(res.status).toBe(200);
    expect(res.text).toContain('facilityhub_requests_total');
  });

  test('returns 401 when METRICS_TOKEN set and no auth provided', async () => {
    process.env.METRICS_TOKEN = 'super-secret-metrics-token';
    const res = await request(app).get('/metrics');
    expect(res.status).toBe(401);
    delete process.env.METRICS_TOKEN;
  });

  test('returns 200 with correct Bearer token', async () => {
    process.env.METRICS_TOKEN = 'super-secret-metrics-token';
    const res = await request(app)
      .get('/metrics')
      .set('Authorization', 'Bearer super-secret-metrics-token');
    expect(res.status).toBe(200);
    delete process.env.METRICS_TOKEN;
  });
});

// ══════════════════════════════════════════════════════════════
// Security: rate limiting & input sanitisation
// ══════════════════════════════════════════════════════════════
describe('security: input validation', () => {
  test('login normalizes email to lowercase', async () => {
    // express-validator normalizeEmail converts to lowercase
    query.mockResolvedValueOnce({ rows: [] });
    const res = await request(app)
      .post('/api/auth/login')
      .send({ email: 'ADMIN@FACILITY.COM', password: 'pass123' });
    // DB should be queried with lowercased email
    expect(query).toHaveBeenCalledWith(
      expect.any(String),
      expect.arrayContaining(['admin@facility.com'])
    );
    expect(res.status).toBe(401);
  });

  test('login rejects password shorter than 6 chars', async () => {
    const res = await request(app)
      .post('/api/auth/login')
      .send({ email: 'test@test.com', password: 'abc' });
    expect(res.status).toBe(400);
  });
});
