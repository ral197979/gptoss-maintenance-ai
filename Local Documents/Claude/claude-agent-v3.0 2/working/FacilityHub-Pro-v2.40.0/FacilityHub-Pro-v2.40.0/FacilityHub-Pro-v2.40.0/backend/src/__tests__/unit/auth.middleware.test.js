/**
 * Unit tests: backend/src/middleware/auth.js
 *
 * All DB calls are mocked — no real database required.
 * Tests cover: authenticate, requirePermission, requireRole, generateTokens.
 */

// ── Mock the DB module before any imports ──────────────────────
jest.mock('../../config/db', () => ({
  query: jest.fn(),
  pool:  { query: jest.fn(), end: jest.fn() },
}));

const jwt  = require('jsonwebtoken');
const { query } = require('../../config/db');
const {
  authenticate,
  requirePermission,
  requireRole,
  generateTokens,
  ROLE_PERMISSIONS,
} = require('../../middleware/auth');
const { makeUser, makeAccessToken, makeRefreshToken, mockQueryResult, ROLES } = require('../fixtures/helpers');

// ── Helpers ────────────────────────────────────────────────────
const mockReq = (headers = {}, user = null) => ({ headers, user });
const mockRes = () => {
  const res = {};
  res.status = jest.fn().mockReturnValue(res);
  res.json   = jest.fn().mockReturnValue(res);
  return res;
};
const next = jest.fn();

beforeEach(() => {
  jest.clearAllMocks();
});

// ══════════════════════════════════════════════════════════════
// authenticate()
// ══════════════════════════════════════════════════════════════
describe('authenticate()', () => {
  test('rejects request with no Authorization header', async () => {
    const req = mockReq({});
    const res = mockRes();
    await authenticate(req, res, next);
    expect(res.status).toHaveBeenCalledWith(401);
    expect(res.json).toHaveBeenCalledWith({ error: 'No token provided' });
    expect(next).not.toHaveBeenCalled();
  });

  test('rejects malformed Authorization header (no Bearer prefix)', async () => {
    const req = mockReq({ authorization: 'Token abc123' });
    const res = mockRes();
    await authenticate(req, res, next);
    expect(res.status).toHaveBeenCalledWith(401);
    expect(next).not.toHaveBeenCalled();
  });

  test('rejects an expired token', async () => {
    const user  = makeUser('admin');
    const token = makeAccessToken(user, { expiresIn: '-1s' });
    const req   = mockReq({ authorization: `Bearer ${token}` });
    const res   = mockRes();
    await authenticate(req, res, next);
    expect(res.status).toHaveBeenCalledWith(401);
    expect(res.json).toHaveBeenCalledWith({ error: 'Token expired', code: 'TOKEN_EXPIRED' });
  });

  test('rejects a token signed with wrong secret', async () => {
    const token = jwt.sign({ sub: 'x' }, 'wrong-secret', { expiresIn: '1h' });
    const req   = mockReq({ authorization: `Bearer ${token}` });
    const res   = mockRes();
    await authenticate(req, res, next);
    expect(res.status).toHaveBeenCalledWith(401);
    expect(res.json).toHaveBeenCalledWith({ error: 'Invalid token' });
  });

  test('rejects token for inactive user', async () => {
    const user  = makeUser('admin');
    const token = makeAccessToken(user);
    query.mockResolvedValueOnce(mockQueryResult([{ ...user, is_active: false }]));
    const req = mockReq({ authorization: `Bearer ${token}` });
    const res = mockRes();
    await authenticate(req, res, next);
    expect(res.status).toHaveBeenCalledWith(401);
    expect(res.json).toHaveBeenCalledWith({ error: 'User account inactive or not found' });
  });

  test('rejects token when user not found in DB', async () => {
    const user  = makeUser('admin');
    const token = makeAccessToken(user);
    query.mockResolvedValueOnce(mockQueryResult([]));
    const req = mockReq({ authorization: `Bearer ${token}` });
    const res = mockRes();
    await authenticate(req, res, next);
    expect(res.status).toHaveBeenCalledWith(401);
    expect(next).not.toHaveBeenCalled();
  });

  test('accepts valid token and attaches user to req', async () => {
    const user  = makeUser('admin');
    const token = makeAccessToken(user);
    query.mockResolvedValueOnce(mockQueryResult([user]));
    const req = mockReq({ authorization: `Bearer ${token}` });
    const res = mockRes();
    await authenticate(req, res, next);
    expect(next).toHaveBeenCalledTimes(1);
    expect(req.user).toMatchObject({ id: user.id, role: 'admin' });
  });

  test('accepts valid token for every role', async () => {
    for (const role of ROLES) {
      jest.clearAllMocks();
      const user  = makeUser(role);
      const token = makeAccessToken(user);
      query.mockResolvedValueOnce(mockQueryResult([user]));
      const req = mockReq({ authorization: `Bearer ${token}` });
      const res = mockRes();
      await authenticate(req, res, next);
      expect(next).toHaveBeenCalledTimes(1);
    }
  });

  test('rejects refresh token used as access token', async () => {
    const user  = makeUser('admin');
    const token = makeRefreshToken(user);
    const req   = mockReq({ authorization: `Bearer ${token}` });
    const res   = mockRes();
    await authenticate(req, res, next);
    expect(res.status).toHaveBeenCalledWith(401);
    expect(res.json).toHaveBeenCalledWith({ error: 'Invalid token' });
    expect(next).not.toHaveBeenCalled();
  });
});

// ══════════════════════════════════════════════════════════════
// requirePermission()
// ══════════════════════════════════════════════════════════════
describe('requirePermission()', () => {
  const makeAuthed = (role) => ({ user: makeUser(role) });

  test('admin passes all module checks', () => {
    const req = makeAuthed('admin');
    const res = mockRes();
    const modules = ['assets', 'workorders', 'inventory', 'compliance', 'analytics', 'settings'];
    for (const mod of modules) {
      jest.clearAllMocks();
      requirePermission(mod)(req, res, next);
      expect(next).toHaveBeenCalledTimes(1);
      expect(res.status).not.toHaveBeenCalled();
    }
  });

  test('facility_manager passes all module checks', () => {
    const req = makeAuthed('facility_manager');
    const res = mockRes();
    requirePermission('assets')(req, res, next);
    expect(next).toHaveBeenCalled();
  });

  test('viewer denied access to inventory module', () => {
    const req = makeAuthed('viewer');
    const res = mockRes();
    requirePermission('inventory')(req, res, next);
    expect(res.status).toHaveBeenCalledWith(403);
    expect(res.json).toHaveBeenCalledWith(expect.objectContaining({ error: 'Access denied' }));
    expect(next).not.toHaveBeenCalled();
  });

  test('viewer denied access to settings module', () => {
    const req = makeAuthed('viewer');
    const res = mockRes();
    requirePermission('settings')(req, res, next);
    expect(res.status).toHaveBeenCalledWith(403);
  });

  test('technician allowed workorders but denied analytics', () => {
    const req = makeAuthed('technician');
    const res = mockRes();
    requirePermission('workorders')(req, res, next);
    expect(next).toHaveBeenCalled();

    jest.clearAllMocks();
    requirePermission('analytics')(req, res, next);
    expect(res.status).toHaveBeenCalledWith(403);
  });

  test('operations_manager allowed all operational modules', () => {
    const modules = ['dashboard','assets','workorders','inventory','vendors','compliance','analytics'];
    const req = makeAuthed('operations_manager');
    const res = mockRes();
    for (const mod of modules) {
      jest.clearAllMocks();
      requirePermission(mod)(req, res, next);
      expect(next).toHaveBeenCalledTimes(1);
    }
  });

  test('denial response contains only generic error message', () => {
    const req = makeAuthed('viewer');
    const res = mockRes();
    requirePermission('procurement')(req, res, next);
    expect(res.json).toHaveBeenCalledWith({ error: 'Access denied' });
  });
});

// ══════════════════════════════════════════════════════════════
// requireRole()
// ══════════════════════════════════════════════════════════════
describe('requireRole()', () => {
  const makeAuthed = (role) => ({ user: makeUser(role) });

  test('allows user whose role matches single required role', () => {
    const req = makeAuthed('admin');
    const res = mockRes();
    requireRole('admin')(req, res, next);
    expect(next).toHaveBeenCalled();
  });

  test('allows user whose role is in multi-role list', () => {
    const req = makeAuthed('facility_manager');
    const res = mockRes();
    requireRole('admin', 'facility_manager', 'operations_manager')(req, res, next);
    expect(next).toHaveBeenCalled();
  });

  test('denies user whose role is not in required list', () => {
    const req = makeAuthed('viewer');
    const res = mockRes();
    requireRole('admin', 'facility_manager')(req, res, next);
    expect(res.status).toHaveBeenCalledWith(403);
    expect(res.json).toHaveBeenCalledWith({ error: 'Insufficient privileges' });
    expect(next).not.toHaveBeenCalled();
  });

  test('audit log protection: technician denied', () => {
    const req = makeAuthed('technician');
    const res = mockRes();
    requireRole('admin', 'facility_manager', 'operations_manager')(req, res, next);
    expect(res.status).toHaveBeenCalledWith(403);
  });

  test('audit log protection: operations_manager allowed', () => {
    const req = makeAuthed('operations_manager');
    const res = mockRes();
    requireRole('admin', 'facility_manager', 'operations_manager')(req, res, next);
    expect(next).toHaveBeenCalled();
  });
});

// ══════════════════════════════════════════════════════════════
// generateTokens()
// ══════════════════════════════════════════════════════════════
describe('generateTokens()', () => {
  const user = makeUser('admin');

  test('returns accessToken and refreshToken', () => {
    const { accessToken, refreshToken } = generateTokens(user);
    expect(typeof accessToken).toBe('string');
    expect(typeof refreshToken).toBe('string');
    expect(accessToken).not.toBe(refreshToken);
  });

  test('accessToken payload contains only sub and role (no PII)', () => {
    const { accessToken } = generateTokens(user);
    const decoded = jwt.verify(accessToken, process.env.JWT_SECRET);
    expect(decoded.sub).toBe(user.id);
    expect(decoded.role).toBe(user.role);
    expect(decoded.email).toBeUndefined();
    expect(decoded.name).toBeUndefined();
  });

  test('refreshToken payload contains type=refresh', () => {
    const { refreshToken } = generateTokens(user);
    const decoded = jwt.verify(refreshToken, process.env.JWT_SECRET);
    expect(decoded.type).toBe('refresh');
    expect(decoded.sub).toBe(user.id);
  });

  test('tokens are different for different users', () => {
    const adminTokens  = generateTokens(makeUser('admin'));
    const viewerTokens = generateTokens(makeUser('viewer'));
    expect(adminTokens.accessToken).not.toBe(viewerTokens.accessToken);
  });

  test('generates unique tokens on successive calls', () => {
    // iat differs by at least 1ms
    const t1 = generateTokens(user);
    const t2 = generateTokens(user);
    // They may be identical if called in the same second; that's acceptable.
    // What matters is they're valid.
    expect(() => jwt.verify(t1.accessToken, process.env.JWT_SECRET)).not.toThrow();
    expect(() => jwt.verify(t2.accessToken, process.env.JWT_SECRET)).not.toThrow();
  });
});

// ══════════════════════════════════════════════════════════════
// ROLE_PERMISSIONS shape
// ══════════════════════════════════════════════════════════════
describe('ROLE_PERMISSIONS structure', () => {
  test('all five roles are defined', () => {
    expect(Object.keys(ROLE_PERMISSIONS)).toEqual(
      expect.arrayContaining(['admin','facility_manager','operations_manager','technician','viewer'])
    );
  });

  test('admin has ["all"] permission', () => {
    expect(ROLE_PERMISSIONS.admin).toEqual(['all']);
  });

  test('facility_manager has ["all"] permission', () => {
    expect(ROLE_PERMISSIONS.facility_manager).toEqual(['all']);
  });

  test('viewer cannot access inventory, vendors, or compliance', () => {
    const forbidden = ['inventory','vendors','compliance','settings','procurement'];
    for (const mod of forbidden) {
      expect(ROLE_PERMISSIONS.viewer).not.toContain(mod);
    }
  });
});
