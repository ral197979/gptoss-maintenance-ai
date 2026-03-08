/**
 * FacilityHub Pro — Test Helpers & Shared Fixtures
 */
const jwt = require('jsonwebtoken');

const TEST_SECRET = process.env.JWT_SECRET || 'test-secret-do-not-use-in-production-32chars';

// ── User factory ─────────────────────────────────────────────
const ROLES = ['admin', 'facility_manager', 'operations_manager', 'technician', 'viewer'];

/**
 * Build a mock user object for a given role.
 * @param {string} role
 * @param {object} overrides
 */
const makeUser = (role = 'admin', overrides = {}) => ({
  id:        `user-${role}-uuid`,
  name:      `Test ${role.replace('_', ' ')}`,
  email:     `${role}@facilityhub.test`,
  role,
  is_active: true,
  ...overrides,
});

// ── Token helpers ─────────────────────────────────────────────
/**
 * Generate a signed access token for a mock user.
 * @param {object} user
 * @param {object} jwtOpts  - e.g. { expiresIn: '-1s' } to force expiry
 */
const makeAccessToken = (user, jwtOpts = {}) =>
  jwt.sign(
    { sub: user.id, name: user.name, role: user.role, email: user.email },
    TEST_SECRET,
    { expiresIn: '30m', ...jwtOpts }
  );

const makeRefreshToken = (user, jwtOpts = {}) =>
  jwt.sign(
    { sub: user.id, type: 'refresh' },
    TEST_SECRET,
    { expiresIn: '7d', ...jwtOpts }
  );

const bearerHeader = (user, jwtOpts = {}) => ({
  Authorization: `Bearer ${makeAccessToken(user, jwtOpts)}`,
});

// ── DB mock factory ───────────────────────────────────────────
/**
 * Creates a jest.fn() that returns the given rows as a pg query result.
 * Use with jest.mock('../config/db') in unit tests.
 *
 * @param {Array} rows
 */
const mockQueryResult = (rows = []) => ({
  rows,
  rowCount: rows.length,
});

module.exports = { makeUser, makeAccessToken, makeRefreshToken, bearerHeader, mockQueryResult, ROLES, TEST_SECRET };
