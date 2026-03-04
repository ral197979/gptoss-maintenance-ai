/**
 * Shared cookie configuration for the refresh token HttpOnly cookie.
 *
 * SEC-01: Refresh tokens are stored in HttpOnly; Secure; SameSite=Strict cookies.
 * This makes them inaccessible to JavaScript, eliminating the XSS theft vector.
 *
 * Cookie name: fh_rt
 * maxAge: 7 days (matches SESSION_TTL in auth.js)
 */
const IS_PROD = process.env.NODE_ENV === 'production';

const REFRESH_COOKIE = 'fh_rt';
const SESSION_TTL_MS = 7 * 24 * 60 * 60 * 1000; // 7 days

/**
 * Options for Set-Cookie when issuing a refresh token.
 */
const refreshCookieOptions = () => ({
  httpOnly:  true,
  secure:    IS_PROD,              // HTTPS only in production
  sameSite:  IS_PROD ? 'Strict' : 'Lax',  // Lax in dev (http://localhost)
  maxAge:    SESSION_TTL_MS,
  path:      '/api/auth',          // Scoped — only sent to auth endpoints
});

/**
 * Options for clearing the cookie on logout.
 */
const clearCookieOptions = () => ({
  httpOnly: true,
  secure:   IS_PROD,
  sameSite: IS_PROD ? 'Strict' : 'Lax',
  path:     '/api/auth',
});

module.exports = { REFRESH_COOKIE, refreshCookieOptions, clearCookieOptions, SESSION_TTL_MS };
