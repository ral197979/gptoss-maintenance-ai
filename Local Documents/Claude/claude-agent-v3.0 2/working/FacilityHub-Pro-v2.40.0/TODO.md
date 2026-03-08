# TODO — FacilityHub Pro v2.40.0

## Security Audit — 2026-03-08

---

### CRITICAL-SEC

- [x] [CRITICAL-SEC] **SQL injection via cross-tenant API key access** — `apikeys.js` — Fixed: Added `organization_id` filter via JOIN users for both GET and DELETE admin paths.

- [x] [CRITICAL-SEC] **Cross-tenant database metadata leak** — `admin.js` — Fixed: Disabled db-stats by default; requires `ADMIN_DB_STATS_ENABLED=true`. Removed table_sizes and pg_stat_user_tables queries.

- [x] [CRITICAL-SEC] **Vestigial localStorage refresh token read** — `AppShell.jsx` — Fixed: Removed localStorage read; session extend now uses cookie-based `/auth/refresh` endpoint.

- [x] [CRITICAL-SEC] **Hardcoded trivially-guessable passwords in seed data** — `seed.js` — Fixed: Uses `SEED_PASSWORD` env var or generates random password per run. Added production guard.

- [x] [CRITICAL-SEC] **Hardcoded DB password fallback** — `seed-demo.js` — Fixed: Removed `facilityhub_dev` fallback; requires `DB_PASSWORD` env var. Added production guard. Uses `SEED_PASSWORD` env var or random.

- [x] [CRITICAL-SEC] **Docker compose silent empty secrets** — `docker-compose.yml` — Fixed: `DB_PASSWORD` and `JWT_SECRET` now use `:?` guard — Docker fails with error message if unset.

- [x] [CRITICAL-SEC] **Grafana default password "changeme"** — `docker-compose.yml` — Fixed: `GRAFANA_PASSWORD` now uses `:?` guard — no insecure default.

---

### HIGH-SEC

- [x] [HIGH-SEC] **Refresh token usable as access token** — `backend/src/middleware/auth.js` — Fixed: `authenticate()` now rejects tokens with `type: 'refresh'`, preventing 7-day refresh tokens from being used as 30-min access tokens.

- [x] [HIGH-SEC] **Import routes leak raw database errors** — `backend/src/routes/import.js` — Fixed: Replaced `dbErr.message` with generic messages in CSV import responses. Raw errors logged server-side only.

- [x] [HIGH-SEC] **Client portal tokens stored as plaintext** — `backend/src/routes/sx_combined.js` — Fixed: Portal tokens now stored as SHA-256 hashes. Raw token returned once at creation. Portal view hashes incoming token before DB lookup.

- [x] [HIGH-SEC] **Error handler leaks internal details for 4xx** — `backend/src/middleware/errorHandler.js` — Fixed: All status codes now use safe generic messages. Raw `err.message` only included as `detail` in non-production.

- [x] [HIGH-SEC] **404 handler path disclosure** — `backend/src/middleware/errorHandler.js` — Fixed: Removed `req.originalUrl` from 404 response. URL logged server-side for debugging.

- [x] [HIGH-SEC] **API key accepted via query parameter** — `backend/src/middleware/apiKeyAuth.js` — Fixed: Removed query param (`?api_key=`) support. API keys now accepted only via `X-API-Key` header.

- [x] [HIGH-SEC] **Empty DB password fallback** — `backend/src/config/db.js` — Fixed: Removed `|| ''` fallback. `DB_PASSWORD` must be set explicitly in all environments.

- [x] [HIGH-SEC] **Deterministic all-zeros MFA encryption key** — `backend/src/config/crypto.js` — Fixed: Dev/test fallback now uses `crypto.randomBytes(32)` instead of all-zeros. MFA secrets not recoverable across restarts in dev (acceptable).

- [x] [HIGH-SEC] **Shared demo password** — Fixed: seed-demo.js now uses `SEED_PASSWORD` env var or generates random password. No hardcoded password in source.

- [x] [HIGH-SEC] **Redis has no authentication** — `docker-compose.yml` — Fixed: Added `--requirepass` flag with `REDIS_PASSWORD` env var (`:?` guard). `REDIS_URL` includes password.

- [x] [HIGH-SEC] **CSP allows 'unsafe-inline' for script-src** — `frontend/nginx.conf` — Fixed: Removed `'unsafe-inline'` from `script-src`. Vite builds produce only external script tags.

- [x] [HIGH-SEC] **Security headers dropped in static/health locations** — `frontend/nginx.conf` — Fixed: Re-declared HSTS, X-Frame-Options, X-Content-Type-Options in static asset and health check location blocks.

- [x] [HIGH-SEC] **Backup dumps not encrypted** — `scripts/backup-db.sh` — Fixed: Backups encrypted with GPG AES-256 symmetric encryption when `BACKUP_ENCRYPTION_KEY` is set.

- [x] [HIGH-SEC] **Backup script exposes password via PGPASSWORD** — `scripts/backup-db.sh` — Fixed: Uses temporary `.pgpass` file (chmod 600, cleaned up on exit) instead of PGPASSWORD env var.

- [x] [HIGH-SEC] **CD pipeline shell injection** — `.github/workflows/cd.yml` — Fixed: Dynamic values (`image_tag`, `DOCKER_USERNAME`, `ref_name`) passed via `envs` parameter instead of shell interpolation.

- [x] [HIGH-SEC] **Frontend vestigial localStorage read (revoke sessions)** — `frontend/src/pages/Settings/SettingsPage.jsx` — Fixed: Removed `localStorage.getItem('fh_refresh_token')`. `revokeAll()` now uses cookie-based auth.

- [x] [HIGH-SEC] **Open redirect via billing URLs** — `frontend/src/pages/Settings/SettingsPage.jsx` — Fixed: Added `isSafeBillingUrl()` validation — only allows HTTPS URLs from `*.stripe.com` domains.

---

### MEDIUM-SEC

- [x] [MEDIUM-SEC] **No CSRF protection** — Mitigated: Refresh token cookie uses `SameSite=Strict` in production (prevents all cross-site cookie sending). Dev uses `SameSite=Lax` which blocks cross-site POST/PUT/PATCH/DELETE. No additional CSRF token needed.

- [x] [MEDIUM-SEC] **JWT payload contains PII** — `backend/src/middleware/auth.js` — Fixed: Access token now contains only `sub` (user ID) and `role`. Removed `name` and `email` from JWT payload.

- [x] [MEDIUM-SEC] **Role/permission info leaked in 403 responses** — `backend/src/middleware/auth.js` — Fixed: `requirePermission` returns only `{ error: 'Access denied' }`. `requireRole` returns only `{ error: 'Insufficient privileges' }`. No module/role/required details.

- [x] [MEDIUM-SEC] **API key scope info leaked in 403** — `backend/src/middleware/apiKeyAuth.js` — Fixed: Returns only `{ error: 'Insufficient API key scope' }`. No `required`/`granted` details.

- [x] [MEDIUM-SEC] **SOW/RFQ AI endpoints return err.message** — Fixed: Replaced `ai_error: err.message` with generic message. Replaced `console.error` with structured `logger.error`.

- [x] [MEDIUM-SEC] **Billing error reveals DB column/table names** — Fixed: Replaced detailed error with generic `'Selected plan or billing interval is not available. Contact your administrator.'`

- [x] [MEDIUM-SEC] **Audit log missing organization_id** — Fixed: `writeAuditLog` now accepts and stores `organizationId`. `auditMiddleware` passes `req.orgId`.

- [x] [MEDIUM-SEC] **Procurement line items missing org filter** — Fixed: Added `AND li.purchase_order_id IN (SELECT id FROM purchase_orders WHERE organization_id=$2)` to po_line_items query.

- [x] [MEDIUM-SEC] **Work order checklist items missing org filter** — Fixed: INSERT uses `SELECT ... WHERE EXISTS (... AND organization_id=$4)`. UPDATE adds `AND work_order_id IN (SELECT id FROM work_orders WHERE organization_id=$4)`.

- [x] [MEDIUM-SEC] **Client portal token passed as query param** — Fixed: Portal view now accepts token via `Authorization: Bearer` header (preferred). Query param retained for backward compatibility but header is recommended.

- [x] [MEDIUM-SEC] **No rate limiting on AI generation endpoints** — Fixed: Added `aiLimiter` (10 req / 15 min per user) applied to `/api/vendorvisits/ai` and `/api/sowrfq/ai` paths in server.js.

- [x] [MEDIUM-SEC] **PATCH endpoints missing body validation** — Fixed: Added `sanitizePatchBody` middleware in errorHandler.js that rejects non-primitive values and trims/truncates strings. Applied to PATCH handlers in changeorders.js, fieldreports.js, timelabor.js, vendorvisits.js, sowrfq.js.

- [x] [MEDIUM-SEC] **No production guard on seed scripts** — Fixed: Both `seed.js` and `seed-demo.js` now refuse to run when `NODE_ENV=production`.

- [x] [MEDIUM-SEC] **Password reset token logged in staging** — Fixed: Removed `resetUrl` from log output entirely. Token delivered only via email.

- [x] [MEDIUM-SEC] **Email template HTML injection** — Fixed: Added `escHtml()` function to escape `&<>"` in user-supplied values (`name`, item names) before interpolation into HTML email templates.

- [x] [MEDIUM-SEC] **Tenancy bypass when req.user is falsy** — Fixed: `requireOrg` now returns `401 Authentication required` instead of calling `next()` when `req.user` is missing.

- [x] [MEDIUM-SEC] **Alertmanager env var interpolation broken** — Fixed: Replaced `${VAR}` placeholders with safe defaults and documented `envsubst` pre-processing requirement.

- [x] [MEDIUM-SEC] **Dev compose all-zeros MFA key** — Fixed: Removed hardcoded all-zeros key from docker-compose.dev.yml. MFA key must be set in .env or crypto.js generates ephemeral random key.

- [x] [MEDIUM-SEC] **pgAdmin password defaults to "admin"** — Fixed: Changed .env.example to `CHANGE_ME_use_a_strong_password` with generation instructions.

- [x] [MEDIUM-SEC] **Frontend Dockerfile runs nginx as root** — Fixed: Added `USER nginx` directive. Adjusted file ownership for nginx user.

- [x] [MEDIUM-SEC] **npm audit uses continue-on-error** — Fixed: Removed `continue-on-error` from both backend and frontend audit steps. HIGH+ vulns now block PRs.

- [x] [MEDIUM-SEC] **Prometheus lifecycle API enabled without auth** — Fixed: Removed `--web.enable-lifecycle` flag. Prometheus config reloads via `docker compose restart`.

- [x] [MEDIUM-SEC] **CD health check hits port 4000 directly** — Fixed: Both staging and production health checks now probe `http://localhost/health` (nginx proxy) instead of port 4000.

- [x] [MEDIUM-SEC] **MFA token no client-side expiry** — Fixed: Added 5-minute `useEffect` timeout that clears `mfaToken` and returns to login form with expiry message.

- [x] [MEDIUM-SEC] **TOTP secret exposed in DOM** — Fixed: Added `useEffect` cleanup that clears `secret`, `qrData`, `backupCodes`, and `password` on component unmount. Secret already behind `<details>` toggle.

- [x] [MEDIUM-SEC] **Password change does not revoke sessions** — Fixed: `change-password` now deletes all refresh tokens and clears the refresh cookie, matching `reset-password` behavior.

---

### LOW-SEC

- [x] [LOW-SEC] **CORS missing X-API-Key in allowedHeaders** — Fixed: Added `'X-API-Key'` to CORS `allowedHeaders` in server.js.

- [x] [LOW-SEC] **trust proxy without deployment validation** — Fixed: `trust proxy` now only set when `TRUST_PROXY` env var is configured. Documented in `.env.example`.

- [x] [LOW-SEC] **PM auto-trigger job lacks per-org processing** — Fixed: Replaced `LIMIT 100` with `ROW_NUMBER() OVER (PARTITION BY organization_id)` capped at 50 per org, ensuring fair processing.

- [x] [LOW-SEC] **Route params not validated as UUID** — Fixed: Added global middleware in server.js that validates all 36-char dashed path segments as UUID format before routes execute.

- [x] [LOW-SEC] **Webhook error stored in DB** — Fixed: Truncated `err.message` to 500 chars before persisting in `billing_events` table.

- [x] [LOW-SEC] **console.error bypasses structured logger** — Fixed: sowrfq.js and vendorvisits.js AI error handlers now use `logger.error` instead of `console.error`.

- [x] [LOW-SEC] **Safety PATCH pushes stray value to params** — `backend/src/routes/safety.js:136` — Fixed: Same fix as HIGH bug above.

- [x] [LOW-SEC] **Dev nginx config missing security headers** — Fixed: Added X-XSS-Protection, Permissions-Policy, and dev-permissive CSP to nginx.dev.conf.

- [x] [LOW-SEC] **Backend .gitignore missing .env exclusion** — Fixed: Added `.env`, `.env.local`, `.env.*.local`, `node_modules/`, `dist/`, `coverage/`, `.nyc_output/`.

- [x] [LOW-SEC] **HSTS missing preload directive** — Fixed: Added `preload` to HSTS header in nginx.conf.

- [x] [LOW-SEC] **Server error messages reflected to UI** — Fixed: API client interceptor now strips HTML tags and truncates error strings to 300 chars before they reach UI components.

- [x] [LOW-SEC] **console.error in production frontend** — Fixed: SOWDetail.jsx now uses `import.meta.env.DEV` guard. ErrorBoundary.jsx and main.jsx already had DEV guards.

- [x] [LOW-SEC] **CSV import lacks MIME type validation** — Fixed: Added MIME type allowlist check (`text/csv`, `text/plain`, `application/vnd.ms-excel`, `application/csv`) alongside extension check.

---

## General Audit

### Bugs

- [x] [HIGH] **Safety PATCH code bug** — `safety.js:136` — Fixed: Removed stray `params.push('updated_at = NOW()')` that pushed a SQL fragment as a parameter value. Only `sets.push(...)` is needed.

### Architecture / Code Quality

- [x] [MEDIUM] **Dynamic column interpolation pattern** — Fixed: Created `buildPatchSets(allowed, body, params)` helper in `config/db.js`. Refactored PATCH handlers in timelabor.js, changeorders.js, fieldreports.js, safety.js (2 handlers), training.js (2 handlers) to use the shared helper. Sort column interpolation in GET handlers is already safe via strict allowlist validation.

- [x] [MEDIUM] **Duplicate Pool creation in seed-demo.js** — Fixed: Replaced `new Pool()` with `require('../config/db')`. Now uses the shared pool with SSL, connection timeout, and pool sizing settings from `config/db.js`.

### Missing Tests

- [x] [LOW] **No test coverage for cross-tenant isolation** — Fixed: Added `tenancy.middleware.test.js` with 10 unit tests covering org isolation, org status checks, trial expiry enforcement, and cross-org verification.

- [x] [LOW] **No test for refresh token type rejection** — Fixed: Added test in `auth.middleware.test.js` verifying `authenticate` rejects tokens with `type: 'refresh'`. Also fixed 6 broken test assertions across auth, workorders, audit, and errorHandler test suites caused by previous security fixes.

---

<!-- STATUS
total: 63
completed: 63
critical_remaining: 0
high_remaining: 0
-->
