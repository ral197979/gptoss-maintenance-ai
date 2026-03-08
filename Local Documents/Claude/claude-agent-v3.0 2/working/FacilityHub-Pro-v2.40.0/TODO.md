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

- [ ] [MEDIUM-SEC] **No CSRF protection** — No CSRF token mechanism anywhere in the stack. `SameSite=Lax` in dev; no explicit token validation for state-changing operations.

- [x] [MEDIUM-SEC] **JWT payload contains PII** — `backend/src/middleware/auth.js` — Fixed: Access token now contains only `sub` (user ID) and `role`. Removed `name` and `email` from JWT payload.

- [x] [MEDIUM-SEC] **Role/permission info leaked in 403 responses** — `backend/src/middleware/auth.js` — Fixed: `requirePermission` returns only `{ error: 'Access denied' }`. `requireRole` returns only `{ error: 'Insufficient privileges' }`. No module/role/required details.

- [x] [MEDIUM-SEC] **API key scope info leaked in 403** — `backend/src/middleware/apiKeyAuth.js` — Fixed: Returns only `{ error: 'Insufficient API key scope' }`. No `required`/`granted` details.

- [ ] [MEDIUM-SEC] **SOW/RFQ AI endpoints return err.message** — `backend/src/routes/sowrfq.js:665-673`, `vendorvisits.js:472-486` — Internal error details in `ai_error` response field.

- [ ] [MEDIUM-SEC] **Billing error reveals DB column/table names** — `backend/src/routes/billing.js:96` — Error message includes `stripe_yearly_price_id` and `billing_plans`.

- [ ] [MEDIUM-SEC] **Audit log missing organization_id** — `backend/src/middleware/errorHandler.js:29-38` — `writeAuditLog` does not include org_id, breaking tenant-scoped audit queries.

- [ ] [MEDIUM-SEC] **Procurement line items missing org filter** — `backend/src/routes/procurement.js:42-43` — `po_line_items` query uses only PO ID, no organization_id.

- [ ] [MEDIUM-SEC] **Work order checklist items missing org filter** — `backend/src/routes/workorders.js:107-108,172-174` — Checklist insert/update lacks org_id.

- [ ] [MEDIUM-SEC] **Client portal token passed as query param** — `backend/src/routes/sx_combined.js:383` — Token in URL logged by servers, proxies, browser history.

- [ ] [MEDIUM-SEC] **No rate limiting on AI generation endpoints** — `sowrfq.js:546-674`, `vendorvisits.js:383-487` — Authenticated users can rapidly consume Anthropic API quota.

- [ ] [MEDIUM-SEC] **PATCH endpoints missing body validation** — `changeorders.js`, `fieldreports.js`, `safety.js`, `timelabor.js`, `vendorvisits.js`, `sowrfq.js`, `sx_combined.js` — No express-validator on PATCH handlers; rely solely on allowed-field filtering.

- [x] [MEDIUM-SEC] **No production guard on seed scripts** — Fixed: Both `seed.js` and `seed-demo.js` now refuse to run when `NODE_ENV=production`.

- [ ] [MEDIUM-SEC] **Password reset token logged in staging** — `backend/src/routes/auth.js:324-328` — Full reset URL (with raw token) logged in non-production.

- [ ] [MEDIUM-SEC] **Email template HTML injection** — `backend/src/config/email.js:86-101,129-134` — User-supplied `name`, item names interpolated into HTML without escaping.

- [ ] [MEDIUM-SEC] **Tenancy bypass when req.user is falsy** — `backend/src/middleware/tenancy.js:31-32` — `requireOrg` calls `next()` if `req.user` is missing instead of returning 401.

- [ ] [MEDIUM-SEC] **Alertmanager env var interpolation broken** — `observability/alertmanager/alertmanager.yml:4-7` — Alertmanager does not support `${VAR}` natively; SMTP credentials treated as literal strings.

- [ ] [MEDIUM-SEC] **Dev compose all-zeros MFA key** — `docker-compose.dev.yml:43` — Deterministic key for dev environment.

- [ ] [MEDIUM-SEC] **pgAdmin password defaults to "admin"** — `.env.example:26` — Users who copy .env.example get trivially guessable pgAdmin password.

- [ ] [MEDIUM-SEC] **Frontend Dockerfile runs nginx as root** — `frontend/Dockerfile:14-27` — No `USER` directive; container processes run as root.

- [ ] [MEDIUM-SEC] **npm audit uses continue-on-error** — `.github/workflows/security.yml:35,40` — Security workflow never blocks PRs, even on HIGH+ vulnerabilities.

- [ ] [MEDIUM-SEC] **Prometheus lifecycle API enabled without auth** — `docker-compose.yml:210` — `--web.enable-lifecycle` allows any container to shut down or reload Prometheus.

- [ ] [MEDIUM-SEC] **CD health check hits port 4000 directly** — `.github/workflows/cd.yml:132,221` — Probes backend directly instead of through nginx reverse proxy.

- [ ] [MEDIUM-SEC] **MFA token no client-side expiry** — `frontend/src/pages/Login/LoginPage.jsx:18,35` — MFA challenge token stored in React state indefinitely.

- [ ] [MEDIUM-SEC] **TOTP secret exposed in DOM** — `frontend/src/pages/Settings/MfaTab.jsx:37,149` — Secret rendered as plaintext without masking or unmount cleanup.

- [ ] [MEDIUM-SEC] **Password change does not revoke sessions** — `backend/src/routes/auth.js:383-423` — Unlike reset-password, change-password does not delete existing refresh tokens.

---

### LOW-SEC

- [ ] [LOW-SEC] **CORS missing X-API-Key in allowedHeaders** — `backend/src/server.js:85-90` — Browser-based API key auth via headers fails CORS preflight.

- [ ] [LOW-SEC] **trust proxy without deployment validation** — `backend/src/server.js:82` — `trust proxy` set to 1; spoofable X-Forwarded-For if deployed without reverse proxy.

- [ ] [LOW-SEC] **PM auto-trigger job lacks per-org processing** — `backend/src/config/jobs.js:75-87` — `LIMIT 100` across all orgs; one org can starve others.

- [ ] [LOW-SEC] **Route params not validated as UUID** — All backend route files — `:id` params used without `.isUUID()` validation.

- [ ] [LOW-SEC] **Webhook error stored in DB** — `backend/src/routes/billing.js:203-213` — `err.message` persisted in `billing_events` table.

- [ ] [LOW-SEC] **console.error bypasses structured logger** — `sowrfq.js:666`, `vendorvisits.js:474` — Errors not captured by log aggregation.

- [ ] [LOW-SEC] **Safety PATCH pushes stray value to params** — `backend/src/routes/safety.js:136` — Code bug: `params.push('updated_at = NOW()')` adds unused parameter.

- [ ] [LOW-SEC] **Dev nginx config missing security headers** — `frontend/nginx.dev.conf:15-17` — Missing CSP, X-XSS-Protection, Permissions-Policy.

- [ ] [LOW-SEC] **Backend .gitignore missing .env exclusion** — `backend/.gitignore` — Only excludes `logs/` and `.rotation-audit.json`.

- [ ] [LOW-SEC] **HSTS missing preload directive** — `frontend/nginx.conf:75` — First-time visitors vulnerable to SSL stripping.

- [ ] [LOW-SEC] **Server error messages reflected to UI** — Multiple frontend pages — Raw `err.response.data.error` shown to users.

- [ ] [LOW-SEC] **console.error in production frontend** — `ErrorBoundary.jsx:26`, `main.jsx:26`, `SOWDetail.jsx:112` — Stack traces in browser DevTools.

- [ ] [LOW-SEC] **CSV import lacks MIME type validation** — `frontend/src/components/shared/CsvImportModal.jsx:36-37` — Only checks file extension, not content type.

---

## General Audit

### Bugs

- [ ] [HIGH] **Safety PATCH code bug** — `safety.js:136` — `params.push('updated_at = NOW()')` pushes SQL fragment as a parameter value instead of adding to SET clause only. Produces incorrect query.

### Architecture / Code Quality

- [ ] [MEDIUM] **Dynamic column interpolation pattern** — `assets.js:39`, `workorders.js:49`, and many PATCH handlers — While allowlisted, brittle pattern of interpolating column names into SQL. Consider a helper function.

- [ ] [MEDIUM] **Duplicate Pool creation in seed-demo.js** — Creates its own `new Pool()` bypassing `config/db.js`, duplicating connection logic.

### Missing Tests

- [ ] [LOW] **No test coverage for cross-tenant isolation** — No integration tests verify that Org A cannot access Org B data.

- [ ] [LOW] **No test for refresh token type rejection** — No test verifies that refresh tokens are rejected by the `authenticate` middleware.

---

<!-- STATUS
total: 63
completed: 28
critical_remaining: 0
high_remaining: 0
-->
