# TODO — FacilityHub Pro v2.40.0

## Security Audit — 2026-03-08

---

### CRITICAL-SEC

- [ ] [CRITICAL-SEC] **SQL injection via cross-tenant API key access** — `apikeys.js:22-41,104-131` — Admin users can list/revoke API keys across organizations; GET and DELETE endpoints lack `organization_id` filter for admin branch. Direct cross-tenant data breach path.

- [ ] [CRITICAL-SEC] **Cross-tenant database metadata leak** — `admin.js:110-137` — `/admin/db-stats` queries `table_sizes`, `pg_stat_activity`, `pg_stat_user_tables` with no org_id filter. Any org admin sees system-wide database stats.

- [ ] [CRITICAL-SEC] **Vestigial localStorage refresh token read** — `frontend/src/components/layout/AppShell.jsx:335-340` — Session extend reads `localStorage.getItem('fh_refresh_token')` and sends it in the request body, contradicting the HttpOnly cookie migration (SEC-01). XSS can steal this token.

- [ ] [CRITICAL-SEC] **Hardcoded trivially-guessable passwords in seed data** — `backend/src/seed/seed.js:16-22` — Passwords like `admin123`, `tech123`, `mgr123` hardcoded in source; printed to console. If seed runs against staging/production, system is immediately compromised.

- [ ] [CRITICAL-SEC] **Hardcoded DB password fallback** — `backend/src/scripts/seed-demo.js:22` — `password: process.env.DB_PASSWORD || 'facilityhub_dev'` creates own Pool bypassing startup guards; hardcoded credential in source control.

- [ ] [CRITICAL-SEC] **Docker compose silent empty secrets** — `docker-compose.yml:30,66-67` — `JWT_SECRET` and `DB_PASSWORD` use `${VAR}` with no `:?` guard. If unset, Docker silently substitutes empty strings: empty JWT secret = trivially forgeable tokens, empty DB password = passwordless database.

- [ ] [CRITICAL-SEC] **Grafana default password "changeme"** — `docker-compose.yml:241` — `GF_SECURITY_ADMIN_PASSWORD: ${GRAFANA_PASSWORD:-changeme}` uses insecure default. Exposes dashboards with sensitive metrics.

---

### HIGH-SEC

- [ ] [HIGH-SEC] **Refresh token usable as access token** — `backend/src/middleware/auth.js:41-69,97-107` — Same `JWT_SECRET` for access and refresh tokens; `authenticate()` does not check `decoded.type !== 'refresh'`. Refresh token (7-day) can be used as access token, defeating 30-min expiry.

- [ ] [HIGH-SEC] **Import routes leak raw database errors** — `backend/src/routes/import.js:171-174,277-279,307` — `dbErr.message` returned directly to client in CSV import responses. Exposes table names, column names, constraint names, internal schema.

- [ ] [HIGH-SEC] **Client portal tokens stored as plaintext** — `backend/src/routes/sx_combined.js:348-353,385-388` — Portal tokens stored/compared as plaintext in DB. DB compromise exposes all tokens. Should be hashed like API keys (SHA-256).

- [ ] [HIGH-SEC] **Error handler leaks internal details for 4xx** — `backend/src/middleware/errorHandler.js:9,20-23` — For 4xx errors, raw `err.message` is always returned regardless of environment. Can leak table/column names, SQL fragments.

- [ ] [HIGH-SEC] **404 handler path disclosure** — `backend/src/middleware/errorHandler.js:65-67` — Full `req.originalUrl` reflected in 404 response, enabling path enumeration and leaking query params.

- [ ] [HIGH-SEC] **API key accepted via query parameter** — `backend/src/middleware/apiKeyAuth.js:35-37` — API keys in query params logged by morgan, proxies, CDNs, browser history. Plaintext key exposure in access logs.

- [ ] [HIGH-SEC] **Empty DB password fallback** — `backend/src/config/db.js:15` — `password: process.env.DB_PASSWORD || ''` allows passwordless connection in non-production environments.

- [ ] [HIGH-SEC] **Deterministic all-zeros MFA encryption key** — `backend/src/config/crypto.js:29-32` — Dev/test fallback uses `Buffer.from('0'.repeat(64), 'hex')`. Any MFA secrets encrypted with this are trivially decryptable.

- [ ] [HIGH-SEC] **Shared demo password** — `backend/src/scripts/seed-demo.js:61` — Single password `Demo1234!` for all 6 demo users across all roles. Committed to source control.

- [ ] [HIGH-SEC] **Redis has no authentication** — `docker-compose.yml:152` — No `--requirepass` flag. Any container on internal network gets unrestricted Redis access; enables rate-limit bypass.

- [ ] [HIGH-SEC] **CSP allows 'unsafe-inline' for script-src** — `frontend/nginx.conf:87-88` — Completely negates XSS protection from CSP.

- [ ] [HIGH-SEC] **Security headers dropped in static/health locations** — `frontend/nginx.conf:116-127` — nginx `add_header` inheritance: static asset and health locations lose all security headers (HSTS, CSP, X-Frame-Options, etc.).

- [ ] [HIGH-SEC] **Backup dumps not encrypted** — `scripts/backup-db.sh:21,23-28` — Database backups contain PII, credentials, MFA secrets; stored unencrypted.

- [ ] [HIGH-SEC] **Backup script exposes password via PGPASSWORD** — `scripts/backup-db.sh:23` — Visible via `/proc/<pid>/environ`.

- [ ] [HIGH-SEC] **CD pipeline shell injection** — `.github/workflows/cd.yml:118-119,210-211` — `${{ needs.docker-build.outputs.image_tag }}` injected unquoted into SSH shell script; crafted tag/branch name enables command injection on deploy target.

- [ ] [HIGH-SEC] **Frontend vestigial localStorage read (revoke sessions)** — `frontend/src/pages/Settings/SettingsPage.jsx:383` — `localStorage.getItem('fh_refresh_token')` passed to `revokeAll()` (ignored arg, but signals old pattern).

- [ ] [HIGH-SEC] **Open redirect via billing URLs** — `frontend/src/pages/Settings/SettingsPage.jsx:296,306` — `window.location.href = data.url` without validating domain. Server compromise or MITM redirects user to malicious site.

---

### MEDIUM-SEC

- [ ] [MEDIUM-SEC] **No CSRF protection** — No CSRF token mechanism anywhere in the stack. `SameSite=Lax` in dev; no explicit token validation for state-changing operations.

- [ ] [MEDIUM-SEC] **JWT payload contains PII** — `backend/src/middleware/auth.js:97-101` — Access token includes `name` and `email` in base64-encoded (not encrypted) payload.

- [ ] [MEDIUM-SEC] **Role/permission info leaked in 403 responses** — `backend/src/middleware/auth.js:78-82,90` — Returns `module`, `role`, `required` roles. Aids privilege escalation.

- [ ] [MEDIUM-SEC] **API key scope info leaked in 403** — `backend/src/middleware/apiKeyAuth.js:119-123` — Returns `required` and `granted` scopes.

- [ ] [MEDIUM-SEC] **SOW/RFQ AI endpoints return err.message** — `backend/src/routes/sowrfq.js:665-673`, `vendorvisits.js:472-486` — Internal error details in `ai_error` response field.

- [ ] [MEDIUM-SEC] **Billing error reveals DB column/table names** — `backend/src/routes/billing.js:96` — Error message includes `stripe_yearly_price_id` and `billing_plans`.

- [ ] [MEDIUM-SEC] **Audit log missing organization_id** — `backend/src/middleware/errorHandler.js:29-38` — `writeAuditLog` does not include org_id, breaking tenant-scoped audit queries.

- [ ] [MEDIUM-SEC] **Procurement line items missing org filter** — `backend/src/routes/procurement.js:42-43` — `po_line_items` query uses only PO ID, no organization_id.

- [ ] [MEDIUM-SEC] **Work order checklist items missing org filter** — `backend/src/routes/workorders.js:107-108,172-174` — Checklist insert/update lacks org_id.

- [ ] [MEDIUM-SEC] **Client portal token passed as query param** — `backend/src/routes/sx_combined.js:383` — Token in URL logged by servers, proxies, browser history.

- [ ] [MEDIUM-SEC] **No rate limiting on AI generation endpoints** — `sowrfq.js:546-674`, `vendorvisits.js:383-487` — Authenticated users can rapidly consume Anthropic API quota.

- [ ] [MEDIUM-SEC] **PATCH endpoints missing body validation** — `changeorders.js`, `fieldreports.js`, `safety.js`, `timelabor.js`, `vendorvisits.js`, `sowrfq.js`, `sx_combined.js` — No express-validator on PATCH handlers; rely solely on allowed-field filtering.

- [ ] [MEDIUM-SEC] **No production guard on seed scripts** — `seed.js`, `seed-demo.js` — Neither checks `NODE_ENV`. `seed-demo.js --wipe` runs `TRUNCATE CASCADE` on all tables with no env guard.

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
completed: 0
critical_remaining: 7
high_remaining: 17
-->
