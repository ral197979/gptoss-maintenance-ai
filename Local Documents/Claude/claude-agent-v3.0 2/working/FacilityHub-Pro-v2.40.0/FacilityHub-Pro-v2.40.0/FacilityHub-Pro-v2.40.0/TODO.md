# Security Audit Findings

## CRITICAL

- [ ] [CRITICAL-SEC] Deterministic all-zeros MFA encryption key in non-production allows trivial decryption of all stored MFA secrets — backend/src/config/crypto.js:32
- [ ] [CRITICAL-SEC] Hardcoded weak seed passwords (admin123, tech123, mgr123, view123) with ON CONFLICT DO UPDATE that overwrites existing credentials if re-run — backend/src/seed/seed.js:16-19
- [ ] [CRITICAL-SEC] Demo seed shares single password (Demo1234!) across all users; `--wipe` flag TRUNCATEs all tables including audit_log with no NODE_ENV guard — backend/src/scripts/seed-demo.js:35-61
- [ ] [CRITICAL-SEC] Hardcoded database password fallback `facilityhub_dev` in seed-demo.js bypasses guarded config/db.js — backend/src/scripts/seed-demo.js:22
- [ ] [CRITICAL-SEC] Empty string fallback for DB_PASSWORD allows passwordless database connections in dev — backend/src/config/db.js:15
- [ ] [CRITICAL-SEC] Admin db-stats endpoint queries pg_stat_activity, pg_settings, pg_stat_user_tables with zero tenant filtering — any admin sees full DB infrastructure cross-org — backend/src/routes/admin.js:110-137
- [ ] [CRITICAL-SEC] API key admin deletion missing organization_id scoping — admin from Org A can revoke keys in Org B via IDOR — backend/src/routes/apikeys.js:107-117
- [ ] [CRITICAL-SEC] API key admin listing missing organization_id scoping — admin can enumerate keys, names, scopes, owner emails across orgs — backend/src/routes/apikeys.js:23-37
- [ ] [CRITICAL-SEC] PO line items query runs without org_id check in parallel with PO ownership check — cross-tenant data may be returned before 404 guard — backend/src/routes/procurement.js:41-47
- [ ] [CRITICAL-SEC] Raw database error messages (dbErr.message) returned to client in CSV import — leaks schema, table names, constraint names — backend/src/routes/import.js:172,278
- [ ] [CRITICAL-SEC] Unauthenticated client portal /view endpoint with token in query string, no rate limiting, no constant-time comparison — backend/src/routes/sx_combined.js:381-407

## HIGH

- [ ] [HIGH-SEC] JWT token type confusion: refresh token (7-day) usable as access token because authenticate() never checks `type` claim — backend/src/middleware/auth.js:48,97-108
- [ ] [HIGH-SEC] Email password-reset template interpolates user `name` directly into HTML without escaping — stored XSS in email clients — backend/src/config/email.js:87
- [ ] [HIGH-SEC] Low-stock alert email interpolates inventory item names into HTML without escaping — stored XSS in email — backend/src/config/email.js:131
- [ ] [HIGH-SEC] API key accepted via query parameter `?api_key=` — logged in plaintext by morgan combined format — backend/src/middleware/apiKeyAuth.js:37
- [ ] [HIGH-SEC] requireOrg middleware silently calls next() when req.user is undefined — bypasses tenant isolation if authenticate not called first — backend/src/middleware/tenancy.js:32
- [ ] [HIGH-SEC] requireMfaForAdmins and requireOrg applied at app level on /api without prior authenticate — both silently pass when req.user absent — backend/src/server.js:319
- [ ] [HIGH-SEC] `trust proxy` set to 1 — X-Forwarded-For spoofable if not behind exactly one proxy, poisoning rate limiting and audit logs — backend/src/server.js:82
- [ ] [HIGH-SEC] Access token JWT payload contains PII (name, email) — base64-decodable by any token bearer — backend/src/middleware/auth.js:98
- [ ] [HIGH-SEC] Seed script ON CONFLICT DO UPDATE resets existing user roles and names when re-run — backend/src/seed/seed.js:28-29
- [ ] [HIGH-SEC] No rate limiting on POST /auth/login — only per-account lockout, no IP-level throttle for credential stuffing — backend/src/routes/auth.js:41
- [ ] [HIGH-SEC] No rate limiting on POST /auth/forgot-password — email spam, quota exhaustion, timing enumeration — backend/src/routes/auth.js:285
- [ ] [HIGH-SEC] No rate limiting on POST /auth/reset-password — backend/src/routes/auth.js:335
- [ ] [HIGH-SEC] No rate limiting on POST /mfa/validate — unauthenticated endpoint, 6-digit TOTP brute-forceable within 5-min token window — backend/src/routes/mfa.js:128
- [ ] [HIGH-SEC] MFA validate uses SELECT * FROM users — pulls password_hash, mfa_secret, mfa_backup_codes into memory and passes to generateTokens — backend/src/routes/mfa.js:138
- [ ] [HIGH-SEC] Compliance report uses requirePermission('assets') instead of requirePermission('compliance') — wrong RBAC gate — backend/src/routes/reports.js:346
- [ ] [HIGH-SEC] Billing checkout reflects user-supplied `plan` param in error and leaks DB column name (stripe_yearly_price_id) — backend/src/routes/billing.js:96
- [ ] [HIGH-SEC] Client portal token stored in plaintext in database — if DB compromised, all tokens immediately usable — backend/src/routes/sx_combined.js:348-354
- [ ] [HIGH-SEC] Portal tokens listing returns SELECT * including plaintext token — should only show at creation time — backend/src/routes/sx_combined.js:331-338
- [ ] [HIGH-SEC] AI SOW generation error leaks raw err.message (Anthropic API errors, network errors) to client via ai_error field — backend/src/routes/sowrfq.js:666-673
- [ ] [HIGH-SEC] Safety PATCH params array poisoned: `params.push('updated_at = NOW()')` pushes string into params, corrupting SQL parameter indexing — backend/src/routes/safety.js:136-139
- [ ] [HIGH-SEC] Dead localStorage `fh_refresh_token` read in AppShell extend-session handler — regression vector for insecure token storage — frontend/src/components/layout/AppShell.jsx:335-339
- [ ] [HIGH-SEC] Residual localStorage `fh_refresh_token` read in SettingsPage revokeAll — incomplete SEC-01 cleanup — frontend/src/pages/Settings/SettingsPage.jsx:383
- [ ] [HIGH-SEC] Reset password token in URL query param leaked via error telemetry (window.location.href) to /api/frontend-errors — frontend/src/pages/Login/ResetPasswordPage.jsx:30 + frontend/src/main.jsx:21
- [ ] [HIGH-SEC] Error telemetry sends full URL, stack traces, navigator.userAgent to unauthenticated POST endpoint without sanitization — frontend/src/main.jsx:15-36
- [ ] [HIGH-SEC] Service worker caches API responses (work orders, vendor bids, safety incidents) with 5-min stale window — not user-gated, persists after logout on shared computers — frontend/public/sw.js:57-58
- [ ] [HIGH-SEC] Client portal token exposed in DOM (reveal toggle) and embedded in `<a href>` — XSS elsewhere can exfiltrate all tokens — frontend/src/pages/ClientPortal/ClientPortalPage.jsx:44
- [ ] [HIGH-SEC] IoT alert thresholds including alert email stored in plaintext localStorage — XSS-exfiltrable — frontend/src/pages/IoT/IoTPage.jsx:213-223
- [ ] [HIGH-SEC] Inventory usage logs (quantities, reasons, WO refs) stored in plaintext localStorage — XSS-exfiltrable — frontend/src/pages/Inventory/InventoryPage.jsx:168-185
- [ ] [HIGH-SEC] React useState called inside .map() in SOWDetail — Rules of Hooks violation causes data corruption when section count changes — frontend/src/pages/SOWRFQ/SOWDetail.jsx:335

## MEDIUM

- [ ] [MEDIUM-SEC] 404 handler reflects full req.method and req.originalUrl — aids endpoint enumeration — backend/src/middleware/errorHandler.js:66
- [ ] [MEDIUM-SEC] Error handler exposes err.message in `detail` field when NODE_ENV !== 'production' (includes staging) — backend/src/middleware/errorHandler.js:22
- [ ] [MEDIUM-SEC] requirePermission 403 response leaks user's current role — backend/src/middleware/auth.js:80-81
- [ ] [MEDIUM-SEC] requireRole 403 response leaks both required roles and actual user role — backend/src/middleware/auth.js:90
- [ ] [MEDIUM-SEC] requireApiScope 403 response leaks all granted scopes of the API key — backend/src/middleware/apiKeyAuth.js:121-122
- [ ] [MEDIUM-SEC] /metrics endpoint unprotected in non-production — exposes request counts, error rates, memory usage, version — backend/src/server.js:223-228
- [ ] [MEDIUM-SEC] METRICS_TOKEN comparison uses plain !== (timing-attackable) instead of crypto.timingSafeEqual — backend/src/server.js:231
- [ ] [MEDIUM-SEC] DB_SSL_REJECT_UNAUTH=false disables SSL certificate verification, allowing MITM on database connection — backend/src/config/db.js:19
- [ ] [MEDIUM-SEC] Frontend error POST /api/frontend-errors logs unsanitized user input (log injection, ANSI escape) — unauthenticated — backend/src/server.js:299-302
- [ ] [MEDIUM-SEC] OpenTelemetry initialized before dotenv.config() — OTEL_ENABLED and endpoint from .env ignored — backend/src/server.js:1-6
- [ ] [MEDIUM-SEC] CORS origin defaults to localhost:5173 if CORS_ORIGIN unset in production — backend/src/server.js:86
- [ ] [MEDIUM-SEC] Dynamic SQL column names from user input in PATCH routes — allowlisted but fragile interpolation pattern — backend/src/routes/calendar.js:152-156 (and assets.js, combined.js, extended.js, workorders.js, procurement.js)
- [ ] [MEDIUM-SEC] Preferences endpoint accepts arbitrary JSON without value size limits — storage exhaustion — backend/src/routes/preferences.js:24-44
- [ ] [MEDIUM-SEC] Missing write-role RBAC on calendar create/update/delete — any user with calendar read permission can modify — backend/src/routes/calendar.js:117,139,164
- [ ] [MEDIUM-SEC] Missing write-role RBAC on inventory create/update/delete — backend/src/routes/combined.js:58,80,103
- [ ] [MEDIUM-SEC] Missing write-role RBAC on vendor create/update/delete — backend/src/routes/combined.js:147,164,184
- [ ] [MEDIUM-SEC] Missing write-role RBAC on service request create/update/delete/convert — backend/src/routes/combined.js:223,238,256,264
- [ ] [MEDIUM-SEC] Missing write-role RBAC on warranty create/update/delete — backend/src/routes/extended.js:129,149,168
- [ ] [MEDIUM-SEC] Missing write-role RBAC on lease create/update/delete (financial data) — backend/src/routes/extended.js:195,219,240
- [ ] [MEDIUM-SEC] Missing write-role RBAC on capital project create/update/delete (budget data) — backend/src/routes/extended.js:267,287,309
- [ ] [MEDIUM-SEC] Missing write-role RBAC on IoT device update (thresholds, status) — backend/src/routes/extended.js:74
- [ ] [MEDIUM-SEC] Missing write-role RBAC on PM schedule create/update/delete/trigger — backend/src/routes/pmschedules.js:47,77,99,107
- [ ] [MEDIUM-SEC] User creation missing seat limit enforcement — requireSeatAvailable never applied despite code comment — backend/src/routes/combined.js:472-484
- [ ] [MEDIUM-SEC] Buildings GET returns all rows without pagination — backend/src/routes/combined.js:406-411
- [ ] [MEDIUM-SEC] Users GET returns all rows without pagination — backend/src/routes/combined.js:461-469
- [ ] [MEDIUM-SEC] Compliance report query has no LIMIT — unbounded memory for large datasets, DoS vector — backend/src/routes/reports.js:348-355
- [ ] [MEDIUM-SEC] Asset PATCH allows building_id update without verifying target building belongs to same org — backend/src/routes/assets.js:119
- [ ] [MEDIUM-SEC] Multiple PATCH routes accept FK updates (assigned_to_id, building_id, vendor_id, asset_id) without org validation — backend/src/routes/combined.js, extended.js, procurement.js (multiple lines)
- [ ] [MEDIUM-SEC] Reset URL (with raw token) logged in non-production environments — backend/src/routes/auth.js:324-328
- [ ] [MEDIUM-SEC] Key checkout accepts any user_id UUID without verifying target user belongs to same org — backend/src/routes/combined.js:365-376
- [ ] [MEDIUM-SEC] Search endpoint missing RBAC permission checks — any authenticated user can search all entity types — backend/src/routes/search.js:11
- [ ] [MEDIUM-SEC] Change order PATCH missing validation — status, reason, monetary values can be set to arbitrary strings — backend/src/routes/changeorders.js:112-131
- [ ] [MEDIUM-SEC] Change order POST cross-tenant reference via work_order_id, asset_id (no org check) — backend/src/routes/changeorders.js:94-106
- [ ] [MEDIUM-SEC] Field reports PATCH missing validation — type, status bypass enum constraints from POST — backend/src/routes/fieldreports.js:111-126
- [ ] [MEDIUM-SEC] Field reports cross-tenant FK references (work_order_id, asset_id, building_id) — backend/src/routes/fieldreports.js:80-90
- [ ] [MEDIUM-SEC] Safety incidents PATCH missing all input validation — severity, category, status accept arbitrary values — backend/src/routes/safety.js:124-143
- [ ] [MEDIUM-SEC] Safety corrective action POST missing ownership check on incident_id — backend/src/routes/safety.js:147-157
- [ ] [MEDIUM-SEC] SOW/RFQ PATCH missing validation on financial/status fields (awarded_value, status, dates) — backend/src/routes/sowrfq.js:279-320
- [ ] [MEDIUM-SEC] SOW/RFQ responses POST missing validation on bid_amount, line items (no length limit, no content validation) — backend/src/routes/sowrfq.js:401-455
- [ ] [MEDIUM-SEC] SOW/RFQ sections PATCH lacks content length validation — arbitrarily large content strings — backend/src/routes/sowrfq.js:334-352
- [ ] [MEDIUM-SEC] SOW/RFQ POST missing cross-tenant FK validation (asset_id, work_order_id, vendor_id, etc.) — backend/src/routes/sowrfq.js:210-246
- [ ] [MEDIUM-SEC] No rate limiting on AI generation endpoint — unlimited Anthropic API calls, cost abuse — backend/src/routes/sowrfq.js:546
- [ ] [MEDIUM-SEC] Integration config stores arbitrary unvalidated JSON — potentially sensitive API keys unencrypted — backend/src/routes/sx_combined.js:266-278
- [ ] [MEDIUM-SEC] Work order POST/PATCH accepts asset_id, building_id, assigned_to_id without org validation — backend/src/routes/workorders.js:94-101
- [ ] [MEDIUM-SEC] Work order checklist array has no length limit or task content validation — backend/src/routes/workorders.js:104-110
- [ ] [MEDIUM-SEC] Client portal token passed as URL query parameter (server logs, browser history, Referer leak) — frontend/src/api/client.js:424
- [ ] [MEDIUM-SEC] MFA secret displayed in cleartext in DOM with no auto-clear timeout — frontend/src/pages/Settings/MfaTab.jsx:37,149
- [ ] [MEDIUM-SEC] Backup codes displayed in DOM grid with no auto-clear timer — frontend/src/pages/Settings/MfaTab.jsx:38,114-119
- [ ] [MEDIUM-SEC] New API key displayed in DOM indefinitely without auto-dismiss timeout — frontend/src/pages/Settings/SettingsPage.jsx:234,786-808
- [ ] [MEDIUM-SEC] No CSRF token mechanism — relies solely on SameSite cookie attribute — frontend/src/api/client.js:31-36
- [ ] [MEDIUM-SEC] Missing Content-Security-Policy header/meta tag — no CSP configured anywhere — frontend (global)
- [ ] [MEDIUM-SEC] Race condition in auth init — useEffect with no abort controller, stale state on slow networks — frontend/src/context/authStore.js:20-28
- [ ] [MEDIUM-SEC] Open redirect via billing checkout/portal URLs — window.location.href set to server-provided URL without origin validation — frontend/src/pages/Settings/SettingsPage.jsx:296,306
- [ ] [MEDIUM-SEC] Service worker push notification handler navigates to attacker-controlled URL without origin validation — frontend/public/sw.js:166-188
- [ ] [MEDIUM-SEC] SOW editMeta sends entire server response object back (mass assignment risk) — frontend/src/pages/SOWRFQ/SOWDetail.jsx:463
- [ ] [MEDIUM-SEC] Service worker CDN origin match uses overly broad `hostname.includes('fonts.')` — frontend/public/sw.js:54
- [ ] [MEDIUM-SEC] CSV export vulnerable to formula injection — values starting with =, +, -, @ execute in Excel — frontend/src/pages/Inventory/InventoryPage.jsx:337-346 (and CompliancePage, LeasesPage, CapitalPlanPage, ProcurementPage)
- [ ] [MEDIUM-SEC] Webhook endpoint URL not validated for SSRF-prone schemes (file://, localhost, internal IPs) — frontend/src/pages/Integrations/IntegrationsPage.jsx:228
- [ ] [MEDIUM-SEC] Safety incident data (OSHA-reportable injuries, root causes) loaded to client state with no role-based field filtering — frontend/src/pages/Safety/SafetyPage.jsx:55-62
- [ ] [MEDIUM-SEC] RFQ bid financial data (amounts, scores) visible to all users with SOW access — no procurement-role gating — frontend/src/pages/SOWRFQ/SOWDetail.jsx:521-560
- [ ] [MEDIUM-SEC] Server error messages rendered in UI toasts — may leak SQL errors, table names, internal paths — frontend/src/pages/Login/LoginPage.jsx:40, CsvImportModal.jsx:69 (and multiple other pages)

## LOW

- [ ] [LOW-SEC] Sort column interpolated in SQL via template literal — allowlisted but fragile pattern — backend/src/routes/assets.js:34-39, workorders.js:49
- [ ] [LOW-SEC] Billing plans endpoint completely unauthenticated, no rate limiting — backend/src/routes/billing.js:43-51
- [ ] [LOW-SEC] Import template endpoint missing writeRoles RBAC — viewers can download schema templates — backend/src/routes/import.js:73
- [ ] [LOW-SEC] Warranty POST missing start_date validation — backend/src/routes/extended.js:129-143
- [ ] [LOW-SEC] Lease POST missing start_date validation — backend/src/routes/extended.js:195-213
- [ ] [LOW-SEC] Capital projects POST missing status enum validation — backend/src/routes/extended.js:267-278
- [ ] [LOW-SEC] Inventory POST missing length validation on description, category, manufacturer, location, supplier — backend/src/routes/combined.js:49-56
- [ ] [LOW-SEC] Compliance PATCH status values inconsistent with calendar query (in-progress vs in_progress) — backend/src/routes/combined.js:319
- [ ] [LOW-SEC] Search returns vendor email as subtitle — leaks contact info regardless of vendor permissions — backend/src/routes/search.js:33-37
- [ ] [LOW-SEC] No rate limiting on search (5 parallel queries per request) — backend/src/routes/search.js:11
- [ ] [LOW-SEC] express.json body parser allows 10MB payloads — memory exhaustion risk under concurrent requests — backend/src/server.js:167
- [ ] [LOW-SEC] Health check /health leaks app version and database connectivity status — unauthenticated — backend/src/server.js:209
- [ ] [LOW-SEC] Seed credentials printed to stdout — captured by container logging services — backend/src/seed/seed.js:261-265
- [ ] [LOW-SEC] API key lastUsedAt update silently swallows errors — backend/src/middleware/apiKeyAuth.js:79
- [ ] [LOW-SEC] No rate limiting on PDF generation endpoints — CPU-intensive PDFKit, DoS vector — backend/src/routes/reports.js:128,215,279,346
- [ ] [LOW-SEC] Session expiry timer is client-side only — no correlation with actual server token expiry — frontend/src/components/layout/AppShell.jsx:235-245
- [ ] [LOW-SEC] Technology stack versions (Node 20, Express 4, PostgreSQL 16, React 18.3) exposed in Dashboard and Settings UI — frontend/src/pages/Dashboard/Dashboard.jsx:374-377, Settings/SettingsPage.jsx:520-524
- [ ] [LOW-SEC] __APP_VERSION__ fallback shows 2.65.0 instead of actual 2.40.0 — visible on login page to unauthenticated users — frontend/src/pages/Login/LoginPage.jsx:131
- [ ] [LOW-SEC] ErrorBoundary shows error.toString() and componentStack in dev mode — frontend/src/components/shared/ErrorBoundary.jsx:53-62
- [ ] [LOW-SEC] CSV import only validates file extension (.csv) not MIME type or content — frontend/src/components/shared/CsvImportModal.jsx:36-37
- [ ] [LOW-SEC] Service worker version placeholder __SW_VERSION__ may not be replaced in dev builds — frontend/public/sw.js:11
- [ ] [LOW-SEC] Missing client-side validation on financial/numeric fields (negative costs, no bounds) across multiple pages — frontend/src/pages/Leases/LeasesPage.jsx:225, CapitalPlanPage.jsx:201, ProcurementPage.jsx:374

---

# General Issues (to be filled in next iteration)

<!-- STATUS
total: 123
completed: 0
critical_remaining: 11
high_remaining: 29
medium_remaining: 61
low_remaining: 22
-->
