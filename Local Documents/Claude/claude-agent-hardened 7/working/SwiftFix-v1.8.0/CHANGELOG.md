# Changelog

## [1.29.0] — 2026-03-04

### Security
- **oauth.js** — 4 `showSocialError(e.message)` info leakage calls replaced with generic error messages (Google, Facebook, Apple login + unlink)
- **video-call.js** — `err.message` in WebRTC error toast replaced with generic message
- **index.js** — 2 `showToast(e.message)` info leakage calls in login/register replaced with generic messages
- **booking.js** — `e.message` in payment setup toast replaced with generic message
- **owner-kpi.js** — 2 `e.message` leaks (connection toast, API error banner) replaced with generic messages
- **analytics.js** — `err.message` in API error banner replaced with generic message
- **payout-management.html** — 2 `showToast(e.message)` info leakage calls replaced with generic messages
- **card-payment.html** — `e.message` in payment error toast replaced with generic message
- **fleet.py** — Added `@require_auth` to dashboard + 3 report routes (compliance, fuel-analysis, utilization) — were publicly accessible
- **inventory.py** — Added `@require_auth` to dashboard + 2 report routes (low-stock, valuation) — were publicly accessible
- **staffing.py** — Added `@require_auth` to stats route — was publicly accessible

### Fixed
- **inventory-management.html** — `apiFetch()` now includes `Authorization: Bearer` header — was sending unauthenticated requests
- **fleet-management.html** — `apiFetch()` now includes `Authorization: Bearer` header — was sending unauthenticated requests

## [1.28.0] — 2026-03-04

### Critical
- **owner-kpi.js** — Removed duplicate file content (lines 388-769 were exact copy of 1-386) — `const` redeclaration caused SyntaxError that completely crashed the KPI dashboard

### Security
- **owner-kpi.js** — XSS: `r.status`, health status values, `d.date` now escaped with `h()` before innerHTML injection
- **customer-dashboard.js** — XSS: `b.service_type` in 2 onclick URL attributes now uses `encodeURIComponent()` instead of raw injection
- **index.js** — XSS: `s.icon` (3), `s.subcategory`/`s.category` (4) now escaped with `h()` before innerHTML injection
- **config.py** — Replaced hardcoded `'desktop-secret-key-change-in-production'` fallback with `os.urandom(32).hex()` for safe random generation

## [1.27.0] — 2026-03-04

### Critical
- **providers_enhanced.py** — Fixed NameError in `get_provider_profile()` — undefined `current_provider` variable crashed every GET /api/providers/profile request

### Security
- **providers_enhanced.py** — Added missing `@require_auth` decorator to `stripe_connect_onboard()` and `stripe_connect_status()` routes
- **provider-dashboard.js** — Fixed XSS: `customer_name`, `location` (innerHTML) and `customer_phone` (onclick) now escaped with `h()` function
- **auth.py** — 4 `ValidationError(str(e))` info leakage instances replaced with generic messages
- **services.py** — 5 `ValidationError(str(e))` info leakage instances replaced with generic messages
- **assets.py** — 6 `ValidationError(str(e))` info leakage instances replaced with generic messages
- **ads.py** — 2 `ValidationError(str(e))` info leakage instances replaced with generic messages
- **paymongo.py** — 3 `details: resp` removed — raw PayMongo API error body no longer returned to clients
- **calendar.py** — `_cal_request()` helper `str(exc)` replaced with generic error message
- **errors.py** — Global `ValueError` handler no longer sends raw `str(error)` to clients

### Fixed
- **admin.py** — Required field validation on promo code creation (code, discount_type, discount_value) and notification sending (title, message)
- **dispatch.py** — Unguarded `float()` on `base_fare` and `urgency_multiplier` in `create_trip` now wrapped in try/except
- **reviews.py** — Unguarded `int()` pagination params (page, per_page) in `get_provider_reviews` now wrapped in try/except
- **monetization.py** — `Decimal(str(None))` crash in `calculate_commission` fixed with required field check; missing `db.session.rollback()` added to `track_featured_listing`

## [1.26.0] — 2026-03-04

### Fixed
- **fleet.py** — Required field validation on 7 POST/PUT endpoints (create vehicle/driver/maintenance/fuel_log/trip/inspection + update_vehicle_status) — prevents KeyError 500s on missing fields
- **inventory.py** — Required field validation on 4 endpoints (create category/supplier/item + update PO status) — prevents KeyError 500s
- **inventory.py** — 7 unguarded db.session.commit() (adjust_stock, create/update/receive PO, create/update/finalize stocktake) now wrapped in try/except with rollback
- **staffing.py** — Required field validation on 3 endpoints (create_worker 5 fields, create_booking 5 fields + datetime.strptime ValueError, create_review 2 fields) — prevents KeyError and ValueError 500s
- **dispatch.py** — 5 unguarded int()/float() conversions (presence stale_seconds/limit, ops_logs limit, surge-observe signal/lat/lng) now wrapped in try/except
- **calendar.py** — 3 unguarded int() conversions (duration_minutes in google/outlook/provider sync endpoints) now wrapped in try/except
- **features.py** — 1 unguarded int() conversion (notifications limit) now wrapped in try/except

## [1.25.0] — 2026-03-04

### Fixed
- **dispatch.py** — 12 unguarded db.session.commit() (presence, trip create/cancel, offer accept/decline/expire, arrived, start, complete, ops cell, surge) now wrapped in try/except with rollback
- **staffing.py** — 8 unguarded db.session.commit() (categories init, worker create/update, booking create/status, review, v1 booking create/cancel) now wrapped in try/except with rollback
- **paymongo.py** — 5 unguarded db.session.commit() (source payment, card intent, payment return success/fail, refund) now wrapped in try/except with rollback
- **oauth.py** — 4 unguarded db.session.commit() (social login find/create user, email link, provider unlink) now wrapped in try/except with rollback
- **disputes.py** — 4 unguarded db.session.commit() (raise, review, resolve, dismiss) now wrapped in try/except with rollback
- **push.py** — 3 unguarded db.session.commit() (unsubscribe, send push expired cleanup, broadcast expired cleanup) now wrapped in try/except with rollback
- **monetization.py** — 2 unguarded db.session.commit() (cancel_membership, upgrade_subscription) now wrapped in try/except with rollback

## [1.24.0] — 2026-03-04

### Fixed
- **calendar.py** — 3 unguarded db.session.commit/delete (google disconnect, google callback, outlook disconnect) now wrapped in try/except with rollback
- **inventory.py** — 9 unguarded db.session.commit/delete/add (category CRUD, supplier CRUD, item CRUD) now wrapped in try/except with rollback
- **fleet.py** — 17 unguarded db.session.commit/delete/add (vehicle, driver, maintenance, fuel, trip, inspection CRUD) now wrapped in try/except with rollback
- **fleet.py** — 4 unguarded int() pagination params (fuel logs, trip logs page/per_page) now wrapped in try/except
- **retention_routes.py** — 1 unguarded db.session.delete/commit (delete_policy) now wrapped in try/except with rollback
- **payments.py** — 1 unguarded db.session.commit (set_default_card) now wrapped in try/except with rollback
- **ProviderLocationSender.jsx** — removed debug console.log() leaking location update data to browser console

## [1.23.0] — 2026-03-04

### Security
- **S-30:** Fixed last 2 `str(e)` info leakage instances: health.py Celery health check endpoint exposed raw exception string; push.py test endpoint returned internal WebPushException details. Both replaced with generic error messages.

### Notes
- Full security audit confirmed: file upload validation (magic bytes), password hashing (werkzeug/PBKDF2), JWT expiry (1h access/30d refresh with blacklist), Stripe webhook HMAC verification, and PayMongo webhook HMAC-SHA256 verification all properly implemented.

## [1.22.0] — 2026-03-04

### Security
- **S-29:** Fixed remaining `str(e)` info leakage in disputes.py (1 refund failure f-string), monetization.py (2 Stripe StripeError f-strings), and two_factor.py (5 ValueError/exception responses across confirm, verify, disable, regenerate, and init endpoints). All replaced with generic error messages.

### Fixed
- **audit_routes.py int ValueError:** `int(hours)` and `int(batch_size)` params could raise ValueError on malformed input. Wrapped in try/except returning 400.

## [1.21.0] — 2026-03-04

### Security
- **S-28:** Fixed information leakage via `str(e)` in error responses across 13 route files (86 instances total). Raw exception strings — which can expose internal file paths, SQL syntax, module names, and stack trace fragments — were replaced with generic error messages. Server-side logging of full exceptions is preserved where logger calls already existed.
- **Files fixed:** v24_routes.py (29), payments.py (13), tracking_routes.py (9), booking_inventory.py (8), reviews.py (6), oauth.py (6), notifications_enhanced.py (4), providers_enhanced.py (4), regional_pricing.py (3), paymongo.py (2), search.py (1), push.py (1), calendar.py (1)

## [1.20.0] — 2026-03-04

### Fixed
- **staffing.py null-safety:** 5 `request.get_json()` calls could return None. Added `or {}` guard.
- **staffing.py numeric validation:** `hourly_rate`, `daily_rate`, `years_experience` passed directly to model without type validation. Added float()/int() with try/except returning 400.
- **reviews.py null-safety:** 3 `request.get_json()` calls could return None. Added `or {}` guard.
- **providers_enhanced.py null-safety:** 4 `request.get_json()` calls could return None. Added `or {}` guard.
- **navigation.py null-safety:** 1 `request.get_json()` call could return None. Added `or {}` guard.
- **features.py null-safety:** 2 `request.get_json()` calls could return None. Added `or {}` guard.
- **tracking_routes.py null-safety:** 3 `request.get_json()` calls could return None. Added `or {}` guard.
- **payments.py null-safety:** 1 remaining `request.get_json()` call (create refund) could return None. Added `or {}` guard.

## [1.19.0] — 2026-03-04

### Fixed
- **admin.py int ValueError:** 6 unguarded `int()` conversions on pagination and days params across `/analytics/revenue`, `/users`, `/providers`, `/requests`, `/maintenance/cleanup`, `/providers/pending` could raise ValueError on malformed input. Wrapped in try/except returning 400.
- **admin.py null-safety:** `request.get_json()` on POST `/promo-codes` and POST `/notifications/send` could return None. Added `or {}` guard.
- **search.py int/float ValueError:** `int(days)` on `/trending` and `float(radius)`/`int(limit)` on `/providers/nearby` could raise ValueError. Wrapped in try/except returning 400.
- **inventory.py int ValueError:** 4 unguarded `int()` on pagination params in `/items` and `/transactions` list endpoints. Wrapped in try/except returning 400.
- **inventory.py null-safety:** All 13 `request.get_json()` calls across CRUD endpoints (categories, suppliers, items, purchase orders, stocktakes) could return None. Added `or {}` guard to all.
- **forecasting.py int ValueError:** `/capacity` endpoint `days_ahead` param had no try/except. Wrapped in try/except returning 400.
- **booking_inventory.py int ValueError:** `/bookings/usage/summary` `days` param could raise ValueError. Wrapped in try/except returning 400.
- **notifications_enhanced.py null-safety:** 3 `request.get_json()` calls (send, booking-confirmation, payment-receipt) could return None. Added `or {}` guard.
- **monetization.py null-safety:** 6 `request.get_json()` calls (subscribe, cancel, purchase featured, track, membership subscribe, commission calculate) could return None. Added `or {}` guard.
- **monetization.py int ValueError:** `/analytics/revenue` `days` param could raise ValueError. Wrapped in try/except returning 400.

## [1.18.0] — 2026-03-04

### Fixed
- **booking_inventory.py float ValueError:** `float(quantity_needed)`, `float(o['quantity'])` in overrides dict comprehension, and `float(o['quantity_consumed'])` in items dict comprehension could crash with ValueError on malformed input. Wrapped all 3 in try/except returning 400.
- **auth.py null-safety:** `request.get_json()` on POST `/auth/refresh` and POST `/auth/change-password` could return None when Content-Type is missing, crashing with AttributeError. Added `or {}` guard.
- **payments.py null-safety:** `request.get_json()` on POST `/payments/payment-intent` could return None. Added `or {}` guard.
- **fleet.py null-safety:** All 13 POST/PUT endpoints called `request.get_json()` without `or {}` guard — any malformed request crashed with AttributeError. Fixed all 13 instances.

## [1.17.0] — 2026-03-04

### Security
- **S-24:** Fixed XSS in `asset-passport.js` — asset name, brand/model, serial number, location, record title, description, findings, parts list, performer name, document title/type/URL, and compliance notes/standard interpolated into innerHTML without escaping. Added `h()` function and wrapped all user-entered data fields.
- **S-25:** Fixed XSS in `my-assets.js` — asset name, status, brand/model, serial number, and location interpolated into innerHTML without escaping. Also sanitized asset ID in onclick navigation with `encodeURIComponent()`.
- **S-26:** Fixed XSS in `calendar-settings.js` — provider name, booking ID, and event link URL from API data interpolated into innerHTML without escaping. Event link in `href` attribute was particularly dangerous (could inject `javascript:` URLs).
- **S-27:** Fixed XSS in `recurring.js` — service type label/icon, frequency label, and location from API data interpolated into innerHTML without escaping. Also sanitized schedule ID in onclick handlers with `parseInt()`.

## [1.16.0] — 2026-03-04

### Security
- **S-23:** Fixed XSS in `admin-ops.js` — `log()` and `toast()` functions used innerHTML with unescaped `msg` parameter. Error messages (`e.message`), retention policy fields (`resource_type`, `action`, `retention_days`), and API response data were interpolated without `h()` escaping. Also sanitized `onclick="runSinglePolicy()"` to use `parseInt()`.

### Fixed
- **forecasting.py int ValueError:** `int()` conversion on `days_ahead`, `days_history`, and `days` query params (4 locations across `/demand`, `/heatmap`, `/top-services`) could raise ValueError on malformed input. Wrapped in try/except returning 400.
- **retention_routes.py int ValueError:** `int(body["retention_days"])` in PATCH endpoint could raise ValueError. Wrapped in try/except returning 400.
- **disputes.py int ValueError:** `int()` conversion on `page` and `per_page` query params could raise ValueError. Wrapped in try/except returning 400.

## [1.15.0] — 2026-03-04

### Security
- **S-21:** Fixed `monetization.py` NameError — custom `require_auth` decorator called `_current_user_for_route()` which was never defined. Every monetization endpoint (featured listings, commission tracking, payouts) crashed on invocation. Added missing helper function.
- **S-22:** Fixed `search.py` NameError — `search_my_requests()` called `_current_user_for_route()` which was never defined. Searching user's own service requests crashed with NameError. Added missing helper function.

### Fixed
- **fleet.py float ValueError:** `float(data['liters'])` and `float(data['price_per_liter'])` in fuel log endpoint could raise ValueError on malformed input. Wrapped in try/except returning 400.
- **inventory.py float ValueError:** `float(data['quantity'])` in stock adjustment and `float(receipt['quantity_received'])` in PO receipt could raise ValueError. Wrapped in try/except.
- **staffing.py int/float ValueError:** `int(data.get('headcount'))` and `float(data.get('duration_hours'))` in booking creation could raise ValueError. Wrapped in try/except returning 400.

## [1.14.0] — 2026-03-04

### Security
- **S-18:** Fixed `reviews.py` broken auth pattern — all 9 route functions (`submit_review`, `mark_helpful`, `update_review`, `get_my_reviews`, `get_pending_reviews`, `upload_review_photos`, `delete_review_photo`, `update_photo_caption`, `reorder_review_photos`) accepted `current_user` parameter that `@require_auth` never passes. Every call crashed with TypeError. Replaced with `_current_user_for_route()`.
- **S-19:** Fixed XSS in `swiftfix-premium.js` — service names, provider names, message previews, and prices interpolated into innerHTML without escaping. Added `h()` escape function and wrapped all interpolated values.
- **S-20:** Replaced manual JWT parsing in `oauth.py` `/unlink` with canonical `@require_auth` decorator. Previous code manually extracted Bearer token and called `decode_token()` — bypassing middleware's rate limiting, logging, and error handling.

## [1.13.0] — 2026-03-04

### Security
- **S-15:** Fixed XSS in `analytics.js` — all innerHTML assignments (revenue chart bars, donut legend, provider table, services table, activity feed) interpolated API-sourced data (`service_type`, `customer_name`, `label`, `total_earnings`) without escaping. Added `h()` escape function and wrapped all interpolated values.
- **S-16:** Added input length caps to `push.py` send/broadcast endpoints — `title` (200), `body` (1000), `url` (500), `type` (50), `tag` (100) had no limits, enabling DoS via oversized payloads.
- **S-17:** Added GPS coordinate validation to `dispatch.py` `PUT /presence` — `lat`/`lng` stored without type check or range validation. Now validates `float()` conversion and enforces -90..90 / -180..180 range.

### Fixed
- **paymongo.py float ValueError:** `float(sr.total_price or sr.price or 0)` could raise `ValueError` on malformed data in both `create_source` and `create_checkout` endpoints. Wrapped in `try/except` returning 400.
- **two_factor.py silent error:** Recovery codes JSON parse failure in `GET /status` was silently caught with bare `pass`, making corrupted codes invisible. Now logs a warning with user ID.

## [1.12.0] — 2026-03-04

### Security
- **S-12:** Fixed `features.py` broken auth pattern — all 13 route functions accepted a `current_user` positional parameter that `@require_auth` never passes, causing every call to crash with TypeError. Replaced with `_current_user_for_route()` helper.
- **S-13:** Added `@require_auth` to 5 write endpoints in `booking_inventory.py` — `POST /requirements`, `DELETE /requirements/<id>`, `POST /reserve`, `POST /consume`, `POST /return` were fully unauthenticated.
- **S-14:** Fixed XSS in `admin-ops.js` — `state.apiUrl`, `state.adminUser`, health check `label`, and `val` were interpolated into `innerHTML` without escaping. Now wrapped in `h()` HTML escape function.

### Fixed
- **regional_pricing.py input validation:** `latitude`, `longitude`, and `years_experience` fields on `/detect-region` and `/calculate-task-price` endpoints now validated with `float()` conversion. Previously accepted arbitrary types silently.

## [1.11.0] — 2026-03-04

### Security
- **S-09:** Added `@require_auth` to all 4 video signaling endpoints in `video.py` — `POST /rooms`, `POST /rooms/<id>/signal`, `PUT /rooms/<id>/end`, `POST /rooms/<id>/heartbeat` were fully unauthenticated. Any anonymous user could create rooms, hijack calls, or end active sessions.
- **S-10:** Added `@require_auth` to `POST /ads/click/<id>/convert` in `ads.py` — unauthenticated users could mark ad conversions, poisoning analytics metrics.
- **S-11:** Added rate limiting (`12/min`) to `POST /tracking/provider/<id>/update` — location updates had no throttle, enabling GPS flood DoS.

### Fixed
- **notifications_enhanced.py TypeError:** All 4 route functions (`send_notification`, `test_email`, `send_booking_confirmation`, `send_payment_receipt`) accepted a `current_user` parameter that `@require_auth` never passes. Every call would crash with `TypeError: takes 1 positional argument but 0 were given`. Fixed by removing the parameter and using `_current_user_for_route()` helper.
- **navigation.py `self._calculate_eta` crash:** Called `self._calculate_eta()` on a standalone function (not a class method), causing `NameError` at runtime. Fixed to `_calculate_eta()`.
- **navigation.py contact_provider stub:** Previously returned fake "Message sent" success without persisting anything. Now attempts to save via the `Message` model and reports `delivered: true/false` honestly.
- **navigation.py null-safety:** Added `or {}` guard on `request.get_json()` and type check on message field.

### Removed
- Dead MongoDB `ObjectId` shim from `tracking_routes.py` — bson import with fallback UUID class was defined but never called. App uses PostgreSQL only.

## [1.10.0] — 2026-03-04

### Security
- **S-05:** Fixed SQL injection in `retention.py` — `archived_at = '{now}'` raw string interpolation replaced with `:now` bind parameter.
- **S-06:** Fixed QuickBooks SOQL injection in `invoicing.py` — unescaped email in `PrimaryEmailAddr = '{email}'` query now escapes single quotes.
- **S-07:** Added `@require_auth` to `POST /reviews/<id>/respond` — was relying on internal `_get_current_provider()` instead of canonical JWT middleware.
- **S-08:** Capped all LIKE search query inputs at 200 characters across `search.py`, `admin.py`, `inventory.py`, `staffing.py` to prevent regex/LIKE DoS.

### Fixed
- **Input validation on PUT /auth/me:** Added null-safety guard (`request.get_json()` returning None), type checking (must be string), and length cap (200 chars) for `full_name`, `phone`, `default_location`.
- **Input validation on POST /reviews/submit:** Added null-safety guard, rating range validation (1-5 integer), sub-rating validation, and 2000-char cap on title/comment.
- **Input validation on POST /reviews/<id>/respond:** Added null-safety guard, type check, and 2000-char cap on response text.
- **sendMessage() silent failure:** `customer-dashboard.js` now shows a toast when the messaging API returns an error or is unreachable, instead of silently discarding failures.
- **Demo mode transparency:** Added visible "DEMO MODE — Showing sample data (API unavailable)" banner to 6 JS files (`provider-profile.js`, `provider-search.js`, `booking.js`, `customer-dashboard.js`, `my-assets.js`, `asset-passport.js`) that previously fell back to hardcoded demo data without any user indicator.
- **Admin provider listing:** Added missing `per_page` cap (100) on provider listing endpoint in `admin.py` to match user listing.

## [1.9.0] — 2026-03-04

### Security (CRITICAL)
- **S-01:** Fixed `require_super_admin` JWT bypass in `tenant_admin.py` — any exception during token decode silently set `g.admin_user_id = 'dev'`, granting full super-admin access. Now returns 401.
- **S-02:** Added `@require_auth` to all 17 write endpoints (POST/PUT/DELETE) in `fleet.py` — vehicles, drivers, maintenance, fuel logs, trips, and inspections were fully unauthenticated.
- **S-03:** Added `@require_auth` to all 16 write endpoints in `inventory.py` — categories, suppliers, items, purchase orders, stocktakes were fully unauthenticated.
- **S-04:** Added `@require_auth` to `staffing.py` POST `/categories/init`, `forecasting.py` POST `/record`, `monetization.py` POST `/featured/<id>/track`.

### Fixed
- **Provider login fake success:** Removed catch-block demo fallback in `provider-login.js` that showed "Login successful!" and redirected on network errors without any auth token.
- **Forgot-password stub:** Wired provider login "Forgot Password" link to real `POST /api/auth/forgot-password` backend endpoint instead of showing a fake success toast.
- **Event handler TODOs:** Replaced ~30 TODO comments in `customer-dashboard.js`, `index.js`, `booking.js` with delegated event bindings using `data-tab`, `data-urgency`, `data-pm`, `data-star`, `data-cat` attributes. Tab switching, urgency selection, payment method, star rating, cancel modal, video call, and calendar disconnect buttons now work via JS listeners.
- **Orange branding defaults:** Replaced remaining `#FB923C`/`#F97316`/`#FDBA74` orange defaults in `tenant_admin.py` and `inventory.py` with blue variants per design directive.

## [1.8.0] — 2026-03-03

### Security (CRITICAL)
- **C-01+C-02:** Removed "first tenant" fallback from `resolve_tenant_id()` — unauthenticated requests no longer silently inherit tenant #1's data. Added `require_tenant()` decorator for tenant-scoped routes. Added `X-Tenant-ID` header resolution.
- **H-01:** TOTP secrets now encrypted at rest with Fernet (AES-128-CBC + HMAC-SHA256). New `backend/utils/crypto.py`. Transparent migration — existing plaintext seeds continue to work. Column widened to String(256), migration 0033.
- **H-02:** Tightened CSP with `frame-ancestors`, `base-uri`, `form-action`, `upgrade-insecure-requests`. Scoped `connect-src` from `ws: wss:` to named hosts. Added `Permissions-Policy` header. Per-request CSP nonce for future style migration. Development Report-Only mode.

### Refactored
- **M-01:** Migrated `calendar_sync.py` (6 routes) and `invoicing.py` (9 routes) from `request.user` dict to canonical `g.user_id` / `g.provider_id` / `g.tenant_id` / `g.role`. Backward-compat `request.user` shim marked DEPRECATED.

### Added
- **M-02:** Flask static serving gated behind `SERVE_STATIC_FILES` (auto-disabled in production). New `deploy/nginx.conf` with TLS, gzip, 1-year static caching, API proxy, WebSocket upgrade, auth rate limiting, SPA fallback, HSTS.
- `TOTP_ENCRYPTION_KEY` and `SERVE_STATIC_FILES` added to `.env.example`

### Fixed
- Enterprise `BrandingConfig` default colors changed from orange (#FB923C) to blue (#3B82F6) per design directive
- Enterprise `TenantManager.resolve_tenant()` no longer returns default tenant as silent fallback

## [1.7.1] — 2026-03-03

### Fixed
- Bound 173 broken event handlers across 7 pages where inline `onclick` was removed for CSP compliance but JS listeners were never added (analytics, provider-dashboard, pricing, recurring, provider-login, calendar-settings, swiftfix-premium)
- Added `data-*` attributes (data-tab, data-svc, data-exp, data-filter, data-action, data-promo, data-freq, data-nav) to HTML elements for delegated event binding
- Service tabs, filter buttons, navigation, profile menus, promo cards, and action buttons now function correctly without inline handlers
- Added loading state (button disable + text) to provider-login submit

## [1.7.0] — 2026-03-03

### Fixed
- Removed 8 hardcoded teal `rgba(45,212,191,...)` values that bypassed CSS variable remapping
- Removed glassmorphism `backdrop-filter:blur()` from video-call.html toast
- Replaced amber/green/purple gradients with solid blue across 4 pages
- Replaced purple status badge and orange hover colors with blue variants
- Converted 15+ bare `print()` statements to proper `logging` calls across 7 backend modules

### Removed
- `frontend/js/_ARCHIVED/` directory (187KB dead code)
- `frontend/js/_unused/` directory (53KB dead code)
- `instance/test.db` (1.4MB stale test database)

### Changed
- Updated `.gitignore` to cover all `.env.*` patterns except `.env.example`
- Bumped VERSION from 1.5.0 → 1.7.0

## [1.6.0] — Previous
- Comprehensive UI/UX audit fixing 25+ violations across 9 files
