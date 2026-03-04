# Changelog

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
