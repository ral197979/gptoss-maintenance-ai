# Changelog

## [6.31.0] — 2026-03-01
### Fixed
- PerformanceMonitor.jsx import path corrected
- AnalyticsContext now exports trackPerformance and trackError
- Added .gitignore with proper exclusions
- Added tailwind.config.js and postcss.config.js
- CORS defaults safely to localhost in production when ALLOWED_ORIGINS not set
- Added security response headers (X-Content-Type-Options, X-Frame-Options, X-XSS-Protection, Referrer-Policy, HSTS)
- Backend error handlers no longer expose internal stack traces via str(e)
- Removed 170+ console.log/warn/error from production frontend code
- index.html theme-color changed from indigo to muted blue (#2563eb)
- index.html title and description updated to CoachConnect branding
- manifest.json theme_color corrected to muted blue
- Created SVG favicon for the application
- Version consistency across package.json, backend __init__.py, and AnalyticsContext

### Added
- CHANGELOG.md (this file)
- React.lazy code splitting for page components in App.jsx
- Proper error logging in all backend route error handlers

### Changed
- PerformanceMonitor updated to use modern Performance API (PerformanceNavigationTiming)

## [6.30.0] — 2026-02-28
### Fixed
- Escaped quotes and missing lucide-react build errors
- React.lazy code splitting for page components
- 12 broken imports that crash backend on startup
- All production-ready files committed (models, services, routes, tests, docs)
- Created missing multi_gateway_payment_service.py
