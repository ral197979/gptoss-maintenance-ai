# CoachConnect TODO - Production Readiness Audit

Audit Date: 2026-03-01

## CRITICAL - Build Blockers

- [x] [CRITICAL] Frontend build fails: PerformanceMonitor.jsx imports `../contexts/AnalyticsContext` but correct path is `../../contexts/AnalyticsContext`
- [x] [CRITICAL] PerformanceMonitor.jsx uses `trackPerformance` and `trackError` from AnalyticsContext but those functions do not exist (only `trackEvent`, `trackPageView`, `setUser` are exported)
- [x] [CRITICAL] Missing .gitignore at project root — risk of committing .env, node_modules, secrets
- [x] [CRITICAL] Missing `tailwind.config.js` in frontend/ — Tailwind CSS cannot process classes, production CSS will be broken
- [x] [CRITICAL] Missing `postcss.config.js` in frontend/ — PostCSS pipeline not configured for Tailwind

## HIGH - Security & Production Issues

- [x] [HIGH] CORS default is wildcard `*` when ALLOWED_ORIGINS env var not set (backend/app/__init__.py:101)
- [x] [HIGH] No security response headers (X-Content-Type-Options, X-Frame-Options, X-XSS-Protection, Referrer-Policy) in backend
- [ ] [HIGH] 174 console.error/warn/log statements across 54 frontend source files
- [ ] [HIGH] Backend error handlers return `str(e)` which can expose internal stack traces to users (e.g. auth_routes.py)
- [x] [HIGH] Frontend theme-color `#6366f1` (indigo/violet) in index.html violates UI design directive (should use muted blue)
- [x] [HIGH] index.html title says "Marketplace Template" instead of "CoachConnect"
- [x] [HIGH] index.html description says "Universal Marketplace Template" — generic, not branded

## MEDIUM - Configuration & Documentation

- [ ] [MEDIUM] No CHANGELOG.md at project root (required by versioning directive)
- [ ] [MEDIUM] Version mismatch: package.json says 6.31.0, __init__.py says 1.0.0, AnalyticsContext says 5.4.0
- [ ] [MEDIUM] No favicon — only a deleted `favicon.svg` in git status; index.html has no favicon link
- [ ] [MEDIUM] manifest.json references icons that may not exist (icon-192x192.png, icon-512x512.png, etc.)
- [ ] [MEDIUM] firebase-messaging-sw.js likely has placeholder API keys
- [ ] [MEDIUM] App.jsx not using React.lazy despite commit claiming code splitting was added

## LOW - Polish

- [ ] [LOW] PerformanceMonitor references deprecated `window.performance.timing` API
- [ ] [LOW] Several admin pages referenced in routes that are not linked from main navigation
- [x] [LOW] Missing link tag for manifest.json in index.html
