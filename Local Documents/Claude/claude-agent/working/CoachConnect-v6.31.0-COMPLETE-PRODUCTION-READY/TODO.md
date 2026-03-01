# CoachConnect Production Readiness TODO

## Audit Date: 2026-03-01
## Auditor: Claude Code Agent

---

## CRITICAL (Build Blockers / Crashes)

- [x] [CRITICAL] AuthContext.jsx logout() calls undefined setToken() and setRefreshToken() -- crashes on every logout
- [x] [CRITICAL] promoCodeEngine.js line 45: syntax error -- space in parameter name `code Data` should be `codeData`
- [x] [CRITICAL] Missing `tailwind.config.js` -- created with proper custom color palette and Inter font
- [x] [CRITICAL] Missing `postcss.config.js` -- already exists, confirmed working
- [x] [CRITICAL] HomePage.jsx line 19: escaped quotes `loading=\"lazy\"` cause JSX parse errors
- [x] [CRITICAL] Email service (email_service.py): refactored to use smtplib directly (no more commented-out code)
- [x] [CRITICAL] Backend login endpoint now returns `refresh_token`
- [x] [CRITICAL] `.gitignore` already exists with proper exclusions

## HIGH (Security / Production Readiness)

- [ ] [HIGH] 150+ console.log/error/warn statements across 51 frontend source files -- IN PROGRESS (background agent)
- [x] [HIGH] Backend __init__.py: hardcoded fallback secrets now fail fast in production
- [x] [HIGH] CORS no longer defaults to wildcard in production
- [x] [HIGH] Backend error handlers no longer expose str(e) to clients
- [x] [HIGH] Password strength validation added to registration (8+ chars, upper, lower, digit)
- [x] [HIGH] run.py uses logging module instead of print() with emojis
- [x] [HIGH] i18n.js: flag emojis removed from supportedLanguages
- [x] [HIGH] HomePage.jsx: redesigned with professional left-aligned layout
- [x] [HIGH] index.html: title, meta description, manifest link, Inter font, theme-color all fixed
- [x] [HIGH] Health check version updated
- [x] [HIGH] Backend request logging downgraded to DEBUG level
- [ ] [HIGH] payment_gateway_routes.py imports from nonexistent `app.extensions` module

## MEDIUM (Code Quality / Consistency)

- [ ] [MEDIUM] No CHANGELOG.md -- versioning directive requires one
- [ ] [MEDIUM] Version inconsistency: need to normalize to 1.0.0
- [x] [MEDIUM] AuthContext uses localStorage directly -- acceptable for web platform
- [x] [MEDIUM] Dead code: getStoredAuth/setStoredAuth kept for Capacitor native storage support
- [ ] [MEDIUM] README.md needs cleanup

## LOW (Polish)

- [x] [LOW] Backend run.py ASCII art banner removed
- [ ] [LOW] Frontend uses dark mode classes but design directive prefers neutral palette
- [ ] [LOW] Frontend imports pages eagerly instead of React.lazy code splitting
