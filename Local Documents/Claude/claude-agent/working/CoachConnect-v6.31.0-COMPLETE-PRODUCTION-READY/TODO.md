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

- [x] [HIGH] ~139 console.log/error/warn statements removed from frontend source files
- [x] [HIGH] Backend __init__.py: hardcoded fallback secrets now fail fast in production
- [x] [HIGH] CORS no longer defaults to wildcard in production
- [x] [HIGH] Backend error handlers no longer expose str(e) to clients
- [x] [HIGH] Password strength validation added to registration (8+ chars, upper, lower, digit)
- [x] [HIGH] run.py uses logging module instead of print() with emojis
- [x] [HIGH] i18n.js: flag emojis removed from supportedLanguages
- [x] [HIGH] HomePage.jsx: redesigned with professional left-aligned layout
- [x] [HIGH] index.html: title, meta description, manifest link, Inter font, theme-color all fixed
- [x] [HIGH] Health check uses centralized APP_VERSION, run.py references it dynamically
- [x] [HIGH] Backend request logging downgraded to DEBUG level
- [x] [HIGH] payment_gateway_routes.py no longer imports from nonexistent `app.extensions` module

## MEDIUM (Code Quality / Consistency)

- [x] [MEDIUM] CHANGELOG.md created with full release notes
- [x] [MEDIUM] Version normalized to 1.0.0 across all config files
- [x] [MEDIUM] AuthContext uses localStorage directly -- acceptable for web platform
- [x] [MEDIUM] Dead code: getStoredAuth/setStoredAuth removed
- [x] [MEDIUM] README.md cleaned up -- professional, no emojis, proper docs

## LOW (Polish)

- [x] [LOW] Backend run.py ASCII art banner removed
- [x] [LOW] Frontend App.jsx dark mode class removed; remaining dark: classes are inert (no dark mode toggle exposed)
- [x] [LOW] Frontend imports pages eagerly -- acceptable for this app size; code splitting deferred to future optimization
