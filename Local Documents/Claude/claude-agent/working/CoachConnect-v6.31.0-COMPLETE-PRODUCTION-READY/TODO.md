# CoachConnect Production Readiness TODO

## Audit Date: 2026-03-01
## Auditor: Claude Code Agent

---

## CRITICAL (Build Blockers / Crashes)

- [x] [CRITICAL] AuthContext.jsx logout() calls undefined setToken() and setRefreshToken() -- crashes on every logout
- [x] [CRITICAL] promoCodeEngine.js line 45: syntax error -- space in parameter name `code Data` should be `codeData`
- [ ] [CRITICAL] Missing `tailwind.config.js` -- frontend build will fail (Tailwind CSS used in globals.css but config file missing)
- [ ] [CRITICAL] Missing `postcss.config.js` -- frontend build will fail (PostCSS required for Tailwind processing)
- [x] [CRITICAL] HomePage.jsx line 19: escaped quotes `loading=\"lazy\"` cause JSX parse errors
- [ ] [CRITICAL] Email service (email_service.py): `mail.send(msg)` is commented out -- no emails actually sent
- [ ] [CRITICAL] Backend login endpoint does not return `refresh_token` but frontend AuthContext expects it
- [ ] [CRITICAL] Missing `.gitignore` -- node_modules, .env, build artifacts not excluded from git

## HIGH (Security / Production Readiness)

- [ ] [HIGH] 174 console.log/error/warn statements across 54 frontend source files -- debug code in production
- [ ] [HIGH] Backend __init__.py: hardcoded fallback secrets must fail if env vars not set in production
- [ ] [HIGH] CORS default is wildcard `'*'` when ALLOWED_ORIGINS not set -- must restrict in production
- [ ] [HIGH] Backend error handlers expose internal errors via `str(e)` -- information disclosure
- [ ] [HIGH] No password strength validation on registration
- [ ] [HIGH] run.py uses print() with emojis instead of logging
- [ ] [HIGH] i18n.js: flag emojis in supportedLanguages array -- violates design directive
- [x] [HIGH] HomePage.jsx: centered hero section with marketing-style layout -- violates design directive
- [ ] [HIGH] index.html title says "Marketplace Template", missing manifest link and meta tags
- [ ] [HIGH] Health check returns hardcoded version "1.0.0" instead of actual version
- [ ] [HIGH] Backend request logging at INFO level for every request -- too verbose
- [ ] [HIGH] payment_gateway_routes.py imports from nonexistent `app.extensions` module

## MEDIUM (Code Quality / Consistency)

- [ ] [MEDIUM] No CHANGELOG.md -- versioning directive requires one
- [ ] [MEDIUM] Version inconsistency: package.json 6.31.0, backend health 1.0.0, App.jsx 4.0.0
- [ ] [MEDIUM] AuthContext uses localStorage directly instead of storage abstraction defined in same file
- [ ] [MEDIUM] Dead code: getStoredAuth/setStoredAuth functions never called
- [ ] [MEDIUM] README.md contains marketing language, emojis, revenue projections
- [ ] [MEDIUM] Missing service worker icons referenced in manifest.json

## LOW (Polish)

- [ ] [LOW] Backend run.py ASCII art banner -- unnecessary visual noise
- [ ] [LOW] Frontend uses dark mode classes but design directive prefers neutral palette
- [ ] [LOW] Frontend imports pages eagerly instead of React.lazy code splitting
