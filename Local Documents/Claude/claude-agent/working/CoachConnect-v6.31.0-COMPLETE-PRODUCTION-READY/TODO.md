# CoachConnect Production Readiness TODO

## Audit Date: 2026-03-01
## Auditor: Claude Code Agent

---

## CRITICAL

- [x] [CRITICAL] AuthContext.jsx logout() calls undefined setToken() and setRefreshToken() — crashes on every logout
- [x] [CRITICAL] promoCodeEngine.js line 45: syntax error — space in parameter name `code Data` should be `codeData`
- [ ] [CRITICAL] HomePage.jsx line 19: escaped quotes `loading=\"lazy\"` cause JSX parse errors
- [ ] [CRITICAL] Email service (email_service.py lines 54, 130): `mail.send(msg)` is commented out — no emails are actually sent (verification, password reset, welcome all broken)

## HIGH

- [ ] [HIGH] Backend __init__.py: hardcoded fallback secrets `'dev-secret-key-change-in-production'` and `'jwt-secret-key-change-in-production'` — must fail if not set in production
- [ ] [HIGH] CORS default is wildcard `'*'` when ALLOWED_ORIGINS env var not set — must restrict in production
- [ ] [HIGH] run.py uses print() with emojis instead of logging — violates design directive and production logging standards
- [ ] [HIGH] i18n.js: flag emojis in supportedLanguages array — violates UI design directive
- [ ] [HIGH] HomePage.jsx: centered hero section with marketing-style layout — violates design directive (no centered hero layouts, no marketing site patterns)
- [ ] [HIGH] Backend request logging at INFO level for every request — too verbose for production, should be DEBUG
- [ ] [HIGH] Frontend has ~30+ console.log/error/warn statements in production code paths

## MEDIUM

- [ ] [MEDIUM] No CHANGELOG.md — versioning directive requires one
- [ ] [MEDIUM] Version inconsistency: package.json says 6.31.0, backend __init__.py health endpoint says 1.0.0
- [ ] [MEDIUM] No .gitignore in project root
- [ ] [MEDIUM] AuthContext.jsx line 55 uses localStorage directly instead of storage abstraction (inconsistent with getStoredAuth/setStoredAuth/clearStoredAuth defined above)
- [ ] [MEDIUM] HomePage error handling: silently catches errors with no user feedback
- [ ] [MEDIUM] App.jsx line 85: console.error for marketplace info load failure

## LOW

- [ ] [LOW] Backend run.py ASCII art banner with box-drawing characters — unnecessary visual noise
- [ ] [LOW] promoCodeEngine.js has multiple console.error statements
- [ ] [LOW] i18n.js line 113: console.error in changeLanguage
