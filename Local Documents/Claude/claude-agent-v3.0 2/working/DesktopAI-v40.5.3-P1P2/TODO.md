# TODO — DesktopAI v40.5.3-P1P2 Security Audit

Generated: 2026-03-08
Audited files: ~130 Python/TypeScript/JS source files across backend, frontend, and agent modules.

---

## CRITICAL-SEC — Direct path to data breach, RCE, or auth bypass

- [ ] 1. **Command injection in sandbox tool_adapter.py (shell=True)** — `backend/sandbox/tool_adapter.py:339` — `ShellAdapter.execute()` passes user-supplied `params.get('command')` directly to `subprocess.run(command, shell=True)` in LIVE mode. Full RCE via any authenticated user with sandbox access.

- [ ] 2. **SQL injection in sandbox tool_adapter.py (raw query execution)** — `backend/sandbox/tool_adapter.py:273` — `DatabaseAdapter.execute()` passes user-supplied `params.get('query')` directly to `db.execute(query)` in LIVE mode. Full SQL injection — DROP tables, exfiltrate data.

- [ ] 3. **Path traversal in sandbox tool_adapter.py (file read)** — `backend/sandbox/tool_adapter.py:96` — `FileReadAdapter.execute()` uses `open(path, 'r')` with user-supplied path in LIVE mode. Can read `/etc/passwd`, env files, etc.

- [ ] 4. **Path traversal in sandbox tool_adapter.py (file write)** — `backend/sandbox/tool_adapter.py:146` — `FileWriteAdapter.execute()` uses `open(path, 'w')` with user-supplied path in LIVE mode. Can overwrite any file on the server.

- [ ] 5. **Command injection in agent.py (3 locations, shell=True)** — `agent/agent.py:377,422,458` — `subprocess.Popen(build_command, shell=True)`, `subprocess.run(test_command, shell=True)`, `subprocess.run(command, shell=True)` with server-controlled commands. RCE via compromised server or MITM.

- [ ] 6. **Insecure pickle deserialization in pattern_database.py** — `backend/self_learning/learning/pattern_database.py:340,395` — `pickle.load(f)` on files that may be user-influenced. Pickle deserialization enables arbitrary code execution.

- [ ] 7. **Hardcoded default JWT secret in source code** — `backend/auth/jwt_handler.py:19-20` — Fallback `"CHANGE_THIS_IN_PRODUCTION_IMMEDIATELY"` is publicly known. Any env that forgets `JWT_SECRET_KEY` runs with a forgeable secret.

- [ ] 8. **Hardcoded default SECRET_KEY in config** — `backend/config.py:72-74` — Fallback `"change-me-in-production-use-secrets-manager"` is publicly known. Second independent default secret.

- [ ] 9. **JWT claim injection via additional_claims** — `backend/auth/jwt_handler.py:82-83` — `to_encode.update(additional_claims)` with no validation allows overwriting `sub`, `tenant_id`, `role`, `type`, `exp` claims. Privilege escalation.

- [ ] 10. **Inconsistent cookie names across auth subsystems** — `backend/middleware/auth.py:104` reads `"access_token"`, `backend/security_hardening.py:49` sets `"desktopai_access"`, `backend/middleware/csrf.py:37` checks `"access_token"`. Tokens set by one module are not read by another — auth bypass.

- [ ] 11. **Hardcoded fallback Stripe secret keys** — `backend/billing/stripe_service.py:17-18` — Fallback `"sk_test_..."` and `"whsec_..."` values. Missing env vars silently degrade to insecure defaults instead of failing fast.

- [ ] 12. **Hardcoded default S3/MinIO credentials** — `backend/storage/s3_storage.py:21-22` — Fallback `"minioadmin"/"minioadmin"`. Missing env vars expose a wide-open object store.

- [ ] 13. **Path traversal in workspace creation** — `backend/build_system/workspace.py:43-71` — `tenant_id` and `build_id` concatenated into paths via `os.path.join()` without validation. `"../../etc"` creates dirs anywhere.

- [ ] 14. **Path traversal in S3 storage paths** — `backend/storage/s3_storage.py:381-393` — `get_storage_path` builds keys from unsanitized `tenant_id`/`build_id`/`filename`. Cross-tenant data access possible.

- [ ] 15. **Generated backend code has wildcard CORS** — `backend/agents/codegen_agent.py:67-76` — All AI-generated apps ship with `allow_origins=["*"]`, completely disabling CORS protection.

- [ ] 16. **CSRF protection disabled in dev mode** — `backend/middleware/csrf.py:85-89` — CSRF checks are logged but not enforced when `ENVIRONMENT != "production"`. Dev/staging envs are CSRF-vulnerable.

- [ ] 17. **Frontend: most API calls bypass centralized auth client** — ~20+ service files/components use raw `fetch()` without `credentials: 'include'` or CSRF headers. All mutations from designerAPI, MessagingInterface, ConvergentOptimizer, SelfLearningDashboard, sandbox, etc. lack auth cookies and CSRF.

- [ ] 18. **SQL injection via connector_hub database action** — `backend/cowork/connector_hub.py:257-258` — Database connector accepts raw SQL strings via `"query"` and `"execute"` actions. If execution path reaches real DB, full SQL injection.

---

## HIGH-SEC — Significantly weakens security posture

- [ ] 19. **App Factory endpoints lack authentication entirely** — `backend/app_factory.py:794-861` — `/api/factory/build`, `/api/factory/builds` have no `Depends(get_current_user)`. Unauthenticated users can trigger builds.

- [ ] 20. **Missing rate limiting on auth endpoints** — `backend/api/v1/auth.py:30,140,422` — `/auth/register`, `/auth/login`, `/auth/request-password-reset` have no rate limiter. Credential stuffing and email spam possible.

- [ ] 21. **Inconsistent environment variable for production detection** — `backend/security_hardening.py:42` checks `DESKTOPAI_ENV`, `backend/middleware/csrf.py:48` checks `ENVIRONMENT`. Setting only one leaves the other in dev mode.

- [ ] 22. **Refresh token lacks tenant_id** — `backend/auth/jwt_handler.py:89-110` — Refresh tokens contain only `user_id`, no `tenant_id`. Cross-tenant token reuse possible for multi-tenant users.

- [ ] 23. **Password reset tokens not single-use (no jti/revocation)** — `backend/auth/jwt_handler.py:236-287` — No `jti` claim, no usage tracking. Intercepted tokens replayable for 1 hour.

- [ ] 24. **Email verification tokens not single-use** — `backend/auth/jwt_handler.py:291-342` — Same issue, 24-hour replay window.

- [ ] 25. **Hardcoded postgres credentials in generated docker-compose** — `backend/app_factory.py:683-689` — Generated compose files contain `POSTGRES_PASSWORD=postgres`.

- [ ] 26. **Client-supplied X-Request-ID trusted without sanitization** — `backend/middleware/request_id.py:73-76` — Enables log injection via newlines/control characters.

- [ ] 27. **Swarm endpoints use hardcoded default tenant** — `backend/api/v1/swarm.py:37-42` — All users share `"local-dev-tenant"` instead of JWT-based tenant isolation.

- [ ] 28. **Swarm endpoints manually create DB sessions** — `backend/api/v1/swarm.py:95+` — 16 endpoints use `SessionLocal()` instead of `Depends(get_db)`, bypassing tenant context and connection pooling.

- [ ] 29. **Exception details leaked in billing/sandbox error responses** — `backend/api/v1/billing.py:167-172`, `backend/api/v1/sandbox.py:126-130` — `detail=str(e)` exposes Stripe keys, internal paths, stack traces.

- [ ] 30. **Unsafe session import endpoint** — `backend/api/v1/sandbox.py:226-234` — `/sandbox/import` accepts arbitrary JSON to replace global singleton runtime.

- [ ] 31. **Weak password validation on reset-password** — `backend/api/v1/auth.py:482` — Only checks `len >= 8`, missing complexity rules used in registration.

- [ ] 32. **WebSocket connections lack authentication** — `webapp/src/hooks/useConvergentOptimizer.ts:193`, `webapp/src/hooks/useCollaboration.ts:67`, etc. — No auth tokens passed on WS connections.

- [ ] 33. **Hardcoded ws:// WebSocket URLs** — `webapp/src/hooks/useConvergentOptimizer.ts:193`, `webapp/src/components/ConvergentOptimizer/ConvergentOptimizer.tsx:391` — Data sent in cleartext even when page is HTTPS.

- [ ] 34. **PostMessage listener lacks origin validation** — `webapp/src/components/JSXPreview/PreviewPane.tsx:65-80` — Any page can send `__desktopai` messages.

- [ ] 35. **iframe sandbox negated by allow-scripts + allow-same-origin** — `webapp/src/components/JSXPreview/PreviewPane.tsx:188` — Effectively no sandbox.

- [ ] 36. **Hardcoded test credentials in E2E fixture** — `webapp/e2e/fixtures/auth.ts:15-19` — `TestPass123!` committed to source.

- [ ] 37. **Missing tenant isolation on build/project lookups** — `backend/tasks/secure_build_tasks.py:70,76` — Build and project loaded by ID only, no `tenant_id` filter.

- [ ] 38. **Unsafe from_dict model creation** — `backend/models/base.py:107-113` — Allows setting `id`, `tenant_id`, `role`, `is_active` from untrusted dicts.

- [ ] 39. **Environment variables stored unencrypted in DB** — `backend/models/project.py:43`, `backend/models/build.py:54` — `environment_vars` (may contain secrets) stored as plaintext JSON.

- [ ] 40. **API key hashed with unsalted SHA-256** — `backend/models/api_key.py:93` — Vulnerable to rainbow table attacks.

- [ ] 41. **User-controlled environment_vars in ProjectUpdate** — `backend/schemas/schemas.py:173-175` — Free-form `Dict[str, Any]` injected into build environments.

- [ ] 42. **Exception messages leaked in build tasks** — `backend/tasks/secure_build_tasks.py:125,274-280` — `str(e)` stored as build error and returned to client.

- [ ] 43. **Auth store login/signup missing CSRF header** — `webapp/src/lib/auth.ts:47-57` — `authFetch` sends cookies but no `X-CSRF-Token`.

---

## MEDIUM-SEC — Violates security best practices

- [ ] 44. **Tokens returned in registration response body (not cookies)** — `backend/api/v1/auth.py:131-136` — XSS can steal tokens from registration flow.

- [ ] 45. **IP address from X-Real-IP trusted without validation** — `backend/api/v1/auth.py:157` — Spoofable header used for brute-force detection.

- [ ] 46. **No role validation on team invite** — `backend/api/v1/team.py:17` — `role` field accepts arbitrary strings including `"owner"`.

- [ ] 47. **Mass assignment via unconstrained setattr** — `backend/api/v1/projects.py:193-195` — `setattr` loop doesn't enforce field allowlist.

- [ ] 48. **Missing permission check on archive/restore** — `backend/api/v1/projects.py:247-272` — Any tenant member can archive/restore any project.

- [ ] 49. **Singleton sandbox shared across all users** — `backend/api/v1/sandbox.py:66-83` — All users share one sandbox; `reset=True` destroys others' sessions.

- [ ] 50. **Idempotency cache key not scoped to user/tenant** — `backend/middleware/idempotency.py:198` — Cross-tenant cache poisoning possible.

- [ ] 51. **Error messages leak permission/role names** — `backend/middleware/auth.py:70-71,78` — Exposes authorization model to attackers.

- [ ] 52. **User state oracle via differentiated error messages** — `backend/middleware/auth.py:135-141` — "not found" vs "inactive" vs "locked" enables user enumeration.

- [ ] 53. **MD5 used in rate limiter** — `backend/security/rate_limiter.py:242` — MD5 is cryptographically broken; may fail compliance audits.

- [ ] 54. **Sandbox blocked_commands uses trivially bypassable substring matching** — `backend/safety_governance.py:600-669` — Blocklist approach, easily bypassed with arg rearrangement.

- [ ] 55. **Secret key length logged** — `backend/auth/jwt_handler.py:39,42` — Narrows brute-force search space.

- [ ] 56. **JWT algorithm hardcoded to HS256** — `backend/auth/jwt_handler.py:21` — Symmetric algorithm; compromised verifier can forge tokens.

- [ ] 57. **Token lifetime mismatch** — Access JWT = 60 min, cookie max-age = 30 min in `security_hardening.py`.

- [ ] 58. **No validation of success_url/cancel_url in billing** — `backend/billing/stripe_service.py:177-222` — Open redirect via Stripe Checkout.

- [ ] 59. **No upper bound on presigned URL expiration** — `backend/storage/s3_storage.py:317` — URLs valid for years possible.

- [ ] 60. **No validation of presigned URL method parameter** — `backend/storage/s3_storage.py:316` — Could generate destructive presigned URLs.

- [ ] 61. **Stored XSS in generated build HTML** — `backend/tasks/secure_build_tasks.py:328-340,362-375` — `project.name`/`description` interpolated into HTML/JSX without escaping.

- [ ] 62. **SwarmProject repo_path stored without validation** — `backend/models/swarm.py:38`, `backend/api/v1/swarm.py:353,386` — Path traversal for patch application and indexing.

- [ ] 63. **SwarmProject test_commands stored unsanitized** — `backend/models/swarm.py:50` — Shell commands stored in DB, later executed.

- [ ] 64. **WebSocket authentication bypass in non-production** — `backend/api/v1/jsx_preview.py:320-326` — Anonymous WS connections accepted if `ENVIRONMENT != "production"`.

- [ ] 65. **Docker container has SETUID/SETGID capabilities** — `backend/sandbox/docker_runner.py:138` — Enables privilege escalation within container.

- [ ] 66. **No Content Security Policy (CSP) defined** — `webapp/next.config.js`, `webapp/src/app/layout.tsx` — No CSP headers, clickjacking possible.

- [ ] 67. **Electron missing sandbox: true and other hardening** — `webapp/electron/main.js:8-17` — Missing `sandbox: true`, explicit `webSecurity: true`.

- [ ] 68. **Electron preload exposes process.platform and isDev** — `webapp/electron/preload.js:25-28` — Reveals OS and debug mode to renderer.

- [ ] 69. **Static CSRF token value '1'** — `webapp/src/lib/apiClient.ts:27` — Not a real CSRF token; relies solely on custom-header approach.

- [ ] 70. **Multiple inconsistent API base URLs** — Some files use `:8001`, others `:8000`. Missing env var falls back to localhost.

- [ ] 71. **PII (email) logged in auth events** — `backend/api/v1/auth.py:119,266,342,364,414,446,494` — Violates GDPR/privacy requirements.

- [ ] 72. **User email in __repr__** — `backend/models/user.py:69-70` — Exposed in logs and tracebacks.

- [ ] 73. **Unvalidated ProjectCreate build_config/design_data** — `backend/schemas/schemas.py:162-165` — No size limits or schema enforcement.

- [ ] 74. **API key stored as plaintext instance attribute** — `backend/agents/spec_agent.py:22-23` — Key exposed via serialization/debugging.

- [ ] 75. **Sandbox state update endpoint with no granular authorization** — `backend/api/v1/sandbox.py:255-272` — Arbitrary key-value updates to runtime state.

---

## LOW-SEC — Hardening improvements

- [ ] 76. **datetime.utcnow() deprecated in Python 3.12+** — Used throughout `jwt_handler.py`, `models/base.py`, `models/user.py`. Replace with `datetime.now(timezone.utc)`.

- [ ] 77. **Rate limit decorator missing functools.wraps** — `backend/security/rate_limiter.py:383-418` — Breaks FastAPI OpenAPI schema generation.

- [ ] 78. **API tokens with expires_at=0 never expire** — `backend/safety_governance.py:474,531,922` — Leaked tokens live forever.

- [ ] 79. **Audit log persistence is best-effort** — `backend/safety_governance.py:141-146` — Security events silently dropped if disk full.

- [ ] 80. **API key usage tracking commented out** — `backend/middleware/auth.py:340-342` — Cannot detect compromised keys.

- [ ] 81. **Password reset token/password sent as query params** — `backend/api/v1/auth.py:454-458,382-385` — Appears in server logs and browser history.

- [ ] 82. **Import errors silently swallowed for routers** — `backend/api/v1/__init__.py:25-26` — Could silently disable auth router in production.

- [ ] 83. **No validation on trial_days** — `backend/api/v1/billing.py:27-29` — User can set `trial_days=99999`.

- [ ] 84. **Unbounded event query limit** — `backend/api/v1/swarm.py:285` — `limit=999999999` causes DoS.

- [ ] 85. **sort_by field unvalidated in PaginationParams** — `backend/schemas/schemas.py:289` — Arbitrary column names in ORDER BY.

- [ ] 86. **Password policy lacks special character requirement** — `backend/schemas/schemas.py:28-35` — Only uppercase + digit enforced.

- [ ] 87. **No slug format validation** — `backend/schemas/schemas.py:111` — Spaces, path separators allowed.

- [ ] 88. **Predictable username generation** — `backend/api/v1/auth.py:94` — Username = email prefix.

- [ ] 89. **__dict__ serialization exposes internals** — `backend/api/v1/swarm.py:389` — Internal attributes leaked.

- [ ] 90. **Bare except clause** — `backend/sandbox/docker_runner.py:199` — Catches SystemExit/KeyboardInterrupt.

- [ ] 91. **Electron DevTools exposed in production builds** — `webapp/electron/main.js:69-70` — Users can inspect network/modify state.

- [ ] 92. **Electron auto-update lacks visible signature verification** — `webapp/electron/main.js:138-151` — No code signing config.

- [ ] 93. **next@14.0.4 outdated with known CVEs** — `webapp/package.json:33` — Multiple security fixes in 14.1+.

- [ ] 94. **Unused axios dependency** — `webapp/package.json:29` — Increases attack surface.

- [ ] 95. **localStorage used for clipboard/autosave without encryption** — `webapp/src/lib/hooks/useDesigner.ts:539,544` — Exfiltrable via XSS.

- [ ] 96. **Missing noreferrer on window.open calls** — `webapp/src/components/JSXPreview/PreviewPane.tsx:47`, etc. — Leaks Referer header.

- [ ] 97. **Electron IPC exposes filesystem paths** — `webapp/electron/main.js:99-101` — `get-app-path` returns full path.

- [ ] 98. **.env.example defaults to HTTP** — `webapp/.env.example:5-6` — Developers may copy to production.

- [ ] 99. **increment_usage accepts negative amounts** — `backend/models/tenant.py:83` — Can decrement usage counters.

- [ ] 100. **No validation of API key scope values** — `backend/schemas/schemas.py:252` — Arbitrary scope strings accepted.

---

## GENERAL ISSUES — Bugs, architecture, code quality

- [ ] 101. **Version mismatch** — `package.json` says `40.4.0`, `pyproject.toml` says `21.2.0`, CHANGELOG says `40.5.13`. Versions should be consistent.

- [ ] 102. **Exception detail printing to stdout** — `backend/agents/spec_agent.py:64-65` — `print(f'Warning: AI generation failed...')` in production code.

- [ ] 103. **Default SQLite path uses cwd** — `backend/build_store.py:41-57` — Data files in unpredictable locations.

- [ ] 104. **Hardcoded lockout threshold/duration** — `backend/models/user.py:89-92` — Should be configurable.

- [ ] 105. **UserCreate schema lacks password complexity validation** — `backend/schemas/schemas.py:77` — Inconsistent with UserRegister.

---

<!-- STATUS
total: 105
completed: 0
critical_remaining: 18
high_remaining: 25
-->
