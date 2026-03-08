# Security Audit Findings

## CRITICAL-SEC

- [ ] [CRITICAL-SEC] RBAC `has_permission()` always returns `True` — every authorization check in the entire application is bypassed — backend/app/services/rbac_service.py:11
- [ ] [CRITICAL-SEC] Rate limiter decorator is a no-op (returns function unmodified) — all rate limiting is non-functional — backend/app/services/rate_limiter.py:4
- [ ] [CRITICAL-SEC] User registration allows arbitrary role assignment via `data.get('role', 'user')` — attacker can register as admin — backend/app/routes/auth_routes.py:38
- [ ] [CRITICAL-SEC] Token revocation fails open when Redis unavailable — `is_token_revoked()` returns `False` when `redis_client is None`, revoked tokens remain valid — backend/app/services/jwt_refresh.py:174
- [ ] [CRITICAL-SEC] Tenant ID resolved from unauthenticated `X-Tenant-ID` header — any client can impersonate any tenant — backend/app/middleware/tenant_middleware.py:12
- [ ] [CRITICAL-SEC] JWT token passed via URL query string in WebSocket auth — tokens leak to logs, browser history, referer headers — backend/app/websocket_handlers.py:24
- [ ] [CRITICAL-SEC] Hardcoded fallback database credentials `postgresql://marketplace:marketplace@localhost:5432/marketplace_db` — backend/app/__init__.py:63
- [ ] [CRITICAL-SEC] WebAuthn signature verification stub always returns `True` — complete biometric authentication bypass — backend/app/services/biometric_media_service.py:151
- [ ] [CRITICAL-SEC] Hardcoded VAPID private key placeholder `"VAPID_PRIVATE_KEY"` used as actual key — allows forged push notifications — backend/app/services/mobile_device_service.py:337
- [ ] [CRITICAL-SEC] `eval()` called on untrusted video metadata from FFprobe output — arbitrary code execution via crafted video — backend/app/services/video_service.py:69
- [ ] [CRITICAL-SEC] Webhook signature verification stub always returns `True` — forged webhook payloads accepted — backend/app/services/video_conferencing_service.py:254
- [ ] [CRITICAL-SEC] Meeting token validation stub always returns `True` — unauthorized users can join any meeting — backend/app/services/video_conferencing_service.py:279
- [ ] [CRITICAL-SEC] Chatbot `send_message()` endpoint has NO `@jwt_required()` — unauthenticated access to AI backend — backend/app/routes/chatbot_routes.py:16
- [ ] [CRITICAL-SEC] IDOR: biometric `revoke_credential()` has no ownership check — any user can revoke any credential — backend/app/routes/biometric_routes.py:120
- [ ] [CRITICAL-SEC] IDOR: `send_notification()` has no admin check — any authenticated user can push-notify any user — backend/app/routes/push_notification_routes.py:55
- [ ] [CRITICAL-SEC] IDOR: `get_gateway_analytics()` has no admin check — any user can see all transaction statistics — backend/app/routes/payment_gateway_routes.py:545
- [ ] [CRITICAL-SEC] IDOR: goal_tracking endpoints (get_goal_board, add_goal, create_milestone, get_progress) have zero ownership checks — backend/app/routes/goal_tracking_routes.py:44
- [ ] [CRITICAL-SEC] IDOR: habit endpoints (log_habit, get_calendar, get_statistics, get_insights) have zero ownership checks — backend/app/routes/habit_routes.py:48
- [ ] [CRITICAL-SEC] IDOR: `update_goal_progress()` has no ownership check — any user can update any goal — backend/app/routes/progress_assessment_routes.py:270
- [ ] [CRITICAL-SEC] Missing tenant isolation on Listing access — cross-tenant listing reads via `Listing.query.get()` — backend/app/routes/listing_routes.py:106
- [ ] [CRITICAL-SEC] Missing tenant isolation on Transaction creation — cross-tenant booking via unscoped `Listing.query.get()` — backend/app/routes/transaction_routes.py:62
- [ ] [CRITICAL-SEC] Jinja2 Environment created without `autoescape=True` — all email template variables render as raw HTML (stored XSS) — backend/app/email/email_service.py:42
- [ ] [CRITICAL-SEC] Admin notification builds HTML via f-string `f"<p>{message}</p>"` without escaping — HTML injection — backend/app/email/email_service.py:125
- [ ] [CRITICAL-SEC] API key stored in plaintext (not hashed) in database — backend/app/models/api_key.py:13
- [ ] [CRITICAL-SEC] OAuth access_token and refresh_token stored in plaintext (comment says "encrypted in production" but no encryption exists) — backend/app/models/calendar_connection.py:28
- [ ] [CRITICAL-SEC] Zoom meeting password stored in plaintext — backend/app/models/zoom_meeting.py:22
- [ ] [CRITICAL-SEC] OAuth client_secret stored in plaintext (comment says "Encrypted" but no encryption) — backend/app/models/enterprise_sso_models.py:34
- [ ] [CRITICAL-SEC] LDAP bind password stored in plaintext (comment says "Encrypted" but no encryption) — backend/app/models/enterprise_sso_models.py:43
- [ ] [CRITICAL-SEC] DirectorySync API key and secret stored in plaintext — backend/app/models/enterprise_sso_models.py:180
- [ ] [CRITICAL-SEC] Webhook HMAC secret stored in plaintext — backend/app/models/enterprise_billing_api_models.py:338
- [ ] [CRITICAL-SEC] SSL certificate stored in plaintext (comment says "Encrypted" but no encryption) — backend/app/models/enterprise_organization_models.py:315
- [ ] [CRITICAL-SEC] Video room password stored in plaintext — backend/app/models/coach_models_v4_2.py:317
- [ ] [CRITICAL-SEC] 26 models missing `tenant_id` column — cross-tenant data leakage across Notification, PushSubscription, AuditLog, PaymentPlan, Installment, PaymentMethod, DiscountCode, DiscountRedemption, SubscriptionPlan, Subscription, SubscriptionInvoice, SubscriptionEvent, Refund, Dispute, TaxRate, TaxTransaction, TaxExemption, SharedFile, FileDownload, FileComment, MobileDevice, CalendarEvent, PaymentGateway, GatewayTransaction, UserPaymentPreference — backend/app/models/ (multiple files)
- [ ] [CRITICAL-SEC] Firebase API key hardcoded in publicly-served service worker file — frontend/public/firebase-messaging-sw.js:12
- [ ] [CRITICAL-SEC] Auth tokens (access_token, refresh_token) stored in localStorage — any XSS = full account takeover — frontend/src/contexts/AuthContext.jsx:82
- [ ] [CRITICAL-SEC] Refresh token stored identically to access token with no additional protection — frontend/src/services/api.js:41
- [ ] [CRITICAL-SEC] Google API key exposed in client bundle via `REACT_APP_GOOGLE_API_KEY` — frontend/src/utils/googleCalendar.js:10
- [ ] [CRITICAL-SEC] Hardcoded password `'stored_securely'` used as biometric credential — trivially guessable — frontend/src/pages/SettingsPage.jsx:149
- [ ] [CRITICAL-SEC] API key stubs for 14 services embedded in JSX with "View full key" button — frontend/src/pages/admin/AdminAPIManagementPage.jsx:81

## HIGH-SEC

- [ ] [HIGH-SEC] CORS allows wildcard `'*'` by default when `ALLOWED_ORIGINS` not set — backend/app/__init__.py:108
- [ ] [HIGH-SEC] Hardcoded fallback JWT secret `'dev-only-insecure-jwt-key'` used outside production — allows token forging — backend/app/__init__.py:55
- [ ] [HIGH-SEC] Hardcoded fallback Flask SECRET_KEY `'dev-only-insecure-key'` — allows session forging — backend/app/__init__.py:54
- [ ] [HIGH-SEC] Login endpoint has no rate limiting (and rate_limit decorator is a no-op) — unlimited brute-force — backend/app/routes/auth_routes.py:183
- [ ] [HIGH-SEC] Password reset endpoint has no rate limiting — brute-force of reset tokens — backend/app/routes/auth_routes.py:149
- [ ] [HIGH-SEC] Forgot-password endpoint has no rate limiting — email-bombing — backend/app/routes/auth_routes.py:117
- [ ] [HIGH-SEC] Registration endpoint has no rate limiting — mass account creation — backend/app/routes/auth_routes.py:18
- [ ] [HIGH-SEC] No password complexity validation at registration or password reset — backend/app/routes/auth_routes.py:40
- [ ] [HIGH-SEC] `revoke_all_user_tokens()` does not actually revoke tokens — checks JTI set but `is_token_revoked()` never queries the user-level set — backend/app/services/jwt_refresh.py:183
- [ ] [HIGH-SEC] 2FA codes stored in-memory dict — lost on restart, invisible across workers — backend/app/services/two_factor_service.py:28
- [ ] [HIGH-SEC] `validate_backup_code()` is a stub that always returns `False` — no 2FA recovery path — backend/app/services/two_factor_service.py:211
- [ ] [HIGH-SEC] Security middleware only sets 2 headers — missing CSP, HSTS, X-XSS-Protection, Referrer-Policy, Permissions-Policy — backend/app/middleware/security_middleware.py:2
- [ ] [HIGH-SEC] WebSocket `join_conversation` has no membership check — any user can join any conversation — backend/app/websocket_handlers.py:68
- [ ] [HIGH-SEC] WebSocket `send_message` has no membership check — message injection into any conversation — backend/app/websocket_handlers.py:88
- [ ] [HIGH-SEC] WebSocket `handle_notification` allows any user to send notifications to any target_user_id — backend/app/websocket_handlers.py:141
- [ ] [HIGH-SEC] WebSocket `transaction_update` broadcasts to ALL clients (`broadcast=True`) — fabricated status updates visible to everyone — backend/app/websocket_handlers.py:119
- [ ] [HIGH-SEC] str(e) returned in error responses across auth_routes (6 locations), api_key_routes (2), stripe_connect_routes (7), tenant_routes (3), transaction_routes (7), push_notification_routes (3), video_routes (11), zoom_routes (3) — leaks internal error details — backend/app/routes/ (multiple files, ~42 instances)
- [ ] [HIGH-SEC] Missing auth on 12+ location_routes endpoints — all GET endpoints lack `@jwt_required()` — backend/app/routes/location_routes.py:71
- [ ] [HIGH-SEC] Missing auth on biometric get_auth_challenge — accepts arbitrary user_id enabling enumeration — backend/app/routes/biometric_routes.py:58
- [ ] [HIGH-SEC] Missing auth on pricing get_market_analysis — exposes internal pricing data — backend/app/routes/pricing_routes.py:62
- [ ] [HIGH-SEC] Missing auth on tenant get_current_tenant — only `@require_tenant` but no identity verification — backend/app/routes/tenant_routes.py:48
- [ ] [HIGH-SEC] IDOR across 15+ endpoints: session_recording upload/bookmark/track_view, screen_annotation get_session/captures/history, success_achievement publish/certificate, video get_session_recordings, zoom get_session_meetings, whiteboard duplicate, custom_template get_collection/rate_usage, mobile mark_pwa/heartbeat/quick_action — backend/app/routes/ (multiple files)
- [ ] [HIGH-SEC] Missing tenant isolation on 15+ route modules: location, goal_tracking, habit, file_sharing, screen_annotation, whiteboard, session_recording, video, zoom, reporting, referral, success_achievement, progress_assessment, custom_template, analytics — backend/app/routes/ (multiple files)
- [ ] [HIGH-SEC] File upload allows no size limits — file_sharing uses hardcoded `/tmp/file_uploads` — backend/app/routes/file_sharing_routes.py:17
- [ ] [HIGH-SEC] Audit export endpoint has no limit on records — unbounded query can dump entire audit log — backend/app/routes/audit_routes.py:323
- [ ] [HIGH-SEC] Admin routes `per_page` parameter not bounded — user can request unlimited records (DoS) — backend/app/routes/admin_routes.py:129
- [ ] [HIGH-SEC] Path traversal: video `get_thumbnail()` joins user-supplied filename with folder — no sanitization — backend/app/routes/video_routes.py:249
- [ ] [HIGH-SEC] Path traversal: offline_sync file upload uses `file.filename` directly without `secure_filename()` — backend/app/routes/offline_sync_routes.py:297
- [ ] [HIGH-SEC] Stored XSS: review admin email constructs HTML from unescaped user content (reason, review_text) — backend/app/routes/review_routes.py:398
- [ ] [HIGH-SEC] Fernet encryption key falls back to ephemeral `Fernet.generate_key()` on restart — encrypted data unrecoverable — backend/app/services/integration_marketplace_service.py:20
- [ ] [HIGH-SEC] User-supplied address injected into Mapbox URL path without URL-encoding — SSRF/injection risk — backend/app/services/location_service.py:142
- [ ] [HIGH-SEC] SVG, HTML, and JS files allowed in upload extension whitelist — stored XSS — backend/app/services/file_share_service.py:32
- [ ] [HIGH-SEC] File paths for FFmpeg/FFprobe subprocess constructed without sanitization — argument injection — backend/app/services/video_service.py:48
- [ ] [HIGH-SEC] TURN server credentials hardcoded to username "user" / password "pass" — exposed in API responses — backend/app/services/video_conferencing_service.py:267
- [ ] [HIGH-SEC] Virus scanning for file uploads disabled (commented out) — backend/app/services/file_share_service.py:127
- [ ] [HIGH-SEC] Zoom start_url in `to_dict()` exposes host authentication token (ZAK) — backend/app/models/zoom_meeting.py:52
- [ ] [HIGH-SEC] `to_dict()` exposes `stripe_account_id` to all callers — backend/app/models/stripe_account.py:67
- [ ] [HIGH-SEC] `to_dict()` exposes `saved_payment_methods` JSON (may contain payment tokens) — backend/app/models/payment_gateway.py:383
- [ ] [HIGH-SEC] 57 monetary fields use `db.Float` instead of `db.Numeric` across payment_plan_models, subscription_models, refund_dispute_tax_models, enterprise_billing_api_models, payment_gateway, marketplace_models — floating-point rounding errors in financial calculations — backend/app/models/ (multiple files)
- [ ] [HIGH-SEC] Migration `v6_1_0_complete_tenant_isolation` silently continues on failure with bare except — partial tenant isolation — backend/migrations/versions/v6_1_0_complete_tenant_isolation.py:88
- [ ] [HIGH-SEC] Web Push auth_key and p256dh_key stored in plaintext — backend/app/models/notification.py:27
- [ ] [HIGH-SEC] Bank routing number stored in plaintext (misleading "Encrypted" comment) — backend/app/models/payment_plan_models.py:219
- [ ] [HIGH-SEC] Insurance number and tax ID stored in plaintext — backend/app/models/marketplace_models.py:121
- [ ] [HIGH-SEC] WebSocket reads token from localStorage — XSS enables WebSocket hijacking — frontend/src/contexts/WebSocketContext.jsx:33
- [ ] [HIGH-SEC] User email sent to Firebase Analytics and Sentry as user property — PII leakage to third parties — frontend/src/contexts/AnalyticsContext.jsx:79
- [ ] [HIGH-SEC] Service worker caches authenticated API responses without encryption — persists after logout — frontend/public/service-worker.js:49
- [ ] [HIGH-SEC] Sensitive data in IndexedDB (messages, transactions, users) without encryption — frontend/src/utils/indexedDB.js:12
- [ ] [HIGH-SEC] Logout function references undefined `setToken`/`setRefreshToken` — logout silently fails, tokens persist — frontend/src/contexts/AuthContext.jsx:122
- [ ] [HIGH-SEC] Login writes to `access_token`/`refresh_token` keys but logout clears `token`/`refreshToken` keys — tokens never actually cleared — frontend/src/contexts/AuthContext.jsx:34
- [ ] [HIGH-SEC] Zoom API key exposed via `REACT_APP_ZOOM_API_KEY` — embedded in client bundle — frontend/.env.example:11
- [ ] [HIGH-SEC] Promo code generation uses `Math.random()` — not cryptographically secure, codes predictable — frontend/src/utils/promoCodeEngine.js:281
- [ ] [HIGH-SEC] Referral code generation uses `Math.random()` — codes predictable and enumerable — frontend/src/utils/referralSystem.js:20
- [ ] [HIGH-SEC] `notificationclick` handler opens URL from `event.notification.data?.url` without validation — attacker-controlled redirect — frontend/public/service-worker.js:98
- [ ] [HIGH-SEC] Open redirect via server-controlled `notification.action_url` passed to `navigate()` without validation — frontend/src/pages/NotificationsPage.jsx:153
- [ ] [HIGH-SEC] Open redirect via server-returned `authorization_url` for Google/Outlook OAuth — frontend/src/pages/CalendarSettingsPage.jsx:64
- [ ] [HIGH-SEC] Open redirect via server-returned `url`/`onboardingUrl` for Stripe onboarding (3 locations) — frontend/src/pages/coach/PayoutsDashboard.jsx:63
- [ ] [HIGH-SEC] Client-side only ownership check for listing editing — trivially bypassed — frontend/src/pages/EditListingPage.jsx:89
- [ ] [HIGH-SEC] Server-controlled chatbot `s.action` URL used directly in `window.location.href` — frontend/src/components/chat/ChatWidget.jsx:102
- [ ] [HIGH-SEC] User-controlled `profile.website` used as `href` without `javascript:` scheme validation — frontend/src/pages/ProfilePage.jsx:297
- [ ] [HIGH-SEC] Registration form allows self-selected role (customer/provider) — if backend trusts this, privilege escalation — frontend/src/pages/RegisterPage.jsx:194

## MEDIUM-SEC

- [ ] [MEDIUM-SEC] `scope_to_tenant()` silently returns unscoped query when `tenant_id` is `None` — fail-open — backend/app/utils/tenant_utils.py:28
- [ ] [MEDIUM-SEC] `TenantScopedQuery.get()` uses `Query.get()` which bypasses tenant filters — backend/app/utils/tenant_utils.py:82
- [ ] [MEDIUM-SEC] `inject_tenant_context()` catches all exceptions silently — request continues without tenant context — backend/app/middleware/tenant_isolation.py:131
- [ ] [MEDIUM-SEC] Tenant middleware falls back to `'default'` tenant — unauthenticated requests get valid tenant context — backend/app/middleware/tenant_middleware.py:35
- [ ] [MEDIUM-SEC] API key comparison not constant-time — timing attack for key enumeration — backend/app/middleware/api_auth_middleware.py:18
- [ ] [MEDIUM-SEC] Login response returns `user.to_dict()` which may include password hash, 2FA secrets, internal IDs — backend/app/routes/auth_routes.py:203
- [ ] [MEDIUM-SEC] Registration returns access_token before email verification — unverified accounts get full API access — backend/app/routes/auth_routes.py:56
- [ ] [MEDIUM-SEC] Login does not check `email_verified` or `is_active` flags — backend/app/routes/auth_routes.py:194
- [ ] [MEDIUM-SEC] No account lockout after failed login attempts — backend/app/routes/auth_routes.py:183
- [ ] [MEDIUM-SEC] Password reset tokens not invalidated when new one requested — all tokens remain valid concurrently — backend/app/routes/auth_routes.py:131
- [ ] [MEDIUM-SEC] `admin_required`/`coach_required` decorators use `User.query.get()` without tenant validation — cross-tenant admin access — backend/app/services/jwt_refresh.py:322
- [ ] [MEDIUM-SEC] SOC2 audit logger is a stub — only writes to Python logging, no tamper-evident storage — backend/app/services/soc2_audit_logger.py:10
- [ ] [MEDIUM-SEC] Celery tasks log recipient email and phone numbers in plaintext — backend/app/tasks.py:71
- [ ] [MEDIUM-SEC] `track_request` logs client IP without considering proxy headers — backend/app/middleware/usage_tracking_middleware.py:73
- [ ] [MEDIUM-SEC] str(e) returned in error responses across 80+ locations in route files (calendar, currency, listing, location, favorites, notification_prefs, custom_template, promo, report, language, chatbot, assignment, session_recording, whiteboard) — backend/app/routes/ (multiple files)
- [ ] [MEDIUM-SEC] SSRF: transcription `start_realtime_transcription()` accepts `callback_url` from user input — backend/app/routes/transcription_routes.py:263
- [ ] [MEDIUM-SEC] Missing rate limiting on 25+ endpoint groups: chatbot, biometric, file upload, session_recording upload, video upload, transcription upload, change-password, delete-account, stripe_connect, zoom, admin, reporting, analytics, goal_tracking, habit, whiteboard, screen_annotation, progress_assessment, push_notification, referral, success_achievement, custom_template, offline_sync — backend/app/routes/ (multiple files)
- [ ] [MEDIUM-SEC] Missing tenant isolation on additional route modules: transcription, usage_dashboard, message, user notifications, ab_testing — backend/app/routes/ (multiple files)
- [ ] [MEDIUM-SEC] Hardcoded `/tmp/file_uploads` and `/tmp/audio_uploads` shared across processes/tenants — backend/app/routes/file_sharing_routes.py:17
- [ ] [MEDIUM-SEC] Chatbot silent exception swallowing with bare `except: pass` hides auth failures — backend/app/routes/chatbot_routes.py:38
- [ ] [MEDIUM-SEC] Webhook "not configured" message confirms lack of config to external callers — backend/app/routes/stripe_webhook_handler.py:27
- [ ] [MEDIUM-SEC] Race conditions on counter increments: community member_count, discussion_count, event current_attendees, recording view_count, whiteboard total_strokes — backend/app/services/ (5 locations)
- [ ] [MEDIUM-SEC] `hashlib.md5()` used for data version hashing — MD5 broken — backend/app/services/offline_sync_service.py:359
- [ ] [MEDIUM-SEC] Exchange rate API key defaults to `"demo"` when env var missing — backend/app/services/currency_service.py:104
- [ ] [MEDIUM-SEC] Stripe API key set at module-level from env var which may be None — backend/app/services/stripe_connect_service.py:14
- [ ] [MEDIUM-SEC] User_name interpolated into HTML email without escaping — backend/app/services/email_service.py:231
- [ ] [MEDIUM-SEC] Email verification and password reset tokens stored unhashed in database — backend/migrations/versions/v6_0_1_add_auth_fields.py:13
- [ ] [MEDIUM-SEC] Duplicate model definitions: PushSubscription, AuditLog, APIKey — conflicting security properties — backend/app/models/ (3 pairs)
- [ ] [MEDIUM-SEC] `to_dict()` exposes customer_email, customer_name, stripe_customer_id, ip_address, verification_token, tenant settings across multiple models — backend/app/models/ (multiple files)
- [ ] [MEDIUM-SEC] No mass assignment protection on any model — all fields writable if route uses `**kwargs` — backend/app/models/ (all files)
- [ ] [MEDIUM-SEC] Payment gateway config JSON column may contain API credentials — backend/app/models/payment_gateway.py:87
- [ ] [MEDIUM-SEC] Multiple contexts read wrong localStorage key `'token'` instead of `'access_token'` — auth checks always fail — frontend/src/contexts/CurrencyContext.jsx:42
- [ ] [MEDIUM-SEC] WebSocket renders server-controlled `data.sender_name`, `data.message`, `data.transaction_id` directly in toast — frontend/src/contexts/WebSocketContext.jsx:59
- [ ] [MEDIUM-SEC] No CSRF token implementation in API layer — frontend/src/services/api.js:12
- [ ] [MEDIUM-SEC] Google Calendar requests full read+write scope instead of read-only — frontend/src/utils/googleCalendar.js:11
- [ ] [MEDIUM-SEC] IndexedDB data never cleared on logout — data persists across user sessions — frontend/src/contexts/AuthContext.jsx:34
- [ ] [MEDIUM-SEC] Service worker caches all `/api/` responses without distinguishing sensitive endpoints — no cache invalidation on logout — frontend/public/service-worker.js:49
- [ ] [MEDIUM-SEC] Firebase messaging SW uses significantly outdated Firebase 9.0.0 (current is 10.x+) — frontend/public/firebase-messaging-sw.js:7
- [ ] [MEDIUM-SEC] `react-scripts` 5.0.1 bundles older webpack with known vulnerabilities — frontend/package.json:48
- [ ] [MEDIUM-SEC] Reset password token validation skipped on frontend — `setTokenValid(true)` called unconditionally — frontend/src/pages/ResetPasswordPage.jsx:72
- [ ] [MEDIUM-SEC] Server error messages reflected directly to UI across 15+ pages via `err.response?.data?.message` or `error.message` — frontend/src/pages/ (multiple files)
- [ ] [MEDIUM-SEC] RegExp built from unsanitized user input in TranscriptViewer — ReDoS risk — frontend/src/components/media/MediaComponents.jsx:21
- [ ] [MEDIUM-SEC] Zoom meeting password displayed in plaintext in DOM — frontend/src/components/media/MediaComponents.jsx:138
- [ ] [MEDIUM-SEC] Admin announcement `action_url` and push campaign `action_url` accept arbitrary URLs without validation — frontend/src/pages/admin/AdminAnnouncementsPage.jsx:344
- [ ] [MEDIUM-SEC] Listing draft data parsed from localStorage via `JSON.parse` without validation — tampered data injected into form — frontend/src/pages/CreateListingPage.jsx:86
- [ ] [MEDIUM-SEC] `BrandingCustomizer` renders user-supplied `logo_url` in img tag without validation — frontend/src/components/tenant/BrandingCustomizer.jsx:46

## LOW-SEC

- [ ] [LOW-SEC] Email verification uses GET method — should be POST to prevent CSRF/prefetch — backend/app/routes/auth_routes.py:68
- [ ] [LOW-SEC] JWT refresh token has 30-day expiry — excessive window if stolen — backend/app/services/jwt_refresh.py:30
- [ ] [LOW-SEC] Logout relies on client sending `refresh_token_jti` — should be extracted server-side — backend/app/services/jwt_refresh.py:266
- [ ] [LOW-SEC] 2FA `enable_2fa_for_user()` returns TOTP secret in plaintext — backend/app/services/two_factor_service.py:175
- [ ] [LOW-SEC] 2FA `verify_code` leaks remaining attempt count to client — backend/app/services/two_factor_service.py:154
- [ ] [LOW-SEC] `online_users` dict grows unboundedly if disconnect events missed — memory leak / DoS — backend/app/websocket_handlers.py:16
- [ ] [LOW-SEC] `request_online_users` exposes all online user IDs to any authenticated user — backend/app/websocket_handlers.py:135
- [ ] [LOW-SEC] `ensure_tenant_isolation()` references undefined `db` — function would raise NameError — backend/app/middleware/tenant_isolation.py:170
- [ ] [LOW-SEC] `InputValidator` has no `validate_password()` method — password validation completely unimplemented — backend/app/services/input_validator.py:6
- [ ] [LOW-SEC] f-string in SQLAlchemy `ilike()` filters — safe but sets bad pattern (admin, audit, message, search routes) — backend/app/routes/admin_routes.py:140
- [ ] [LOW-SEC] User-Agent stored (truncated to 500 chars) — may contain injection payloads rendered in admin dashboards — backend/app/middleware/usage_tracking_middleware.py:74
- [ ] [LOW-SEC] In-app notifications in unbounded in-memory dict — memory exhaustion — backend/app/services/notification_service.py:51
- [ ] [LOW-SEC] Recording `verify_share_access` stub always returns `valid: True` — bypasses share link validation — backend/app/services/recording_service.py:287
- [ ] [LOW-SEC] Search fallback uses ilike with unescaped `%` and `_` wildcards from user input — LIKE pattern injection — backend/app/services/search_service.py:244
- [ ] [LOW-SEC] Stripe API key set globally on module — persists across requests — backend/app/models/api_overage.py:236
- [ ] [LOW-SEC] CalendarConnection `to_dict` can expose OAuth tokens when `include_tokens=True` — backend/app/models/calendar_connection.py:93
- [ ] [LOW-SEC] No explicit ON DELETE behavior for most foreign keys — orphaned records risk — backend/app/models/ (multiple files)
- [ ] [LOW-SEC] `console.log` statements in service workers leak info in production — frontend/public/service-worker.js:22
- [ ] [LOW-SEC] Sentry DSN embedded in client bundle — can be abused to flood project with fake events — frontend/src/contexts/AnalyticsContext.jsx:41
- [ ] [LOW-SEC] i18n debug mode enabled in development — leaks internal key structure if dev build deployed — frontend/src/i18n.js:73
- [ ] [LOW-SEC] `index.html` lacks security meta tags (CSP, X-Content-Type-Options, Referrer-Policy) — frontend/public/index.html:1
- [ ] [LOW-SEC] Native Capacitor storage (SharedPreferences/UserDefaults) not encrypted — tokens stored plaintext on device — frontend/src/utils/storage.js:19
- [ ] [LOW-SEC] i18n `escapeValue` set to `false` — XSS risk if translations ever rendered via dangerouslySetInnerHTML — frontend/src/i18n.js:64
- [ ] [LOW-SEC] AdminRoute/PrivateRoute checks are client-side only — trivially bypassed — frontend/src/components/common/AdminRoute.jsx:9
- [ ] [LOW-SEC] PerformanceMonitor exposes JS heap usage metrics — useful for attacker profiling — frontend/src/components/monitoring/PerformanceMonitor.jsx:112
- [ ] [LOW-SEC] Phone number exposed in ProfilePage for any viewer (email is gated behind isOwnProfile but phone is not) — frontend/src/pages/ProfilePage.jsx:289

---

# General Issues (to be filled in next iteration)

<!-- STATUS
total: 149
completed: 0
critical_remaining: 39
high_remaining: 58
-->
