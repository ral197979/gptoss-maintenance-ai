# Improvements — Ranked by Impact

## [DONE] 1. Fix JS template design violations (rounded-full, shadow-primary, fw800) — 8 files
## [DONE] 2. Remove phone frame glow, glassmorphism, bubble UI from 32 HTML pages
## [DONE] 3. Remove scanline CRT overlay, green hacker accent, mono font abuse from admin pages
## [DONE] 4. Fix missing <body> tag in provider-login.html
## [DONE] 5. Clean up 4 orphaned JS files (app.js, dynamic-*.js, regional-pricing-client.js)
## [DONE] 6. Fix radial gradient decorations, orange glow shadows across 8 pages
## [DONE] 7. Remove 8 hardcoded teal rgba(45,212,191) values bypassing CSS variable system
## [DONE] 8. Remove glassmorphism backdrop-filter from video-call.html
## [DONE] 9. Replace vibrant gradients (amber, green, purple) with solid colors
## [DONE] 10. Replace purple status badges and tier colors with blue/slate variants
## [DONE] 11. Replace non-semantic amber colors with blue variants
## [DONE] 12. Remove all emoji characters from UI
## [DONE] 13. Add try/catch network error handling to 6 JS API utility functions
## [DONE] 14. Convert 15+ bare print() to proper logging across 7 backend modules
## [DONE] 15. Fix version consistency (VERSION file → app.py, health endpoint)
## [DONE] 16. Fix TestingConfig SQLite pool_size incompatibility
## [DONE] 17. Add accessibility: alt attributes on dynamic images, aria-labels on modal close buttons
## [DONE] 18. Fix provider-login.js event binding bug (handleLogin(event) → handleLogin(e))
## [DONE] 19. Archive 33 legacy markdown files from project root to docs/archive/
## [DONE] 20. Remove _ARCHIVED and _unused JS directories (240KB dead code)
## [DONE] 21. Remove stale instance/test.db (1.4MB)
## [DONE] 22. Update .gitignore for .env.* pattern coverage
## [DONE] 23. Fix 173 broken event handlers across 7 pages where inline onclick was removed for CSP but JS bindings were never added (analytics, provider-dashboard, pricing, recurring, provider-login, calendar-settings, swiftfix-premium)
## [DONE] 24. Add loading state to provider-login submit button
## [DONE] 25. Fix tenant_admin.py JWT bypass — exception in decode silently granted super-admin access
## [DONE] 26. Fix provider-login.js fake login on network error — catch block redirected without auth token
## [DONE] 27. Wire provider-login forgot-password to real backend POST /auth/forgot-password endpoint
## [DONE] 28. Add @require_auth to all write endpoints in fleet.py (17 POST/PUT/DELETE routes had no authentication)
## [DONE] 29. Add @require_auth to all write endpoints in inventory.py (16 POST/PUT/DELETE routes had no authentication)
## [DONE] 30. Add @require_auth to staffing.py /categories/init, forecasting.py /record, monetization.py /featured/track
## [DONE] 31. Bind ~30 unbound TODO event handlers in customer-dashboard.js, index.js, booking.js using delegated data-* binding
## [DONE] 32. Fix remaining orange branding defaults (#FB923C) in tenant_admin.py and inventory.py to blue (#3B82F6)
## [DONE] 33. Fix input validation on PUT /auth/me — null-safety guard, type/length checks on full_name, phone, default_location
## [DONE] 34. Fix input validation on POST /reviews/submit — null-safety guard, rating 1-5 range check, sub-rating validation, text length cap
## [DONE] 35. Add @require_auth to POST /reviews/<id>/respond — was using internal _get_current_provider() instead of canonical JWT auth
## [DONE] 36. Fix SQL injection in retention.py — archived_at = '{now}' string interpolation replaced with :now bind parameter
## [DONE] 37. Fix QuickBooks query injection in invoicing.py — unescaped email in SOQL query now escapes single quotes
## [DONE] 38. Cap search query length (200 chars) on all LIKE endpoints — search.py, admin.py, inventory.py, staffing.py to prevent DoS
## [DONE] 39. Add DEMO MODE banner to 6 JS files with silent demo fallbacks — provider-profile, provider-search, booking, customer-dashboard, my-assets, asset-passport now show visible indicator
## [DONE] 40. Fix sendMessage() silent failure in customer-dashboard.js — now shows toast on API error instead of silently discarding
## [DONE] 41. Add @require_auth to video.py write endpoints — create_room, send_signal, end_room, heartbeat were fully unauthenticated
## [DONE] 42. Add @require_auth to ads.py POST /click/<id>/convert — unauthenticated conversion marking
## [DONE] 43. Fix notifications_enhanced.py TypeError — 4 routes accepted current_user param but @require_auth doesn't pass it
## [DONE] 44. Add rate limiting (12/min) to tracking_routes.py location updates — prevent GPS flood DoS
## [DONE] 45. Remove dead MongoDB ObjectId shim from tracking_routes.py — never used, PostgreSQL only
## [DONE] 46. Fix navigation.py self._calculate_eta crash — was calling self.method on a standalone function
## [DONE] 47. Fix navigation.py contact_provider stub — now persists messages to Message model instead of returning fake success
## [DONE] 48. Fix features.py broken current_user param pattern — 13 route functions accepted current_user param that @require_auth never passes (same bug as notifications_enhanced.py)
## [DONE] 49. Add @require_auth to booking_inventory.py write endpoints — 5 POST/DELETE routes (upsert, delete, reserve, consume, return) had no authentication
## [DONE] 50. Fix admin-ops.js XSS — innerHTML interpolated state.apiUrl, state.adminUser, label, val without escaping; now wrapped in h()
## [DONE] 51. Fix regional_pricing.py input validation — lat/lon/years_experience accepted arbitrary types; now validated with float() conversion
## [DONE] 52. Fix analytics.js XSS — all innerHTML assignments (revenue chart, donut legend, provider table, services table, activity feed) used unescaped API data; added h() escape function and wrapped all interpolated values
## [DONE] 53. Add input length caps to push.py send/broadcast — title (200), body (1000), url (500), type (50), tag (100) had no limits, enabling DoS via oversized payloads
## [DONE] 54. Fix dispatch.py GPS coordinate validation — lat/lng stored without type check or range validation; now validates float() conversion and -90..90 / -180..180 range
## [DONE] 55. Fix paymongo.py unhandled float ValueError — sr.total_price/sr.price float() conversion could raise on malformed data; now wrapped in try/except
## [DONE] 56. Fix two_factor.py silent JSON parse error — recovery codes parse failure was silently ignored; now logs warning for debugging
## [DONE] 57. Fix reviews.py broken current_user param pattern — 9 route functions accepted current_user param that @require_auth never passes (same bug as notifications_enhanced.py and features.py)
## [DONE] 58. Fix swiftfix-premium.js XSS — innerHTML interpolated service names, provider names, message previews without escaping; added h() function and wrapped all values
## [DONE] 59. Fix oauth.py /unlink manual JWT parsing — replaced 15 lines of hand-rolled token decode with canonical @require_auth + g.user_id
## [DONE] 60. Fix monetization.py missing _current_user_for_route — custom require_auth decorator called undefined function, crashing every monetization endpoint with NameError
## [DONE] 61. Fix search.py missing _current_user_for_route — search_my_requests() called undefined function, crashing with NameError
## [DONE] 62. Fix fleet.py unguarded float() — liters and price_per_liter float() conversion could raise ValueError on malformed input
## [DONE] 63. Fix inventory.py unguarded float() — quantity (adjust_stock) and quantity_received (receive_purchase_order) float() conversion could raise ValueError on malformed input
## [DONE] 64. Fix staffing.py unguarded int()/float() — headcount int() and duration_hours float() conversion could raise ValueError on malformed input
## [DONE] 65. Fix forecasting.py unguarded int() — days_ahead, days_history, days query params could raise ValueError on malformed input (4 locations across 3 endpoints)
## [DONE] 66. Fix retention_routes.py unguarded int() — retention_days in PATCH body could raise ValueError on malformed input
## [DONE] 67. Fix disputes.py unguarded int() — page and per_page query params could raise ValueError on malformed input
## [DONE] 68. Fix admin-ops.js remaining XSS — e.message in error catch blocks, retention policy data (resource_type, action, retention_days) interpolated into innerHTML without h() escaping; also secured log() and toast() functions
## [DONE] 69. Fix asset-passport.js XSS — asset name, brand/model, serial number, location, record title/description/findings, parts, performer name, document title/type/URL, compliance notes all interpolated into innerHTML without escaping
## [DONE] 70. Fix my-assets.js XSS — asset name, status, brand/model, serial number, location interpolated into innerHTML without escaping; also sanitized asset ID in onclick href
## [DONE] 71. Fix calendar-settings.js XSS — provider name, booking ID, event link URL interpolated into innerHTML without escaping
## [DONE] 72. Fix recurring.js XSS — service type label/icon, frequency, location interpolated into innerHTML without escaping; sanitized schedule ID in onclick handlers with parseInt()
## [DONE] 73. Fix booking_inventory.py unguarded float() — quantity_needed, overrides quantity, and quantity_consumed float() conversions could raise ValueError on malformed input (3 locations)
## [DONE] 74. Fix auth.py missing null-safety — request.get_json() on /refresh and /change-password could return None, crashing with AttributeError on .get()
## [DONE] 75. Fix payments.py missing null-safety — request.get_json() on /payment-intent could return None, crashing with AttributeError on .get()
## [DONE] 76. Fix fleet.py missing null-safety — 13 POST/PUT endpoints called request.get_json() without or {} guard, crashing with AttributeError on malformed requests
## [DONE] 77. Fix admin.py unguarded int() — 6 pagination/days params (lines 201, 252-253, 345-346, 405-406, 537, 588-589) could raise ValueError on malformed input
## [DONE] 78. Fix admin.py missing null-safety — request.get_json() on /promo-codes POST and /notifications/send POST could return None
## [DONE] 79. Fix search.py unguarded int()/float() — days (line 370), radius/limit (lines 441-442) could raise ValueError on malformed input
## [DONE] 80. Fix inventory.py unguarded int() — 4 pagination params (items list, transactions list) could raise ValueError on malformed input
## [DONE] 81. Fix inventory.py missing null-safety — 13 request.get_json() calls across CRUD endpoints could return None, crashing with AttributeError
## [DONE] 82. Fix forecasting.py unguarded int() — capacity endpoint days_ahead (line 317) could raise ValueError on malformed input
## [DONE] 83. Fix booking_inventory.py unguarded int() — usage_summary days param (line 428) could raise ValueError on malformed input
## [DONE] 84. Fix notifications_enhanced.py missing null-safety — 3 request.get_json() calls (send, booking-confirmation, payment-receipt) could return None
## [DONE] 85. Fix monetization.py missing null-safety — 6 request.get_json() calls (subscribe, cancel, purchase, track, membership subscribe, commission calculate) could return None
## [DONE] 86. Fix monetization.py unguarded int() — analytics revenue days param (line 823) could raise ValueError on malformed input
## [DONE] 87. Fix staffing.py null-safety — 5 request.get_json() calls (create/update worker, create booking, update booking status, create review) could return None
## [DONE] 88. Fix staffing.py numeric validation — hourly_rate, daily_rate, years_experience passed to StaffingWorker without type validation, could cause database type mismatch
## [DONE] 89. Fix reviews.py null-safety — 3 request.get_json() calls (submit, update, report review) could return None
## [DONE] 90. Fix providers_enhanced.py null-safety — 4 request.get_json() calls (register, login, update profile, set availability) could return None
## [DONE] 91. Fix navigation.py null-safety — 1 request.get_json() call (cancel request) could return None
## [DONE] 92. Fix features.py null-safety — 2 request.get_json() calls (create/update recurring schedule) could return None
## [DONE] 93. Fix tracking_routes.py null-safety — 3 request.get_json() calls (update location, mark arrived, start tracking) could return None
## [DONE] 94. Fix payments.py remaining null-safety — 1 request.get_json() call (create refund) could return None (inconsistent with line 46 which already had `or {}`)
## [DONE] 95. Fix v24_routes.py str(e) info leakage — 29 error responses exposed raw exception strings via 'details' key
## [DONE] 96. Fix reviews.py str(e) info leakage — 6 error responses exposed raw exception strings
## [DONE] 97. Fix search.py str(e) info leakage — 1 error response exposed exception via 'details' key
## [DONE] 98. Fix booking_inventory.py str(e) info leakage — 8 error responses used str(e) as error message
## [DONE] 99. Fix tracking_routes.py str(e) info leakage — 9 error responses exposed exception strings
## [DONE] 100. Fix payments.py str(e) info leakage — 13 error responses exposed exception/Stripe internals
## [DONE] 101. Fix oauth.py str(e) info leakage — 6 error responses exposed OAuth exception strings
## [DONE] 102. Fix notifications_enhanced.py str(e) info leakage — 4 error responses exposed exception strings
## [DONE] 103. Fix providers_enhanced.py str(e) info leakage — 4 error responses exposed exception strings
## [DONE] 104. Fix regional_pricing.py str(e) info leakage — 3 error responses exposed exception strings
## [DONE] 105. Fix push.py str(e) info leakage — 1 error response exposed exception string
## [DONE] 106. Fix paymongo.py str(e) info leakage — 2 error responses exposed exception strings
## [DONE] 107. Fix calendar.py str(e) info leakage — 1 error response exposed exception string
## [DONE] 108. Fix disputes.py str(e) info leakage — refund failure response exposed raw exception string in f-string
## [DONE] 109. Fix monetization.py str(e) info leakage — 2 Stripe error responses exposed raw StripeError in f-string
## [DONE] 110. Fix two_factor.py str(exc) info leakage — 5 ValueError/exception responses (confirm, verify, disable, regenerate, init) exposed exception strings
## [DONE] 111. Fix audit_routes.py unguarded int() — hours and batch_size params could raise ValueError on malformed input
## [DONE] 112. Fix health.py str(exc) info leakage — Celery health check endpoint exposed raw exception string to clients
## [DONE] 113. Fix push.py str(e) info leakage — test push endpoint returned internal WebPushException details via err_msg
## [DONE] 114. Fix calendar.py unguarded db.session ops — google disconnect, google callback, outlook disconnect had no try/except, risking silent data loss on commit failure
## [DONE] 115. Fix inventory.py unguarded db.session ops — 9 CRUD operations (category create/update/delete, supplier create/update/deactivate, item create/update/delete) had no try/except
## [DONE] 116. Fix fleet.py unguarded db.session ops — 17 CRUD operations (vehicle, driver, maintenance, fuel, trip, inspection) had no try/except with rollback
## [DONE] 117. Fix fleet.py unguarded int() — 4 pagination params (fuel logs page/per_page, trip logs page/per_page) could raise ValueError on malformed input
## [DONE] 118. Fix retention_routes.py unguarded db.session delete — delete_policy commit had no try/except with rollback
## [DONE] 119. Fix payments.py unguarded db.session commit — set_default_card had no try/except with rollback
## [DONE] 120. Remove ProviderLocationSender.jsx debug console.log — location update acknowledgment data leaked to browser console
## [DONE] 121. Fix dispatch.py unguarded db.session ops — 12 CRUD operations (presence, trip lifecycle, offer lifecycle, ops cell, surge) had no try/except with rollback
## [DONE] 122. Fix staffing.py unguarded db.session ops — 8 CRUD operations (categories, workers, bookings, reviews, v1 bookings) had no try/except with rollback
## [DONE] 123. Fix paymongo.py unguarded db.session ops — 5 payment operations (source, intent, return, refund) had no try/except with rollback
## [DONE] 124. Fix oauth.py unguarded db.session ops — 4 auth operations (social login find/create, email link, unlink) had no try/except with rollback
## [DONE] 125. Fix disputes.py unguarded db.session ops — 4 operations (raise, review, resolve, dismiss) had no try/except with rollback
## [DONE] 126. Fix push.py unguarded db.session ops — 3 operations (unsubscribe, send expired cleanup, broadcast expired cleanup) had no try/except with rollback
## [DONE] 127. Fix monetization.py unguarded db.session ops — 2 operations (cancel_membership, upgrade_subscription) had no try/except with rollback
## [DONE] 128. Fix fleet.py required field validation — 7 POST/PUT endpoints (create vehicle/driver/maintenance/fuel_log/trip/inspection + update_vehicle_status) had no guards on required data keys, risking KeyError 500s
## [DONE] 129. Fix inventory.py required field validation — data['name'] on create_category/supplier/item + data['status'] on update_po_status had no guards, risking KeyError 500s
## [DONE] 130. Fix inventory.py 7 unguarded db.session.commit() — adjust_stock, create/update/receive PO, create/update/finalize stocktake had no try/except with rollback
## [DONE] 131. Fix staffing.py required field validation — create_worker (5 fields), create_booking (5 fields + datetime.strptime ValueError), create_review (2 fields) had no guards
## [DONE] 132. Fix dispatch.py unguarded int()/float() — presence stale_seconds/limit, ops_logs limit, surge-observe signal/lat/lng could raise ValueError on malformed input
## [DONE] 133. Fix calendar.py unguarded int() — duration_minutes in 3 sync endpoints (google/outlook/provider) could raise ValueError on malformed input
## [DONE] 134. Fix features.py unguarded int() — notifications limit param could raise ValueError on malformed input
## [DONE] 135. Fix providers_enhanced.py critical NameError — get_provider_profile() referenced undefined `current_provider` variable, crashing every GET /api/providers/profile request
## [DONE] 136. Fix providers_enhanced.py missing @require_auth — stripe_connect_onboard() and stripe_connect_status() had no auth decorator despite accessing g.user_id
## [DONE] 137. Fix provider-dashboard.js XSS — customer_name, location (innerHTML), customer_phone (onclick attribute) injected without h() escape function
## [DONE] 138. Fix admin.py required field validation — promo code (code, discount_type, discount_value) and notification (title, message) endpoints had unguarded bracket access
## [DONE] 139. Fix dispatch.py create_trip unguarded float() — base_fare, urgency_multiplier could raise ValueError on malformed input
## [DONE] 140. Fix reviews.py unguarded int() pagination — page, per_page in get_provider_reviews could raise ValueError
## [DONE] 141. Fix monetization.py Decimal(str(None)) crash — calculate_commission service_amount validated + track_featured_listing missing db.session.rollback() added
## [DONE] 142. Fix errors.py global ValueError handler — str(error) sent to client replaced with generic 'Invalid input value'
## [DONE] 143. Fix ValidationError(str(e)) info leakage — auth.py (4), services.py (5), assets.py (6), ads.py (2) replaced with generic messages
## [DONE] 144. Fix paymongo.py details:resp leakage — 3 endpoints returned raw PayMongo API error body to clients, now removed
## [DONE] 145. Fix calendar.py _cal_request helper — str(exc) returned in error dict potentially forwarded to clients, replaced with generic message
## [DONE] 146. Fix owner-kpi.js critical duplicate content — entire file duplicated (lines 388-769 = lines 1-386), causing const redeclaration SyntaxError that crashed KPI dashboard
## [DONE] 147. Fix owner-kpi.js XSS — r.status, health status values, d.date injected into innerHTML without h() escape
## [DONE] 148. Fix customer-dashboard.js XSS — b.service_type injected raw into onclick URL attributes (2 instances), now uses encodeURIComponent()
## [DONE] 149. Fix index.js XSS — s.icon (3 instances), s.subcategory/s.category (4 instances) injected into innerHTML without h() escape
## [DONE] 150. Fix config.py DesktopConfig hardcoded fallback secret key — replaced with os.urandom(32).hex() for safe random generation
## [DONE] 151. Fix e.message info leakage in oauth.js — 4 showSocialError(e.message) calls replaced with generic messages
## [DONE] 152. Fix e.message info leakage in video-call.js — err.message in showToast replaced with generic message
## [DONE] 153. Fix e.message info leakage in index.js — 2 showToast(e.message) calls in login/register replaced with generic messages
## [DONE] 154. Fix e.message info leakage in booking.js — e.message in payment setup showToast replaced with generic message
## [DONE] 155. Fix e.message info leakage in owner-kpi.js — 2 e.message leaks (connection toast, demo banner) replaced with generic messages
## [DONE] 156. Fix e.message info leakage in analytics.js — err.message in demo banner replaced with generic message
## [DONE] 157. Fix e.message info leakage in payout-management.html — 2 showToast(e.message) calls replaced with generic messages
## [DONE] 158. Fix e.message info leakage in card-payment.html — e.message in showToast replaced with generic message
## [DONE] 159. Add @require_auth to fleet.py dashboard + 3 report routes (compliance, fuel-analysis, utilization)
## [DONE] 160. Add @require_auth to inventory.py dashboard + 2 report routes (low-stock, valuation)
## [DONE] 161. Add @require_auth to staffing.py stats route
## [DONE] 162. Add Authorization headers to inventory-management.html apiFetch — was sending unauthenticated requests to protected endpoints
## [DONE] 163. Add Authorization headers to fleet-management.html apiFetch — was sending unauthenticated requests to protected endpoints
## [DEFERRED] 164. Migrate remaining 300+ inline onclick handlers to JS event listeners for full CSP compliance
## [DEFERRED] 165. Add loading skeletons to owner/admin pages that lack them
## [DEFERRED] 166. Full accessibility audit — aria labels, focus traps on modals, keyboard navigation
## [DEFERRED] 167. Error boundary/toast standardization across all API-calling pages
## [DEFERRED] 168. Extract shared showToast/renderEmpty utilities into sf-utils.js (currently duplicated in 19 files)
