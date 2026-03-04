# SwiftFix v1.11.0 — Build Report

## Summary

Security hardening of video, ads, and tracking routes; runtime crash fixes in notifications and navigation modules; dead code removal.

## Changes

### S-09 — Add Auth to Video Signaling Routes (CRITICAL)

**Problem:** All 4 write endpoints in `video.py` (`POST /rooms`, `POST /signal`, `PUT /end`, `POST /heartbeat`) had no `@require_auth` decorator. Any anonymous user could create video rooms, send signaling messages, end active calls, or keep rooms alive indefinitely.

**Fix:** Added `from backend.middleware.auth import require_auth` and `@require_auth` to all 4 endpoints. GET endpoints (room info, signal polling) left accessible for peer joining flow.

### S-10 — Add Auth to Ad Conversion Marking

**Problem:** `POST /ads/click/<id>/convert` had no authentication. Anyone could mark ad clicks as converted, poisoning conversion metrics and ad performance analytics.

**Fix:** Added `@require_auth` decorator.

### S-11 — Rate Limit GPS Location Updates

**Problem:** `POST /tracking/provider/<id>/update` is called every 5 seconds per provider. No rate limiting meant a malicious provider (or bot) could flood the endpoint with location updates, causing database strain.

**Fix:** Added `@limiter.limit("12 per minute")` — allows normal 5-second intervals while preventing abuse.

### Fix notifications_enhanced.py TypeError

**Problem:** All 4 route functions accepted `current_user` as a positional parameter, but `@require_auth` only populates `g.user_id` and never passes a User object. Every call to these endpoints would crash with a TypeError.

**Fix:** Removed the `current_user` parameter from all 4 functions. Each now calls `_current_user_for_route()` (already defined in the file) to look up the User from `g.user_id`.

### Fix navigation.py Runtime Crash

**Problem:** Line 63 called `self._calculate_eta()` but `_calculate_eta` is a standalone function, not a class method. This caused a `NameError` crash whenever a customer viewed provider navigation.

**Fix:** Changed to `_calculate_eta()`.

### Fix navigation.py Contact Provider Stub

**Problem:** `POST /request/<id>/contact-provider` accepted a message and returned "Message sent to provider" without actually sending or persisting anything. Users believed their message was delivered.

**Fix:** Now attempts to persist via the `Message` model. Returns `delivered: true` on success or `delivered: false` with "Message queued (delivery pending)" if the model isn't available.

### Remove Dead ObjectId Shim

**Problem:** `tracking_routes.py` contained a 7-line MongoDB `ObjectId` shim (with bson import fallback) that was never called anywhere in the file. The app uses PostgreSQL/SQLAlchemy only.

**Fix:** Removed the entire shim block.

## Files Modified

- `backend/routes/video.py` — `@require_auth` on 4 write endpoints
- `backend/routes/ads.py` — `@require_auth` on conversion endpoint
- `backend/routes/notifications_enhanced.py` — fixed 4 broken function signatures
- `backend/routes/tracking_routes.py` — rate limiting + dead code removal
- `backend/routes/navigation.py` — crash fix + stub replacement + null-safety

## Verification

- All modified Python files pass `py_compile`
- No new dependencies introduced
- No JS files modified in this iteration
