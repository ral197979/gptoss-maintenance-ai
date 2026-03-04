# SwiftFix v1.13.0 — Build Report

## Summary

XSS fix in analytics dashboard; push notification payload validation; GPS coordinate validation in dispatch; error handling improvements in payments and 2FA.

## Changes

### S-15 — Fix analytics.js XSS (CRITICAL)

**Problem:** All innerHTML assignments in `analytics.js` interpolated API-sourced data without escaping. Service types, customer names, provider names, earnings figures, and time labels from API responses were rendered directly into the DOM via template literals. A malicious service name or customer name containing HTML/script tags would execute in the admin dashboard context.

**Affected renders:** Revenue chart bars, donut chart legend, top providers table, top services table, activity feed.

**Fix:** Added `h()` HTML escape function and wrapped all API-sourced values in `h()` before innerHTML interpolation.

### S-16 — Add Input Length Caps to Push Notification Send/Broadcast

**Problem:** `POST /push/send` and `POST /push/broadcast` accepted `title`, `body`, `url`, `type`, and `tag` fields with no length limits. A malicious or buggy caller could send megabyte-sized payloads through to all subscribers, causing DoS.

**Fix:** Added caps: title (200 chars), body (1000 chars), url (500 chars), type (50 chars), tag (100 chars). Applied to both send and broadcast endpoints.

### S-17 — Add GPS Coordinate Validation to Dispatch Presence

**Problem:** `PUT /dispatch/presence` accepted `lat` and `lng` from request JSON and stored them directly without type checking or range validation. Non-numeric values would cause downstream float conversion errors, and out-of-range coordinates would corrupt distance calculations.

**Fix:** Added `float()` conversion with `try/except`, plus range validation (-90..90 for lat, -180..180 for lng). Returns 400 on invalid input.

### Fix paymongo.py Float Conversion

**Problem:** Both `create_source` and `create_checkout` endpoints used `float(sr.total_price or sr.price or 0)` without catching `ValueError`. If either field contained a non-numeric string, the endpoint would crash with an unhandled 500 error.

**Fix:** Wrapped in `try/except (TypeError, ValueError)` returning a 400 response.

### Fix two_factor.py Silent Error

**Problem:** `GET /2fa/status` parsed recovery codes JSON with a bare `except: pass`. If recovery codes were corrupted in the database, the user would see "0 recovery codes remaining" with no server-side indication of the problem.

**Fix:** Added `logger.warning()` with user ID and error message for debugging.

## Files Modified

- `frontend/js/analytics.js` — added `h()` escape function, wrapped all innerHTML interpolations
- `backend/routes/push.py` — input length caps on send + broadcast payloads
- `backend/routes/dispatch.py` — GPS coordinate type + range validation
- `backend/routes/paymongo.py` — float conversion error handling (2 locations)
- `backend/routes/two_factor.py` — recovery codes parse error logging

## Verification

- All modified Python files pass `py_compile`
- No new dependencies introduced
- 56 improvements done, 5 deferred
