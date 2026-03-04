# SwiftFix v1.12.0 — Build Report

## Summary

Auth hardening on features and booking inventory routes; XSS fix in admin ops; input validation on regional pricing.

## Changes

### S-12 — Fix features.py Broken Auth Pattern (CRITICAL)

**Problem:** All 13 route functions in `features.py` (favorites, schedules, notifications, referrals, promo codes) accepted `current_user` as a positional parameter, but `@require_auth` only populates `g.user_id` and never passes a User object. Every call to these endpoints crashed with TypeError. Same bug pattern as `notifications_enhanced.py` fixed in v1.11.0.

**Fix:** Removed `current_user` parameter from all 13 function signatures. Replaced all `current_user.id` references with `_current_user_for_route().id` (helper already defined in the file).

### S-13 — Add Auth to Booking Inventory Write Routes

**Problem:** 5 write endpoints in `booking_inventory.py` (`POST /requirements`, `DELETE /requirements/<id>`, `POST /reserve`, `POST /consume`, `POST /return`) had no `@require_auth` decorator. Any anonymous request could create/delete inventory requirements, reserve items, or mark items consumed.

**Fix:** Added `from backend.middleware.auth import require_auth` and `@require_auth` to all 5 write endpoints. GET endpoints and internal webhook left accessible.

### S-14 — Fix admin-ops.js XSS

**Problem:** Admin operations panel used `innerHTML` to render status banners and health check results. `state.apiUrl`, `state.adminUser`, health check `label`, and `val` were interpolated directly without escaping, allowing stored XSS if admin username or API URL contained HTML.

**Fix:** Wrapped all interpolated values in existing `h()` HTML escape function.

### Fix regional_pricing.py Input Validation

**Problem:** `/detect-region` and `/calculate-task-price` accepted `latitude`, `longitude`, and `years_experience` fields without type validation. Non-numeric values would propagate to the pricing service and cause internal errors or unexpected behavior.

**Fix:** Added `try/except float()` conversion with 400 error response for invalid types.

## Files Modified

- `backend/routes/features.py` — fixed 13 broken function signatures
- `backend/routes/booking_inventory.py` — `@require_auth` on 5 write endpoints
- `backend/routes/regional_pricing.py` — input type validation on lat/lon/experience
- `frontend/js/admin-ops.js` — XSS fix with `h()` escaping

## Verification

- All modified Python files pass `py_compile`
- No new dependencies introduced
- 51 improvements done, 5 deferred
