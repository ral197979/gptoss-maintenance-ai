# SwiftFix v1.18.0 — Build Report

## Summary

Fixed 3 unguarded float() conversions in booking_inventory.py and added null-safety (`or {}`) to request.get_json() calls in auth.py (2), payments.py (1), and fleet.py (13 endpoints).

## Changes

### Fix booking_inventory.py Unguarded float() (3 locations)

**Problem:** Three float() conversions on user-supplied data could crash with ValueError:
- `float(data.get('quantity_needed', 1))` in POST /booking-requirements
- `float(o['quantity'])` in dict comprehension for reserve overrides
- `float(o['quantity_consumed'])` in dict comprehension for consume items

**Fix:** Wrapped all 3 in try/except returning 400 with descriptive error messages.

### Fix auth.py Null-Safety (2 locations)

**Problem:** `request.get_json()` returns None when Content-Type is missing or body is malformed. POST `/auth/refresh` and POST `/auth/change-password` both called `.get()` on the result without null check, crashing with AttributeError.

**Fix:** Added `or {}` guard to both calls.

### Fix payments.py Null-Safety

**Problem:** POST `/payments/payment-intent` called `request.get_json()` then `.get('service_request_id')` without null check.

**Fix:** Added `or {}` guard.

### Fix fleet.py Null-Safety (13 endpoints)

**Problem:** All 13 POST/PUT endpoints (create vehicle, add maintenance, add inspection, add fuel log, update vehicle, create driver, update driver, create trip, update trip, and more) called `request.get_json()` without `or {}`, crashing on any request without proper JSON Content-Type.

**Fix:** Used `replace_all` to add `or {}` to all 13 instances.

## Files Modified

- `backend/routes/booking_inventory.py` — wrapped 3 float() conversions in try/except
- `backend/routes/auth.py` — added `or {}` to 2 request.get_json() calls
- `backend/routes/payments.py` — added `or {}` to 1 request.get_json() call
- `backend/routes/fleet.py` — added `or {}` to 13 request.get_json() calls

## Verification

- All modified Python files pass `py_compile`
- No new dependencies introduced
- 76 improvements done, 5 deferred
