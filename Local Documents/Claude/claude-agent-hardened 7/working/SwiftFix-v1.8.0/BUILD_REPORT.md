# SwiftFix v1.15.0 — Build Report

## Summary

Fixed 2 NameError crashes (monetization.py, search.py missing helper functions) and 3 unguarded numeric conversions (fleet.py, inventory.py, staffing.py).

## Changes

### S-21 — Fix monetization.py Missing Helper Function (CRITICAL)

**Problem:** `monetization.py` defined a custom `require_auth` decorator (lines 39-47) that called `_current_user_for_route()` to inject the user as the first argument to decorated routes. However, `_current_user_for_route()` was never defined in the file. Every call to any monetization endpoint (featured listings, commission tracking, payouts) would crash with `NameError: name '_current_user_for_route' is not defined`.

**Fix:** Added `g` to Flask imports and defined `_current_user_for_route()` helper after the blueprint definition.

### S-22 — Fix search.py Missing Helper Function (CRITICAL)

**Problem:** `search_my_requests()` at line 219 called `_current_user_for_route()` which was never defined. Searching the authenticated user's own service requests would crash with NameError.

**Fix:** Added `g` to Flask imports and defined `_current_user_for_route()` helper after the blueprint definition.

### Fix fleet.py Unguarded float()

**Problem:** `float(data['liters'])` and `float(data['price_per_liter'])` in the fuel log endpoint accepted user input without try/except. Malformed strings would crash with ValueError.

**Fix:** Wrapped both conversions in `try/except (TypeError, ValueError)` returning 400.

### Fix inventory.py Unguarded float()

**Problem:** Two locations — `float(data['quantity'])` in stock adjustment and `float(receipt['quantity_received'])` in PO receipt processing — could raise ValueError on malformed input.

**Fix:** Wrapped both in try/except. Stock adjustment returns 400; PO receipt skips malformed entries with `continue`.

### Fix staffing.py Unguarded int()/float()

**Problem:** `int(data.get('headcount', 1))` and `float(data.get('duration_hours', 8))` in booking creation could raise ValueError if the user sent non-numeric strings.

**Fix:** Wrapped both in `try/except (TypeError, ValueError)` returning 400 with descriptive error message.

## Files Modified

- `backend/routes/monetization.py` — added `g` import and `_current_user_for_route()` helper
- `backend/routes/search.py` — added `g` import and `_current_user_for_route()` helper
- `backend/routes/fleet.py` — wrapped float() conversions in try/except
- `backend/routes/inventory.py` — wrapped float() conversions in try/except (2 locations)
- `backend/routes/staffing.py` — wrapped int()/float() conversions in try/except

## Verification

- All modified Python files pass `py_compile`
- No new dependencies introduced
- 64 improvements done, 5 deferred
