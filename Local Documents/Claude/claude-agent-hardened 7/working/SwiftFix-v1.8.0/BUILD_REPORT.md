# SwiftFix v1.27.0 — Build Report

## Summary

Fixed a critical NameError crash, added missing auth decorators, eliminated XSS vulnerabilities, added required field validation, and completed a second pass of str(e)/ValidationError info leakage cleanup across 13 files (12 Python + 1 JS).

## Changes

### Critical Fix
- **providers_enhanced.py** — `get_provider_profile()` referenced undefined `current_provider` variable, causing NameError on every request. Added `_get_current_provider()` call.

### Security — Missing Auth (2 fixes)
- **providers_enhanced.py** — `stripe_connect_onboard()` and `stripe_connect_status()` had no `@require_auth` decorator despite accessing `g.user_id`.

### Security — XSS (3 fixes)
- **provider-dashboard.js** — `customer_name` and `location` injected into innerHTML without `h()` escape. `customer_phone` injected raw into onclick attribute string.

### Security — Info Leakage (21 fixes)
- **auth.py** — 4 `ValidationError(f'...{str(e)}')` → generic messages
- **services.py** — 5 `ValidationError(f'...{str(e)}')` → generic messages
- **assets.py** — 6 `ValidationError(f'...{str(e)}')` → generic messages
- **ads.py** — 2 `ValidationError(f'...{str(e)}')` → generic messages
- **paymongo.py** — 3 `details: resp` responses removed (raw PayMongo API error body)
- **calendar.py** — `_cal_request()` helper `str(exc)` → generic message
- **errors.py** — Global `ValueError` handler `str(error)` → `'Invalid input value'`

### Input Validation (6 fixes)
- **admin.py** — Required field guards on promo code (3 fields) and notification (2 fields) endpoints
- **dispatch.py** — `float()` wraps on `base_fare` and `urgency_multiplier` in create_trip
- **reviews.py** — `int()` wraps on page/per_page pagination params
- **monetization.py** — `service_amount` required field check + Decimal validation; `track_featured_listing` missing rollback added

## Verification

- All 12 Python files pass `py_compile`
- No new dependencies introduced
- 145 improvements done, 5 deferred
