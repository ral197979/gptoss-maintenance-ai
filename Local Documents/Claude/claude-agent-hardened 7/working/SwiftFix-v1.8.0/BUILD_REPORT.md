# SwiftFix v1.16.0 — Build Report

## Summary

Fixed admin-ops.js XSS (log/toast/error/policy data unescaped in innerHTML) and 3 backend crash bugs from unguarded int() conversions on user-supplied query params and body fields.

## Changes

### S-23 — Fix admin-ops.js Remaining XSS

**Problem:** The `log()` and `toast()` utility functions used `innerHTML` with unescaped `msg` parameter. All callers passing `e.message` (error objects), API URLs, or user names could inject HTML. Additionally, retention policy table rendering interpolated `p.resource_type`, `p.action`, and `p.retention_days` without `h()` wrapping. The `onclick="runSinglePolicy(${p.id})"` also lacked sanitization.

**Fix:** Wrapped `msg` in `h()` inside both `log()` and `toast()`. Wrapped all 3 `e.message` innerHTML assignments in `h()`. Wrapped retention policy fields in `h()`. Sanitized `p.id` with `parseInt()`.

### Fix forecasting.py Unguarded int()

**Problem:** Four `int()` conversions on query parameters across 3 endpoints (`/demand`, `/heatmap`, `/top-services`) — `days_ahead`, `days_history`, `days` — would crash with ValueError if the user sent non-numeric strings like `?days=abc`.

**Fix:** Wrapped all 4 conversions in `try/except (TypeError, ValueError)` returning 400.

### Fix retention_routes.py Unguarded int()

**Problem:** `int(body["retention_days"])` in the PATCH retention policy endpoint would crash if the client sent a non-numeric value.

**Fix:** Wrapped in `try/except (TypeError, ValueError)` returning 400.

### Fix disputes.py Unguarded int()

**Problem:** `int(request.args.get('page', 1))` and `int(request.args.get('per_page', 50))` in the admin disputes listing would crash with ValueError on malformed input.

**Fix:** Wrapped both in `try/except (TypeError, ValueError)` returning 400.

## Files Modified

- `frontend/js/admin-ops.js` — escaped `msg` in `log()`/`toast()`, `e.message` in 3 catch blocks, policy data in retention table
- `backend/routes/forecasting.py` — wrapped 4 int() conversions in try/except
- `backend/routes/retention_routes.py` — wrapped 1 int() conversion in try/except
- `backend/routes/disputes.py` — wrapped 2 int() conversions in try/except

## Verification

- All modified Python files pass `py_compile`
- No new dependencies introduced
- 68 improvements done, 5 deferred
