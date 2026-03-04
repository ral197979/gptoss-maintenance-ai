# SwiftFix v1.22.0 — Build Report

## Summary

Fixed 8 remaining `str(e)`/`str(exc)` info leakage instances across 3 route files and 2 unguarded `int()` conversions in audit_routes.py.

## Changes

### Fix disputes.py str(e) Leakage (1 instance)

**Problem:** Line 189 — refund failure response included raw exception string in f-string: `f'Refund failed: {str(e)} — dispute not resolved yet'`. Could expose Stripe/database internals.

**Fix:** Replaced with `'Refund failed — dispute not resolved yet'`. Server-side logging preserved.

### Fix monetization.py str(e) Leakage (2 instances)

**Problem:** Lines 266, 411 — Stripe subscription and featured listing payment errors exposed raw `StripeError` via `f'Payment failed: {str(e)}'`.

**Fix:** Replaced both with `'Payment failed'`.

### Fix two_factor.py str(exc) Leakage (5 instances)

**Problem:** Lines 131, 176, 240, 275, 317 — 2FA endpoints (init, confirm, verify, disable, regenerate) exposed ValueError/exception strings to clients, potentially revealing internal 2FA implementation details.

**Fix:** Replaced each with context-specific generic messages: "2FA service unavailable", "Invalid 2FA confirmation data", "Invalid 2FA code", "Invalid 2FA disable request", "Invalid 2FA regeneration request".

### Fix audit_routes.py Unguarded int() (2 instances)

**Problem:** Lines 52, 157 — `int(hours)` and `int(batch_size)` params could raise ValueError on malformed input like `?hours=abc`.

**Fix:** Wrapped both in try/except returning 400 with descriptive error messages.

## Files Modified

- `backend/routes/disputes.py` — 1 str(e) fix
- `backend/routes/monetization.py` — 2 str(e) fixes
- `backend/routes/two_factor.py` — 5 str(exc) fixes
- `backend/routes/audit_routes.py` — 2 int() try/except wraps

## Verification

- All 4 modified Python files pass `py_compile`
- No new dependencies introduced
- 111 improvements done, 5 deferred
