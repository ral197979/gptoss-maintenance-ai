# SwiftFix v1.10.0 — Build Report

## Summary

Input validation, SQL injection fixes, search DoS prevention, and UX transparency improvements across 14 files.

## Changes

### S-05 — Fix SQL Injection in retention.py

**Problem:** `archived_at = '{now}'` used raw Python string interpolation inside a `text()` SQL statement, allowing potential SQL injection if the `now` value were ever tainted.

**Fix:** Replaced with `:now` bind parameter and added `"now": now` to the params dict.

### S-06 — Fix QuickBooks SOQL Injection in invoicing.py

**Problem:** `PrimaryEmailAddr = '{customer_info['email']}'` in the QuickBooks API query string had no escaping. A customer email containing single quotes could break or manipulate the SOQL query.

**Fix:** Escape single quotes in the email value before interpolation.

### S-07 — Add @require_auth to POST /reviews/<id>/respond

**Problem:** The `respond_to_review` endpoint relied on an internal `_get_current_provider()` function imported from `providers_enhanced.py` instead of the canonical `@require_auth` JWT middleware. This bypassed standard auth logging/rate limiting.

**Fix:** Added `@require_auth` decorator and replaced the internal import with a direct `Provider.query.filter_by(user_id=g.user_id)` lookup.

### S-08 — Cap LIKE Search Inputs at 200 Characters

**Problem:** 16 `.ilike(f'%{user_input}%')` calls across `search.py`, `admin.py`, `inventory.py`, `staffing.py` accepted unbounded input. While ORM parameterization prevents SQL injection, extremely long strings degrade query performance (LIKE DoS).

**Fix:** Truncated all text search parameters to 200 characters at extraction point. Also added missing `per_page` cap (100) on admin provider listing.

### Input Validation — PUT /auth/me

**Problem:** `request.get_json()` returning `None` caused TypeError on line 210. No type or length validation on `full_name`, `phone`, `default_location`.

**Fix:** Added null-safety guard, string type check, and 200-char length cap on all three fields.

### Input Validation — POST /reviews/submit

**Problem:** Same null-safety issue. No range validation on `rating` field. No validation on sub-ratings or text fields.

**Fix:** Added null-safety guard, integer 1-5 range validation on `rating` and all four sub-ratings, string type + 2000-char cap on `title` and `comment`.

### Input Validation — POST /reviews/<id>/respond

**Fix:** Added null-safety guard, string type check, and 2000-char cap on response text.

### sendMessage() Error Handling

**Problem:** `customer-dashboard.js` `sendMessage()` wrapped the API call in a `try/catch(_){}` that silently discarded all failures. Users had no way to know their message wasn't delivered.

**Fix:** Check `res.ok` and show a toast on failure. Catch block now shows "Unable to send message" toast.

### Demo Mode Transparency

**Problem:** 6 JS files silently fell back to hardcoded demo data when APIs were unreachable, with no visible indicator. Users couldn't distinguish real data from demo data.

**Fix:** Added `_showDemoBanner()` to all demo fallback paths in `provider-profile.js`, `provider-search.js`, `booking.js`, `customer-dashboard.js`, `my-assets.js`, `asset-passport.js`. Banner is a sticky blue bar at the top: "DEMO MODE — Showing sample data (API unavailable)".

## Files Modified

- `backend/routes/auth.py` — input validation on PUT /me
- `backend/routes/reviews.py` — input validation on /submit and /respond + @require_auth
- `backend/services/retention.py` — SQL bind parameter fix
- `backend/invoicing.py` — QuickBooks query escaping
- `backend/routes/search.py` — search length caps
- `backend/routes/admin.py` — search length caps + per_page cap
- `backend/routes/inventory.py` — search length cap + per_page cap
- `backend/routes/staffing.py` — city search length cap
- `frontend/js/customer-dashboard.js` — sendMessage error handling + demo banner
- `frontend/js/provider-profile.js` — demo banner
- `frontend/js/provider-search.js` — demo banner
- `frontend/js/booking.js` — demo banner
- `frontend/js/my-assets.js` — demo banner
- `frontend/js/asset-passport.js` — demo banner

## Verification

- All modified Python files pass `py_compile`
- All modified JS files pass `node --check`
- No new dependencies introduced
