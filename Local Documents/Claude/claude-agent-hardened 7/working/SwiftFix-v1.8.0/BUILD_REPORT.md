# SwiftFix v1.29.0 — Build Report

## Summary

Fixed 14 error message info leakage vulnerabilities across 8 frontend files, added missing `@require_auth` to 8 dashboard/report routes across 3 backend files, and added Authorization headers to 2 HTML management pages that were sending unauthenticated API requests.

## Changes

### Security — Info Leakage (14 fixes across 8 files)
- **oauth.js** — 4 `showSocialError(e.message)` calls replaced with generic messages for Google, Facebook, Apple login and provider unlink flows
- **video-call.js** — `err.message` in WebRTC error toast replaced with generic message
- **index.js** — 2 `showToast(e.message)` in login/register replaced with generic messages
- **booking.js** — `e.message` in PayMongo payment setup toast replaced with generic message
- **owner-kpi.js** — 2 `e.message` leaks (connection toast, API error banner) replaced with generic messages
- **analytics.js** — `err.message` in API error banner replaced with generic message
- **payout-management.html** — 2 `showToast(e.message)` calls replaced with generic messages
- **card-payment.html** — `e.message` in payment error toast replaced with generic message

### Security — Missing Authentication (8 routes across 3 files)
- **fleet.py** — Added `@require_auth` to `get_dashboard`, `compliance_report`, `fuel_analysis`, `utilization_report`
- **inventory.py** — Added `@require_auth` to `get_dashboard`, `report_low_stock`, `report_valuation`
- **staffing.py** — Added `@require_auth` to `get_staffing_stats`

### Security — Missing Auth Headers (2 HTML files)
- **inventory-management.html** — `apiFetch()` now retrieves JWT from sessionStorage/localStorage and sends `Authorization: Bearer` header
- **fleet-management.html** — `apiFetch()` now retrieves JWT from sessionStorage/localStorage and sends `Authorization: Bearer` header

## Verification

- fleet.py, inventory.py, staffing.py pass `py_compile`
- No new dependencies introduced
- 163 improvements done, 5 deferred
