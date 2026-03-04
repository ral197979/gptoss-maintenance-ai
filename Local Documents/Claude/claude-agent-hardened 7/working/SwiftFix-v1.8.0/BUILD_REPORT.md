# SwiftFix v1.17.0 — Build Report

## Summary

Fixed XSS vulnerabilities in 4 JS files that rendered API/user-entered data via innerHTML without HTML escaping: asset-passport.js, my-assets.js, calendar-settings.js, recurring.js.

## Changes

### S-24 — Fix asset-passport.js XSS

**Problem:** Asset detail page rendered user-entered data (asset name, brand, model, serial number, location) and service record data (title, description, findings, parts, performer name, compliance standard/notes) and document data (title, type, file URL) via innerHTML without any escaping. An attacker could store XSS payloads in asset names or service records.

**Fix:** Added `h()` escape function. Wrapped all user/API-sourced data interpolations in `h()`. File URL in href also escaped.

### S-25 — Fix my-assets.js XSS

**Problem:** Asset list cards rendered asset name, status, brand/model, serial number, and location via innerHTML without escaping. The `onclick` href used unescaped `a.id`.

**Fix:** Added `h()` escape function. Wrapped all data fields in `h()`. Sanitized asset ID with `encodeURIComponent()`.

### S-26 — Fix calendar-settings.js XSS

**Problem:** Calendar events list rendered provider name, booking ID, and event link URL from API data without escaping. The `href="${e.event_link}"` was particularly dangerous — a malicious event link could inject `javascript:` URLs.

**Fix:** Added `h()` escape function. Wrapped provider, booking ID, and event link in `h()`.

### S-27 — Fix recurring.js XSS

**Problem:** Recurring schedule cards rendered service type label/icon (which falls back to API `service_type` string), frequency label, and location from API data without escaping. Schedule ID was interpolated into `onclick` handlers without sanitization.

**Fix:** Added `h()` escape function. Wrapped label, icon, frequency, and location in `h()`. Sanitized schedule ID with `parseInt()`.

## Files Modified

- `frontend/js/asset-passport.js` — added `h()`, wrapped ~15 data interpolations in timeline, documents, compliance sections
- `frontend/js/my-assets.js` — added `h()`, wrapped 6 data interpolations in asset cards
- `frontend/js/calendar-settings.js` — added `h()`, wrapped 4 data interpolations in events list
- `frontend/js/recurring.js` — added `h()`, wrapped 5 data interpolations in schedule cards, sanitized IDs

## Verification

- No new dependencies introduced
- 72 improvements done, 5 deferred
