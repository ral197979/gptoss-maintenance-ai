# BUILD_REPORT.md — FacilityHub Pro v2.41.0

## Summary

Third iteration: added 429 rate limit handling, numeric input validation, form state reset fixes, empty state improvements, accessibility enhancements, and copy feedback on API keys.

---

## What Changed

### API Client (Global)

| Change | File |
|--------|------|
| **429 rate limit interceptor** — All API responses with HTTP 429 now surface a user-friendly "Too many requests" message with `Retry-After` guidance instead of a generic error | `frontend/src/api/client.js` |

### Input Validation

| Change | File |
|--------|------|
| **Numeric inputs enforce min=0** — FormField component adds `min="0"` to all `type="number"` inputs, preventing negative values across all forms | `frontend/src/components/shared/index.jsx` |

### UX Improvements

| Change | File |
|--------|------|
| **Form state reset** — Modal `onClose` now resets form to empty defaults | `VendorsPage.jsx`, `InventoryPage.jsx` |
| **Keys empty state** — Added "Add First Key" CTA button and filter-aware messaging | `KeysPage.jsx` |
| **API key copy toast** — Copy button shows "Copied to clipboard" toast | `SettingsPage.jsx` |

### Accessibility

| Change | File |
|--------|------|
| **Dashboard refresh button** — Added `aria-label="Refresh dashboard"` and `aria-hidden="true"` on icon | `Dashboard.jsx` |

---

## Verification

| Check | Status |
|-------|--------|
| Frontend build | Pass (4.27s, 51 chunks) |
| Backend lint (`--max-warnings=0`) | Pass |
| Frontend lint (`--max-warnings=0`) | Pass |
| No hardcoded secrets | Pass |
| No `console.log/warn/error` in production paths | Pass |
| `.gitignore` covers all patterns | Pass |
