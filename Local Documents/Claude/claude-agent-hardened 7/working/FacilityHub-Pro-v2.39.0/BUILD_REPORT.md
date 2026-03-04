# BUILD_REPORT.md — FacilityHub Pro v2.60.0

## Summary

Twenty-second iteration: IoT readings validation, preferences key-count limit, notification row keyboard accessibility.

---

## What Changed

### Security — IoT Readings Validation

| Validator | Rule | File |
|-----------|------|------|
| `value` | `.notEmpty().isFloat()` | extended.js |
| `unit` | `.optional().trim().isLength({ max: 20 })` | extended.js |

### Security — Preferences Key-Count Limit

| File | Change |
|------|--------|
| preferences.js | Added `Object.keys(patch).length > 50` guard before JSONB merge |

### Accessibility — Notification Rows

| Attribute | Value | File |
|-----------|-------|------|
| `role` | `"button"` (unread only) | NotificationsPage.jsx |
| `tabIndex` | `0` (unread only) | NotificationsPage.jsx |
| `aria-label` | `Mark "{title}" as read` (unread only) | NotificationsPage.jsx |
| `onKeyDown` | Enter/Space triggers mark-read | NotificationsPage.jsx |

---

## Verification

| Check | Status |
|-------|--------|
| Frontend build | Pass (3.56s, zero errors) |
| Backend lint (`--max-warnings=0`) | Pass |
| Frontend lint (`--max-warnings=0`) | Pass |
| No hardcoded secrets | Pass |
| No `console.log/warn/error` in production paths | Pass |
| `.gitignore` covers all patterns | Pass |
