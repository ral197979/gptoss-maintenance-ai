# BUILD_REPORT.md — FacilityHub Pro v2.52.0

## Summary

Fourteenth iteration: Express-validator on all 4 PATCH routes in extended.js (IoT, warranties, leases, capital projects) and IoT list view table row keyboard accessibility.

---

## What Changed

### Backend Validation — IoT PATCH

| Field | Validation | File |
|-------|-----------|------|
| `status` | `isIn(['online','offline','warning'])` | `extended.js` |
| `threshold_high`, `threshold_low` | `isFloat()` | `extended.js` |
| `location` | `trim().isLength({ max: 200 })` | `extended.js` |

### Backend Validation — Warranties PATCH

| Field | Validation | File |
|-------|-----------|------|
| `type` | `trim().isLength({ max: 100 })` | `extended.js` |
| `coverage` | `trim().isLength({ max: 200 })` | `extended.js` |
| `cost` | `isFloat({ min: 0 })` | `extended.js` |
| `end_date` | `isISO8601()` | `extended.js` |

### Backend Validation — Leases PATCH

| Field | Validation | File |
|-------|-----------|------|
| `tenant` | `trim().isLength({ max: 200 })` | `extended.js` |
| `monthly_rent`, `sqft` | `isFloat({ min: 0 })` | `extended.js` |
| `end_date` | `isISO8601()` | `extended.js` |
| `notes` | `trim().isLength({ max: 2000 })` | `extended.js` |
| `escalation` | `trim().isLength({ max: 500 })` | `extended.js` |

### Backend Validation — Capital Projects PATCH

| Field | Validation | File |
|-------|-----------|------|
| `name` | `trim().isLength({ max: 200 })` | `extended.js` |
| `description` | `trim().isLength({ max: 2000 })` | `extended.js` |
| `priority` | `isIn(['low','medium','high','critical'])` | `extended.js` |
| `budget`, `spent` | `isFloat({ min: 0 })` | `extended.js` |
| `progress` | `isInt({ min: 0, max: 100 })` | `extended.js` |
| `risk_level` | `isIn(['low','medium','high'])` | `extended.js` |

### Accessibility — IoT List View

| Change | File |
|--------|------|
| Added `role="button"`, `tabIndex={0}`, `aria-label`, `onKeyDown` to table rows | `IoTPage.jsx` |

---

## Verification

| Check | Status |
|-------|--------|
| Frontend build | Pass (4.16s, zero errors) |
| Backend lint (`--max-warnings=0`) | Pass |
| Frontend lint (`--max-warnings=0`) | Pass |
| No hardcoded secrets | Pass |
| No `console.log/warn/error` in production paths | Pass |
| `.gitignore` covers all patterns | Pass |
