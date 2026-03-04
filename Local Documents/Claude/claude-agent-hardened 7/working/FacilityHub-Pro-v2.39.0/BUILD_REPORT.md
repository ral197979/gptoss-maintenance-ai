# BUILD_REPORT.md — FacilityHub Pro v2.45.0

## Summary

Seventh iteration: added express-validator input validation to extended.js POST routes (warranties, leases, capital projects) preventing negative financial values, and added centralized document title management for screen reader accessibility.

---

## What Changed

### Security — Backend Input Validation (extended.js)

| Change | Route |
|--------|-------|
| **Warranties POST** — `asset_id` and `end_date` required, `cost` >= 0, `type`/`coverage` length-capped | `POST /api/warranties` |
| **Leases POST** — `tenant` required (max 200), `end_date` required, `monthly_rent` >= 0, `sqft` >= 0, `notes`/`escalation` length-capped | `POST /api/leases` |
| **Capital POST** — `name` required (max 200), `budget` >= 0, `priority` enum, `risk_level` enum, `description`/`category` length-capped | `POST /api/capital` |

### Accessibility — Document Titles

| Change | File |
|--------|------|
| **Dynamic `document.title`** — AppShell sets page title based on current route using NAV array labels (e.g. "Assets — FacilityHub Pro"). Browser tabs and screen readers announce the active page. | `AppShell.jsx` |

---

## Verification

| Check | Status |
|-------|--------|
| Frontend build | Pass (6.02s, zero errors) |
| Backend lint (`--max-warnings=0`) | Pass |
| Frontend lint (`--max-warnings=0`) | Pass |
| No hardcoded secrets | Pass |
| No `console.log/warn/error` in production paths | Pass |
| `.gitignore` covers all patterns | Pass |
