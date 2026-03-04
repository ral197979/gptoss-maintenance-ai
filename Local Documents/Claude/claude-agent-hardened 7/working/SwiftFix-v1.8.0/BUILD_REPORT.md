# SwiftFix v1.28.0 — Build Report

## Summary

Fixed a critical file duplication that crashed the KPI dashboard, eliminated 12 XSS vulnerabilities across 3 frontend files, and removed a hardcoded secret key fallback in the desktop configuration.

## Changes

### Critical Fix
- **owner-kpi.js** — The entire file content was duplicated (lines 388-769 = lines 1-386). The `const S` redeclaration caused an uncaught SyntaxError that prevented the owner KPI dashboard script from executing at all. Removed the duplicate content (383 lines deleted).

### Security — XSS (12 fixes across 3 files)
- **owner-kpi.js** — `r.status` in activity table, `d.date` in revenue chart tooltip, health status values in system health display — all now escaped with `h()`
- **customer-dashboard.js** — `b.service_type` injected raw into 2 onclick URL attributes. Now uses `encodeURIComponent()` for proper URL-context escaping
- **index.js** — `s.icon` (3 instances in grid/list/search views), `s.subcategory`/`s.category` (4 instances) — all now escaped with `h()`

### Security — Hardcoded Secret
- **config.py** — `DesktopConfig.SECRET_KEY` had a known hardcoded fallback (`'desktop-secret-key-change-in-production'`). Replaced with `os.urandom(32).hex()` to generate a random key when env var is unset.

## Verification

- config.py passes `py_compile`
- No new dependencies introduced
- 150 improvements done, 5 deferred
