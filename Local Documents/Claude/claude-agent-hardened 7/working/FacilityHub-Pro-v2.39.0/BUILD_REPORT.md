# BUILD_REPORT.md — FacilityHub Pro v2.42.0

## Summary

Fourth iteration: fixed critical tenant isolation bug in CSV work order import, and completed form state reset across all remaining CRUD modals.

---

## What Changed

### Security (Critical)

| Change | File |
|--------|------|
| **CSV import tenant isolation** — Work order CSV import INSERT was missing `organization_id` column. The SQL had 12 placeholders ($1-$12) but 13 params were passed; `req.orgId` was silently dropped. Imported work orders had NULL `organization_id`, making them invisible to all tenants and breaking multi-tenant data isolation. Fixed by adding `organization_id` column and `$13` placeholder. | `backend/src/routes/import.js` |

### UX — Form State Reset

| Change | File |
|--------|------|
| **Modal close resets form** — 9 additional pages now call `setForm({...EMPTY})` in `onClose`, preventing stale edit data from appearing when reopening the create modal | `AssetsPage.jsx`, `WorkOrdersPage.jsx`, `ServiceRequestsPage.jsx`, `LeasesPage.jsx`, `WarrantiesPage.jsx`, `CapitalPlanPage.jsx`, `ProcurementPage.jsx`, `KeysPage.jsx`, `PMSchedulesPage.jsx` |

Combined with the v2.41.0 fixes (Vendors, Inventory), all 11 CRUD pages with create/edit modals now consistently reset form state on close.

---

## Verification

| Check | Status |
|-------|--------|
| Frontend build | Pass (3.76s, 51 chunks) |
| Backend lint (`--max-warnings=0`) | Pass |
| Frontend lint (`--max-warnings=0`) | Pass |
| No hardcoded secrets | Pass |
| No `console.log/warn/error` in production paths | Pass |
| `.gitignore` covers all patterns | Pass |
