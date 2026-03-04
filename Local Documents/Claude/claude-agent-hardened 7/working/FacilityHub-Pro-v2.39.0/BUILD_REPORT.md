# BUILD_REPORT.md — FacilityHub Pro v2.54.0

## Summary

Sixteenth iteration: aria-sort on all sortable table headers and validation error display via Axios interceptor normalization.

---

## What Changed

### Accessibility — Sortable Table Header `aria-sort` (11 pages)

| Page | Pattern | Attribute |
|------|---------|-----------|
| AssetsPage | `[field, label]` | `aria-sort={sort === field ? (dir === 'asc' ? 'ascending' : 'descending') : 'none'}` |
| WorkOrdersPage | `[field, label]` | Same |
| VendorsPage | `[f, l]` | `aria-sort={sort===f?(dir==='asc'?'ascending':'descending'):'none'}` |
| ServiceRequestsPage | `[f, l]` | Same |
| WarrantiesPage | `[f, l]` | Same |
| LeasesPage | `[f, l]` | Same |
| PMSchedulesPage | `[f, l]` | Same |
| CapitalPlanPage | `[f, l]` | Same |
| KeysPage | `[f, l]` | Same |
| InventoryPage | `[f, l]` | Same |
| ProcurementPage | `[f, l]` | Same |

### UX — Validation Error Display

| Component | Change | File |
|-----------|--------|------|
| Axios interceptor | Normalizes `{errors: [...]}` arrays to `data.error` string | `client.js` |
| 11 CRUD page update handlers | Changed `() => toast('Failed')` to `e => toast(e.response?.data?.error \|\| 'Failed')` | All CRUD pages |

Pages with updated PATCH onError handlers: Assets, WorkOrders, Vendors, ServiceRequests, Inventory, PMSchedules, Procurement, Warranties, Leases, CapitalPlan, Keys.

---

## Verification

| Check | Status |
|-------|--------|
| Frontend build | Pass (3.75s, zero errors) |
| Backend lint (`--max-warnings=0`) | Pass |
| Frontend lint (`--max-warnings=0`) | Pass |
| No hardcoded secrets | Pass |
| No `console.log/warn/error` in production paths | Pass |
| `.gitignore` covers all patterns | Pass |
