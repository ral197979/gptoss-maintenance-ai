# IMPROVEMENTS.md — FacilityHub Pro v2.65.0

Ranked by impact. Checked items are implemented.

---

## High Impact

- [x] **1. Keyboard shortcut help overlay** — Press `?` to see available shortcuts. *(v2.39.0)*

- [x] **2. Session activity indicator** — Live session countdown in header. *(v2.39.0)*

- [x] **3. SQL parameterization fix** — Fixed template literal injection in workorders.js checklist update. *(v2.40.0)*

- [x] **4. Rate limit feedback (429 handler)** — API client now intercepts 429 responses and surfaces user-friendly "Too many requests" message with Retry-After guidance. Affects all pages. *(v2.41.0)*

- [x] **5. Numeric input validation** — FormField component now enforces `min="0"` on all `type="number"` inputs, preventing negative values across all forms (Assets, Inventory, Vendors, PM Schedules, Capital Plan, etc). *(v2.41.0)*

- [x] **6. CSV import tenant isolation** — Fixed work order CSV import missing `organization_id` column in INSERT statement. Imported WOs had NULL org, breaking multi-tenant data isolation. *(v2.42.0)*

## Medium Impact

- [x] **7. Confirm dialog for destructive actions** — CalendarPage `window.confirm()` replaced with `ConfirmDialog`. *(v2.40.0)*

- [x] **8. Email format validation** — LoginPage validates email format before API call. *(v2.40.0)*

- [x] **9. Production console statements** — Gated `console.warn/error` behind DEV check. *(v2.40.0)*

- [x] **10. Version fallback strings** — Unified from stale `'2.37.0'` to `'2.40.0'`. *(v2.40.0)*

- [x] **11. Form state reset on modal close** — All 11 CRUD pages now reset form to empty defaults on modal close, preventing stale data on reopen. *(v2.41.0 + v2.42.0)*

- [x] **12. API key copy toast** — Settings page copy button now shows toast confirmation instead of silent clipboard write. *(v2.41.0)*

- [x] **13. Keys page empty state** — Added "Add First Key" CTA button and filter-aware messaging to empty state. *(v2.41.0)*

- [x] **14. Dashboard accessibility** — Added `aria-label` and `aria-hidden` to icon-only refresh button. *(v2.41.0)*

- [x] **15. Empty state CTAs** — Added "Add First / Create First" CTA buttons to 6 pages (Assets, WorkOrders, Vendors, PMSchedules, Procurement, Warranties). All CRUD pages now have consistent, filter-aware empty states with actionable CTAs. *(v2.43.0)*

- [x] **16. Vendors empty state** — Upgraded from plain text to full empty state pattern with icon, descriptive text, and filter-aware messaging (both card and table views). *(v2.43.0)*

- [x] **17. Procurement input validation** — Added express-validator to procurement.js POST: line_items quantity >= 1, unit_cost >= 0, title/notes length limits. Prevents negative financial values. *(v2.44.0)*

- [x] **18. PM Schedules input validation** — Added express-validator to pmschedules.js POST: name required, trigger_type enum, estimated_hours >= 0, job_plan validation. Replaces manual check. *(v2.44.0)*

- [x] **19. Search clear button accessibility** — Added `aria-label="Clear search"` to all 13 search clear (X) buttons across all listing pages. *(v2.44.0)*

- [x] **20. Extended routes input validation** — Added express-validator to extended.js POST routes: warranties (cost >= 0, asset_id/end_date required), leases (monthly_rent >= 0, sqft >= 0, tenant/end_date required), capital projects (budget >= 0, name required, priority/risk_level enum). *(v2.45.0)*

- [x] **21. Document title management** — AppShell now sets `document.title` based on current route using NAV array labels. Browser tabs and screen readers announce the current page (e.g. "Assets — FacilityHub Pro"). *(v2.45.0)*

- [x] **22. Auth page document titles** — Added `document.title` to LoginPage ("Sign In"), ForgotPasswordPage ("Forgot Password"), ResetPasswordPage ("Reset Password"), and NotFound ("Page Not Found"). These pages are outside AppShell and were missing browser tab titles. *(v2.46.0)*

- [x] **23. Notifications page accessibility** — Added `aria-label="Clear search"` to search clear button and `aria-label="Refresh notifications"` to refresh button. Missed in v2.44.0 sweep. *(v2.46.0)*

- [x] **24. Filter dropdown accessibility** — Added `aria-label` to all ~28 filter `<select>` elements across 13 pages (Assets, WorkOrders, ServiceRequests, CapitalPlan, Compliance, IoT, Inventory, Vendors, Keys, Leases, Procurement, Calendar, Analytics). Screen readers now announce each filter's purpose (e.g. "Filter by status", "Filter by building"). *(v2.47.0)*

- [x] **25. Table action button accessibility** — Added `aria-label` to all icon-only action buttons (View, Edit, Delete, Submit, Approve, Trigger) in table rows across 11 pages (Assets, WorkOrders, Inventory, Vendors, ServiceRequests, Procurement, Warranties, Keys, CapitalPlan, PMSchedules, Leases). ~35 buttons now announce their purpose to screen readers. *(v2.48.0)*

- [x] **26. Calendar and Compliance accessibility** — Added `aria-label="Previous month"` and `aria-label="Next month"` to CalendarPage chevron navigation buttons. Added `aria-label="Edit checklist"` to Compliance card edit button. *(v2.49.0)*

- [x] **27. Service requests and compliance validation** — Added express-validator to combined.js: service requests PATCH (status/priority enum, description length), compliance POST (regulation/name required, items >= 0), compliance PATCH (status enum, score 0-100, findings/completed_items >= 0). *(v2.49.0)*

- [x] **28. Pagination accessibility** — Wrapped pagination buttons in `<nav aria-label="Pagination">`, added `aria-label="Previous page"` / `aria-label="Next page"` / `aria-label="Page N"` and `aria-current="page"` on active page. Affects all listing pages. *(v2.50.0)*

- [x] **29. Vendors card keyboard accessibility** — Added `role="button"`, `tabIndex={0}`, `aria-label`, and `onKeyDown` (Enter/Space) to vendor grid cards. Cards are now keyboard-navigable and screen reader accessible. *(v2.50.0)*

- [x] **30. Inventory PATCH validation** — Added express-validator to inventory PATCH: quantity/min_quantity/max_quantity/reorder_point/lead_time_days must be >= 0 (integer), unit_cost must be >= 0 (float), name max 200 chars. Prevents negative stock values. *(v2.50.0)*

- [x] **31. Vendors PATCH validation** — Added express-validator to vendors PATCH: name 1-200 chars, email format, rating 0-5, insurance_expiry ISO 8601. Matches POST validators. *(v2.51.0)*

- [x] **32. Buildings POST validation** — Added express-validator to buildings POST: name required (max 200), sqft >= 0, floors >= 0 integer, year_built 1800-2100, type max 100 chars. Replaces manual `if (!name)` check. *(v2.51.0)*

- [x] **33. Asset grid card keyboard accessibility** — Added `role="button"`, `tabIndex={0}`, `aria-label="View asset: {name} ({tag})"`, and `onKeyDown` (Enter/Space) to asset grid cards. Cards are now keyboard-navigable and screen reader accessible. *(v2.51.0)*

- [x] **34. Shortcuts dialog ARIA** — Added `aria-modal="true"` and `aria-labelledby="shortcuts-title"` to keyboard shortcuts dialog in AppShell. Screen readers now properly announce the dialog as modal. *(v2.51.0)*

- [x] **35. Extended routes PATCH validation** — Added express-validator to all 4 PATCH routes in extended.js: IoT (status enum, thresholds numeric, location max 200), warranties (type/coverage length, cost >= 0, end_date ISO 8601), leases (tenant max 200, rent/sqft >= 0, notes/escalation length), capital projects (name/description length, priority/risk_level enum, budget/spent >= 0, progress 0-100). *(v2.52.0)*

- [x] **36. IoT list view keyboard accessibility** — Added `role="button"`, `tabIndex={0}`, `aria-label="View device: {name} ({id}) — Status: {status}"`, and `onKeyDown` (Enter/Space) to IoT list view table rows. Rows are now keyboard-navigable and screen reader accessible. *(v2.52.0)*

- [x] **37. Users POST/PATCH validation** — Added express-validator to users POST (name required max 200, email format, password 8-128 chars, role enum) and PATCH (all fields optional with same validators, is_active boolean). Replaces manual checks. *(v2.53.0)*

- [x] **38. Table cell keyboard accessibility** — Added `role="button"`, `tabIndex={0}`, `aria-label`, and `onKeyDown` (Enter/Space) to clickable identifier cells in table rows across 6 pages (Assets, WorkOrders, Leases, Warranties, ServiceRequests, Keys). Keyboard users can now Tab to and activate row identifiers. *(v2.53.0)*

- [x] **39. Sortable table header `aria-sort`** — Added `aria-sort` attribute (ascending/descending/none) to all sortable `<th>` elements across 11 pages (Assets, WorkOrders, Vendors, ServiceRequests, Warranties, Leases, PMSchedules, CapitalPlan, Keys, Inventory, Procurement). WCAG 2.1 AA compliance for sort state announcement. *(v2.54.0)*

- [x] **40. Validation error display** — Added Axios response interceptor that normalizes express-validator `{errors: [...]}` arrays into `e.response.data.error` string. All existing `onError` create handlers now surface field-level validation messages automatically. Updated all 11 CRUD page update mutation handlers to also surface server-side validation errors. *(v2.54.0)*

- [x] **41. Work orders text field validation** — Added `.trim().isLength()` to workorders.js POST: title (max 200), description (max 2000), notes (max 2000), location (max 200). Added same to PATCH plus `actual_hours` (float >= 0). Prevents oversized text payloads. *(v2.55.0)*

- [x] **42. Assets text field validation** — Added `.trim().isLength()` to assets.js POST: asset_tag (max 100), name (max 200), category (max 100), location/manufacturer/model (max 200), serial_number (max 100), notes (max 2000), plus `criticality_score` (int 0-100) and `mtbf` (float >= 0). Added same to PATCH. Prevents oversized text payloads. *(v2.55.0)*

- [x] **43. Procurement line item accessibility** — Added `aria-label` to all 3 inline table inputs (description, quantity, unit cost) and the remove button in Procurement line item editor. Screen readers now announce each field's purpose (e.g. "Line item 1 quantity"). *(v2.56.0)*

- [x] **44. Clipboard error handling** — Added `.catch()` to 2 clipboard operations in SettingsPage (API key card copy button, new key copy button). Prevents unhandled Promise rejections on insecure contexts or permission denial. *(v2.56.0)*

- [x] **45. Procurement table accessibility** — Added `aria-label` to both `<table>` elements in ProcurementPage (form line items editor and detail view line items). Screen readers now announce "Line items" and "Purchase order line items" when navigating these tables. *(v2.57.0)*

- [x] **46. Calendar accessibility improvements** — Added `role="group"` with `aria-label="Event type filter"` to Legend filter buttons. Added `aria-pressed` to each filter button so screen readers announce active state. Added `aria-hidden` to decorative color dots. Added `aria-label` to "+N more" overflow button with event count context. *(v2.57.0)*

- [x] **47. Calendar PATCH validation parity** — Added missing `all_day` (isBoolean) and `building_id` (isUUID) validators to calendar PATCH route, matching the POST route's existing validators. Both fields were already accepted in the `allowed` whitelist but lacked type-checking. *(v2.58.0)*

- [x] **48. Compliance dynamic aria-label** — Changed static `aria-label="Edit checklist"` to `aria-label="Edit {name} checklist"` on Compliance edit buttons. Screen readers now announce which checklist is being edited. *(v2.58.0)*

- [x] **49. CSV import text field length validation** — Added text field length checks to both asset and work order CSV import validation: asset_tag (100), name (200), category (100), location/manufacturer/model (200), serial_number (100), notes (2000), title (200), description (2000). Matches the limits enforced by the corresponding API route validators. *(v2.58.0)*

- [x] **50. Reports `days` parameter validation** — Clamped the `?days=` query parameter on `/api/reports/maintenance` to 1–365. Previously, NaN values caused a 500 server error and extremely large values triggered expensive full-table scans. *(v2.59.0)*

- [x] **51. Billing checkout input validation** — Added express-validator guards to `POST /api/billing/checkout`: `plan` must be non-empty (max 50 chars), `interval` must be `month` or `year`. Previously, the endpoint accepted any values and echoed unvalidated `plan` in error responses. *(v2.59.0)*

- [x] **52. Procurement PATCH status enum validation** — Added express-validator to `PATCH /api/procurement/:id`: `status` constrained to the 6 valid PO states, `title` (max 200), `notes` (max 2000). Previously, any string was accepted for `status`, potentially bypassing the dedicated `/approve` workflow. *(v2.59.0)*

- [x] **53. IoT readings POST validation** — Added express-validator to `POST /api/iot/:id/readings`: `value` must be a valid float, `unit` (max 20 chars). Previously, non-numeric values caused PostgreSQL type errors (500), and `unit` had no length limit. *(v2.60.0)*

- [x] **54. Preferences key-count limit** — Added guard to `PUT /api/preferences` limiting the payload to 50 keys max. Previously, the JSONB merge operation accepted unlimited keys, enabling unbounded document growth. *(v2.60.0)*

- [x] **55. Notification row keyboard accessibility** — Added `role="button"`, `tabIndex={0}`, `aria-label`, and `onKeyDown` handler to unread notification rows. Keyboard-only users can now activate unread notifications with Enter or Space. *(v2.60.0)*

- [x] **56. ResetPasswordPage toggle aria-labels** — Added `aria-label` to both show/hide password toggle buttons on ResetPasswordPage ("Hide new password"/"Show new password" and "Hide confirm password"/"Show confirm password"), matching the LoginPage pattern. *(v2.61.0)*

- [x] **57. MfaTab input accessibility** — Added `id`/`htmlFor` associations to disable-flow password and authenticator code labels. Added `aria-label` to setup TOTP input and backup code regen input. Added `aria-label` to disable-flow password toggle button. All 4 TOTP/password inputs now programmatically labeled. *(v2.61.0)*

- [x] **58. Admin user password strength parity** — Added `.matches(/[A-Z]/)` and `.matches(/[0-9]/)` validators to `POST /api/users` and `PATCH /api/users/:id` password fields in combined.js, matching the strength rules enforced in auth.js for self-service password flows. *(v2.61.0)*

- [x] **59. CSV import modal accessibility** — Added `role="button"`, `tabIndex={0}`, `aria-label`, and `onKeyDown` handler to CsvImportModal drop-zone. Added `role="progressbar"` with `aria-valuenow/min/max` and `aria-label` to the upload progress bar. Keyboard users can now activate file picker and screen readers announce upload progress. *(v2.62.0)*

- [x] **60. Reports page label/select association** — Added `htmlFor`/`id` to link `<label>` and `<select>` elements in ReportCard params. Uses `report-{id}-{key}` pattern to avoid ID collisions. *(v2.62.0)*

- [x] **61. Settings page password accessibility** — Added `htmlFor`/`id` to change-password labels and inputs (`cp-current`, `cp-next`, `cp-confirm`). Added `aria-label` to all 3 change-password toggle buttons. Added `htmlFor`/`id` and toggle `aria-label` to UserModal password field. *(v2.62.0)*

- [x] **62. PMSchedules PATCH validation** — Added 7 body validators to `PATCH /api/pmschedules/:id`: `name` (max 200), `status` enum (active/inactive/paused), `frequency` (max 50), `estimated_hours` (float >= 0), `meter_threshold` (float >= 0), `compliance` (boolean), `next_due` (ISO 8601). Last PATCH route without express-validator guards. *(v2.63.0)*

- [x] **63. IoT threshold editor labels & view toggles** — Added `htmlFor`/`id` to 3 threshold label/input pairs (threshold-min, threshold-max, threshold-email). Added `aria-label` and `aria-pressed` to grid/list view toggle buttons. *(v2.63.0)*

- [x] **64. Settings API key form labels** — Added `htmlFor`/`id` to API key name and expiration inputs (`apikey-name`, `apikey-expires`). *(v2.63.0)*

- [x] **65. Vendors view toggle accessibility** — Added `aria-label` ("Grid view"/"Table view") and `aria-pressed` to icon-only view toggle buttons on VendorsPage. *(v2.64.0)*

- [x] **66. Assets view toggle accessibility** — Replaced `title` with `aria-label` and added `aria-pressed` to view toggle buttons on AssetsPage. Screen readers now announce toggle state. *(v2.64.0)*

- [x] **67. Inventory usage form labels** — Added `aria-label="Usage reason"` to unlabeled select and `aria-label="Work order or reference"` to unlabeled reference input in InventoryUsageLog form. *(v2.64.0)*

- [x] **68. Reports query param validation** — Added express-validator `query()` guards to `GET /api/reports/assets`: `status` (max 50), `building` (max 200), `category` (max 100). Added `days` integer validation (1–365) to `GET /api/reports/maintenance`. Previously, all query params were unvalidated, allowing arbitrarily long strings. *(v2.65.0)*

- [x] **69. IoT refresh button accessibility** — Added `aria-label="Refresh devices"` and `aria-hidden="true"` on icon to IoTPage refresh button. Was the last icon-only button using only `title` without `aria-label`. *(v2.65.0)*

## Low Impact / Deferred

- [ ] **70. Export notifications history** — Notifications can be marked read but cannot be exported for compliance audits. [DEFERRED]

- [ ] **71. Breadcrumb on all detail pages** — The Breadcrumb component exists but is not used on all detail/edit views. [DEFERRED]

- [ ] **72. ARIA tab roles** — Several pages with tab navigation missing `role="tablist"` / `role="tab"` / `aria-selected`. [DEFERRED]

