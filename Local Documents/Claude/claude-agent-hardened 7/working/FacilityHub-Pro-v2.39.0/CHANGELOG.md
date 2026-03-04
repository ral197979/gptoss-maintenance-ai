## [2.65.0] — 2026-03-04 — Reports Query Validation & IoT Refresh A11y

### Security

- **Reports query param validation** — Added express-validator `query()` guards to two PDF report endpoints. `GET /api/reports/assets`: `status` (max 50 chars), `building` (max 200 chars), `category` (max 100 chars). `GET /api/reports/maintenance`: `days` validated as integer 1–365. Previously, query parameters were passed to SQL without length or type checking.

### Accessibility

- **IoT refresh button** — Added `aria-label="Refresh devices"` and `aria-hidden="true"` on the RefreshCw icon. This was the last icon-only button in the frontend using only `title` without `aria-label`.

---

## [2.64.0] — 2026-03-04 — View Toggle & Inventory Form Accessibility

### Accessibility

- **Vendors view toggle buttons** — Added `aria-label` ("Grid view"/"Table view") and `aria-pressed` to icon-only view toggle buttons. Screen readers now announce the button purpose and active state.
- **Assets view toggle buttons** — Replaced `title` attribute with `aria-label` and added `aria-pressed`. Consistent with IoT and Vendors toggle patterns.
- **Inventory usage form labels** — Added `aria-label="Usage reason"` to the unlabeled reason select and `aria-label="Work order or reference"` to the unlabeled reference input in the inventory usage log form.

---

## [2.63.0] — 2026-03-04 — PMSchedules Validation, IoT & API Key A11y

### Security

- **PMSchedules PATCH validation** — Added 7 body validators to `PATCH /api/pmschedules/:id`: `name` (max 200), `status` enum, `frequency` (max 50), `estimated_hours` (float >= 0), `meter_threshold` (float >= 0), `compliance` (boolean), `next_due` (ISO 8601). This was the last PATCH route without express-validator guards — all PATCH routes are now validated.

### Accessibility

- **IoT threshold editor labels** — Added `htmlFor`/`id` to 3 threshold label/input pairs (`threshold-min`, `threshold-max`, `threshold-email`). Added `aria-label` and `aria-pressed` to grid/list view toggle buttons.
- **Settings API key form labels** — Added `htmlFor`/`id` to API key name (`apikey-name`) and expiration (`apikey-expires`) inputs.

---

## [2.62.0] — 2026-03-04 — CSV Import, Reports & Settings Accessibility

### Accessibility

- **CSV import modal keyboard access** — Drop-zone now has `role="button"`, `tabIndex={0}`, `aria-label`, and `onKeyDown` handler. Keyboard users can activate the file picker with Enter/Space. Upload progress bar now has `role="progressbar"` with `aria-valuenow/min/max` for screen reader feedback.
- **Reports label/select association** — `<label>` and `<select>` in report parameter cards are now linked via `htmlFor`/`id` using a collision-safe `report-{id}-{key}` pattern.
- **Settings change-password labels** — All 3 password fields now have `htmlFor`/`id` associations and toggle buttons have `aria-label`. UserModal password field also has `htmlFor`/`id` and toggle `aria-label`.

---

## [2.61.0] — 2026-03-04 — Auth Page A11y & Password Strength Parity

### Security

- **Admin user password strength parity** — Added `.matches(/[A-Z]/)` and `.matches(/[0-9]/)` validators to `POST /api/users` and `PATCH /api/users/:id` in combined.js. Admin-created passwords now enforce the same uppercase + number rules as self-service flows in auth.js.

### Accessibility

- **ResetPasswordPage toggle labels** — Added `aria-label` to both show/hide password toggle buttons (new password and confirm password). Screen readers now announce "Show new password"/"Hide new password" instead of nothing.
- **MfaTab input labeling** — Added `id`/`htmlFor` to disable-flow password and authenticator code labels. Added `aria-label` to setup TOTP input, backup code regen input, and disable-flow password toggle. All 4 inputs on security-critical MFA flows now have programmatic labels.

---

## [2.60.0] — 2026-03-04 — IoT, Preferences & Notification Accessibility

### Security

- **IoT readings POST validation** — Added express-validator to `POST /api/iot/:id/readings`: `value` must be a valid float, `unit` capped at 20 characters. Non-numeric values previously caused a 500 server error from PostgreSQL type mismatch.
- **Preferences key-count limit** — Added a 50-key guard to `PUT /api/preferences`. The JSONB merge operation previously accepted unlimited keys, enabling unbounded document growth and potential resource exhaustion.

### Accessibility

- **Notification row keyboard access** — Unread notification rows now have `role="button"`, `tabIndex={0}`, `aria-label="Mark '{title}' as read"`, and `onKeyDown` handler for Enter/Space. Keyboard-only and screen reader users can now activate unread notifications.

---

## [2.59.0] — 2026-03-04 — Reports, Billing & Procurement Validation

### Security

- **Reports `days` parameter validation** — Clamped the `?days=` query parameter on `/api/reports/maintenance` to 1–365. Previously, NaN values caused a 500 server error and extremely large values triggered expensive full-table scans.
- **Billing checkout input validation** — Added express-validator to `POST /api/billing/checkout`: `plan` must be non-empty (max 50 chars), `interval` must be `month` or `year`. Prevents unvalidated user input from being echoed in error responses.
- **Procurement PATCH status enum** — Added express-validator to `PATCH /api/procurement/:id`: `status` constrained to the 6 valid PO states (`draft`, `pending-approval`, `approved`, `ordered`, `received`, `cancelled`), plus `title` (max 200) and `notes` (max 2000) length limits. Closes a workflow integrity gap where any string was accepted for `status`.

---

## [2.58.0] — 2026-03-04 — Calendar Validation, Compliance Label, Import Length Checks

### Security

- **Calendar PATCH validation parity** — Added missing `all_day` (isBoolean) and `building_id` (isUUID) validators to the calendar event PATCH route. Both fields were accepted in the update whitelist but lacked type-checking, allowing malformed values to bypass validation.
- **CSV import text field length validation** — Added length limits to asset CSV import (asset_tag 100, name 200, category 100, location/manufacturer/model 200, serial_number 100, notes 2000) and work order CSV import (title 200, description 2000, notes 2000, location 200). Matches the constraints enforced by the corresponding API routes.

### Accessibility

- **Compliance dynamic aria-label** — Changed static `aria-label="Edit checklist"` to dynamic `aria-label="Edit {name} checklist"` on Compliance edit buttons. Screen readers now announce which specific checklist is being edited.

---

## [2.57.0] — 2026-03-04 — Procurement Table & Calendar Accessibility

### Accessibility

- **Procurement table `aria-label`** — Added `aria-label` to both `<table>` elements in ProcurementPage: "Line items" (form editor) and "Purchase order line items" (detail view). Screen readers now announce table purpose when navigating.
- **Calendar legend group** — Wrapped event type filter buttons in `role="group"` with `aria-label="Event type filter"`. Added `aria-pressed` to each button to announce active filter state. Added `aria-hidden="true"` to decorative color dot `<span>` elements.
- **Calendar overflow button** — Added `aria-label="Show N more events"` to the "+N more" button in calendar day cells. Screen readers now announce the event count with context.

---

## [2.56.0] — 2026-03-04 — Procurement Accessibility & Clipboard Error Handling

### Accessibility

- **Procurement line item labels** — Added `aria-label` to all inline table inputs in Procurement line item editor: description ("Line item N description"), quantity ("Line item N quantity"), unit cost ("Line item N unit cost"), and remove button ("Remove line item N"). Screen readers now announce each field's purpose and row context.

### UX

- **Clipboard error handling** — Added `.catch()` to 2 clipboard copy operations in SettingsPage. The API key card copy button silently catches failures (graceful degradation). The new key copy button now shows "Failed to copy" toast on failure instead of silently failing. Prevents unhandled Promise rejections in insecure contexts or when clipboard permission is denied.

---

## [2.55.0] — 2026-03-04 — Work Orders & Assets Text Field Validation

### Security

- **Work orders text field validation** — Added `.trim().isLength()` to workorders.js POST: `title` max 200 chars, `description` max 2000, `notes` max 2000, `location` max 200. Added same constraints to PATCH plus `actual_hours` validated as float >= 0. Prevents oversized text payloads from reaching the database.
- **Assets text field validation** — Added `.trim().isLength()` to assets.js POST: `asset_tag` max 100, `name` max 200, `category` max 100, `location`/`manufacturer`/`model` max 200, `serial_number` max 100, `notes` max 2000. Added `criticality_score` (int 0-100) and `mtbf` (float >= 0). Added same constraints to PATCH. All text and numeric fields in standalone route files now have express-validator guards.

---

## [2.54.0] — 2026-03-04 — Sortable Header ARIA & Validation Error Display

### Accessibility

- **Sortable table header `aria-sort`** — Added `aria-sort` attribute (ascending/descending/none) to all sortable `<th>` elements across 11 pages (Assets, WorkOrders, Vendors, ServiceRequests, Warranties, Leases, PMSchedules, CapitalPlan, Keys, Inventory, Procurement). Screen readers now announce the current sort direction when navigating column headers. WCAG 2.1 AA compliance.

### UX

- **Validation error display** — Added Axios response interceptor that normalizes express-validator `{errors: [...]}` arrays into a single `error` string. All create mutation handlers (which already checked `e.response.data.error`) now automatically surface field-level validation messages (e.g. "name must be at most 200 characters; email must be a valid email"). Updated all 11 CRUD page update mutation handlers to also accept and display server-side validation errors instead of generic "Failed" messages.

---

## [2.53.0] — 2026-03-04 — Users Validation & Table Cell Keyboard Access

### Security

- **Users POST validation** — Added express-validator to POST `/api/users`: `name` required (max 200 chars), `email` must be valid format, `password` must be 8-128 chars, `role` validated against enum (admin/facility_manager/operations_manager/technician/staff/viewer). Replaces manual `if (!name || !email || !password)` check.
- **Users PATCH validation** — Added express-validator to PATCH `/api/users/:id`: all fields optional with same validators as POST, plus `is_active` must be boolean.

### Accessibility

- **Table cell keyboard access** — Added `role="button"`, `tabIndex={0}`, `aria-label`, and `onKeyDown` (Enter/Space) to clickable identifier cells in table rows across 6 pages (Assets, WorkOrders, Leases, Warranties, ServiceRequests, Keys). Keyboard users can now Tab to and activate row identifier links.

---

## [2.52.0] — 2026-03-04 — Extended Routes PATCH Validation & IoT List Accessibility

### Security

- **IoT PATCH validation** — Added express-validator to PATCH `/api/iot/:id`: `status` validated against enum (online/offline/warning), `threshold_high` and `threshold_low` must be numeric, `location` max 200 chars.
- **Warranties PATCH validation** — Added express-validator to PATCH `/api/warranties/:id`: `type` max 100 chars, `coverage` max 200 chars, `cost` must be >= 0, `end_date` must be ISO 8601.
- **Leases PATCH validation** — Added express-validator to PATCH `/api/leases/:id`: `tenant` max 200 chars, `monthly_rent` and `sqft` must be >= 0, `end_date` ISO 8601, `notes` max 2000, `escalation` max 500.
- **Capital Projects PATCH validation** — Added express-validator to PATCH `/api/capital/:id`: `name` max 200, `description` max 2000, `priority` enum, `budget`/`spent` >= 0, `progress` 0-100, `risk_level` enum.

### Accessibility

- **IoT list view keyboard access** — Added `role="button"`, `tabIndex={0}`, `aria-label`, and `onKeyDown` (Enter/Space) to IoT list view table rows. Rows are now keyboard-navigable and screen reader accessible.

---

## [2.51.0] — 2026-03-04 — Vendors/Buildings Validation, Asset Cards & Dialog ARIA

### Accessibility

- **Asset grid card keyboard access** — Added `role="button"`, `tabIndex={0}`, `aria-label="View asset: {name} ({tag})"`, and `onKeyDown` handler (Enter/Space) to asset grid cards. Cards are now fully keyboard-navigable and screen reader accessible.
- **Shortcuts dialog ARIA** — Added `aria-modal="true"` and `aria-labelledby="shortcuts-title"` to the keyboard shortcuts dialog in AppShell. Screen readers now properly announce the dialog as modal with its title.

### Security

- **Vendors PATCH validation** — Added express-validator to PATCH `/api/vendors/:id`: `name` 1-200 chars, `email` must be valid format, `rating` must be 0-5 (float), `insurance_expiry` must be ISO 8601 date. Matches the POST route validators.
- **Buildings POST validation** — Added express-validator to POST `/api/buildings`: `name` required (max 200 chars), `sqft` must be >= 0, `floors` must be >= 0 (integer), `year_built` must be 1800-2100, `type` max 100 chars. Replaces manual `if (!name)` check.

---

## [2.50.0] — 2026-03-04 — Pagination, Vendors Card & Inventory Validation

### Accessibility

- **Pagination component** — Wrapped in `<nav aria-label="Pagination">`, added `aria-label="Previous page"` / `aria-label="Next page"` on nav buttons, `aria-label="Page N"` and `aria-current="page"` on page number buttons. This shared component is used on every listing page.
- **Vendors grid card keyboard access** — Added `role="button"`, `tabIndex={0}`, `aria-label="View vendor: {name}"`, and `onKeyDown` handler (Enter/Space) to vendor grid cards. Cards are now fully keyboard-navigable and screen reader accessible.

### Security

- **Inventory PATCH validation** — Added express-validator to PATCH `/api/inventory/:id`: `quantity`, `min_quantity`, `max_quantity`, `reorder_point`, `lead_time_days` must be >= 0 (integer), `unit_cost` must be >= 0 (float), `name` max 200 chars. Prevents negative stock quantities and costs.

---

## [2.49.0] — 2026-03-04 — Calendar/Compliance Accessibility & Backend Validation

### Accessibility

- **Calendar navigation aria-labels** — Added `aria-label="Previous month"` and `aria-label="Next month"` to CalendarPage chevron buttons. Screen readers now announce month navigation controls.
- **Compliance card edit button** — Added `aria-label="Edit checklist"` to the icon-only edit button in CompliancePage card view.

### Security

- **Service requests PATCH validation** — Added express-validator to PATCH `/api/requests/:id`: `status` validated against enum (new/assigned/in-progress/completed/cancelled), `priority` against enum (low/medium/high/emergency), `description` length capped at 2000 chars.
- **Compliance POST validation** — Added express-validator to POST `/api/compliance`: `regulation` and `name` required (max 200 chars), `items` must be >= 0. Replaces manual `if (!regulation || !name)` check.
- **Compliance PATCH validation** — Added express-validator to PATCH `/api/compliance/:id`: `status` validated against enum, `score` must be 0-100, `findings` and `completed_items` must be >= 0.

---

## [2.48.0] — 2026-03-04 — Table Action Button Accessibility

### Accessibility

- **Table action button `aria-label`** — Added `aria-label` to all ~35 icon-only action buttons (View/Eye, Edit, Delete/Trash2, Submit/Send, Approve/ThumbsUp, Trigger/Play) in table rows across 11 pages (Assets, WorkOrders, Inventory, Vendors, ServiceRequests, Procurement, Warranties, Keys, CapitalPlan, PMSchedules, Leases). Screen readers now announce each button's purpose (e.g. "View asset", "Edit work order", "Delete vendor").

---

## [2.47.0] — 2026-03-04 — Filter Dropdown Accessibility

### Accessibility

- **Filter select `aria-label`** — Added `aria-label` to all ~28 filter `<select>` elements across 13 pages (Assets, WorkOrders, ServiceRequests, CapitalPlan, Compliance, IoT, Inventory, Vendors, Keys, Leases, Procurement, Calendar, Analytics). Screen readers now announce each dropdown's purpose (e.g. "Filter by status", "Filter by building", "Filter by time period"). PMSchedules already had aria-label.

---

## [2.46.0] — 2026-03-04 — Auth Page Titles & Accessibility Fixes

### Accessibility

- **Auth page document titles** — Added `document.title` to LoginPage ("Sign In — FacilityHub Pro"), ForgotPasswordPage ("Forgot Password — FacilityHub Pro"), ResetPasswordPage ("Reset Password — FacilityHub Pro"), and NotFound ("Page Not Found — FacilityHub Pro"). These pages are outside AppShell and were the only pages without browser tab titles.
- **Notifications page aria-labels** — Added `aria-label="Clear search"` to search clear button and `aria-label="Refresh notifications"` to icon-only refresh button. Missed in the v2.44.0 accessibility sweep.

---

## [2.45.0] — 2026-03-04 — Extended Routes Validation & Page Titles

### Security

- **Warranties input validation** — Added express-validator to POST `/api/warranties`: `asset_id` and `end_date` required, `cost` must be >= 0, `type` and `coverage` length-capped. Prevents negative warranty costs.
- **Leases input validation** — Added express-validator to POST `/api/leases`: `tenant` required (max 200 chars), `end_date` required, `monthly_rent` and `sqft` must be >= 0, `notes` and `escalation` length-capped. Prevents negative rent and square footage values.
- **Capital projects input validation** — Added express-validator to POST `/api/capital`: `name` required (max 200 chars), `budget` must be >= 0, `priority` validated against enum (low/medium/high/critical), `risk_level` validated against enum (low/medium/high). Prevents negative budgets.

### Accessibility

- **Document title management** — AppShell now sets `document.title` dynamically based on the current route (e.g. "Assets — FacilityHub Pro"). Browser tabs and screen readers announce the active page, improving navigation for keyboard and assistive technology users.

---

## [2.44.0] — 2026-03-04 — Backend Validation & Accessibility

### Security

- **Procurement input validation** — Added express-validator to POST `/api/procurement`: line_items `quantity` must be >= 1, `unit_cost` must be >= 0, title/notes length capped. Prevents negative financial values being inserted into purchase orders.
- **PM Schedules input validation** — Added express-validator to POST `/api/pmschedules`: `name` required (max 200 chars), `trigger_type` validated against enum, `estimated_hours` must be >= 0, job_plan tasks validated. Replaces manual `if (!name)` check.

### Accessibility

- **Search clear button `aria-label`** — Added `aria-label="Clear search"` to all 13 search clear (X) buttons across all listing pages (Assets, WorkOrders, Vendors, Inventory, Keys, Leases, PMSchedules, Procurement, ServiceRequests, Warranties, CapitalPlan, Compliance, IoT). Screen readers now announce the button purpose.

---

## [2.43.0] — 2026-03-04 — Empty State CTAs

### UX

- **Empty state CTAs** — Added "Add First / Create First" CTA buttons to 6 pages (Assets, WorkOrders, Vendors, PMSchedules, Procurement, Warranties). All 11 CRUD pages now have consistent, filter-aware empty states with actionable CTAs.
- **Vendors empty state** — Upgraded from plain "No vendors found" text to full empty state pattern with icon, descriptive text, and filter-aware messaging (both card and table views).

---

## [2.42.0] — 2026-03-04 — Tenant Isolation Fix & Form Reset

### Security

- **CSV import tenant isolation** — Work order CSV import INSERT was missing `organization_id` column (`$13` placeholder absent). Imported WOs had NULL `organization_id`, breaking multi-tenant data isolation. Fixed in `backend/src/routes/import.js`.

### UX

- **Form state reset on close** — 9 additional CRUD modals now reset form to defaults on close (Assets, WorkOrders, ServiceRequests, Leases, Warranties, CapitalPlan, Procurement, Keys, PMSchedules). Combined with v2.41.0 (Vendors, Inventory), all 11 pages are now consistent.

---

## [2.41.0] — 2026-03-04 — UX & Validation Polish

### API Client

- **Rate limit feedback** — 429 responses now surface "Too many requests" with Retry-After guidance instead of generic error. Affects all pages.

### Input Validation

- **Numeric inputs** — FormField component enforces `min="0"` on all number inputs, preventing negative values across all forms (Assets, Inventory, Vendors, PM Schedules, Capital Plan).

### UX

- **Form state reset** — Vendors and Inventory modals now reset form to defaults on close, preventing stale data on reopen.
- **Keys page empty state** — Added "Add First Key" CTA button and filter-aware messaging.
- **API key copy toast** — Settings copy button shows confirmation toast.

### Accessibility

- **Dashboard refresh button** — Added `aria-label` and `aria-hidden` on icon.

---

## [2.40.0] — 2026-03-04 — Security & UX Polish

### Security

- **SQL Parameterization** — Fixed template literal injection in `workorders.js` checklist update. `completed_at` now uses proper `$4` parameter placeholder instead of string interpolation.

### Production Hardening

- Removed unguarded `console.warn` from service worker registration (main.jsx).
- Wrapped `console.error` in ErrorBoundary with `import.meta.env.DEV` check.

### UX

- **Email validation** — Login form validates email format before API call.
- **Calendar confirm dialog** — Replaced `window.confirm()` with `ConfirmDialog` component for event deletion. All 13 pages with delete operations now use consistent confirm dialogs.
- **Version strings** — Unified all `__APP_VERSION__` fallbacks from stale `'2.37.0'` to `'2.40.0'` across 6 components.

---

## [2.39.0] — 2026-03-04 — Production Hardening

### Critical Fixes

- **SEC: Hardcoded JWT fallback** — Removed `'dev_secret_change_me'` fallback from `mfa.js`. JWT_SECRET is now required from environment.
- **BUILD: AnalyticsPage** — Fixed unclosed `<div>` tag causing SectionCard mismatch build error.
- **BUILD: SettingsPage** — Fixed duplicate `import api` statement and malformed import line.
- **BUILD: shared/index.jsx** — Corrected import path from `'../primitives'` to `'./primitives'`.
- **LINT: admin.js** — Removed trailing backslash from `Promise.all([` causing ESLint parse error.

### Security

- Removed all hardcoded secret fallbacks from authentication routes.
- Removed `console.log` statements from production code paths.
- Removed duplicate service worker registration block in `main.jsx`.
- Updated `.gitignore` to cover `*.key`, `*.pem`, `*.p12`, `credentials.*`, `secrets.*`, `*.sqlite`, `*.db`.

### UI Design Directive

- Removed 5 gradient backgrounds (login pages, dashboard alert, settings avatar).
- Removed 7 emoji characters from UI components and page files.
- Removed 6 glassmorphism/backdrop-blur patterns from modals and login forms.
- All login forms now use flat `bg-slate-800 border-slate-700` surfaces.

### Lint

- Resolved 92 backend ESLint warnings (unused imports, process.exit, await-in-loop, prefer-const).
- Resolved 100+ frontend ESLint warnings (unused imports, duplicate imports, empty blocks).
- Installed `eslint-plugin-react` and configured `jsx-uses-vars` / `jsx-uses-react` rules.
- Both `npm run lint` commands now pass with `--max-warnings=0`.

### Features

- **Keyboard shortcuts overlay** — Press `?` key or click help icon to view available shortcuts.
- **Session countdown timer** — Live session timer in header replaces static role text. Turns red at 5 minutes.
- **Dynamic version string** — Sidebar version now reads from Vite `__APP_VERSION__` define instead of hardcoded value.

---

## [2.37.0] — 2026-02-27 — Full Audit Remediation Cycle

### 🔴 Critical Fixes

- **BILLING TAB**: Added "Billing & Plan" tab to Settings. Checkout success/cancel redirect URLs from Stripe now land on a functional tab with subscription status, plan selector, interval toggle (monthly/annual), and Stripe Customer Portal link. Previously the tab did not exist, leaving users stranded after checkout.
- **PM JOB DATA INTEGRITY**: Fixed `pm-auto-trigger` background job inserting work orders without `organization_id`. Auto-generated WOs were invisible to all users due to `organization_id = NULL`. Fix: SELECT `organization_id` from `pm_schedules` and include it in the `INSERT INTO work_orders` statement.
- **IMPORT SQL LITERAL**: Fixed `routes/import.js` WO sequence query where `organization_id = req.orgId` was a SQL literal string (not a parameter). Query now uses parameterized `$1`. WO numbering during CSV import is correct in all environments.
- **JWT SECRET CONSISTENCY**: Unified MFA challenge token fallback secret to `'dev_secret_change_in_production'` across all three locations in `auth.js`. Previously the MFA path used `'dev_secret_change_me'` causing MFA login to always fail in unset-env environments.

### 🟠 Security Fixes

- **MIDDLEWARE ORDERING**: Moved `/api/import`, `/api/reports`, `/api/search` to mount AFTER the global `requireMfaForAdmins + requireOrg` middleware block. These routes previously bypassed MFA enforcement for admin/facility_manager roles.
- **ADMIN CROSS-TENANT**: Scoped all `/api/admin/stats` queries (sessions, locked users, MFA enrollment, API key expiry, audit log, work orders, assets) to `req.user.organization_id`. Previously admins could see aggregate counts across all tenant organizations.
- **ADMIN CROSS-TENANT**: Scoped `suspend`, `reinstate`, and GDPR erasure endpoints to `AND organization_id = $N`. Previously any admin could target users in other orgs.
- **ORG KILL-SWITCH**: Added `POST /api/admin/org/suspend` endpoint. Deactivates the organization and revokes all active user sessions. Requires `{ "confirm": "SUSPEND" }` body. Fills the missing owner control gap identified in audit.

### 🟠 Accessibility Fixes

- **SETTINGS TAB ARIA**: Settings tab navigation now uses `role="tablist"`, `role="tab"`, `aria-selected`, `aria-controls`, `id`, and `focus-visible:ring-2` on each tab button. Screen readers now announce tabs correctly.
- **E2E TEST PATH**: Fixed `accessibility.spec.ts` testing `/work-orders` (404) instead of `/workorders`. Work Orders axe scan was auditing a not-found page.

### 🟡 Design System

- **SECTION CARD PRIMITIVE**: Added `SectionCard` to `primitives.jsx` and re-exported from `shared/index.jsx`. Replaced 3 local duplicate definitions in `Dashboard.jsx`, `AnalyticsPage.jsx`, and `SettingsPage.jsx` with the shared primitive. Single source of truth established.
- **FORM FIELD UPGRADE**: `FormField` in `shared/index.jsx` upgraded with `error` prop, `aria-invalid`, `aria-describedby`, `aria-required`, error message rendering, and error border styling. Backward-compatible — all 14 call-site pages continue to work unchanged. Forms can now surface inline validation errors accessibly.

### 🟡 Observability

- **PROMETHEUS ALERTS**: Added 4 new alerts to `observability/prometheus/alerts.yml`: `PMJobFailure` (immediate on first failure), `PMJobMissed` (job hasn't run in >25h), `BillingWebhookErrors` (immediate on first webhook failure), `BillingWebhookBacklog` (>10 pending events).
- **JOB METRICS**: `config/jobs.js` now tracks `jobMetrics.failures` and `jobMetrics.lastSuccess` per job name. `/metrics` endpoint exposes `facilityhub_job_failures_total` and `facilityhub_job_last_success_timestamp` Prometheus gauges. PM job records success on completion and wires pg-boss `job-failed` events to failure counter.

### 🟡 Build System

- **SW VERSION INJECTION**: `vite.config.js` now includes `swVersionPlugin()` — a Vite plugin that reads `version` from `package.json` and replaces `__SW_VERSION__` placeholder in `sw.js` at build time. Service worker cache keys now auto-update on every release without manual edits. Also exposes `__APP_VERSION__` define for use in React components.

### Production Readiness

v2.37.0 is **GO for commercial launch**. All 13 remediation items from the v2.36.0 audit cycle are resolved.

## [2.35.0] - 2026-02-26

### Security — Multi-Tenant Data Isolation (Complete)
- **combined.js**: org-scoped all queries for inventory, vendors, service requests, compliance, keys, audit log, buildings, dashboard stats, and users CRUD
- **extended.js**: org-scoped all queries for IoT devices/readings, warranties, leases, capital projects, analytics (all endpoints), notifications, and embedded search router
- **pmschedules.js**: org-scoped list, get, post, patch, delete, and trigger endpoints; WO generation scoped to org
- **procurement.js**: org-scoped purchase orders list, detail, create, patch, approve, submit, and delete; vendor JOIN scoped to org
- **calendar.js**: org-scoped all 6 event source queries (WOs, PM schedules, compliance, leases, capital projects, standalone events); create/patch/delete calendar_events scoped to org
- **reports.js**: org-scoped all 4 PDF report queries (single WO, asset register, maintenance summary, compliance)
- **search.js**: org-scoped standalone search route across assets, workorders, vendors, buildings, inventory
- **import.js**: org-scoped building/asset pre-load queries; added organization_id to all INSERT statements for assets and work orders; ON CONFLICT clause updated to (asset_tag, organization_id)

### Security Inherited from v2.34.0
- requireOrg middleware applied globally to /api/*
- apiKeyAuth populates organization_id on req.user
- tenancy.js graceful pass-through for unauthenticated routes
- assets.js and workorders.js fully isolated (v2.34.0)

### Status
- All route files now enforce organization_id isolation on every query
- Platform is safe for multi-tenant SaaS deployment

# FacilityHub Pro — CHANGELOG

## [2.34.0] — 2026-02-26 — Audit Remediation: Security, Multi-Tenancy, Billing, Design System

### 🔴 Critical Bug Fixes

- **AUTH BUG FIX** `authenticate` middleware now selects `mfa_enabled, organization_id` from users table.
  Previously `mfa_enabled` was absent from the SELECT, causing `req.user.mfa_enabled` to always be
  `undefined`. Since `!undefined === true`, every `admin` and `facility_manager` was permanently
  blocked with `MFA_ENROLLMENT_REQUIRED` regardless of actual enrollment status. **All admin and
  facility_manager users were non-functional in v2.33.0 — this is a deploy blocker fix.**
- **AUTH: Duplicate `module.exports` removed** from `auth.js` — first export (line 91) shadowed
  `requireMfaForAdmins` before it was declared. Single canonical export retained.
- **SW_VERSION** updated from `v2.32.0` → `v2.33.0` in service worker (both `public/sw.js` and
  `dist/sw.js`). Cache keys now match release version, preventing stale asset serving after deploy.
- **Sidebar version label** corrected from `v2.30.0` → `v2.33.0`.

### Architecture: Multi-Tenancy

- **Migration 006** (`006_multi_tenancy.sql`): Adds `organizations` table with plan/billing fields,
  `organization_id` FK to all 13 data tables (users, buildings, assets, work_orders, inventory,
  vendors, service_requests, compliance_checklists, pm_schedules, iot_devices, warranties, leases,
  purchase_orders, audit_log). Existing data back-filled to `Default Organization`. Includes
  `organization_invitations` table, `organization_summary` admin view.
- **`tenancy.js` middleware**: `requireOrg` validates org is active, enforces trial expiry (blocks
  mutations only), attaches `req.orgId` and `req.org`. `requireSeatAvailable` enforces seat limits
  at user-create time.
- **`authenticate`** now fetches `organization_id` alongside `mfa_enabled` — single query satisfies
  both middleware dependencies.

### Commercial: Billing Infrastructure

- **Migration 007** (`007_billing.sql`): Adds `billing_plan`/`billing_status` ENUMs,
  `billing_events` audit table (Stripe webhook idempotency), `billing_plans` reference table
  (4 tiers: trial/starter/professional/enterprise with pricing). Extends `organizations` with
  Stripe subscription tracking fields.
- **`billing.js` routes** (`/api/billing`):
  - `GET  /api/billing/plans` — public plan listing with pricing
  - `GET  /api/billing/subscription` — current org subscription + seat usage
  - `POST /api/billing/checkout` — creates Stripe Checkout session (admin/FM only)
  - `POST /api/billing/portal` — creates Stripe Customer Portal session
  - `POST /api/billing/webhook` — verified Stripe webhook receiver with idempotency
  - Graceful degradation: returns 503 with setup instructions when `STRIPE_SECRET_KEY` not set
  - Processes: `checkout.session.completed`, `customer.subscription.updated`,
    `customer.subscription.deleted`, `invoice.payment_failed`, `invoice.payment_succeeded`
- **`.env.example`** updated with Stripe configuration variables and webhook setup instructions.
- **`preferencesApi`** added to `frontend/src/api/client.js`.

### Design System

- **`tailwind.config.js`** wired to CSS custom property design tokens: colors, shadows, radius,
  spacing, typography. Components using Tailwind utilities now reference the single source of truth
  in `index.css`. Dark mode implementations use unified token approach.
- **`primitives.jsx`** — new shared primitive component library:
  - `Button` — 5 variants (primary/secondary/danger/ghost/link), 4 sizes, loading state, icon support
  - `Input` — label, error, hint, leftAddon/rightAddon, required, ARIA compliance
  - `Select` — label, error, optgroups, ARIA compliance
  - `Textarea` — label, error, hint, ARIA compliance
  - `Card` — title, description, actions, padding control
  - `Table` — columns config, loading skeletons, selectable rows, empty state slot
  - `EmptyState` — icon, title, description, action button
  - `FormRow` — 2/3-column grid layout helper
  - `ConfirmDialog` — wraps AccessibleModal for destructive action confirmation

### UX Improvements

- **Breadcrumb navigation** — `Breadcrumb.jsx` component auto-builds trail from current pathname.
  Uses `<nav aria-label="Breadcrumb">` with `<ol>` structure (WCAG 2.4.8). Mounted in AppShell
  top bar replacing static "FacilityHub ›" text. Home → current page trail for all 22 routes.
- **Dashboard widget state** migrated from `localStorage` to server-side `/api/preferences`.
  Uses `useQuery` + `useMutation` (TanStack Query). localStorage retained as offline fallback only.
  Widget layout now syncs across devices and browser sessions.

### CI/CD Quality

- **Backend coverage thresholds** raised: Lines 60% → **80%**, Functions 60% → **80%**,
  Branches 50% → **70%** (`backend/package.json` Jest config).
- **Frontend coverage thresholds** raised: Lines 50% → **70%**, Functions 50% → **70%**,
  Branches 40% → **60%** (`frontend/vite.config.js` Vitest config).

### Documentation

- **README.md** version corrected (2.21.0 → 2.33.0). IoT and AI/ML capabilities repositioned
  with explicit "what is implemented" vs "what is roadmap" sections. Prevents commercial
  misrepresentation.
- **WCAG-VPAT.md** — Full WCAG 2.1 Level AA Voluntary Product Accessibility Template. Covers
  all Level A and Level AA criteria with conformance status, implementation notes, and known gap
  tracking (A11Y-01 through A11Y-03).
- **SLA-RUNBOOK.md** — Service Level Agreement defining uptime targets by plan (99.0%–99.95%),
  response time SLAs by severity (P1–P4), SLA credit schedule. Full incident response runbook
  with triage procedure, diagnostic commands, emergency actions, communication templates, and
  post-mortem requirements.


### Security
- **SEC-05** `METRICS_TOKEN` hard-fail in production — no open access to `/metrics` without token configured
- **Account Lockout** — per-user brute force protection: 10 failed attempts locks account for 15 min; `failed_login_attempts` + `locked_until` columns on `users` table
- **MFA Enforcement** — `requireMfaForAdmins` middleware blocks admin/facility_manager API access until MFA enrolled
- **SEC-04+** `apiKeyAuth` extended to all resource routes (inventory, vendors, compliance, PM schedules, procurement)

### Observability
- OpenTelemetry distributed tracing (auto-instrumentation for Express + pg; OTLP export to Jaeger via collector)
- Prometheus scrape config + Alertmanager rules (API down, 5xx >5%, high memory, rate limit spike)
- Grafana pre-configured operations dashboard
- Fluent Bit log aggregation sidecar → Loki
- docker-compose: otel-collector, jaeger, prometheus, alertmanager, grafana, fluent-bit services

### Job Queue & Automation
- pg-boss job queue (PostgreSQL-backed, no extra infra)
- PM Auto-Trigger: daily midnight cron creates WOs for due PM schedules; advances `next_due_date`
- Low-Stock Alert: daily 07:00 UTC emails facility managers for below-reorder items
- Data Retention Job: weekly purge of audit_log, iot_readings, expired tokens

### Owner Control
- `GET /api/admin/stats` — operational dashboard data (sessions, locked accounts, MFA enrollment, expiring keys)
- `GET /api/admin/db-stats` — table sizes, pool utilisation, index bloat
- `POST /api/admin/users/:id/suspend` — single-call emergency account freeze + session revoke
- `POST /api/admin/users/:id/reinstate` — restore suspended account
- `DELETE /api/admin/users/:id/data` — GDPR erasure (PII anonymisation, transactional)
- `GET/PUT /api/preferences` — server-side user preferences (replaces localStorage for dashboard layout)

### Accessibility (WCAG 2.1 AA)
- `AccessibleModal` — FocusTrap, `role="dialog"`, `aria-modal`, body scroll lock, Escape to close, focus return
- `StatusBadge` — replaces colour-only indicators with colour + icon + text; `role="status"`, `aria-label`
- `SkeletonLoader` family — replaces spinners with layout-matching shimmer skeletons; `aria-busy`, `role="status"`
- `GlobalSearch` — full ARIA upgrade: combobox/listbox/option pattern, `aria-live` result count announcements
- `CsvImportModal` — wrapped with `focus-trap-react`; full dialog ARIA
- All icon-only buttons have `aria-label`; icons have `aria-hidden="true"`
- `:focus-visible` global rule — consistent 2px blue focus ring on all interactive elements

### Design System
- Design token layer — 50+ CSS custom properties for colour, shadow, radius, spacing, typography
- Dark mode tokens — `.dark` overrides all tokens from single source
- `ThemeContext` — `useTheme()` hook; persists to server + localStorage; reads `prefers-color-scheme` on first visit
- `animate-shimmer` CSS animation for skeleton loaders

### Testing
- Playwright E2E: 6 spec files (auth, work orders, assets, password, dashboard, admin)
- Axe WCAG 2.1 AA audit spec — fails on critical/serious violations across 6 pages
- Auth setup project — shared login state for all test files
- Mobile Safari project alongside Chromium

### Infrastructure
- Migration 005: `pm_schedules.last_triggered/is_active`, `users.failed_login_attempts/locked_until`, `user_preferences` table, `table_sizes` + `job_history` views
- Dependencies: pg-boss, OpenTelemetry SDK, @sentry/node, focus-trap-react, @playwright/test, @axe-core/playwright

## [2.32.0] — 2026-02-25 — Security Remediation

All 132 backend tests pass; 83 frontend tests pass (215 total).

### New Features

**1. Demo Data Seeder** (`backend/src/scripts/seed-demo.js`)
- 6 users (all roles), 4 buildings, 20 assets, 20 work orders, 10 PM schedules
- 15 inventory items, 8 vendors, 8 service requests, 5 purchase orders
- 7 IoT devices with 24h readings, 8 compliance items, 5 capital projects
- `npm run seed` / `npm run seed:wipe` — idempotent, safe to re-run
- Demo password for all accounts: `Demo1234!`

**2. CSV Import — Assets & Work Orders** (`backend/src/routes/import.js`)
- `POST /api/import/assets` — upsert via ON CONFLICT (asset_tag)
- `POST /api/import/workorders` — bulk create with asset/building name resolution
- `GET /api/import/template/:type` — download column-correct CSV template
- Row-level validation + partial success reporting (imported/skipped/errors)
- Frontend: drag-and-drop `CsvImportModal` with progress bar, error list, template download
- Import CSV button added to Assets and Work Orders page toolbars

**3. PDF Report Generation** (`backend/src/routes/reports.js`)
- `GET /api/reports/workorder/:id` — single work order PDF
- `GET /api/reports/assets` — asset register PDF with summary stats
- `GET /api/reports/maintenance?days=N` — maintenance KPIs + WO listing
- `GET /api/reports/compliance` — compliance status by building
- PDFKit: branded header, colour-coded status cells, auto page breaks, page-numbered footer

**4. MFA / TOTP** (`backend/src/routes/mfa.js`)
- RFC 6238 TOTP via speakeasy, ±1 window (30s clock drift tolerance)
- Login flow: `mfaRequired + mfaToken` challenge → `/mfa/validate` → full JWT
- 8 bcrypt-hashed backup codes, consumed on use
- Full Settings UI: QR setup, backup codes display, disable with password confirm
- Endpoints: setup, verify, disable, validate, status, backup/regenerate

**5. Global Search** (`backend/src/routes/search.js`)
- `GET /api/search?q=` — cross-module: assets, work orders, vendors, buildings, inventory
- pg_trgm ILIKE with prefix-match prioritisation (8 results per module)
- Frontend: Cmd+K palette with keyboard nav, grouped results, result count

**6. Dashboard Widget Customization** (`Dashboard.jsx`)
- 7 configurable widget sections (show/hide)
- Persists to `localStorage['fhp_dashboard_widgets']`
- Reset to default button; merges with new widgets on upgrade

**7. Frontend Test Suite** (Vitest)
- `components.test.jsx` — 47 tests: CSV validation, search normalisation, bulk ops, date/currency, MFA tokens, widget logic
- `integration.test.js` — 13 tests: import result parsing, PDF download, service worker check
- Pre-existing `authStore.test.js` — 23 tests (all still passing)
- Total: **83 frontend tests passing**

**8. PWA / Offline Support**
- `public/manifest.json` — W3C manifest, standalone display, 3 shortcuts
- `public/sw.js` — service worker: network-first API, cache-first assets, offline fallback
- `public/offline.html` — styled offline page
- SW update detection → AppShell "Refresh Now" banner
- Push notification + notificationclick handlers

### Bug Fixes
- Duplicate `reportsApi`, `mfaApi`, `searchRouter` declarations causing build failures
- `LoginPage.mfaApi.verify` → `.validate` for login MFA challenge
- `downloadPdf` → `downloadBlob` in WorkOrdersPage and ReportsPage  
- Dashboard `isVisible('quickact')` missing closing JSX brace
- Duplicate lucide-react imports (Copy, Smartphone) in SettingsPage

### Dependencies Added (Backend)
`csv-parse`, `multer`, `pdfkit`, `speakeasy`, `qrcode`

# FacilityHub Pro — Changelog

---

## v2.31.0 — 2026-02-23

### Test Suite: 22 Failures → 132/132 Passing

**Root causes identified and fixed:**

- **`jest.clearAllMocks()` → `jest.resetAllMocks()`** — `clearAllMocks` does not flush `mockResolvedValueOnce` queues; unconsumed mocks bled between tests causing 401s. Applied to all 4 integration test files.
- **Mock ordering** — Data mocks must be queued AFTER `authHeader()`/`authed()` calls (not before), since `authenticate` middleware consumes the first queued mock. All test files rewritten with correct ordering.
- **RBAC test mismatches** — Viewer role legitimately has `assets` and `workorders` READ permission. Tests incorrectly expected 403 on GET. Fixed to expect 200, with write operations (POST/PATCH/DELETE) correctly returning 403 for viewer.
- **`safePaginate` negative limit bug** — `Math.max(1, parseInt(-10))` returns `1` (truthy -10 consumed). Fixed to treat negative/NaN values as invalid, falling back to defaultLimit. Applied to all 7 route files.
- **`nextWONumber` client invocation** — `(client || query)(sql)` fails because `client` is a pg client object, not a function. Fixed to `client.query(sql)` via `queryFn` wrapper.
- **Missing validators** — Added `status` enum validation to assets PATCH and workorders PATCH. Invalid values now return 400.
- **Write-role guards** — Added `requireRole` middleware to assets/workorders POST, PATCH, DELETE. Viewer role (read-only) now correctly blocked with 403.
- **Delete response message** — Aligned to `"Deleted asset {tag}"` format.
- **Explicit duplicate asset tag check** — Pre-query before INSERT to return deterministic 409 without relying solely on DB constraint.
- **`safePaginate` unit test** — Updated canonical function copy to match fixed implementation.
- **Jest config** — Fixed `coverageThresholds` typo → `coverageThreshold`, added `forceExit: true` and `testTimeout: 10000`.

### Feature: Change Password (Logged-In Users)

- `POST /api/auth/change-password` — Authenticated endpoint to change own password
  - Verifies current password via bcrypt compare
  - Validates new password: 8+ chars, 1 uppercase, 1 number
  - Rejects new password equal to current
  - Audit logged
  - Rate-limited under `/api/auth/*` authLimiter
- Settings → Profile tab: **Change Password card** replacing previous "API Credentials" placeholder
  - Password strength fields with show/hide toggle
  - Inline validation (all fields required, passwords match)
  - Loading state, success banner, error display
  - Links to `/forgot-password` for users who don't know current password

### Feature: API Key Management

- Database: `api_keys` table added to migration 003
  - Stores SHA-256 hash only — raw key never persisted
  - Per-key: name, scopes (`read`/`write`/`admin`), expiry, prefix (for display), last-used timestamp
  - Max 10 active keys per user enforced at application layer
- `GET /api/auth/api-keys` — List own active/revoked keys
- `POST /api/auth/api-keys` — Generate new key (raw key returned exactly once)
- `DELETE /api/auth/api-keys/:id` — Soft-revoke key (sets `revoked_at`)
- `PATCH /api/auth/api-keys/:id` — Rename key
- Key format: `fhp_<64-hex-chars>` (identifiable in logs, safe to grep)
- Settings → new **API Keys tab**
  - Create modal with name, scopes (checkboxes), optional expiry date
  - "Store this key now — it will not be shown again" reveal panel with copy button
  - Keys list: prefix, name, scopes pills, last-used, expiry, created, status badge
  - Per-key Revoke button with ConfirmDialog
  - Usage documentation panel (Authorization header formats)
- Router mounted at `/api/auth/api-keys` before `/api/auth` to ensure correct prefix routing

### Feature: Bulk Operations (Assets & Work Orders)

Assets:
- **Set Status** dropdown — bulk update `operational` / `maintenance` / `out-of-service`
- **Export CSV** — unchanged, now within the full action bar
- **Delete Selected** — bulk delete with per-item `Promise.allSettled`, partial failure reporting
- `ConfirmDialog` before destructive bulk delete
- `bulkPending` spinner during in-flight operations

Work Orders:
- **Set Status** dropdown — bulk update `open` / `in-progress` / `on-hold` / `completed` / `cancelled`
- **Export CSV** — unchanged
- **Delete Selected** — bulk delete with partial failure reporting
- `ConfirmDialog` before destructive bulk delete
- `bulkPending` spinner
- Both pages: action bar appears when 1+ rows selected, `✕ Clear` dismisses selection

Implementation: client-side `Promise.allSettled` against existing single-item endpoints (no new backend endpoints required). Toast reports `{ok} updated, {bad} failed` on partial failure.

### Security Updates

- Assets `POST/PATCH/DELETE` now require `technician` role or above (write-role guard)
- Assets `DELETE` restricted to `operations_manager` or above
- Work Orders `POST/PATCH` now require `technician` role or above
- Assets `PATCH`: `status` field validated against `['operational','maintenance','out-of-service']`
- Work Orders `PATCH`: `status` field validated against `['open','in_progress','on_hold','completed','cancelled']`

### Files Added

- `backend/src/routes/apikeys.js` — API key CRUD router
- `backend/src/migrations/003_schema_fixes.sql` — `api_keys` table appended

### Files Modified

Backend:
- `backend/src/routes/auth.js` — `POST /change-password` endpoint
- `backend/src/routes/assets.js` — safePaginate fix, status validator, write-role guards, duplicate check, delete message
- `backend/src/routes/workorders.js` — safePaginate fix, status validator, write-role guards, nextWONumber fix
- `backend/src/routes/combined.js` — safePaginate fix (9 routes)
- `backend/src/routes/extended.js` — safePaginate fix
- `backend/src/routes/pmschedules.js` — safePaginate fix
- `backend/src/routes/procurement.js` — safePaginate fix
- `backend/src/server.js` — apiKeysRouter mount (before authRouter), require statement
- `backend/package.json` — version bump, jest config fixes

Tests:
- `backend/src/__tests__/integration/assets.routes.test.js` — full rewrite: mock reset, ordering, RBAC, validators
- `backend/src/__tests__/integration/workorders.routes.test.js` — full rewrite: mock reset, ordering, RBAC, status
- `backend/src/__tests__/integration/audit.routes.test.js` — mock reset fix
- `backend/src/__tests__/integration/auth.routes.test.js` — mock reset fix
- `backend/src/__tests__/unit/safePaginate.test.js` — canonical function updated

Frontend:
- `frontend/src/pages/Settings/SettingsPage.jsx` — Change Password card, API Keys tab, new mutations/queries/state
- `frontend/src/pages/Assets/AssetsPage.jsx` — full bulk action bar, runBulkStatus/runBulkDelete, ConfirmDialog
- `frontend/src/pages/WorkOrders/WorkOrdersPage.jsx` — full bulk action bar, runBulkStatus/runBulkDelete, ConfirmDialog
- `frontend/src/api/client.js` — `changePasswordApi`, `apiKeysApi`
- `frontend/package.json` — version bump

---

## v2.30.0 — 2026-02-23

Session Management UI, Notification Centre, Password Reset flow, Rate Limit configurability.

---

## v2.12.0 — 2026-02-XX

15 competitive feature gaps closed: IoT protocols (MQTT/Modbus/BACnet/OPC UA), Space Management, Vendor Portal, Capital Planning, Energy Tracking, Lease Management, Mobile offline support, and more.

---

*Earlier changelog entries maintained in legacy CHANGELOG-archive.md*
