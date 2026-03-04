# IMPROVEMENTS.md — FacilityHub Pro v2.41.0

Ranked by impact. Checked items are implemented.

---

## High Impact

- [x] **1. Keyboard shortcut help overlay** — Press `?` to see available shortcuts. *(v2.39.0)*

- [x] **2. Session activity indicator** — Live session countdown in header. *(v2.39.0)*

- [x] **3. SQL parameterization fix** — Fixed template literal injection in workorders.js checklist update. *(v2.40.0)*

- [x] **4. Rate limit feedback (429 handler)** — API client now intercepts 429 responses and surfaces user-friendly "Too many requests" message with Retry-After guidance. Affects all pages. *(v2.41.0)*

- [x] **5. Numeric input validation** — FormField component now enforces `min="0"` on all `type="number"` inputs, preventing negative values across all forms (Assets, Inventory, Vendors, PM Schedules, Capital Plan, etc). *(v2.41.0)*

## Medium Impact

- [x] **6. Confirm dialog for destructive actions** — CalendarPage `window.confirm()` replaced with `ConfirmDialog`. *(v2.40.0)*

- [x] **7. Email format validation** — LoginPage validates email format before API call. *(v2.40.0)*

- [x] **8. Production console statements** — Gated `console.warn/error` behind DEV check. *(v2.40.0)*

- [x] **9. Version fallback strings** — Unified from stale `'2.37.0'` to `'2.40.0'`. *(v2.40.0)*

- [x] **10. Form state reset on modal close** — Vendors and Inventory modal `onClose` now resets form to empty defaults, preventing stale data on reopen. *(v2.41.0)*

- [x] **11. API key copy toast** — Settings page copy button now shows toast confirmation instead of silent clipboard write. *(v2.41.0)*

- [x] **12. Keys page empty state** — Added "Add First Key" CTA button and filter-aware messaging to empty state. *(v2.41.0)*

- [x] **13. Dashboard accessibility** — Added `aria-label` and `aria-hidden` to icon-only refresh button. *(v2.41.0)*

## Low Impact / Deferred

- [ ] **14. Export notifications history** — Notifications can be marked read but cannot be exported for compliance audits. [DEFERRED]

- [ ] **15. Breadcrumb on all detail pages** — The Breadcrumb component exists but is not used on all detail/edit views. [DEFERRED]

- [ ] **16. ARIA tab roles** — Several pages with tab navigation missing `role="tablist"` / `role="tab"` / `aria-selected`. [DEFERRED]
