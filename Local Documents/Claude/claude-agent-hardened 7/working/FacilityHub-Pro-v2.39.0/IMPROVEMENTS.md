# IMPROVEMENTS.md — FacilityHub Pro v2.40.0

Ranked by impact. Checked items are implemented.

---

## High Impact

- [x] **1. Keyboard shortcut help overlay** — Users have no way to discover the Ctrl+K global search shortcut or other keyboard shortcuts. Add a `?` shortcut that shows available shortcuts in a dialog. *(v2.39.0)*

- [x] **2. Session activity indicator** — The 30-minute session timeout is documented but invisible to users. Add a subtle session countdown or "last active" indicator so users aren't surprised by expiry. *(v2.39.0)*

- [x] **3. Table row count summary** — Already implemented via shared Pagination component across 12 pages. Verified "Showing X-Y of Z" display is present and functional. *(pre-existing)*

- [x] **4. SQL parameterization fix** — Checklist item update in work orders used template literal string interpolation for `completed_at` value instead of parameterized query. Fixed to use `$4` parameter placeholder. *(v2.40.0)*

## Medium Impact

- [x] **5. Dark mode toggle persistence** — Already implemented. Toggle in header bar persists to localStorage (`fh_dark` key). Verified working. *(pre-existing)*

- [x] **6. Confirm dialog for destructive actions** — CalendarPage used `window.confirm()` for event deletion. Replaced with proper `ConfirmDialog` component matching all other pages. *(v2.40.0)*

- [x] **7. Email format validation** — LoginPage accepted any non-empty string as email. Added client-side regex validation before API call. *(v2.40.0)*

- [x] **8. Production console statements** — `console.warn` in service worker registration and `console.error` in ErrorBoundary were not gated behind `import.meta.env.DEV`. Fixed to prevent noisy production logs. *(v2.40.0)*

- [x] **9. Version fallback strings** — Five components had stale `'2.37.0'` fallback for `__APP_VERSION__`. Updated to `'2.40.0'` across LoginPage, Dashboard, SettingsPage, ForgotPasswordPage, ResetPasswordPage, and AppShell. *(v2.40.0)*

## Low Impact / Deferred

- [ ] **10. Bulk actions on work orders** — Work order list only supports individual operations. Bulk status change and bulk assignment would save time for facility managers with large queues. [DEFERRED — already implemented in v2.31.0 for basic bulk status/delete]

- [ ] **11. Export notifications history** — Notifications can be marked read but cannot be exported or filtered by date range for compliance audits. [DEFERRED]

- [ ] **12. Breadcrumb on all detail pages** — The Breadcrumb component exists but is not used on all detail/edit views. [DEFERRED]
