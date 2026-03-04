# IMPROVEMENTS.md — FacilityHub Pro v2.39.0

Ranked by impact. Checked items are implemented.

---

## High Impact

- [x] **1. Keyboard shortcut help overlay** — Users have no way to discover the Ctrl+K global search shortcut or other keyboard shortcuts. Add a `?` shortcut that shows available shortcuts in a dialog.

- [x] **2. Session activity indicator** — The 30-minute session timeout is documented but invisible to users. Add a subtle session countdown or "last active" indicator so users aren't surprised by expiry.

- [x] **3. Table row count summary** — Already implemented via shared Pagination component across 12 pages. Verified "Showing X-Y of Z" display is present and functional.

## Medium Impact

- [ ] **4. Bulk actions on work orders** — Work order list only supports individual operations. Bulk status change and bulk assignment would save time for facility managers with large queues. [DEFERRED]

- [x] **5. Dark mode toggle persistence** — Already implemented. Toggle in header bar persists to localStorage (`fh_dark` key). Verified working.

- [ ] **6. Export notifications history** — Notifications can be marked read but cannot be exported or filtered by date range for compliance audits. [DEFERRED]

## Low Impact

- [ ] **7. Confirm dialog for destructive actions** — Delete buttons on assets, vendors, and work orders could benefit from a confirm step before deletion. [DEFERRED]

- [ ] **8. Breadcrumb on all detail pages** — The Breadcrumb component exists but is not used on all detail/edit views. [DEFERRED]
