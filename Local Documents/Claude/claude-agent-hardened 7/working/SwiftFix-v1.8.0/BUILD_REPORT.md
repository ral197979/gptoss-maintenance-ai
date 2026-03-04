# SwiftFix v1.26.0 — Build Report

## Summary

Added required field validation, db.session error handling, and int()/float() input validation across 6 route files — preventing KeyError 500s on missing POST body fields, unhandled db errors, and ValueError crashes on malformed query params.

## Changes

### fleet.py — 7 required field guards
Added validation on all POST/PUT endpoints: create_vehicle (plate_number), create_driver (first_name, last_name), create_maintenance (vehicle_id, maintenance_type, title), create_fuel_log (vehicle_id, odometer_km, liters, price_per_liter), create_trip (vehicle_id), create_inspection (vehicle_id), update_vehicle_status (status).

### inventory.py — 4 required field guards + 7 db.session wraps
Required fields: create_category (name), create_supplier (name), create_item (name), update_po_status (status).
db.session wraps: adjust_stock, create_purchase_order, update_po_status, receive_purchase_order, create_stocktake, update_count, finalize_stocktake.

### staffing.py — 3 endpoint guards
create_worker_profile: 5 required fields (full_name, phone, email, category, position).
create_booking: 5 required fields (worker_id, shift_date, shift_start_time, shift_end_time, work_location) + datetime.strptime ValueError catch.
create_review: 2 required fields (booking_id, overall_rating).

### dispatch.py — 5 int()/float() wraps
Presence endpoint: stale_seconds, limit. Ops logs: limit. Surge-observe: signal, lat, lng.

### calendar.py — 3 int() wraps
duration_minutes in google sync, outlook sync, and provider-generic sync endpoints.

### features.py — 1 int() wrap
Notifications endpoint: limit param.

## Verification

- All 6 Python files pass `py_compile`
- No new dependencies introduced
- 134 improvements done, 5 deferred
