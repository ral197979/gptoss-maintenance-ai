# SwiftFix v1.14.0 — Build Report

## Summary

Reviews auth crash fix (9 broken functions); XSS fix in premium page; OAuth unlink auth hardening.

## Changes

### S-18 — Fix reviews.py Broken Auth Pattern (CRITICAL)

**Problem:** All 9 route functions in `reviews.py` accepted `current_user` as a positional parameter, but `@require_auth` only populates `g.user_id` and never passes a User object. Every call to submit a review, view reviews, upload photos, etc. would crash with TypeError. Same bug pattern as `notifications_enhanced.py` (fixed in v1.11.0) and `features.py` (fixed in v1.12.0).

**Affected functions:** `submit_review`, `mark_helpful`, `update_review`, `get_my_reviews`, `get_pending_reviews`, `upload_review_photos`, `delete_review_photo`, `update_photo_caption`, `reorder_review_photos`.

**Fix:** Removed `current_user` parameter from all 9 function signatures. Replaced all `current_user.id` references with `_current_user_for_route().id` (helper already defined at line 21).

### S-19 — Fix swiftfix-premium.js XSS

**Problem:** Service grid, bookings list, and messages list used innerHTML with unescaped template literals. Service names (`s.name`), provider names (`b.provider`), message previews (`m.preview`), and other API-sourced fields were interpolated directly.

**Fix:** Added `h()` HTML escape function and wrapped all interpolated values in `h()`. Also fixed onclick handlers that interpolated unescaped strings.

### S-20 — Fix oauth.py /unlink Manual Auth

**Problem:** `POST /auth/social/unlink` manually extracted the Bearer JWT token and called `decode_token()` instead of using the canonical `@require_auth` decorator. This bypassed middleware's rate limiting, standardized error logging, and token validation improvements.

**Fix:** Added `@require_auth` decorator and replaced manual token extraction with `User.query.get(g.user_id)`. Removed 15 lines of hand-rolled auth code.

## Files Modified

- `backend/routes/reviews.py` — fixed 9 broken function signatures, replaced 12 `current_user.id` references
- `frontend/js/swiftfix-premium.js` — added `h()` escape function, wrapped all innerHTML interpolations
- `backend/routes/oauth.py` — replaced manual JWT parsing with `@require_auth` + `g.user_id`

## Verification

- All modified Python files pass `py_compile`
- No new dependencies introduced
- 59 improvements done, 5 deferred
