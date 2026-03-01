# CoachConnect v6.5.1 - Bug Fix Verification Checklist

## Pre-Deployment Testing

### 🔴 Critical Security Tests

#### 1. Exception Handling
- [ ] Test chatbot JWT exception handling with invalid/missing tokens
  - Endpoint: `POST /api/chatbot/session/start` (without auth)
  - Expected: No crashes, proper anonymous user handling
  
- [ ] Test search facets error logging
  - Endpoint: `GET /api/v1/search/filters`
  - Expected: Errors logged but endpoint doesn't crash
  
- [ ] Test WebSocket notifications (optional failure)
  - Send message via: `POST /api/v1/messages/send`
  - Expected: Message sent even if WebSocket fails, warning logged

#### 2. Admin Authorization
- [ ] Test admin endpoints without admin role
  - `GET /api/chatbot/admin/sessions` (as regular user)
  - `GET /api/chatbot/admin/stats` (as regular user)
  - `POST /api/v1/language/admin/set-translation` (as regular user)
  - `POST /api/v1/language/admin/bulk-load` (as regular user)
  - Expected: All return 403 Forbidden

- [ ] Test admin endpoints with admin role
  - Same endpoints as above (as admin user)
  - Expected: All return 200 OK with data

### 🟠 High Priority Tests

#### 3. Version Numbers
- [ ] Check backend version in Sentry
  - Start app, trigger error
  - Verify Sentry shows "coachconnect-backend@6.5.0"
  
- [ ] Check frontend version
  - Run `npm version`
  - Expected: 6.5.0

#### 4. User Feedback
- [ ] Test favorites toast notification
  - Navigate to listing detail page
  - Click heart icon to favorite/unfavorite
  - Expected: Toast notification appears (not console message)

### 🟡 Medium Priority Tests

#### 5. Code Quality
- [ ] Run Python linter
  ```bash
  cd backend
  flake8 app/__init__.py app/routes/chatbot_routes.py app/routes/message_routes.py app/routes/search_routes.py app/routes/language_routes.py
  ```
  - Expected: No import errors, no undefined names

- [ ] Check for remaining console.log in frontend
  ```bash
  cd frontend
  grep -r "console\.log" src/ | grep -v "console.error" | grep -v "console.warn"
  ```
  - Expected: Only intentional debug logs (if any)

## Automated Tests

### Backend Tests
```bash
cd backend
pytest tests/ -v
```
- [ ] All tests pass
- [ ] No new test failures
- [ ] Coverage maintained at 92%+

### Frontend Tests  
```bash
cd frontend
npm test -- --coverage --watchAll=false
```
- [ ] All tests pass
- [ ] No console errors in test output

## Code Review Checklist

### Files Modified (Review Changes)
- [ ] `backend/app/__init__.py` - Version fix, duplicate import removed
- [ ] `backend/app/routes/chatbot_routes.py` - Admin checks, exception handling
- [ ] `backend/app/routes/search_routes.py` - Exception handling
- [ ] `backend/app/routes/message_routes.py` - Exception handling (2 locations)
- [ ] `backend/app/routes/language_routes.py` - Admin checks (2 locations)
- [ ] `frontend/package.json` - Version fix
- [ ] `frontend/src/services/push/pushNotificationService.js` - Removed console.log
- [ ] `frontend/src/pages/ListingDetailPage.jsx` - Toast notification
- [ ] `frontend/src/components/PushPermission/PushNotificationPermission.jsx` - Removed console.log

## Deployment Checklist

### Pre-Deployment
- [ ] All tests passing
- [ ] Code reviewed and approved
- [ ] Changelog updated
- [ ] Version numbers verified
- [ ] Environment variables checked

### Deployment
- [ ] Backup current database
- [ ] Deploy backend to staging
- [ ] Deploy frontend to staging
- [ ] Run smoke tests on staging
- [ ] Monitor error logs for 1 hour
- [ ] Deploy to production (off-peak hours)

### Post-Deployment
- [ ] Health check endpoint responding: `/health`
- [ ] Verify version in Sentry dashboard
- [ ] Test one admin endpoint
- [ ] Test one public endpoint
- [ ] Monitor error rates for 24 hours
- [ ] Check WebSocket connection stability

## Rollback Plan

If issues are detected:
1. Stop deployment immediately
2. Revert to v6.5.0 codebase
3. Restart services
4. Investigate issue in development environment
5. Document findings in issue tracker

---

## Sign-Off

**Developer:** _________________ Date: _________

**QA Engineer:** _________________ Date: _________

**Tech Lead:** _________________ Date: _________

**Deployment:** _________________ Date: _________

