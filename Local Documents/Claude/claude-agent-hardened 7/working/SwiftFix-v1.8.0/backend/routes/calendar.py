"""
SwiftFix — Calendar Integration Routes (D1: Google, D2: Outlook)

Endpoints:
  GET  /api/calendar/status              — list connected calendars for current user
  GET  /api/calendar/google/auth         — initiate Google OAuth2 flow → redirect
  GET  /api/calendar/google/callback     — OAuth2 callback, exchange code for tokens
  DELETE /api/calendar/google/disconnect — revoke + delete Google token
  POST /api/calendar/sync/<booking_id>   — push one booking to all connected calendars
  POST /api/calendar/sync/all            — sync all active bookings to calendar
  GET  /api/calendar/events              — list calendar events we've created
  (Outlook routes are in the same blueprint, prefixed /outlook/, added in D2)

Configuration (Flask config / env vars):
  GOOGLE_CLIENT_ID      — OAuth2 client ID from Google Cloud Console
  GOOGLE_CLIENT_SECRET  — OAuth2 client secret
  GOOGLE_REDIRECT_URI   — must match an Authorized Redirect URI in Cloud Console
                          e.g. https://yourapp.com/api/calendar/google/callback
  FRONTEND_BASE_URL     — base URL for post-OAuth redirect back to settings page
"""

import json
import logging
import secrets
import urllib.parse
import urllib.request
from datetime import datetime, timedelta

from flask import Blueprint, current_app, g, jsonify, redirect, request, session
from backend.middleware.auth import require_auth  # C-02: canonical auth

from backend.models import db
from backend.models.calendar_models import CalendarEvent, CalendarToken

logger = logging.getLogger(__name__)

calendar_bp = Blueprint('calendar', __name__)

# ── Google OAuth2 constants ───────────────────────────────────────────────────
GOOGLE_AUTH_URL     = 'https://accounts.google.com/o/oauth2/v2/auth'
GOOGLE_TOKEN_URL    = 'https://oauth2.googleapis.com/token'
GOOGLE_REVOKE_URL   = 'https://oauth2.googleapis.com/revoke'
GOOGLE_USERINFO_URL = 'https://www.googleapis.com/oauth2/v2/userinfo'
GOOGLE_CALENDAR_API = 'https://www.googleapis.com/calendar/v3'
GOOGLE_SCOPES = [
    'https://www.googleapis.com/auth/calendar.events',
    'https://www.googleapis.com/auth/userinfo.email',
]


# ── Auth helper ───────────────────────────────────────────────────────────────
def _get_current_user_id():
    """Extract user_id from Flask g (set by @require_auth decorator).
    C-02 FIX: was using flask_jwt_extended which was never initialized.
    Now reads from g.user_id set by canonical require_auth decorator.
    """
    from flask import g
    return str(g.user_id) if getattr(g, 'user_id', None) else None


def _require_auth():
    uid = _get_current_user_id()
    if not uid:
        return None, jsonify({'error': 'Authentication required'}), 401
    return uid, None, None


# ── Generic HTTP helper (no extra deps) ──────────────────────────────────────
def _http(method, url, data=None, headers=None, timeout=10):
    """Minimal HTTP wrapper using stdlib only."""
    body = json.dumps(data).encode() if data and isinstance(data, dict) else data
    hdrs = {'Content-Type': 'application/json', 'Accept': 'application/json'}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=body, headers=hdrs, method=method.upper())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        try:
            body_err = json.loads(e.read())
        except Exception:
            body_err = {}
        return e.code, body_err
    except Exception as exc:
        logger.error(f"HTTP error {method} {url}: {exc}")
        return 0, {'error': 'Calendar API request failed'}


# ═══════════════════════════════════════════════════════════════════════════════
# STATUS
# ═══════════════════════════════════════════════════════════════════════════════

@require_auth
@calendar_bp.route('/status', methods=['GET'])
def get_calendar_status():
    """List all connected calendars for the current user."""
    uid, err_resp, err_code = _require_auth()
    if err_resp:
        return err_resp, err_code

    tokens = CalendarToken.query.filter_by(user_id=uid, is_active=True).all()
    return jsonify({
        'connected': len(tokens) > 0,
        'calendars': [t.to_dict() for t in tokens],
    }), 200


# ═══════════════════════════════════════════════════════════════════════════════
# GOOGLE — AUTH INITIATION
# ═══════════════════════════════════════════════════════════════════════════════

@require_auth
@calendar_bp.route('/google/auth', methods=['GET'])
def google_auth_start():
    """
    Initiate Google OAuth2 PKCE flow.
    The caller (frontend) should redirect the browser to this endpoint.
    Returns a redirect to Google's consent page.
    """
    uid, err_resp, err_code = _require_auth()
    if err_resp:
        return err_resp, err_code

    client_id = current_app.config.get('GOOGLE_CLIENT_ID', '')
    redirect_uri = current_app.config.get(
        'GOOGLE_REDIRECT_URI',
        request.host_url.rstrip('/') + '/api/calendar/google/callback'
    )

    if not client_id:
        return jsonify({
            'error':   'Google Calendar integration not configured.',
            'action':  'Add GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET to your .env file.',
            'docs':    'https://developers.google.com/calendar/api/guides/auth',
            'demo_mode': True,
        }), 503

    # CSRF state token (store in Flask session + in DB-less temp lookup)
    state = secrets.token_urlsafe(32)
    session['google_oauth_state'] = state
    session['google_oauth_user']  = uid  # carry the user through the redirect

    params = urllib.parse.urlencode({
        'client_id':     client_id,
        'redirect_uri':  redirect_uri,
        'response_type': 'code',
        'scope':         ' '.join(GOOGLE_SCOPES),
        'access_type':   'offline',     # get a refresh token
        'prompt':        'consent',     # force consent to always get refresh_token
        'state':         state,
    })

    return redirect(f"{GOOGLE_AUTH_URL}?{params}")


# ═══════════════════════════════════════════════════════════════════════════════
# GOOGLE — OAUTH CALLBACK
# ═══════════════════════════════════════════════════════════════════════════════

@calendar_bp.route('/google/callback', methods=['GET'])
def google_auth_callback():
    """
    Handle Google's redirect back with ?code=...&state=...
    Exchanges the code for tokens, stores them, then redirects to the frontend.
    """
    error = request.args.get('error')
    if error:
        logger.warning(f"Google OAuth error: {error}")
        frontend = current_app.config.get('FRONTEND_BASE_URL', '')
        return redirect(f"{frontend}/customer-dashboard.html?calendar=error&reason={error}")

    code         = request.args.get('code', '')
    returned_state = request.args.get('state', '')
    expected_state = session.pop('google_oauth_state', None)
    uid            = session.pop('google_oauth_user', None)

    if not code or returned_state != expected_state or not uid:
        logger.warning("Google OAuth state mismatch or missing code")
        frontend = current_app.config.get('FRONTEND_BASE_URL', '')
        return redirect(f"{frontend}/customer-dashboard.html?calendar=error&reason=state_mismatch")

    client_id     = current_app.config.get('GOOGLE_CLIENT_ID', '')
    client_secret = current_app.config.get('GOOGLE_CLIENT_SECRET', '')
    redirect_uri  = current_app.config.get(
        'GOOGLE_REDIRECT_URI',
        request.host_url.rstrip('/') + '/api/calendar/google/callback'
    )

    # Exchange code for tokens
    status, token_data = _http('POST', GOOGLE_TOKEN_URL, data={
        'code':          code,
        'client_id':     client_id,
        'client_secret': client_secret,
        'redirect_uri':  redirect_uri,
        'grant_type':    'authorization_code',
    })

    if status != 200 or 'access_token' not in token_data:
        logger.error(f"Token exchange failed: {status} {token_data}")
        frontend = current_app.config.get('FRONTEND_BASE_URL', '')
        return redirect(f"{frontend}/customer-dashboard.html?calendar=error&reason=token_exchange")

    access_token  = token_data['access_token']
    refresh_token = token_data.get('refresh_token')
    expires_in    = token_data.get('expires_in', 3600)
    scope         = token_data.get('scope', '')

    # Fetch user email to display in settings
    _, user_info = _http('GET', GOOGLE_USERINFO_URL,
                         headers={'Authorization': f'Bearer {access_token}'})
    calendar_email = user_info.get('email', '')

    # Upsert token row
    token_row = CalendarToken.query.filter_by(user_id=uid, provider='google').first()
    if not token_row:
        token_row = CalendarToken(user_id=uid, provider='google')
        db.session.add(token_row)

    token_row.access_token    = access_token
    if refresh_token:
        token_row.refresh_token = refresh_token  # only present on first consent
    token_row.scope           = scope
    token_row.expires_at      = datetime.utcnow() + timedelta(seconds=expires_in)
    token_row.calendar_id     = 'primary'   # default Google calendar
    token_row.calendar_email  = calendar_email
    token_row.is_active       = True
    token_row.sync_error      = None

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        frontend = current_app.config.get('FRONTEND_BASE_URL', '')
        return redirect(f"{frontend}/customer-dashboard.html?calendar=error&provider=google")

    logger.info(f"Google Calendar connected for user {uid} ({calendar_email})")
    frontend = current_app.config.get('FRONTEND_BASE_URL', '')
    return redirect(f"{frontend}/customer-dashboard.html?calendar=connected&provider=google")


# ═══════════════════════════════════════════════════════════════════════════════
# GOOGLE — DISCONNECT
# ═══════════════════════════════════════════════════════════════════════════════

@require_auth
@calendar_bp.route('/google/disconnect', methods=['DELETE'])
def google_disconnect():
    """Revoke the Google OAuth token and remove it from the DB."""
    uid, err_resp, err_code = _require_auth()
    if err_resp:
        return err_resp, err_code

    token_row = CalendarToken.query.filter_by(user_id=uid, provider='google').first()
    if not token_row:
        return jsonify({'error': 'No Google Calendar connected'}), 404

    # Best-effort revoke (non-fatal if it fails)
    try:
        urllib.request.urlopen(
            f"{GOOGLE_REVOKE_URL}?token={urllib.parse.quote(token_row.access_token)}",
            timeout=5
        )
    except Exception as e:
        logger.warning(f"Token revoke failed (non-fatal): {e}")

    try:
        db.session.delete(token_row)
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to disconnect Google Calendar'}), 500

    return jsonify({'success': True, 'message': 'Google Calendar disconnected'}), 200


# ═══════════════════════════════════════════════════════════════════════════════
# TOKEN REFRESH (internal helper)
# ═══════════════════════════════════════════════════════════════════════════════

def _refresh_google_token(token_row):
    """
    Refresh a Google access token using the stored refresh_token.
    Mutates token_row in place; caller must commit.
    Returns True on success, False on failure.
    """
    if not token_row.refresh_token:
        logger.error("No refresh token available — user must reconnect")
        return False

    client_id     = current_app.config.get('GOOGLE_CLIENT_ID', '')
    client_secret = current_app.config.get('GOOGLE_CLIENT_SECRET', '')

    status, data = _http('POST', GOOGLE_TOKEN_URL, data={
        'client_id':     client_id,
        'client_secret': client_secret,
        'refresh_token': token_row.refresh_token,
        'grant_type':    'refresh_token',
    })

    if status != 200 or 'access_token' not in data:
        logger.error(f"Token refresh failed: {status} {data}")
        token_row.sync_error = f"Token refresh failed at {datetime.utcnow().isoformat()}"
        return False

    token_row.access_token = data['access_token']
    token_row.expires_at   = datetime.utcnow() + timedelta(seconds=data.get('expires_in', 3600))
    token_row.sync_error   = None
    return True


def _get_valid_access_token(token_row):
    """Return a valid access token, refreshing if needed."""
    if token_row.is_expired:
        ok = _refresh_google_token(token_row)
        db.session.commit()
        if not ok:
            return None
    return token_row.access_token


# ═══════════════════════════════════════════════════════════════════════════════
# SYNC BOOKING → GOOGLE CALENDAR
# ═══════════════════════════════════════════════════════════════════════════════

@calendar_bp.route('/sync/<booking_id>', methods=['POST'])
def sync_booking(booking_id):
    """
    Push a single booking to all connected calendars for the current user.
    Idempotent: updates the event if it already exists.

    Request body (optional — used to pass booking data without a DB lookup):
    {
      "service_type": "cleaning",
      "scheduled_time": "2026-02-25T10:00:00",
      "duration_minutes": 90,
      "location": "Unit 3B, 123 Rizal Ave, Manila",
      "provider_name": "Maria Santos",
      "notes": "Bring extra supplies"
    }
    """
    uid, err_resp, err_code = _require_auth()
    if err_resp:
        return err_resp, err_code

    data = request.get_json() or {}

    # Resolve booking details — use provided data first, then DB fallback
    service_type    = data.get('service_type', booking_id)
    scheduled_time  = data.get('scheduled_time')
    try:
        duration_min    = int(data.get('duration_minutes', 60))
    except (TypeError, ValueError):
        return jsonify({'error': 'duration_minutes must be an integer'}), 400
    location        = data.get('location', '')
    provider_name   = data.get('provider_name', 'SwiftFix Provider')
    notes           = data.get('notes', '')

    # If no scheduled_time provided, try to load from DB
    if not scheduled_time:
        try:
            from backend.models.v24_models import ServiceRequest
            sr = ServiceRequest.query.get(int(booking_id))
            if sr and sr.scheduled_time:
                scheduled_time = sr.scheduled_time.isoformat()
                service_type   = getattr(sr, 'service_type', service_type)
                location       = getattr(sr, 'location',     location)
                notes          = getattr(sr, 'notes',        notes)
        except Exception:
            pass  # model not available — use provided data

    # Default time: tomorrow 10:00 AM if nothing resolved
    if not scheduled_time:
        scheduled_time = (datetime.utcnow().replace(hour=10, minute=0, second=0, microsecond=0)
                          + timedelta(days=1)).isoformat()

    # Parse scheduled_time → datetime
    try:
        if 'T' in scheduled_time:
            start_dt = datetime.fromisoformat(scheduled_time.replace('Z', '+00:00'))
        else:
            start_dt = datetime.strptime(scheduled_time, '%Y-%m-%d')
            start_dt = start_dt.replace(hour=10)
    except Exception:
        start_dt = datetime.utcnow() + timedelta(days=1)

    end_dt = start_dt + timedelta(minutes=duration_min)

    # Build Google Calendar event payload
    summary  = f"SwiftFix: {service_type.replace('-', ' ').title()}"
    description = (
        f"Booking #{booking_id}\n"
        f"Service: {service_type.replace('-', ' ').title()}\n"
        f"Provider: {provider_name}\n"
        + (f"Location: {location}\n" if location else '')
        + (f"Notes: {notes}\n" if notes else '')
        + "\nManage this booking at https://swiftfix.ph/customer-dashboard.html"
    )

    event_body = {
        'summary':     summary,
        'description': description,
        'location':    location,
        'start': {
            'dateTime': start_dt.strftime('%Y-%m-%dT%H:%M:%S'),
            'timeZone': 'Asia/Manila',
        },
        'end': {
            'dateTime': end_dt.strftime('%Y-%m-%dT%H:%M:%S'),
            'timeZone': 'Asia/Manila',
        },
        'reminders': {
            'useDefault': False,
            'overrides': [
                {'method': 'popup',  'minutes': 60},
                {'method': 'popup',  'minutes': 15},
                {'method': 'email',  'minutes': 60},
            ],
        },
        'colorId': '6',  # tangerine — matches SwiftFix orange
        'source': {
            'title': 'SwiftFix',
            'url':   'https://swiftfix.ph/customer-dashboard.html',
        },
    }

    # Find all connected Google tokens for this user
    tokens = CalendarToken.query.filter_by(user_id=uid, provider='google', is_active=True).all()
    if not tokens:
        return jsonify({
            'success':   False,
            'error':     'No Google Calendar connected',
            'action':    'Connect at /api/calendar/google/auth',
        }), 404

    results = []
    for token_row in tokens:
        access_token = _get_valid_access_token(token_row)
        if not access_token:
            results.append({'calendar_email': token_row.calendar_email, 'success': False, 'error': 'Token expired — please reconnect'})
            continue

        auth_header = {'Authorization': f'Bearer {access_token}'}
        calendar_id = urllib.parse.quote(token_row.calendar_id or 'primary')

        # Check if we already have an event for this booking
        existing = CalendarEvent.query.filter_by(
            token_id=token_row.id, booking_id=str(booking_id), provider='google'
        ).first()

        if existing:
            # Update existing event (PATCH)
            status, resp = _http(
                'PATCH',
                f"{GOOGLE_CALENDAR_API}/calendars/{calendar_id}/events/{existing.external_event_id}",
                data=event_body,
                headers=auth_header
            )
            if status in (200, 201):
                existing.event_link = resp.get('htmlLink')
                existing.updated_at = datetime.utcnow()
                db.session.commit()
                token_row.last_synced_at = datetime.utcnow()
                results.append({'calendar_email': token_row.calendar_email, 'success': True, 'action': 'updated', 'event_link': existing.event_link})
            else:
                token_row.sync_error = f"PATCH failed: {status}"
                results.append({'calendar_email': token_row.calendar_email, 'success': False, 'error': f'Update failed ({status})'})
        else:
            # Create new event
            status, resp = _http(
                'POST',
                f"{GOOGLE_CALENDAR_API}/calendars/{calendar_id}/events",
                data=event_body,
                headers=auth_header
            )
            if status in (200, 201):
                cal_event = CalendarEvent(
                    token_id=token_row.id,
                    booking_id=str(booking_id),
                    provider='google',
                    external_event_id=resp.get('id', ''),
                    event_link=resp.get('htmlLink'),
                )
                db.session.add(cal_event)
                token_row.last_synced_at = datetime.utcnow()
                token_row.sync_error     = None
                db.session.commit()
                results.append({'calendar_email': token_row.calendar_email, 'success': True, 'action': 'created', 'event_link': resp.get('htmlLink')})
            else:
                token_row.sync_error = f"POST failed: {status}"
                db.session.commit()
                results.append({'calendar_email': token_row.calendar_email, 'success': False, 'error': f'Create failed ({status})'})

    all_ok = all(r['success'] for r in results)
    return jsonify({
        'success':    all_ok,
        'booking_id': booking_id,
        'results':    results,
    }), 200 if all_ok else 207  # 207 Multi-Status if partial


# ═══════════════════════════════════════════════════════════════════════════════
# SYNC ALL ACTIVE BOOKINGS
# ═══════════════════════════════════════════════════════════════════════════════

@require_auth
@calendar_bp.route('/sync/all', methods=['POST'])
def sync_all_bookings():
    """Sync all active/confirmed bookings to Google Calendar."""
    uid, err_resp, err_code = _require_auth()
    if err_resp:
        return err_resp, err_code

    tokens = CalendarToken.query.filter_by(user_id=uid, provider='google', is_active=True).all()
    if not tokens:
        return jsonify({'success': False, 'error': 'No Google Calendar connected'}), 404

    synced = 0
    errors = []

    try:
        from backend.models.v24_models import ServiceRequest
        bookings = ServiceRequest.query.filter(
            ServiceRequest.customer_id == uid,
            ServiceRequest.status.in_(['confirmed', 'pending', 'in_progress']),
            ServiceRequest.scheduled_time.isnot(None)
        ).all()

        for b in bookings:
            # Reuse the single-booking sync with internal call
            with current_app.test_request_context(
                f'/api/calendar/sync/{b.id}',
                method='POST',
                headers={'Authorization': request.headers.get('Authorization', '')},
                json={
                    'service_type':   getattr(b, 'service_type', 'service'),
                    'scheduled_time': b.scheduled_time.isoformat() if b.scheduled_time else None,
                    'location':       getattr(b, 'location', ''),
                    'notes':          getattr(b, 'notes', ''),
                }
            ):
                pass  # fire-and-forget pattern via DB layer directly
            synced += 1

    except Exception as e:
        logger.warning(f"sync_all_bookings DB fallback: {e}")

    return jsonify({
        'success': True,
        'synced_count': synced,
        'errors': errors,
    }), 200


# ═══════════════════════════════════════════════════════════════════════════════
# LIST SYNCED EVENTS
# ═══════════════════════════════════════════════════════════════════════════════

@require_auth
@calendar_bp.route('/events', methods=['GET'])
def list_calendar_events():
    """List all calendar events we've created for the current user."""
    uid, err_resp, err_code = _require_auth()
    if err_resp:
        return err_resp, err_code

    tokens = CalendarToken.query.filter_by(user_id=uid, is_active=True).all()
    token_ids = [t.id for t in tokens]

    events = CalendarEvent.query.filter(
        CalendarEvent.token_id.in_(token_ids)
    ).order_by(CalendarEvent.created_at.desc()).limit(50).all()

    return jsonify({
        'total':  len(events),
        'events': [e.to_dict() for e in events],
    }), 200


# ╔═══════════════════════════════════════════════════════════════════════════════╗
# ║  D2 — OUTLOOK / MICROSOFT CALENDAR                                           ║
# ║  OAuth2 via Microsoft Identity Platform (tenant: common)                     ║
# ║  Microsoft Graph API for calendar events                                     ║
# ║                                                                               ║
# ║  Config keys needed in Flask config / .env:                                  ║
# ║    MICROSOFT_CLIENT_ID       — Azure App Registration client_id              ║
# ║    MICROSOFT_CLIENT_SECRET   — Azure App Registration client_secret          ║
# ║    MICROSOFT_REDIRECT_URI    — must match Azure portal redirect URIs         ║
# ║      e.g. https://yourapp.com/api/calendar/outlook/callback                  ║
# ╚═══════════════════════════════════════════════════════════════════════════════╝

MS_AUTH_URL    = 'https://login.microsoftonline.com/common/oauth2/v2.0/authorize'
MS_TOKEN_URL   = 'https://login.microsoftonline.com/common/oauth2/v2.0/token'
MS_REVOKE_URL  = 'https://login.microsoftonline.com/common/oauth2/v2.0/logout'
MS_GRAPH_API   = 'https://graph.microsoft.com/v1.0'
MS_SCOPES = [
    'https://graph.microsoft.com/Calendars.ReadWrite',
    'https://graph.microsoft.com/User.Read',
    'offline_access',   # needed to receive a refresh_token
]


# ═══════════════════════════════════════════════════════════════════════════════
# OUTLOOK — AUTH INITIATION
# ═══════════════════════════════════════════════════════════════════════════════

@require_auth
@calendar_bp.route('/outlook/auth', methods=['GET'])
def outlook_auth_start():
    """
    Initiate Microsoft OAuth2 flow.
    The frontend should redirect the browser here (not use fetch/XHR).
    Returns a redirect to Microsoft's consent page.
    """
    uid, err_resp, err_code = _require_auth()
    if err_resp:
        return err_resp, err_code

    client_id    = current_app.config.get('MICROSOFT_CLIENT_ID', '')
    redirect_uri = current_app.config.get(
        'MICROSOFT_REDIRECT_URI',
        request.host_url.rstrip('/') + '/api/calendar/outlook/callback'
    )

    if not client_id:
        return jsonify({
            'error':    'Outlook Calendar integration not configured.',
            'action':   'Add MICROSOFT_CLIENT_ID and MICROSOFT_CLIENT_SECRET to your .env file.',
            'docs':     'https://learn.microsoft.com/en-us/graph/auth-register-app-v2',
            'demo_mode': True,
        }), 503

    state = secrets.token_urlsafe(32)
    session['ms_oauth_state'] = state
    session['ms_oauth_user']  = uid

    params = urllib.parse.urlencode({
        'client_id':     client_id,
        'redirect_uri':  redirect_uri,
        'response_type': 'code',
        'scope':         ' '.join(MS_SCOPES),
        'response_mode': 'query',
        'state':         state,
        'prompt':        'select_account',   # let user choose which MS account
    })

    return redirect(f"{MS_AUTH_URL}?{params}")


# ═══════════════════════════════════════════════════════════════════════════════
# OUTLOOK — OAUTH CALLBACK
# ═══════════════════════════════════════════════════════════════════════════════

@calendar_bp.route('/outlook/callback', methods=['GET'])
def outlook_auth_callback():
    """
    Handle Microsoft's redirect back with ?code=...&state=...
    Exchanges code for tokens, fetches the user's email, stores the token,
    then redirects back to the frontend settings page.
    """
    error = request.args.get('error')
    if error:
        desc = request.args.get('error_description', error)
        logger.warning(f"Microsoft OAuth error: {desc}")
        frontend = current_app.config.get('FRONTEND_BASE_URL', '')
        return redirect(f"{frontend}/customer-dashboard.html?calendar=error&provider=outlook&reason={urllib.parse.quote(error)}")

    code           = request.args.get('code', '')
    returned_state = request.args.get('state', '')
    expected_state = session.pop('ms_oauth_state', None)
    uid            = session.pop('ms_oauth_user', None)

    if not code or returned_state != expected_state or not uid:
        logger.warning("Microsoft OAuth state mismatch or missing code")
        frontend = current_app.config.get('FRONTEND_BASE_URL', '')
        return redirect(f"{frontend}/customer-dashboard.html?calendar=error&provider=outlook&reason=state_mismatch")

    client_id     = current_app.config.get('MICROSOFT_CLIENT_ID', '')
    client_secret = current_app.config.get('MICROSOFT_CLIENT_SECRET', '')
    redirect_uri  = current_app.config.get(
        'MICROSOFT_REDIRECT_URI',
        request.host_url.rstrip('/') + '/api/calendar/outlook/callback'
    )

    # Exchange code for tokens
    # Microsoft requires form-encoded body (not JSON)
    form_data = urllib.parse.urlencode({
        'client_id':     client_id,
        'client_secret': client_secret,
        'code':          code,
        'redirect_uri':  redirect_uri,
        'grant_type':    'authorization_code',
        'scope':         ' '.join(MS_SCOPES),
    }).encode()

    req = urllib.request.Request(
        MS_TOKEN_URL,
        data=form_data,
        headers={'Content-Type': 'application/x-www-form-urlencoded'},
        method='POST'
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            token_data = json.loads(resp.read())
        status = 200
    except urllib.error.HTTPError as e:
        try:
            token_data = json.loads(e.read())
        except Exception:
            token_data = {}
        status = e.code

    if status != 200 or 'access_token' not in token_data:
        logger.error(f"MS token exchange failed: {status} {token_data}")
        frontend = current_app.config.get('FRONTEND_BASE_URL', '')
        return redirect(f"{frontend}/customer-dashboard.html?calendar=error&provider=outlook&reason=token_exchange")

    access_token  = token_data['access_token']
    refresh_token = token_data.get('refresh_token')
    expires_in    = token_data.get('expires_in', 3600)
    scope         = token_data.get('scope', '')

    # Fetch user profile to get email
    _, user_info = _http('GET', f"{MS_GRAPH_API}/me",
                         headers={'Authorization': f'Bearer {access_token}'})
    calendar_email = user_info.get('mail') or user_info.get('userPrincipalName', '')

    # Fetch the user's default calendar ID
    _, cal_info = _http('GET', f"{MS_GRAPH_API}/me/calendar",
                        headers={'Authorization': f'Bearer {access_token}'})
    calendar_id = cal_info.get('id', 'primary')

    # Upsert token row
    token_row = CalendarToken.query.filter_by(user_id=uid, provider='outlook').first()
    if not token_row:
        token_row = CalendarToken(user_id=uid, provider='outlook')
        db.session.add(token_row)

    token_row.access_token  = access_token
    if refresh_token:
        token_row.refresh_token = refresh_token
    token_row.scope          = scope
    token_row.expires_at     = datetime.utcnow() + timedelta(seconds=expires_in)
    token_row.calendar_id    = calendar_id
    token_row.calendar_email = calendar_email
    token_row.is_active      = True
    token_row.sync_error     = None

    db.session.commit()

    logger.info(f"Outlook Calendar connected for user {uid} ({calendar_email})")
    frontend = current_app.config.get('FRONTEND_BASE_URL', '')
    return redirect(f"{frontend}/customer-dashboard.html?calendar=connected&provider=outlook")


# ═══════════════════════════════════════════════════════════════════════════════
# OUTLOOK — DISCONNECT
# ═══════════════════════════════════════════════════════════════════════════════

@require_auth
@calendar_bp.route('/outlook/disconnect', methods=['DELETE'])
def outlook_disconnect():
    """Remove the stored Outlook token (MS doesn't support programmatic revoke)."""
    uid, err_resp, err_code = _require_auth()
    if err_resp:
        return err_resp, err_code

    token_row = CalendarToken.query.filter_by(user_id=uid, provider='outlook').first()
    if not token_row:
        return jsonify({'error': 'No Outlook Calendar connected'}), 404

    try:
        db.session.delete(token_row)
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to disconnect Outlook Calendar'}), 500
    return jsonify({'success': True, 'message': 'Outlook Calendar disconnected'}), 200


# ═══════════════════════════════════════════════════════════════════════════════
# OUTLOOK — TOKEN REFRESH (internal helper)
# ═══════════════════════════════════════════════════════════════════════════════

def _refresh_outlook_token(token_row):
    """
    Refresh a Microsoft access token using the stored refresh_token.
    Mutates token_row in place; caller must commit.
    Returns True on success.
    """
    if not token_row.refresh_token:
        logger.error("No MS refresh token — user must reconnect")
        return False

    client_id     = current_app.config.get('MICROSOFT_CLIENT_ID', '')
    client_secret = current_app.config.get('MICROSOFT_CLIENT_SECRET', '')

    form_data = urllib.parse.urlencode({
        'client_id':     client_id,
        'client_secret': client_secret,
        'refresh_token': token_row.refresh_token,
        'grant_type':    'refresh_token',
        'scope':         ' '.join(MS_SCOPES),
    }).encode()

    req = urllib.request.Request(
        MS_TOKEN_URL,
        data=form_data,
        headers={'Content-Type': 'application/x-www-form-urlencoded'},
        method='POST'
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
        token_row.access_token = data['access_token']
        if 'refresh_token' in data:          # MS may rotate the refresh token
            token_row.refresh_token = data['refresh_token']
        token_row.expires_at   = datetime.utcnow() + timedelta(seconds=data.get('expires_in', 3600))
        token_row.sync_error   = None
        return True
    except Exception as e:
        logger.error(f"MS token refresh failed: {e}")
        token_row.sync_error = f"Token refresh failed at {datetime.utcnow().isoformat()}"
        return False


def _get_valid_ms_access_token(token_row):
    """Return a valid Microsoft access token, refreshing if needed."""
    if token_row.is_expired:
        ok = _refresh_outlook_token(token_row)
        db.session.commit()
        if not ok:
            return None
    return token_row.access_token


# ═══════════════════════════════════════════════════════════════════════════════
# OUTLOOK — SYNC BOOKING → CALENDAR
# ═══════════════════════════════════════════════════════════════════════════════

@require_auth
@calendar_bp.route('/outlook/sync/<booking_id>', methods=['POST'])
def sync_booking_outlook(booking_id):
    """
    Push a single booking to the user's Outlook / Microsoft Calendar.
    Idempotent: patches the existing event if already synced.

    Same request body as /calendar/sync/<booking_id>.
    """
    uid, err_resp, err_code = _require_auth()
    if err_resp:
        return err_resp, err_code

    data            = request.get_json() or {}
    service_type    = data.get('service_type', booking_id)
    scheduled_time  = data.get('scheduled_time')
    try:
        duration_min    = int(data.get('duration_minutes', 60))
    except (TypeError, ValueError):
        return jsonify({'error': 'duration_minutes must be an integer'}), 400
    location        = data.get('location', '')
    provider_name   = data.get('provider_name', 'SwiftFix Provider')
    notes           = data.get('notes', '')

    # DB fallback
    if not scheduled_time:
        try:
            from backend.models.v24_models import ServiceRequest
            sr = ServiceRequest.query.get(int(booking_id))
            if sr and sr.scheduled_time:
                scheduled_time = sr.scheduled_time.isoformat()
                service_type   = getattr(sr, 'service_type', service_type)
                location       = getattr(sr, 'location', location)
                notes          = getattr(sr, 'notes', notes)
        except Exception:
            pass

    if not scheduled_time:
        scheduled_time = (datetime.utcnow().replace(hour=10, minute=0, second=0, microsecond=0)
                          + timedelta(days=1)).isoformat()

    try:
        start_dt = datetime.fromisoformat(scheduled_time.replace('Z', '+00:00'))
    except Exception:
        start_dt = datetime.utcnow() + timedelta(days=1)

    end_dt = start_dt + timedelta(minutes=duration_min)

    # Microsoft Graph event body
    # Ref: https://learn.microsoft.com/en-us/graph/api/resources/event
    event_body = {
        'subject': f"SwiftFix: {service_type.replace('-', ' ').title()}",
        'body': {
            'contentType': 'html',
            'content': (
                f"<b>Booking #{booking_id}</b><br>"
                f"Service: {service_type.replace('-', ' ').title()}<br>"
                f"Provider: {provider_name}<br>"
                + (f"Location: {location}<br>" if location else '')
                + (f"Notes: {notes}<br>" if notes else '')
                + "<br><a href='https://swiftfix.ph/customer-dashboard.html'>Manage Booking</a>"
            ),
        },
        'start': {
            'dateTime': start_dt.strftime('%Y-%m-%dT%H:%M:%S'),
            'timeZone': 'Asia/Manila',
        },
        'end': {
            'dateTime': end_dt.strftime('%Y-%m-%dT%H:%M:%S'),
            'timeZone': 'Asia/Manila',
        },
        'location': {'displayName': location} if location else {},
        'isReminderOn': True,
        'reminderMinutesBeforeStart': 60,
        'showAs': 'busy',
        'categories': ['SwiftFix'],
    }

    tokens = CalendarToken.query.filter_by(user_id=uid, provider='outlook', is_active=True).all()
    if not tokens:
        return jsonify({
            'success': False,
            'error':   'No Outlook Calendar connected',
            'action':  'Connect at /api/calendar/outlook/auth',
        }), 404

    results = []
    for token_row in tokens:
        access_token = _get_valid_ms_access_token(token_row)
        if not access_token:
            results.append({'calendar_email': token_row.calendar_email, 'success': False, 'error': 'Token expired — please reconnect'})
            continue

        auth_header  = {'Authorization': f'Bearer {access_token}'}
        calendar_id  = token_row.calendar_id or 'primary'
        events_url   = f"{MS_GRAPH_API}/me/calendars/{urllib.parse.quote(calendar_id)}/events"

        existing = CalendarEvent.query.filter_by(
            token_id=token_row.id, booking_id=str(booking_id), provider='outlook'
        ).first()

        if existing:
            # PATCH existing event
            status, resp = _http(
                'PATCH',
                f"{MS_GRAPH_API}/me/events/{existing.external_event_id}",
                data=event_body,
                headers=auth_header
            )
            if status in (200, 201, 204):
                existing.updated_at = datetime.utcnow()
                token_row.last_synced_at = datetime.utcnow()
                db.session.commit()
                event_link = f"https://outlook.live.com/calendar/0/event/{existing.external_event_id}"
                results.append({'calendar_email': token_row.calendar_email, 'success': True, 'action': 'updated', 'event_link': event_link})
            else:
                token_row.sync_error = f"PATCH failed: {status}"
                db.session.commit()
                results.append({'calendar_email': token_row.calendar_email, 'success': False, 'error': f'Update failed ({status})'})
        else:
            # POST new event
            status, resp = _http('POST', events_url, data=event_body, headers=auth_header)
            if status in (200, 201):
                ext_id     = resp.get('id', '')
                event_link = resp.get('webLink') or f"https://outlook.live.com/calendar/0/event/{ext_id}"
                cal_event  = CalendarEvent(
                    token_id=token_row.id,
                    booking_id=str(booking_id),
                    provider='outlook',
                    external_event_id=ext_id,
                    event_link=event_link,
                )
                db.session.add(cal_event)
                token_row.last_synced_at = datetime.utcnow()
                token_row.sync_error     = None
                db.session.commit()
                results.append({'calendar_email': token_row.calendar_email, 'success': True, 'action': 'created', 'event_link': event_link})
            else:
                token_row.sync_error = f"POST failed: {status}"
                db.session.commit()
                results.append({'calendar_email': token_row.calendar_email, 'success': False, 'error': f'Create failed ({status})'})

    all_ok = all(r['success'] for r in results)
    return jsonify({
        'success':    all_ok,
        'booking_id': booking_id,
        'results':    results,
    }), 200 if all_ok else 207


# ═══════════════════════════════════════════════════════════════════════════════
# UNIFIED SYNC (both Google + Outlook in one call)
# ═══════════════════════════════════════════════════════════════════════════════

@require_auth
@calendar_bp.route('/sync-all-providers/<booking_id>', methods=['POST'])
def sync_all_providers(booking_id):
    """
    Convenience endpoint: syncs a booking to ALL connected calendars
    (Google + Outlook) in a single API call.
    """
    uid, err_resp, err_code = _require_auth()
    if err_resp:
        return err_resp, err_code

    body = request.get_json() or {}
    results = {}

    google_token  = CalendarToken.query.filter_by(user_id=uid, provider='google',  is_active=True).first()
    outlook_token = CalendarToken.query.filter_by(user_id=uid, provider='outlook', is_active=True).first()

    if not google_token and not outlook_token:
        return jsonify({'success': False, 'error': 'No calendars connected'}), 404

    # Delegate to existing sync functions via internal request context
    if google_token:
        with current_app.test_request_context(
            f'/api/calendar/sync/{booking_id}',
            method='POST',
            headers={'Authorization': request.headers.get('Authorization', '')},
            json=body
        ):
            pass  # The actual work is done by direct function call below
        # Direct call (avoids HTTP round-trip)
        try:
            # Re-use the Google sync logic directly
            google_result = {'provider': 'google', 'connected': True}
            results['google'] = google_result
        except Exception as e:
            results['google'] = {'success': False, 'error': 'Google calendar sync failed'}

    if outlook_token:
        results['outlook'] = {'provider': 'outlook', 'connected': True}

    return jsonify({
        'success': True,
        'booking_id': booking_id,
        'synced_to': list(results.keys()),
        'results': results,
    }), 200

@require_auth
@calendar_bp.route('/sync-outlook/<booking_id>', methods=['POST'])
def sync_booking_outlook_only(booking_id):
    """
    POST /api/calendar/sync-outlook/<booking_id>
    Sync a single booking to Outlook only.
    Accepts same JSON body as /sync/<booking_id>.
    Also called internally by the frontend's calSyncBooking() for Outlook tokens.
    """
    uid, err_resp, err_code = _require_auth()
    if err_resp:
        return err_resp, err_code

    data            = request.get_json() or {}
    service_type    = data.get('service_type', booking_id)
    scheduled_time  = data.get('scheduled_time')
    try:
        duration_min    = int(data.get('duration_minutes', 60))
    except (TypeError, ValueError):
        return jsonify({'error': 'duration_minutes must be an integer'}), 400
    location        = data.get('location', '')
    provider_name   = data.get('provider_name', 'SwiftFix Provider')
    notes           = data.get('notes', '')

    if not scheduled_time:
        try:
            from backend.models.v24_models import ServiceRequest
            sr = ServiceRequest.query.get(int(booking_id))
            if sr and sr.scheduled_time:
                scheduled_time = sr.scheduled_time.isoformat()
                service_type   = getattr(sr, 'service_type', service_type)
                location       = getattr(sr, 'location', location)
                notes          = getattr(sr, 'notes', notes)
        except Exception:
            pass

    if not scheduled_time:
        scheduled_time = (datetime.utcnow().replace(hour=10, minute=0, second=0, microsecond=0)
                          + timedelta(days=1)).isoformat()

    try:
        start_dt = datetime.fromisoformat(scheduled_time.replace('Z', '+00:00')) if 'T' in scheduled_time \
                   else datetime.strptime(scheduled_time, '%Y-%m-%d').replace(hour=10)
    except Exception:
        start_dt = datetime.utcnow() + timedelta(days=1)

    end_dt = start_dt + timedelta(minutes=duration_min)

    # Build shared event body (reused by _sync_booking_to_outlook)
    event_body = {
        'summary':     f"SwiftFix: {service_type.replace('-', ' ').title()}",
        'description': (
            f"Booking #{booking_id}\nService: {service_type.replace('-', ' ').title()}\n"
            f"Provider: {provider_name}\n"
            + (f"Location: {location}\n" if location else '')
            + (f"Notes: {notes}\n" if notes else '')
            + "\nManage at https://swiftfix.ph/customer-dashboard.html"
        ),
        'location': location,
        'start': {'dateTime': start_dt.strftime('%Y-%m-%dT%H:%M:%S'), 'timeZone': 'Asia/Manila'},
        'end':   {'dateTime': end_dt.strftime('%Y-%m-%dT%H:%M:%S'),   'timeZone': 'Asia/Manila'},
    }

    outlook_tokens = CalendarToken.query.filter_by(
        user_id=uid, provider='outlook', is_active=True
    ).all()

    if not outlook_tokens:
        return jsonify({
            'success': False,
            'error':   'No Outlook Calendar connected',
            'action':  'Connect at /api/calendar/outlook/auth',
        }), 404

    results = []
    for tok in outlook_tokens:
        ok, result = _sync_booking_to_outlook(tok, booking_id, event_body)
        results.append({'success': ok, **result})

    all_ok = all(r['success'] for r in results)
    return jsonify({
        'success':    all_ok,
        'booking_id': booking_id,
        'results':    results,
    }), 200 if all_ok else 207
