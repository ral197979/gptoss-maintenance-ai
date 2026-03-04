"""
SwiftFix — Web Push Notification Routes  (G2)

Implements the full Web Push API / VAPID flow:
  GET  /api/push/vapid-public-key   — returns the VAPID public key for browser subscribe()
  POST /api/push/subscribe          — saves a PushSubscription to the DB
  DELETE /api/push/unsubscribe      — removes a subscription
  POST /api/push/send               — internal: send a push to a specific user (admin/service)
  POST /api/push/broadcast          — send to all subscribers with a given role/tag
  POST /api/push/test               — send a test push to the calling user's subscription

Notification types (sent with type field for SW routing):
  new_job       — provider: a new service request matching their skills
  job_accepted  — customer: their booking was accepted by a provider
  job_started   — customer: provider is on the way
  job_completed — customer: job done, rate your provider
  payment_done  — customer: payment confirmed
  chat_message  — both: new in-app chat message

VAPID keys (generate once):
  pip install py-vapid
  vapid --gen
  Set VAPID_PRIVATE_KEY and VAPID_PUBLIC_KEY in .env

Dependencies:
  pywebpush (pip install pywebpush) — handles VAPID signing + HTTP/2 delivery
  Falls back to stub responses if pywebpush or VAPID keys are not configured.
"""

import json
import logging
import os
from datetime import datetime

from flask import Blueprint, current_app, jsonify, request
from backend.middleware.auth import require_auth  # C-02: canonical auth

from backend.models import db
from backend.models import BaseModel, TimestampMixin

logger = logging.getLogger(__name__)

push_bp = Blueprint('push', __name__)


# ── PushSubscription model ────────────────────────────────────────────────────

class PushSubscription(db.Model, TimestampMixin):
    """Stores browser PushSubscription objects per user."""
    __tablename__ = 'push_subscriptions'

    id            = db.Column(db.Integer, primary_key=True)
    user_id       = db.Column(db.String(64), nullable=False, index=True)
    user_role     = db.Column(db.String(20), nullable=False, default='customer')
    # browser / device fingerprint so we can deduplicate
    endpoint      = db.Column(db.Text, nullable=False, unique=True)
    p256dh        = db.Column(db.Text, nullable=False)   # public key
    auth          = db.Column(db.Text, nullable=False)   # auth secret
    user_agent    = db.Column(db.String(300), nullable=True)
    # tag the subscription so we can target "all providers" or "all customers"
    tags          = db.Column(db.String(200), nullable=True)
    last_used_at  = db.Column(db.DateTime, nullable=True)
    is_active     = db.Column(db.Boolean, default=True, nullable=False)

    def to_subscription_info(self):
        """Return dict compatible with pywebpush."""
        return {
            'endpoint': self.endpoint,
            'keys': {
                'p256dh': self.p256dh,
                'auth':   self.auth,
            }
        }


# ── Auth helper ────────────────────────────────────────────────────────────────

def _get_uid_and_role():
    """C-02 FIX: was flask_jwt_extended (never initialized).
    Now reads g.user_id / g.role set by canonical @require_auth decorator."""
    from flask import g
    uid  = str(g.user_id) if getattr(g, 'user_id', None) else None
    role = getattr(g, 'role', 'customer') or 'customer'
    return uid, role


def _require_auth():
    uid, role = _get_uid_and_role()
    if not uid:
        return None, None, (jsonify({'error': 'Authentication required'}), 401)
    return uid, role, None


# ── VAPID helper ───────────────────────────────────────────────────────────────

def _send_web_push(subscription_info, payload_dict, private_key=None, claims=None):
    """
    Send a Web Push notification using pywebpush.
    Returns (success: bool, error: str|None).
    Falls back gracefully if pywebpush is not installed.
    """
    try:
        from pywebpush import webpush, WebPushException
    except ImportError:
        logger.warning('pywebpush not installed — push not sent. pip install pywebpush')
        return False, 'pywebpush not installed'

    pk  = private_key or current_app.config.get('VAPID_PRIVATE_KEY', '')
    sub = current_app.config.get('VAPID_SUBJECT', 'mailto:admin@swiftfix.ph')

    if not pk:
        return False, 'VAPID_PRIVATE_KEY not configured'

    try:
        webpush(
            subscription_info = subscription_info,
            data              = json.dumps(payload_dict),
            vapid_private_key = pk,
            vapid_claims      = claims or {'sub': sub},
            content_encoding  = 'aes128gcm',
            ttl               = 3600,
        )
        return True, None
    except WebPushException as e:
        # 404/410 means subscription expired — caller should deactivate it
        status = getattr(e, 'response', None)
        code   = status.status_code if status else 0
        logger.warning(f'WebPush failed ({code}): {e}')
        return False, f'WebPushException({code}): {str(e)}'
    except Exception as e:
        logger.error(f'push send error: {e}', exc_info=True)
        return False, str(e)


# ════════════════════════════════════════════════════════════════════════════════
# ROUTES
# ════════════════════════════════════════════════════════════════════════════════

@push_bp.route('/vapid-public-key', methods=['GET'])
def get_vapid_public_key():
    """
    GET /api/push/vapid-public-key
    Returns the VAPID public key for the browser to use in
    PushManager.subscribe({ applicationServerKey: ... }).
    Safe to call without auth.
    """
    pk = current_app.config.get('VAPID_PUBLIC_KEY', '')
    return jsonify({
        'enabled':    bool(pk),
        'public_key': pk or None,
        'setup_docs': None if pk else 'https://web.dev/push-notifications-overview/',
    }), 200


@require_auth
@push_bp.route('/subscribe', methods=['POST'])
def subscribe():
    """
    POST /api/push/subscribe
    Body:
      {
        "subscription": {
          "endpoint": "https://...",
          "keys": { "p256dh": "...", "auth": "..." }
        },
        "tags": "customer,booking-updates"   // optional comma-separated tags
      }
    """
    uid, role, err = _require_auth()
    if err: return err

    data = request.get_json() or {}
    sub  = data.get('subscription', {})
    endpoint = sub.get('endpoint', '')
    p256dh   = sub.get('keys', {}).get('p256dh', '')
    auth_key = sub.get('keys', {}).get('auth', '')
    tags     = data.get('tags', role)

    if not all([endpoint, p256dh, auth_key]):
        return jsonify({'error': 'Missing subscription fields: endpoint, keys.p256dh, keys.auth'}), 400

    # Upsert
    existing = PushSubscription.query.filter_by(endpoint=endpoint).first()
    if existing:
        existing.user_id      = uid
        existing.user_role    = role
        existing.p256dh       = p256dh
        existing.auth         = auth_key
        existing.tags         = tags
        existing.is_active    = True
        existing.last_used_at = datetime.utcnow()
        existing.user_agent   = request.headers.get('User-Agent', '')[:300]
    else:
        existing = PushSubscription(
            user_id    = uid,
            user_role  = role,
            endpoint   = endpoint,
            p256dh     = p256dh,
            auth       = auth_key,
            tags       = tags,
            user_agent = request.headers.get('User-Agent', '')[:300],
            is_active  = True,
        )
        db.session.add(existing)

    try:
        db.session.commit()
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Push subscription failed'}), 500

    logger.info(f'Push subscription saved: user {uid} role {role}')
    return jsonify({'success': True, 'subscription_id': existing.id}), 201


@require_auth
@push_bp.route('/unsubscribe', methods=['DELETE'])
def unsubscribe():
    """
    DELETE /api/push/unsubscribe
    Body: { "endpoint": "https://..." }
    """
    uid, role, err = _require_auth()
    if err: return err

    data     = request.get_json() or {}
    endpoint = data.get('endpoint', '')
    if not endpoint:
        return jsonify({'error': 'endpoint required'}), 400

    sub = PushSubscription.query.filter_by(endpoint=endpoint, user_id=uid).first()
    if sub:
        sub.is_active = False
        try:
            db.session.commit()
        except Exception:
            db.session.rollback()
            return jsonify({'error': 'Failed to unsubscribe'}), 500

    return jsonify({'success': True}), 200


@require_auth
@push_bp.route('/send', methods=['POST'])
def send_push():
    """
    POST /api/push/send
    Send a push to a specific user_id.
    Body:
      {
        "user_id": "42",
        "title":   "Job accepted!",
        "body":    "Maria Santos accepted your plumbing request.",
        "url":     "/customer-dashboard.html",
        "type":    "job_accepted",
        "icon":    "/icons/icon-192x192.png",
        "badge":   "/icons/icon-72x72.png",
        "tag":     "job-42"
      }
    """
    uid, role, err = _require_auth()
    if err: return err

    data    = request.get_json() or {}
    user_id = str(data.get('user_id', ''))

    if not user_id:
        return jsonify({'error': 'user_id required'}), 400

    # SEC: length caps to prevent DoS via oversized payloads
    title = str(data.get('title', 'SwiftFix'))[:200]
    body  = str(data.get('body', ''))[:1000]
    url   = str(data.get('url', '/'))[:500]

    subs = PushSubscription.query.filter_by(user_id=user_id, is_active=True).all()
    if not subs:
        return jsonify({'success': True, 'sent': 0, 'reason': 'No active subscriptions'}), 200

    payload = {
        'title':  title,
        'body':   body,
        'icon':   data.get('icon', '/icons/icon-192x192.png'),
        'badge':  data.get('badge', '/icons/icon-72x72.png'),
        'url':    url,
        'type':   str(data.get('type', 'general'))[:50],
        'tag':    str(data.get('tag', ''))[:100],
        'timestamp': int(datetime.utcnow().timestamp() * 1000),
    }

    sent = 0
    expired = []
    for sub in subs:
        ok, err_msg = _send_web_push(sub.to_subscription_info(), payload)
        if ok:
            sent += 1
            sub.last_used_at = datetime.utcnow()
        elif err_msg and ('410' in str(err_msg) or '404' in str(err_msg)):
            expired.append(sub.id)

    # Deactivate expired subscriptions
    if expired:
        PushSubscription.query.filter(PushSubscription.id.in_(expired)).update(
            {'is_active': False}, synchronize_session=False
        )

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()

    return jsonify({
        'success': True,
        'sent':    sent,
        'total':   len(subs),
        'expired': len(expired),
    }), 200


@require_auth
@push_bp.route('/broadcast', methods=['POST'])
def broadcast_push():
    """
    POST /api/push/broadcast
    Send to all active subscribers with a given role or tag.
    Body:
      {
        "role": "provider",      // "customer" | "provider" | null = all
        "tag": "new_job",        // optional: filter by subscription tag
        "title": "...",
        "body": "...",
        ...same as /send...
      }
    """
    uid, role, err = _require_auth()
    if err: return err
    # Only allow providers/admins to broadcast (basic RBAC)
    if role not in ('provider', 'admin'):
        return jsonify({'error': 'Insufficient permissions'}), 403

    data   = request.get_json() or {}
    target_role = data.get('role')
    target_tag  = data.get('tag')

    query = PushSubscription.query.filter_by(is_active=True)
    if target_role:
        query = query.filter_by(user_role=target_role)
    if target_tag:
        query = query.filter(PushSubscription.tags.contains(target_tag))

    subs = query.limit(500).all()  # safety cap

    # SEC: length caps to prevent DoS via oversized payloads
    payload = {
        'title':     str(data.get('title', 'SwiftFix'))[:200],
        'body':      str(data.get('body', ''))[:1000],
        'icon':      data.get('icon', '/icons/icon-192x192.png'),
        'badge':     data.get('badge', '/icons/icon-72x72.png'),
        'url':       str(data.get('url', '/'))[:500],
        'type':      str(data.get('type', 'broadcast'))[:50],
        'timestamp': int(datetime.utcnow().timestamp() * 1000),
    }

    sent = 0
    expired = []
    for sub in subs:
        ok, err_msg = _send_web_push(sub.to_subscription_info(), payload)
        if ok:
            sent += 1
        elif err_msg and ('410' in str(err_msg) or '404' in str(err_msg)):
            expired.append(sub.id)

    if expired:
        PushSubscription.query.filter(PushSubscription.id.in_(expired)).update(
            {'is_active': False}, synchronize_session=False
        )
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()

    return jsonify({'success': True, 'sent': sent, 'total': len(subs), 'expired': len(expired)}), 200


@require_auth
@push_bp.route('/test', methods=['POST'])
def test_push():
    """
    POST /api/push/test
    Send a test notification to the calling user's own subscription.
    """
    uid, role, err = _require_auth()
    if err: return err

    subs = PushSubscription.query.filter_by(user_id=uid, is_active=True).limit(1).all()
    if not subs:
        return jsonify({
            'success': False,
            'error':   'No subscription found. Call /subscribe first.',
        }), 404

    payload = {
        'title':     '✅ SwiftFix Push Works!',
        'body':      'Your push notifications are set up correctly.',
        'icon':      '/icons/icon-192x192.png',
        'badge':     '/icons/icon-72x72.png',
        'url':       '/customer-dashboard.html',
        'type':      'test',
        'timestamp': int(datetime.utcnow().timestamp() * 1000),
    }

    ok, err_msg = _send_web_push(subs[0].to_subscription_info(), payload)
    if ok:
        return jsonify({'success': True, 'message': 'Test notification sent!'}), 200
    else:
        return jsonify({'success': False, 'error': 'Failed to send test notification'}), 200  # 200 so demo still works


@require_auth
@push_bp.route('/status', methods=['GET'])
def push_status():
    """
    GET /api/push/status
    Returns whether the calling user has an active subscription.
    """
    uid, role, err = _require_auth()
    if err: return err

    count = PushSubscription.query.filter_by(user_id=uid, is_active=True).count()
    return jsonify({
        'subscribed': count > 0,
        'count':      count,
        'vapid_configured': bool(current_app.config.get('VAPID_PUBLIC_KEY')),
    }), 200
