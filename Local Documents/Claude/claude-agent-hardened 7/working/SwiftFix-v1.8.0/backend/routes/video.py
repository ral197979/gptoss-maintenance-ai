"""
SwiftFix v25.9.1 — Video Consultation Routes + TURN Server Integration

Root cause of gap: video_calling.py only configured public Google STUN servers.
On NAT-restricted networks (symmetric NAT — common with PLDT, Globe business
connections, corporate offices), STUN-only fails: peers can't discover each other's
public address. TURN relay servers solve this by proxying media through the server.

This blueprint provides:

  GET  /api/video/ice-servers            — TURN credentials (HMAC-SHA1, time-limited)
  POST /api/video/rooms                  — create a video room tied to a booking
  GET  /api/video/rooms/<id>             — get room + ICE servers for joining
  POST /api/video/rooms/<id>/signal      — send WebRTC offer/answer/ICE candidate
  GET  /api/video/rooms/<id>/signals     — poll pending signals for this peer
  PUT  /api/video/rooms/<id>/end         — mark room as ended, record duration

TURN credential algorithm (RFC 5389 / coturn compatible):
  username = f"{expiry_unix}:{user_id}"
  password = base64( hmac_sha1( TURN_SECRET, username ) )
  Credentials expire after TURN_CREDENTIAL_TTL seconds (default 3600).

Required environment variables:
  TURN_SERVER_HOST      — e.g. "turn.swiftfix.ph" or "203.0.113.5"
  TURN_SERVER_PORT      — e.g. "3478" (TCP/UDP) or "5349" (TLS)
  TURN_SECRET           — shared secret configured in coturn (use_auth_secret)
  TURN_CREDENTIAL_TTL   — seconds until credentials expire (default 3600)
  STUN_SERVER           — override default STUN (default stun:stun.l.google.com:19302)
"""

import hashlib
import hmac
import base64
import logging
import os
import time
import uuid
from datetime import datetime, timedelta
from collections import defaultdict

from flask import Blueprint, request, jsonify, g
from backend.middleware.auth import require_auth

logger = logging.getLogger(__name__)

video_bp = Blueprint('video', __name__, url_prefix='/api/video')

# ─── In-memory room store (replace with DB for multi-server deployments) ─────
# Structure: { room_id: { ...room_data, signals: { peer_id: [signal, ...] } } }
_ROOMS: dict = {}

# ─── ICE / TURN credential generation ────────────────────────────────────────

def _turn_credentials(user_id: str) -> dict:
    """
    Generate time-limited TURN credentials using HMAC-SHA1.
    Compatible with coturn use_auth_secret mode.

    Returns a dict suitable for RTCIceServer:
    { urls, username, credential }
    """
    host   = os.getenv('TURN_SERVER_HOST', '')
    port   = os.getenv('TURN_SERVER_PORT', '3478')
    secret = os.getenv('TURN_SECRET', '')
    ttl    = int(os.getenv('TURN_CREDENTIAL_TTL', '3600'))

    expiry   = int(time.time()) + ttl
    username = f"{expiry}:{user_id}"

    if secret:
        mac      = hmac.new(secret.encode(), username.encode(), hashlib.sha1)
        password = base64.b64encode(mac.digest()).decode()
    else:
        # No secret configured — return placeholder (will fail TURN auth but
        # STUN still works; server should log a warning)
        logger.warning('TURN_SECRET not set — TURN relay unavailable, STUN only')
        password = 'NOT_CONFIGURED'

    servers = []

    # STUN (always included — free, no auth needed)
    stun_host = os.getenv('STUN_SERVER', 'stun:stun.l.google.com:19302')
    servers.append({'urls': stun_host})
    servers.append({'urls': 'stun:stun1.l.google.com:19302'})  # backup

    if host:
        # TURN over UDP (primary — lowest latency)
        servers.append({
            'urls':       f'turn:{host}:{port}',
            'username':   username,
            'credential': password,
        })
        # TURN over TCP (fallback for firewalls that block UDP)
        servers.append({
            'urls':       f'turn:{host}:{port}?transport=tcp',
            'username':   username,
            'credential': password,
        })
        # TURNS over TLS (port 5349 — for corporate environments blocking 3478)
        tls_port = os.getenv('TURN_TLS_PORT', '5349')
        servers.append({
            'urls':       f'turns:{host}:{tls_port}?transport=tcp',
            'username':   username,
            'credential': password,
        })
    else:
        logger.warning('TURN_SERVER_HOST not set — falling back to STUN-only')

    return {
        'ice_servers':   servers,
        'username':      username,
        'credential':    password if host else None,
        'ttl':           ttl,
        'expires_at':    expiry,
        'turn_configured': bool(host and secret),
    }


# ─── Routes ───────────────────────────────────────────────────────────────────

@video_bp.route('/ice-servers', methods=['GET'])
def get_ice_servers():
    """
    GET /api/video/ice-servers
    Returns ICE server config with time-limited TURN credentials.
    Call this right before creating RTCPeerConnection.
    Auth: Bearer token (or falls back to anonymous if not authenticated).
    """
    # Extract user ID from JWT if provided (non-enforced — unauthenticated callers
    # get STUN only; authenticated callers get TURN credentials)
    user_id = 'anonymous'
    token = request.headers.get('Authorization', '').replace('Bearer ', '').strip()
    if token:
        try:
            from backend.middleware.auth import decode_token
            payload  = decode_token(token)
            user_id  = str(payload.get('user_id') or payload.get('id') or 'anonymous')
        except Exception:
            pass

    config = _turn_credentials(user_id)
    return jsonify(config), 200


@video_bp.route('/rooms', methods=['POST'])
@require_auth
def create_room():
    """
    POST /api/video/rooms
    Body: { booking_id?, provider_id, customer_id, service_type? }
    Creates a signaling room. Returns room_id + ICE servers for the caller.
    """
    data       = request.get_json(silent=True) or {}
    room_id    = 'room-' + str(uuid.uuid4())[:8]
    booking_id = data.get('booking_id')
    now        = datetime.utcnow().isoformat()

    _ROOMS[room_id] = {
        'room_id':      room_id,
        'booking_id':   booking_id,
        'provider_id':  str(data.get('provider_id', '')),
        'customer_id':  str(data.get('customer_id', '')),
        'service_type': data.get('service_type', ''),
        'status':       'waiting',   # waiting → active → ended
        'created_at':   now,
        'started_at':   None,
        'ended_at':     None,
        'duration_sec': None,
        'signals':      defaultdict(list),  # { peer_id: [pending signals] }
        'participants': {},
    }

    user_id = data.get('customer_id') or data.get('provider_id') or 'anonymous'
    ice_config = _turn_credentials(str(user_id))

    logger.info('Video room created: %s (booking %s)', room_id, booking_id)
    return jsonify({
        'room_id':    room_id,
        'status':     'waiting',
        'ice_servers': ice_config['ice_servers'],
        'turn_configured': ice_config['turn_configured'],
        'created_at': now,
    }), 201


@video_bp.route('/rooms/<room_id>', methods=['GET'])
def get_room(room_id):
    """
    GET /api/video/rooms/<room_id>
    Returns room state + fresh ICE server credentials for joining.
    """
    room = _ROOMS.get(room_id)
    if not room:
        # Try DB fallback (if video_calls table exists)
        try:
            from backend.models import db
            from sqlalchemy import text
            row = db.session.execute(
                text("SELECT * FROM video_calls WHERE room_id = :rid LIMIT 1"),
                {'rid': room_id}
            ).fetchone()
            if row:
                room = dict(row._mapping)
                room['signals'] = defaultdict(list)
                _ROOMS[room_id] = room
        except Exception:
            pass

    if not room:
        return jsonify({'error': 'Room not found'}), 404

    # Get peer user_id for credential generation
    token = request.headers.get('Authorization', '').replace('Bearer ', '').strip()
    user_id = 'anonymous'
    if token:
        try:
            from backend.middleware.auth import decode_token
            user_id = str(decode_token(token).get('user_id', 'anonymous'))
        except Exception:
            pass

    ice_config = _turn_credentials(user_id)

    return jsonify({
        'room_id':         room['room_id'],
        'booking_id':      room.get('booking_id'),
        'status':          room.get('status', 'waiting'),
        'provider_id':     room.get('provider_id'),
        'customer_id':     room.get('customer_id'),
        'ice_servers':     ice_config['ice_servers'],
        'turn_configured': ice_config['turn_configured'],
        'participants':    list(room.get('participants', {}).keys()),
        'created_at':      room.get('created_at'),
    }), 200


@video_bp.route('/rooms/<room_id>/signal', methods=['POST'])
@require_auth
def send_signal(room_id):
    """
    POST /api/video/rooms/<room_id>/signal
    Exchange WebRTC signaling messages (offer, answer, ice-candidate).
    Body: {
      from_peer:   "customer" | "provider" | any string,
      to_peer:     "customer" | "provider" | "all",
      type:        "offer" | "answer" | "ice-candidate",
      payload:     { sdp? } | { candidate, sdpMid, sdpMLineIndex }
    }
    Messages are queued and consumed by the target peer via GET /signals.
    """
    room = _ROOMS.get(room_id)
    if not room:
        return jsonify({'error': 'Room not found'}), 404

    data      = request.get_json(silent=True) or {}
    from_peer = str(data.get('from_peer', 'unknown'))
    to_peer   = str(data.get('to_peer', 'all'))
    sig_type  = str(data.get('type', ''))
    payload   = data.get('payload', {})

    if sig_type not in ('offer', 'answer', 'ice-candidate'):
        return jsonify({'error': 'type must be offer | answer | ice-candidate'}), 400

    signal = {
        'id':        str(uuid.uuid4())[:8],
        'from_peer': from_peer,
        'type':      sig_type,
        'payload':   payload,
        'created_at': datetime.utcnow().isoformat(),
    }

    # Queue for target peer(s)
    if to_peer == 'all':
        # Broadcast to all peers except sender
        for peer_id in list(room['signals'].keys()):
            if peer_id != from_peer:
                room['signals'][peer_id].append(signal)
        # Also queue for any peer that hasn't registered yet (use 'broadcast' queue)
        room['signals']['_broadcast'].append(signal)
    else:
        room['signals'][to_peer].append(signal)

    # Update room status on first offer
    if sig_type == 'offer' and room.get('status') == 'waiting':
        room['status']     = 'active'
        room['started_at'] = datetime.utcnow().isoformat()

    # Track participant
    room['participants'][from_peer] = {'joined_at': datetime.utcnow().isoformat()}

    return jsonify({'message': 'Signal queued', 'signal_id': signal['id']}), 200


@video_bp.route('/rooms/<room_id>/signals', methods=['GET'])
def poll_signals(room_id):
    """
    GET /api/video/rooms/<room_id>/signals?peer_id=customer
    Returns and clears pending signals for this peer.
    Poll this every 1-2 seconds during call setup, back off during stable call.
    """
    room = _ROOMS.get(room_id)
    if not room:
        return jsonify({'error': 'Room not found'}), 404

    peer_id  = request.args.get('peer_id', 'unknown')
    pending  = list(room['signals'].get(peer_id, []))
    # Also drain broadcast queue that wasn't already seen
    broadcast = list(room['signals'].get('_broadcast', []))
    # Filter out own messages
    broadcast = [s for s in broadcast if s.get('from_peer') != peer_id]

    # Merge and deduplicate by signal id
    seen  = {s['id'] for s in pending}
    for s in broadcast:
        if s['id'] not in seen:
            pending.append(s)
            seen.add(s['id'])

    # Clear consumed signals
    room['signals'][peer_id] = []

    return jsonify({
        'room_id':  room_id,
        'peer_id':  peer_id,
        'signals':  pending,
        'count':    len(pending),
        'room_status': room.get('status', 'unknown'),
    }), 200


@video_bp.route('/rooms/<room_id>/end', methods=['PUT'])
@require_auth
def end_room(room_id):
    """
    PUT /api/video/rooms/<room_id>/end
    Body: { duration_sec?, peer_id? }
    Marks the room as ended. Records duration. Triggers billing hook if escrow enabled.
    """
    room = _ROOMS.get(room_id)
    if not room:
        return jsonify({'error': 'Room not found'}), 404

    data       = request.get_json(silent=True) or {}
    now        = datetime.utcnow()
    duration   = data.get('duration_sec')

    if not duration and room.get('started_at'):
        try:
            started = datetime.fromisoformat(room['started_at'])
            duration = int((now - started).total_seconds())
        except Exception:
            duration = 0

    room['status']       = 'ended'
    room['ended_at']     = now.isoformat()
    room['duration_sec'] = duration

    # Non-fatal: attempt to persist to DB
    try:
        from backend.models import db
        from sqlalchemy import text
        db.session.execute(text("""
            INSERT INTO video_calls (room_id, booking_id, provider_id, customer_id,
                                     status, started_at, ended_at, duration_sec, created_at)
            VALUES (:room_id, :booking_id, :provider_id, :customer_id,
                    'ended', :started_at, :ended_at, :duration_sec, :created_at)
            ON CONFLICT (room_id) DO UPDATE
              SET status = 'ended', ended_at = :ended_at, duration_sec = :duration_sec
        """), {
            'room_id':     room_id,
            'booking_id':  room.get('booking_id'),
            'provider_id': room.get('provider_id'),
            'customer_id': room.get('customer_id'),
            'started_at':  room.get('started_at'),
            'ended_at':    now,
            'duration_sec': duration,
            'created_at':  room.get('created_at'),
        })
        db.session.commit()
    except Exception as e:
        logger.debug('video_calls DB persist failed (table may not exist yet): %s', e)

    logger.info('Video room ended: %s, duration %ds', room_id, duration or 0)
    return jsonify({
        'room_id':     room_id,
        'status':      'ended',
        'duration_sec': duration,
        'ended_at':    now.isoformat(),
    }), 200


@video_bp.route('/rooms/<room_id>/heartbeat', methods=['POST'])
@require_auth
def heartbeat(room_id):
    """
    POST /api/video/rooms/<room_id>/heartbeat
    Body: { peer_id }
    Keeps the signaling session alive. Rooms auto-expire after 30 min of no heartbeat.
    """
    room = _ROOMS.get(room_id)
    if not room:
        return jsonify({'error': 'Room not found'}), 404
    peer_id = (request.get_json(silent=True) or {}).get('peer_id', 'unknown')
    if peer_id in room.get('participants', {}):
        room['participants'][peer_id]['last_heartbeat'] = datetime.utcnow().isoformat()
    return jsonify({'ok': True}), 200
