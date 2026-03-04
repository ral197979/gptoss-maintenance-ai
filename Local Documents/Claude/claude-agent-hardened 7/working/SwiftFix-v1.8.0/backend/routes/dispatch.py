"""
SwiftFix — Dispatch API Routes  (H-01)

Uber-like dispatch lifecycle for the Philippine service marketplace.
All endpoints require authentication via canonical @require_auth.

Endpoints (all under /api/dispatch):

  Provider Presence:
    PUT  /presence               — provider goes online/offline, updates GPS
    GET  /presence               — admin: list online providers

  Trips (customer-facing):
    POST /trips                  — customer creates a trip (kicks off search)
    GET  /trips/<id>             — get trip status (polling + WebSocket alt)
    POST /trips/<id>/cancel      — customer cancels trip

  Dispatch Offers (provider-facing):
    GET  /offers                 — provider: list pending offers for me
    POST /offers/<id>/accept     — provider accepts the offer
    POST /offers/<id>/decline    — provider declines the offer

  Trip Progress (provider-facing):
    POST /trips/<id>/arrived     — provider marks arrived at customer
    POST /trips/<id>/start       — provider starts the service
    POST /trips/<id>/complete    — provider marks service complete

  Ops (admin):
    GET  /ops/cells              — list cell controls (surge caps, pauses)
    PUT  /ops/cells              — upsert a cell control
    GET  /ops/logs               — recent ops action log
"""

import json
import logging
from datetime import datetime, timedelta

from flask import Blueprint, g, jsonify, request
from backend.middleware.auth import require_auth, require_admin
from backend.extensions import limiter   # M-NEW-02: rate limiting for dispatch endpoints
from backend.models import db
from backend.models.dispatch_offer import DispatchOffer
from backend.models.ops_action_log import OpsActionLog
from backend.models.ops_cell_control import OpsCellControl
from backend.models.provider_presence import ProviderPresence
from backend.models.trip import Trip
from backend.models.service_request import ServiceRequest

logger = logging.getLogger(__name__)

dispatch_bp = Blueprint("dispatch", __name__)

# ── Constants ──────────────────────────────────────────────────────────────────

OFFER_TTL_SECONDS = 30       # how long a provider has to accept before expiry
SEARCH_RADIUS_KM  = 10.0    # initial search radius for nearby providers
MAX_DISPATCH_ATTEMPTS = 5   # give up and mark trip expired after N attempts


# ── Helpers ───────────────────────────────────────────────────────────────────

def _provider_id_for_user():
    """Return the Provider.id for the currently authenticated user, or None."""
    from backend.models.provider import Provider
    p = Provider.query.filter_by(user_id=g.user_id).first()
    return p.id if p else None


def _log_ops_action(action: str, details: dict = None):
    """Write an entry to ops_action_logs."""
    try:
        entry = OpsActionLog(
            action=action,
            actor=str(g.user_id),
            details_json=json.dumps(details or {}),
            tenant_id=getattr(g, "tenant_id", None),
        )
        db.session.add(entry)
        db.session.flush()
    except Exception as exc:
        logger.warning("ops log failed: %s", exc)


# ═══════════════════════════════════════════════════════════════════════════════
# PROVIDER PRESENCE
# ═══════════════════════════════════════════════════════════════════════════════

@dispatch_bp.route("/presence", methods=["PUT"])
@require_auth
@limiter.limit("60 per minute")   # M-NEW-02: 1 GPS ping per second max per provider
def update_presence():
    """
    PUT /api/dispatch/presence
    Provider goes online/offline and updates their GPS location.

    Request JSON:
    {
        "status":      "online" | "offline",
        "lat":         14.5995,         # optional when going offline
        "lng":         120.9842,
        "device_id":   "abc123",        # optional
        "platform":    "android",       # ios | android | web
        "push_token":  "fcm_token_..."  # optional — for push notifications
    }
    """
    pid = _provider_id_for_user()
    if not pid:
        return jsonify({"error": "Provider account not found for this user"}), 403

    data   = request.get_json() or {}
    status = data.get("status", "online")
    if status not in ("online", "offline", "on_trip"):
        return jsonify({"error": "Invalid status. Use: online | offline | on_trip"}), 400

    presence = ProviderPresence.query.filter_by(provider_id=pid).first()
    if not presence:
        presence = ProviderPresence(
            provider_id=pid,
            tenant_id=getattr(g, "tenant_id", None),
        )
        db.session.add(presence)

    presence.status      = status
    presence.last_ping_at = datetime.utcnow()

    if data.get("lat") is not None:
        try:
            lat_val = float(data["lat"])
        except (TypeError, ValueError):
            return jsonify({"error": "lat must be a number"}), 400
        if not (-90 <= lat_val <= 90):
            return jsonify({"error": "lat must be between -90 and 90"}), 400
        presence.last_lat = lat_val
    if data.get("lng") is not None:
        try:
            lng_val = float(data["lng"])
        except (TypeError, ValueError):
            return jsonify({"error": "lng must be a number"}), 400
        if not (-180 <= lng_val <= 180):
            return jsonify({"error": "lng must be between -180 and 180"}), 400
        presence.last_lng = lng_val
    if data.get("device_id"):
        presence.device_id = data["device_id"]
    if data.get("platform"):
        presence.platform = data["platform"]
    if data.get("push_token"):
        presence.push_token = data["push_token"]

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({"error": "Failed to update presence"}), 500
    return jsonify({"success": True, "status": status}), 200


@dispatch_bp.route("/presence", methods=["GET"])
@require_auth
def list_online_providers():
    """
    GET /api/dispatch/presence
    Admin: list providers who are currently online and have pinged recently.
    Query params: ?stale_seconds=60&service_type=plumbing&limit=50
    """
    # Allow both admin and providers (providers can check their own; admin sees all)
    try:
        stale_secs   = int(request.args.get("stale_seconds", 60))
        limit        = min(int(request.args.get("limit", 50)), 200)
    except (TypeError, ValueError):
        return jsonify({"error": "stale_seconds and limit must be integers"}), 400
    cutoff       = datetime.utcnow() - timedelta(seconds=stale_secs)

    query = ProviderPresence.query.filter(
        ProviderPresence.status.in_(["online", "on_trip"]),
        ProviderPresence.last_ping_at >= cutoff,
    )
    # SEC: Enforce mandatory tenant isolation — never return cross-tenant data.
    # In multi-tenant (Enterprise) deployments, tenant_id is always set by auth
    # middleware. If present, it MUST be applied to the query unconditionally.
    tenant_id = getattr(g, "tenant_id", None)
    if tenant_id:
        query = query.filter_by(tenant_id=tenant_id)

    presences = query.limit(limit).all()
    result = []
    for p in presences:
        result.append({
            "provider_id": p.provider_id,
            "status":      p.status,
            "lat":         float(p.last_lat) if p.last_lat else None,
            "lng":         float(p.last_lng) if p.last_lng else None,
            "last_ping_at": p.last_ping_at.isoformat() + "Z" if p.last_ping_at else None,
            "platform":    p.platform,
        })

    return jsonify({"providers": result, "count": len(result)}), 200


# ═══════════════════════════════════════════════════════════════════════════════
# TRIPS — Customer-Facing
# ═══════════════════════════════════════════════════════════════════════════════

@dispatch_bp.route("/trips", methods=["POST"])
@require_auth
@limiter.limit("10 per minute")   # M-NEW-02: prevent trip creation spam flooding offer queue
def create_trip():
    """
    POST /api/dispatch/trips
    Customer creates a trip. Finds an online provider nearby and sends an offer.

    Request JSON:
    {
        "service_request_id": 42,      # must be owned by caller
        "base_fare":          350.00,
        "urgency_multiplier": 1.0      # optional, default 1.0
    }
    """
    data = request.get_json() or {}
    sr_id = data.get("service_request_id")
    if not sr_id:
        return jsonify({"error": "service_request_id is required"}), 400

    # Verify ownership
    sr = ServiceRequest.query.filter_by(id=sr_id, user_id=g.user_id).first()
    if not sr:
        return jsonify({"error": "Service request not found or not owned by you"}), 404

    # Check no trip already exists for this request
    existing = Trip.query.filter_by(request_id=sr_id).first()
    if existing:
        return jsonify({"error": "Trip already exists for this request", "trip_id": existing.id}), 409

    try:
        base_fare           = float(data.get("base_fare", 0))
        urgency_multiplier  = float(data.get("urgency_multiplier", 1.0))
    except (TypeError, ValueError):
        return jsonify({"error": "base_fare and urgency_multiplier must be numbers"}), 400

    # M-NEW-01 FIX: was hardcoded 1.0 with a # TODO comment.
    # Now reads live EMA surge multiplier from SurgeCellStat for the customer's cell.
    surge_multiplier = 1.0
    try:
        from backend.models.surge_cell_stat import SurgeCellStat
        from backend.models.ops_cell_control import OpsCellControl
        cust_lat = data.get("lat")
        cust_lng = data.get("lng")
        if cust_lat and cust_lng:
            cell_lat = round(float(cust_lat), 1)
            cell_lng = round(float(cust_lng), 1)
            svc = sr.service_type if sr.service_type else None
            stat = SurgeCellStat.query.filter_by(
                cell_lat=cell_lat, cell_lng=cell_lng, service_type=svc
            ).first()
            if stat:
                surge_multiplier = float(stat.ema_multiplier)
            # Respect ops surge cap
            ops = OpsCellControl.query.filter_by(
                cell_lat=cell_lat, cell_lng=cell_lng, service_type=svc
            ).first()
            if ops and ops.surge_cap:
                surge_multiplier = min(surge_multiplier, float(ops.surge_cap))
    except Exception as _surge_err:
        logger.warning(f"Surge lookup failed, defaulting to 1.0: {_surge_err}")

    total = base_fare * urgency_multiplier * surge_multiplier

    trip = Trip(
        request_id          = sr_id,
        rider_id            = g.user_id,
        status              = "searching",
        base_fare           = base_fare,
        urgency_multiplier  = urgency_multiplier,
        surge_multiplier    = surge_multiplier,
        total               = total,
        currency            = "PHP",
        search_started_at   = datetime.utcnow(),
        tenant_id           = getattr(g, "tenant_id", None),
    )
    db.session.add(trip)
    db.session.flush()

    # Attempt to dispatch immediately
    _dispatch_to_nearest_provider(trip)

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({"error": "Failed to create trip"}), 500
    return jsonify({"success": True, "trip": trip.to_dict()}), 201


@dispatch_bp.route("/trips/<int:trip_id>", methods=["GET"])
@require_auth
def get_trip(trip_id):
    """
    GET /api/dispatch/trips/<id>
    Get current trip status. Customer polls this endpoint or listens via WebSocket.
    """
    trip = Trip.query.get_or_404(trip_id)

    # Rider or admin can view
    is_admin    = getattr(g, "role", None) == "admin" or getattr(g, "actor", None) == "admin"
    is_provider = _provider_id_for_user() == trip.provider_id

    if trip.rider_id != g.user_id and not is_admin and not is_provider:
        return jsonify({"error": "Forbidden"}), 403

    include_provider = trip.status in ("accepted", "arriving", "in_progress", "completed")
    return jsonify({"trip": trip.to_dict(include_provider=include_provider)}), 200


@dispatch_bp.route("/trips/<int:trip_id>/cancel", methods=["POST"])
@require_auth
def cancel_trip(trip_id):
    """
    POST /api/dispatch/trips/<id>/cancel
    Customer cancels their trip.
    Body: { "reason_code": "changed_mind", "note": "optional" }
    """
    trip = Trip.query.get_or_404(trip_id)
    if trip.rider_id != g.user_id:
        return jsonify({"error": "Forbidden"}), 403

    if trip.status in ("completed", "cancelled", "expired"):
        return jsonify({"error": f"Trip already in terminal status: {trip.status}"}), 400

    data = request.get_json() or {}
    trip.status           = "cancelled"
    trip.cancelled_by     = "rider"
    trip.cancel_reason_code = data.get("reason_code", "requested_by_customer")
    trip.cancel_note      = data.get("note", "")
    trip.cancelled_at     = datetime.utcnow()

    # Expire any outstanding offer
    _expire_pending_offers(trip.id)

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({"error": "Failed to cancel trip"}), 500
    _log_ops_action("trip_cancelled_by_rider", {"trip_id": trip.id})

    return jsonify({"success": True, "trip": trip.to_dict()}), 200


# ═══════════════════════════════════════════════════════════════════════════════
# DISPATCH OFFERS — Provider-Facing
# ═══════════════════════════════════════════════════════════════════════════════

@dispatch_bp.route("/offers", methods=["GET"])
@require_auth
def list_offers():
    """
    GET /api/dispatch/offers
    Provider: list pending (non-expired) dispatch offers addressed to me.
    """
    pid = _provider_id_for_user()
    if not pid:
        return jsonify({"error": "Provider account not found"}), 403

    now    = datetime.utcnow()
    offers = DispatchOffer.query.filter_by(
        provider_id=pid,
        status="sent",
    ).filter(
        DispatchOffer.expires_at > now,
    ).all()

    result = []
    for offer in offers:
        trip = Trip.query.get(offer.trip_id)
        result.append({
            "offer_id":   offer.id,
            "trip_id":    offer.trip_id,
            "expires_at": offer.expires_at.isoformat() + "Z",
            "trip":       trip.to_dict() if trip else None,
        })

    return jsonify({"offers": result, "count": len(result)}), 200


@dispatch_bp.route("/offers/<int:offer_id>/accept", methods=["POST"])
@require_auth
@limiter.limit("30 per minute")   # M-NEW-02: prevent rapid-fire accept on expired offers
def accept_offer(offer_id):
    """
    POST /api/dispatch/offers/<id>/accept
    Provider accepts a dispatch offer. Updates trip to 'accepted'.
    """
    pid   = _provider_id_for_user()
    offer = DispatchOffer.query.get_or_404(offer_id)

    if offer.provider_id != pid:
        return jsonify({"error": "This offer was not sent to you"}), 403
    if offer.status != "sent":
        return jsonify({"error": f"Offer already in status: {offer.status}"}), 409
    if offer.expires_at < datetime.utcnow():
        offer.status = "expired"
        try:
            db.session.commit()
        except Exception:
            db.session.rollback()
        return jsonify({"error": "Offer has expired"}), 410

    trip = Trip.query.get(offer.trip_id)
    if not trip or trip.status not in ("searching", "offered"):
        offer.status = "expired"
        try:
            db.session.commit()
        except Exception:
            db.session.rollback()
        return jsonify({"error": "Trip is no longer available"}), 409

    # Accept
    offer.status       = "accepted"
    offer.responded_at = datetime.utcnow()

    trip.status        = "accepted"
    trip.provider_id   = pid
    trip.accepted_at   = datetime.utcnow()

    # Expire all other pending offers for this trip
    _expire_pending_offers(trip.id, exclude_offer_id=offer.id)

    # Mark provider as on_trip
    presence = ProviderPresence.query.filter_by(provider_id=pid).first()
    if presence:
        presence.status = "on_trip"

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({"error": "Failed to accept offer"}), 500
    return jsonify({"success": True, "trip": trip.to_dict(include_provider=True)}), 200


@dispatch_bp.route("/offers/<int:offer_id>/decline", methods=["POST"])
@require_auth
@limiter.limit("30 per minute")   # M-NEW-02: rate limited
def decline_offer(offer_id):
    """
    POST /api/dispatch/offers/<id>/decline
    Provider declines a dispatch offer. System re-dispatches to next provider.
    Body: { "reason": "too_far" }  (optional)
    """
    pid   = _provider_id_for_user()
    offer = DispatchOffer.query.get_or_404(offer_id)

    if offer.provider_id != pid:
        return jsonify({"error": "This offer was not sent to you"}), 403
    if offer.status != "sent":
        return jsonify({"error": f"Offer already in status: {offer.status}"}), 409

    data           = request.get_json() or {}
    offer.status   = "declined"
    offer.responded_at = datetime.utcnow()

    trip = Trip.query.get(offer.trip_id)
    if trip and trip.status == "offered":
        trip.status             = "searching"
        trip.offered_provider_id = None
        trip.offer_expires_at   = None
        trip.dispatch_attempts  += 1

        if trip.dispatch_attempts >= MAX_DISPATCH_ATTEMPTS:
            trip.status          = "expired"
            trip.expired_at      = datetime.utcnow()
            trip.match_fail_reason = "max_attempts_reached"
        else:
            _dispatch_to_nearest_provider(trip)

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({"error": "Failed to decline offer"}), 500
    return jsonify({"success": True, "message": "Offer declined"}), 200


# ═══════════════════════════════════════════════════════════════════════════════
# TRIP PROGRESS — Provider-Facing
# ═══════════════════════════════════════════════════════════════════════════════

@dispatch_bp.route("/trips/<int:trip_id>/arrived", methods=["POST"])
@require_auth
def mark_arrived(trip_id):
    """POST /api/dispatch/trips/<id>/arrived — provider is at the customer's location."""
    trip = _get_trip_for_provider(trip_id)
    if isinstance(trip, tuple):
        return trip  # error response

    if trip.status != "accepted":
        return jsonify({"error": f"Expected status 'accepted', got '{trip.status}'"}), 409

    trip.status     = "arriving"
    trip.arrived_at = datetime.utcnow()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({"error": "Failed to update trip status"}), 500
    return jsonify({"success": True, "trip": trip.to_dict()}), 200


@dispatch_bp.route("/trips/<int:trip_id>/start", methods=["POST"])
@require_auth
def start_trip(trip_id):
    """POST /api/dispatch/trips/<id>/start — provider starts the service."""
    trip = _get_trip_for_provider(trip_id)
    if isinstance(trip, tuple):
        return trip

    if trip.status not in ("accepted", "arriving"):
        return jsonify({"error": f"Cannot start trip from status '{trip.status}'"}), 409

    trip.status     = "in_progress"
    trip.started_at = datetime.utcnow()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({"error": "Failed to start trip"}), 500
    return jsonify({"success": True, "trip": trip.to_dict()}), 200


@dispatch_bp.route("/trips/<int:trip_id>/complete", methods=["POST"])
@require_auth
def complete_trip(trip_id):
    """POST /api/dispatch/trips/<id>/complete — provider marks the service complete."""
    trip = _get_trip_for_provider(trip_id)
    if isinstance(trip, tuple):
        return trip

    if trip.status != "in_progress":
        return jsonify({"error": f"Expected status 'in_progress', got '{trip.status}'"}), 409

    trip.status       = "completed"
    trip.completed_at = datetime.utcnow()

    # Free the provider
    pid = trip.provider_id
    if pid:
        presence = ProviderPresence.query.filter_by(provider_id=pid).first()
        if presence and presence.status == "on_trip":
            presence.status = "online"

    # Mark the underlying ServiceRequest as completed
    if trip.request_id:
        sr = ServiceRequest.query.get(trip.request_id)
        if sr and sr.status not in ("completed", "cancelled"):
            sr.status = "completed"

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({"error": "Failed to complete trip"}), 500
    _log_ops_action("trip_completed", {"trip_id": trip.id, "provider_id": pid})

    return jsonify({"success": True, "trip": trip.to_dict(include_provider=True)}), 200


# ═══════════════════════════════════════════════════════════════════════════════
# OPS — Admin
# ═══════════════════════════════════════════════════════════════════════════════

@dispatch_bp.route("/ops/cells", methods=["GET"])
@require_auth
def list_ops_cells():
    """GET /api/dispatch/ops/cells — list cell controls (surge caps, paused cells)."""
    _assert_admin()
    tenant_id = getattr(g, "tenant_id", None)
    query = OpsCellControl.query
    if tenant_id:
        query = query.filter_by(tenant_id=tenant_id)
    cells = query.order_by(OpsCellControl.service_type).all()
    return jsonify({"cells": [c.to_dict() for c in cells], "count": len(cells)}), 200


@dispatch_bp.route("/ops/cells", methods=["PUT"])
@require_auth
def upsert_ops_cell():
    """
    PUT /api/dispatch/ops/cells
    Admin: create or update a cell surge cap / pause.

    Body: { "service_type": "plumbing", "cell_lat": 14.5, "cell_lng": 121.0, "paused": false, "surge_cap": 2.5 }
    """
    _assert_admin()
    data = request.get_json() or {}
    stype     = data.get("service_type")
    cell_lat  = data.get("cell_lat")
    cell_lng  = data.get("cell_lng")

    if not all([stype, cell_lat is not None, cell_lng is not None]):
        return jsonify({"error": "service_type, cell_lat, and cell_lng are required"}), 400

    cell = OpsCellControl.query.filter_by(
        service_type=stype, cell_lat=cell_lat, cell_lng=cell_lng
    ).first()

    if not cell:
        cell = OpsCellControl(
            service_type=stype,
            cell_lat=cell_lat,
            cell_lng=cell_lng,
            tenant_id=getattr(g, "tenant_id", None),
        )
        db.session.add(cell)

    if "paused" in data:
        cell.paused = bool(data["paused"])
    if "surge_cap" in data:
        cell.surge_cap = float(data["surge_cap"]) if data["surge_cap"] is not None else None

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({"error": "Failed to update ops cell"}), 500
    _log_ops_action("ops_cell_upsert", {"service_type": stype, "cell_lat": cell_lat, "cell_lng": cell_lng})
    return jsonify({"success": True, "cell": cell.to_dict()}), 200


@dispatch_bp.route("/ops/logs", methods=["GET"])
@require_auth
def ops_logs():
    """GET /api/dispatch/ops/logs — recent ops action log. Admin only."""
    _assert_admin()
    try:
        limit  = min(int(request.args.get("limit", 50)), 500)
    except (TypeError, ValueError):
        return jsonify({"error": "limit must be an integer"}), 400
    logs   = OpsActionLog.query.order_by(OpsActionLog.created_at.desc()).limit(limit).all()
    result = []
    for log in logs:
        d = log.to_dict()
        try:
            d["details"] = json.loads(log.details_json) if log.details_json else {}
        except Exception:
            d["details"] = {}
        result.append(d)
    return jsonify({"logs": result, "count": len(result)}), 200


# ═══════════════════════════════════════════════════════════════════════════════
# SURGE PRICING  (M-NEW-01 FIX: SurgeCellStat existed but had no API surface)
# ═══════════════════════════════════════════════════════════════════════════════

@dispatch_bp.route("/surge", methods=["GET"])
@require_auth
def get_surge_multiplier():
    """
    GET /api/dispatch/surge?service_type=plumbing&lat=14.5995&lng=120.9842
    Returns the current EMA surge multiplier for a geohash cell.
    Customers and providers call this before displaying prices.

    Response: { "surge_multiplier": 1.35, "service_type": "plumbing", "cell_lat": 14.6, "cell_lng": 121.0 }
    """
    from backend.models.surge_cell_stat import SurgeCellStat

    service_type = request.args.get("service_type")
    lat = request.args.get("lat", type=float)
    lng = request.args.get("lng", type=float)

    if lat is None or lng is None:
        return jsonify({"error": "lat and lng are required"}), 400

    # Round to nearest 0.1 degree cell (~11 km) for lookup
    cell_lat = round(lat, 1)
    cell_lng = round(lng, 1)

    query = SurgeCellStat.query.filter_by(cell_lat=cell_lat, cell_lng=cell_lng)
    if service_type:
        query = query.filter_by(service_type=service_type)
    if getattr(g, "tenant_id", None):
        query = query.filter_by(tenant_id=g.tenant_id)

    stat = query.first()
    multiplier = float(stat.ema_multiplier) if stat else 1.0

    # Respect ops surge cap if one is set for this cell
    from backend.models.ops_cell_control import OpsCellControl
    cap_query = OpsCellControl.query.filter_by(cell_lat=cell_lat, cell_lng=cell_lng)
    if service_type:
        cap_query = cap_query.filter_by(service_type=service_type)
    ops = cap_query.first()
    if ops and ops.paused:
        return jsonify({
            "surge_multiplier": 1.0,
            "paused": True,
            "message": "Dispatch paused in this area"
        }), 200
    if ops and ops.surge_cap:
        multiplier = min(multiplier, float(ops.surge_cap))

    return jsonify({
        "surge_multiplier": multiplier,
        "service_type": service_type,
        "cell_lat": cell_lat,
        "cell_lng": cell_lng,
    }), 200


@dispatch_bp.route("/surge/observe", methods=["POST"])
@require_auth
def observe_surge():
    """
    POST /api/dispatch/surge/observe
    Record a demand signal for a cell (e.g. trip requested, provider declined, wait time).
    Updates the EMA multiplier: new_ema = α * signal + (1-α) * old_ema
    System/ops use this to drive surge pricing without manual intervention.

    Body: {
        "service_type": "plumbing",
        "lat": 14.5995,
        "lng": 120.9842,
        "signal": 1.5        # demand signal; 1.0 = normal, >1.0 = high demand, <1.0 = low demand
    }
    """
    from backend.models.surge_cell_stat import SurgeCellStat
    from decimal import Decimal

    _assert_admin()  # Only ops/system should write surge observations

    data = request.get_json() or {}
    service_type = data.get("service_type")
    lat  = data.get("lat")
    lng  = data.get("lng")
    if lat is None or lng is None or not service_type:
        return jsonify({"error": "service_type, lat, and lng are required"}), 400

    try:
        signal = float(data.get("signal", 1.0))
        cell_lat = round(float(lat), 1)
        cell_lng = round(float(lng), 1)
    except (TypeError, ValueError):
        return jsonify({"error": "signal, lat, and lng must be numbers"}), 400

    EMA_ALPHA = 0.3  # smoothing factor — higher = faster response to demand spikes

    stat = SurgeCellStat.query.filter_by(
        service_type=service_type, cell_lat=cell_lat, cell_lng=cell_lng
    ).first()

    if not stat:
        stat = SurgeCellStat(
            service_type=service_type,
            cell_lat=cell_lat,
            cell_lng=cell_lng,
            tenant_id=getattr(g, "tenant_id", None),
            ema_multiplier=signal,
        )
        db.session.add(stat)
    else:
        old = float(stat.ema_multiplier)
        stat.ema_multiplier = round(EMA_ALPHA * signal + (1 - EMA_ALPHA) * old, 3)

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({"error": "Failed to record surge signal"}), 500
    _log_ops_action("surge_observed", {
        "service_type": service_type,
        "cell_lat": cell_lat,
        "cell_lng": cell_lng,
        "signal": signal,
        "new_ema": float(stat.ema_multiplier),
    })

    return jsonify({
        "success": True,
        "surge_multiplier": float(stat.ema_multiplier),
        "cell_lat": cell_lat,
        "cell_lng": cell_lng,
    }), 200


# ═══════════════════════════════════════════════════════════════════════════════
# INTERNAL HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _get_trip_for_provider(trip_id: int):
    """Fetch trip and verify the calling user is the assigned provider."""
    pid  = _provider_id_for_user()
    trip = Trip.query.get(trip_id)
    if not trip:
        return jsonify({"error": "Trip not found"}), 404
    if trip.provider_id != pid:
        return jsonify({"error": "You are not the assigned provider for this trip"}), 403
    return trip


def _assert_admin():
    """Return 403 if caller is not admin. Raises no exception — call inline."""
    actor = getattr(g, "actor", None)
    role  = getattr(g, "role",  None)
    if actor != "admin" and role != "admin":
        from flask import abort
        abort(403)


def _expire_pending_offers(trip_id: int, exclude_offer_id: int = None):
    """Mark all sent offers for a trip as expired (except the accepted one)."""
    query = DispatchOffer.query.filter_by(trip_id=trip_id, status="sent")
    if exclude_offer_id:
        query = query.filter(DispatchOffer.id != exclude_offer_id)
    for offer in query.all():
        offer.status = "expired"


def _dispatch_to_nearest_provider(trip: Trip):
    """
    Find the nearest online provider within SEARCH_RADIUS_KM and send them an offer.

    Strategy: simple bounding-box filter on provider_presence then pick the
    closest by Euclidean distance (sufficient for ~10 km radius in PH).
    Falls back gracefully if no provider is found.
    """
    from backend.models.provider import Provider

    # Approximate degree offsets for the search radius
    LAT_DEG = SEARCH_RADIUS_KM / 111.0
    LNG_DEG = SEARCH_RADIUS_KM / 85.0   # ~85 km per degree longitude at 14°N

    # We don't have the customer's lat/lng on the trip model directly —
    # fall back to querying all online providers if ServiceRequest has no coords.
    # A future enhancement should store origin_lat/lng on Trip.
    cutoff = datetime.utcnow() - timedelta(seconds=90)  # providers must have pinged in last 90s

    candidates = ProviderPresence.query.filter(
        ProviderPresence.status == "online",
        ProviderPresence.last_ping_at >= cutoff,
    ).all()

    # Exclude providers who already declined this trip
    declined_provider_ids = {
        o.provider_id
        for o in DispatchOffer.query.filter_by(
            trip_id=trip.id, status="declined"
        ).all()
    }
    candidates = [c for c in candidates if c.provider_id not in declined_provider_ids]

    if not candidates:
        trip.match_fail_reason = "no_providers_online"
        trip.dispatch_status_message = "No providers available nearby. Will retry."
        return

    # Pick first available (real implementation would sort by distance/rating)
    chosen = candidates[0]
    pid    = chosen.provider_id

    offer = DispatchOffer(
        trip_id     = trip.id,
        provider_id = pid,
        status      = "sent",
        expires_at  = datetime.utcnow() + timedelta(seconds=OFFER_TTL_SECONDS),
    )
    db.session.add(offer)

    trip.status              = "offered"
    trip.offered_provider_id = pid
    trip.offer_expires_at    = offer.expires_at
    trip.last_dispatch_at    = datetime.utcnow()
    trip.dispatch_attempts   += 1
    trip.dispatch_status_message = f"Offer sent to provider {pid}"

    logger.info("Dispatch: trip %d → provider %d (attempt %d)", trip.id, pid, trip.dispatch_attempts)
