"""
SwiftFix v25.9.1 — Booking ↔ Inventory Workflow Routes

Connects the booking lifecycle (accept → in_progress → complete) to
real-time inventory stock movements.

Blueprint prefix: /api/inventory  (merged with existing inventory_bp prefix)
Registered separately as booking_inventory_bp to avoid circular imports.

Routes:
  GET  /booking-requirements                     list requirements by service type
  POST /booking-requirements                     add/update item requirement for a service type
  DELETE /booking-requirements/<id>              remove a requirement
  POST /bookings/<booking_id>/reserve            reserve items when booking accepted
  POST /bookings/<booking_id>/consume            finalise consumption at completion
  POST /bookings/<booking_id>/return             return unused reserved items
  GET  /bookings/<booking_id>/usage              get usage records for a booking
  GET  /bookings/usage/summary                   aggregate usage dashboard data
  POST /bookings/webhook/status-change           internal hook called by ServiceRequest transitions
"""

import logging
from datetime import datetime
from functools import wraps

from flask import Blueprint, request, jsonify, g
from backend.middleware.auth import require_auth

logger = logging.getLogger(__name__)

booking_inventory_bp = Blueprint(
    'booking_inventory', __name__, url_prefix='/api/inventory'
)

def _db():
    from extensions import db
    return db

def _items():
    from models.inventory import InventoryItem, InventoryTransaction
    return InventoryItem, InventoryTransaction

def _bi_models():
    from backend.models.booking_inventory import BookingItemRequirement, BookingInventoryUsage
    return BookingItemRequirement, BookingInventoryUsage

def _record_txn(db, item, qty, txn_type, ref_type, ref_id, ref_num, notes=''):
    """Create an InventoryTransaction and update item stock. Returns transaction."""
    from models.inventory import InventoryTransaction
    before = item.quantity_on_hand
    item.quantity_on_hand = round(before + qty, 4)
    txn = InventoryTransaction(
        item_id          = item.id,
        transaction_type = txn_type,
        quantity         = qty,
        quantity_before  = before,
        quantity_after   = item.quantity_on_hand,
        unit_cost        = item.unit_cost,
        reference_type   = ref_type,
        reference_id     = str(ref_id),
        reference_number = ref_num,
        notes            = notes,
    )
    db.session.add(txn)
    return txn


# ─── Requirements CRUD ────────────────────────────────────────────────────────

@booking_inventory_bp.route('/booking-requirements', methods=['GET'])
def list_requirements():
    """
    GET /api/inventory/booking-requirements?service_type=plumbing
    Returns all item requirements, optionally filtered by service_type.
    """
    try:
        BookingItemRequirement, _ = _bi_models()
        svc = request.args.get('service_type', '').strip()
        q = BookingItemRequirement.query
        if svc:
            q = q.filter_by(service_type=svc)
        reqs = q.order_by(BookingItemRequirement.service_type).all()

        # Group by service_type for convenient UI rendering
        grouped = {}
        for r in reqs:
            grouped.setdefault(r.service_type, []).append(r.to_dict())

        return jsonify({
            'requirements': [r.to_dict() for r in reqs],
            'grouped':      grouped,
            'total':        len(reqs),
        }), 200
    except Exception as e:
        logger.error('list_requirements error: %s', e)
        return jsonify({'error': 'Operation failed'}), 500


@booking_inventory_bp.route('/booking-requirements', methods=['POST'])
@require_auth
def upsert_requirement():
    """
    POST /api/inventory/booking-requirements
    Body: { service_type, item_id, quantity_needed, is_optional, notes }
    Creates or updates the requirement for that service_type+item_id pair.
    """
    try:
        BookingItemRequirement, _ = _bi_models()
        db = _db()
        data = request.get_json(silent=True) or {}

        svc     = (data.get('service_type') or '').strip()
        item_id = (data.get('item_id') or '').strip()
        try:
            qty = float(data.get('quantity_needed', 1))
        except (TypeError, ValueError):
            return jsonify({'error': 'quantity_needed must be a number'}), 400

        if not svc or not item_id:
            return jsonify({'error': 'service_type and item_id are required'}), 400
        if qty <= 0:
            return jsonify({'error': 'quantity_needed must be > 0'}), 400

        # Verify item exists
        InventoryItem, _ = _items()
        item = InventoryItem.query.get(item_id)
        if not item:
            return jsonify({'error': 'Inventory item not found'}), 404

        req = BookingItemRequirement.query.filter_by(
            service_type=svc, item_id=item_id
        ).first()

        if req:
            req.quantity_needed = qty
            req.is_optional     = data.get('is_optional', req.is_optional)
            req.notes           = data.get('notes', req.notes)
            req.updated_at      = datetime.utcnow()
            msg = 'Requirement updated'
        else:
            req = BookingItemRequirement(
                service_type    = svc,
                item_id         = item_id,
                quantity_needed = qty,
                is_optional     = bool(data.get('is_optional', False)),
                notes           = data.get('notes', ''),
            )
            db.session.add(req)
            msg = 'Requirement created'

        db.session.commit()
        return jsonify({'message': msg, 'requirement': req.to_dict()}), 200

    except Exception as e:
        _db().session.rollback()
        logger.error('upsert_requirement error: %s', e)
        return jsonify({'error': 'Operation failed'}), 500


@booking_inventory_bp.route('/booking-requirements/<req_id>', methods=['DELETE'])
@require_auth
def delete_requirement(req_id):
    try:
        BookingItemRequirement, _ = _bi_models()
        db = _db()
        req = BookingItemRequirement.query.get(req_id)
        if not req:
            return jsonify({'error': 'Not found'}), 404
        db.session.delete(req)
        db.session.commit()
        return jsonify({'message': 'Requirement removed'}), 200
    except Exception as e:
        _db().session.rollback()
        return jsonify({'error': 'Operation failed'}), 500


# ─── Booking lifecycle actions ─────────────────────────────────────────────────

@booking_inventory_bp.route('/bookings/<booking_id>/reserve', methods=['POST'])
@require_auth
def reserve_items(booking_id):
    """
    POST /api/inventory/bookings/<id>/reserve
    Called when a booking is accepted (status → 'accepted').
    Reserves stock for each required item:
      - increases quantity_reserved on InventoryItem
      - creates BookingInventoryUsage records (status='reserved')
    Body: { service_type, provider_id?, overrides: [{item_id, quantity}] }
    overrides let providers adjust quantities before job starts.
    """
    try:
        BookingItemRequirement, BookingInventoryUsage = _bi_models()
        InventoryItem, _ = _items()
        db = _db()
        data = request.get_json(silent=True) or {}
        svc  = (data.get('service_type') or '').strip()

        if not svc:
            return jsonify({'error': 'service_type required'}), 400

        # Build item list: template requirements + provider overrides
        reqs = BookingItemRequirement.query.filter_by(service_type=svc).all()
        try:
            overrides = {o['item_id']: float(o['quantity']) for o in data.get('overrides', []) if o.get('item_id')}
        except (TypeError, ValueError, KeyError):
            return jsonify({'error': 'overrides must contain item_id and numeric quantity'}), 400

        items_to_reserve = {}
        for r in reqs:
            qty = overrides.pop(r.item_id, r.quantity_needed)
            items_to_reserve[r.item_id] = {'qty': qty, 'optional': r.is_optional}
        # Provider may add extra items not in template
        for item_id, qty in overrides.items():
            items_to_reserve[item_id] = {'qty': qty, 'optional': True}

        if not items_to_reserve:
            return jsonify({'message': 'No items configured for this service type', 'usages': []}), 200

        usages      = []
        skipped     = []
        ref_num     = f'BK-{booking_id[:8].upper()}'

        for item_id, spec in items_to_reserve.items():
            item = InventoryItem.query.get(item_id)
            if not item or not item.is_active:
                skipped.append({'item_id': item_id, 'reason': 'item not found or inactive'})
                continue

            available = item.quantity_on_hand - item.quantity_reserved
            if available < spec['qty']:
                if not spec['optional']:
                    skipped.append({'item_id': item_id, 'item_name': item.name,
                                    'reason': f'insufficient stock ({available} available, {spec["qty"]} needed)'})
                    continue
                # optional — reserve whatever is available
                spec['qty'] = max(0, available)
                if spec['qty'] == 0:
                    continue

            # Reserve
            item.quantity_reserved = round(item.quantity_reserved + spec['qty'], 4)
            db.session.flush()

            usage = BookingInventoryUsage(
                booking_id        = str(booking_id),
                item_id           = item_id,
                quantity_reserved = spec['qty'],
                unit_cost         = item.unit_cost,
                status            = 'reserved',
                provider_id       = str(data.get('provider_id', '')),
                notes             = f'Reserved for {svc} booking',
            )
            db.session.add(usage)
            db.session.flush()
            usages.append(usage.to_dict())

        db.session.commit()
        return jsonify({
            'message':    f'{len(usages)} item(s) reserved',
            'booking_id': booking_id,
            'usages':     usages,
            'skipped':    skipped,
        }), 200

    except Exception as e:
        _db().session.rollback()
        logger.error('reserve_items error: %s', e)
        return jsonify({'error': 'Operation failed'}), 500


@booking_inventory_bp.route('/bookings/<booking_id>/consume', methods=['POST'])
@require_auth
def consume_items(booking_id):
    """
    POST /api/inventory/bookings/<id>/consume
    Called when booking is marked 'completed'.
    Finalises actual quantities used; releases leftover reserved stock.
    Body: { items: [{usage_id, quantity_consumed, notes}] }
    If items is omitted, consumes full reserved quantity for all usages.
    """
    try:
        _, BookingInventoryUsage = _bi_models()
        InventoryItem, _ = _items()
        db = _db()
        data = request.get_json(silent=True) or {}

        usages = BookingInventoryUsage.query.filter_by(
            booking_id=str(booking_id), status='reserved'
        ).all()

        if not usages:
            return jsonify({'message': 'No reserved items found for this booking', 'usages': []}), 200

        try:
            item_overrides = {o['usage_id']: float(o['quantity_consumed'])
                             for o in (data.get('items') or []) if o.get('usage_id') is not None}
        except (TypeError, ValueError, KeyError):
            return jsonify({'error': 'items must contain usage_id and numeric quantity_consumed'}), 400

        results    = []
        ref_num    = f'BK-{booking_id[:8].upper()}'

        for usage in usages:
            item = InventoryItem.query.get(usage.item_id)
            if not item:
                continue

            consumed = item_overrides.get(usage.id, usage.quantity_reserved)
            consumed = min(consumed, usage.quantity_reserved)   # cap at reserved
            returned = usage.quantity_reserved - consumed

            # Deduct consumed from on_hand; release reserved
            item.quantity_on_hand  = round(item.quantity_on_hand  - consumed, 4)
            item.quantity_reserved = round(item.quantity_reserved - usage.quantity_reserved, 4)

            # Create issue transaction
            if consumed > 0:
                txn = _record_txn(db, item, -consumed, 'issue',
                                  'service_request', booking_id, ref_num,
                                  notes=f'Consumed for booking {ref_num}')
                usage.consumption_txn_id = txn.id

            usage.quantity_consumed = consumed
            usage.quantity_returned = returned
            usage.total_cost        = round(consumed * usage.unit_cost, 2)
            usage.status            = 'consumed' if consumed > 0 else 'returned'
            usage.updated_at        = datetime.utcnow()

            db.session.flush()
            results.append(usage.to_dict())

        db.session.commit()
        total_cost = sum(u['total_cost'] for u in results)
        return jsonify({
            'message':    f'{len(results)} item(s) finalised',
            'booking_id': booking_id,
            'usages':     results,
            'total_material_cost': round(total_cost, 2),
        }), 200

    except Exception as e:
        _db().session.rollback()
        logger.error('consume_items error: %s', e)
        return jsonify({'error': 'Operation failed'}), 500


@booking_inventory_bp.route('/bookings/<booking_id>/return', methods=['POST'])
@require_auth
def return_items(booking_id):
    """
    POST /api/inventory/bookings/<id>/return
    Manually return reserved items (e.g. booking cancelled or items not used).
    Body: { usage_ids: [...], reason: "" }   (omit usage_ids to return all)
    """
    try:
        _, BookingInventoryUsage = _bi_models()
        InventoryItem, _ = _items()
        db = _db()
        data = request.get_json(silent=True) or {}
        usage_ids = data.get('usage_ids')

        q = BookingInventoryUsage.query.filter_by(
            booking_id=str(booking_id), status='reserved'
        )
        if usage_ids:
            q = q.filter(BookingInventoryUsage.id.in_(usage_ids))

        usages   = q.all()
        returned = []
        for usage in usages:
            item = InventoryItem.query.get(usage.item_id)
            if item:
                item.quantity_reserved = round(
                    item.quantity_reserved - usage.quantity_reserved, 4
                )
            usage.quantity_returned = usage.quantity_reserved
            usage.quantity_consumed = 0
            usage.status            = 'returned'
            usage.notes             = (usage.notes or '') + f' | Returned: {data.get("reason","")}'
            usage.updated_at        = datetime.utcnow()
            db.session.flush()
            returned.append(usage.to_dict())

        db.session.commit()
        return jsonify({
            'message':    f'{len(returned)} item(s) returned to stock',
            'booking_id': booking_id,
            'usages':     returned,
        }), 200

    except Exception as e:
        _db().session.rollback()
        return jsonify({'error': 'Operation failed'}), 500


@booking_inventory_bp.route('/bookings/<booking_id>/usage', methods=['GET'])
def get_booking_usage(booking_id):
    """GET all inventory usage records for a single booking."""
    try:
        _, BookingInventoryUsage = _bi_models()
        usages = BookingInventoryUsage.query.filter_by(
            booking_id=str(booking_id)
        ).order_by(BookingInventoryUsage.created_at).all()

        total_cost = sum(u.total_cost for u in usages)
        return jsonify({
            'booking_id':          booking_id,
            'usages':              [u.to_dict() for u in usages],
            'total_material_cost': round(total_cost, 2),
            'count':               len(usages),
        }), 200
    except Exception as e:
        return jsonify({'error': 'Operation failed'}), 500


@booking_inventory_bp.route('/bookings/usage/summary', methods=['GET'])
def usage_summary():
    """
    GET /api/inventory/bookings/usage/summary
    Aggregate stats: top consumed items, total material cost, bookings with
    highest material spend. Query params: days=30
    """
    try:
        _, BookingInventoryUsage = _bi_models()
        db = _db()
        from sqlalchemy import func

        try:
            days = int(request.args.get('days', 30))
        except (TypeError, ValueError):
            return jsonify({'error': 'days must be an integer'}), 400
        cutoff = datetime.utcnow() - __import__('datetime').timedelta(days=days)

        q = BookingInventoryUsage.query.filter(
            BookingInventoryUsage.created_at >= cutoff,
            BookingInventoryUsage.status == 'consumed',
        )
        usages = q.all()

        # Top items by quantity consumed
        item_totals = {}
        for u in usages:
            item_totals.setdefault(u.item_id, {
                'item_id':   u.item_id,
                'item_name': u.item.name if u.item else u.item_id,
                'item_sku':  u.item.sku  if u.item else '',
                'item_unit': u.item.unit if u.item else '',
                'total_qty': 0, 'total_cost': 0, 'booking_count': 0,
            })
            item_totals[u.item_id]['total_qty']     += u.quantity_consumed
            item_totals[u.item_id]['total_cost']    += u.total_cost
            item_totals[u.item_id]['booking_count'] += 1

        top_items = sorted(item_totals.values(), key=lambda x: x['total_qty'], reverse=True)[:10]

        # Top bookings by cost
        booking_costs = {}
        for u in usages:
            booking_costs.setdefault(u.booking_id, 0)
            booking_costs[u.booking_id] += u.total_cost
        top_bookings = [
            {'booking_id': k, 'total_cost': round(v, 2)}
            for k, v in sorted(booking_costs.items(), key=lambda x: -x[1])[:5]
        ]

        return jsonify({
            'period_days':       days,
            'total_usages':      len(usages),
            'unique_bookings':   len(booking_costs),
            'total_material_cost': round(sum(u.total_cost for u in usages), 2),
            'top_items':         top_items,
            'top_bookings_by_cost': top_bookings,
        }), 200

    except Exception as e:
        logger.error('usage_summary error: %s', e)
        return jsonify({'error': 'Operation failed'}), 500


# ─── Internal webhook — called by ServiceRequest lifecycle ────────────────────

@booking_inventory_bp.route('/bookings/webhook/status-change', methods=['POST'])
def booking_status_webhook():
    """
    POST /api/inventory/bookings/webhook/status-change
    Internal endpoint called by ServiceRequest transition methods.
    Body: { booking_id, booking_type, old_status, new_status, service_type, provider_id }

    Mapping:
      pending → accepted   : reserve items
      accepted → in_progress: no-op (items already reserved)
      * → completed        : consume items (full reserved qty)
      * → cancelled        : return all reserved items
    """
    data = request.get_json(silent=True) or {}
    booking_id   = str(data.get('booking_id', ''))
    new_status   = data.get('new_status', '')
    old_status   = data.get('old_status', '')
    service_type = data.get('service_type', '')
    provider_id  = data.get('provider_id', '')

    if not booking_id or not new_status:
        return jsonify({'error': 'booking_id and new_status required'}), 400

    with booking_inventory_bp.app.test_request_context():
        pass  # ensure app context available

    logger.info('Inventory webhook: booking %s %s→%s', booking_id, old_status, new_status)

    # Delegate to existing route logic via internal calls
    if new_status == 'accepted' and old_status == 'pending':
        # Trigger reservation
        from flask import current_app
        with current_app.test_client() as c:
            c.post(f'/api/inventory/bookings/{booking_id}/reserve',
                   json={'service_type': service_type, 'provider_id': provider_id},
                   content_type='application/json')

    elif new_status == 'completed':
        from flask import current_app
        with current_app.test_client() as c:
            c.post(f'/api/inventory/bookings/{booking_id}/consume',
                   json={},
                   content_type='application/json')

    elif new_status == 'cancelled':
        from flask import current_app
        with current_app.test_client() as c:
            c.post(f'/api/inventory/bookings/{booking_id}/return',
                   json={'reason': 'Booking cancelled'},
                   content_type='application/json')

    return jsonify({'message': f'Webhook processed: {new_status}'}), 200
