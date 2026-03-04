"""
SwiftFix — Dispute Resolution Routes (FIX-14)

Customer and provider can raise disputes on service requests.
Admins can view, update status, issue refunds, and resolve disputes.

Endpoints:
  POST   /api/disputes/                      — customer raises a dispute
  GET    /api/disputes/my                    — list my disputes (customer)
  GET    /api/disputes/<id>                  — get dispute details
  GET    /api/admin/disputes                 — admin: list all disputes
  GET    /api/admin/disputes/open            — admin: open disputes queue
  POST   /api/admin/disputes/<id>/review     — admin: mark under review
  POST   /api/admin/disputes/<id>/resolve    — admin: resolve with optional refund
  POST   /api/admin/disputes/<id>/dismiss    — admin: dismiss dispute
"""
from flask import Blueprint, request, jsonify, g
from datetime import datetime
from sqlalchemy import desc

from backend.models import db
from backend.models.dispute import Dispute
from backend.models.service_request import ServiceRequest
from backend.middleware.auth import require_auth
from backend.routes.admin import require_admin_auth

disputes_bp = Blueprint('disputes', __name__)

VALID_CATEGORIES = {'quality', 'no_show', 'overcharge', 'payment', 'damage', 'other'}


# ─── Customer: raise a dispute ───────────────────────────────────────────────

@disputes_bp.route('/', methods=['POST'])
@require_auth
def raise_dispute():
    """Customer raises a dispute on a service request."""
    data               = request.get_json() or {}
    service_request_id = data.get('service_request_id')
    category           = data.get('category', 'other')
    description        = data.get('description', '').strip()

    if not service_request_id:
        return jsonify({'error': 'service_request_id is required'}), 400
    if not description:
        return jsonify({'error': 'description is required'}), 400
    if category not in VALID_CATEGORIES:
        return jsonify({'error': f'category must be one of: {", ".join(VALID_CATEGORIES)}'}), 400

    sr = ServiceRequest.query.get(service_request_id)
    if not sr:
        return jsonify({'error': 'Service request not found'}), 404
    if sr.user_id != g.user_id:
        return jsonify({'error': 'Access denied'}), 403

    # Prevent duplicate open disputes on same request
    existing = Dispute.query.filter_by(
        service_request_id=service_request_id,
        raised_by_user_id=g.user_id,
        status='open'
    ).first()
    if existing:
        return jsonify({'error': 'An open dispute already exists for this booking', 'dispute': existing.to_dict()}), 409

    dispute = Dispute(
        service_request_id=service_request_id,
        raised_by_user_id=g.user_id,
        category=category,
        description=description,
        status='open'
    )
    db.session.add(dispute)
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to raise dispute'}), 500

    return jsonify({
        'message': 'Dispute raised. Our team will review it within 2 business days.',
        'dispute': dispute.to_dict()
    }), 201


@disputes_bp.route('/my', methods=['GET'])
@require_auth
def my_disputes():
    """List disputes raised by the current user."""
    disputes = Dispute.query.filter_by(
        raised_by_user_id=g.user_id
    ).order_by(desc(Dispute.created_at)).all()

    return jsonify({'disputes': [d.to_dict() for d in disputes]}), 200


@disputes_bp.route('/<int:dispute_id>', methods=['GET'])
@require_auth
def get_dispute(dispute_id):
    """Get a single dispute — accessible by the raising user or admin."""
    dispute = Dispute.query.get(dispute_id)
    if not dispute:
        return jsonify({'error': 'Dispute not found'}), 404
    if dispute.raised_by_user_id != g.user_id:
        return jsonify({'error': 'Access denied'}), 403
    return jsonify({'dispute': dispute.to_dict()}), 200


# ─── Admin: dispute management ────────────────────────────────────────────────

@disputes_bp.route('/admin/disputes', methods=['GET'])
@require_admin_auth
def admin_list_disputes():
    """Admin: list all disputes with optional status filter."""
    status   = request.args.get('status')
    try:
        page     = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 50))
    except (TypeError, ValueError):
        return jsonify({'error': 'page and per_page must be integers'}), 400

    query = Dispute.query
    if status:
        query = query.filter_by(status=status)

    pagination = query.order_by(desc(Dispute.created_at)).paginate(
        page=page, per_page=per_page, error_out=False
    )

    return jsonify({
        'disputes':     [d.to_dict() for d in pagination.items],
        'total':        pagination.total,
        'pages':        pagination.pages,
        'current_page': page,
        'open_count':   Dispute.query.filter_by(status='open').count(),
    }), 200


@disputes_bp.route('/admin/disputes/open', methods=['GET'])
@require_admin_auth
def admin_open_disputes():
    """Admin: open disputes queue — highest priority."""
    disputes = Dispute.query.filter_by(status='open').order_by(Dispute.created_at).all()
    return jsonify({'disputes': [d.to_dict() for d in disputes], 'count': len(disputes)}), 200


@disputes_bp.route('/admin/disputes/<int:dispute_id>/review', methods=['POST'])
@require_admin_auth
def admin_review_dispute(dispute_id):
    """Admin: mark dispute as under review."""
    dispute = Dispute.query.get(dispute_id)
    if not dispute:
        return jsonify({'error': 'Dispute not found'}), 404
    dispute.status = 'under_review'
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to update dispute'}), 500
    return jsonify({'message': 'Dispute marked as under review', 'dispute': dispute.to_dict()}), 200


@disputes_bp.route('/admin/disputes/<int:dispute_id>/resolve', methods=['POST'])
@require_admin_auth
def admin_resolve_dispute(dispute_id):
    """Admin: resolve a dispute, optionally issuing a partial Stripe refund."""
    dispute = Dispute.query.get(dispute_id)
    if not dispute:
        return jsonify({'error': 'Dispute not found'}), 404

    data         = request.get_json() or {}
    resolution   = data.get('resolution', '').strip()
    refund_amount = data.get('refund_amount')  # PHP amount, optional

    if not resolution:
        return jsonify({'error': 'resolution text is required'}), 400

    # Optionally issue a partial Stripe refund
    refund_info = None
    if refund_amount:
        try:
            import stripe, os
            stripe.api_key = os.getenv('STRIPE_SECRET_KEY')
            sr = ServiceRequest.query.get(dispute.service_request_id)
            if sr and sr.transaction_id and stripe.api_key:
                refund = stripe.Refund.create(
                    payment_intent=sr.transaction_id,
                    amount=int(float(refund_amount) * 100),
                    metadata={
                        'dispute_id':          str(dispute.id),
                        'service_request_id':  str(sr.id),
                    }
                )
                refund_info = {'refund_id': refund.id, 'amount': refund_amount}
        except Exception as e:
            import logging
            logging.getLogger(__name__).error(f'Refund for dispute {dispute.id} failed: {e}')
            return jsonify({'error': 'Refund failed — dispute not resolved yet'}), 400

    dispute.status            = 'resolved'
    dispute.resolution        = resolution
    dispute.refund_amount     = refund_amount
    dispute.resolved_by_admin = getattr(g, 'user_email', 'admin')
    dispute.resolved_at       = datetime.utcnow()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to resolve dispute'}), 500

    resp = {'message': 'Dispute resolved', 'dispute': dispute.to_dict()}
    if refund_info:
        resp['refund'] = refund_info
    return jsonify(resp), 200


@disputes_bp.route('/admin/disputes/<int:dispute_id>/dismiss', methods=['POST'])
@require_admin_auth
def admin_dismiss_dispute(dispute_id):
    """Admin: dismiss a dispute (no action needed)."""
    dispute = Dispute.query.get(dispute_id)
    if not dispute:
        return jsonify({'error': 'Dispute not found'}), 404

    data = request.get_json() or {}
    reason = data.get('reason', 'Dispute dismissed by admin.')

    dispute.status            = 'dismissed'
    dispute.resolution        = reason
    dispute.resolved_by_admin = getattr(g, 'user_email', 'admin')
    dispute.resolved_at       = datetime.utcnow()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to dismiss dispute'}), 500

    return jsonify({'message': 'Dispute dismissed', 'dispute': dispute.to_dict()}), 200
