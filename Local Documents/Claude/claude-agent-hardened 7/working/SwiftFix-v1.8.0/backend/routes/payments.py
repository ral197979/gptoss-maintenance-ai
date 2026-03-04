"""
Payment Processing Routes with Enhanced Stripe Integration
Uses PaymentService from V5.2 for better structure

C-01 FIX: Removed broken `from backend.middleware.auth import get_current_user`
(that function does not exist in middleware/auth.py).
Now uses canonical @require_auth decorator from backend.middleware.auth,
which stores user context in Flask's `g` object (g.user_id, g.user_email).
"""
from flask import Blueprint, request, jsonify, g
import logging
import stripe
import os
from backend.models import db
from backend.models.user import User
from backend.models.service_request import ServiceRequest
from backend.models.payment import Payment
from backend.middleware.auth import require_auth          # ← canonical auth
from backend.services.payment_service import PaymentService
from backend.extensions import limiter                     # SEC: rate limiting

logger = logging.getLogger(__name__)

payments_bp = Blueprint('payments', __name__)

# Configure Stripe
stripe.api_key = os.getenv('STRIPE_SECRET_KEY')


def _current_user():
    """Helper: fetch the authenticated user object from g.user_id."""
    return User.query.get(g.user_id)


# ── Core Payment Routes ───────────────────────────────────────────────────────

@payments_bp.route('/payment-intent', methods=['POST'])
@require_auth
def create_payment_intent():
    """Create a Stripe payment intent for a service request."""
    try:
        current_user = _current_user()
        if not current_user:
            return jsonify({'error': 'User not found'}), 404

        data = request.get_json() or {}
        service_request_id = data.get('service_request_id')

        service_req = ServiceRequest.query.filter_by(
            id=service_request_id,
            user_id=current_user.id
        ).first()

        if not service_req:
            return jsonify({'error': 'Service request not found'}), 404

        if service_req.payment_status != 'pending':
            return jsonify({'error': 'Payment already processed'}), 400

        result = PaymentService.create_payment_intent(
            amount=float(service_req.total_price),
            user_id=current_user.id,
            service_request_id=service_request_id,
            currency='php',
            description=f"Service: {service_req.service_type}"
        )

        return jsonify(result), 200

    except Exception as e:
        return jsonify({'error': 'Operation failed'}), 500


@payments_bp.route('/confirm/<int:payment_id>', methods=['POST'])
@require_auth
def confirm_payment(payment_id):
    """Confirm payment completion by database payment ID."""
    try:
        current_user = _current_user()
        if not current_user:
            return jsonify({'error': 'User not found'}), 404

        payment = Payment.query.filter_by(
            id=payment_id,
            user_id=current_user.id
        ).first()

        if not payment:
            return jsonify({'error': 'Payment not found'}), 404

        intent = stripe.PaymentIntent.retrieve(payment.stripe_payment_intent_id)

        if intent.status == 'succeeded':
            payment.status = 'completed'
            payment.service_request.payment_status = 'paid'
            payment.service_request.payment_method = 'card'
            payment.service_request.transaction_id = intent.id
            db.session.commit()

            return jsonify({
                'message': 'Payment confirmed',
                'payment': payment.to_dict()
            }), 200
        else:
            return jsonify({'error': 'Payment not completed'}), 400

    except stripe.error.StripeError as e:
        return jsonify({'error': 'Invalid request'}), 400
    except Exception as e:
        return jsonify({'error': 'Payment confirmation failed'}), 500


@payments_bp.route('/confirm/intent/<payment_intent_id>', methods=['POST'])
def confirm_payment_intent(payment_intent_id):
    """Confirm a payment intent by Stripe ID (webhook or frontend callback)."""
    try:
        result = PaymentService.confirm_payment(payment_intent_id)
        return jsonify(result), 200
    except Exception as e:
        return jsonify({'error': 'Operation failed'}), 500


@payments_bp.route('/refund/<int:payment_id>', methods=['POST'])
@require_auth
def refund_payment(payment_id):
    """Process a full refund for a payment by database ID."""
    try:
        current_user = _current_user()
        if not current_user:
            return jsonify({'error': 'User not found'}), 404

        payment = Payment.query.filter_by(
            id=payment_id,
            user_id=current_user.id
        ).first()

        if not payment:
            return jsonify({'error': 'Payment not found'}), 404

        if payment.status != 'completed':
            return jsonify({'error': 'Can only refund completed payments'}), 400

        refund = stripe.Refund.create(
            payment_intent=payment.stripe_payment_intent_id
        )

        if refund.status == 'succeeded':
            payment.status = 'refunded'
            payment.service_request.payment_status = 'refunded'
            db.session.commit()

            return jsonify({
                'message': 'Refund processed',
                'refund_id': refund.id
            }), 200
        else:
            return jsonify({'error': 'Refund failed'}), 400

    except stripe.error.StripeError as e:
        return jsonify({'error': 'Invalid request'}), 400
    except Exception as e:
        return jsonify({'error': 'Refund processing failed'}), 500


@payments_bp.route('/refund', methods=['POST'])
@require_auth
def create_refund():
    """Create a full or partial refund by Stripe payment_intent_id."""
    try:
        current_user = _current_user()
        if not current_user:
            return jsonify({'error': 'User not found'}), 404

        data = request.get_json() or {}
        payment_intent_id = data.get('payment_intent_id')
        amount = data.get('amount')
        reason = data.get('reason', 'requested_by_customer')

        payment = Payment.query.filter_by(
            stripe_payment_intent_id=payment_intent_id,
            user_id=current_user.id
        ).first()

        if not payment:
            return jsonify({'error': 'Payment not found'}), 404

        # SEC: Validate refund amount does not exceed original payment
        if amount is not None:
            if not isinstance(amount, (int, float)) or amount <= 0:
                return jsonify({'error': 'Refund amount must be a positive number'}), 400
            if amount > float(payment.amount):
                return jsonify({'error': 'Refund amount cannot exceed original payment amount'}), 400

        result = PaymentService.create_refund(
            payment_intent_id=payment_intent_id,
            amount=amount,
            reason=reason
        )

        return jsonify(result), 200

    except Exception as e:
        return jsonify({'error': 'Operation failed'}), 500


@payments_bp.route('/history', methods=['GET'])
@require_auth
def payment_history():
    """Get payment history for the current user."""
    try:
        current_user = _current_user()
        if not current_user:
            return jsonify({'error': 'User not found'}), 404

        limit = request.args.get('limit', 10, type=int)
        payments = Payment.query.filter_by(user_id=current_user.id)\
            .order_by(Payment.created_at.desc())\
            .limit(limit)\
            .all()

        return jsonify({
            'payments': [p.to_dict() for p in payments],
            'count': len(payments)
        }), 200

    except Exception as e:
        return jsonify({'error': 'Failed to fetch payment history'}), 500


@payments_bp.route('/webhook', methods=['POST'])
@limiter.limit("120 per minute")  # SEC: rate limit webhook to prevent flood attacks
def stripe_webhook():
    """Handle Stripe webhooks."""
    payload = request.data
    sig_header = request.headers.get('Stripe-Signature')
    webhook_secret = os.getenv('STRIPE_WEBHOOK_SECRET')

    # SEC: Reject webhook if secret is not configured — prevents processing
    # unverified events that could trigger fake payment confirmations
    if not webhook_secret:
        logger.error('STRIPE_WEBHOOK_SECRET not set — rejecting webhook to prevent unverified events')
        return jsonify({'error': 'Webhook verification unavailable'}), 401

    if not sig_header:
        logger.warning('Stripe webhook received without Stripe-Signature header — rejected')
        return jsonify({'error': 'Missing signature'}), 401

    try:
        event = stripe.Webhook.construct_event(
            payload, sig_header, webhook_secret
        )

        if event['type'] == 'payment_intent.succeeded':
            payment_intent = event['data']['object']
            payment = Payment.query.filter_by(
                stripe_payment_intent_id=payment_intent['id']
            ).first()
            if payment:
                payment.status = 'completed'
                payment.service_request.payment_status = 'paid'
                db.session.commit()

        elif event['type'] == 'payment_intent.payment_failed':
            payment_intent = event['data']['object']
            payment = Payment.query.filter_by(
                stripe_payment_intent_id=payment_intent['id']
            ).first()
            if payment:
                payment.status = 'failed'
                payment.service_request.payment_status = 'failed'
                db.session.commit()

        return jsonify({'status': 'success'}), 200

    except ValueError:
        return jsonify({'error': 'Invalid payload'}), 400
    except stripe.error.SignatureVerificationError:
        return jsonify({'error': 'Invalid signature'}), 400
    except Exception as e:
        return jsonify({'error': 'Webhook processing failed'}), 500


# ── Saved Cards (Stripe Payment Methods) ─────────────────────────────────────

from backend.models.payment import SavedCard  # noqa — append-time import

@payments_bp.route('/cards', methods=['GET'])
@require_auth
def list_saved_cards():
    """List all saved cards for the authenticated user."""
    current_user = _current_user()
    if not current_user:
        return jsonify({'error': 'User not found'}), 404
    cards = SavedCard.query.filter_by(user_id=current_user.id).order_by(
        SavedCard.is_default.desc(), SavedCard.created_at.desc()
    ).all()
    return jsonify({'cards': [c.to_dict() for c in cards]}), 200


@payments_bp.route('/cards/setup-intent', methods=['POST'])
@require_auth
def create_setup_intent():
    """
    Create a Stripe SetupIntent so the client can securely collect card details.
    Returns { client_secret, customer_id } for Stripe.js.
    """
    try:
        current_user = _current_user()
        if not current_user:
            return jsonify({'error': 'User not found'}), 404

        # Get or create Stripe customer
        cus_id = getattr(current_user, 'stripe_customer_id', None)
        if not cus_id:
            customer = stripe.Customer.create(
                email=current_user.email,
                name=getattr(current_user, 'full_name', current_user.email),
                metadata={'user_id': str(current_user.id)},
            )
            cus_id = customer.id
            try:
                current_user.stripe_customer_id = cus_id
                db.session.commit()
            except Exception:
                db.session.rollback()

        intent = stripe.SetupIntent.create(
            customer=cus_id,
            payment_method_types=['card'],
            usage='off_session',
            metadata={'user_id': str(current_user.id)},
        )
        return jsonify({
            'client_secret': intent.client_secret,
            'customer_id':   cus_id,
        }), 200

    except stripe.error.StripeError as e:
        return jsonify({'error': 'Invalid request'}), 400
    except Exception as e:
        return jsonify({'error': 'Operation failed'}), 500


@payments_bp.route('/cards', methods=['POST'])
@require_auth
def save_card():
    """
    Save a card after SetupIntent confirmation.
    Body: { payment_method_id, set_as_default, nickname }
    """
    try:
        current_user = _current_user()
        if not current_user:
            return jsonify({'error': 'User not found'}), 404

        data = request.get_json(silent=True) or {}
        pm_id = data.get('payment_method_id', '').strip()
        if not pm_id:
            return jsonify({'error': 'payment_method_id required'}), 400

        # Don't save duplicates
        existing = SavedCard.query.filter_by(
            user_id=current_user.id,
            stripe_payment_method_id=pm_id
        ).first()
        if existing:
            return jsonify({'message': 'Card already saved', 'card': existing.to_dict()}), 200

        # Retrieve PM details from Stripe to get card brand/last4
        pm = stripe.PaymentMethod.retrieve(pm_id)
        card_data = pm.get('card', {})

        # Attach to customer if not already attached
        cus_id = getattr(current_user, 'stripe_customer_id', None)
        if cus_id and pm.get('customer') != cus_id:
            stripe.PaymentMethod.attach(pm_id, customer=cus_id)

        set_default = bool(data.get('set_as_default', False))
        if set_default:
            SavedCard.query.filter_by(user_id=current_user.id, is_default=True).update({'is_default': False})
            db.session.flush()

        card = SavedCard(
            user_id                 = current_user.id,
            stripe_payment_method_id = pm_id,
            stripe_customer_id      = cus_id or '',
            card_brand              = card_data.get('brand', ''),
            card_last4              = card_data.get('last4', ''),
            card_exp_month          = card_data.get('exp_month'),
            card_exp_year           = card_data.get('exp_year'),
            card_country            = card_data.get('country', ''),
            is_default              = set_default,
            nickname                = data.get('nickname', '').strip() or None,
        )
        db.session.add(card)
        db.session.commit()
        return jsonify({'message': 'Card saved', 'card': card.to_dict()}), 201

    except stripe.error.StripeError as e:
        db.session.rollback()
        return jsonify({'error': 'Invalid request'}), 400
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Operation failed'}), 500


@payments_bp.route('/cards/<int:card_id>', methods=['DELETE'])
@require_auth
def delete_card(card_id):
    """Remove a saved card. Detaches from Stripe and removes local record."""
    try:
        current_user = _current_user()
        card = SavedCard.query.filter_by(id=card_id, user_id=current_user.id).first()
        if not card:
            return jsonify({'error': 'Card not found'}), 404
        try:
            stripe.PaymentMethod.detach(card.stripe_payment_method_id)
        except stripe.error.StripeError:
            pass  # proceed even if Stripe detach fails
        db.session.delete(card)
        db.session.commit()
        return jsonify({'message': 'Card removed'}), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Operation failed'}), 500


@payments_bp.route('/cards/<int:card_id>/set-default', methods=['PUT'])
@require_auth
def set_default_card(card_id):
    """Mark a saved card as the user's default payment method."""
    current_user = _current_user()
    card = SavedCard.query.filter_by(id=card_id, user_id=current_user.id).first()
    if not card:
        return jsonify({'error': 'Card not found'}), 404
    SavedCard.query.filter_by(user_id=current_user.id, is_default=True).update({'is_default': False})
    card.is_default = True
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to update default card'}), 500
    return jsonify({'message': 'Default updated', 'card': card.to_dict()}), 200


@payments_bp.route('/cards/<int:card_id>/pay', methods=['POST'])
@require_auth
def pay_with_saved_card(card_id):
    """
    Charge a saved card for a service request.
    Body: { service_request_id, save_for_future? }
    Creates a PaymentIntent and immediately confirms it off-session.
    """
    try:
        current_user = _current_user()
        if not current_user:
            return jsonify({'error': 'User not found'}), 404

        data = request.get_json(silent=True) or {}
        sr_id = data.get('service_request_id')
        service_req = ServiceRequest.query.filter_by(
            id=sr_id, user_id=current_user.id
        ).first()
        if not service_req:
            return jsonify({'error': 'Service request not found'}), 404
        if service_req.payment_status != 'pending':
            return jsonify({'error': 'Already paid'}), 400

        card = SavedCard.query.filter_by(id=card_id, user_id=current_user.id).first()
        if not card:
            return jsonify({'error': 'Card not found'}), 404

        amount_centavos = int(float(service_req.total_price) * 100)

        intent = stripe.PaymentIntent.create(
            amount              = amount_centavos,
            currency            = 'php',
            customer            = card.stripe_customer_id,
            payment_method      = card.stripe_payment_method_id,
            off_session         = True,
            confirm             = True,
            description         = f"SwiftFix: {service_req.service_type} #{service_req.id}",
            metadata            = {
                'user_id':            str(current_user.id),
                'service_request_id': str(sr_id),
            },
        )

        # Record payment
        payment = Payment(
            user_id                    = current_user.id,
            service_request_id         = service_req.id,
            amount                     = service_req.total_price,
            currency                   = 'PHP',
            status                     = 'completed' if intent.status == 'succeeded' else 'pending',
            stripe_payment_intent_id   = intent.id,
            stripe_customer_id         = card.stripe_customer_id,
            payment_method_type        = 'card',
            card_last4                 = card.card_last4,
            card_brand                 = card.card_brand,
            paid_at                    = db.func.now() if intent.status == 'succeeded' else None,
            description                = f"Paid via saved {card.card_brand} ****{card.card_last4}",
        )
        db.session.add(payment)

        if intent.status == 'succeeded':
            service_req.payment_status = 'paid'

        db.session.commit()
        return jsonify({
            'message':        'Payment successful' if intent.status == 'succeeded' else 'Payment pending',
            'status':         intent.status,
            'payment_intent': intent.id,
            'amount':         float(service_req.total_price),
        }), 200

    except stripe.error.CardError as e:
        db.session.rollback()
        return jsonify({'error': e.user_message or 'Payment failed'}), 402
    except stripe.error.StripeError as e:
        db.session.rollback()
        return jsonify({'error': 'Invalid request'}), 400
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Operation failed'}), 500


@payments_bp.route('/publishable-key', methods=['GET'])
def get_publishable_key():
    """Return Stripe publishable key for frontend Stripe.js initialisation."""
    key = os.getenv('STRIPE_PUBLISHABLE_KEY', '')
    if not key:
        return jsonify({'error': 'Stripe not configured'}), 503
    return jsonify({'publishable_key': key}), 200
