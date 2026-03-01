"""
Transaction Routes
Version: 1.0.0

Handles transactions (bookings, orders, purchases, hires) based on marketplace type.
"""

from flask import Blueprint, request, jsonify, g
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import datetime, timedelta
import secrets

from app.models.marketplace_models import db, Transaction, TransactionStatus, PaymentStatus, User, Listing
from app.config.marketplace_config import marketplace_config
from app.middleware.tenant_middleware import require_tenant

bp = Blueprint('transactions', __name__)


def generate_transaction_number():
    """Generate unique transaction number"""
    prefix = marketplace_config.marketplace_type.value[:3].upper()
    timestamp = datetime.utcnow().strftime('%Y%m%d%H%M%S')
    random = secrets.token_hex(4)
    return f"{prefix}-{timestamp}-{random}"


def calculate_fees(subtotal):
    """Calculate platform fees"""
    platform_fee = subtotal * marketplace_config.commission_rate
    service_fee = subtotal * 0.03  # 3% service fee
    tax = subtotal * 0.08  # 8% tax (adjust based on location)
    return platform_fee, service_fee, tax


@bp.route('', methods=['POST'])
@jwt_required()
def create_transaction():
    """
    Create a new transaction
    
    Body:
    {
        "listing_id": 1,
        "scheduled_date": "2025-10-15",
        "scheduled_time": "14:00",
        "duration_minutes": 120,
        "service_address": "123 Main St",
        "service_city": "New York",
        "service_state": "NY",
        "service_zip": "10001",
        "customer_notes": "Special requirements",
        "tip": 10.00
    }
    """
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        data = request.get_json()
        
        # Validate listing
        listing = Listing.query.get(data.get('listing_id'))
        if not listing:
            return jsonify({'error': 'Listing not found'}), 404
        
        if not listing.is_available:
            return jsonify({'error': 'Listing not available'}), 400
        
        # Can't book your own listing
        if listing.provider_id == user_id:
            return jsonify({'error': 'Cannot book your own listing'}), 400
        
        # Calculate pricing
        duration = data.get('duration_minutes', listing.min_booking_duration or 60)
        
        if listing.price_type == 'hourly':
            subtotal = listing.price * (duration / 60.0)
        elif listing.price_type == 'daily':
            subtotal = listing.price * (duration / (60.0 * 24))
        else:
            subtotal = listing.price
        
        platform_fee, service_fee, tax = calculate_fees(subtotal)
        tip = float(data.get('tip', 0))
        total = subtotal + platform_fee + service_fee + tax + tip
        
        # Calculate provider payout (subtotal - platform_fee)
        provider_payout = subtotal - platform_fee
        
        # Create transaction
        transaction = Transaction(
            transaction_number=generate_transaction_number(),
            customer_id=user_id,
            provider_id=listing.provider_id,
            listing_id=listing.id,
            status=TransactionStatus.PENDING,
            payment_status=PaymentStatus.PENDING,
            scheduled_date=datetime.strptime(data['scheduled_date'], '%Y-%m-%d').date() if data.get('scheduled_date') else None,
            scheduled_datetime=datetime.strptime(f"{data['scheduled_date']} {data['scheduled_time']}", '%Y-%m-%d %H:%M') if data.get('scheduled_date') and data.get('scheduled_time') else None,
            duration_minutes=duration,
            service_address=data.get('service_address'),
            service_city=data.get('service_city'),
            service_state=data.get('service_state'),
            service_zip=data.get('service_zip'),
            latitude=data.get('latitude'),
            longitude=data.get('longitude'),
            subtotal=subtotal,
            platform_fee=platform_fee,
            service_fee=service_fee,
            tax=tax,
            tip=tip,
            total=total,
            currency=listing.currency,
            provider_payout=provider_payout,
            customer_notes=data.get('customer_notes'),
            special_requirements=data.get('special_requirements')
        )
        
        # Calculate end time if scheduled
        if transaction.scheduled_datetime:
            transaction.end_datetime = transaction.scheduled_datetime + timedelta(minutes=duration)
        
        # If instant booking is enabled, auto-confirm
        if listing.instant_booking_enabled:
            transaction.status = TransactionStatus.CONFIRMED
        
        db.session.add(transaction)
        
        # Update listing stats
        listing.bookings_count += 1
        
        db.session.commit()
        
        return jsonify({
            'message': 'Transaction created successfully',
            'transaction': transaction.to_dict(include_users=True),
            'payment_required': True
        }), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to create transaction', 'message': str(e)}), 500


@bp.route('/<int:transaction_id>', methods=['GET'])
@jwt_required()
def get_transaction(transaction_id):
    """Get single transaction"""
    try:
        user_id = get_jwt_identity()
        transaction = Transaction.query.get(transaction_id)
        
        if not transaction:
            return jsonify({'error': 'Transaction not found'}), 404
        
        # Check authorization
        if transaction.customer_id != user_id and transaction.provider_id != user_id:
            user = User.query.get(user_id)
            if user.role.name != 'ADMIN':
                return jsonify({'error': 'Not authorized'}), 403
        
        return jsonify(transaction.to_dict(include_users=True)), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to fetch transaction', 'message': str(e)}), 500


@bp.route('/my-transactions', methods=['GET'])
@jwt_required()
def get_my_transactions():
    """
    Get user's transactions
    
    Query params:
    - role: 'customer' or 'provider' (default: both)
    - status: Filter by status
    """
    try:
        user_id = get_jwt_identity()
        role = request.args.get('role', 'all')
        status = request.args.get('status')
        
        query = Transaction.query
        
        if role == 'customer':
            query = query.filter_by(customer_id=user_id)
        elif role == 'provider':
            query = query.filter_by(provider_id=user_id)
        else:
            query = query.filter(
                (Transaction.customer_id == user_id) | (Transaction.provider_id == user_id)
            )
        
        if status:
            query = query.filter_by(status=TransactionStatus[status.upper()])
        
        transactions = query.order_by(Transaction.created_at.desc()).all()
        
        return jsonify({
            'transactions': [t.to_dict(include_users=True) for t in transactions]
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to fetch transactions', 'message': str(e)}), 500


@bp.route('/<int:transaction_id>/confirm', methods=['POST'])
@jwt_required()
def confirm_transaction(transaction_id):
    """Confirm transaction (provider)"""
    try:
        user_id = get_jwt_identity()
        transaction = Transaction.query.get(transaction_id)
        
        if not transaction:
            return jsonify({'error': 'Transaction not found'}), 404
        
        if transaction.provider_id != user_id:
            return jsonify({'error': 'Only provider can confirm'}), 403
        
        if transaction.status != TransactionStatus.PENDING:
            return jsonify({'error': 'Transaction not in pending state'}), 400
        
        transaction.status = TransactionStatus.CONFIRMED
        db.session.commit()
        
        return jsonify({
            'message': 'Transaction confirmed',
            'transaction': transaction.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to confirm transaction', 'message': str(e)}), 500


@bp.route('/<int:transaction_id>/start', methods=['POST'])
@jwt_required()
def start_transaction(transaction_id):
    """Start transaction (provider)"""
    try:
        user_id = get_jwt_identity()
        transaction = Transaction.query.get(transaction_id)
        
        if not transaction:
            return jsonify({'error': 'Transaction not found'}), 404
        
        if transaction.provider_id != user_id:
            return jsonify({'error': 'Only provider can start service'}), 403
        
        transaction.status = TransactionStatus.IN_PROGRESS
        transaction.started_at = datetime.utcnow()
        db.session.commit()
        
        return jsonify({
            'message': 'Transaction started',
            'transaction': transaction.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to start transaction', 'message': str(e)}), 500


@bp.route('/<int:transaction_id>/complete', methods=['POST'])
@jwt_required()
def complete_transaction(transaction_id):
    """Complete transaction (provider)"""
    try:
        user_id = get_jwt_identity()
        transaction = Transaction.query.get(transaction_id)
        
        if not transaction:
            return jsonify({'error': 'Transaction not found'}), 404
        
        if transaction.provider_id != user_id:
            return jsonify({'error': 'Only provider can complete service'}), 403
        
        transaction.status = TransactionStatus.COMPLETED
        transaction.completed_at = datetime.utcnow()
        transaction.payment_status = PaymentStatus.CAPTURED
        
        # Update provider earnings
        provider = User.query.get(transaction.provider_id)
        provider.total_earned += transaction.provider_payout
        provider.total_transactions += 1
        
        # Update customer stats
        customer = User.query.get(transaction.customer_id)
        customer.total_spent += transaction.total
        customer.total_transactions += 1
        
        db.session.commit()
        
        return jsonify({
            'message': 'Transaction completed',
            'transaction': transaction.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to complete transaction', 'message': str(e)}), 500


@bp.route('/<int:transaction_id>/cancel', methods=['POST'])
@jwt_required()
def cancel_transaction(transaction_id):
    """
    Cancel transaction
    
    Body:
    {
        "reason": "Cancellation reason"
    }
    """
    try:
        user_id = get_jwt_identity()
        transaction = Transaction.query.get(transaction_id)
        
        if not transaction:
            return jsonify({'error': 'Transaction not found'}), 404
        
        # Only customer or provider can cancel
        if transaction.customer_id != user_id and transaction.provider_id != user_id:
            return jsonify({'error': 'Not authorized'}), 403
        
        if transaction.status in [TransactionStatus.COMPLETED, TransactionStatus.CANCELLED]:
            return jsonify({'error': 'Cannot cancel this transaction'}), 400
        
        data = request.get_json()
        
        transaction.status = TransactionStatus.CANCELLED
        transaction.cancelled_at = datetime.utcnow()
        transaction.cancelled_by_id = user_id
        transaction.cancellation_reason = data.get('reason')
        transaction.payment_status = PaymentStatus.REFUNDED
        
        db.session.commit()
        
        return jsonify({
            'message': 'Transaction cancelled',
            'transaction': transaction.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to cancel transaction', 'message': str(e)}), 500
