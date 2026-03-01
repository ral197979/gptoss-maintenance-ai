"""
Stripe Connect Routes - Coach Payout Management
CoachConnect v6.0.0

Handles Stripe Connect onboarding and payouts
"""

from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
from app import db
from app.models.marketplace_models import User
from app.models.stripe_account import StripeAccount
from app.services.stripe_connect_service import StripeConnectService
from datetime import datetime

stripe_connect_bp = Blueprint('stripe_connect', __name__, url_prefix='/api/stripe')


@stripe_connect_bp.route('/onboard', methods=['POST'])
@jwt_required()
def start_onboarding():
    """Start Stripe Connect onboarding"""
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        # Check if user is a coach
        if user.role != 'coach':
            return jsonify({'error': 'Only coaches can connect Stripe accounts'}), 403
        
        # Check if already has account
        existing_account = StripeAccount.query.filter_by(user_id=user_id).first()
        
        if existing_account:
            # Return existing account info
            return jsonify({
                'stripe_account': existing_account.to_dict(),
                'onboarding_required': not existing_account.is_fully_onboarded()
            }), 200
        
        data = request.get_json() or {}
        
        # Create Stripe Connect account
        account_data = StripeConnectService.create_connect_account(
            email=user.email,
            country=data.get('country', 'US')
        )
        
        # Save to database
        stripe_account = StripeAccount(
            user_id=user_id,
            stripe_account_id=account_data['account_id'],
            stripe_account_type=account_data['account_type'],
            email=account_data['email'],
            country=account_data['country'],
            account_status='pending'
        )
        
        db.session.add(stripe_account)
        db.session.commit()
        
        return jsonify({
            'message': 'Stripe account created successfully',
            'stripe_account': stripe_account.to_dict()
        }), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@stripe_connect_bp.route('/onboarding-link', methods=['GET'])
@jwt_required()
def get_onboarding_link():
    """Get Stripe onboarding link"""
    try:
        user_id = get_jwt_identity()
        
        stripe_account = StripeAccount.query.filter_by(user_id=user_id).first()
        if not stripe_account:
            return jsonify({'error': 'Stripe account not found'}), 404
        
        # Create onboarding link
        link_data = StripeConnectService.create_account_link(
            account_id=stripe_account.stripe_account_id,
            refresh_url=request.host_url + 'stripe/onboarding/refresh',
            return_url=request.host_url + 'stripe/onboarding/complete'
        )
        
        return jsonify(link_data), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@stripe_connect_bp.route('/dashboard-link', methods=['GET'])
@jwt_required()
def get_dashboard_link():
    """Get Stripe Express Dashboard link"""
    try:
        user_id = get_jwt_identity()
        
        stripe_account = StripeAccount.query.filter_by(user_id=user_id).first()
        if not stripe_account:
            return jsonify({'error': 'Stripe account not found'}), 404
        
        # Create dashboard login link
        link_data = StripeConnectService.create_login_link(stripe_account.stripe_account_id)
        
        return jsonify(link_data), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@stripe_connect_bp.route('/account', methods=['GET'])
@jwt_required()
def get_account():
    """Get Stripe account details"""
    try:
        user_id = get_jwt_identity()
        
        stripe_account = StripeAccount.query.filter_by(user_id=user_id).first()
        if not stripe_account:
            return jsonify({'account': None}), 200
        
        # Refresh account details from Stripe
        account_data = StripeConnectService.get_account(stripe_account.stripe_account_id)
        
        # Update database
        stripe_account.charges_enabled = account_data['charges_enabled']
        stripe_account.payouts_enabled = account_data['payouts_enabled']
        stripe_account.details_submitted = account_data['details_submitted']
        
        if stripe_account.is_fully_onboarded():
            stripe_account.account_status = 'active'
        
        db.session.commit()
        
        return jsonify({
            'account': stripe_account.to_dict(),
            'stripe_data': account_data
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@stripe_connect_bp.route('/balance', methods=['GET'])
@jwt_required()
def get_balance():
    """Get account balance"""
    try:
        user_id = get_jwt_identity()
        
        stripe_account = StripeAccount.query.filter_by(user_id=user_id).first()
        if not stripe_account:
            return jsonify({'error': 'Stripe account not found'}), 404
        
        balance = StripeConnectService.get_balance(stripe_account.stripe_account_id)
        
        return jsonify(balance), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@stripe_connect_bp.route('/payouts', methods=['GET'])
@jwt_required()
def list_payouts():
    """List recent payouts"""
    try:
        user_id = get_jwt_identity()
        
        stripe_account = StripeAccount.query.filter_by(user_id=user_id).first()
        if not stripe_account:
            return jsonify({'error': 'Stripe account not found'}), 404
        
        limit = request.args.get('limit', 10, type=int)
        payouts = StripeConnectService.list_payouts(stripe_account.stripe_account_id, limit)
        
        return jsonify({'payouts': payouts}), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@stripe_connect_bp.route('/stats', methods=['GET'])
@jwt_required()
def get_earnings_stats():
    """Get earnings statistics"""
    try:
        user_id = get_jwt_identity()
        
        stripe_account = StripeAccount.query.filter_by(user_id=user_id).first()
        if not stripe_account:
            return jsonify({'error': 'Stripe account not found'}), 404
        
        # Get balance
        balance = StripeConnectService.get_balance(stripe_account.stripe_account_id)
        
        # Get recent payouts
        payouts = StripeConnectService.list_payouts(stripe_account.stripe_account_id, 100)
        
        # Calculate stats
        total_paid_out = sum(p['amount'] for p in payouts if p['status'] == 'paid')
        pending_payouts = sum(p['amount'] for p in payouts if p['status'] == 'pending')
        
        available_balance = sum(b['amount'] for b in balance['available'])
        pending_balance = sum(b['amount'] for b in balance['pending'])
        
        return jsonify({
            'total_paid_out': total_paid_out / 100,  # Convert to dollars
            'pending_payouts': pending_payouts / 100,
            'available_balance': available_balance / 100,
            'pending_balance': pending_balance / 100,
            'total_payouts_count': len(payouts),
            'currency': stripe_account.currency
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
