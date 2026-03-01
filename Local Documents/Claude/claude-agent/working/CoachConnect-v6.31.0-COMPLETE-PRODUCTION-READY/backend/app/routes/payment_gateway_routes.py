"""
Payment Gateway Routes
CoachConnect v4.5.0
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import uuid

from app.models.payment_gateway import PaymentGateway, GatewayTransaction, UserPaymentPreference, PaymentStatus
from app.services.multi_gateway_payment_service import payment_service, gateway_analytics
from app.models.marketplace_models import db
from app.utils.cache import cache
from app.utils.validators import validate_payment_data
from app.utils.decorators import rate_limit

payment_gateway_bp = Blueprint('payment_gateway', __name__, url_prefix='/api/v1')


# Gateway Discovery Endpoints
@payment_gateway_bp.route('/gateways', methods=['GET'])
@cache.cached(timeout=300)
def get_all_gateways():
    """
    Get all available payment gateways
    Optional query params: region, currency, country, features
    """
    try:
        # Get query parameters
        region = request.args.get('region')
        currency = request.args.get('currency')
        country = request.args.get('country')
        features = request.args.getlist('features')
        
        # Build query
        query = PaymentGateway.query.filter_by(is_active=True)
        
        if region:
            query = query.filter_by(region=region)
            
        gateways = query.order_by(PaymentGateway.priority).all()
        
        # Filter by currency/country if specified
        if currency:
            gateways = [g for g in gateways if g.supports_currency(currency)]
        if country:
            gateways = [g for g in gateways if g.supports_country(country)]
            
        # Filter by features
        if features:
            for feature in features:
                if feature == 'recurring':
                    gateways = [g for g in gateways if g.supports_recurring]
                elif feature == 'refunds':
                    gateways = [g for g in gateways if g.supports_refunds]
                elif feature == '3ds':
                    gateways = [g for g in gateways if g.supports_3ds]
                elif feature == 'instant_payouts':
                    gateways = [g for g in gateways if g.supports_instant_payouts]
        
        return jsonify({
            'success': True,
            'count': len(gateways),
            'gateways': [g.to_dict() for g in gateways]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching gateways: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to fetch payment gateways'
        }), 500


@payment_gateway_bp.route('/gateways/region/<region>', methods=['GET'])
@cache.cached(timeout=300)
def get_gateways_by_region(region):
    """Get all payment gateways for a specific region"""
    try:
        gateways = PaymentGateway.query.filter_by(
            region=region.upper(),
            is_active=True
        ).order_by(PaymentGateway.priority).all()
        
        return jsonify({
            'success': True,
            'region': region,
            'count': len(gateways),
            'gateways': [g.to_dict() for g in gateways]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching gateways for region {region}: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Failed to fetch gateways for region {region}'
        }), 500


@payment_gateway_bp.route('/gateways/country/<country_code>', methods=['GET'])
@cache.cached(timeout=300)
def get_gateways_by_country(country_code):
    """Get all payment gateways that support a specific country"""
    try:
        country_code = country_code.upper()
        all_gateways = PaymentGateway.query.filter_by(is_active=True).all()
        
        # Filter gateways that support this country
        gateways = [g for g in all_gateways if g.supports_country(country_code)]
        
        # Sort by priority
        gateways.sort(key=lambda x: x.priority)
        
        return jsonify({
            'success': True,
            'country': country_code,
            'count': len(gateways),
            'gateways': [g.to_dict() for g in gateways]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching gateways for country {country_code}: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Failed to fetch gateways for country {country_code}'
        }), 500


@payment_gateway_bp.route('/gateways/currency/<currency_code>', methods=['GET'])
@cache.cached(timeout=300)
def get_gateways_by_currency(currency_code):
    """Get all payment gateways that support a specific currency"""
    try:
        currency_code = currency_code.upper()
        all_gateways = PaymentGateway.query.filter_by(is_active=True).all()
        
        # Filter gateways that support this currency
        gateways = [g for g in all_gateways if g.supports_currency(currency_code)]
        
        # Sort by priority
        gateways.sort(key=lambda x: x.priority)
        
        return jsonify({
            'success': True,
            'currency': currency_code,
            'count': len(gateways),
            'gateways': [g.to_dict() for g in gateways]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching gateways for currency {currency_code}: {str(e)}")
        return jsonify({
            'success': False,
            'error': f'Failed to fetch gateways for currency {currency_code}'
        }), 500


@payment_gateway_bp.route('/gateways/<gateway_id>/fees', methods=['GET'])
def calculate_gateway_fees(gateway_id):
    """Calculate fees for a specific gateway and amount"""
    try:
        amount = int(request.args.get('amount', 0))
        currency = request.args.get('currency', 'USD')
        international = request.args.get('international', 'false').lower() == 'true'
        
        if amount <= 0:
            return jsonify({
                'success': False,
                'error': 'Amount must be greater than 0'
            }), 400
        
        gateway = PaymentGateway.query.filter_by(gateway_id=gateway_id).first()
        
        if not gateway:
            return jsonify({
                'success': False,
                'error': f'Gateway {gateway_id} not found'
            }), 404
        
        if not gateway.supports_currency(currency):
            return jsonify({
                'success': False,
                'error': f'Gateway {gateway_id} does not support {currency}'
            }), 400
        
        fees = gateway.calculate_fee(amount, currency, international)
        
        return jsonify({
            'success': True,
            'gateway_id': gateway_id,
            'gateway_name': gateway.name,
            'amount': amount,
            'currency': currency,
            'fees': fees,
            'settlement_days': gateway.settlement_days
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error calculating fees: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to calculate fees'
        }), 500


@payment_gateway_bp.route('/gateways/recommend', methods=['POST'])
def recommend_gateway():
    """Get gateway recommendation based on transaction details"""
    try:
        data = request.get_json()
        
        amount = data.get('amount', 0)
        currency = data.get('currency', 'USD')
        country = data.get('country', 'US')
        payment_method_type = data.get('payment_method_type', 'card')
        features_required = data.get('features', [])
        
        if amount <= 0:
            return jsonify({
                'success': False,
                'error': 'Amount must be greater than 0'
            }), 400
        
        # Get recommendation from service
        recommended = payment_service.selector.recommend_gateway(
            amount=amount,
            currency=currency,
            country=country,
            payment_method_type=payment_method_type,
            features_required=features_required
        )
        
        if not recommended:
            return jsonify({
                'success': False,
                'error': 'No suitable gateway found for the specified criteria'
            }), 404
        
        # Calculate fees for recommended gateway
        fees = recommended.calculate_fee(amount, currency, country != 'US')
        
        # Get alternative gateways for comparison
        alternatives = []
        all_gateways = PaymentGateway.query.filter_by(is_active=True).all()
        
        for gateway in all_gateways:
            if (gateway.gateway_id != recommended.gateway_id and 
                gateway.supports_currency(currency) and 
                gateway.supports_country(country)):
                alt_fees = gateway.calculate_fee(amount, currency, country != 'US')
                alternatives.append({
                    'gateway_id': gateway.gateway_id,
                    'name': gateway.name,
                    'fees': alt_fees,
                    'settlement_days': gateway.settlement_days
                })
        
        # Sort alternatives by total fee
        alternatives.sort(key=lambda x: x['fees']['transaction_fee'])
        
        return jsonify({
            'success': True,
            'recommended': {
                'gateway_id': recommended.gateway_id,
                'name': recommended.name,
                'fees': fees,
                'settlement_days': recommended.settlement_days,
                'features': {
                    'recurring': recommended.supports_recurring,
                    'refunds': recommended.supports_refunds,
                    '3ds': recommended.supports_3ds
                }
            },
            'alternatives': alternatives[:5],  # Top 5 alternatives
            'criteria': {
                'amount': amount,
                'currency': currency,
                'country': country,
                'payment_method_type': payment_method_type,
                'features_required': features_required
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error recommending gateway: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to recommend gateway'
        }), 500


# Payment Processing Endpoints
@payment_gateway_bp.route('/payments/process', methods=['POST'])
@jwt_required()
@rate_limit(max_requests=10, window_seconds=60)
def process_payment():
    """Process payment through selected gateway"""
    try:
        user_id = get_jwt_identity()
        data = request.get_json()
        
        # Validate payment data
        validation_result = validate_payment_data(data)
        if not validation_result['valid']:
            return jsonify({
                'success': False,
                'errors': validation_result['errors']
            }), 400
        
        gateway_id = data.get('gateway_id')
        amount = data.get('amount')
        currency = data.get('currency', 'USD')
        booking_id = data.get('booking_id')
        payment_method = data.get('payment_method', {})
        customer_data = data.get('customer_data', {})
        metadata = data.get('metadata', {})
        
        # Add user_id to customer data
        customer_data['user_id'] = user_id
        
        # Process payment through service
        result = payment_service.process_payment(
            gateway_id=gateway_id,
            amount=amount,
            currency=currency,
            customer_data=customer_data,
            payment_method=payment_method,
            metadata=metadata
        )
        
        # Save transaction to database
        transaction = GatewayTransaction(
            gateway_id=gateway_id,
            transaction_id=result.transaction_id,
            booking_id=booking_id,
            user_id=user_id,
            amount=amount,
            currency=currency,
            fee=result.fee,
            net_amount=result.net_amount,
            status=result.status,
            payment_method_type=payment_method.get('type'),
            payment_method_last4=payment_method.get('last4'),
            payment_method_brand=payment_method.get('brand'),
            customer_email=customer_data.get('email'),
            customer_name=customer_data.get('name'),
            customer_country=customer_data.get('country'),
            gateway_response=result.gateway_response,
            gateway_error_code=result.error_code,
            gateway_error_message=result.error_message,
            metadata=metadata
        )
        
        if result.success:
            transaction.completed_at = datetime.utcnow()
            if result.settlement_date:
                transaction.settlement_date = result.settlement_date
        else:
            transaction.failed_at = datetime.utcnow()
        
        db.session.add(transaction)
        
        # Update user payment preferences
        preference = UserPaymentPreference.query.filter_by(user_id=user_id).first()
        if not preference:
            preference = UserPaymentPreference(user_id=user_id)
            db.session.add(preference)
        
        preference.total_transactions += 1
        preference.total_amount_spent += amount
        preference.last_transaction_date = datetime.utcnow()
        
        # Save payment method if requested
        if result.success and data.get('save_payment_method'):
            saved_method = {
                'id': str(uuid.uuid4()),
                'gateway_id': gateway_id,
                'type': payment_method.get('type'),
                'last4': payment_method.get('last4'),
                'brand': payment_method.get('brand'),
                'token': result.metadata.get('payment_method_token'),
                'created_at': datetime.utcnow().isoformat()
            }
            preference.add_saved_method(saved_method)
        
        db.session.commit()
        
        # Prepare response
        response = {
            'success': result.success,
            'transaction_id': result.transaction_id,
            'status': result.status.value,
            'amount': amount,
            'currency': currency,
            'fee': result.fee,
            'net_amount': result.net_amount
        }
        
        if result.requires_action:
            response['requires_action'] = True
            response['action_url'] = result.action_url
        
        if not result.success:
            response['error'] = {
                'code': result.error_code,
                'message': result.error_message
            }
        
        return jsonify(response), 200 if result.success else 400
        
    except Exception as e:
        current_app.logger.error(f"Error processing payment: {str(e)}")
        db.session.rollback()
        return jsonify({
            'success': False,
            'error': 'Failed to process payment'
        }), 500


@payment_gateway_bp.route('/payments/<transaction_id>', methods=['GET'])
@jwt_required()
def get_payment_status(transaction_id):
    """Get payment transaction status and details"""
    try:
        user_id = get_jwt_identity()
        
        transaction = GatewayTransaction.query.filter_by(
            transaction_id=transaction_id,
            user_id=user_id
        ).first()
        
        if not transaction:
            return jsonify({
                'success': False,
                'error': 'Transaction not found'
            }), 404
        
        return jsonify({
            'success': True,
            'transaction': transaction.to_dict()
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching transaction {transaction_id}: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to fetch transaction'
        }), 500


@payment_gateway_bp.route('/payments/<transaction_id>/refund', methods=['POST'])
@jwt_required()
@rate_limit(max_requests=5, window_seconds=60)
def refund_payment(transaction_id):
    """Process refund for a payment"""
    try:
        user_id = get_jwt_identity()
        data = request.get_json()
        
        amount = data.get('amount')  # Optional, full refund if not specified
        reason = data.get('reason')
        
        # Get original transaction
        transaction = GatewayTransaction.query.filter_by(
            transaction_id=transaction_id,
            user_id=user_id
        ).first()
        
        if not transaction:
            return jsonify({
                'success': False,
                'error': 'Transaction not found'
            }), 404
        
        if transaction.status != PaymentStatus.COMPLETED:
            return jsonify({
                'success': False,
                'error': 'Only completed transactions can be refunded'
            }), 400
        
        # Check refund amount
        if amount is None:
            amount = transaction.amount - transaction.refunded_amount
        elif amount > (transaction.amount - transaction.refunded_amount):
            return jsonify({
                'success': False,
                'error': 'Refund amount exceeds available amount'
            }), 400
        
        # Process refund through service
        result = payment_service.refund_payment(
            transaction_id=transaction_id,
            amount=amount,
            reason=reason
        )
        
        if result.success:
            # Update transaction
            transaction.refunded_amount += amount
            transaction.refund_count += 1
            
            if transaction.refunded_amount >= transaction.amount:
                transaction.status = PaymentStatus.REFUNDED
                transaction.refunded_at = datetime.utcnow()
            else:
                transaction.status = PaymentStatus.PARTIALLY_REFUNDED
            
            # Store refund data
            if not transaction.refund_data:
                transaction.refund_data = {'refunds': []}
                
            transaction.refund_data['refunds'].append({
                'amount': amount,
                'reason': reason,
                'refund_id': result.transaction_id,
                'processed_at': datetime.utcnow().isoformat()
            })
            
            db.session.commit()
            
            return jsonify({
                'success': True,
                'refund_id': result.transaction_id,
                'amount_refunded': amount,
                'total_refunded': transaction.refunded_amount,
                'status': transaction.status.value
            }), 200
        else:
            return jsonify({
                'success': False,
                'error': result.error_message or 'Refund failed'
            }), 400
            
    except Exception as e:
        current_app.logger.error(f"Error processing refund: {str(e)}")
        db.session.rollback()
        return jsonify({
            'success': False,
            'error': 'Failed to process refund'
        }), 500


# Analytics Endpoints
@payment_gateway_bp.route('/analytics/payment-gateways', methods=['GET'])
@jwt_required()
def get_gateway_analytics():
    """Get payment gateway usage analytics"""
    try:
        # Get date range
        start_date = request.args.get('start_date')
        end_date = request.args.get('end_date')
        
        if start_date:
            start_date = datetime.fromisoformat(start_date)
        else:
            start_date = datetime.utcnow() - timedelta(days=30)
            
        if end_date:
            end_date = datetime.fromisoformat(end_date)
        else:
            end_date = datetime.utcnow()
        
        # Get statistics from service
        stats = payment_service.get_gateway_statistics()
        
        # Get transaction statistics from database
        transactions = GatewayTransaction.query.filter(
            GatewayTransaction.created_at >= start_date,
            GatewayTransaction.created_at <= end_date
        ).all()
        
        # Aggregate by gateway
        gateway_stats = {}
        for transaction in transactions:
            if transaction.gateway_id not in gateway_stats:
                gateway_stats[transaction.gateway_id] = {
                    'total_transactions': 0,
                    'successful_transactions': 0,
                    'failed_transactions': 0,
                    'total_amount': 0,
                    'total_fees': 0,
                    'total_refunded': 0,
                    'currencies': set()
                }
            
            stats_entry = gateway_stats[transaction.gateway_id]
            stats_entry['total_transactions'] += 1
            
            if transaction.is_successful:
                stats_entry['successful_transactions'] += 1
                stats_entry['total_amount'] += transaction.amount
                stats_entry['total_fees'] += transaction.fee or 0
            else:
                stats_entry['failed_transactions'] += 1
            
            stats_entry['total_refunded'] += transaction.refunded_amount
            stats_entry['currencies'].add(transaction.currency)
        
        # Convert sets to lists
        for gateway_id in gateway_stats:
            gateway_stats[gateway_id]['currencies'] = list(gateway_stats[gateway_id]['currencies'])
            
            # Calculate success rate
            total = gateway_stats[gateway_id]['total_transactions']
            successful = gateway_stats[gateway_id]['successful_transactions']
            gateway_stats[gateway_id]['success_rate'] = (successful / total * 100) if total > 0 else 0
        
        return jsonify({
            'success': True,
            'period': {
                'start': start_date.isoformat(),
                'end': end_date.isoformat()
            },
            'gateway_configuration': stats,
            'transaction_statistics': gateway_stats
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching gateway analytics: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to fetch analytics'
        }), 500


@payment_gateway_bp.route('/analytics/fees', methods=['GET'])
def compare_gateway_fees():
    """Compare fees across all applicable gateways for a given amount"""
    try:
        amount = int(request.args.get('amount', 10000))  # Default $100
        currency = request.args.get('currency', 'USD')
        
        if amount <= 0:
            return jsonify({
                'success': False,
                'error': 'Amount must be greater than 0'
            }), 400
        
        # Get fee comparison from analytics service
        comparisons = gateway_analytics.get_fee_comparison(amount, currency)
        
        return jsonify({
            'success': True,
            'amount': amount,
            'currency': currency,
            'comparisons': comparisons
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error comparing fees: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to compare fees'
        }), 500


# User Preference Endpoints
@payment_gateway_bp.route('/users/payment-preferences', methods=['GET'])
@jwt_required()
def get_user_payment_preferences():
    """Get current user's payment preferences"""
    try:
        user_id = get_jwt_identity()
        
        preference = UserPaymentPreference.query.filter_by(user_id=user_id).first()
        
        if not preference:
            # Create default preferences
            preference = UserPaymentPreference(user_id=user_id)
            db.session.add(preference)
            db.session.commit()
        
        return jsonify({
            'success': True,
            'preferences': preference.to_dict()
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching payment preferences: {str(e)}")
        return jsonify({
            'success': False,
            'error': 'Failed to fetch payment preferences'
        }), 500


@payment_gateway_bp.route('/users/payment-preferences', methods=['PUT'])
@jwt_required()
def update_user_payment_preferences():
    """Update current user's payment preferences"""
    try:
        user_id = get_jwt_identity()
        data = request.get_json()
        
        preference = UserPaymentPreference.query.filter_by(user_id=user_id).first()
        
        if not preference:
            preference = UserPaymentPreference(user_id=user_id)
            db.session.add(preference)
        
        # Update preferences
        if 'preferred_gateways' in data:
            preference.preferred_gateways = data['preferred_gateways']
        if 'billing_address' in data:
            preference.billing_address = data['billing_address']
        if 'preferred_currency' in data:
            preference.preferred_currency = data['preferred_currency']
        if 'auto_select_gateway' in data:
            preference.auto_select_gateway = data['auto_select_gateway']
        if 'save_payment_methods' in data:
            preference.save_payment_methods = data['save_payment_methods']
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'preferences': preference.to_dict()
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error updating payment preferences: {str(e)}")
        db.session.rollback()
        return jsonify({
            'success': False,
            'error': 'Failed to update payment preferences'
        }), 500
