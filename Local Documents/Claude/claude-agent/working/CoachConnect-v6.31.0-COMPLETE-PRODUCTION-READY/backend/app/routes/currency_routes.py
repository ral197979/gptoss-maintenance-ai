"""
Currency Routes - API endpoints for multi-currency support
"""
import logging
from flask import Blueprint, jsonify, request
from flask_jwt_extended import jwt_required, get_jwt_identity
from app.services.currency_service import CurrencyService
from app import limiter

logger = logging.getLogger(__name__)

currency_bp = Blueprint('currency', __name__, url_prefix='/api/v1/currency')


@currency_bp.route('/currencies', methods=['GET'])
@limiter.limit("60 per minute")
def get_currencies():
    """Get all active currencies"""
    try:
        currencies = CurrencyService.get_all_active_currencies()
        return jsonify({
            'success': True,
            'currencies': [c.to_dict() for c in currencies]
        }), 200
    except Exception as e:
        logger.error(f'Failed to get currencies: {e}')
        return jsonify({'success': False, 'error': 'An internal error occurred'}), 500


@currency_bp.route('/exchange-rate', methods=['GET'])
@limiter.limit("60 per minute")
def get_exchange_rate():
    """Get exchange rate between two currencies"""
    from_currency = request.args.get('from', 'USD')
    to_currency = request.args.get('to', 'USD')

    try:
        rate = float(CurrencyService.get_exchange_rate(from_currency, to_currency))
        return jsonify({
            'success': True,
            'from_currency': from_currency,
            'to_currency': to_currency,
            'rate': rate
        }), 200
    except ValueError as e:
        logger.warning(f'Invalid exchange rate request: {e}')
        return jsonify({'success': False, 'error': 'Invalid request data'}), 400
    except Exception as e:
        logger.error(f'Failed to get exchange rate: {e}')
        return jsonify({'success': False, 'error': 'An internal error occurred'}), 500


@currency_bp.route('/convert', methods=['POST'])
@limiter.limit("30 per minute")
def convert_currency():
    """Convert amount between currencies"""
    data = request.get_json()

    if not data or 'amount' not in data:
        return jsonify({'success': False, 'error': 'Amount is required'}), 400

    amount = data.get('amount')
    from_currency = data.get('from_currency', 'USD')
    to_currency = data.get('to_currency', 'USD')

    try:
        converted_amount = float(CurrencyService.convert(amount, from_currency, to_currency))
        formatted_amount = CurrencyService.format_amount(converted_amount, to_currency)

        return jsonify({
            'success': True,
            'original_amount': float(amount),
            'from_currency': from_currency,
            'converted_amount': converted_amount,
            'to_currency': to_currency,
            'formatted': formatted_amount
        }), 200
    except ValueError as e:
        logger.warning(f'Invalid currency conversion request: {e}')
        return jsonify({'success': False, 'error': 'Invalid request data'}), 400
    except Exception as e:
        logger.error(f'Failed to convert currency: {e}')
        return jsonify({'success': False, 'error': 'An internal error occurred'}), 500


@currency_bp.route('/user-preference', methods=['GET'])
@jwt_required()
@limiter.limit("30 per minute")
def get_user_currency_preference():
    """Get current user's currency preference"""
    try:
        user_id = get_jwt_identity()
        currency_code = CurrencyService.get_user_currency(user_id)

        return jsonify({
            'success': True,
            'currency_code': currency_code
        }), 200
    except Exception as e:
        logger.error(f'Failed to get user currency preference: {e}')
        return jsonify({'success': False, 'error': 'An internal error occurred'}), 500


@currency_bp.route('/user-preference', methods=['POST'])
@jwt_required()
@limiter.limit("10 per minute")
def set_user_currency_preference():
    """Set current user's currency preference"""
    data = request.get_json()

    if not data or 'currency_code' not in data:
        return jsonify({'success': False, 'error': 'Currency code is required'}), 400

    try:
        user_id = get_jwt_identity()
        currency_code = data['currency_code']

        preference = CurrencyService.set_user_currency(user_id, currency_code)

        return jsonify({
            'success': True,
            'message': 'Currency preference updated',
            'preference': preference.to_dict()
        }), 200
    except ValueError as e:
        logger.warning(f'Invalid currency preference request: {e}')
        return jsonify({'success': False, 'error': 'Invalid request data'}), 400
    except Exception as e:
        logger.error(f'Failed to set user currency preference: {e}')
        return jsonify({'success': False, 'error': 'An internal error occurred'}), 500


@currency_bp.route('/format', methods=['POST'])
@limiter.limit("60 per minute")
def format_currency():
    """Format amount with currency symbol"""
    data = request.get_json()

    if not data or 'amount' not in data or 'currency_code' not in data:
        return jsonify({'success': False, 'error': 'Amount and currency_code are required'}), 400

    try:
        amount = data['amount']
        currency_code = data['currency_code']

        formatted = CurrencyService.format_amount(amount, currency_code)

        return jsonify({
            'success': True,
            'formatted': formatted
        }), 200
    except Exception as e:
        logger.error(f'Failed to format currency: {e}')
        return jsonify({'success': False, 'error': 'An internal error occurred'}), 500
