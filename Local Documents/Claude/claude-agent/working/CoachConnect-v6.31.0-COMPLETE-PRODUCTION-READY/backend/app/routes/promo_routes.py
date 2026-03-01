"""
Promo Code Routes - Promotional Code Management
CoachConnect v6.0.0

Handles promo code creation, validation, and redemption
"""

from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
from app import db
from app.models.marketplace_models import User
from app.models.promo_code import PromoCode, PromoRedemption
from datetime import datetime

promo_bp = Blueprint('promo', __name__, url_prefix='/api/promo')


@promo_bp.route('/codes', methods=['GET'])
@jwt_required()
def list_promo_codes():
    """List all promo codes (admin only)"""
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        if user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403
        
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 20, type=int)
        active_only = request.args.get('active_only', 'false').lower() == 'true'
        
        query = PromoCode.query
        
        if active_only:
            query = query.filter_by(is_active=True)
        
        codes_paginated = query.order_by(PromoCode.created_at.desc()).paginate(
            page=page,
            per_page=per_page,
            error_out=False
        )
        
        codes_data = []
        for code in codes_paginated.items:
            code_dict = code.to_dict()
            code_dict['redemption_count'] = code.redemptions.count()
            codes_data.append(code_dict)
        
        return jsonify({
            'codes': codes_data,
            'total': codes_paginated.total,
            'pages': codes_paginated.pages,
            'current_page': page
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@promo_bp.route('/codes', methods=['POST'])
@jwt_required()
def create_promo_code():
    """Create new promo code (admin only)"""
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        if user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403
        
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['code', 'discount_type', 'discount_value']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'{field} is required'}), 400
        
        # Check if code already exists
        existing = PromoCode.query.filter_by(code=data['code'].upper()).first()
        if existing:
            return jsonify({'error': 'Promo code already exists'}), 400
        
        # Validate discount type and value
        if data['discount_type'] not in ['percentage', 'fixed_amount']:
            return jsonify({'error': 'Invalid discount_type'}), 400
        
        if data['discount_type'] == 'percentage' and (data['discount_value'] < 0 or data['discount_value'] > 100):
            return jsonify({'error': 'Percentage must be between 0 and 100'}), 400
        
        # Parse dates
        valid_from = datetime.fromisoformat(data['valid_from']) if data.get('valid_from') else datetime.utcnow()
        valid_until = datetime.fromisoformat(data['valid_until']) if data.get('valid_until') else None
        
        # Create promo code
        promo_code = PromoCode(
            code=data['code'].upper(),
            description=data.get('description', ''),
            discount_type=data['discount_type'],
            discount_value=data['discount_value'],
            max_discount_amount=data.get('max_discount_amount'),
            min_purchase_amount=data.get('min_purchase_amount', 0),
            max_uses=data.get('max_uses'),
            max_uses_per_user=data.get('max_uses_per_user', 1),
            valid_from=valid_from,
            valid_until=valid_until,
            applicable_categories=data.get('applicable_categories', []),
            applicable_coaches=data.get('applicable_coaches', []),
            new_users_only=data.get('new_users_only', False),
            is_active=data.get('is_active', True),
            created_by=user_id
        )
        
        db.session.add(promo_code)
        db.session.commit()
        
        return jsonify({
            'message': 'Promo code created successfully',
            'promo_code': promo_code.to_dict()
        }), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@promo_bp.route('/codes/<int:code_id>', methods=['PUT'])
@jwt_required()
def update_promo_code(code_id):
    """Update promo code (admin only)"""
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        if user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403
        
        promo_code = PromoCode.query.get(code_id)
        if not promo_code:
            return jsonify({'error': 'Promo code not found'}), 404
        
        data = request.get_json()
        
        # Update allowed fields
        if 'description' in data:
            promo_code.description = data['description']
        if 'is_active' in data:
            promo_code.is_active = data['is_active']
        if 'max_uses' in data:
            promo_code.max_uses = data['max_uses']
        if 'valid_until' in data:
            promo_code.valid_until = datetime.fromisoformat(data['valid_until']) if data['valid_until'] else None
        
        db.session.commit()
        
        return jsonify({
            'message': 'Promo code updated successfully',
            'promo_code': promo_code.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@promo_bp.route('/codes/<int:code_id>', methods=['DELETE'])
@jwt_required()
def delete_promo_code(code_id):
    """Delete promo code (admin only)"""
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        if user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403
        
        promo_code = PromoCode.query.get(code_id)
        if not promo_code:
            return jsonify({'error': 'Promo code not found'}), 404
        
        # Soft delete by deactivating
        promo_code.is_active = False
        db.session.commit()
        
        return jsonify({'message': 'Promo code deleted successfully'}), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@promo_bp.route('/validate', methods=['POST'])
@jwt_required()
def validate_promo_code():
    """Validate promo code for user"""
    try:
        user_id = get_jwt_identity()
        data = request.get_json()
        
        if 'code' not in data:
            return jsonify({'error': 'code is required'}), 400
        
        promo_code = PromoCode.query.filter_by(code=data['code'].upper()).first()
        if not promo_code:
            return jsonify({'valid': False, 'message': 'Invalid promo code'}), 200
        
        # Check if valid
        is_valid, message = promo_code.is_valid()
        if not is_valid:
            return jsonify({'valid': False, 'message': message}), 200
        
        # Check if user can use it
        purchase_amount = data.get('amount', 0)
        can_use, user_message = promo_code.can_be_used_by(user_id, purchase_amount)
        if not can_use:
            return jsonify({'valid': False, 'message': user_message}), 200
        
        # Calculate discount
        discount = promo_code.calculate_discount(purchase_amount)
        
        return jsonify({
            'valid': True,
            'message': 'Promo code is valid',
            'promo_code': promo_code.to_dict(),
            'discount_amount': discount,
            'final_amount': purchase_amount - discount
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@promo_bp.route('/redeem', methods=['POST'])
@jwt_required()
def redeem_promo_code():
    """Redeem promo code"""
    try:
        user_id = get_jwt_identity()
        data = request.get_json()
        
        required_fields = ['code', 'amount']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'{field} is required'}), 400
        
        promo_code = PromoCode.query.filter_by(code=data['code'].upper()).first()
        if not promo_code:
            return jsonify({'error': 'Invalid promo code'}), 400
        
        # Validate
        is_valid, message = promo_code.is_valid()
        if not is_valid:
            return jsonify({'error': message}), 400
        
        can_use, user_message = promo_code.can_be_used_by(user_id, data['amount'])
        if not can_use:
            return jsonify({'error': user_message}), 400
        
        # Calculate discount
        discount = promo_code.calculate_discount(data['amount'])
        final_amount = data['amount'] - discount
        
        # Create redemption record
        redemption = PromoRedemption(
            promo_code_id=promo_code.id,
            user_id=user_id,
            original_amount=data['amount'],
            discount_amount=discount,
            final_amount=final_amount,
            transaction_id=data.get('transaction_id'),
            booking_id=data.get('booking_id')
        )
        
        # Increment usage count
        promo_code.current_uses += 1
        
        db.session.add(redemption)
        db.session.commit()
        
        return jsonify({
            'message': 'Promo code redeemed successfully',
            'redemption': redemption.to_dict(),
            'discount_amount': discount,
            'final_amount': final_amount
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@promo_bp.route('/my-redemptions', methods=['GET'])
@jwt_required()
def get_my_redemptions():
    """Get user's promo code redemptions"""
    try:
        user_id = get_jwt_identity()
        
        redemptions = PromoRedemption.query.filter_by(user_id=user_id).order_by(
            PromoRedemption.redeemed_at.desc()
        ).all()
        
        redemptions_data = []
        for redemption in redemptions:
            redemption_dict = redemption.to_dict()
            redemption_dict['promo_code'] = redemption.promo_code.code
            redemptions_data.append(redemption_dict)
        
        return jsonify({'redemptions': redemptions_data}), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@promo_bp.route('/stats', methods=['GET'])
@jwt_required()
def get_promo_stats():
    """Get promo code statistics (admin only)"""
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        if user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403
        
        total_codes = PromoCode.query.count()
        active_codes = PromoCode.query.filter_by(is_active=True).count()
        total_redemptions = PromoRedemption.query.count()
        total_discount_given = db.session.query(
            db.func.sum(PromoRedemption.discount_amount)
        ).scalar() or 0
        
        # Top performing codes
        top_codes = db.session.query(
            PromoCode,
            db.func.count(PromoRedemption.id).label('redemption_count'),
            db.func.sum(PromoRedemption.discount_amount).label('total_discount')
        ).join(
            PromoRedemption, PromoCode.id == PromoRedemption.promo_code_id
        ).group_by(PromoCode.id).order_by(
            db.desc('redemption_count')
        ).limit(10).all()
        
        top_codes_data = []
        for code, count, discount in top_codes:
            top_codes_data.append({
                'code': code.code,
                'redemption_count': count,
                'total_discount': float(discount or 0)
            })
        
        return jsonify({
            'total_codes': total_codes,
            'active_codes': active_codes,
            'total_redemptions': total_redemptions,
            'total_discount_given': float(total_discount_given),
            'top_codes': top_codes_data
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
