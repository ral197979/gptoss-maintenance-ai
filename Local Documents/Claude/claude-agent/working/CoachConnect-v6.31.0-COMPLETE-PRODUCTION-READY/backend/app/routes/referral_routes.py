"""
Referral System API Routes - v6.9.0
Endpoints for referral tracking, rewards, and commissions
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity

from app.models.marketplace_models import db, User
from app.models.referral_system_models import ReferralProgram, Referral
from app.services.referral_service import ReferralService

referral_bp = Blueprint('referrals', __name__, url_prefix='/api/v1/referrals')


@referral_bp.route('/program/setup', methods=['POST'])
@jwt_required()
def setup_referral_program():
    """Setup or update referral program"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if user.role != 'coach':
            return jsonify({'error': 'Coach access required'}), 403
        
        data = request.get_json()
        
        program = ReferralService.create_referral_program(
            coach_id=current_user_id,
            referrer_reward_type=data.get('referrer_reward_type', 'credit'),
            referrer_reward_value=data.get('referrer_reward_value', 25.0),
            referee_reward_type=data.get('referee_reward_type', 'discount'),
            referee_reward_value=data.get('referee_reward_value', 10.0),
            commission_enabled=data.get('commission_enabled', False),
            commission_percentage=data.get('commission_percentage', 0),
            min_sessions_for_reward=data.get('min_sessions_for_reward', 1)
        )
        
        return jsonify({'success': True, 'data': program.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error setting up program: {str(e)}")
        return jsonify({'error': 'Failed to setup program'}), 500


@referral_bp.route('/generate-code', methods=['POST'])
@jwt_required()
def generate_referral_code():
    """Generate referral code"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        referral = ReferralService.generate_referral_code(
            referrer_id=current_user_id,
            coach_id=data.get('coach_id', current_user_id)
        )
        
        return jsonify({'success': True, 'data': referral.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error generating code: {str(e)}")
        return jsonify({'error': 'Failed to generate code'}), 500


@referral_bp.route('/my-referrals', methods=['GET'])
@jwt_required()
def get_my_referrals():
    """Get user's referrals"""
    try:
        current_user_id = get_jwt_identity()
        
        referrals = Referral.query.filter_by(
            referrer_id=current_user_id
        ).order_by(Referral.created_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [r.to_dict() for r in referrals]
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting referrals: {str(e)}")
        return jsonify({'error': 'Failed to get referrals'}), 500


@referral_bp.route('/statistics', methods=['GET'])
@jwt_required()
def get_referral_statistics():
    """Get referral statistics"""
    try:
        current_user_id = get_jwt_identity()
        
        stats = ReferralService.get_referral_statistics(current_user_id)
        
        return jsonify({'success': True, 'data': stats}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting statistics: {str(e)}")
        return jsonify({'error': 'Failed to get statistics'}), 500
