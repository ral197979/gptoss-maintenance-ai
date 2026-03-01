"""API Key Management Routes"""
from flask import Blueprint, request, jsonify, g
from flask_jwt_extended import jwt_required, get_jwt_identity
from app.models.marketplace_models import db
from app.models.api_key import APIKey
from app.models.api_usage import APIUsage
from app.models.pricing_tier import PricingTier
from app.middleware.tenant_middleware import require_tenant
from datetime import datetime, timedelta
from sqlalchemy import func

api_key_bp = Blueprint('api_keys', __name__, url_prefix='/api/keys')

@api_key_bp.route('/', methods=['POST'])
@jwt_required()
@require_tenant
def create_api_key():
    """Create new API key"""
    try:
        user_id = get_jwt_identity()
        data = request.get_json()
        
        name = data.get('name')
        tier = data.get('tier', 'free')
        
        if not name:
            return jsonify({'error': 'Name required'}), 400
        
        # Get tier limits
        tier_limits = {
            'free': {'rate_limit': 60, 'monthly_quota': 1000},
            'starter': {'rate_limit': 120, 'monthly_quota': 10000},
            'professional': {'rate_limit': 300, 'monthly_quota': 100000},
            'enterprise': {'rate_limit': 1000, 'monthly_quota': 1000000}
        }
        
        limits = tier_limits.get(tier, tier_limits['free'])
        
        api_key = APIKey(
            user_id=user_id,
            tenant_id=g.tenant_id,
            key=APIKey.generate_key(),
            name=name,
            tier=tier,
            rate_limit=limits['rate_limit'],
            monthly_quota=limits['monthly_quota']
        )
        
        db.session.add(api_key)
        db.session.commit()
        
        return jsonify({'api_key': api_key.to_dict(include_key=True)}), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500

@api_key_bp.route('/', methods=['GET'])
@jwt_required()
@require_tenant
def list_api_keys():
    """List user's API keys"""
    user_id = get_jwt_identity()
    keys = APIKey.query.filter_by(user_id=user_id, tenant_id=g.tenant_id).all()
    return jsonify({'api_keys': [k.to_dict() for k in keys]}), 200

@api_key_bp.route('/<int:key_id>', methods=['DELETE'])
@jwt_required()
@require_tenant
def delete_api_key(key_id):
    """Delete/revoke API key"""
    try:
        user_id = get_jwt_identity()
        api_key = APIKey.query.filter_by(id=key_id, user_id=user_id).first()
        
        if not api_key:
            return jsonify({'error': 'API key not found'}), 404
        
        db.session.delete(api_key)
        db.session.commit()
        
        return jsonify({'message': 'API key deleted'}), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500

@api_key_bp.route('/<int:key_id>/usage', methods=['GET'])
@jwt_required()
@require_tenant
def get_usage_stats(key_id):
    """Get usage statistics for API key"""
    user_id = get_jwt_identity()
    api_key = APIKey.query.filter_by(id=key_id, user_id=user_id).first()
    
    if not api_key:
        return jsonify({'error': 'API key not found'}), 404
    
    # Get usage for last 30 days
    thirty_days_ago = datetime.utcnow() - timedelta(days=30)
    
    daily_usage = db.session.query(
        func.date(APIUsage.timestamp).label('date'),
        func.count(APIUsage.id).label('count')
    ).filter(
        APIUsage.api_key_id == key_id,
        APIUsage.timestamp >= thirty_days_ago
    ).group_by(func.date(APIUsage.timestamp)).all()
    
    stats = {
        'current_usage': api_key.current_usage,
        'monthly_quota': api_key.monthly_quota,
        'percentage_used': (api_key.current_usage / api_key.monthly_quota * 100) if api_key.monthly_quota > 0 else 0,
        'tier': api_key.tier,
        'daily_usage': [{'date': str(d.date), 'count': d.count} for d in daily_usage]
    }
    
    return jsonify({'stats': stats}), 200

@api_key_bp.route('/pricing', methods=['GET'])
def get_pricing_tiers():
    """Get available pricing tiers"""
    tiers = [
        {'name': 'free', 'display_name': 'Free', 'price_monthly': 0, 'requests_per_month': 1000, 'rate_limit_per_minute': 60},
        {'name': 'starter', 'display_name': 'Starter', 'price_monthly': 29, 'requests_per_month': 10000, 'rate_limit_per_minute': 120},
        {'name': 'professional', 'display_name': 'Professional', 'price_monthly': 99, 'requests_per_month': 100000, 'rate_limit_per_minute': 300},
        {'name': 'enterprise', 'display_name': 'Enterprise', 'price_monthly': None, 'requests_per_month': -1, 'rate_limit_per_minute': 1000}
    ]
    return jsonify({'tiers': tiers}), 200
