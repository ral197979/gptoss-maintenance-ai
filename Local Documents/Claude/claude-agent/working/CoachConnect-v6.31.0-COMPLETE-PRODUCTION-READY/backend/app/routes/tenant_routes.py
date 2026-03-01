"""Tenant Routes - Multi-Tenant Management API"""
from flask import Blueprint, request, jsonify, g
from flask_jwt_extended import jwt_required, get_jwt_identity
from app import db
from app.models.tenant import Tenant
from app.models.marketplace_models import User
from app.middleware.tenant_middleware import require_tenant
from datetime import datetime, timedelta

tenant_bp = Blueprint('tenant', __name__, url_prefix='/api/tenants')

@tenant_bp.route('/', methods=['POST'])
@jwt_required()
def create_tenant():
    """Create new tenant (super admin only)"""
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        if not user.is_super_admin:
            return jsonify({'error': 'Only super admins can create tenants'}), 403
        
        data = request.get_json()
        
        tenant = Tenant(
            name=data['name'],
            slug=data['slug'],
            subdomain=data.get('subdomain'),
            custom_domain=data.get('custom_domain'),
            contact_email=data.get('contact_email'),
            plan=data.get('plan', 'trial'),
            max_users=data.get('max_users', 10),
            max_coaches=data.get('max_coaches', 5)
        )
        
        if tenant.plan == 'trial':
            tenant.trial_ends_at = datetime.utcnow() + timedelta(days=14)
        
        db.session.add(tenant)
        db.session.commit()
        
        return jsonify({'tenant': tenant.to_dict()}), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500

@tenant_bp.route('/current', methods=['GET'])
@require_tenant
def get_current_tenant():
    """Get current tenant info"""
    return jsonify({'tenant': g.current_tenant.to_dict()}), 200

@tenant_bp.route('/current/branding', methods=['PUT'])
@jwt_required()
@require_tenant
def update_branding():
    """Update tenant branding"""
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        if user.tenant_id != g.current_tenant.id or not user.is_admin:
            return jsonify({'error': 'Only tenant admins can update branding'}), 403
        
        data = request.get_json()
        tenant = g.current_tenant
        
        if 'logo_url' in data:
            tenant.logo_url = data['logo_url']
        if 'favicon_url' in data:
            tenant.favicon_url = data['favicon_url']
        if 'primary_color' in data:
            tenant.primary_color = data['primary_color']
        if 'secondary_color' in data:
            tenant.secondary_color = data['secondary_color']
        
        db.session.commit()
        
        return jsonify({'tenant': tenant.to_dict()}), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500

@tenant_bp.route('/current/settings', methods=['PUT'])
@jwt_required()
@require_tenant
def update_settings():
    """Update tenant settings"""
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        if user.tenant_id != g.current_tenant.id or not user.is_admin:
            return jsonify({'error': 'Only tenant admins can update settings'}), 403
        
        data = request.get_json()
        tenant = g.current_tenant
        
        if 'settings' in data:
            tenant.settings = {**tenant.settings, **data['settings']}
        
        if 'features' in data:
            tenant.features = {**tenant.features, **data['features']}
        
        db.session.commit()
        
        return jsonify({'tenant': tenant.to_dict()}), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500

@tenant_bp.route('/current/stats', methods=['GET'])
@jwt_required()
@require_tenant
def get_tenant_stats():
    """Get tenant statistics"""
    tenant = g.current_tenant
    
    stats = {
        'users': {
            'total': tenant.get_user_count(),
            'max': tenant.max_users,
            'remaining': tenant.max_users - tenant.get_user_count()
        },
        'coaches': {
            'total': tenant.get_coach_count(),
            'max': tenant.max_coaches,
            'remaining': tenant.max_coaches - tenant.get_coach_count()
        },
        'plan': tenant.plan,
        'trial_ends_at': tenant.trial_ends_at.isoformat() if tenant.trial_ends_at else None,
        'features_enabled': sum(1 for v in tenant.features.values() if v)
    }
    
    return jsonify({'stats': stats}), 200
