"""Tenant Middleware - Multi-Tenant Request Handling"""
from flask import request, g, jsonify
from functools import wraps
from app.models.tenant import Tenant
import logging

logger = logging.getLogger(__name__)

class TenantMiddleware:
    @staticmethod
    def get_tenant_from_request():
        tenant_id = request.headers.get('X-Tenant-ID')
        if tenant_id:
            try:
                tenant = Tenant.query.get(int(tenant_id))
                if tenant and tenant.is_active:
                    return tenant
            except (ValueError, TypeError):
                pass
        
        tenant_slug = request.headers.get('X-Tenant-Slug')
        if tenant_slug:
            tenant = Tenant.query.filter_by(slug=tenant_slug, is_active=True).first()
            if tenant:
                return tenant
        
        host = request.headers.get('Host', '')
        if ':' in host:
            host = host.split(':')[0]
        
        tenant = Tenant.get_by_domain(host)
        if tenant:
            return tenant
        
        default_tenant = Tenant.query.filter_by(slug='default', is_active=True).first()
        return default_tenant
    
    @staticmethod
    def init_app(app):
        @app.before_request
        def set_current_tenant():
            try:
                tenant = TenantMiddleware.get_tenant_from_request()
                if tenant:
                    g.current_tenant = tenant
                    g.tenant_id = tenant.id
                else:
                    g.current_tenant = None
                    g.tenant_id = None
            except Exception as e:
                logger.error(f"Error setting tenant: {str(e)}")
                g.current_tenant = None
                g.tenant_id = None

def require_tenant(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not hasattr(g, 'current_tenant') or g.current_tenant is None:
            return jsonify({'error': 'Invalid tenant'}), 400
        if not g.current_tenant.is_active:
            return jsonify({'error': 'Tenant is not active'}), 403
        return f(*args, **kwargs)
    return decorated_function

def require_tenant_feature(feature_name):
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            if not hasattr(g, 'current_tenant') or g.current_tenant is None:
                return jsonify({'error': 'Invalid tenant'}), 400
            if not g.current_tenant.is_feature_enabled(feature_name):
                return jsonify({'error': f'Feature "{feature_name}" not enabled'}), 403
            return f(*args, **kwargs)
        return decorated_function
    return decorator
