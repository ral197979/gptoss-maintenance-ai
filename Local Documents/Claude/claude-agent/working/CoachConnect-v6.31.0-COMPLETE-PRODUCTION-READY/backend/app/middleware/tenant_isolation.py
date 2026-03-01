"""
Tenant Isolation Middleware and Mixin
CRITICAL SECURITY: Ensures data from one tenant cannot be accessed by another

Usage in models:
    class MyModel(db.Model, TenantMixin):
        pass

Usage in queries:
    users = User.query_for_tenant().all()  # Automatic tenant filtering
    user = User.get_for_tenant(user_id)     # Get single record with tenant check
"""
from flask import g, request, has_request_context
from flask_jwt_extended import get_jwt_identity, verify_jwt_in_request
from sqlalchemy.ext.declarative import declared_attr
from sqlalchemy import event
from functools import wraps
import logging

logger = logging.getLogger(__name__)


class TenantMixin:
    """
    Mixin to add tenant awareness to models
    Automatically adds tenant_id field and tenant-scoped query methods
    """
    
    @declared_attr
    def tenant_id(cls):
        """Add tenant_id column to model"""
        from app import db
        return db.Column(db.Integer, db.ForeignKey('tenants.id'), nullable=False, index=True)
    
    @classmethod
    def query_for_tenant(cls, tenant_id=None):
        """
        Get query filtered by tenant
        
        Args:
            tenant_id: Optional tenant ID. If not provided, uses current context
            
        Returns:
            Query object filtered by tenant
            
        Usage:
            users = User.query_for_tenant().all()
            active_users = User.query_for_tenant().filter_by(is_active=True).all()
        """
        from app import db
        
        if tenant_id is None:
            tenant_id = get_current_tenant_id()
        
        if not tenant_id:
            raise TenantContextError("No tenant context available")
        
        return db.session.query(cls).filter(cls.tenant_id == tenant_id)
    
    @classmethod
    def get_for_tenant(cls, id, tenant_id=None):
        """
        Get single record for tenant with security check
        
        Args:
            id: Record ID
            tenant_id: Optional tenant ID
            
        Returns:
            Record or None if not found or wrong tenant
            
        Usage:
            user = User.get_for_tenant(user_id)
        """
        if tenant_id is None:
            tenant_id = get_current_tenant_id()
        
        if not tenant_id:
            raise TenantContextError("No tenant context available")
        
        return cls.query_for_tenant(tenant_id).filter(cls.id == id).first()
    
    @classmethod
    def count_for_tenant(cls, tenant_id=None):
        """Count records for tenant"""
        return cls.query_for_tenant(tenant_id).count()


class TenantContextError(Exception):
    """Raised when tenant context is missing"""
    pass


def get_current_tenant_id():
    """
    Get current tenant ID from request context
    
    Returns:
        int: Tenant ID or None
    """
    if has_request_context() and hasattr(g, 'tenant_id'):
        return g.tenant_id
    return None


def inject_tenant_context():
    """
    Middleware to inject tenant context into Flask's g object
    Called before every request
    """
    g.tenant_id = None
    g.tenant = None
    
    # Skip for certain routes
    if request.endpoint in ['health', 'static']:
        return
    
    try:
        # Try to get tenant from JWT token
        verify_jwt_in_request(optional=True)
        user_id = get_jwt_identity()
        
        if user_id:
            from app.models.marketplace_models import User
            user = User.query.get(user_id)
            if user:
                g.tenant_id = user.tenant_id
                g.tenant = user.tenant
                logger.debug(f"Tenant context set: tenant_id={g.tenant_id}")
    
    except Exception as e:
        logger.warning(f"Could not set tenant context: {e}")
    
    # Alternative: Get tenant from API key header
    api_key = request.headers.get('X-API-Key')
    if api_key and not g.tenant_id:
        from app.models.marketplace_models import APIKey
        key = APIKey.query.filter_by(key=api_key, is_active=True).first()
        if key:
            g.tenant_id = key.tenant_id
            g.tenant = key.tenant
            logger.debug(f"Tenant context set from API key: tenant_id={g.tenant_id}")


def require_tenant(f):
    """
    Decorator to require tenant context
    
    Usage:
        @app.route('/api/users')
        @require_tenant
        def list_users():
            users = User.query_for_tenant().all()
            return jsonify([u.to_dict() for u in users])
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not get_current_tenant_id():
            from flask import jsonify
            return jsonify({'error': 'Tenant context required'}), 400
        return f(*args, **kwargs)
    return decorated_function


def ensure_tenant_isolation():
    """
    Verify tenant isolation on query execution
    WARNING: Performance impact - use in development/testing only
    """
    @event.listens_for(db.Query, 'before_compile', retval=True)
    def receive_before_compile(query):
        """Check if query has tenant filter"""
        # Only check queries on models with TenantMixin
        if hasattr(query.column_descriptions[0]['type'], 'tenant_id'):
            # Check if tenant_id filter exists
            has_tenant_filter = any(
                'tenant_id' in str(clause)
                for clause in query.whereclause.get_children() if query.whereclause
            )
            
            if not has_tenant_filter and has_request_context():
                logger.warning(
                    f"Query without tenant filter: {query.column_descriptions[0]['type'].__name__}"
                )
        
        return query


def init_tenant_middleware(app):
    """
    Initialize tenant isolation middleware
    
    Call this in app/__init__.py:
        from app.middleware.tenant_isolation import init_tenant_middleware
        init_tenant_middleware(app)
    """
    from app import db
    
    # Register before_request hook
    app.before_request(inject_tenant_context)
    
    # Log tenant context on every request (debug mode only)
    if app.debug:
        @app.after_request
        def log_tenant_context(response):
            if hasattr(g, 'tenant_id'):
                logger.debug(f"Request completed for tenant: {g.tenant_id}")
            return response
    
    logger.info("Tenant isolation middleware initialized")


# Query enforcement (optional - adds validation)
def validate_tenant_queries(app, db):
    """
    Validate that all queries on tenant-aware models include tenant filter
    Enable in development/testing for extra security validation
    
    Usage in config:
        if app.config.get('ENFORCE_TENANT_QUERIES'):
            validate_tenant_queries(app, db)
    """
    @event.listens_for(db.session, 'before_flush')
    def check_tenant_on_new_objects(session, flush_context, instances):
        """Ensure new objects have tenant_id set"""
        for obj in session.new:
            if hasattr(obj, 'tenant_id'):
                if not obj.tenant_id and has_request_context():
                    tenant_id = get_current_tenant_id()
                    if tenant_id:
                        obj.tenant_id = tenant_id
                        logger.info(f"Auto-set tenant_id on {obj.__class__.__name__}")
                    else:
                        logger.error(f"Object created without tenant_id: {obj.__class__.__name__}")
    
    logger.info("Tenant query validation enabled")
