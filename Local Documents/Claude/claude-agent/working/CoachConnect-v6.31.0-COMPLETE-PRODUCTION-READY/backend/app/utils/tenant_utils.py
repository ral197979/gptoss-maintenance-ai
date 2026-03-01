"""
Tenant Scoping Utilities
Helper functions for multi-tenant data isolation
"""

from flask import g
from functools import wraps
from sqlalchemy.orm import Query


def get_tenant_id():
    """Get current tenant ID from Flask g object"""
    return getattr(g, 'tenant_id', None)


def scope_to_tenant(query, model):
    """
    Scope a SQLAlchemy query to the current tenant.
    
    Args:
        query: SQLAlchemy Query object
        model: Model class that has tenant_id
        
    Returns:
        Scoped query
    """
    tenant_id = get_tenant_id()
    if tenant_id:
        return query.filter(model.tenant_id == tenant_id)
    return query


def require_tenant_scope(f):
    """
    Decorator to ensure tenant context exists.
    Use on routes that need tenant isolation.
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not get_tenant_id():
            from flask import jsonify
            return jsonify({'error': 'Tenant context required'}), 400
        return f(*args, **kwargs)
    return decorated_function


class TenantScopedQuery:
    """
    Helper class for building tenant-scoped queries.
    
    Usage:
        users = TenantScopedQuery(User).filter_by(is_active=True).all()
    """
    
    def __init__(self, model):
        self.model = model
        self.query = model.query
        
        # Auto-scope to tenant if model has tenant_id
        if hasattr(model, 'tenant_id'):
            tenant_id = get_tenant_id()
            if tenant_id:
                self.query = self.query.filter(model.tenant_id == tenant_id)
    
    def filter(self, *args, **kwargs):
        self.query = self.query.filter(*args, **kwargs)
        return self
    
    def filter_by(self, **kwargs):
        self.query = self.query.filter_by(**kwargs)
        return self
    
    def first(self):
        return self.query.first()
    
    def all(self):
        return self.query.all()
    
    def paginate(self, *args, **kwargs):
        return self.query.paginate(*args, **kwargs)
    
    def get(self, id):
        return self.query.get(id)
    
    def count(self):
        return self.query.count()


# Convenience function
def tenant_query(model):
    """Quick way to create a tenant-scoped query"""
    return TenantScopedQuery(model)
