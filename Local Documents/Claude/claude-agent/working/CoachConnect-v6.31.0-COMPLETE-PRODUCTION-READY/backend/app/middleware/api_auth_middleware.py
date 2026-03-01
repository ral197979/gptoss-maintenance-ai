"""API Key Authentication Middleware"""
from flask import request, jsonify, g
from functools import wraps
from app.models.api_key import APIKey
import logging

logger = logging.getLogger(__name__)

def require_api_key(f):
    """Decorator to require valid API key"""
    @wraps(f)
    def decorated(*args, **kwargs):
        api_key = request.headers.get('X-API-Key')
        
        if not api_key:
            return jsonify({'error': 'API key required'}), 401
        
        key_obj = APIKey.query.filter_by(key=api_key, is_active=True).first()
        
        if not key_obj:
            return jsonify({'error': 'Invalid API key'}), 401
        
        if key_obj.is_over_quota():
            return jsonify({'error': 'Monthly quota exceeded'}), 429
        
        g.api_key = key_obj
        g.tenant_id = key_obj.tenant_id
        
        return f(*args, **kwargs)
    
    return decorated
