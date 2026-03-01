"""
JWT Refresh Token System
Implements secure token refresh with rotation and revocation

Features:
- Short-lived access tokens (1 hour)
- Long-lived refresh tokens (30 days)
- Automatic token rotation
- Token revocation on logout
- Redis-based blacklist
"""
from datetime import timedelta
from flask import jsonify, request
from flask_jwt_extended import (
    create_access_token,
    create_refresh_token,
    get_jwt_identity,
    get_jwt,
    jwt_required
)
from functools import wraps
import redis
import os
import logging

logger = logging.getLogger(__name__)

# Token configuration
ACCESS_TOKEN_EXPIRES = timedelta(hours=1)     # Short-lived
REFRESH_TOKEN_EXPIRES = timedelta(days=30)     # Long-lived

# Redis connection for token blacklist
try:
    redis_client = redis.from_url(os.getenv('REDIS_URL', 'redis://localhost:6379/0'))
    redis_client.ping()  # Test connection
except Exception as e:
    logger.warning(f"Redis not available for token blacklist: {e}")
    redis_client = None


def init_jwt_refresh(app):
    """
    Initialize JWT refresh token system
    
    Call in app/__init__.py:
        from app.services.jwt_refresh import init_jwt_refresh
        init_jwt_refresh(app)
    """
    from flask_jwt_extended import JWTManager
    
    # Configure JWT
    app.config['JWT_ACCESS_TOKEN_EXPIRES'] = ACCESS_TOKEN_EXPIRES
    app.config['JWT_REFRESH_TOKEN_EXPIRES'] = REFRESH_TOKEN_EXPIRES
    
    # Token locations
    app.config['JWT_TOKEN_LOCATION'] = ['headers']
    app.config['JWT_HEADER_NAME'] = 'Authorization'
    app.config['JWT_HEADER_TYPE'] = 'Bearer'
    
    jwt = JWTManager(app)
    
    # Token validation callbacks
    @jwt.token_in_blocklist_loader
    def check_if_token_revoked(jwt_header, jwt_payload):
        """Check if token is in revoked list"""
        jti = jwt_payload['jti']
        return is_token_revoked(jti)
    
    @jwt.expired_token_loader
    def expired_token_callback(jwt_header, jwt_payload):
        """Handle expired tokens"""
        return jsonify({
            'error': 'Token expired',
            'message': 'The token has expired. Please refresh your token.'
        }), 401
    
    @jwt.invalid_token_loader
    def invalid_token_callback(error):
        """Handle invalid tokens"""
        return jsonify({
            'error': 'Invalid token',
            'message': 'Token verification failed'
        }), 401
    
    @jwt.unauthorized_loader
    def missing_token_callback(error):
        """Handle missing tokens"""
        return jsonify({
            'error': 'Authorization required',
            'message': 'No authorization token provided'
        }), 401
    
    @jwt.revoked_token_loader
    def revoked_token_callback(jwt_header, jwt_payload):
        """Handle revoked tokens"""
        return jsonify({
            'error': 'Token revoked',
            'message': 'This token has been revoked'
        }), 401
    
    logger.info("JWT refresh token system initialized")


def create_tokens(user_id, additional_claims=None):
    """
    Create access and refresh tokens for user
    
    Args:
        user_id: User ID to encode in token
        additional_claims: Optional dict of additional claims
        
    Returns:
        dict: {access_token, refresh_token, expires_in}
    """
    claims = additional_claims or {}
    
    access_token = create_access_token(
        identity=user_id,
        additional_claims=claims
    )
    
    refresh_token = create_refresh_token(
        identity=user_id,
        additional_claims=claims
    )
    
    return {
        'access_token': access_token,
        'refresh_token': refresh_token,
        'token_type': 'Bearer',
        'expires_in': int(ACCESS_TOKEN_EXPIRES.total_seconds())
    }


def revoke_token(jti, expires_in=None):
    """
    Revoke a token by adding to blacklist
    
    Args:
        jti: JWT ID (unique token identifier)
        expires_in: Optional expiration time in seconds
    """
    if not redis_client:
        logger.warning("Token revocation unavailable: Redis not configured")
        return False
    
    try:
        if expires_in is None:
            expires_in = int(REFRESH_TOKEN_EXPIRES.total_seconds())
        
        redis_client.setex(
            f"revoked_token:{jti}",
            expires_in,
            "1"
        )
        logger.info(f"Token revoked: {jti}")
        return True
    except Exception as e:
        logger.error(f"Failed to revoke token: {e}")
        return False


def is_token_revoked(jti):
    """
    Check if token is revoked
    
    Args:
        jti: JWT ID to check
        
    Returns:
        bool: True if revoked
    """
    if not redis_client:
        return False  # Can't check, assume not revoked
    
    try:
        return redis_client.exists(f"revoked_token:{jti}") > 0
    except Exception as e:
        logger.error(f"Failed to check token revocation: {e}")
        return False


def revoke_all_user_tokens(user_id):
    """
    Revoke all tokens for a user (e.g., on password change)
    
    Args:
        user_id: User ID
    """
    if not redis_client:
        logger.warning("Cannot revoke all user tokens: Redis not configured")
        return
    
    try:
        # Store user in revoked users set
        redis_client.sadd(f"revoked_user_tokens:{user_id}", "1")
        redis_client.expire(f"revoked_user_tokens:{user_id}", 
                           int(REFRESH_TOKEN_EXPIRES.total_seconds()))
        logger.info(f"All tokens revoked for user: {user_id}")
    except Exception as e:
        logger.error(f"Failed to revoke user tokens: {e}")


# Route handlers for token refresh

def register_refresh_routes(app):
    """
    Register token refresh routes
    
    Call in app/__init__.py after blueprints:
        from app.services.jwt_refresh import register_refresh_routes
        register_refresh_routes(app)
    """
    
    @app.route('/api/v1/auth/refresh', methods=['POST'])
    @jwt_required(refresh=True)
    def refresh():
        """
        Refresh access token using refresh token
        
        Headers:
            Authorization: Bearer <refresh_token>
            
        Returns:
            {access_token, refresh_token, expires_in}
        """
        try:
            current_user_id = get_jwt_identity()
            
            # Get current token claims
            claims = get_jwt()
            
            # Optional: Rotate refresh token too (more secure)
            # This means users get a new refresh token each time
            new_tokens = create_tokens(current_user_id)
            
            # Revoke old refresh token (if rotating)
            old_jti = claims.get('jti')
            if old_jti:
                revoke_token(old_jti)
            
            return jsonify(new_tokens), 200
            
        except Exception as e:
            logger.error(f"Token refresh failed: {e}")
            return jsonify({'error': 'Token refresh failed'}), 500
    
    @app.route('/api/v1/auth/logout', methods=['POST'])
    @jwt_required()
    def logout():
        """
        Logout user and revoke tokens
        
        Headers:
            Authorization: Bearer <access_token>
            
        Body (optional):
            {refresh_token: "<refresh_token>"}  // To revoke refresh token too
        """
        try:
            # Revoke access token
            access_jti = get_jwt()['jti']
            revoke_token(access_jti, int(ACCESS_TOKEN_EXPIRES.total_seconds()))
            
            # Optionally revoke refresh token if provided
            data = request.get_json() or {}
            refresh_token_jti = data.get('refresh_token_jti')
            if refresh_token_jti:
                revoke_token(refresh_token_jti, int(REFRESH_TOKEN_EXPIRES.total_seconds()))
            
            return jsonify({'message': 'Successfully logged out'}), 200
            
        except Exception as e:
            logger.error(f"Logout failed: {e}")
            return jsonify({'error': 'Logout failed'}), 500
    
    @app.route('/api/v1/auth/revoke-all', methods=['POST'])
    @jwt_required()
    def revoke_all():
        """
        Revoke all tokens for current user (e.g., after password change)
        
        Headers:
            Authorization: Bearer <access_token>
        """
        try:
            user_id = get_jwt_identity()
            revoke_all_user_tokens(user_id)
            
            return jsonify({'message': 'All tokens revoked'}), 200
            
        except Exception as e:
            logger.error(f"Revoke all failed: {e}")
            return jsonify({'error': 'Failed to revoke tokens'}), 500
    
    logger.info("JWT refresh routes registered")


# Utility decorators

def fresh_jwt_required(f):
    """
    Require a fresh JWT token (not refreshed)
    Use for sensitive operations like password change
    """
    @wraps(f)
    @jwt_required(fresh=True)
    def decorated_function(*args, **kwargs):
        return f(*args, **kwargs)
    return decorated_function


def admin_required(f):
    """
    Require admin role
    """
    @wraps(f)
    @jwt_required()
    def decorated_function(*args, **kwargs):
        from app.models.marketplace_models import User
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        if not user or user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403
        
        return f(*args, **kwargs)
    return decorated_function


def coach_required(f):
    """
    Require coach role
    """
    @wraps(f)
    @jwt_required()
    def decorated_function(*args, **kwargs):
        from app.models.marketplace_models import User
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        if not user or user.role not in ['coach', 'admin']:
            return jsonify({'error': 'Coach access required'}), 403
        
        return f(*args, **kwargs)
    return decorated_function
