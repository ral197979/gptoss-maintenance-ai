"""
Authentication Routes
"""
import os
from flask import Blueprint, request, jsonify, g
import logging
logger = logging.getLogger(__name__)
from backend.models import db
from backend.models.user import User
from backend.models.provider import Provider
from backend.utils.validation import validate_request, UserRegistrationSchema, UserLoginSchema
from backend.utils.jwt_utils import create_access_token, create_refresh_token, decode_token
from backend.utils.errors import ValidationError, UnauthorizedError, ConflictError
from backend.middleware.auth import require_auth
from backend.utils.token_blacklist import blacklist_token, is_blacklisted
from backend.extensions import limiter

auth_bp = Blueprint('auth', __name__)


def _is_admin_email(email: str) -> bool:
    admins = (os.getenv('ADMIN_EMAILS') or '').lower().split(',') if os.getenv('ADMIN_EMAILS') else []
    admins = [e.strip() for e in admins if e.strip()]
    return email.lower() in admins

@auth_bp.route('/register', methods=['POST'])
@limiter.limit("5 per hour")
@validate_request(UserRegistrationSchema)
def register():
    """Register new user"""
    data = g.validated_data
    
    # Check if user already exists
    if User.query.filter_by(email=data['email']).first():
        raise ConflictError('Email already registered')
    
    # Create new user
    user = User(
        email=data['email'],
        full_name=data['full_name'],
        phone=data.get('phone'),
        default_location=data.get('default_location')
    )
    user.set_password(data['password'])

    try:
        user.save()

        # FC-02: Send welcome + email verification on successful registration.
        # Uses email_notifications (Flask-Mail) which works with any SMTP provider.
        # Graceful fallback: registration succeeds even if email config is absent.
        try:
            from backend.utils.email_notifications import send_welcome_email
            frontend_url = os.getenv('FRONTEND_URL', 'https://app.swiftfix.ph')
            import secrets as _secrets
            verify_token = _secrets.token_urlsafe(32)
            activation_url = f"{frontend_url}/verify-email?token={verify_token}"
            send_welcome_email(
                user_email=user.email,
                user_name=user.full_name or user.email,
                activation_url=activation_url,
            )
        except Exception as _email_err:
            import logging as _log
            _log.getLogger(__name__).warning(
                f"Welcome email failed for {user.email}: {_email_err}. "
                "Registration succeeded — configure MAIL_SERVER to enable emails."
            )
        
        # Create tokens
        access_token = create_access_token(user.id, user.email, additional_claims={'actor': ('admin' if _is_admin_email(user.email) else 'user')})
        refresh_token = create_refresh_token(user.id, user.email)
        
        return jsonify({
            'success': True,
            'message': 'User registered successfully',
            'user': user.to_dict(),
            'access_token': access_token,
            'refresh_token': refresh_token
        }), 201
        
    except Exception as e:
        db.session.rollback()
        raise ValidationError('Registration failed')


@auth_bp.route('/login', methods=['POST'])
@limiter.limit("10 per hour")
@validate_request(UserLoginSchema)
def login():
    """User login"""
    data = g.validated_data
    
    # Find user
    user = User.query.filter_by(email=data['email']).first()
    
    if not user or user.is_locked():
        raise UnauthorizedError('Invalid credentials or account locked')
    
    # Check password
    if not user.check_password(data['password']):
        user.record_failed_login()
        raise UnauthorizedError('Invalid credentials')
    
    # Check if account is active
    if not user.is_active:
        raise UnauthorizedError('Account is inactive')

    # FC-02: Email must be verified before login is permitted
    # SEC: Use the same generic error message to prevent user enumeration
    # (attacker cannot distinguish "unverified" from "invalid credentials")
    if hasattr(user, 'email_verified_at') and user.email_verified_at is None:
        if not _is_admin_email(user.email):
            raise UnauthorizedError('Invalid credentials')
    
    # Record successful login
    user.record_login(request.remote_addr)

    # v25.9.1: If 2FA is enabled, issue a short-lived challenge token instead of
    # full access token. Client must call POST /auth/2fa/verify to complete login.
    if getattr(user, 'totp_enabled', False):
        try:
            from backend.routes.two_factor import _issue_challenge_token
            challenge_token = _issue_challenge_token(user.id)
            return jsonify({
                'success':          True,
                'requires_2fa':     True,
                'challenge_token':  challenge_token,
                'message':          'Enter your 6-digit authenticator code to complete login.',
            }), 200
        except Exception as _2fa_err:
            logger.warning('2FA challenge token issue failed (falling through): %s', _2fa_err)

    # Create tokens
    access_token = create_access_token(user.id, user.email, additional_claims={'actor': ('admin' if _is_admin_email(user.email) else 'user')})
    refresh_token = create_refresh_token(user.id, user.email)
    
    return jsonify({
        'success': True,
        'message': 'Login successful',
        'user': user.to_dict(),
        'access_token': access_token,
        'refresh_token': refresh_token
    }), 200


@auth_bp.route('/refresh', methods=['POST'])
@limiter.limit("20 per hour")
def refresh():
    """Refresh access token"""
    data = request.get_json() or {}
    refresh_token = data.get('refresh_token')
    
    if not refresh_token:
        raise ValidationError('Refresh token required')
    
    # Decode refresh token
    payload = decode_token(refresh_token)
    
    if not payload or payload.get('type') != 'refresh':
        raise UnauthorizedError('Invalid refresh token')

    # SEC-02: Check token blacklist (covers logged-out tokens)
    if is_blacklisted(payload):
        raise UnauthorizedError('Refresh token has been revoked')

    # Verify user still exists and is active
    user = User.query.get(payload['user_id'])
    if not user or not user.is_active:
        raise UnauthorizedError('User not found or inactive')
    
    # Create new access token
    access_token = create_access_token(user.id, user.email, additional_claims={'actor': ('admin' if _is_admin_email(user.email) else 'user')})
    
    return jsonify({
        'success': True,
        'access_token': access_token
    }), 200


@auth_bp.route('/me', methods=['GET'])
@require_auth
def get_current_user():
    """Get current user profile"""
    user = User.query.get(g.user_id)
    
    if not user:
        raise UnauthorizedError('User not found')
    
    return jsonify({
        'success': True,
        'user': user.to_dict(include_sensitive=True)
    }), 200


@auth_bp.route('/me', methods=['PUT'])
@require_auth
@limiter.limit("60 per hour")
def update_profile():
    """Update user profile"""
    user = User.query.get(g.user_id)
    
    if not user:
        raise UnauthorizedError('User not found')
    
    data = request.get_json()
    if not data or not isinstance(data, dict):
        raise ValidationError('Request body must be a JSON object')

    # Update allowed fields with type/length validation
    allowed_fields = ['full_name', 'phone', 'default_location']
    for field in allowed_fields:
        if field in data:
            value = data[field]
            if value is not None:
                if not isinstance(value, str):
                    raise ValidationError(f'{field} must be a string')
                if len(value) > 200:
                    raise ValidationError(f'{field} must be 200 characters or fewer')
            setattr(user, field, value)
    
    try:
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Profile updated successfully',
            'user': user.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        raise ValidationError('Profile update failed')


@auth_bp.route('/change-password', methods=['POST'])
@require_auth
@limiter.limit("3 per hour")
def change_password():
    """Change user password"""
    user = User.query.get(g.user_id)
    
    if not user:
        raise UnauthorizedError('User not found')
    
    data = request.get_json() or {}
    current_password = data.get('current_password')
    new_password = data.get('new_password')
    
    if not current_password or not new_password:
        raise ValidationError('Current and new password required')
    
    # Verify current password
    if not user.check_password(current_password):
        raise UnauthorizedError('Current password is incorrect')
    
    # Set new password
    try:
        user.set_password(new_password)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Password changed successfully'
        }), 200
        
    except ValueError:
        raise ValidationError('Invalid password format')
    except Exception as e:
        db.session.rollback()
        raise ValidationError('Password change failed')


@auth_bp.route('/logout', methods=['POST'])
@require_auth
@limiter.limit("60 per hour")
def logout():
    """Logout user — blacklists refresh token so it cannot be reused (SEC-02)"""
    from backend.utils.jwt_utils import decode_token

    data = request.get_json() or {}
    refresh_token = data.get('refresh_token')
    if refresh_token:
        payload = decode_token(refresh_token)
        if payload and payload.get('type') == 'refresh':
            blacklist_token(payload)

    return jsonify({
        'success': True,
        'message': 'Logged out successfully'
    }), 200


# ---------------------------------------------------------------------------
# FC-01: Password Reset Routes
# ---------------------------------------------------------------------------

@auth_bp.route('/forgot-password', methods=['POST'])
@limiter.limit("5 per hour")
def forgot_password():
    """Request a password reset email."""
    from backend.utils.jwt_utils import create_password_reset_token
    from backend.utils.email_notifications import send_password_reset

    data = request.get_json() or {}
    email = (data.get('email') or '').strip().lower()

    if not email:
        raise ValidationError('Email is required')

    # Always return 200 to avoid user enumeration
    user = User.query.filter_by(email=email).first()
    if user:
        token = create_password_reset_token(user.id, user.email)
        try:
            send_password_reset(user.email, token)
        except Exception:
            # Log but don't expose delivery errors
            pass

    return jsonify({
        'success': True,
        'message': 'If that email exists, a reset link has been sent.'
    }), 200


@auth_bp.route('/reset-password', methods=['POST'])
@limiter.limit("5 per hour")
def reset_password():
    """Consume a password reset token and set a new password."""
    from backend.utils.jwt_utils import decode_token

    data = request.get_json() or {}
    token = (data.get('token') or '').strip()
    new_password = data.get('new_password') or ''

    if not token or not new_password:
        raise ValidationError('token and new_password are required')

    payload = decode_token(token)
    if not payload or payload.get('type') != 'password_reset':
        return jsonify({'success': False, 'error': 'Invalid or expired token'}), 400

    user = User.query.get(payload.get('user_id'))
    if not user or user.email != payload.get('email'):
        return jsonify({'success': False, 'error': 'Invalid or expired token'}), 400

    try:
        user.set_password(new_password)
        db.session.commit()
    except ValueError:
        raise ValidationError('Invalid password format')
    except Exception:
        db.session.rollback()
        return jsonify({'success': False, 'error': 'Password reset failed'}), 500

    return jsonify({'success': True, 'message': 'Password reset successfully'}), 200
