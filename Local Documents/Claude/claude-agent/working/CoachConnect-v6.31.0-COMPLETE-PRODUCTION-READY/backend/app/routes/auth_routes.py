"""
Authentication Routes
Handles registration, login, email verification, and password reset.
"""

import re
import logging
import secrets
from datetime import datetime
from flask import Blueprint, request, jsonify
from flask_jwt_extended import (
    create_access_token, create_refresh_token,
    jwt_required, get_jwt_identity
)
from app.models.marketplace_models import db
from app.models.marketplace_models import User
from app.email.email_service import EmailService

logger = logging.getLogger(__name__)
auth_bp = Blueprint('auth', __name__, url_prefix='/api/auth')

MIN_PASSWORD_LENGTH = 8

@auth_bp.route('/register', methods=['POST'])
def register():
    """Register new user"""
    try:
        data = request.get_json()
        
        # Validation
        required_fields = ['email', 'password', 'first_name', 'last_name']
        if not all(field in data for field in required_fields):
            return jsonify({'error': 'Missing required fields'}), 400
        
        # Validate password strength
        password = data['password']
        if len(password) < MIN_PASSWORD_LENGTH:
            return jsonify({'error': f'Password must be at least {MIN_PASSWORD_LENGTH} characters'}), 400
        if not re.search(r'[A-Z]', password):
            return jsonify({'error': 'Password must contain at least one uppercase letter'}), 400
        if not re.search(r'[a-z]', password):
            return jsonify({'error': 'Password must contain at least one lowercase letter'}), 400
        if not re.search(r'[0-9]', password):
            return jsonify({'error': 'Password must contain at least one digit'}), 400

        # Check if user exists
        if User.query.filter_by(email=data['email']).first():
            return jsonify({'error': 'Email already registered'}), 409

        # Create user
        user = User(
            email=data['email'],
            first_name=data['first_name'],
            last_name=data['last_name'],
            role=data.get('role', 'user')
        )
        user.set_password(data['password'])
        
        # Generate email verification token
        user.email_verification_token = secrets.token_urlsafe(32)
        user.email_verification_sent_at = datetime.utcnow()
        
        db.session.add(user)
        db.session.commit()
        
        # Send verification email
        try:
            EmailService.send_verification_email(user, user.email_verification_token)
        except Exception as e:
            logger.error(f"Failed to send verification email: {e}")
        
        # Create tokens
        access_token = create_access_token(identity=user.id)
        refresh_token = create_refresh_token(identity=user.id)

        return jsonify({
            'message': 'User created successfully. Please verify your email.',
            'user': user.to_dict(),
            'access_token': access_token,
            'refresh_token': refresh_token,
        }), 201

    except Exception as e:
        db.session.rollback()
        logger.error(f"Registration error: {e}")
        return jsonify({'error': 'Registration failed'}), 500

@auth_bp.route('/verify-email/<token>', methods=['GET'])
def verify_email(token):
    """Verify email address"""
    try:
        user = User.query.filter_by(email_verification_token=token).first()
        
        if not user:
            return jsonify({'error': 'Invalid verification token'}), 400
        
        # Check if token expired (24 hours)
        if user.email_verification_sent_at:
            elapsed = datetime.utcnow() - user.email_verification_sent_at
            if elapsed.total_seconds() > 86400:  # 24 hours
                return jsonify({'error': 'Verification token expired'}), 400
        
        user.email_verified = True
        user.email_verification_token = None
        db.session.commit()
        
        return jsonify({'message': 'Email verified successfully'}), 200
        
    except Exception as e:
        db.session.rollback()
        logger.error(f"Email verification error: {e}")
        return jsonify({'error': 'Verification failed'}), 500

@auth_bp.route('/resend-verification', methods=['POST'])
@jwt_required()
def resend_verification():
    """Resend verification email"""
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        if user.email_verified:
            return jsonify({'message': 'Email already verified'}), 200
        
        # Generate new token
        user.email_verification_token = secrets.token_urlsafe(32)
        user.email_verification_sent_at = datetime.utcnow()
        db.session.commit()
        
        # Send email
        EmailService.send_verification_email(user, user.email_verification_token)
        
        return jsonify({'message': 'Verification email sent'}), 200
        
    except Exception as e:
        logger.error(f"Resend verification error: {e}")
        return jsonify({'error': 'Failed to resend verification email'}), 500

@auth_bp.route('/forgot-password', methods=['POST'])
def forgot_password():
    """Request password reset"""
    try:
        data = request.get_json()
        email = data.get('email')
        
        if not email:
            return jsonify({'error': 'Email required'}), 400
        
        user = User.query.filter_by(email=email).first()
        
        if user:
            # Generate reset token
            user.password_reset_token = secrets.token_urlsafe(32)
            user.password_reset_sent_at = datetime.utcnow()
            db.session.commit()
            
            # Send reset email
            try:
                EmailService.send_password_reset(user, user.password_reset_token)
            except Exception as e:
                logger.error(f"Failed to send reset email: {e}")
        
        # Always return success (don't reveal if email exists)
        return jsonify({
            'message': 'If that email exists, a password reset link has been sent'
        }), 200
        
    except Exception as e:
        logger.error(f"Forgot password error: {e}")
        return jsonify({'error': 'Request failed'}), 500

@auth_bp.route('/reset-password', methods=['POST'])
def reset_password():
    """Reset password with token"""
    try:
        data = request.get_json()
        token = data.get('token')
        new_password = data.get('password')
        
        if not token or not new_password:
            return jsonify({'error': 'Token and password required'}), 400
        
        user = User.query.filter_by(password_reset_token=token).first()
        
        if not user:
            return jsonify({'error': 'Invalid reset token'}), 400
        
        # Check expiration (1 hour)
        if user.password_reset_sent_at:
            elapsed = datetime.utcnow() - user.password_reset_sent_at
            if elapsed.total_seconds() > 3600:  # 1 hour
                return jsonify({'error': 'Reset token expired'}), 400
        
        # Reset password
        user.set_password(new_password)
        user.password_reset_token = None
        user.password_reset_sent_at = None
        db.session.commit()
        
        return jsonify({'message': 'Password reset successfully'}), 200
        
    except Exception as e:
        db.session.rollback()
        logger.error(f"Password reset error: {e}")
        return jsonify({'error': 'Password reset failed'}), 500

@auth_bp.route('/login', methods=['POST'])
def login():
    """User login"""
    try:
        data = request.get_json()
        email = data.get('email')
        password = data.get('password')
        
        if not email or not password:
            return jsonify({'error': 'Email and password required'}), 400
        
        user = User.query.filter_by(email=email).first()
        
        if not user or not user.check_password(password):
            return jsonify({'error': 'Invalid credentials'}), 401
        
        access_token = create_access_token(identity=user.id)
        refresh_token = create_refresh_token(identity=user.id)

        return jsonify({
            'message': 'Login successful',
            'user': user.to_dict(),
            'access_token': access_token,
            'refresh_token': refresh_token,
            'email_verified': user.email_verified,
        }), 200

    except Exception as e:
        logger.error(f"Login error: {e}")
        return jsonify({'error': 'Login failed'}), 500
