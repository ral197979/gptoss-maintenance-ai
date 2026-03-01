"""
User Routes for CoachConnect v4.7.0
User profile management and preferences
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash

from app.models.marketplace_models import db, User
from app.models.coach_models import CoachProfile
from app.models.notification import Notification
from app.services.email_service import send_email
from app.services.storage_service import storage_service

user_bp = Blueprint('users', __name__, url_prefix='/api/v1/users')


# ===== PROFILE MANAGEMENT =====

@user_bp.route('/profile', methods=['GET'])
@jwt_required()
def get_profile():
    """Get current user's profile"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        profile_data = user.to_dict()
        
        # Include coach profile if exists
        coach_profile = CoachProfile.query.filter_by(user_id=current_user_id).first()
        if coach_profile:
            profile_data['coach_profile'] = coach_profile.to_dict()
        
        return jsonify({
            'success': True,
            'data': profile_data
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching profile: {str(e)}")
        return jsonify({'error': 'Failed to fetch profile'}), 500


@user_bp.route('/profile', methods=['PUT'])
@jwt_required()
def update_profile():
    """Update user profile"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        data = request.get_json()
        
        # Update allowed fields
        if 'username' in data:
            # Check username uniqueness
            existing = User.query.filter(
                User.username == data['username'],
                User.id != current_user_id
            ).first()
            if existing:
                return jsonify({'error': 'Username already taken'}), 400
            user.username = data['username']
        
        if 'email' in data:
            # Check email uniqueness
            existing = User.query.filter(
                User.email == data['email'],
                User.id != current_user_id
            ).first()
            if existing:
                return jsonify({'error': 'Email already taken'}), 400
            user.email = data['email']
            user.is_verified = False  # Re-verify email
        
        if 'phone' in data:
            user.phone = data['phone']
        
        if 'first_name' in data:
            user.first_name = data['first_name']
        
        if 'last_name' in data:
            user.last_name = data['last_name']
        
        if 'bio' in data:
            user.bio = data['bio']
        
        if 'avatar_url' in data:
            user.avatar_url = data['avatar_url']
        
        if 'timezone' in data:
            user.timezone = data['timezone']
        
        if 'language' in data:
            user.language = data['language']
        
        user.updated_at = datetime.utcnow()
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Profile updated successfully',
            'data': user.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error updating profile: {str(e)}")
        return jsonify({'error': 'Failed to update profile'}), 500


@user_bp.route('/profile/avatar', methods=['POST'])
@jwt_required()
def upload_avatar():
    """Upload user avatar (file or URL)"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        # Check if file is uploaded
        if 'file' in request.files:
            file = request.files['file']
            
            if file.filename == '':
                return jsonify({'error': 'No file selected'}), 400
            
            # Read file data
            file_data = file.read()
            filename = file.filename
            
            # Save avatar using storage service
            result = storage_service.save_avatar(file_data, filename, current_user_id)
            
            if not result:
                return jsonify({'error': 'Failed to save avatar'}), 500
            
            # Update user avatar URL
            user.avatar_url = result['url']
            db.session.commit()
            
            return jsonify({
                'success': True,
                'message': 'Avatar uploaded successfully',
                'data': {
                    'avatar_url': result['url'],
                    'thumbnail_url': result.get('thumbnail_url')
                }
            }), 200
        
        # Fallback: Accept URL for backward compatibility
        data = request.get_json() or {}
        avatar_url = data.get('avatar_url')
        
        if not avatar_url:
            return jsonify({'error': 'File or avatar URL required'}), 400
        
        user.avatar_url = avatar_url
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Avatar updated successfully',
            'data': {'avatar_url': avatar_url}
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error uploading avatar: {str(e)}")
        return jsonify({'error': 'Failed to upload avatar'}), 500


# ===== PASSWORD MANAGEMENT =====

@user_bp.route('/change-password', methods=['POST'])
@jwt_required()
def change_password():
    """Change user password"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        data = request.get_json()
        current_password = data.get('current_password')
        new_password = data.get('new_password')
        
        if not current_password or not new_password:
            return jsonify({'error': 'Current and new password required'}), 400
        
        # Verify current password
        if not check_password_hash(user.password_hash, current_password):
            return jsonify({'error': 'Current password is incorrect'}), 400
        
        # Validate new password
        if len(new_password) < 8:
            return jsonify({'error': 'Password must be at least 8 characters'}), 400
        
        # Update password
        user.password_hash = generate_password_hash(new_password)
        user.updated_at = datetime.utcnow()
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Password changed successfully'
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error changing password: {str(e)}")
        return jsonify({'error': 'Failed to change password'}), 500


# ===== PREFERENCES =====

@user_bp.route('/preferences', methods=['GET'])
@jwt_required()
def get_preferences():
    """Get user preferences"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        preferences = user.preferences or {}
        
        return jsonify({
            'success': True,
            'data': preferences
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching preferences: {str(e)}")
        return jsonify({'error': 'Failed to fetch preferences'}), 500


@user_bp.route('/preferences', methods=['PUT'])
@jwt_required()
def update_preferences():
    """Update user preferences"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        data = request.get_json()
        
        # Merge with existing preferences
        current_prefs = user.preferences or {}
        current_prefs.update(data)
        
        user.preferences = current_prefs
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Preferences updated successfully',
            'data': current_prefs
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error updating preferences: {str(e)}")
        return jsonify({'error': 'Failed to update preferences'}), 500


# ===== NOTIFICATIONS =====

@user_bp.route('/notifications', methods=['GET'])
@jwt_required()
def get_notifications():
    """Get user notifications"""
    try:
        current_user_id = get_jwt_identity()
        
        # Get pagination parameters
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 20, type=int)
        unread_only = request.args.get('unread_only', 'false').lower() == 'true'
        
        # Build query
        query = Notification.query.filter_by(user_id=current_user_id)
        
        if unread_only:
            query = query.filter_by(read=False)
        
        # Order by newest first
        query = query.order_by(Notification.created_at.desc())
        
        # Paginate
        paginated = query.paginate(page=page, per_page=per_page, error_out=False)
        notifications = [n.to_dict() for n in paginated.items]
        
        # Get unread count
        unread_count = Notification.query.filter_by(
            user_id=current_user_id,
            read=False
        ).count()
        
        return jsonify({
            'success': True,
            'data': notifications,
            'pagination': {
                'page': page,
                'per_page': per_page,
                'total': paginated.total,
                'pages': paginated.pages
            },
            'unread_count': unread_count
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching notifications: {str(e)}")
        return jsonify({'error': 'Failed to fetch notifications'}), 500


@user_bp.route('/notifications/<int:notification_id>/read', methods=['POST'])
@jwt_required()
def mark_notification_read(notification_id):
    """Mark a notification as read"""
    try:
        current_user_id = get_jwt_identity()
        
        notification = Notification.query.filter_by(
            id=notification_id,
            user_id=current_user_id
        ).first()
        
        if not notification:
            return jsonify({'error': 'Notification not found'}), 404
        
        notification.read = True
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Notification marked as read'
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error marking notification as read: {str(e)}")
        return jsonify({'error': 'Failed to mark notification as read'}), 500


@user_bp.route('/notifications/read-all', methods=['POST'])
@jwt_required()
def mark_all_notifications_read():
    """Mark all notifications as read"""
    try:
        current_user_id = get_jwt_identity()
        
        Notification.query.filter_by(
            user_id=current_user_id,
            read=False
        ).update({'read': True})
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'All notifications marked as read'
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error marking all notifications as read: {str(e)}")
        return jsonify({'error': 'Failed to mark notifications as read'}), 500


@user_bp.route('/notifications/settings', methods=['GET'])
@jwt_required()
def get_notification_settings():
    """Get notification settings"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        settings = user.notification_settings or {
            'email_notifications': True,
            'sms_notifications': False,
            'push_notifications': True,
            'booking_updates': True,
            'messages': True,
            'reviews': True,
            'marketing': False
        }
        
        return jsonify({
            'success': True,
            'data': settings
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching notification settings: {str(e)}")
        return jsonify({'error': 'Failed to fetch notification settings'}), 500


@user_bp.route('/notifications/settings', methods=['PUT'])
@jwt_required()
def update_notification_settings():
    """Update notification settings"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        data = request.get_json()
        user.notification_settings = data
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Notification settings updated',
            'data': data
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error updating notification settings: {str(e)}")
        return jsonify({'error': 'Failed to update notification settings'}), 500


# ===== ACCOUNT MANAGEMENT =====

@user_bp.route('/deactivate', methods=['POST'])
@jwt_required()
def deactivate_account():
    """Deactivate user account"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        data = request.get_json()
        reason = data.get('reason', '')
        
        user.is_active = False
        user.deactivated_at = datetime.utcnow()
        user.deactivation_reason = reason
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Account deactivated successfully'
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error deactivating account: {str(e)}")
        return jsonify({'error': 'Failed to deactivate account'}), 500


@user_bp.route('/delete', methods=['DELETE'])
@jwt_required()
def delete_account():
    """Delete user account (soft delete)"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        data = request.get_json()
        password = data.get('password')
        
        # Verify password
        if not check_password_hash(user.password_hash, password):
            return jsonify({'error': 'Password incorrect'}), 400
        
        user.is_active = False
        user.is_deleted = True
        user.deleted_at = datetime.utcnow()
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Account deleted successfully'
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error deleting account: {str(e)}")
        return jsonify({'error': 'Failed to delete account'}), 500


# ===== PUBLIC PROFILE =====

@user_bp.route('/<user_id>', methods=['GET'])
def get_public_profile(user_id):
    """Get public user profile"""
    try:
        user = User.query.get(user_id)
        if not user or not user.is_active:
            return jsonify({'error': 'User not found'}), 404
        
        # Return limited public data
        public_data = {
            'id': user.id,
            'username': user.username,
            'avatar_url': user.avatar_url,
            'bio': user.bio,
            'created_at': user.created_at.isoformat() if user.created_at else None
        }
        
        # Include coach profile if public
        coach_profile = CoachProfile.query.filter_by(user_id=user_id).first()
        if coach_profile and coach_profile.is_active:
            public_data['coach_profile'] = coach_profile.to_dict()
        
        return jsonify({
            'success': True,
            'data': public_data
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching public profile: {str(e)}")
        return jsonify({'error': 'Failed to fetch profile'}), 500
