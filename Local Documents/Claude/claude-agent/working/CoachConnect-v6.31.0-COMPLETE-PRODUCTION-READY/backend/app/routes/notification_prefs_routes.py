"""
Notification Preferences Routes - v6.6.0
Granular notification settings management
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import datetime, time

from app.models.marketplace_models import db, User
from app.models.notification_preferences import NotificationPreferences

notification_prefs_bp = Blueprint('notification_prefs', __name__, url_prefix='/api/v1/notifications/preferences')


@notification_prefs_bp.route('/', methods=['GET'])
@jwt_required()
def get_preferences():
    """Get user's notification preferences"""
    try:
        current_user_id = get_jwt_identity()
        
        prefs = NotificationPreferences.get_or_create(current_user_id)
        
        return jsonify({
            'success': True,
            'data': prefs.to_dict()
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching notification preferences: {str(e)}")
        return jsonify({'error': 'Failed to fetch preferences'}), 500


@notification_prefs_bp.route('/', methods=['PUT'])
@jwt_required()
def update_preferences():
    """Update user's notification preferences"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        prefs = NotificationPreferences.get_or_create(current_user_id)
        
        # Update channel toggles
        if 'channels' in data:
            channels = data['channels']
            if 'email' in channels:
                prefs.email_enabled = channels['email']
            if 'push' in channels:
                prefs.push_enabled = channels['push']
            if 'sms' in channels:
                prefs.sms_enabled = channels['sms']
        
        # Update category preferences
        if 'categories' in data:
            categories = data['categories']
            for category in ['bookings', 'messages', 'reviews', 'payments', 'account', 'marketing']:
                if category in categories:
                    setattr(prefs, category, categories[category])
        
        # Update quiet hours
        if 'quiet_hours' in data:
            quiet_hours = data['quiet_hours']
            if 'enabled' in quiet_hours:
                prefs.quiet_hours_enabled = quiet_hours['enabled']
            if 'start' in quiet_hours:
                try:
                    hour, minute = map(int, quiet_hours['start'].split(':'))
                    prefs.quiet_hours_start = time(hour, minute)
                except (ValueError, AttributeError):
                    pass
            if 'end' in quiet_hours:
                try:
                    hour, minute = map(int, quiet_hours['end'].split(':'))
                    prefs.quiet_hours_end = time(hour, minute)
                except (ValueError, AttributeError):
                    pass
            if 'timezone' in quiet_hours:
                prefs.quiet_hours_timezone = quiet_hours['timezone']
        
        # Update digest settings
        if 'digest' in data:
            digest = data['digest']
            if 'enabled' in digest:
                prefs.digest_enabled = digest['enabled']
            if 'frequency' in digest and digest['frequency'] in ['daily', 'weekly']:
                prefs.digest_frequency = digest['frequency']
            if 'time' in digest:
                try:
                    hour, minute = map(int, digest['time'].split(':'))
                    prefs.digest_time = time(hour, minute)
                except (ValueError, AttributeError):
                    pass
        
        prefs.updated_at = datetime.utcnow()
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Preferences updated successfully',
            'data': prefs.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error updating notification preferences: {str(e)}")
        return jsonify({'error': 'Failed to update preferences'}), 500


@notification_prefs_bp.route('/category/<category>', methods=['PUT'])
@jwt_required()
def update_category_preferences(category):
    """Update preferences for a specific category"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        valid_categories = ['bookings', 'messages', 'reviews', 'payments', 'account', 'marketing']
        if category not in valid_categories:
            return jsonify({'error': f'Invalid category. Must be one of: {", ".join(valid_categories)}'}), 400
        
        prefs = NotificationPreferences.get_or_create(current_user_id)
        
        # Update the specific category
        setattr(prefs, category, data)
        prefs.updated_at = datetime.utcnow()
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': f'{category.capitalize()} preferences updated',
            'data': {category: getattr(prefs, category)}
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error updating category preferences: {str(e)}")
        return jsonify({'error': 'Failed to update category preferences'}), 500


@notification_prefs_bp.route('/test/<channel>', methods=['POST'])
@jwt_required()
def test_notification(channel):
    """Send a test notification through specified channel"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        valid_channels = ['email', 'push', 'sms']
        if channel not in valid_channels:
            return jsonify({'error': f'Invalid channel. Must be one of: {", ".join(valid_channels)}'}), 400
        
        # Check preferences
        prefs = NotificationPreferences.get_or_create(current_user_id)
        
        if not prefs.should_send_notification('account', 'verification', channel):
            return jsonify({
                'success': False,
                'message': f'{channel.upper()} notifications are disabled in your preferences'
            }), 200
        
        # Send test notification based on channel
        if channel == 'email':
            from app.email.email_service import EmailService
            EmailService.send_email(
                to=user.email,
                subject='Test Notification from CoachConnect',
                template='test_notification',
                language='en',
                user_name=user.first_name or user.email
            )
        
        elif channel == 'push':
            from app.services.push_notification_service import PushNotificationService
            # This would send to all user's devices
            message = f"Test notification for {user.email}"
            current_app.logger.info(f"Would send push notification: {message}")
        
        elif channel == 'sms':
            from app.services.sms_service import SMSService
            if user.phone_number:
                SMSService.send_sms(
                    to=user.phone_number,
                    message=f'Test notification from CoachConnect. Your notifications are working!'
                )
            else:
                return jsonify({'error': 'No phone number configured'}), 400
        
        return jsonify({
            'success': True,
            'message': f'Test {channel} notification sent successfully'
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error sending test notification: {str(e)}")
        return jsonify({'error': f'Failed to send test notification: {str(e)}'}), 500


@notification_prefs_bp.route('/reset', methods=['POST'])
@jwt_required()
def reset_preferences():
    """Reset preferences to defaults"""
    try:
        current_user_id = get_jwt_identity()
        
        # Delete existing preferences
        prefs = NotificationPreferences.query.filter_by(user_id=current_user_id).first()
        if prefs:
            db.session.delete(prefs)
            db.session.commit()
        
        # Create new default preferences
        new_prefs = NotificationPreferences.get_or_create(current_user_id)
        
        return jsonify({
            'success': True,
            'message': 'Preferences reset to defaults',
            'data': new_prefs.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error resetting preferences: {str(e)}")
        return jsonify({'error': 'Failed to reset preferences'}), 500
