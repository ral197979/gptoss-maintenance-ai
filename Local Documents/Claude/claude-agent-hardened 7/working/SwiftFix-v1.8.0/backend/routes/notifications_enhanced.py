"""
Enhanced Notification Routes
Multi-channel notification system (Email, SMS, Push)
"""
from flask import Blueprint, request, jsonify
from functools import wraps
from backend.middleware.auth import require_auth as _canonical_require_auth
from backend.services.notification_service import NotificationService, get_notification_service
from backend.models.user import User

notifications_bp = Blueprint('notifications_enhanced', __name__)


# Use canonical require_auth from middleware — stores identity in g.user_id
from backend.middleware.auth import require_auth  # noqa: F811
from flask import g as _g

def _current_user_for_route():
    """Fetch User row from g.user_id populated by @require_auth."""
    uid = getattr(_g, 'user_id', None)
    if not uid:
        return None
    return User.query.get(uid)


@notifications_bp.route('/send', methods=['POST'])
@require_auth
def send_notification():
    """Send a notification via specified channels"""
    try:
        current_user = _current_user_for_route()
        if not current_user:
            return jsonify({'error': 'User not found'}), 401

        data = request.get_json() or {}

        title = data.get('title')
        message = data.get('message')
        channels = data.get('channels', ['email'])

        if not title or not message:
            return jsonify({'error': 'Title and message required'}), 400

        # Get notification service
        notification_service = get_notification_service()

        # Send notification
        result = notification_service.send_notification(
            user_id=current_user.id,
            title=title,
            message=message,
            channels=channels,
            email=current_user.email,
            phone=getattr(current_user, 'phone', None),
            device_token=None  # Would come from user's device registration
        )

        return jsonify(result), 200

    except Exception as e:
        return jsonify({'error': 'Notification operation failed'}), 500


@notifications_bp.route('/test-email', methods=['POST'])
@require_auth
def test_email():
    """Test email notification"""
    try:
        current_user = _current_user_for_route()
        if not current_user:
            return jsonify({'error': 'User not found'}), 401

        notification_service = get_notification_service()

        result = notification_service.send_email(
            to_email=current_user.email,
            subject="Test Email from SwiftFix",
            content="This is a test email to verify your notification settings."
        )

        return jsonify(result), 200

    except Exception as e:
        return jsonify({'error': 'Notification operation failed'}), 500


@notifications_bp.route('/booking-confirmation', methods=['POST'])
@require_auth
def send_booking_confirmation():
    """Send booking confirmation notification"""
    try:
        current_user = _current_user_for_route()
        if not current_user:
            return jsonify({'error': 'User not found'}), 401

        data = request.get_json() or {}
        booking_details = data.get('booking_details', {})

        result = NotificationService.send_booking_confirmation(
            user_email=current_user.email,
            booking_details=booking_details
        )

        return jsonify(result), 200

    except Exception as e:
        return jsonify({'error': 'Notification operation failed'}), 500


@notifications_bp.route('/payment-receipt', methods=['POST'])
@require_auth
def send_payment_receipt():
    """Send payment receipt notification"""
    try:
        current_user = _current_user_for_route()
        if not current_user:
            return jsonify({'error': 'User not found'}), 401

        data = request.get_json() or {}
        payment_details = data.get('payment_details', {})

        result = NotificationService.send_payment_receipt(
            user_email=current_user.email,
            payment_details=payment_details
        )

        return jsonify(result), 200

    except Exception as e:
        return jsonify({'error': 'Notification operation failed'}), 500


@notifications_bp.route('/channels/status', methods=['GET'])
def get_channels_status():
    """Get status of available notification channels"""
    from backend.services.notification_service import (
        TWILIO_AVAILABLE,
        SENDGRID_AVAILABLE,
        FIREBASE_AVAILABLE
    )
    
    return jsonify({
        'email': {
            'available': SENDGRID_AVAILABLE,
            'provider': 'SendGrid',
            'status': 'ready' if SENDGRID_AVAILABLE else 'not_configured'
        },
        'sms': {
            'available': TWILIO_AVAILABLE,
            'provider': 'Twilio',
            'status': 'ready' if TWILIO_AVAILABLE else 'not_configured'
        },
        'push': {
            'available': FIREBASE_AVAILABLE,
            'provider': 'Firebase',
            'status': 'ready' if FIREBASE_AVAILABLE else 'not_configured'
        }
    }), 200
