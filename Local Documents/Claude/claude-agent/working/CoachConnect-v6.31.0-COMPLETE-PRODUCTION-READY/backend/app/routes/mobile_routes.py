"""
Mobile API Routes - v6.11.0
Endpoints for device management, PWA, push notifications, and quick actions
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import datetime

from app.models.marketplace_models import db, User
from app.services.mobile_device_service import MobileDeviceService, PushNotificationService

mobile_bp = Blueprint('mobile', __name__, url_prefix='/api/v1/mobile')


# Device Management

@mobile_bp.route('/devices/register', methods=['POST'])
@jwt_required()
def register_device():
    """Register a mobile device"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        device = MobileDeviceService.register_device(
            user_id=current_user_id,
            device_name=data.get('device_name'),
            device_type=data.get('device_type'),
            user_agent=request.headers.get('User-Agent', ''),
            platform=data.get('platform'),
            browser=data.get('browser'),
            os_version=data.get('os_version')
        )
        
        return jsonify({'success': True, 'data': device.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error registering device: {str(e)}")
        return jsonify({'error': 'Failed to register device'}), 500


@mobile_bp.route('/devices/my-devices', methods=['GET'])
@jwt_required()
def get_my_devices():
    """Get all registered devices"""
    try:
        current_user_id = get_jwt_identity()
        
        devices = MobileDeviceService.get_user_devices(current_user_id)
        
        return jsonify({'success': True, 'data': devices}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting devices: {str(e)}")
        return jsonify({'error': 'Failed to get devices'}), 500


@mobile_bp.route('/devices/<device_id>/pwa-installed', methods=['POST'])
@jwt_required()
def mark_pwa_installed(device_id):
    """Mark PWA as installed"""
    try:
        data = request.get_json() or {}
        
        success = MobileDeviceService.mark_pwa_installed(
            device_id=device_id,
            display_mode=data.get('display_mode', 'standalone')
        )
        
        if success:
            return jsonify({'success': True}), 200
        return jsonify({'error': 'Device not found'}), 404
    except Exception as e:
        current_app.logger.error(f"Error marking PWA: {str(e)}")
        return jsonify({'error': 'Failed to mark PWA installed'}), 500


@mobile_bp.route('/devices/<device_id>/heartbeat', methods=['POST'])
@jwt_required()
def device_heartbeat(device_id):
    """Update device last seen"""
    try:
        MobileDeviceService.update_last_seen(device_id)
        return jsonify({'success': True}), 200
    except Exception as e:
        current_app.logger.error(f"Error updating heartbeat: {str(e)}")
        return jsonify({'error': 'Failed to update heartbeat'}), 500


@mobile_bp.route('/devices/statistics', methods=['GET'])
@jwt_required()
def get_device_statistics():
    """Get device usage statistics"""
    try:
        current_user_id = get_jwt_identity()
        
        stats = MobileDeviceService.get_device_statistics(current_user_id)
        
        return jsonify({'success': True, 'data': stats}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting stats: {str(e)}")
        return jsonify({'error': 'Failed to get statistics'}), 500


# Push Notifications

@mobile_bp.route('/push/subscribe', methods=['POST'])
@jwt_required()
def subscribe_push():
    """Subscribe to push notifications"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        subscription = PushNotificationService.subscribe(
            user_id=current_user_id,
            device_id=data.get('device_id'),
            endpoint=data.get('endpoint'),
            p256dh_key=data.get('keys', {}).get('p256dh'),
            auth_key=data.get('keys', {}).get('auth'),
            notification_types=data.get('notification_types')
        )
        
        return jsonify({'success': True, 'data': subscription.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error subscribing to push: {str(e)}")
        return jsonify({'error': 'Failed to subscribe'}), 500


@mobile_bp.route('/push/unsubscribe', methods=['POST'])
@jwt_required()
def unsubscribe_push():
    """Unsubscribe from push notifications"""
    try:
        data = request.get_json()
        
        success = PushNotificationService.unsubscribe(
            endpoint=data.get('endpoint')
        )
        
        if success:
            return jsonify({'success': True}), 200
        return jsonify({'error': 'Subscription not found'}), 404
    except Exception as e:
        current_app.logger.error(f"Error unsubscribing: {str(e)}")
        return jsonify({'error': 'Failed to unsubscribe'}), 500


@mobile_bp.route('/push/test', methods=['POST'])
@jwt_required()
def test_push():
    """Send test push notification"""
    try:
        current_user_id = get_jwt_identity()
        
        PushNotificationService.send_notification(
            user_id=current_user_id,
            title="Test Notification",
            body="This is a test push notification from CoachConnect",
            notification_type="system"
        )
        
        return jsonify({'success': True}), 200
    except Exception as e:
        current_app.logger.error(f"Error sending test push: {str(e)}")
        return jsonify({'error': 'Failed to send notification'}), 500


# Quick Actions

@mobile_bp.route('/quick-actions/create', methods=['POST'])
@jwt_required()
def create_quick_action():
    """Create a quick action"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        action = MobileDeviceService.create_quick_action(
            user_id=current_user_id,
            action_type=data.get('action_type'),
            action_label=data.get('action_label'),
            action_config=data.get('action_config', {}),
            action_icon=data.get('action_icon')
        )
        
        return jsonify({'success': True, 'data': action.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error creating quick action: {str(e)}")
        return jsonify({'error': 'Failed to create quick action'}), 500


@mobile_bp.route('/quick-actions/my-actions', methods=['GET'])
@jwt_required()
def get_my_quick_actions():
    """Get user's quick actions"""
    try:
        current_user_id = get_jwt_identity()
        
        actions = MobileDeviceService.get_user_quick_actions(current_user_id)
        
        return jsonify({'success': True, 'data': actions}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting quick actions: {str(e)}")
        return jsonify({'error': 'Failed to get quick actions'}), 500


@mobile_bp.route('/quick-actions/<int:action_id>/use', methods=['POST'])
@jwt_required()
def use_quick_action(action_id):
    """Track quick action usage"""
    try:
        MobileDeviceService.track_quick_action_usage(action_id)
        return jsonify({'success': True}), 200
    except Exception as e:
        current_app.logger.error(f"Error tracking usage: {str(e)}")
        return jsonify({'error': 'Failed to track usage'}), 500


@mobile_bp.route('/quick-actions/<int:action_id>', methods=['DELETE'])
@jwt_required()
def delete_quick_action(action_id):
    """Delete a quick action"""
    try:
        current_user_id = get_jwt_identity()
        
        from app.models.mobile_device_models import QuickAction
        
        action = QuickAction.query.get(action_id)
        if not action or action.user_id != current_user_id:
            return jsonify({'error': 'Quick action not found'}), 404
        
        action.is_active = False
        db.session.commit()
        
        return jsonify({'success': True}), 200
    except Exception as e:
        current_app.logger.error(f"Error deleting quick action: {str(e)}")
        return jsonify({'error': 'Failed to delete quick action'}), 500


# PWA Manifest

@mobile_bp.route('/pwa/manifest.json', methods=['GET'])
def get_pwa_manifest():
    """Get PWA manifest"""
    manifest = {
        "name": "CoachConnect",
        "short_name": "CoachConnect",
        "description": "Professional coaching platform",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#ffffff",
        "theme_color": "#3B82F6",
        "orientation": "portrait-primary",
        "icons": [
            {
                "src": "/static/icons/icon-72x72.png",
                "sizes": "72x72",
                "type": "image/png"
            },
            {
                "src": "/static/icons/icon-96x96.png",
                "sizes": "96x96",
                "type": "image/png"
            },
            {
                "src": "/static/icons/icon-128x128.png",
                "sizes": "128x128",
                "type": "image/png"
            },
            {
                "src": "/static/icons/icon-144x144.png",
                "sizes": "144x144",
                "type": "image/png"
            },
            {
                "src": "/static/icons/icon-152x152.png",
                "sizes": "152x152",
                "type": "image/png"
            },
            {
                "src": "/static/icons/icon-192x192.png",
                "sizes": "192x192",
                "type": "image/png"
            },
            {
                "src": "/static/icons/icon-384x384.png",
                "sizes": "384x384",
                "type": "image/png"
            },
            {
                "src": "/static/icons/icon-512x512.png",
                "sizes": "512x512",
                "type": "image/png"
            }
        ],
        "shortcuts": [
            {
                "name": "Book Session",
                "url": "/bookings/new",
                "icon": "/static/icons/shortcut-booking.png"
            },
            {
                "name": "Messages",
                "url": "/messages",
                "icon": "/static/icons/shortcut-messages.png"
            },
            {
                "name": "Schedule",
                "url": "/schedule",
                "icon": "/static/icons/shortcut-schedule.png"
            }
        ]
    }
    
    return jsonify(manifest), 200, {'Content-Type': 'application/manifest+json'}
