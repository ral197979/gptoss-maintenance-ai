"""Push Notification Routes"""
from flask import Blueprint, request, jsonify, g
from flask_jwt_extended import jwt_required, get_jwt_identity
from app import db
from app.models.device_token import DeviceToken
from app.models.notification_campaign import NotificationCampaign
from app.models.marketplace_models import User
from app.services.fcm_service import FCMService
from app.services.apns_service import APNsService
from app.middleware.tenant_middleware import require_tenant
from datetime import datetime

push_bp = Blueprint('push', __name__, url_prefix='/api/push')

@push_bp.route('/register', methods=['POST'])
@jwt_required()
@require_tenant
def register_token():
    """Register device token"""
    try:
        user_id = get_jwt_identity()
        data = request.get_json()
        
        token = data.get('token')
        platform = data.get('platform')  # ios, android, web
        
        if not token or not platform:
            return jsonify({'error': 'Token and platform required'}), 400
        
        # Check if token exists
        device = DeviceToken.query.filter_by(token=token).first()
        
        if device:
            device.user_id = user_id
            device.is_active = True
            device.last_used_at = datetime.utcnow()
        else:
            device = DeviceToken(
                user_id=user_id,
                tenant_id=g.tenant_id,
                token=token,
                platform=platform,
                device_info=data.get('device_info', {})
            )
            db.session.add(device)
        
        db.session.commit()
        
        return jsonify({'message': 'Token registered', 'device': device.to_dict()}), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500

@push_bp.route('/send', methods=['POST'])
@jwt_required()
@require_tenant
def send_notification():
    """Send push notification"""
    try:
        data = request.get_json()
        
        user_id = data.get('user_id')
        title = data.get('title')
        body = data.get('body')
        
        if not all([user_id, title, body]):
            return jsonify({'error': 'user_id, title, and body required'}), 400
        
        # Get user's device tokens
        tokens = DeviceToken.query.filter_by(
            user_id=user_id,
            tenant_id=g.tenant_id,
            is_active=True
        ).all()
        
        if not tokens:
            return jsonify({'error': 'No active devices found'}), 404
        
        sent_count = 0
        for device in tokens:
            if device.platform in ['android', 'web']:
                if FCMService.send_notification(device.token, title, body):
                    sent_count += 1
            elif device.platform == 'ios':
                if APNsService.send_notification(device.token, title):
                    sent_count += 1
        
        return jsonify({
            'message': f'Sent to {sent_count}/{len(tokens)} devices',
            'sent_count': sent_count
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@push_bp.route('/campaigns', methods=['POST'])
@jwt_required()
@require_tenant
def create_campaign():
    """Create notification campaign"""
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        if not user.is_admin:
            return jsonify({'error': 'Only admins can create campaigns'}), 403
        
        data = request.get_json()
        
        campaign = NotificationCampaign(
            tenant_id=g.tenant_id,
            created_by=user_id,
            name=data['name'],
            title=data['title'],
            body=data['body'],
            target_platform=data.get('target_platform'),
            scheduled_at=data.get('scheduled_at')
        )
        
        db.session.add(campaign)
        db.session.commit()
        
        return jsonify({'campaign': campaign.to_dict()}), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500

@push_bp.route('/campaigns', methods=['GET'])
@jwt_required()
@require_tenant
def list_campaigns():
    """List notification campaigns"""
    campaigns = NotificationCampaign.query.filter_by(tenant_id=g.tenant_id).all()
    return jsonify({'campaigns': [c.to_dict() for c in campaigns]}), 200
