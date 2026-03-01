"""
Mobile Device Service - v6.11.0
Device registration, PWA installation tracking, and capability management
"""

import logging
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class MobileDeviceService:
    """Service for mobile device management"""
    
    @classmethod
    def register_device(
        cls,
        user_id: int,
        device_name: str,
        device_type: str,
        user_agent: str,
        platform: str = None,
        browser: str = None,
        os_version: str = None
    ) -> 'MobileDevice':
        """
        Register a new mobile device
        
        Args:
            user_id: User ID
            device_name: Device name
            device_type: ios, android, web
            user_agent: Browser user agent
            platform: Device platform
            browser: Browser name
            os_version: OS version
            
        Returns:
            MobileDevice instance
        """
        from app.models.mobile_device_models import MobileDevice
        from app import db
        
        # Generate unique device ID
        device_id = str(uuid.uuid4())
        
        # Detect capabilities from user agent
        supports_push = 'Chrome' in user_agent or 'Firefox' in user_agent or 'Safari' in user_agent
        supports_camera = device_type in ['ios', 'android'] or 'Mobile' in user_agent
        supports_biometric = device_type in ['ios', 'android']
        supports_geolocation = True  # Most modern browsers
        
        device = MobileDevice(
            user_id=user_id,
            device_id=device_id,
            device_name=device_name,
            device_type=device_type,
            user_agent=user_agent,
            platform=platform,
            browser=browser,
            os_version=os_version,
            supports_push=supports_push,
            supports_camera=supports_camera,
            supports_biometric=supports_biometric,
            supports_geolocation=supports_geolocation
        )
        
        db.session.add(device)
        db.session.commit()
        
        logger.info(f"Registered device {device_id} for user {user_id}")
        return device
    
    @classmethod
    def mark_pwa_installed(
        cls,
        device_id: str,
        display_mode: str = 'standalone'
    ) -> bool:
        """Mark device as having PWA installed"""
        from app.models.mobile_device_models import MobileDevice
        from app import db
        
        device = MobileDevice.query.filter_by(device_id=device_id).first()
        if not device:
            return False
        
        device.is_pwa_installed = True
        device.pwa_install_date = datetime.utcnow()
        device.pwa_display_mode = display_mode
        
        db.session.commit()
        return True
    
    @classmethod
    def update_last_seen(cls, device_id: str):
        """Update device last seen timestamp"""
        from app.models.mobile_device_models import MobileDevice
        from app import db
        
        device = MobileDevice.query.filter_by(device_id=device_id).first()
        if device:
            device.last_seen_at = datetime.utcnow()
            db.session.commit()
    
    @classmethod
    def get_user_devices(cls, user_id: int) -> List[Dict]:
        """Get all devices for a user"""
        from app.models.mobile_device_models import MobileDevice
        
        devices = MobileDevice.query.filter_by(
            user_id=user_id,
            is_active=True
        ).order_by(MobileDevice.last_seen_at.desc()).all()
        
        return [d.to_dict() for d in devices]
    
    @classmethod
    def create_quick_action(
        cls,
        user_id: int,
        action_type: str,
        action_label: str,
        action_config: Dict,
        action_icon: str = None
    ) -> 'QuickAction':
        """Create a quick action shortcut"""
        from app.models.mobile_device_models import QuickAction
        from app import db
        
        # Get next display order
        max_order = db.session.query(db.func.max(QuickAction.display_order)).filter_by(
            user_id=user_id
        ).scalar() or 0
        
        action = QuickAction(
            user_id=user_id,
            action_type=action_type,
            action_label=action_label,
            action_icon=action_icon,
            action_config=action_config,
            display_order=max_order + 1
        )
        
        db.session.add(action)
        db.session.commit()
        
        return action
    
    @classmethod
    def track_quick_action_usage(cls, action_id: int):
        """Track when a quick action is used"""
        from app.models.mobile_device_models import QuickAction
        from app import db
        
        action = QuickAction.query.get(action_id)
        if action:
            action.use_count += 1
            action.last_used_at = datetime.utcnow()
            db.session.commit()
    
    @classmethod
    def get_user_quick_actions(cls, user_id: int) -> List[Dict]:
        """Get user's quick actions"""
        from app.models.mobile_device_models import QuickAction
        
        actions = QuickAction.query.filter_by(
            user_id=user_id,
            is_active=True
        ).order_by(QuickAction.display_order).all()
        
        return [a.to_dict() for a in actions]
    
    @classmethod
    def get_device_statistics(cls, user_id: int) -> Dict:
        """Get device usage statistics"""
        from app.models.mobile_device_models import MobileDevice
        from app import db
        
        devices = MobileDevice.query.filter_by(user_id=user_id).all()
        
        total_devices = len(devices)
        pwa_installs = sum(1 for d in devices if d.is_pwa_installed)
        
        # Device type breakdown
        device_types = {}
        for device in devices:
            device_types[device.device_type] = device_types.get(device.device_type, 0) + 1
        
        # Active devices (seen in last 30 days)
        thirty_days_ago = datetime.utcnow() - timedelta(days=30)
        active_devices = sum(1 for d in devices if d.last_seen_at and d.last_seen_at > thirty_days_ago)
        
        return {
            'total_devices': total_devices,
            'active_devices': active_devices,
            'pwa_installs': pwa_installs,
            'device_types': device_types,
            'pwa_install_rate': round((pwa_installs / total_devices * 100), 1) if total_devices > 0 else 0
        }


class PushNotificationService:
    """Service for Web Push notifications"""
    
    @classmethod
    def subscribe(
        cls,
        user_id: int,
        device_id: int,
        endpoint: str,
        p256dh_key: str,
        auth_key: str,
        notification_types: List[str] = None
    ) -> 'PushSubscription':
        """Create push notification subscription"""
        from app.models.mobile_device_models import PushSubscription
        from app import db
        
        # Check for existing subscription
        existing = PushSubscription.query.filter_by(endpoint=endpoint).first()
        if existing:
            # Update existing
            existing.p256dh_key = p256dh_key
            existing.auth_key = auth_key
            if notification_types:
                existing.notification_types = notification_types
            existing.is_valid = True
            db.session.commit()
            return existing
        
        # Create new subscription
        subscription = PushSubscription(
            user_id=user_id,
            device_id=device_id,
            endpoint=endpoint,
            p256dh_key=p256dh_key,
            auth_key=auth_key,
            notification_types=notification_types or ['bookings', 'messages', 'reminders']
        )
        
        db.session.add(subscription)
        db.session.commit()
        
        logger.info(f"Created push subscription for user {user_id}")
        return subscription
    
    @classmethod
    def send_notification(
        cls,
        user_id: int,
        title: str,
        body: str,
        notification_type: str,
        data: Dict = None,
        icon: str = None,
        badge: str = None,
        url: str = None
    ):
        """Send push notification to all user's subscribed devices"""
        from app.models.mobile_device_models import PushSubscription
        
        subscriptions = PushSubscription.query.filter_by(
            user_id=user_id,
            enabled=True,
            is_valid=True
        ).all()
        
        if not subscriptions:
            logger.info(f"No active subscriptions for user {user_id}")
            return
        
        # Filter by notification type preference
        valid_subscriptions = [
            s for s in subscriptions 
            if notification_type in s.notification_types
        ]
        
        for subscription in valid_subscriptions:
            try:
                cls._send_web_push(
                    subscription=subscription,
                    title=title,
                    body=body,
                    data=data,
                    icon=icon,
                    badge=badge,
                    url=url
                )
            except Exception as e:
                logger.error(f"Failed to send push to subscription {subscription.id}: {str(e)}")
                cls._handle_push_failure(subscription.id)
    
    @classmethod
    def _send_web_push(
        cls,
        subscription: 'PushSubscription',
        title: str,
        body: str,
        data: Dict,
        icon: str,
        badge: str,
        url: str
    ):
        """Send Web Push using pywebpush library"""
        from pywebpush import webpush, WebPushException
        from app import db
        
        # Prepare notification payload
        payload = {
            'title': title,
            'body': body,
            'icon': icon or '/static/icons/icon-192x192.png',
            'badge': badge or '/static/icons/badge-72x72.png',
            'data': data or {},
            'url': url
        }
        
        # In production: Use actual VAPID keys
        vapid_claims = {
            "sub": "mailto:support@coachconnect.com"
        }
        
        try:
            webpush(
                subscription_info={
                    "endpoint": subscription.endpoint,
                    "keys": {
                        "p256dh": subscription.p256dh_key,
                        "auth": subscription.auth_key
                    }
                },
                data=str(payload),
                vapid_claims=vapid_claims,
                vapid_private_key="VAPID_PRIVATE_KEY"  # From environment
            )
            
            # Update last notification time
            subscription.last_notification_at = datetime.utcnow()
            subscription.failure_count = 0
            db.session.commit()
            
            logger.info(f"Sent push notification to subscription {subscription.id}")
            
        except WebPushException as e:
            logger.error(f"WebPush error: {str(e)}")
            raise
    
    @classmethod
    def _handle_push_failure(cls, subscription_id: int):
        """Handle failed push notification"""
        from app.models.mobile_device_models import PushSubscription
        from app import db
        
        subscription = PushSubscription.query.get(subscription_id)
        if not subscription:
            return
        
        subscription.failure_count += 1
        
        # Mark as invalid after 3 failures
        if subscription.failure_count >= 3:
            subscription.is_valid = False
        
        db.session.commit()
    
    @classmethod
    def unsubscribe(cls, endpoint: str) -> bool:
        """Remove push subscription"""
        from app.models.mobile_device_models import PushSubscription
        from app import db
        
        subscription = PushSubscription.query.filter_by(endpoint=endpoint).first()
        if subscription:
            db.session.delete(subscription)
            db.session.commit()
            return True
        return False
