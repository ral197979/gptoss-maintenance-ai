"""
Notification Service
Version: 2.0.0

Unified notification system supporting email, SMS, push, and in-app notifications.
"""

import logging
from typing import Optional, Dict, List
from enum import Enum
from datetime import datetime

logger = logging.getLogger(__name__)


class NotificationType(Enum):
    """Notification types"""
    BOOKING_CREATED = "booking_created"
    BOOKING_CONFIRMED = "booking_confirmed"
    BOOKING_COMPLETED = "booking_completed"
    BOOKING_CANCELLED = "booking_cancelled"
    MESSAGE_RECEIVED = "message_received"
    REVIEW_RECEIVED = "review_received"
    PAYMENT_RECEIVED = "payment_received"
    PAYMENT_FAILED = "payment_failed"
    ACCOUNT_VERIFIED = "account_verified"
    PASSWORD_CHANGED = "password_changed"
    CUSTOM = "custom"


class NotificationChannel(Enum):
    """Notification channels"""
    EMAIL = "email"
    SMS = "sms"
    PUSH = "push"
    IN_APP = "in_app"


class NotificationService:
    """Unified notification service"""
    
    def __init__(self):
        # Import services (avoid circular imports)
        from app.services.email_service import email_service
        from app.services.sms_service import sms_service
        
        self.email_service = email_service
        self.sms_service = sms_service
        
        # In-app notification storage (should use database in production)
        self._in_app_notifications = {}
    
    def send_notification(
        self,
        user_id: int,
        notification_type: NotificationType,
        channels: List[NotificationChannel],
        data: Dict,
        priority: str = 'normal'
    ) -> Dict:
        """
        Send notification through multiple channels
        
        Args:
            user_id: User ID
            notification_type: Type of notification
            channels: List of channels to use
            data: Notification data
            priority: 'low', 'normal', 'high', 'urgent'
            
        Returns:
            Dict with results per channel
        """
        results = {}
        
        # Email
        if NotificationChannel.EMAIL in channels:
            results['email'] = self._send_email_notification(
                user_id, notification_type, data
            )
        
        # SMS
        if NotificationChannel.SMS in channels:
            results['sms'] = self._send_sms_notification(
                user_id, notification_type, data
            )
        
        # In-app
        if NotificationChannel.IN_APP in channels:
            results['in_app'] = self._send_in_app_notification(
                user_id, notification_type, data, priority
            )
        
        # Push (placeholder - needs FCM/APNS setup)
        if NotificationChannel.PUSH in channels:
            results['push'] = self._send_push_notification(
                user_id, notification_type, data
            )
        
        logger.info(f"Sent {notification_type.value} notification to user {user_id}")
        return results
    
    def _send_email_notification(
        self,
        user_id: int,
        notification_type: NotificationType,
        data: Dict
    ) -> bool:
        """Send email notification"""
        from app.models.marketplace_models import User
        
        user = User.query.get(user_id)
        if not user:
            return False
        
        # Route to appropriate email template
        if notification_type == NotificationType.BOOKING_CONFIRMED:
            return self.email_service.send_booking_confirmation(
                user.email,
                data.get('booking_details', {})
            )
        elif notification_type == NotificationType.ACCOUNT_VERIFIED:
            return self.email_service.send_welcome_email(
                user.email,
                user.display_name
            )
        # Add more notification types...
        
        return False
    
    def _send_sms_notification(
        self,
        user_id: int,
        notification_type: NotificationType,
        data: Dict
    ) -> bool:
        """Send SMS notification"""
        from app.models.marketplace_models import User
        
        user = User.query.get(user_id)
        if not user or not user.phone:
            return False
        
        # Route to appropriate SMS template
        if notification_type == NotificationType.BOOKING_CONFIRMED:
            return self.sms_service.send_booking_alert(
                user.phone,
                data.get('booking_id', '')
            )
        
        return False
    
    def _send_in_app_notification(
        self,
        user_id: int,
        notification_type: NotificationType,
        data: Dict,
        priority: str
    ) -> bool:
        """Send in-app notification"""
        if user_id not in self._in_app_notifications:
            self._in_app_notifications[user_id] = []
        
        notification = {
            'id': len(self._in_app_notifications[user_id]) + 1,
            'type': notification_type.value,
            'title': data.get('title', ''),
            'message': data.get('message', ''),
            'data': data,
            'priority': priority,
            'read': False,
            'created_at': datetime.utcnow().isoformat(),
            'expires_at': None
        }
        
        self._in_app_notifications[user_id].append(notification)
        return True
    
    def _send_push_notification(
        self,
        user_id: int,
        notification_type: NotificationType,
        data: Dict
    ) -> bool:
        """
        Send push notification (placeholder)
        
        In production, integrate with:
        - Firebase Cloud Messaging (FCM) for Android
        - Apple Push Notification Service (APNS) for iOS
        """
        logger.info(f"Push notification would be sent to user {user_id}")
        return True
    
    def get_in_app_notifications(
        self,
        user_id: int,
        unread_only: bool = False,
        limit: int = 50
    ) -> List[Dict]:
        """Get user's in-app notifications"""
        notifications = self._in_app_notifications.get(user_id, [])
        
        if unread_only:
            notifications = [n for n in notifications if not n['read']]
        
        # Sort by creation time (newest first)
        notifications.sort(key=lambda x: x['created_at'], reverse=True)
        
        return notifications[:limit]
    
    def mark_notification_read(self, user_id: int, notification_id: int) -> bool:
        """Mark notification as read"""
        notifications = self._in_app_notifications.get(user_id, [])
        
        for notif in notifications:
            if notif['id'] == notification_id:
                notif['read'] = True
                return True
        
        return False
    
    def mark_all_read(self, user_id: int) -> bool:
        """Mark all notifications as read"""
        notifications = self._in_app_notifications.get(user_id, [])
        
        for notif in notifications:
            notif['read'] = True
        
        return True
    
    def delete_notification(self, user_id: int, notification_id: int) -> bool:
        """Delete notification"""
        notifications = self._in_app_notifications.get(user_id, [])
        
        self._in_app_notifications[user_id] = [
            n for n in notifications if n['id'] != notification_id
        ]
        
        return True


# Singleton instance
notification_service = NotificationService()
