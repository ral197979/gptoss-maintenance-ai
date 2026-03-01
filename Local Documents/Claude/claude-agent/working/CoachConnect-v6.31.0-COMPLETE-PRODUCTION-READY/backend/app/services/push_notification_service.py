"""Push Notification Service using FCM/Web Push"""
import os
import logging
from pywebpush import webpush, WebPushException

logger = logging.getLogger(__name__)

class PushNotificationService:
    VAPID_PRIVATE_KEY = os.getenv('VAPID_PRIVATE_KEY')
    VAPID_PUBLIC_KEY = os.getenv('VAPID_PUBLIC_KEY')
    VAPID_CLAIMS = {"sub": "mailto:support@coachconnect.com"}
    
    @classmethod
    def send_push(cls, subscription, title, body, data={}):
        try:
            webpush(
                subscription_info={
                    "endpoint": subscription.endpoint,
                    "keys": {"p256dh": subscription.p256dh_key, "auth": subscription.auth_key}
                },
                data={"title": title, "body": body, "data": data},
                vapid_private_key=cls.VAPID_PRIVATE_KEY,
                vapid_claims=cls.VAPID_CLAIMS
            )
            return True
        except WebPushException as e:
            logger.error(f"Push failed: {e}")
            return False
