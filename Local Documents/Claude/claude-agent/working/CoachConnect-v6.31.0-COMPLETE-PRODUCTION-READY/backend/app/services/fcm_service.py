"""Firebase Cloud Messaging Service"""
import os
import logging
import requests
import json

logger = logging.getLogger(__name__)

class FCMService:
    FCM_URL = 'https://fcm.googleapis.com/fcm/send'
    SERVER_KEY = os.getenv('FCM_SERVER_KEY')
    
    @classmethod
    def send_notification(cls, token, title, body, data=None):
        """Send push notification via FCM"""
        if not cls.SERVER_KEY:
            logger.error("FCM_SERVER_KEY not configured")
            return False
        
        headers = {
            'Authorization': f'Bearer {cls.SERVER_KEY}',
            'Content-Type': 'application/json'
        }
        
        payload = {
            'to': token,
            'notification': {
                'title': title,
                'body': body,
                'sound': 'default'
            },
            'priority': 'high'
        }
        
        if data:
            payload['data'] = data
        
        try:
            response = requests.post(cls.FCM_URL, headers=headers, json=payload, timeout=10)
            if response.status_code == 200:
                logger.info(f"FCM notification sent successfully to {token[:20]}...")
                return True
            else:
                logger.error(f"FCM error: {response.text}")
                return False
        except Exception as e:
            logger.error(f"FCM exception: {str(e)}")
            return False
    
    @classmethod
    def send_to_multiple(cls, tokens, title, body, data=None):
        """Send to multiple devices"""
        if not tokens:
            return 0
        
        success_count = 0
        for token in tokens:
            if cls.send_notification(token, title, body, data):
                success_count += 1
        
        return success_count
