"""Apple Push Notification Service"""
import os
import jwt
import time
import requests
import logging

logger = logging.getLogger(__name__)

class APNsService:
    APNS_URL = 'https://api.push.apple.com'  # Production
    APNS_DEV_URL = 'https://api.sandbox.push.apple.com'  # Development
    
    TEAM_ID = os.getenv('APNS_TEAM_ID')
    KEY_ID = os.getenv('APNS_KEY_ID')
    BUNDLE_ID = os.getenv('APNS_BUNDLE_ID', 'com.coachconnect.app')
    
    @classmethod
    def generate_token(cls):
        """Generate JWT token for APNs"""
        if not all([cls.TEAM_ID, cls.KEY_ID]):
            return None
        
        headers = {
            'alg': 'ES256',
            'kid': cls.KEY_ID
        }
        
        payload = {
            'iss': cls.TEAM_ID,
            'iat': int(time.time())
        }
        
        # In production, load actual private key
        # token = jwt.encode(payload, private_key, algorithm='ES256', headers=headers)
        # For now, return mock
        return "mock-apns-token"
    
    @classmethod
    def send_notification(cls, token, alert, badge=1, sound='default'):
        """Send push notification via APNs"""
        if not all([cls.TEAM_ID, cls.KEY_ID]):
            logger.warning("APNs not fully configured")
            return False
        
        auth_token = cls.generate_token()
        if not auth_token:
            return False
        
        headers = {
            'authorization': f'bearer {auth_token}',
            'apns-topic': cls.BUNDLE_ID,
            'apns-push-type': 'alert',
            'apns-priority': '10'
        }
        
        payload = {
            'aps': {
                'alert': alert,
                'badge': badge,
                'sound': sound
            }
        }
        
        url = f"{cls.APNS_URL}/3/device/{token}"
        
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=10)
            if response.status_code == 200:
                logger.info(f"APNs notification sent successfully")
                return True
            else:
                logger.error(f"APNs error: {response.status_code}")
                return False
        except Exception as e:
            logger.error(f"APNs exception: {str(e)}")
            return False
