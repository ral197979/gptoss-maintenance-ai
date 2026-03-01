"""
Zoom Service - FIXED v6.0.1
Real Zoom API integration (no longer mock)
"""

import os
import jwt
import requests
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

class ZoomService:
    """Real Zoom API integration"""
    
    ZOOM_API_KEY = os.getenv('ZOOM_API_KEY')
    ZOOM_API_SECRET = os.getenv('ZOOM_API_SECRET')
    ZOOM_API_URL = 'https://api.zoom.us/v2'
    
    @classmethod
    def validate_config(cls):
        """Validate Zoom configuration"""
        errors = []
        
        if not cls.ZOOM_API_KEY:
            errors.append("ZOOM_API_KEY not set")
        if not cls.ZOOM_API_SECRET:
            errors.append("ZOOM_API_SECRET not set")
        
        if errors:
            error_msg = "Zoom configuration errors: " + ", ".join(errors)
            logger.error(error_msg)
            raise EnvironmentError(error_msg)
        
        logger.info("Zoom configuration validated")
        return True
    
    @classmethod
    def generate_jwt_token(cls):
        """Generate JWT token for Zoom API"""
        cls.validate_config()
        
        payload = {
            'iss': cls.ZOOM_API_KEY,
            'exp': datetime.utcnow() + timedelta(hours=1)
        }
        
        token = jwt.encode(payload, cls.ZOOM_API_SECRET, algorithm='HS256')
        return token
    
    @classmethod
    def create_meeting(cls, topic, start_time, duration=60, settings=None):
        """Create a scheduled Zoom meeting"""
        try:
            token = cls.generate_jwt_token()
            
            headers = {
                'Authorization': f'Bearer {token}',
                'Content-Type': 'application/json'
            }
            
            # Default settings
            default_settings = {
                'host_video': True,
                'participant_video': True,
                'join_before_host': False,
                'mute_upon_entry': True,
                'watermark': False,
                'audio': 'both',
                'auto_recording': 'cloud',
                'waiting_room': True
            }
            
            if settings:
                default_settings.update(settings)
            
            payload = {
                'topic': topic,
                'type': 2,  # Scheduled meeting
                'start_time': start_time.strftime('%Y-%m-%dT%H:%M:%SZ'),
                'duration': duration,
                'timezone': 'UTC',
                'settings': default_settings
            }
            
            response = requests.post(
                f'{cls.ZOOM_API_URL}/users/me/meetings',
                headers=headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 201:
                meeting_data = response.json()
                logger.info(f"Created Zoom meeting: {meeting_data['id']}")
                return meeting_data
            else:
                error_msg = f"Zoom API error: {response.status_code} - {response.text}"
                logger.error(error_msg)
                raise Exception(error_msg)
                
        except Exception as e:
            logger.error(f"Failed to create Zoom meeting: {str(e)}")
            raise
    
    @classmethod
    def get_meeting(cls, meeting_id):
        """Get meeting details"""
        try:
            token = cls.generate_jwt_token()
            
            headers = {
                'Authorization': f'Bearer {token}'
            }
            
            response = requests.get(
                f'{cls.ZOOM_API_URL}/meetings/{meeting_id}',
                headers=headers,
                timeout=30
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                raise Exception(f"Failed to get meeting: {response.text}")
                
        except Exception as e:
            logger.error(f"Error getting Zoom meeting: {str(e)}")
            raise
    
    @classmethod
    def delete_meeting(cls, meeting_id):
        """Delete a meeting"""
        try:
            token = cls.generate_jwt_token()
            
            headers = {
                'Authorization': f'Bearer {token}'
            }
            
            response = requests.delete(
                f'{cls.ZOOM_API_URL}/meetings/{meeting_id}',
                headers=headers,
                timeout=30
            )
            
            if response.status_code == 204:
                logger.info(f"Deleted Zoom meeting: {meeting_id}")
                return True
            else:
                raise Exception(f"Failed to delete meeting: {response.text}")
                
        except Exception as e:
            logger.error(f"Error deleting Zoom meeting: {str(e)}")
            raise
    
    @classmethod
    def update_meeting(cls, meeting_id, updates):
        """Update meeting details"""
        try:
            token = cls.generate_jwt_token()
            
            headers = {
                'Authorization': f'Bearer {token}',
                'Content-Type': 'application/json'
            }
            
            response = requests.patch(
                f'{cls.ZOOM_API_URL}/meetings/{meeting_id}',
                headers=headers,
                json=updates,
                timeout=30
            )
            
            if response.status_code == 204:
                logger.info(f"Updated Zoom meeting: {meeting_id}")
                return True
            else:
                raise Exception(f"Failed to update meeting: {response.text}")
                
        except Exception as e:
            logger.error(f"Error updating Zoom meeting: {str(e)}")
            raise
