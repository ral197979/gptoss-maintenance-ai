"""
Outlook Calendar Service
CoachConnect v6.0.0

Handles Microsoft Outlook Calendar API integration and OAuth
"""

import os
from datetime import datetime
import requests
from msal import ConfidentialClientApplication


class OutlookCalendarService:
    """Microsoft Outlook Calendar API Integration"""
    
    # OAuth configuration
    CLIENT_ID = os.getenv('MICROSOFT_CLIENT_ID')
    CLIENT_SECRET = os.getenv('MICROSOFT_CLIENT_SECRET')
    TENANT_ID = os.getenv('MICROSOFT_TENANT_ID', 'common')
    REDIRECT_URI = os.getenv('MICROSOFT_REDIRECT_URI', 'http://localhost:3000/calendar/outlook/callback')
    
    SCOPES = ['Calendars.ReadWrite', 'User.Read']
    AUTHORITY = f"https://login.microsoftonline.com/{TENANT_ID}"
    
    @classmethod
    def get_msal_app(cls):
        """Get MSAL application"""
        return ConfidentialClientApplication(
            cls.CLIENT_ID,
            authority=cls.AUTHORITY,
            client_credential=cls.CLIENT_SECRET
        )
    
    @classmethod
    def get_authorization_url(cls):
        """Generate OAuth authorization URL"""
        app = cls.get_msal_app()
        auth_url = app.get_authorization_request_url(
            cls.SCOPES,
            redirect_uri=cls.REDIRECT_URI
        )
        return auth_url
    
    @classmethod
    def exchange_code_for_tokens(cls, code):
        """Exchange authorization code for tokens"""
        app = cls.get_msal_app()
        result = app.acquire_token_by_authorization_code(
            code,
            scopes=cls.SCOPES,
            redirect_uri=cls.REDIRECT_URI
        )
        
        if "error" in result:
            raise Exception(f"Token exchange failed: {result.get('error_description')}")
        
        return {
            'access_token': result['access_token'],
            'refresh_token': result.get('refresh_token'),
            'token_expires_at': datetime.fromtimestamp(result['expires_in'] + datetime.now().timestamp()),
            'scopes': result.get('scope', [])
        }
    
    @classmethod
    def refresh_access_token(cls, refresh_token):
        """Refresh expired access token"""
        app = cls.get_msal_app()
        result = app.acquire_token_by_refresh_token(
            refresh_token,
            scopes=cls.SCOPES
        )
        
        if "error" in result:
            raise Exception(f"Token refresh failed: {result.get('error_description')}")
        
        return {
            'access_token': result['access_token'],
            'token_expires_at': datetime.fromtimestamp(result['expires_in'] + datetime.now().timestamp())
        }
    
    @classmethod
    def _make_api_request(cls, access_token, endpoint, method='GET', data=None):
        """Make authenticated API request"""
        headers = {
            'Authorization': f'Bearer {access_token}',
            'Content-Type': 'application/json'
        }
        
        url = f'https://graph.microsoft.com/v1.0{endpoint}'
        
        if method == 'GET':
            response = requests.get(url, headers=headers)
        elif method == 'POST':
            response = requests.post(url, headers=headers, json=data)
        elif method == 'PATCH':
            response = requests.patch(url, headers=headers, json=data)
        elif method == 'DELETE':
            response = requests.delete(url, headers=headers)
        
        if not response.ok:
            raise Exception(f"API request failed: {response.text}")
        
        return response.json() if response.content else {}
    
    @classmethod
    def get_user_info(cls, access_token):
        """Get user's Microsoft account information"""
        user_data = cls._make_api_request(access_token, '/me')
        return {
            'account_id': user_data.get('id'),
            'account_name': user_data.get('displayName'),
            'email': user_data.get('userPrincipalName')
        }
    
    @classmethod
    def list_calendars(cls, access_token):
        """List user's calendars"""
        data = cls._make_api_request(access_token, '/me/calendars')
        calendars = []
        for calendar in data.get('value', []):
            calendars.append({
                'id': calendar['id'],
                'name': calendar['name'],
                'primary': calendar.get('isDefaultCalendar', False),
                'can_edit': calendar.get('canEdit', False)
            })
        return calendars
    
    @classmethod
    def create_event(cls, access_token, calendar_id, event_data):
        """Create calendar event"""
        event = {
            'subject': event_data['title'],
            'body': {
                'contentType': 'HTML',
                'content': event_data.get('description', '')
            },
            'start': {
                'dateTime': event_data['start_time'].isoformat(),
                'timeZone': event_data.get('timezone', 'UTC')
            },
            'end': {
                'dateTime': event_data['end_time'].isoformat(),
                'timeZone': event_data.get('timezone', 'UTC')
            }
        }
        
        if event_data.get('location'):
            event['location'] = {'displayName': event_data['location']}
        
        if event_data.get('attendees'):
            event['attendees'] = [
                {'emailAddress': {'address': email}, 'type': 'required'}
                for email in event_data['attendees']
            ]
        
        if event_data.get('add_video_conference'):
            event['isOnlineMeeting'] = True
            event['onlineMeetingProvider'] = 'teamsForBusiness'
        
        result = cls._make_api_request(access_token, f'/me/calendars/{calendar_id}/events', 'POST', event)
        
        return {
            'event_id': result['id'],
            'event_url': result.get('webLink'),
            'meeting_url': result.get('onlineMeeting', {}).get('joinUrl'),
            'status': 'created'
        }
    
    @classmethod
    def update_event(cls, access_token, calendar_id, event_id, event_data):
        """Update existing calendar event"""
        event = {}
        
        if 'title' in event_data:
            event['subject'] = event_data['title']
        if 'description' in event_data:
            event['body'] = {'contentType': 'HTML', 'content': event_data['description']}
        if 'start_time' in event_data:
            event['start'] = {
                'dateTime': event_data['start_time'].isoformat(),
                'timeZone': event_data.get('timezone', 'UTC')
            }
        if 'end_time' in event_data:
            event['end'] = {
                'dateTime': event_data['end_time'].isoformat(),
                'timeZone': event_data.get('timezone', 'UTC')
            }
        if 'location' in event_data:
            event['location'] = {'displayName': event_data['location']}
        
        result = cls._make_api_request(access_token, f'/me/events/{event_id}', 'PATCH', event)
        
        return {
            'event_id': result['id'],
            'event_url': result.get('webLink'),
            'status': 'updated'
        }
    
    @classmethod
    def delete_event(cls, access_token, calendar_id, event_id):
        """Delete calendar event"""
        cls._make_api_request(access_token, f'/me/events/{event_id}', 'DELETE')
        return {'status': 'deleted'}
