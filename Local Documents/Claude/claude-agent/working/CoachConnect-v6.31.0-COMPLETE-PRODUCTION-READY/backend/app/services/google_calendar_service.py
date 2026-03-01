"""
Google Calendar Service
CoachConnect v6.0.0

Handles Google Calendar API integration and OAuth
"""

import os
from datetime import datetime, timedelta
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError


class GoogleCalendarService:
    """Google Calendar API Integration"""
    
    # OAuth 2.0 scopes
    SCOPES = ['https://www.googleapis.com/auth/calendar']
    
    # OAuth configuration (load from environment)
    CLIENT_ID = os.getenv('GOOGLE_CLIENT_ID')
    CLIENT_SECRET = os.getenv('GOOGLE_CLIENT_SECRET')
    REDIRECT_URI = os.getenv('GOOGLE_REDIRECT_URI', 'http://localhost:3000/calendar/google/callback')
    
    @classmethod
    def get_authorization_url(cls, state=None):
        """Generate OAuth authorization URL"""
        flow = Flow.from_client_config(
            {
                "web": {
                    "client_id": cls.CLIENT_ID,
                    "client_secret": cls.CLIENT_SECRET,
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token",
                    "redirect_uris": [cls.REDIRECT_URI]
                }
            },
            scopes=cls.SCOPES
        )
        flow.redirect_uri = cls.REDIRECT_URI
        
        authorization_url, state = flow.authorization_url(
            access_type='offline',
            include_granted_scopes='true',
            prompt='consent',
            state=state
        )
        
        return authorization_url, state
    
    @classmethod
    def exchange_code_for_tokens(cls, code):
        """Exchange authorization code for access tokens"""
        flow = Flow.from_client_config(
            {
                "web": {
                    "client_id": cls.CLIENT_ID,
                    "client_secret": cls.CLIENT_SECRET,
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token",
                    "redirect_uris": [cls.REDIRECT_URI]
                }
            },
            scopes=cls.SCOPES
        )
        flow.redirect_uri = cls.REDIRECT_URI
        
        flow.fetch_token(code=code)
        credentials = flow.credentials
        
        return {
            'access_token': credentials.token,
            'refresh_token': credentials.refresh_token,
            'token_expires_at': credentials.expiry,
            'scopes': credentials.scopes
        }
    
    @classmethod
    def refresh_access_token(cls, refresh_token):
        """Refresh expired access token"""
        from google.auth.transport.requests import Request
        
        credentials = Credentials(
            token=None,
            refresh_token=refresh_token,
            token_uri="https://oauth2.googleapis.com/token",
            client_id=cls.CLIENT_ID,
            client_secret=cls.CLIENT_SECRET
        )
        
        credentials.refresh(Request())
        
        return {
            'access_token': credentials.token,
            'token_expires_at': credentials.expiry
        }
    
    @classmethod
    def get_calendar_service(cls, access_token):
        """Get authenticated Calendar API service"""
        credentials = Credentials(token=access_token)
        service = build('calendar', 'v3', credentials=credentials)
        return service
    
    @classmethod
    def get_user_info(cls, access_token):
        """Get user's Google account information"""
        try:
            service = cls.get_calendar_service(access_token)
            calendar_list = service.calendarList().get(calendarId='primary').execute()
            
            return {
                'account_id': calendar_list.get('id'),
                'account_name': calendar_list.get('summary'),
                'email': calendar_list.get('id')
            }
        except HttpError as e:
            raise Exception(f"Failed to get user info: {str(e)}")
    
    @classmethod
    def list_calendars(cls, access_token):
        """List user's calendars"""
        try:
            service = cls.get_calendar_service(access_token)
            calendar_list = service.calendarList().list().execute()
            
            calendars = []
            for calendar in calendar_list.get('items', []):
                calendars.append({
                    'id': calendar['id'],
                    'name': calendar['summary'],
                    'primary': calendar.get('primary', False),
                    'access_role': calendar.get('accessRole'),
                    'color': calendar.get('backgroundColor')
                })
            
            return calendars
        except HttpError as e:
            raise Exception(f"Failed to list calendars: {str(e)}")
    
    @classmethod
    def create_event(cls, access_token, calendar_id, event_data):
        """Create calendar event"""
        try:
            service = cls.get_calendar_service(access_token)
            
            # Format event for Google Calendar API
            event = {
                'summary': event_data['title'],
                'description': event_data.get('description', ''),
                'start': {
                    'dateTime': event_data['start_time'].isoformat(),
                    'timeZone': event_data.get('timezone', 'UTC')
                },
                'end': {
                    'dateTime': event_data['end_time'].isoformat(),
                    'timeZone': event_data.get('timezone', 'UTC')
                }
            }
            
            # Add location if provided
            if event_data.get('location'):
                event['location'] = event_data['location']
            
            # Add attendees if provided
            if event_data.get('attendees'):
                event['attendees'] = [{'email': email} for email in event_data['attendees']]
            
            # Add video conference if requested
            if event_data.get('add_video_conference'):
                event['conferenceData'] = {
                    'createRequest': {
                        'requestId': f"coaching-{event_data.get('booking_id')}",
                        'conferenceSolutionKey': {'type': 'hangoutsMeet'}
                    }
                }
            
            # Create the event
            created_event = service.events().insert(
                calendarId=calendar_id,
                body=event,
                conferenceDataVersion=1 if event_data.get('add_video_conference') else 0,
                sendUpdates='all'
            ).execute()
            
            return {
                'event_id': created_event['id'],
                'event_url': created_event.get('htmlLink'),
                'hangout_link': created_event.get('hangoutLink'),
                'status': created_event.get('status')
            }
        except HttpError as e:
            raise Exception(f"Failed to create event: {str(e)}")
    
    @classmethod
    def update_event(cls, access_token, calendar_id, event_id, event_data):
        """Update existing calendar event"""
        try:
            service = cls.get_calendar_service(access_token)
            
            # Get existing event
            event = service.events().get(calendarId=calendar_id, eventId=event_id).execute()
            
            # Update fields
            if 'title' in event_data:
                event['summary'] = event_data['title']
            if 'description' in event_data:
                event['description'] = event_data['description']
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
                event['location'] = event_data['location']
            
            # Update the event
            updated_event = service.events().update(
                calendarId=calendar_id,
                eventId=event_id,
                body=event,
                sendUpdates='all'
            ).execute()
            
            return {
                'event_id': updated_event['id'],
                'event_url': updated_event.get('htmlLink'),
                'status': updated_event.get('status')
            }
        except HttpError as e:
            raise Exception(f"Failed to update event: {str(e)}")
    
    @classmethod
    def delete_event(cls, access_token, calendar_id, event_id):
        """Delete calendar event"""
        try:
            service = cls.get_calendar_service(access_token)
            service.events().delete(
                calendarId=calendar_id,
                eventId=event_id,
                sendUpdates='all'
            ).execute()
            return {'status': 'deleted'}
        except HttpError as e:
            raise Exception(f"Failed to delete event: {str(e)}")
    
    @classmethod
    def get_event(cls, access_token, calendar_id, event_id):
        """Get specific calendar event"""
        try:
            service = cls.get_calendar_service(access_token)
            event = service.events().get(calendarId=calendar_id, eventId=event_id).execute()
            
            return {
                'id': event['id'],
                'title': event.get('summary'),
                'description': event.get('description'),
                'start_time': event['start'].get('dateTime'),
                'end_time': event['end'].get('dateTime'),
                'location': event.get('location'),
                'status': event.get('status'),
                'html_link': event.get('htmlLink'),
                'hangout_link': event.get('hangoutLink')
            }
        except HttpError as e:
            raise Exception(f"Failed to get event: {str(e)}")
    
    @classmethod
    def list_events(cls, access_token, calendar_id, time_min=None, time_max=None, max_results=100):
        """List calendar events"""
        try:
            service = cls.get_calendar_service(access_token)
            
            params = {
                'calendarId': calendar_id,
                'maxResults': max_results,
                'singleEvents': True,
                'orderBy': 'startTime'
            }
            
            if time_min:
                params['timeMin'] = time_min.isoformat() + 'Z'
            if time_max:
                params['timeMax'] = time_max.isoformat() + 'Z'
            
            events_result = service.events().list(**params).execute()
            events = events_result.get('items', [])
            
            return [{
                'id': event['id'],
                'title': event.get('summary'),
                'start_time': event['start'].get('dateTime'),
                'end_time': event['end'].get('dateTime'),
                'location': event.get('location'),
                'status': event.get('status')
            } for event in events]
        except HttpError as e:
            raise Exception(f"Failed to list events: {str(e)}")
