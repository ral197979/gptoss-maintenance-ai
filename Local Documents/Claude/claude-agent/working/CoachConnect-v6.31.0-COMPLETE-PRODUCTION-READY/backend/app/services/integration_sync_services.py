"""
Integration Sync Services - v6.13.0
Category-specific services for calendar, wearables, and automation
"""

import logging
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class CalendarSyncService:
    """Service for calendar integration syncing"""
    
    @classmethod
    def sync_booking_to_calendar(
        cls,
        integration_id: int,
        booking_id: int
    ) -> 'CalendarSyncEvent':
        """Sync CoachConnect booking to external calendar"""
        from app.models.integration_models import UserIntegration
        from app.models.integration_specific_models import CalendarSyncEvent
        from app.models.marketplace_models import Booking
        from app import db
        
        integration = UserIntegration.query.get(integration_id)
        booking = Booking.query.get(booking_id)
        
        if not integration or not booking:
            raise ValueError("Invalid integration or booking")
        
        # Get access token
        access_token = cls._get_access_token(integration)
        
        # Create calendar event
        event_data = {
            'summary': f"Coaching Session - {booking.client.username}",
            'description': f"Session with {booking.client.username}",
            'start': {
                'dateTime': booking.date.isoformat(),
                'timeZone': 'UTC'
            },
            'end': {
                'dateTime': (booking.date + timedelta(hours=1)).isoformat(),
                'timeZone': 'UTC'
            }
        }
        
        # Provider-specific API calls
        if integration.provider.name == 'google_calendar':
            external_event = cls._create_google_event(access_token, event_data)
        elif integration.provider.name == 'microsoft_outlook':
            external_event = cls._create_outlook_event(access_token, event_data)
        else:
            raise ValueError(f"Unsupported calendar provider: {integration.provider.name}")
        
        # Store sync record
        sync_event = CalendarSyncEvent(
            integration_id=integration_id,
            booking_id=booking_id,
            external_event_id=external_event['id'],
            external_calendar_id=external_event.get('calendar_id', 'primary'),
            title=event_data['summary'],
            description=event_data['description'],
            start_time=booking.date,
            end_time=booking.date + timedelta(hours=1),
            sync_direction='coachconnect_to_calendar',
            sync_status='synced'
        )
        
        db.session.add(sync_event)
        db.session.commit()
        
        logger.info(f"Synced booking {booking_id} to calendar")
        return sync_event
    
    @classmethod
    def sync_from_calendar(cls, integration_id: int, start_date: datetime, end_date: datetime):
        """Pull events from external calendar"""
        from app.models.integration_models import UserIntegration
        from app.models.integration_specific_models import CalendarSyncEvent
        from app import db
        
        integration = UserIntegration.query.get(integration_id)
        if not integration:
            return
        
        access_token = cls._get_access_token(integration)
        
        # Fetch events from provider
        if integration.provider.name == 'google_calendar':
            events = cls._fetch_google_events(access_token, start_date, end_date)
        elif integration.provider.name == 'microsoft_outlook':
            events = cls._fetch_outlook_events(access_token, start_date, end_date)
        else:
            return
        
        # Store events
        for event in events:
            existing = CalendarSyncEvent.query.filter_by(
                integration_id=integration_id,
                external_event_id=event['id']
            ).first()
            
            if not existing:
                sync_event = CalendarSyncEvent(
                    integration_id=integration_id,
                    external_event_id=event['id'],
                    title=event['summary'],
                    description=event.get('description', ''),
                    start_time=datetime.fromisoformat(event['start']),
                    end_time=datetime.fromisoformat(event['end']),
                    sync_direction='calendar_to_coachconnect',
                    sync_status='synced'
                )
                db.session.add(sync_event)
        
        db.session.commit()
        logger.info(f"Synced {len(events)} events from calendar")
    
    @classmethod
    def _create_google_event(cls, access_token: str, event_data: Dict) -> Dict:
        """Create event in Google Calendar"""
        response = requests.post(
            'https://www.googleapis.com/calendar/v3/calendars/primary/events',
            headers={'Authorization': f'Bearer {access_token}'},
            json=event_data
        )
        response.raise_for_status()
        return response.json()
    
    @classmethod
    def _create_outlook_event(cls, access_token: str, event_data: Dict) -> Dict:
        """Create event in Outlook Calendar"""
        response = requests.post(
            'https://graph.microsoft.com/v1.0/me/events',
            headers={'Authorization': f'Bearer {access_token}'},
            json=event_data
        )
        response.raise_for_status()
        return response.json()
    
    @classmethod
    def _fetch_google_events(cls, access_token: str, start: datetime, end: datetime) -> List[Dict]:
        """Fetch events from Google Calendar"""
        response = requests.get(
            'https://www.googleapis.com/calendar/v3/calendars/primary/events',
            headers={'Authorization': f'Bearer {access_token}'},
            params={
                'timeMin': start.isoformat() + 'Z',
                'timeMax': end.isoformat() + 'Z',
                'singleEvents': True,
                'orderBy': 'startTime'
            }
        )
        response.raise_for_status()
        return response.json().get('items', [])
    
    @classmethod
    def _fetch_outlook_events(cls, access_token: str, start: datetime, end: datetime) -> List[Dict]:
        """Fetch events from Outlook Calendar"""
        response = requests.get(
            'https://graph.microsoft.com/v1.0/me/events',
            headers={'Authorization': f'Bearer {access_token}'},
            params={
                '$filter': f"start/dateTime ge '{start.isoformat()}' and end/dateTime le '{end.isoformat()}'",
                '$orderby': 'start/dateTime'
            }
        )
        response.raise_for_status()
        return response.json().get('value', [])
    
    @classmethod
    def _get_access_token(cls, integration: 'UserIntegration') -> str:
        """Get decrypted access token"""
        from app.services.integration_marketplace_service import IntegrationMarketplaceService
        
        credentials = integration.credentials[0] if integration.credentials else None
        if not credentials:
            raise ValueError("No credentials found")
        
        # Check if token is expired
        if credentials.expires_at and credentials.expires_at < datetime.utcnow():
            IntegrationMarketplaceService.refresh_access_token(integration.id)
            credentials = integration.credentials[0]
        
        return IntegrationMarketplaceService._decrypt(credentials.access_token)


class WearableSyncService:
    """Service for fitness wearable syncing"""
    
    @classmethod
    def sync_activity_data(
        cls,
        integration_id: int,
        date: datetime.date
    ) -> List['WearableActivitySync']:
        """Sync activity data from wearable"""
        from app.models.integration_models import UserIntegration
        from app.models.integration_specific_models import WearableActivitySync
        from app import db
        
        integration = UserIntegration.query.get(integration_id)
        if not integration:
            return []
        
        access_token = cls._get_access_token(integration)
        
        # Fetch data from provider
        if integration.provider.name == 'fitbit':
            data = cls._fetch_fitbit_data(access_token, date)
        elif integration.provider.name == 'apple_health':
            data = cls._fetch_apple_health_data(access_token, date)
        elif integration.provider.name == 'garmin':
            data = cls._fetch_garmin_data(access_token, date)
        else:
            return []
        
        # Store activity data
        synced_activities = []
        
        for activity_type, metrics in data.items():
            existing = WearableActivitySync.query.filter_by(
                integration_id=integration_id,
                user_id=integration.user_id,
                activity_date=date,
                activity_type=activity_type
            ).first()
            
            if existing:
                # Update existing
                for key, value in metrics.items():
                    setattr(existing, key, value)
                activity = existing
            else:
                # Create new
                activity = WearableActivitySync(
                    integration_id=integration_id,
                    user_id=integration.user_id,
                    wearable_type=integration.provider.name,
                    activity_date=date,
                    activity_type=activity_type,
                    **metrics
                )
                db.session.add(activity)
            
            synced_activities.append(activity)
        
        db.session.commit()
        
        logger.info(f"Synced {len(synced_activities)} activities for date {date}")
        return synced_activities
    
    @classmethod
    def _fetch_fitbit_data(cls, access_token: str, date: datetime.date) -> Dict:
        """Fetch data from Fitbit API"""
        date_str = date.strftime('%Y-%m-%d')
        base_url = f'https://api.fitbit.com/1/user/-/activities/date/{date_str}.json'
        
        response = requests.get(
            base_url,
            headers={'Authorization': f'Bearer {access_token}'}
        )
        response.raise_for_status()
        data = response.json()
        
        return {
            'steps': {
                'steps': data['summary'].get('steps', 0),
                'distance_meters': data['summary'].get('distances', [{}])[0].get('distance', 0) * 1000,
                'calories_burned': data['summary'].get('caloriesOut', 0),
                'active_minutes': data['summary'].get('veryActiveMinutes', 0) + data['summary'].get('fairlyActiveMinutes', 0)
            },
            'heart_rate': {
                'resting_heart_rate': data['summary'].get('restingHeartRate'),
                'avg_heart_rate': data['summary'].get('averageHeartRate')
            }
        }
    
    @classmethod
    def _fetch_apple_health_data(cls, access_token: str, date: datetime.date) -> Dict:
        """Fetch data from Apple Health (via HealthKit)"""
        # Apple Health typically requires native app integration
        # This would be handled via mobile app sync
        return {}
    
    @classmethod
    def _fetch_garmin_data(cls, access_token: str, date: datetime.date) -> Dict:
        """Fetch data from Garmin Connect"""
        date_str = date.strftime('%Y-%m-%d')
        
        # Daily summary
        response = requests.get(
            f'https://apis.garmin.com/wellness-api/rest/dailies',
            headers={'Authorization': f'Bearer {access_token}'},
            params={'uploadStartTimeInSeconds': date.strftime('%s')}
        )
        response.raise_for_status()
        data = response.json()[0] if response.json() else {}
        
        return {
            'steps': {
                'steps': data.get('totalSteps', 0),
                'distance_meters': data.get('totalDistanceMeters', 0),
                'calories_burned': data.get('activeKilocalories', 0),
                'active_minutes': data.get('activeTimeInSeconds', 0) // 60
            }
        }
    
    @classmethod
    def _get_access_token(cls, integration: 'UserIntegration') -> str:
        """Get decrypted access token"""
        from app.services.integration_marketplace_service import IntegrationMarketplaceService
        
        credentials = integration.credentials[0] if integration.credentials else None
        if not credentials:
            raise ValueError("No credentials found")
        
        return IntegrationMarketplaceService._decrypt(credentials.access_token)
    
    @classmethod
    def get_activity_summary(
        cls,
        user_id: int,
        start_date: datetime.date,
        end_date: datetime.date
    ) -> Dict:
        """Get activity summary for date range"""
        from app.models.integration_specific_models import WearableActivitySync
        
        activities = WearableActivitySync.query.filter_by(
            user_id=user_id
        ).filter(
            WearableActivitySync.activity_date >= start_date,
            WearableActivitySync.activity_date <= end_date
        ).all()
        
        total_steps = sum(a.steps or 0 for a in activities)
        total_distance = sum(a.distance_meters or 0 for a in activities)
        total_calories = sum(a.calories_burned or 0 for a in activities)
        total_active_minutes = sum(a.active_minutes or 0 for a in activities)
        
        avg_heart_rate = sum(a.avg_heart_rate or 0 for a in activities if a.avg_heart_rate) / len([a for a in activities if a.avg_heart_rate]) if activities else 0
        
        return {
            'period': {
                'start': start_date.isoformat(),
                'end': end_date.isoformat(),
                'days': (end_date - start_date).days + 1
            },
            'totals': {
                'steps': total_steps,
                'distance_meters': total_distance,
                'distance_km': round(total_distance / 1000, 2),
                'calories': total_calories,
                'active_minutes': total_active_minutes
            },
            'averages': {
                'steps_per_day': round(total_steps / ((end_date - start_date).days + 1)),
                'calories_per_day': round(total_calories / ((end_date - start_date).days + 1)),
                'heart_rate': round(avg_heart_rate)
            }
        }


class AutomationService:
    """Service for automation workflows"""
    
    @classmethod
    def trigger_workflow(cls, trigger_type: str, trigger_data: Dict):
        """Execute workflows for a trigger"""
        from app.models.integration_specific_models import AutomationWorkflow
        from app import db
        
        workflows = AutomationWorkflow.query.filter_by(
            trigger_type=trigger_type,
            is_active=True
        ).all()
        
        for workflow in workflows:
            # Check if conditions match
            if not cls._check_conditions(workflow.trigger_conditions, trigger_data):
                continue
            
            # Execute actions
            success = cls._execute_actions(workflow.actions, trigger_data)
            
            # Update statistics
            workflow.total_executions += 1
            if success:
                workflow.successful_executions += 1
            else:
                workflow.failed_executions += 1
            workflow.last_executed_at = datetime.utcnow()
            
            db.session.commit()
    
    @classmethod
    def _check_conditions(cls, conditions: Dict, data: Dict) -> bool:
        """Check if trigger conditions are met"""
        if not conditions:
            return True
        
        # Simple condition checking (can be extended)
        for key, value in conditions.items():
            if data.get(key) != value:
                return False
        
        return True
    
    @classmethod
    def _execute_actions(cls, actions: List[Dict], trigger_data: Dict) -> bool:
        """Execute workflow actions"""
        try:
            for action in actions:
                action_type = action['type']
                
                if action_type == 'send_slack_message':
                    cls._send_slack_message(action, trigger_data)
                elif action_type == 'create_crm_deal':
                    cls._create_crm_deal(action, trigger_data)
                elif action_type == 'send_email':
                    cls._send_email(action, trigger_data)
                # Add more action types as needed
            
            return True
        except Exception as e:
            logger.error(f"Workflow action failed: {str(e)}")
            return False
    
    @classmethod
    def _send_slack_message(cls, action: Dict, data: Dict):
        """Send Slack message"""
        # Implementation would use Slack API
        logger.info(f"Sending Slack message to {action['channel']}")
    
    @classmethod
    def _create_crm_deal(cls, action: Dict, data: Dict):
        """Create CRM deal"""
        # Implementation would use CRM API
        logger.info(f"Creating CRM deal in {action['pipeline']}")
    
    @classmethod
    def _send_email(cls, action: Dict, data: Dict):
        """Send email"""
        # Implementation would use email service
        logger.info(f"Sending email to {action['to']}")
