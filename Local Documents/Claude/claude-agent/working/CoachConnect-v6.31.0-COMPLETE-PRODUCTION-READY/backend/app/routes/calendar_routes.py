"""
Calendar Routes - Calendar Integration Management
CoachConnect v6.0.0

Handles calendar connections (Google, Outlook) and event syncing
"""

import logging
from flask import Blueprint, request, jsonify, redirect
from flask_jwt_extended import jwt_required, get_jwt_identity
from app import db
from app.models.marketplace_models import User
from app.models.calendar_connection import CalendarConnection, CalendarEvent
from app.services.google_calendar_service import GoogleCalendarService
from datetime import datetime
import secrets

logger = logging.getLogger(__name__)
calendar_bp = Blueprint('calendar', __name__, url_prefix='/api/calendar')


# Google Calendar OAuth Routes

@calendar_bp.route('/google/connect', methods=['GET'])
@jwt_required()
def google_connect():
    """Initiate Google Calendar OAuth flow"""
    try:
        user_id = get_jwt_identity()
        
        # Generate state for CSRF protection
        state = f"{user_id}:{secrets.token_urlsafe(32)}"
        
        # Get authorization URL
        auth_url, _ = GoogleCalendarService.get_authorization_url(state)
        
        return jsonify({
            'authorization_url': auth_url,
            'state': state
        }), 200
        
    except Exception as e:
        logger.error(f'Google calendar connect failed: {e}')
        return jsonify({'error': 'An internal error occurred'}), 500


@calendar_bp.route('/google/callback', methods=['POST'])
@jwt_required()
def google_callback():
    """Handle Google Calendar OAuth callback"""
    try:
        user_id = get_jwt_identity()
        data = request.get_json()
        
        if 'code' not in data:
            return jsonify({'error': 'Authorization code required'}), 400
        
        # Exchange code for tokens
        tokens = GoogleCalendarService.exchange_code_for_tokens(data['code'])
        
        # Get user info
        user_info = GoogleCalendarService.get_user_info(tokens['access_token'])
        
        # Get primary calendar
        calendars = GoogleCalendarService.list_calendars(tokens['access_token'])
        primary_calendar = next((c for c in calendars if c.get('primary')), calendars[0])
        
        # Check if connection already exists
        existing = CalendarConnection.query.filter_by(
            user_id=user_id,
            provider='google'
        ).first()
        
        if existing:
            # Update existing connection
            existing.access_token = tokens['access_token']
            existing.refresh_token = tokens.get('refresh_token') or existing.refresh_token
            existing.token_expires_at = tokens['token_expires_at']
            existing.provider_account_id = user_info['account_id']
            existing.provider_account_name = user_info['account_name']
            existing.calendar_id = primary_calendar['id']
            existing.calendar_name = primary_calendar['name']
            existing.is_active = True
            existing.connection_status = 'connected'
            calendar_connection = existing
        else:
            # Create new connection
            calendar_connection = CalendarConnection(
                user_id=user_id,
                provider='google',
                provider_account_id=user_info['account_id'],
                provider_account_name=user_info['account_name'],
                access_token=tokens['access_token'],
                refresh_token=tokens.get('refresh_token'),
                token_expires_at=tokens['token_expires_at'],
                calendar_id=primary_calendar['id'],
                calendar_name=primary_calendar['name'],
                sync_enabled=True,
                auto_sync_bookings=True,
                is_active=True,
                connection_status='connected'
            )
            db.session.add(calendar_connection)
        
        db.session.commit()
        
        return jsonify({
            'message': 'Google Calendar connected successfully',
            'connection': calendar_connection.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        logger.error(f'Google calendar callback failed: {e}')
        return jsonify({'error': 'An internal error occurred'}), 500


@calendar_bp.route('/connections', methods=['GET'])
@jwt_required()
def list_connections():
    """List user's calendar connections"""
    try:
        user_id = get_jwt_identity()
        
        connections = CalendarConnection.query.filter_by(
            user_id=user_id,
            is_active=True
        ).all()
        
        connections_data = [conn.to_dict() for conn in connections]
        
        return jsonify({'connections': connections_data}), 200
        
    except Exception as e:
        logger.error(f'List calendar connections failed: {e}')
        return jsonify({'error': 'An internal error occurred'}), 500


@calendar_bp.route('/connections/<int:connection_id>', methods=['GET'])
@jwt_required()
def get_connection(connection_id):
    """Get specific calendar connection"""
    try:
        user_id = get_jwt_identity()
        
        connection = CalendarConnection.query.filter_by(
            id=connection_id,
            user_id=user_id
        ).first()
        
        if not connection:
            return jsonify({'error': 'Connection not found'}), 404
        
        return jsonify(connection.to_dict()), 200
        
    except Exception as e:
        logger.error(f'Get calendar connection failed: {e}')
        return jsonify({'error': 'An internal error occurred'}), 500


@calendar_bp.route('/connections/<int:connection_id>', methods=['PUT'])
@jwt_required()
def update_connection(connection_id):
    """Update calendar connection settings"""
    try:
        user_id = get_jwt_identity()
        
        connection = CalendarConnection.query.filter_by(
            id=connection_id,
            user_id=user_id
        ).first()
        
        if not connection:
            return jsonify({'error': 'Connection not found'}), 404
        
        data = request.get_json()
        
        # Update settings
        if 'sync_enabled' in data:
            connection.sync_enabled = data['sync_enabled']
        if 'auto_sync_bookings' in data:
            connection.auto_sync_bookings = data['auto_sync_bookings']
        if 'sync_direction' in data:
            connection.sync_direction = data['sync_direction']
        
        db.session.commit()
        
        return jsonify({
            'message': 'Connection updated successfully',
            'connection': connection.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        logger.error(f'Update calendar connection failed: {e}')
        return jsonify({'error': 'An internal error occurred'}), 500


@calendar_bp.route('/connections/<int:connection_id>', methods=['DELETE'])
@jwt_required()
def disconnect_calendar(connection_id):
    """Disconnect calendar"""
    try:
        user_id = get_jwt_identity()
        
        connection = CalendarConnection.query.filter_by(
            id=connection_id,
            user_id=user_id
        ).first()
        
        if not connection:
            return jsonify({'error': 'Connection not found'}), 404
        
        # Soft delete
        connection.is_active = False
        connection.connection_status = 'disconnected'
        db.session.commit()
        
        return jsonify({'message': 'Calendar disconnected successfully'}), 200
        
    except Exception as e:
        db.session.rollback()
        logger.error(f'Disconnect calendar failed: {e}')
        return jsonify({'error': 'An internal error occurred'}), 500


@calendar_bp.route('/create-event', methods=['POST'])
@jwt_required()
def create_calendar_event():
    """Create event in connected calendar"""
    try:
        user_id = get_jwt_identity()
        data = request.get_json()
        
        required_fields = ['booking_id', 'title', 'start_time', 'end_time']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'{field} is required'}), 400
        
        # Get user's active calendar connection
        connection = CalendarConnection.query.filter_by(
            user_id=user_id,
            is_active=True,
            sync_enabled=True
        ).first()
        
        if not connection:
            return jsonify({'error': 'No active calendar connection found'}), 404
        
        # Check if token needs refresh
        if not connection.is_token_valid():
            if connection.provider == 'google':
                tokens = GoogleCalendarService.refresh_access_token(connection.refresh_token)
                connection.access_token = tokens['access_token']
                connection.token_expires_at = tokens['token_expires_at']
                db.session.commit()
        
        # Prepare event data
        event_data = {
            'title': data['title'],
            'description': data.get('description', ''),
            'start_time': datetime.fromisoformat(data['start_time'].replace('Z', '+00:00')),
            'end_time': datetime.fromisoformat(data['end_time'].replace('Z', '+00:00')),
            'location': data.get('location'),
            'timezone': data.get('timezone', 'UTC'),
            'attendees': data.get('attendees', []),
            'add_video_conference': data.get('add_video_conference', False),
            'booking_id': data['booking_id']
        }
        
        # Create event based on provider
        if connection.provider == 'google':
            result = GoogleCalendarService.create_event(
                connection.access_token,
                connection.calendar_id,
                event_data
            )
        else:
            return jsonify({'error': 'Provider not supported yet'}), 400
        
        # Track event
        calendar_event = CalendarEvent(
            calendar_connection_id=connection.id,
            booking_id=data['booking_id'],
            provider_event_id=result['event_id'],
            provider_event_url=result.get('event_url'),
            title=data['title'],
            description=event_data['description'],
            start_time=event_data['start_time'],
            end_time=event_data['end_time'],
            location=event_data.get('location'),
            sync_status='synced',
            last_synced_at=datetime.utcnow()
        )
        
        db.session.add(calendar_event)
        
        # Update connection sync status
        connection.last_sync_at = datetime.utcnow()
        connection.last_sync_status = 'success'
        
        db.session.commit()
        
        return jsonify({
            'message': 'Event created successfully',
            'event': calendar_event.to_dict(),
            'provider_event_url': result.get('event_url'),
            'hangout_link': result.get('hangout_link')
        }), 201
        
    except Exception as e:
        db.session.rollback()
        logger.error(f'Create calendar event failed: {e}')
        return jsonify({'error': 'An internal error occurred'}), 500


@calendar_bp.route('/events/<int:booking_id>', methods=['GET'])
@jwt_required()
def get_booking_events(booking_id):
    """Get calendar events for a booking"""
    try:
        user_id = get_jwt_identity()
        
        # Get user's connections
        connections = CalendarConnection.query.filter_by(
            user_id=user_id,
            is_active=True
        ).all()
        
        if not connections:
            return jsonify({'events': []}), 200
        
        connection_ids = [c.id for c in connections]
        
        events = CalendarEvent.query.filter(
            CalendarEvent.calendar_connection_id.in_(connection_ids),
            CalendarEvent.booking_id == booking_id
        ).all()
        
        events_data = [event.to_dict() for event in events]
        
        return jsonify({'events': events_data}), 200
        
    except Exception as e:
        logger.error(f'Get booking events failed: {e}')
        return jsonify({'error': 'An internal error occurred'}), 500


@calendar_bp.route('/sync-status', methods=['GET'])
@jwt_required()
def get_sync_status():
    """Get calendar sync status"""
    try:
        user_id = get_jwt_identity()
        
        connections = CalendarConnection.query.filter_by(
            user_id=user_id,
            is_active=True
        ).all()
        
        status = {
            'connected': len(connections) > 0,
            'connections': []
        }
        
        for conn in connections:
            status['connections'].append({
                'id': conn.id,
                'provider': conn.provider,
                'calendar_name': conn.calendar_name,
                'sync_enabled': conn.sync_enabled,
                'last_sync_at': conn.last_sync_at.isoformat() if conn.last_sync_at else None,
                'last_sync_status': conn.last_sync_status,
                'token_valid': conn.is_token_valid()
            })
        
        return jsonify(status), 200
        
    except Exception as e:
        logger.error(f'Get sync status failed: {e}')
        return jsonify({'error': 'An internal error occurred'}), 500
