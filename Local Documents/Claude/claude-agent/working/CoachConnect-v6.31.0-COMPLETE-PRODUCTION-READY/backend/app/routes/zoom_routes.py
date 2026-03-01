"""
Zoom Routes - Zoom Meeting Integration
CoachConnect v6.0.0
"""

from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
from app import db
from app.models.marketplace_models import User
from app.models.zoom_meeting import ZoomMeeting
from datetime import datetime
import os
import requests
import base64

zoom_bp = Blueprint('zoom', __name__, url_prefix='/api/zoom')

# Zoom API Configuration
ZOOM_API_KEY = os.getenv('ZOOM_API_KEY')
ZOOM_API_SECRET = os.getenv('ZOOM_API_SECRET')
ZOOM_API_BASE = 'https://api.zoom.us/v2'


def get_zoom_token():
    """Get Zoom JWT token"""
    # In production, use OAuth 2.0
    return ZOOM_API_KEY  # Simplified


@zoom_bp.route('/create-meeting', methods=['POST'])
@jwt_required()
def create_meeting():
    """Create Zoom meeting"""
    try:
        user_id = get_jwt_identity()
        data = request.get_json()
        
        session_id = data.get('session_id')
        topic = data.get('topic', 'CoachConnect Session')
        start_time = data.get('start_time')
        duration = data.get('duration', 60)
        
        if not session_id:
            return jsonify({'error': 'session_id required'}), 400
        
        # Create Zoom meeting via API
        headers = {
            'Authorization': f'Bearer {get_zoom_token()}',
            'Content-Type': 'application/json'
        }
        
        meeting_data = {
            'topic': topic,
            'type': 2,  # Scheduled meeting
            'start_time': start_time,
            'duration': duration,
            'timezone': 'UTC',
            'settings': {
                'host_video': True,
                'participant_video': True,
                'join_before_host': False,
                'mute_upon_entry': True,
                'waiting_room': True,
                'auto_recording': 'cloud'
            }
        }
        
        response = requests.post(
            f'{ZOOM_API_BASE}/users/me/meetings',
            headers=headers,
            json=meeting_data
        )
        
        if response.status_code != 201:
            return jsonify({'error': 'Failed to create Zoom meeting'}), 500
        
        zoom_data = response.json()
        
        # Save to database
        meeting = ZoomMeeting(
            session_id=session_id,
            host_id=user_id,
            zoom_meeting_id=str(zoom_data['id']),
            meeting_password=zoom_data.get('password'),
            join_url=zoom_data['join_url'],
            start_url=zoom_data['start_url'],
            topic=topic,
            duration=duration,
            start_time=datetime.fromisoformat(start_time.replace('Z', '+00:00')) if start_time else None
        )
        
        db.session.add(meeting)
        db.session.commit()
        
        return jsonify({
            'message': 'Meeting created successfully',
            'meeting': meeting.to_dict()
        }), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@zoom_bp.route('/meetings/<int:session_id>', methods=['GET'])
@jwt_required()
def get_session_meetings(session_id):
    """Get Zoom meetings for session"""
    try:
        meetings = ZoomMeeting.query.filter_by(session_id=session_id).all()
        return jsonify({
            'meetings': [m.to_dict() for m in meetings]
        }), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@zoom_bp.route('/meetings/<int:meeting_id>', methods=['DELETE'])
@jwt_required()
def delete_meeting(meeting_id):
    """Delete Zoom meeting"""
    try:
        user_id = get_jwt_identity()
        meeting = ZoomMeeting.query.get(meeting_id)
        
        if not meeting or meeting.host_id != user_id:
            return jsonify({'error': 'Meeting not found'}), 404
        
        # Delete from Zoom
        headers = {'Authorization': f'Bearer {get_zoom_token()}'}
        requests.delete(
            f'{ZOOM_API_BASE}/meetings/{meeting.zoom_meeting_id}',
            headers=headers
        )
        
        db.session.delete(meeting)
        db.session.commit()
        
        return jsonify({'message': 'Meeting deleted'}), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500
