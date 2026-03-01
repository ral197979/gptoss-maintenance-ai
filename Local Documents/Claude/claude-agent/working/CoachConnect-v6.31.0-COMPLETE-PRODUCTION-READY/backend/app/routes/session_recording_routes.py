"""
Session Recording API Routes - v6.8.0 Phase 2
Endpoints for video recording, playback, and management
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity

from app.models.marketplace_models import db, User
from app.models.session_recording_models import SessionRecording
from app.services.session_recording_service import SessionRecordingService

recording_bp = Blueprint('recording', __name__, url_prefix='/api/v1/recordings')


@recording_bp.route('/create', methods=['POST'])
@jwt_required()
def create_recording():
    """
    Create new recording
    
    Body:
        {
            "booking_id": 123,
            "client_id": 456,
            "title": "Session 1",
            "description": "Introduction session",
            "consent_given": true,
            "consent_by": 456
        }
    """
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'coach':
            return jsonify({'error': 'Coach access required'}), 403
        
        data = request.get_json()
        
        recording = SessionRecordingService.create_recording(
            booking_id=data.get('booking_id'),
            coach_id=current_user_id,
            client_id=data.get('client_id'),
            title=data.get('title'),
            description=data.get('description'),
            consent_given=data.get('consent_given', False),
            consent_by=data.get('consent_by')
        )
        
        return jsonify({
            'success': True,
            'data': recording.to_dict()
        }), 201
        
    except Exception as e:
        current_app.logger.error(f"Error creating recording: {str(e)}")
        return jsonify({'error': 'Failed to create recording'}), 500


@recording_bp.route('/<int:recording_id>/upload', methods=['POST'])
@jwt_required()
def upload_video(recording_id):
    """
    Upload video file
    
    Form Data:
        video: Video file
        duration_seconds: Video duration
        resolution: Resolution (e.g., "1920x1080")
        codec: Video codec
    """
    try:
        # In production, would handle actual file upload
        video_data = b''  # Placeholder
        
        duration_seconds = request.form.get('duration_seconds', type=int)
        resolution = request.form.get('resolution')
        codec = request.form.get('codec')
        
        recording = SessionRecordingService.upload_video(
            recording_id=recording_id,
            video_data=video_data,
            duration_seconds=duration_seconds,
            resolution=resolution,
            codec=codec
        )
        
        return jsonify({
            'success': True,
            'message': 'Video uploaded',
            'data': recording.to_dict()
        }), 200
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error uploading video: {str(e)}")
        return jsonify({'error': 'Failed to upload video'}), 500


@recording_bp.route('/<int:recording_id>', methods=['GET'])
@jwt_required()
def get_recording(recording_id):
    """Get recording details"""
    try:
        current_user_id = get_jwt_identity()
        
        # Check access
        if not SessionRecordingService.check_access(recording_id, current_user_id):
            return jsonify({'error': 'Access denied'}), 403
        
        recording = SessionRecording.query.get(recording_id)
        if not recording:
            return jsonify({'error': 'Recording not found'}), 404
        
        return jsonify({
            'success': True,
            'data': recording.to_dict(include_path=True)
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting recording: {str(e)}")
        return jsonify({'error': 'Failed to get recording'}), 500


@recording_bp.route('/<int:recording_id>/playback', methods=['GET'])
@jwt_required()
def get_playback_info(recording_id):
    """Get playback info with bookmarks and transcript"""
    try:
        current_user_id = get_jwt_identity()
        
        if not SessionRecordingService.check_access(recording_id, current_user_id):
            return jsonify({'error': 'Access denied'}), 403
        
        playback_info = SessionRecordingService.get_playback_info(recording_id)
        
        if not playback_info:
            return jsonify({'error': 'Recording not found'}), 404
        
        return jsonify({
            'success': True,
            'data': playback_info
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting playback info: {str(e)}")
        return jsonify({'error': 'Failed to get playback info'}), 500


@recording_bp.route('/<int:recording_id>/bookmark', methods=['POST'])
@jwt_required()
def add_bookmark(recording_id):
    """
    Add bookmark/chapter
    
    Body:
        {
            "timestamp_seconds": 300,
            "title": "Chapter 1: Introduction",
            "description": "Overview of concepts",
            "bookmark_type": "chapter",
            "tags": ["intro", "concepts"]
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        bookmark = SessionRecordingService.add_bookmark(
            recording_id=recording_id,
            user_id=current_user_id,
            timestamp_seconds=data.get('timestamp_seconds'),
            title=data.get('title'),
            description=data.get('description'),
            bookmark_type=data.get('bookmark_type', 'chapter'),
            tags=data.get('tags', [])
        )
        
        return jsonify({
            'success': True,
            'data': bookmark.to_dict()
        }), 201
        
    except Exception as e:
        current_app.logger.error(f"Error adding bookmark: {str(e)}")
        return jsonify({'error': 'Failed to add bookmark'}), 500


@recording_bp.route('/<int:recording_id>/view', methods=['POST'])
@jwt_required()
def track_view(recording_id):
    """
    Track recording view
    
    Body:
        {
            "watch_duration_seconds": 1800,
            "last_position_seconds": 900,
            "completed": false,
            "device_type": "web"
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        view = SessionRecordingService.track_view(
            recording_id=recording_id,
            user_id=current_user_id,
            watch_duration_seconds=data.get('watch_duration_seconds'),
            last_position_seconds=data.get('last_position_seconds'),
            completed=data.get('completed', False),
            device_type=data.get('device_type'),
            ip_address=request.remote_addr,
            user_agent=request.headers.get('User-Agent')
        )
        
        return jsonify({
            'success': True,
            'message': 'View tracked',
            'data': view.to_dict()
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error tracking view: {str(e)}")
        return jsonify({'error': 'Failed to track view'}), 500


@recording_bp.route('/<int:recording_id>/share', methods=['POST'])
@jwt_required()
def share_recording(recording_id):
    """
    Share recording
    
    Body:
        {
            "user_ids": [123, 456],
            "expires_hours": 48
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        recording = SessionRecording.query.get(recording_id)
        if not recording or recording.coach_id != current_user_id:
            return jsonify({'error': 'Access denied'}), 403
        
        success = SessionRecordingService.share_recording(
            recording_id=recording_id,
            shared_with_ids=data.get('user_ids', []),
            expires_hours=data.get('expires_hours')
        )
        
        if success:
            return jsonify({
                'success': True,
                'message': 'Recording shared'
            }), 200
        else:
            return jsonify({'error': 'Failed to share recording'}), 400
        
    except Exception as e:
        current_app.logger.error(f"Error sharing recording: {str(e)}")
        return jsonify({'error': 'Failed to share recording'}), 500


@recording_bp.route('/list', methods=['GET'])
@jwt_required()
def list_recordings():
    """List user's accessible recordings"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if user.role == 'coach':
            recordings = SessionRecording.query.filter_by(
                coach_id=current_user_id
            ).order_by(SessionRecording.recorded_at.desc()).all()
        else:
            recordings = SessionRecording.query.filter_by(
                client_id=current_user_id
            ).order_by(SessionRecording.recorded_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [r.to_dict() for r in recordings]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error listing recordings: {str(e)}")
        return jsonify({'error': 'Failed to list recordings'}), 500


@recording_bp.route('/<int:recording_id>', methods=['DELETE'])
@jwt_required()
def delete_recording(recording_id):
    """Delete recording"""
    try:
        current_user_id = get_jwt_identity()
        
        success = SessionRecordingService.delete_recording(
            recording_id=recording_id,
            user_id=current_user_id
        )
        
        if success:
            return jsonify({
                'success': True,
                'message': 'Recording deleted'
            }), 200
        else:
            return jsonify({'error': 'Failed to delete recording'}), 400
        
    except Exception as e:
        current_app.logger.error(f"Error deleting recording: {str(e)}")
        return jsonify({'error': 'Failed to delete recording'}), 500
