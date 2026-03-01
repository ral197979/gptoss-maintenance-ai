"""
Video Routes - Video Recording Management
CoachConnect v6.0.0

Handles video upload, processing, and playback
"""

from flask import Blueprint, request, jsonify, send_file
from flask_jwt_extended import jwt_required, get_jwt_identity
from werkzeug.utils import secure_filename
from app import db
from app.models.marketplace_models import User
from app.models.video_recording import VideoRecording, VideoView
from app.services.video_service import VideoService
from datetime import datetime
import os

video_bp = Blueprint('video', __name__, url_prefix='/api/video')


@video_bp.route('/upload', methods=['POST'])
@jwt_required()
def upload_video():
    """Upload video recording"""
    try:
        user_id = get_jwt_identity()
        
        # Check if file is present
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400
        
        video_file = request.files['video']
        
        if video_file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Validate file
        is_valid, message = VideoService.validate_video_file(video_file.filename)
        if not is_valid:
            return jsonify({'error': message}), 400
        
        # Get form data
        session_id = request.form.get('session_id', type=int)
        title = request.form.get('title', 'Untitled Recording')
        description = request.form.get('description', '')
        recording_type = request.form.get('recording_type', 'session')
        
        if not session_id:
            return jsonify({'error': 'session_id is required'}), 400
        
        # Save file
        filename = VideoService.get_safe_filename(video_file.filename)
        file_path = os.path.join(VideoService.UPLOAD_FOLDER, filename)
        os.makedirs(VideoService.UPLOAD_FOLDER, exist_ok=True)
        video_file.save(file_path)
        
        # Create database record
        video_recording = VideoRecording(
            session_id=session_id,
            user_id=user_id,
            title=title,
            description=description,
            filename=filename,
            file_path=file_path,
            recording_type=recording_type,
            upload_status='completed',
            upload_progress=100,
            uploaded_at=datetime.utcnow()
        )
        
        db.session.add(video_recording)
        db.session.flush()  # Get the ID
        
        # Process video asynchronously (in production, use Celery/background task)
        try:
            # Extract metadata
            metadata = VideoService.get_video_metadata(file_path)
            video_recording.duration = int(metadata['duration'])
            video_recording.file_size = metadata['size']
            video_recording.resolution = metadata['resolution']
            video_recording.format = metadata['format']
            video_recording.codec = metadata['codec']
            video_recording.bitrate = metadata['bitrate']
            video_recording.fps = int(metadata['fps'])
            
            # Generate thumbnail
            thumbnail_filename = f"thumb_{filename}.jpg"
            thumbnail_path = os.path.join(VideoService.THUMBNAIL_FOLDER, thumbnail_filename)
            VideoService.generate_thumbnail(file_path, thumbnail_path)
            video_recording.thumbnail_path = thumbnail_path
            video_recording.thumbnail_url = f"/api/video/thumbnails/{thumbnail_filename}"
            
            video_recording.processing_status = 'completed'
            video_recording.processing_progress = 100
            video_recording.processed_at = datetime.utcnow()
            
        except Exception as e:
            video_recording.processing_status = 'failed'
            video_recording.processing_error = str(e)
        
        # Set file URL
        video_recording.file_url = f"/api/video/stream/{video_recording.id}"
        
        db.session.commit()
        
        return jsonify({
            'message': 'Video uploaded successfully',
            'video': video_recording.to_dict()
        }), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@video_bp.route('/recordings/<int:session_id>', methods=['GET'])
@jwt_required()
def get_session_recordings(session_id):
    """Get all recordings for a session"""
    try:
        user_id = get_jwt_identity()
        
        recordings = VideoRecording.query.filter_by(session_id=session_id).order_by(
            VideoRecording.recorded_at.desc()
        ).all()
        
        recordings_data = [rec.to_dict() for rec in recordings]
        
        return jsonify({'recordings': recordings_data}), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@video_bp.route('/recordings', methods=['GET'])
@jwt_required()
def get_my_recordings():
    """Get user's video recordings"""
    try:
        user_id = get_jwt_identity()
        
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 20, type=int)
        
        recordings_query = VideoRecording.query.filter_by(user_id=user_id).order_by(
            VideoRecording.created_at.desc()
        )
        
        recordings_paginated = recordings_query.paginate(
            page=page,
            per_page=per_page,
            error_out=False
        )
        
        recordings_data = [rec.to_dict() for rec in recordings_paginated.items]
        
        return jsonify({
            'recordings': recordings_data,
            'total': recordings_paginated.total,
            'pages': recordings_paginated.pages,
            'current_page': page
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@video_bp.route('/<int:video_id>', methods=['GET'])
@jwt_required()
def get_video(video_id):
    """Get video details"""
    try:
        user_id = get_jwt_identity()
        
        video = VideoRecording.query.get(video_id)
        if not video:
            return jsonify({'error': 'Video not found'}), 404
        
        # Check access
        if video.user_id != user_id and video.access_level == 'private':
            return jsonify({'error': 'Access denied'}), 403
        
        return jsonify(video.to_dict()), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@video_bp.route('/<int:video_id>', methods=['DELETE'])
@jwt_required()
def delete_video(video_id):
    """Delete video recording"""
    try:
        user_id = get_jwt_identity()
        
        video = VideoRecording.query.get(video_id)
        if not video:
            return jsonify({'error': 'Video not found'}), 404
        
        if video.user_id != user_id:
            return jsonify({'error': 'Access denied'}), 403
        
        # Delete files
        VideoService.delete_video_files(video.file_path, video.thumbnail_path)
        
        # Delete from database
        db.session.delete(video)
        db.session.commit()
        
        return jsonify({'message': 'Video deleted successfully'}), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@video_bp.route('/stream/<int:video_id>', methods=['GET'])
@jwt_required()
def stream_video(video_id):
    """Stream video file"""
    try:
        user_id = get_jwt_identity()
        
        video = VideoRecording.query.get(video_id)
        if not video:
            return jsonify({'error': 'Video not found'}), 404
        
        # Check access
        if video.user_id != user_id and video.access_level == 'private':
            return jsonify({'error': 'Access denied'}), 403
        
        if not os.path.exists(video.file_path):
            return jsonify({'error': 'Video file not found'}), 404
        
        return send_file(
            video.file_path,
            mimetype=f'video/{video.format}',
            as_attachment=False
        )
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@video_bp.route('/thumbnails/<filename>', methods=['GET'])
def get_thumbnail(filename):
    """Get video thumbnail"""
    try:
        thumbnail_path = os.path.join(VideoService.THUMBNAIL_FOLDER, filename)
        
        if not os.path.exists(thumbnail_path):
            return jsonify({'error': 'Thumbnail not found'}), 404
        
        return send_file(thumbnail_path, mimetype='image/jpeg')
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@video_bp.route('/<int:video_id>/track-view', methods=['POST'])
@jwt_required()
def track_video_view(video_id):
    """Track video view"""
    try:
        user_id = get_jwt_identity()
        data = request.get_json()
        
        video = VideoRecording.query.get(video_id)
        if not video:
            return jsonify({'error': 'Video not found'}), 404
        
        # Find or create view record
        view = VideoView.query.filter_by(
            video_id=video_id,
            user_id=user_id
        ).first()
        
        if not view:
            view = VideoView(
                video_id=video_id,
                user_id=user_id
            )
            db.session.add(view)
        
        # Update view data
        if 'duration_watched' in data:
            view.duration_watched = data['duration_watched']
        if 'last_position' in data:
            view.last_position = data['last_position']
        
        # Calculate completion percentage
        if video.duration and view.duration_watched:
            view.completion_percentage = min(100, int((view.duration_watched / video.duration) * 100))
        
        db.session.commit()
        
        return jsonify({
            'message': 'View tracked successfully',
            'view': view.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@video_bp.route('/<int:video_id>/stats', methods=['GET'])
@jwt_required()
def get_video_stats(video_id):
    """Get video statistics"""
    try:
        user_id = get_jwt_identity()
        
        video = VideoRecording.query.get(video_id)
        if not video:
            return jsonify({'error': 'Video not found'}), 404
        
        if video.user_id != user_id:
            return jsonify({'error': 'Access denied'}), 403
        
        total_views = video.views.count()
        unique_viewers = db.session.query(VideoView.user_id).filter_by(
            video_id=video_id
        ).distinct().count()
        
        avg_completion = db.session.query(
            db.func.avg(VideoView.completion_percentage)
        ).filter_by(video_id=video_id).scalar() or 0
        
        return jsonify({
            'total_views': total_views,
            'unique_viewers': unique_viewers,
            'average_completion': round(float(avg_completion), 2)
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
