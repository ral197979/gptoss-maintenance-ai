"""
Screen Annotation API Routes - v6.8.0 Phase 2
Endpoints for screen annotation and screenshot capture
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity

from app.models.marketplace_models import db, User
from app.models.screen_annotation_models import ScreenAnnotation, ScreenCapture
from app.services.screen_annotation_service import ScreenAnnotationService

screen_annotation_bp = Blueprint('screen_annotation', __name__, url_prefix='/api/v1/screen-annotation')


@screen_annotation_bp.route('/annotate', methods=['POST'])
@jwt_required()
def create_annotation():
    """
    Create a screen annotation
    
    Body:
        {
            "booking_id": 123,
            "annotation_type": "pen",
            "annotation_data": {
                "points": [[x1,y1], [x2,y2], ...],
                "color": "#FF0000",
                "line_width": 3
            },
            "session_id": "session_abc",
            "timestamp_ms": 5000,
            "is_temporary": true
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        annotation = ScreenAnnotationService.create_annotation(
            booking_id=data.get('booking_id'),
            user_id=current_user_id,
            annotation_type=data.get('annotation_type'),
            annotation_data=data.get('annotation_data', {}),
            session_id=data.get('session_id'),
            screen_id=data.get('screen_id'),
            timestamp_ms=data.get('timestamp_ms'),
            is_temporary=data.get('is_temporary', True)
        )
        
        return jsonify({
            'success': True,
            'data': annotation.to_dict()
        }), 201
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error creating annotation: {str(e)}")
        return jsonify({'error': 'Failed to create annotation'}), 500


@screen_annotation_bp.route('/session/<int:booking_id>', methods=['GET'])
@jwt_required()
def get_session_annotations(booking_id):
    """Get all annotations for a session"""
    try:
        session_id = request.args.get('session_id')
        include_cleared = request.args.get('include_cleared', 'false').lower() == 'true'
        
        annotations = ScreenAnnotationService.get_session_annotations(
            booking_id=booking_id,
            session_id=session_id,
            include_cleared=include_cleared
        )
        
        return jsonify({
            'success': True,
            'data': [a.to_dict() for a in annotations]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting annotations: {str(e)}")
        return jsonify({'error': 'Failed to get annotations'}), 500


@screen_annotation_bp.route('/clear/<int:booking_id>', methods=['POST'])
@jwt_required()
def clear_annotations(booking_id):
    """Clear all visible annotations"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json() or {}
        
        count = ScreenAnnotationService.clear_annotations(
            booking_id=booking_id,
            user_id=current_user_id,
            session_id=data.get('session_id')
        )
        
        return jsonify({
            'success': True,
            'message': f'Cleared {count} annotations'
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error clearing annotations: {str(e)}")
        return jsonify({'error': 'Failed to clear annotations'}), 500


@screen_annotation_bp.route('/capture', methods=['POST'])
@jwt_required()
def capture_screenshot():
    """
    Capture screenshot
    
    Body:
        {
            "booking_id": 123,
            "title": "Important Diagram",
            "description": "Key concepts",
            "width": 1920,
            "height": 1080,
            "session_timestamp_ms": 30000,
            "include_annotations": true
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        # In production, would receive actual image data
        image_data = b''  # Placeholder
        
        capture = ScreenAnnotationService.capture_screenshot(
            booking_id=data.get('booking_id'),
            user_id=current_user_id,
            title=data.get('title'),
            description=data.get('description'),
            image_data=image_data,
            width=data.get('width'),
            height=data.get('height'),
            session_timestamp_ms=data.get('session_timestamp_ms'),
            include_annotations=data.get('include_annotations', True)
        )
        
        return jsonify({
            'success': True,
            'data': capture.to_dict()
        }), 201
        
    except Exception as e:
        current_app.logger.error(f"Error capturing screenshot: {str(e)}")
        return jsonify({'error': 'Failed to capture screenshot'}), 500


@screen_annotation_bp.route('/captures/<int:booking_id>', methods=['GET'])
@jwt_required()
def get_captures(booking_id):
    """Get all screenshots for a booking"""
    try:
        captures = ScreenCapture.query.filter_by(
            booking_id=booking_id
        ).order_by(ScreenCapture.captured_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [c.to_dict() for c in captures]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting captures: {str(e)}")
        return jsonify({'error': 'Failed to get captures'}), 500


@screen_annotation_bp.route('/capture/<int:capture_id>/share', methods=['POST'])
@jwt_required()
def share_capture(capture_id):
    """
    Share screenshot
    
    Body:
        {
            "user_ids": [123, 456]
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        success = ScreenAnnotationService.share_capture(
            capture_id=capture_id,
            user_id=current_user_id,
            shared_with_ids=data.get('user_ids', [])
        )
        
        if success:
            return jsonify({
                'success': True,
                'message': 'Screenshot shared'
            }), 200
        else:
            return jsonify({'error': 'Failed to share screenshot'}), 400
        
    except Exception as e:
        current_app.logger.error(f"Error sharing capture: {str(e)}")
        return jsonify({'error': 'Failed to share screenshot'}), 500


@screen_annotation_bp.route('/presets', methods=['GET'])
@jwt_required()
def get_presets():
    """Get user's annotation presets"""
    try:
        current_user_id = get_jwt_identity()
        
        presets = ScreenAnnotationService.get_user_presets(current_user_id)
        
        return jsonify({
            'success': True,
            'data': [p.to_dict() for p in presets]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting presets: {str(e)}")
        return jsonify({'error': 'Failed to get presets'}), 500


@screen_annotation_bp.route('/presets', methods=['POST'])
@jwt_required()
def save_preset():
    """
    Save annotation preset
    
    Body:
        {
            "name": "Red Highlighter",
            "tool_type": "highlighter",
            "color": "#FF0000",
            "line_width": 5,
            "opacity": 0.5,
            "is_default": false
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        preset = ScreenAnnotationService.save_annotation_preset(
            user_id=current_user_id,
            name=data.get('name'),
            tool_type=data.get('tool_type'),
            color=data.get('color'),
            line_width=data.get('line_width'),
            opacity=data.get('opacity'),
            is_default=data.get('is_default', False),
            settings=data.get('settings')
        )
        
        return jsonify({
            'success': True,
            'data': preset.to_dict()
        }), 201
        
    except Exception as e:
        current_app.logger.error(f"Error saving preset: {str(e)}")
        return jsonify({'error': 'Failed to save preset'}), 500


@screen_annotation_bp.route('/history/<int:booking_id>', methods=['GET'])
@jwt_required()
def get_annotation_history(booking_id):
    """Get annotation history for replay"""
    try:
        start_time_ms = request.args.get('start_time_ms', type=int)
        end_time_ms = request.args.get('end_time_ms', type=int)
        
        history = ScreenAnnotationService.get_annotation_history(
            booking_id=booking_id,
            start_time_ms=start_time_ms,
            end_time_ms=end_time_ms
        )
        
        return jsonify({
            'success': True,
            'data': {
                'history': history,
                'count': len(history)
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting history: {str(e)}")
        return jsonify({'error': 'Failed to get history'}), 500
