"""
Whiteboard API Routes - v6.8.0
REST and WebSocket endpoints for collaborative whiteboard
"""

from flask import Blueprint, request, jsonify, current_app, send_file
from flask_jwt_extended import jwt_required, get_jwt_identity
from io import BytesIO

from app.models.marketplace_models import db, User, Booking
from app.models.whiteboard_models import Whiteboard, WhiteboardTemplate
from app.services.whiteboard_service import WhiteboardService

whiteboard_bp = Blueprint('whiteboard', __name__, url_prefix='/api/v1/whiteboard')


@whiteboard_bp.route('/create', methods=['POST'])
@jwt_required()
def create_whiteboard():
    """
    Create a new whiteboard
    
    Body:
        {
            "title": "Session Notes",
            "client_id": 123,
            "booking_id": 456,
            "template_type": "blank"
        }
    """
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'coach':
            return jsonify({'error': 'Coach access required'}), 403
        
        data = request.get_json()
        
        whiteboard = WhiteboardService.create_whiteboard(
            coach_id=current_user_id,
            client_id=data.get('client_id'),
            booking_id=data.get('booking_id'),
            title=data.get('title', 'Untitled Board'),
            template_type=data.get('template_type', 'blank')
        )
        
        return jsonify({
            'success': True,
            'data': whiteboard.to_dict()
        }), 201
        
    except Exception as e:
        current_app.logger.error(f"Error creating whiteboard: {str(e)}")
        return jsonify({'error': 'Failed to create whiteboard'}), 500


@whiteboard_bp.route('/<int:whiteboard_id>', methods=['GET'])
@jwt_required()
def get_whiteboard(whiteboard_id):
    """Get whiteboard by ID"""
    try:
        current_user_id = get_jwt_identity()
        
        whiteboard = Whiteboard.query.get(whiteboard_id)
        if not whiteboard:
            return jsonify({'error': 'Whiteboard not found'}), 404
        
        # Verify access
        if whiteboard.coach_id != current_user_id and whiteboard.client_id != current_user_id:
            return jsonify({'error': 'Access denied'}), 403
        
        # Update view count
        whiteboard.view_count += 1
        db.session.commit()
        
        return jsonify({
            'success': True,
            'data': whiteboard.to_dict()
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting whiteboard: {str(e)}")
        return jsonify({'error': 'Failed to get whiteboard'}), 500


@whiteboard_bp.route('/<int:whiteboard_id>', methods=['PUT'])
@jwt_required()
def update_whiteboard(whiteboard_id):
    """
    Update whiteboard metadata
    
    Body:
        {
            "title": "New Title",
            "description": "Description",
            "is_locked": false
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        whiteboard = Whiteboard.query.get(whiteboard_id)
        if not whiteboard:
            return jsonify({'error': 'Whiteboard not found'}), 404
        
        # Only coach can update metadata
        if whiteboard.coach_id != current_user_id:
            return jsonify({'error': 'Only coach can update whiteboard'}), 403
        
        # Update fields
        if 'title' in data:
            whiteboard.title = data['title']
        if 'description' in data:
            whiteboard.description = data['description']
        if 'is_locked' in data:
            whiteboard.is_locked = data['is_locked']
        if 'background_color' in data:
            whiteboard.background_color = data['background_color']
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'data': whiteboard.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error updating whiteboard: {str(e)}")
        return jsonify({'error': 'Failed to update whiteboard'}), 500


@whiteboard_bp.route('/<int:whiteboard_id>/stroke', methods=['POST'])
@jwt_required()
def add_stroke(whiteboard_id):
    """
    Add a drawing stroke
    
    Body:
        {
            "stroke_type": "pen",
            "stroke_data": {
                "points": [[x1,y1], [x2,y2], ...],
                "color": "#000000",
                "line_width": 2
            }
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        stroke = WhiteboardService.add_stroke(
            whiteboard_id=whiteboard_id,
            user_id=current_user_id,
            stroke_type=data.get('stroke_type'),
            stroke_data=data.get('stroke_data', {})
        )
        
        return jsonify({
            'success': True,
            'data': stroke.to_dict()
        }), 201
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error adding stroke: {str(e)}")
        return jsonify({'error': 'Failed to add stroke'}), 500


@whiteboard_bp.route('/<int:whiteboard_id>/clear', methods=['POST'])
@jwt_required()
def clear_whiteboard(whiteboard_id):
    """Clear all content from whiteboard"""
    try:
        current_user_id = get_jwt_identity()
        
        whiteboard = Whiteboard.query.get(whiteboard_id)
        if not whiteboard or whiteboard.coach_id != current_user_id:
            return jsonify({'error': 'Access denied'}), 403
        
        WhiteboardService.clear_whiteboard(whiteboard_id)
        
        return jsonify({
            'success': True,
            'message': 'Whiteboard cleared'
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error clearing whiteboard: {str(e)}")
        return jsonify({'error': 'Failed to clear whiteboard'}), 500


@whiteboard_bp.route('/<int:whiteboard_id>/export', methods=['GET'])
@jwt_required()
def export_whiteboard(whiteboard_id):
    """Export whiteboard as image"""
    try:
        current_user_id = get_jwt_identity()
        
        whiteboard = Whiteboard.query.get(whiteboard_id)
        if not whiteboard:
            return jsonify({'error': 'Whiteboard not found'}), 404
        
        # Verify access
        if whiteboard.coach_id != current_user_id and whiteboard.client_id != current_user_id:
            return jsonify({'error': 'Access denied'}), 403
        
        format = request.args.get('format', 'png')
        
        image_bytes = WhiteboardService.export_to_image(whiteboard_id, format)
        
        return send_file(
            BytesIO(image_bytes),
            mimetype=f'image/{format}',
            as_attachment=True,
            download_name=f'whiteboard_{whiteboard_id}.{format}'
        )
        
    except Exception as e:
        current_app.logger.error(f"Error exporting whiteboard: {str(e)}")
        return jsonify({'error': 'Failed to export whiteboard'}), 500


@whiteboard_bp.route('/<int:whiteboard_id>/duplicate', methods=['POST'])
@jwt_required()
def duplicate_whiteboard(whiteboard_id):
    """Create a copy of whiteboard"""
    try:
        current_user_id = get_jwt_identity()
        
        duplicate = WhiteboardService.duplicate_whiteboard(whiteboard_id, current_user_id)
        
        return jsonify({
            'success': True,
            'data': duplicate.to_dict()
        }), 201
        
    except Exception as e:
        current_app.logger.error(f"Error duplicating whiteboard: {str(e)}")
        return jsonify({'error': 'Failed to duplicate whiteboard'}), 500


@whiteboard_bp.route('/list', methods=['GET'])
@jwt_required()
def list_whiteboards():
    """List user's whiteboards"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if user.role == 'coach':
            whiteboards = Whiteboard.query.filter_by(coach_id=current_user_id).all()
        else:
            whiteboards = Whiteboard.query.filter_by(client_id=current_user_id).all()
        
        return jsonify({
            'success': True,
            'data': [wb.to_dict(include_canvas=False) for wb in whiteboards]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error listing whiteboards: {str(e)}")
        return jsonify({'error': 'Failed to list whiteboards'}), 500


# Template endpoints

@whiteboard_bp.route('/templates', methods=['GET'])
def list_templates():
    """List public whiteboard templates"""
    try:
        category = request.args.get('category')
        
        query = WhiteboardTemplate.query.filter_by(is_public=True)
        
        if category:
            query = query.filter_by(category=category)
        
        templates = query.order_by(WhiteboardTemplate.use_count.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [t.to_dict() for t in templates]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error listing templates: {str(e)}")
        return jsonify({'error': 'Failed to list templates'}), 500


@whiteboard_bp.route('/templates/create', methods=['POST'])
@jwt_required()
def create_template():
    """
    Create a reusable template
    
    Body:
        {
            "name": "Goal Setting Template",
            "description": "Template for setting SMART goals",
            "category": "business",
            "whiteboard_id": 123,
            "is_public": false
        }
    """
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'coach':
            return jsonify({'error': 'Coach access required'}), 403
        
        data = request.get_json()
        
        template = WhiteboardService.create_template(
            creator_id=current_user_id,
            name=data.get('name'),
            whiteboard_id=data.get('whiteboard_id'),
            template_data=data.get('template_data'),
            is_public=data.get('is_public', False)
        )
        
        if 'description' in data:
            template.description = data['description']
        if 'category' in data:
            template.category = data['category']
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'data': template.to_dict()
        }), 201
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error creating template: {str(e)}")
        return jsonify({'error': 'Failed to create template'}), 500
