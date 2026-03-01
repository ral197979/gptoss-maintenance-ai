"""
Goal Tracking API Routes - v6.9.0
Endpoints for goal boards, milestones, and progress updates
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import datetime

from app.models.marketplace_models import db, User
from app.models.goal_tracking_models import GoalBoard, GoalMilestone, GoalTemplate
from app.services.goal_tracking_service import GoalTrackingService

goal_tracking_bp = Blueprint('goal_tracking', __name__, url_prefix='/api/v1/goal-tracking')


# Goal Board Endpoints

@goal_tracking_bp.route('/boards/create', methods=['POST'])
@jwt_required()
def create_goal_board():
    """Create visual goal board"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        data = request.get_json()
        
        board = GoalTrackingService.create_goal_board(
            client_id=data.get('client_id', current_user_id),
            coach_id=current_user_id if user.role == 'coach' else None,
            title=data.get('title'),
            description=data.get('description'),
            theme=data.get('theme', 'default'),
            layout=data.get('layout', 'grid'),
            background_color=data.get('background_color', '#FFFFFF')
        )
        
        return jsonify({'success': True, 'data': board.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error creating board: {str(e)}")
        return jsonify({'error': 'Failed to create board'}), 500


@goal_tracking_bp.route('/boards/<int:board_id>', methods=['GET'])
@jwt_required()
def get_goal_board(board_id):
    """Get goal board with statistics"""
    try:
        board = GoalBoard.query.get(board_id)
        if not board:
            return jsonify({'error': 'Board not found'}), 404
        
        stats = GoalTrackingService.get_board_statistics(board_id)
        
        return jsonify({
            'success': True,
            'data': {
                'board': board.to_dict(),
                'statistics': stats
            }
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting board: {str(e)}")
        return jsonify({'error': 'Failed to get board'}), 500


@goal_tracking_bp.route('/boards/my-boards', methods=['GET'])
@jwt_required()
def get_my_boards():
    """Get user's goal boards"""
    try:
        current_user_id = get_jwt_identity()
        
        boards = GoalBoard.query.filter_by(
            client_id=current_user_id
        ).order_by(GoalBoard.created_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [b.to_dict() for b in boards]
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting boards: {str(e)}")
        return jsonify({'error': 'Failed to get boards'}), 500


@goal_tracking_bp.route('/boards/<int:board_id>/add-goal', methods=['POST'])
@jwt_required()
def add_goal_to_board(board_id):
    """Add goal to board"""
    try:
        data = request.get_json()
        
        success = GoalTrackingService.add_goal_to_board(
            board_id=board_id,
            goal_id=data.get('goal_id'),
            section_id=data.get('section_id')
        )
        
        if success:
            return jsonify({'success': True}), 200
        return jsonify({'error': 'Failed to add goal'}), 400
    except Exception as e:
        current_app.logger.error(f"Error adding goal: {str(e)}")
        return jsonify({'error': 'Failed to add goal'}), 500


# Milestone Endpoints

@goal_tracking_bp.route('/milestones/create', methods=['POST'])
@jwt_required()
def create_milestone():
    """Create goal milestone"""
    try:
        data = request.get_json()
        
        target_date = None
        if data.get('target_date'):
            target_date = datetime.fromisoformat(data['target_date'].replace('Z', '+00:00'))
        
        milestone = GoalTrackingService.create_milestone(
            goal_id=data.get('goal_id'),
            title=data.get('title'),
            target_value=data.get('target_value'),
            target_date=target_date,
            celebration_message=data.get('celebration_message'),
            celebration_icon=data.get('celebration_icon', '🎉'),
            order=data.get('order', 0)
        )
        
        return jsonify({'success': True, 'data': milestone.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error creating milestone: {str(e)}")
        return jsonify({'error': 'Failed to create milestone'}), 500


# Goal Update Endpoints

@goal_tracking_bp.route('/updates/add', methods=['POST'])
@jwt_required()
def add_goal_update():
    """Add progress update"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        update = GoalTrackingService.add_goal_update(
            goal_id=data.get('goal_id'),
            user_id=current_user_id,
            current_value=data.get('current_value'),
            note=data.get('note'),
            mood=data.get('mood'),
            photo_url=data.get('photo_url')
        )
        
        return jsonify({'success': True, 'data': update.to_dict()}), 201
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error adding update: {str(e)}")
        return jsonify({'error': 'Failed to add update'}), 500


@goal_tracking_bp.route('/progress/<int:goal_id>', methods=['GET'])
@jwt_required()
def get_goal_progress(goal_id):
    """Get goal progress timeline"""
    try:
        timeline = GoalTrackingService.get_goal_progress_timeline(goal_id)
        
        return jsonify({
            'success': True,
            'data': {
                'timeline': timeline,
                'count': len(timeline)
            }
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting progress: {str(e)}")
        return jsonify({'error': 'Failed to get progress'}), 500


# Template Endpoints

@goal_tracking_bp.route('/templates/create-from-template', methods=['POST'])
@jwt_required()
def create_from_template():
    """Create goal from template"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        data = request.get_json()
        
        goal = GoalTrackingService.create_from_template(
            template_id=data.get('template_id'),
            client_id=data.get('client_id', current_user_id),
            coach_id=current_user_id if user.role == 'coach' else None,
            title=data.get('title'),
            target_date_offset_days=data.get('target_date_offset_days')
        )
        
        return jsonify({'success': True, 'data': goal.to_dict()}), 201
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error creating from template: {str(e)}")
        return jsonify({'error': 'Failed to create from template'}), 500


@goal_tracking_bp.route('/templates/list', methods=['GET'])
@jwt_required()
def list_goal_templates():
    """List goal templates"""
    try:
        templates = GoalTemplate.query.filter_by(
            is_public=True
        ).order_by(GoalTemplate.use_count.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [t.to_dict() for t in templates]
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error listing templates: {str(e)}")
        return jsonify({'error': 'Failed to list templates'}), 500
