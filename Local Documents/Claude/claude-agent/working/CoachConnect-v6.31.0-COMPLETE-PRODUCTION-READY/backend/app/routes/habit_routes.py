"""
Habit Tracking API Routes - v6.9.0
Endpoints for habit management, logging, and streak tracking
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import date, datetime, timedelta

from app.models.marketplace_models import db, User
from app.models.habit_tracker_models import Habit, HabitTemplate
from app.services.habit_service import HabitService

habit_bp = Blueprint('habits', __name__, url_prefix='/api/v1/habits')


@habit_bp.route('/create', methods=['POST'])
@jwt_required()
def create_habit():
    """Create a new habit"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        data = request.get_json()
        
        habit = HabitService.create_habit(
            client_id=data.get('client_id', current_user_id),
            title=data.get('title'),
            coach_id=current_user_id if user.role == 'coach' else None,
            description=data.get('description'),
            category=data.get('category'),
            icon=data.get('icon', '⭐'),
            color=data.get('color', '#3B82F6'),
            frequency_type=data.get('frequency_type', 'daily'),
            tracking_type=data.get('tracking_type', 'boolean'),
            target_value=data.get('target_value'),
            unit=data.get('unit'),
            reminder_enabled=data.get('reminder_enabled', False),
            reminder_time=data.get('reminder_time')
        )
        
        return jsonify({'success': True, 'data': habit.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error creating habit: {str(e)}")
        return jsonify({'error': 'Failed to create habit'}), 500


@habit_bp.route('/log', methods=['POST'])
@jwt_required()
def log_habit():
    """Log habit completion"""
    try:
        data = request.get_json()
        
        # Parse date
        log_date = date.today()
        if data.get('log_date'):
            log_date = date.fromisoformat(data['log_date'])
        
        log = HabitService.log_habit(
            habit_id=data.get('habit_id'),
            log_date=log_date,
            completed=data.get('completed', True),
            value=data.get('value'),
            note=data.get('note'),
            mood=data.get('mood'),
            time_of_day=data.get('time_of_day')
        )
        
        return jsonify({'success': True, 'data': log.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error logging habit: {str(e)}")
        return jsonify({'error': 'Failed to log habit'}), 500


@habit_bp.route('/my-habits', methods=['GET'])
@jwt_required()
def get_my_habits():
    """Get user's habits"""
    try:
        current_user_id = get_jwt_identity()
        
        habits = Habit.query.filter_by(
            client_id=current_user_id,
            is_active=True
        ).order_by(Habit.created_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [h.to_dict() for h in habits]
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting habits: {str(e)}")
        return jsonify({'error': 'Failed to get habits'}), 500


@habit_bp.route('/<int:habit_id>/calendar', methods=['GET'])
@jwt_required()
def get_habit_calendar(habit_id):
    """Get habit completion calendar"""
    try:
        # Default to last 30 days
        end_date = date.today()
        start_date = end_date - timedelta(days=30)
        
        # Allow custom range
        if request.args.get('start_date'):
            start_date = date.fromisoformat(request.args.get('start_date'))
        if request.args.get('end_date'):
            end_date = date.fromisoformat(request.args.get('end_date'))
        
        calendar = HabitService.get_habit_calendar(
            habit_id=habit_id,
            start_date=start_date,
            end_date=end_date
        )
        
        return jsonify({
            'success': True,
            'data': {
                'calendar': calendar,
                'start_date': start_date.isoformat(),
                'end_date': end_date.isoformat()
            }
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting calendar: {str(e)}")
        return jsonify({'error': 'Failed to get calendar'}), 500


@habit_bp.route('/<int:habit_id>/statistics', methods=['GET'])
@jwt_required()
def get_habit_statistics(habit_id):
    """Get habit statistics"""
    try:
        stats = HabitService.get_habit_statistics(habit_id)
        
        if not stats:
            return jsonify({'error': 'Habit not found'}), 404
        
        return jsonify({'success': True, 'data': stats}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting statistics: {str(e)}")
        return jsonify({'error': 'Failed to get statistics'}), 500


@habit_bp.route('/<int:habit_id>/insights', methods=['GET'])
@jwt_required()
def get_habit_insights(habit_id):
    """Get behavioral insights"""
    try:
        insights = HabitService.get_habit_insights(habit_id)
        
        return jsonify({'success': True, 'data': insights}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting insights: {str(e)}")
        return jsonify({'error': 'Failed to get insights'}), 500


@habit_bp.route('/templates/create-from-template', methods=['POST'])
@jwt_required()
def create_from_template():
    """Create habit from template"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        data = request.get_json()
        
        habit = HabitService.create_from_template(
            template_id=data.get('template_id'),
            client_id=data.get('client_id', current_user_id),
            coach_id=current_user_id if user.role == 'coach' else None
        )
        
        return jsonify({'success': True, 'data': habit.to_dict()}), 201
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error creating from template: {str(e)}")
        return jsonify({'error': 'Failed to create from template'}), 500


@habit_bp.route('/templates/list', methods=['GET'])
@jwt_required()
def list_habit_templates():
    """List habit templates"""
    try:
        category = request.args.get('category')
        
        query = HabitTemplate.query.filter_by(is_public=True)
        if category:
            query = query.filter_by(category=category)
        
        templates = query.order_by(HabitTemplate.use_count.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [t.to_dict() for t in templates]
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error listing templates: {str(e)}")
        return jsonify({'error': 'Failed to list templates'}), 500


@habit_bp.route('/<int:habit_id>', methods=['PUT'])
@jwt_required()
def update_habit(habit_id):
    """Update habit settings"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        habit = Habit.query.get(habit_id)
        if not habit or habit.client_id != current_user_id:
            return jsonify({'error': 'Habit not found'}), 404
        
        # Update fields
        if 'title' in data:
            habit.title = data['title']
        if 'description' in data:
            habit.description = data['description']
        if 'icon' in data:
            habit.icon = data['icon']
        if 'color' in data:
            habit.color = data['color']
        if 'reminder_enabled' in data:
            habit.reminder_enabled = data['reminder_enabled']
        if 'reminder_time' in data:
            habit.reminder_time = data['reminder_time']
        
        db.session.commit()
        
        return jsonify({'success': True, 'data': habit.to_dict()}), 200
    except Exception as e:
        current_app.logger.error(f"Error updating habit: {str(e)}")
        return jsonify({'error': 'Failed to update habit'}), 500


@habit_bp.route('/<int:habit_id>', methods=['DELETE'])
@jwt_required()
def delete_habit(habit_id):
    """Archive a habit"""
    try:
        current_user_id = get_jwt_identity()
        
        habit = Habit.query.get(habit_id)
        if not habit or habit.client_id != current_user_id:
            return jsonify({'error': 'Habit not found'}), 404
        
        habit.is_active = False
        habit.end_date = date.today()
        db.session.commit()
        
        return jsonify({'success': True}), 200
    except Exception as e:
        current_app.logger.error(f"Error deleting habit: {str(e)}")
        return jsonify({'error': 'Failed to delete habit'}), 500
