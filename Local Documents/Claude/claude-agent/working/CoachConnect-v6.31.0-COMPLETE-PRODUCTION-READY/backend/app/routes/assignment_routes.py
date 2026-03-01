"""
Assignment API Routes - v6.8.0
Homework tracking and submission endpoints
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import datetime

from app.models.marketplace_models import db, User
from app.models.assignment_models import Assignment, AssignmentSubmission
from app.services.assignment_service import AssignmentService

assignments_bp = Blueprint('assignments', __name__, url_prefix='/api/v1/assignments')


@assignments_bp.route('/create', methods=['POST'])
@jwt_required()
def create_assignment():
    """
    Create a new assignment
    
    Body:
        {
            "client_id": 123,
            "title": "Practice Scales",
            "description": "Practice major scales",
            "instructions": "Play each scale 3 times",
            "due_date": "2026-02-01T00:00:00Z",
            "points_possible": 100,
            "booking_id": 456,
            "assignment_type": "practice",
            "attachment_ids": [789]
        }
    """
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'coach':
            return jsonify({'error': 'Coach access required'}), 403
        
        data = request.get_json()
        
        # Parse due date if provided
        due_date = None
        if data.get('due_date'):
            due_date = datetime.fromisoformat(data['due_date'].replace('Z', '+00:00'))
        
        assignment = AssignmentService.create_assignment(
            coach_id=current_user_id,
            client_id=data.get('client_id'),
            title=data.get('title'),
            description=data.get('description'),
            instructions=data.get('instructions'),
            due_date=due_date,
            points_possible=data.get('points_possible'),
            booking_id=data.get('booking_id'),
            assignment_type=data.get('assignment_type', 'general'),
            attachment_ids=data.get('attachment_ids')
        )
        
        return jsonify({
            'success': True,
            'data': assignment.to_dict()
        }), 201
        
    except Exception as e:
        current_app.logger.error(f"Error creating assignment: {str(e)}")
        return jsonify({'error': 'Failed to create assignment'}), 500


@assignments_bp.route('/<int:assignment_id>', methods=['GET'])
@jwt_required()
def get_assignment(assignment_id):
    """Get assignment details"""
    try:
        current_user_id = get_jwt_identity()
        
        assignment = Assignment.query.get(assignment_id)
        if not assignment:
            return jsonify({'error': 'Assignment not found'}), 404
        
        # Check access
        if assignment.coach_id != current_user_id and assignment.client_id != current_user_id:
            return jsonify({'error': 'Access denied'}), 403
        
        return jsonify({
            'success': True,
            'data': assignment.to_dict()
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting assignment: {str(e)}")
        return jsonify({'error': 'Failed to get assignment'}), 500


@assignments_bp.route('/<int:assignment_id>/submit', methods=['POST'])
@jwt_required()
def submit_assignment(assignment_id):
    """
    Submit an assignment
    
    Body:
        {
            "submission_text": "Completed all scales",
            "submission_files": [123, 456],
            "submission_notes": "Notes for coach"
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        submission = AssignmentService.submit_assignment(
            assignment_id=assignment_id,
            client_id=current_user_id,
            submission_text=data.get('submission_text'),
            submission_files=data.get('submission_files'),
            submission_notes=data.get('submission_notes')
        )
        
        return jsonify({
            'success': True,
            'message': 'Assignment submitted',
            'data': submission.to_dict()
        }), 200
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error submitting assignment: {str(e)}")
        return jsonify({'error': 'Failed to submit assignment'}), 500


@assignments_bp.route('/<int:assignment_id>/grade', methods=['POST'])
@jwt_required()
def grade_assignment(assignment_id):
    """
    Grade a submitted assignment
    
    Body:
        {
            "points_earned": 95,
            "grade": "A",
            "feedback": "Excellent work!",
            "coach_notes": "Private notes"
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        submission = AssignmentService.grade_assignment(
            assignment_id=assignment_id,
            coach_id=current_user_id,
            points_earned=data.get('points_earned'),
            grade=data.get('grade'),
            feedback=data.get('feedback'),
            coach_notes=data.get('coach_notes')
        )
        
        return jsonify({
            'success': True,
            'message': 'Assignment graded',
            'data': submission.to_dict()
        }), 200
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error grading assignment: {str(e)}")
        return jsonify({'error': 'Failed to grade assignment'}), 500


@assignments_bp.route('/my-assignments', methods=['GET'])
@jwt_required()
def get_my_assignments():
    """Get current user's assignments"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        status = request.args.get('status')
        include_completed = request.args.get('include_completed', 'true').lower() == 'true'
        
        if user.role == 'coach':
            # Get assignments created by coach
            client_id = request.args.get('client_id', type=int)
            assignments = AssignmentService.get_coach_assignments(
                coach_id=current_user_id,
                client_id=client_id,
                status=status
            )
        else:
            # Get assignments received by client
            assignments = AssignmentService.get_client_assignments(
                client_id=current_user_id,
                status=status,
                include_completed=include_completed
            )
        
        return jsonify({
            'success': True,
            'data': [a.to_dict() for a in assignments]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting assignments: {str(e)}")
        return jsonify({'error': 'Failed to get assignments'}), 500


@assignments_bp.route('/overdue', methods=['GET'])
@jwt_required()
def get_overdue_assignments():
    """Get overdue assignments for current user"""
    try:
        current_user_id = get_jwt_identity()
        
        assignments = AssignmentService.get_overdue_assignments(current_user_id)
        
        return jsonify({
            'success': True,
            'data': {
                'assignments': [a.to_dict() for a in assignments],
                'count': len(assignments)
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting overdue assignments: {str(e)}")
        return jsonify({'error': 'Failed to get overdue assignments'}), 500


@assignments_bp.route('/stats', methods=['GET'])
@jwt_required()
def get_assignment_stats():
    """
    Get assignment completion statistics
    
    Query Params:
        client_id: Client ID (for coaches)
    """
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if user.role == 'coach':
            client_id = request.args.get('client_id', type=int)
            if not client_id:
                return jsonify({'error': 'client_id required'}), 400
            
            stats = AssignmentService.get_completion_stats(
                client_id=client_id,
                coach_id=current_user_id
            )
        else:
            # Get stats for all coaches
            stats = AssignmentService.get_completion_stats(
                client_id=current_user_id,
                coach_id=None  # All coaches
            )
        
        return jsonify({
            'success': True,
            'data': stats
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting stats: {str(e)}")
        return jsonify({'error': 'Failed to get statistics'}), 500
