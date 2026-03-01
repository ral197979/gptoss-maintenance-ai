"""
Progress Assessment API Routes - v6.8.0 Phase 2
Endpoints for assessments, goals, and progress tracking
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import datetime

from app.models.marketplace_models import db, User
from app.models.progress_assessment_models import AssessmentForm, Assessment, Goal
from app.services.progress_assessment_service import ProgressAssessmentService

progress_bp = Blueprint('progress', __name__, url_prefix='/api/v1/progress')


# Assessment Form Endpoints

@progress_bp.route('/forms/create', methods=['POST'])
@jwt_required()
def create_assessment_form():
    """
    Create assessment form
    
    Body:
        {
            "title": "Technique Assessment",
            "description": "Evaluate technique progress",
            "category": "skill",
            "questions": [
                {
                    "id": 1,
                    "type": "rating",
                    "question": "Rate form",
                    "max_value": 5,
                    "required": true
                }
            ],
            "scoring_type": "points",
            "total_points": 100
        }
    """
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'coach':
            return jsonify({'error': 'Coach access required'}), 403
        
        data = request.get_json()
        
        form = ProgressAssessmentService.create_assessment_form(
            coach_id=current_user_id,
            title=data.get('title'),
            questions=data.get('questions', []),
            category=data.get('category'),
            description=data.get('description'),
            scoring_type=data.get('scoring_type', 'points'),
            total_points=data.get('total_points')
        )
        
        return jsonify({
            'success': True,
            'data': form.to_dict()
        }), 201
        
    except Exception as e:
        current_app.logger.error(f"Error creating form: {str(e)}")
        return jsonify({'error': 'Failed to create form'}), 500


@progress_bp.route('/forms/list', methods=['GET'])
@jwt_required()
def list_assessment_forms():
    """List coach's assessment forms"""
    try:
        current_user_id = get_jwt_identity()
        
        forms = AssessmentForm.query.filter_by(
            coach_id=current_user_id
        ).order_by(AssessmentForm.created_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [f.to_dict() for f in forms]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error listing forms: {str(e)}")
        return jsonify({'error': 'Failed to list forms'}), 500


@progress_bp.route('/forms/<int:form_id>', methods=['GET'])
@jwt_required()
def get_assessment_form(form_id):
    """Get assessment form details"""
    try:
        form = AssessmentForm.query.get(form_id)
        if not form:
            return jsonify({'error': 'Form not found'}), 404
        
        return jsonify({
            'success': True,
            'data': form.to_dict()
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting form: {str(e)}")
        return jsonify({'error': 'Failed to get form'}), 500


# Assessment Endpoints

@progress_bp.route('/assess', methods=['POST'])
@jwt_required()
def conduct_assessment():
    """
    Conduct an assessment
    
    Body:
        {
            "form_id": 123,
            "client_id": 456,
            "booking_id": 789,
            "responses": [
                {"question_id": 1, "answer": 4, "note": "Good progress"},
                {"question_id": 2, "answer": "Excellent form"}
            ],
            "coach_notes": "Overall improvement"
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        assessment = ProgressAssessmentService.conduct_assessment(
            form_id=data.get('form_id'),
            coach_id=current_user_id,
            client_id=data.get('client_id'),
            responses=data.get('responses', []),
            booking_id=data.get('booking_id'),
            coach_notes=data.get('coach_notes')
        )
        
        return jsonify({
            'success': True,
            'data': assessment.to_dict()
        }), 201
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error conducting assessment: {str(e)}")
        return jsonify({'error': 'Failed to conduct assessment'}), 500


@progress_bp.route('/assessments/<int:client_id>', methods=['GET'])
@jwt_required()
def get_client_assessments(client_id):
    """Get client's assessment history"""
    try:
        current_user_id = get_jwt_identity()
        form_id = request.args.get('form_id', type=int)
        
        assessments = Assessment.query.filter_by(
            client_id=client_id,
            coach_id=current_user_id
        )
        
        if form_id:
            assessments = assessments.filter_by(form_id=form_id)
        
        assessments = assessments.order_by(
            Assessment.assessed_at.desc()
        ).all()
        
        return jsonify({
            'success': True,
            'data': [a.to_dict() for a in assessments]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting assessments: {str(e)}")
        return jsonify({'error': 'Failed to get assessments'}), 500


@progress_bp.route('/progress/<int:client_id>', methods=['GET'])
@jwt_required()
def get_progress_chart(client_id):
    """Get progress data for charts"""
    try:
        current_user_id = get_jwt_identity()
        form_id = request.args.get('form_id', type=int)
        limit = request.args.get('limit', 10, type=int)
        
        progress = ProgressAssessmentService.get_client_progress(
            client_id=client_id,
            coach_id=current_user_id,
            form_id=form_id,
            limit=limit
        )
        
        return jsonify({
            'success': True,
            'data': progress
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting progress: {str(e)}")
        return jsonify({'error': 'Failed to get progress'}), 500


# Goal Endpoints

@progress_bp.route('/goals/create', methods=['POST'])
@jwt_required()
def create_goal():
    """
    Create a goal
    
    Body:
        {
            "client_id": 123,
            "title": "Lose 10kg",
            "description": "Weight loss goal",
            "category": "fitness",
            "target_value": 70,
            "starting_value": 80,
            "target_date": "2026-06-01T00:00:00Z",
            "measurement_unit": "kg",
            "milestones": [
                {"title": "5kg lost", "value": 75, "date": "2026-03-01"}
            ]
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        # Parse target date
        target_date = None
        if data.get('target_date'):
            target_date = datetime.fromisoformat(
                data['target_date'].replace('Z', '+00:00')
            )
        
        goal = ProgressAssessmentService.create_goal(
            coach_id=current_user_id,
            client_id=data.get('client_id'),
            title=data.get('title'),
            description=data.get('description'),
            target_value=data.get('target_value'),
            starting_value=data.get('starting_value'),
            target_date=target_date,
            category=data.get('category'),
            measurement_unit=data.get('measurement_unit'),
            milestones=data.get('milestones', [])
        )
        
        return jsonify({
            'success': True,
            'data': goal.to_dict()
        }), 201
        
    except Exception as e:
        current_app.logger.error(f"Error creating goal: {str(e)}")
        return jsonify({'error': 'Failed to create goal'}), 500


@progress_bp.route('/goals/<int:goal_id>/update', methods=['PUT'])
@jwt_required()
def update_goal_progress(goal_id):
    """
    Update goal progress
    
    Body:
        {
            "current_value": 75
        }
    """
    try:
        data = request.get_json()
        
        goal = ProgressAssessmentService.update_goal_progress(
            goal_id=goal_id,
            current_value=data.get('current_value')
        )
        
        return jsonify({
            'success': True,
            'data': goal.to_dict()
        }), 200
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error updating goal: {str(e)}")
        return jsonify({'error': 'Failed to update goal'}), 500


@progress_bp.route('/goals/<int:client_id>', methods=['GET'])
@jwt_required()
def get_client_goals(client_id):
    """Get client's goals"""
    try:
        current_user_id = get_jwt_identity()
        status = request.args.get('status')
        
        query = Goal.query.filter_by(
            client_id=client_id,
            coach_id=current_user_id
        )
        
        if status:
            query = query.filter_by(status=status)
        
        goals = query.order_by(Goal.created_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [g.to_dict() for g in goals]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting goals: {str(e)}")
        return jsonify({'error': 'Failed to get goals'}), 500


# Progress Notes

@progress_bp.route('/notes/add', methods=['POST'])
@jwt_required()
def add_progress_note():
    """
    Add progress note
    
    Body:
        {
            "client_id": 123,
            "note": "Great improvement today",
            "note_type": "improvement",
            "booking_id": 456,
            "goal_id": 789,
            "tags": ["technique", "progress"],
            "visible_to_client": true
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        note = ProgressAssessmentService.add_progress_note(
            coach_id=current_user_id,
            client_id=data.get('client_id'),
            note=data.get('note'),
            note_type=data.get('note_type', 'observation'),
            booking_id=data.get('booking_id'),
            goal_id=data.get('goal_id'),
            tags=data.get('tags', []),
            visible_to_client=data.get('visible_to_client', True)
        )
        
        return jsonify({
            'success': True,
            'data': note.to_dict()
        }), 201
        
    except Exception as e:
        current_app.logger.error(f"Error adding note: {str(e)}")
        return jsonify({'error': 'Failed to add note'}), 500


@progress_bp.route('/summary/<int:client_id>', methods=['GET'])
@jwt_required()
def get_progress_summary(client_id):
    """Get comprehensive progress summary"""
    try:
        current_user_id = get_jwt_identity()
        
        summary = ProgressAssessmentService.get_progress_summary(
            client_id=client_id,
            coach_id=current_user_id
        )
        
        return jsonify({
            'success': True,
            'data': summary
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting summary: {str(e)}")
        return jsonify({'error': 'Failed to get summary'}), 500
