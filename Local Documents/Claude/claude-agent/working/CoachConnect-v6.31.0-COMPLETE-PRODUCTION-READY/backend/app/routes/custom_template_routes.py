"""
Custom Template API Routes - v6.8.0 Phase 2
Endpoints for session templates, exercise libraries, and collections
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity

from app.models.marketplace_models import db, User
from app.models.custom_template_models import SessionTemplate, ExerciseLibrary, TemplateCollection
from app.services.custom_template_service import CustomTemplateService

templates_bp = Blueprint('templates', __name__, url_prefix='/api/v1/templates')


# Session Template Endpoints

@templates_bp.route('/sessions/create', methods=['POST'])
@jwt_required()
def create_session_template():
    """
    Create session template
    
    Body:
        {
            "title": "Beginner Yoga Session",
            "description": "60-min beginner yoga",
            "category": "fitness",
            "duration_minutes": 60,
            "sections": [
                {
                    "title": "Warm-up",
                    "duration_minutes": 10,
                    "activities": ["Breathing", "Stretching"],
                    "notes": "Focus on breath"
                }
            ],
            "difficulty_level": "beginner",
            "required_materials": ["Yoga mat", "Blocks"],
            "learning_objectives": ["Learn basic poses"],
            "tags": ["yoga", "flexibility"],
            "is_public": false
        }
    """
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'coach':
            return jsonify({'error': 'Coach access required'}), 403
        
        data = request.get_json()
        
        template = CustomTemplateService.create_session_template(
            creator_id=current_user_id,
            title=data.get('title'),
            sections=data.get('sections', []),
            category=data.get('category'),
            description=data.get('description'),
            duration_minutes=data.get('duration_minutes', 60),
            difficulty_level=data.get('difficulty_level'),
            is_public=data.get('is_public', False),
            required_materials=data.get('required_materials', []),
            learning_objectives=data.get('learning_objectives', []),
            tags=data.get('tags', [])
        )
        
        return jsonify({
            'success': True,
            'data': template.to_dict()
        }), 201
        
    except Exception as e:
        current_app.logger.error(f"Error creating template: {str(e)}")
        return jsonify({'error': 'Failed to create template'}), 500


@templates_bp.route('/sessions/from-booking/<int:booking_id>', methods=['POST'])
@jwt_required()
def create_from_booking(booking_id):
    """
    Create template from completed session
    
    Body:
        {
            "title": "Session Template",
            "description": "Based on successful session"
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        template = CustomTemplateService.create_from_booking(
            booking_id=booking_id,
            creator_id=current_user_id,
            title=data.get('title'),
            description=data.get('description')
        )
        
        return jsonify({
            'success': True,
            'data': template.to_dict()
        }), 201
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error creating from booking: {str(e)}")
        return jsonify({'error': 'Failed to create template'}), 500


@templates_bp.route('/sessions/search', methods=['GET'])
@jwt_required()
def search_session_templates():
    """Search session templates"""
    try:
        category = request.args.get('category')
        difficulty_level = request.args.get('difficulty_level')
        tags_str = request.args.get('tags')
        is_public = request.args.get('is_public', 'true').lower() == 'true'
        
        tags = [t.strip() for t in tags_str.split(',') if t.strip()] if tags_str else None
        
        templates = CustomTemplateService.search_templates(
            category=category,
            difficulty_level=difficulty_level,
            tags=tags,
            is_public=is_public
        )
        
        return jsonify({
            'success': True,
            'data': [t.to_dict() for t in templates]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error searching templates: {str(e)}")
        return jsonify({'error': 'Failed to search templates'}), 500


@templates_bp.route('/sessions/my-templates', methods=['GET'])
@jwt_required()
def get_my_session_templates():
    """Get user's session templates"""
    try:
        current_user_id = get_jwt_identity()
        
        templates = SessionTemplate.query.filter_by(
            creator_id=current_user_id
        ).order_by(SessionTemplate.created_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [t.to_dict() for t in templates]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting templates: {str(e)}")
        return jsonify({'error': 'Failed to get templates'}), 500


@templates_bp.route('/sessions/<int:template_id>/use', methods=['POST'])
@jwt_required()
def use_session_template(template_id):
    """
    Use a template for a session
    
    Body:
        {
            "booking_id": 123,
            "customizations": {
                "notes": "Modified warm-up duration"
            }
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        usage = CustomTemplateService.use_template(
            template_id=template_id,
            booking_id=data.get('booking_id'),
            coach_id=current_user_id,
            customizations=data.get('customizations')
        )
        
        return jsonify({
            'success': True,
            'message': 'Template applied',
            'data': usage.to_dict()
        }), 201
        
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        current_app.logger.error(f"Error using template: {str(e)}")
        return jsonify({'error': 'Failed to use template'}), 500


@templates_bp.route('/sessions/usage/<int:usage_id>/rate', methods=['POST'])
@jwt_required()
def rate_template_usage(usage_id):
    """
    Rate template after use
    
    Body:
        {
            "rating": 5,
            "feedback": "Great template, easy to follow"
        }
    """
    try:
        data = request.get_json()
        
        CustomTemplateService.rate_template(
            usage_id=usage_id,
            rating=data.get('rating'),
            feedback=data.get('feedback')
        )
        
        return jsonify({
            'success': True,
            'message': 'Template rated'
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error rating template: {str(e)}")
        return jsonify({'error': 'Failed to rate template'}), 500


# Exercise Library Endpoints

@templates_bp.route('/exercises/create', methods=['POST'])
@jwt_required()
def create_exercise():
    """
    Create exercise
    
    Body:
        {
            "title": "Push-ups",
            "description": "Upper body exercise",
            "category": "strength",
            "instructions": "Lower body to ground",
            "steps": ["Step 1", "Step 2"],
            "duration_minutes": 5,
            "intensity_level": "moderate",
            "equipment_needed": ["Mat"],
            "tags": ["chest", "arms"],
            "is_public": false
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        exercise = CustomTemplateService.create_exercise(
            creator_id=current_user_id,
            title=data.get('title'),
            description=data.get('description'),
            instructions=data.get('instructions'),
            category=data.get('category'),
            duration_minutes=data.get('duration_minutes'),
            intensity_level=data.get('intensity_level'),
            equipment_needed=data.get('equipment_needed', []),
            steps=data.get('steps', []),
            tags=data.get('tags', []),
            is_public=data.get('is_public', False)
        )
        
        return jsonify({
            'success': True,
            'data': exercise.to_dict()
        }), 201
        
    except Exception as e:
        current_app.logger.error(f"Error creating exercise: {str(e)}")
        return jsonify({'error': 'Failed to create exercise'}), 500


@templates_bp.route('/exercises/search', methods=['GET'])
@jwt_required()
def search_exercises():
    """Search exercises"""
    try:
        category = request.args.get('category')
        intensity_level = request.args.get('intensity_level')
        tags_str = request.args.get('tags')
        is_public = request.args.get('is_public', 'true').lower() == 'true'
        
        tags = [t.strip() for t in tags_str.split(',') if t.strip()] if tags_str else None
        
        exercises = CustomTemplateService.search_exercises(
            category=category,
            intensity_level=intensity_level,
            tags=tags,
            is_public=is_public
        )
        
        return jsonify({
            'success': True,
            'data': [e.to_dict() for e in exercises]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error searching exercises: {str(e)}")
        return jsonify({'error': 'Failed to search exercises'}), 500


@templates_bp.route('/exercises/my-library', methods=['GET'])
@jwt_required()
def get_my_exercises():
    """Get user's exercise library"""
    try:
        current_user_id = get_jwt_identity()
        
        exercises = ExerciseLibrary.query.filter_by(
            creator_id=current_user_id
        ).order_by(ExerciseLibrary.created_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [e.to_dict() for e in exercises]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting exercises: {str(e)}")
        return jsonify({'error': 'Failed to get exercises'}), 500


@templates_bp.route('/exercises/<int:exercise_id>/favorite', methods=['POST'])
@jwt_required()
def toggle_favorite(exercise_id):
    """Toggle exercise as favorite"""
    try:
        current_user_id = get_jwt_identity()
        
        is_favorite = CustomTemplateService.toggle_favorite(
            exercise_id=exercise_id,
            user_id=current_user_id
        )
        
        return jsonify({
            'success': True,
            'is_favorite': is_favorite
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error toggling favorite: {str(e)}")
        return jsonify({'error': 'Failed to toggle favorite'}), 500


# Collection Endpoints

@templates_bp.route('/collections/create', methods=['POST'])
@jwt_required()
def create_collection():
    """
    Create collection
    
    Body:
        {
            "title": "Beginner Program",
            "description": "4-week beginner collection",
            "category": "fitness",
            "session_template_ids": [1, 2, 3],
            "exercise_ids": [4, 5, 6],
            "file_ids": [7, 8],
            "is_public": false
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        collection = CustomTemplateService.create_collection(
            creator_id=current_user_id,
            title=data.get('title'),
            description=data.get('description'),
            category=data.get('category'),
            session_template_ids=data.get('session_template_ids', []),
            exercise_ids=data.get('exercise_ids', []),
            file_ids=data.get('file_ids', []),
            is_public=data.get('is_public', False)
        )
        
        return jsonify({
            'success': True,
            'data': collection.to_dict()
        }), 201
        
    except Exception as e:
        current_app.logger.error(f"Error creating collection: {str(e)}")
        return jsonify({'error': 'Failed to create collection'}), 500


@templates_bp.route('/collections/my-collections', methods=['GET'])
@jwt_required()
def get_my_collections():
    """Get user's collections"""
    try:
        current_user_id = get_jwt_identity()
        
        collections = TemplateCollection.query.filter_by(
            creator_id=current_user_id
        ).order_by(TemplateCollection.order, TemplateCollection.created_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [c.to_dict() for c in collections]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting collections: {str(e)}")
        return jsonify({'error': 'Failed to get collections'}), 500


@templates_bp.route('/collections/<int:collection_id>', methods=['GET'])
@jwt_required()
def get_collection(collection_id):
    """Get collection details"""
    try:
        collection = TemplateCollection.query.get(collection_id)
        if not collection:
            return jsonify({'error': 'Collection not found'}), 404
        
        return jsonify({
            'success': True,
            'data': collection.to_dict()
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting collection: {str(e)}")
        return jsonify({'error': 'Failed to get collection'}), 500
