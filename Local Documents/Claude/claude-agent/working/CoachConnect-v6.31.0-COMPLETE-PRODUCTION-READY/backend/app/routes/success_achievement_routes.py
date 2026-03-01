"""
Success & Achievement API Routes - v6.9.0
Endpoints for success stories, certificates, and achievement badges
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import date, datetime

from app.models.marketplace_models import db, User
from app.models.success_achievement_models import SuccessStory, Certificate, AchievementBadge
from app.services.success_achievement_service import SuccessStoryService, CertificateService, AchievementService

success_bp = Blueprint('success', __name__, url_prefix='/api/v1/success')


# Success Story Endpoints

@success_bp.route('/stories/create', methods=['POST'])
@jwt_required()
def create_success_story():
    """Create success story"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        data = request.get_json()
        
        start_date = None
        if data.get('start_date'):
            start_date = date.fromisoformat(data['start_date'])
        
        story = SuccessStoryService.create_success_story(
            client_id=data.get('client_id', current_user_id),
            coach_id=current_user_id if user.role == 'coach' else data.get('coach_id'),
            title=data.get('title'),
            story_text=data.get('story_text'),
            duration_days=data.get('duration_days'),
            start_date=start_date,
            metrics_before=data.get('metrics_before', {}),
            metrics_after=data.get('metrics_after', {}),
            testimonial_text=data.get('testimonial_text'),
            show_full_name=data.get('show_full_name', False)
        )
        
        return jsonify({'success': True, 'data': story.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error creating story: {str(e)}")
        return jsonify({'error': 'Failed to create story'}), 500


@success_bp.route('/stories/<int:story_id>/publish', methods=['POST'])
@jwt_required()
def publish_story(story_id):
    """Publish success story"""
    try:
        data = request.get_json() or {}
        
        success = SuccessStoryService.publish_story(
            story_id=story_id,
            share_to_profile=data.get('share_to_profile', True),
            share_to_marketplace=data.get('share_to_marketplace', False)
        )
        
        if success:
            return jsonify({'success': True}), 200
        return jsonify({'error': 'Failed to publish'}), 400
    except Exception as e:
        current_app.logger.error(f"Error publishing story: {str(e)}")
        return jsonify({'error': 'Failed to publish story'}), 500


@success_bp.route('/stories/my-stories', methods=['GET'])
@jwt_required()
def get_my_stories():
    """Get user's success stories"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if user.role == 'coach':
            stories = SuccessStory.query.filter_by(
                coach_id=current_user_id
            ).order_by(SuccessStory.created_at.desc()).all()
        else:
            stories = SuccessStory.query.filter_by(
                client_id=current_user_id
            ).order_by(SuccessStory.created_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [s.to_dict() for s in stories]
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting stories: {str(e)}")
        return jsonify({'error': 'Failed to get stories'}), 500


# Certificate Endpoints

@success_bp.route('/certificates/create', methods=['POST'])
@jwt_required()
def create_certificate():
    """Create certificate"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if user.role != 'coach':
            return jsonify({'error': 'Coach access required'}), 403
        
        data = request.get_json()
        
        completion_date = None
        if data.get('completion_date'):
            completion_date = date.fromisoformat(data['completion_date'])
        
        certificate = CertificateService.create_certificate(
            client_id=data.get('client_id'),
            coach_id=current_user_id,
            title=data.get('title'),
            program_name=data.get('program_name'),
            program_duration=data.get('program_duration'),
            completion_date=completion_date,
            certificate_type=data.get('certificate_type', 'completion'),
            template_id=data.get('template_id', 'default'),
            color_scheme=data.get('color_scheme', 'blue')
        )
        
        return jsonify({'success': True, 'data': certificate.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error creating certificate: {str(e)}")
        return jsonify({'error': 'Failed to create certificate'}), 500


@success_bp.route('/certificates/<int:certificate_id>/issue', methods=['POST'])
@jwt_required()
def issue_certificate(certificate_id):
    """Issue certificate (generate PDF)"""
    try:
        success = CertificateService.issue_certificate(certificate_id)
        
        if success:
            return jsonify({'success': True}), 200
        return jsonify({'error': 'Failed to issue'}), 400
    except Exception as e:
        current_app.logger.error(f"Error issuing certificate: {str(e)}")
        return jsonify({'error': 'Failed to issue certificate'}), 500


@success_bp.route('/certificates/my-certificates', methods=['GET'])
@jwt_required()
def get_my_certificates():
    """Get user's certificates"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if user.role == 'coach':
            certificates = Certificate.query.filter_by(
                coach_id=current_user_id
            ).order_by(Certificate.created_at.desc()).all()
        else:
            certificates = Certificate.query.filter_by(
                client_id=current_user_id
            ).order_by(Certificate.created_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [c.to_dict() for c in certificates]
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting certificates: {str(e)}")
        return jsonify({'error': 'Failed to get certificates'}), 500


# Achievement Badge Endpoints

@success_bp.route('/badges/my-badges', methods=['GET'])
@jwt_required()
def get_my_badges():
    """Get user's earned badges"""
    try:
        current_user_id = get_jwt_identity()
        
        badge_data = AchievementService.get_client_badges(current_user_id)
        
        return jsonify({
            'success': True,
            'data': badge_data
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting badges: {str(e)}")
        return jsonify({'error': 'Failed to get badges'}), 500


@success_bp.route('/badges/available', methods=['GET'])
@jwt_required()
def get_available_badges():
    """Get all available badges"""
    try:
        badges = AchievementBadge.query.filter_by(
            is_active=True
        ).order_by(AchievementBadge.category, AchievementBadge.criteria_value).all()
        
        return jsonify({
            'success': True,
            'data': [b.to_dict() for b in badges]
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting badges: {str(e)}")
        return jsonify({'error': 'Failed to get badges'}), 500


@success_bp.route('/badges/check-achievements', methods=['POST'])
@jwt_required()
def check_achievements():
    """Manually trigger achievement check (for testing)"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        AchievementService.check_and_award_badges(
            client_id=current_user_id,
            trigger_type=data.get('trigger_type'),
            trigger_value=data.get('trigger_value')
        )
        
        return jsonify({'success': True}), 200
    except Exception as e:
        current_app.logger.error(f"Error checking achievements: {str(e)}")
        return jsonify({'error': 'Failed to check achievements'}), 500
