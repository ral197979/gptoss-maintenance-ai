"""
A/B Testing API Routes - v6.10.0
Endpoints for creating and managing A/B tests and experiments
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity

from app.models.marketplace_models import db, User
from app.models.ab_testing_models import ABTest, ABTestResult
from app.services.advanced_analytics_service import ABTestingService

ab_testing_bp = Blueprint('ab_testing', __name__, url_prefix='/api/v1/ab-testing')


@ab_testing_bp.route('/tests/create', methods=['POST'])
@jwt_required()
def create_test():
    """Create new A/B test"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if user.role != 'coach':
            return jsonify({'error': 'Coach access required'}), 403
        
        data = request.get_json()
        
        test = ABTestingService.create_test(
            coach_id=current_user_id,
            name=data.get('name'),
            test_type=data.get('test_type'),
            control_variant=data.get('control_variant'),
            test_variants=data.get('test_variants'),
            primary_metric=data.get('primary_metric'),
            min_sample_size=data.get('min_sample_size', 100)
        )
        
        return jsonify({'success': True, 'data': test.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error creating test: {str(e)}")
        return jsonify({'error': 'Failed to create test'}), 500


@ab_testing_bp.route('/tests/<int:test_id>/start', methods=['POST'])
@jwt_required()
def start_test(test_id):
    """Start running A/B test"""
    try:
        current_user_id = get_jwt_identity()
        
        test = ABTest.query.get(test_id)
        if not test or test.coach_id != current_user_id:
            return jsonify({'error': 'Test not found'}), 404
        
        from datetime import datetime
        test.status = 'running'
        test.start_date = datetime.utcnow()
        db.session.commit()
        
        return jsonify({'success': True}), 200
    except Exception as e:
        current_app.logger.error(f"Error starting test: {str(e)}")
        return jsonify({'error': 'Failed to start test'}), 500


@ab_testing_bp.route('/tests/<int:test_id>/stop', methods=['POST'])
@jwt_required()
def stop_test(test_id):
    """Stop running A/B test"""
    try:
        current_user_id = get_jwt_identity()
        
        test = ABTest.query.get(test_id)
        if not test or test.coach_id != current_user_id:
            return jsonify({'error': 'Test not found'}), 404
        
        from datetime import datetime
        test.status = 'completed'
        test.end_date = datetime.utcnow()
        
        # Calculate final results
        ABTestingService.calculate_results(test_id)
        
        db.session.commit()
        
        return jsonify({'success': True}), 200
    except Exception as e:
        current_app.logger.error(f"Error stopping test: {str(e)}")
        return jsonify({'error': 'Failed to stop test'}), 500


@ab_testing_bp.route('/tests/<int:test_id>/assign', methods=['POST'])
@jwt_required()
def assign_variant(test_id):
    """Assign user to test variant"""
    try:
        current_user_id = get_jwt_identity()
        
        assignment = ABTestingService.assign_variant(
            test_id=test_id,
            user_id=current_user_id
        )
        
        if not assignment:
            return jsonify({'error': 'Test not available'}), 404
        
        return jsonify({'success': True, 'data': assignment}), 200
    except Exception as e:
        current_app.logger.error(f"Error assigning variant: {str(e)}")
        return jsonify({'error': 'Failed to assign variant'}), 500


@ab_testing_bp.route('/tests/<int:test_id>/convert', methods=['POST'])
@jwt_required()
def track_conversion(test_id):
    """Track conversion for A/B test"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json() or {}
        
        from app.models.ab_testing_models import ABTestVariantExposure
        from datetime import datetime
        
        # Find user's exposure
        exposure = ABTestVariantExposure.query.filter_by(
            test_id=test_id,
            user_id=current_user_id
        ).first()
        
        if not exposure:
            return jsonify({'error': 'No exposure found'}), 404
        
        # Mark as converted
        exposure.converted = True
        exposure.conversion_value = data.get('value', 0)
        exposure.conversion_at = datetime.utcnow()
        
        db.session.commit()
        
        # Recalculate results
        ABTestingService.calculate_results(test_id)
        
        return jsonify({'success': True}), 200
    except Exception as e:
        current_app.logger.error(f"Error tracking conversion: {str(e)}")
        return jsonify({'error': 'Failed to track conversion'}), 500


@ab_testing_bp.route('/tests/<int:test_id>/results', methods=['GET'])
@jwt_required()
def get_test_results(test_id):
    """Get A/B test results"""
    try:
        current_user_id = get_jwt_identity()
        
        test = ABTest.query.get(test_id)
        if not test or test.coach_id != current_user_id:
            return jsonify({'error': 'Test not found'}), 404
        
        results = ABTestResult.query.filter_by(test_id=test_id).all()
        
        return jsonify({
            'success': True,
            'data': {
                'test': test.to_dict(),
                'results': [r.to_dict() for r in results]
            }
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting results: {str(e)}")
        return jsonify({'error': 'Failed to get results'}), 500


@ab_testing_bp.route('/tests/my-tests', methods=['GET'])
@jwt_required()
def get_my_tests():
    """Get user's A/B tests"""
    try:
        current_user_id = get_jwt_identity()
        
        tests = ABTest.query.filter_by(
            coach_id=current_user_id
        ).order_by(ABTest.created_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [t.to_dict() for t in tests]
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting tests: {str(e)}")
        return jsonify({'error': 'Failed to get tests'}), 500
