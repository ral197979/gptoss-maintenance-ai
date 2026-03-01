"""
Review Routes for CoachConnect v4.7.0
Rating and review system for coaches
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import datetime
from sqlalchemy import func, and_

from app.models.marketplace_models import db, User, Booking, ReviewHelpful
from app.models.coach_models import CoachProfile, Review
from app.email.email_service import EmailService

review_bp = Blueprint('reviews', __name__, url_prefix='/api/v1/reviews')


# ===== CREATE & GET REVIEWS =====

@review_bp.route('/coach/<coach_id>', methods=['GET'])
def get_coach_reviews(coach_id):
    """Get all reviews for a coach"""
    try:
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 10, type=int)
        rating_filter = request.args.get('rating', type=int)
        
        query = Review.query.filter_by(
            coach_id=coach_id,
            is_published=True
        )
        
        if rating_filter:
            query = query.filter_by(rating=rating_filter)
        
        pagination = query.order_by(Review.created_at.desc()).paginate(
            page=page, per_page=per_page, error_out=False
        )
        
        # Calculate stats
        stats = db.session.query(
            func.avg(Review.rating).label('average'),
            func.count(Review.id).label('total'),
            func.sum(case((Review.rating == 5, 1), else_=0)).label('five_star'),
            func.sum(case((Review.rating == 4, 1), else_=0)).label('four_star'),
            func.sum(case((Review.rating == 3, 1), else_=0)).label('three_star'),
            func.sum(case((Review.rating == 2, 1), else_=0)).label('two_star'),
            func.sum(case((Review.rating == 1, 1), else_=0)).label('one_star')
        ).filter_by(
            coach_id=coach_id,
            is_published=True
        ).first()
        
        return jsonify({
            'success': True,
            'data': [review.to_dict() for review in pagination.items],
            'pagination': {
                'page': page,
                'per_page': per_page,
                'total': pagination.total,
                'pages': pagination.pages
            },
            'stats': {
                'average_rating': float(stats.average or 0),
                'total_reviews': stats.total or 0,
                'distribution': {
                    '5': stats.five_star or 0,
                    '4': stats.four_star or 0,
                    '3': stats.three_star or 0,
                    '2': stats.two_star or 0,
                    '1': stats.one_star or 0
                }
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching reviews: {str(e)}")
        return jsonify({'error': 'Failed to fetch reviews'}), 500


@review_bp.route('', methods=['POST'])
@jwt_required()
def create_review():
    """Create a review (must have completed booking)"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        coach_id = data.get('coach_id')
        booking_id = data.get('booking_id')
        rating = data.get('rating')
        comment = data.get('comment', '')
        
        # Validation
        if not coach_id or not booking_id or not rating:
            return jsonify({'error': 'Coach ID, booking ID, and rating required'}), 400
            
        if rating < 1 or rating > 5:
            return jsonify({'error': 'Rating must be between 1 and 5'}), 400
            
        # Verify booking exists and is completed
        booking = Booking.query.filter(
            and_(
                Booking.id == booking_id,
                Booking.user_id == current_user_id,
                Booking.coach_id == coach_id,
                Booking.status == 'completed'
            )
        ).first()
        
        if not booking:
            return jsonify({'error': 'Can only review completed bookings'}), 400
            
        # Check if already reviewed
        existing = Review.query.filter_by(
            booking_id=booking_id,
            reviewer_id=current_user_id
        ).first()
        
        if existing:
            return jsonify({'error': 'You have already reviewed this booking'}), 400
            
        # Create review
        review = Review(
            coach_id=coach_id,
            reviewer_id=current_user_id,
            booking_id=booking_id,
            rating=rating,
            comment=comment,
            is_published=True  # Auto-publish, can be moderated
        )
        
        db.session.add(review)
        
        # Update coach average rating
        coach = CoachProfile.query.get(coach_id)
        if coach:
            avg_rating = db.session.query(
                func.avg(Review.rating)
            ).filter_by(
                coach_id=coach_id,
                is_published=True
            ).scalar()
            
            review_count = Review.query.filter_by(
                coach_id=coach_id,
                is_published=True
            ).count()
            
            coach.average_rating = float(avg_rating or 0)
            coach.review_count = review_count
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'data': review.to_dict(),
            'message': 'Review submitted successfully'
        }), 201
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error creating review: {str(e)}")
        return jsonify({'error': 'Failed to create review'}), 500


@review_bp.route('/<review_id>', methods=['GET'])
def get_review(review_id):
    """Get single review"""
    try:
        review = Review.query.get(review_id)
        if not review:
            return jsonify({'error': 'Review not found'}), 404
            
        return jsonify({
            'success': True,
            'data': review.to_dict()
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching review: {str(e)}")
        return jsonify({'error': 'Failed to fetch review'}), 500


@review_bp.route('/<review_id>', methods=['PUT'])
@jwt_required()
def update_review(review_id):
    """Update own review"""
    try:
        current_user_id = get_jwt_identity()
        
        review = Review.query.get(review_id)
        if not review:
            return jsonify({'error': 'Review not found'}), 404
            
        if review.reviewer_id != current_user_id:
            return jsonify({'error': 'Can only edit your own reviews'}), 403
            
        data = request.get_json()
        
        if 'rating' in data:
            rating = data['rating']
            if rating < 1 or rating > 5:
                return jsonify({'error': 'Rating must be between 1 and 5'}), 400
            review.rating = rating
            
        if 'comment' in data:
            review.comment = data['comment']
            
        review.updated_at = datetime.utcnow()
        review.is_edited = True
        
        # Recalculate coach average
        coach = CoachProfile.query.get(review.coach_id)
        if coach:
            avg_rating = db.session.query(
                func.avg(Review.rating)
            ).filter_by(
                coach_id=review.coach_id,
                is_published=True
            ).scalar()
            coach.average_rating = float(avg_rating or 0)
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'data': review.to_dict(),
            'message': 'Review updated successfully'
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error updating review: {str(e)}")
        return jsonify({'error': 'Failed to update review'}), 500


@review_bp.route('/<review_id>', methods=['DELETE'])
@jwt_required()
def delete_review(review_id):
    """Delete own review"""
    try:
        current_user_id = get_jwt_identity()
        
        review = Review.query.get(review_id)
        if not review:
            return jsonify({'error': 'Review not found'}), 404
            
        if review.reviewer_id != current_user_id:
            return jsonify({'error': 'Can only delete your own reviews'}), 403
            
        coach_id = review.coach_id
        
        db.session.delete(review)
        
        # Recalculate coach average
        coach = CoachProfile.query.get(coach_id)
        if coach:
            avg_rating = db.session.query(
                func.avg(Review.rating)
            ).filter_by(
                coach_id=coach_id,
                is_published=True
            ).scalar()
            
            review_count = Review.query.filter_by(
                coach_id=coach_id,
                is_published=True
            ).count()
            
            coach.average_rating = float(avg_rating or 0)
            coach.review_count = review_count
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Review deleted successfully'
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error deleting review: {str(e)}")
        return jsonify({'error': 'Failed to delete review'}), 500


# ===== COACH RESPONSES =====

@review_bp.route('/<review_id>/response', methods=['POST'])
@jwt_required()
def respond_to_review(review_id):
    """Coach responds to a review"""
    try:
        current_user_id = get_jwt_identity()
        
        review = Review.query.get(review_id)
        if not review:
            return jsonify({'error': 'Review not found'}), 404
            
        # Verify coach owns this review
        if review.coach_id != current_user_id:
            return jsonify({'error': 'Can only respond to your own reviews'}), 403
            
        data = request.get_json()
        response_text = data.get('response')
        
        if not response_text:
            return jsonify({'error': 'Response text required'}), 400
            
        review.coach_response = response_text
        review.response_at = datetime.utcnow()
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Response added successfully',
            'data': review.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error responding to review: {str(e)}")
        return jsonify({'error': 'Failed to respond to review'}), 500


# ===== HELPFUL/REPORT =====

@review_bp.route('/<review_id>/helpful', methods=['POST'])
@jwt_required()
def mark_helpful(review_id):
    """Mark review as helpful"""
    try:
        current_user_id = get_jwt_identity()
        
        review = Review.query.get(review_id)
        if not review:
            return jsonify({'error': 'Review not found'}), 404
        
        # Check if user already marked this review as helpful
        existing_vote = ReviewHelpful.query.filter_by(
            review_id=review_id,
            user_id=current_user_id
        ).first()
        
        if existing_vote:
            return jsonify({
                'error': 'You have already marked this review as helpful'
            }), 400
        
        # Create new helpful vote
        helpful_vote = ReviewHelpful(
            review_id=review_id,
            user_id=current_user_id
        )
        db.session.add(helpful_vote)
        
        # Increment helpful count
        review.helpful_count = (review.helpful_count or 0) + 1
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Marked as helpful'
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error marking review as helpful: {str(e)}")
        return jsonify({'error': 'Failed to mark review as helpful'}), 500


@review_bp.route('/<review_id>/report', methods=['POST'])
@jwt_required()
def report_review(review_id):
    """Report inappropriate review"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        review = Review.query.get(review_id)
        if not review:
            return jsonify({'error': 'Review not found'}), 404
            
        reason = data.get('reason', 'Not specified')
        
        review.is_reported = True
        review.report_reason = reason
        review.reported_by = current_user_id
        review.reported_at = datetime.utcnow()
        
        db.session.commit()
        
        # Notify admin about reported review
        try:
            reporter = User.query.get(current_user_id)
            notification_message = f"""
                <h2>Review Reported</h2>
                <p><strong>Review ID:</strong> {review.id}</p>
                <p><strong>Reported by:</strong> {reporter.email if reporter else 'Unknown'} (User ID: {current_user_id})</p>
                <p><strong>Reason:</strong> {reason}</p>
                <p><strong>Review Text:</strong> {review.review_text[:200] if review.review_text else 'N/A'}</p>
                <p><strong>Rating:</strong> {review.rating} stars</p>
                <p>Please review this report and take appropriate action.</p>
            """
            EmailService.send_admin_notification(
                subject=f"Review #{review.id} Reported",
                message=notification_message
            )
        except Exception as e:
            current_app.logger.error(f"Failed to send admin notification: {str(e)}")
        
        return jsonify({
            'success': True,
            'message': 'Review reported for moderation'
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error reporting review: {str(e)}")
        return jsonify({'error': 'Failed to report review'}), 500


# ===== MY REVIEWS =====

@review_bp.route('/my-reviews', methods=['GET'])
@jwt_required()
def get_my_reviews():
    """Get reviews written by current user"""
    try:
        current_user_id = get_jwt_identity()
        
        reviews = Review.query.filter_by(
            reviewer_id=current_user_id
        ).order_by(Review.created_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [review.to_dict() for review in reviews]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching my reviews: {str(e)}")
        return jsonify({'error': 'Failed to fetch reviews'}), 500
