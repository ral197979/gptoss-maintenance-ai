"""
Smart Recommendations API Routes - v6.7.0
ML-powered coach recommendations with explanations
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from app.models.marketplace_models import db
from app.services.ml_recommendation_service import CoachRecommendationEngine

recommendations_bp = Blueprint('recommendations', __name__, url_prefix='/api/v1/recommendations')

# Global recommendation engine instance
recommendation_engine = CoachRecommendationEngine()


@recommendations_bp.route('/coaches', methods=['GET'])
@jwt_required()
def get_coach_recommendations():
    """
    Get personalized coach recommendations
    
    Query Params:
        specialty: Filter by specialty (optional)
        limit: Number of recommendations (default: 10, max: 50)
        explain: Include explanation (default: true)
    """
    try:
        current_user_id = get_jwt_identity()
        
        # Get parameters
        specialty = request.args.get('specialty')
        limit = min(int(request.args.get('limit', 10)), 50)
        include_explanation = request.args.get('explain', 'true').lower() == 'true'
        
        # Get recommendations
        recommendations = recommendation_engine.get_recommendations(
            user_id=current_user_id,
            specialty=specialty,
            limit=limit,
            db_session=db.session
        )
        
        # Format response
        results = []
        for rec in recommendations:
            coach = rec['coach']
            coach_data = {
                'id': coach.id,
                'first_name': coach.first_name,
                'last_name': coach.last_name,
                'email': coach.email,
                'specialties': coach.specialties or [],
                'hourly_rate': float(coach.hourly_rate) if coach.hourly_rate else 0,
                'avatar': coach.avatar,
                'bio': coach.bio,
                'match_score': round(rec['match_score'], 2),
                'metrics': {
                    'avg_rating': rec['profile'].get('avg_rating', 0),
                    'total_bookings': rec['profile'].get('total_bookings', 0),
                    'completion_rate': round(rec['profile'].get('completion_rate', 0) * 100, 1),
                    'response_time': rec['profile'].get('response_time', 0)
                }
            }
            
            if include_explanation:
                coach_data['reasons'] = rec['reasons']
            
            results.append(coach_data)
        
        return jsonify({
            'success': True,
            'data': {
                'recommendations': results,
                'count': len(results),
                'specialty_filter': specialty
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting recommendations: {str(e)}")
        return jsonify({'error': 'Failed to get recommendations'}), 500


@recommendations_bp.route('/match-score/<int:coach_id>', methods=['GET'])
@jwt_required()
def get_match_score(coach_id):
    """Get match score between current user and specific coach"""
    try:
        current_user_id = get_jwt_identity()
        
        # Build profiles
        user_profile = recommendation_engine.build_user_profile(current_user_id, db.session)
        coach_profile = recommendation_engine.build_coach_profile(coach_id, db.session)
        
        if not coach_profile:
            return jsonify({'error': 'Coach not found'}), 404
        
        # Calculate score
        score = recommendation_engine._calculate_match_score(user_profile, coach_profile)
        reasons = recommendation_engine._explain_recommendation(user_profile, coach_profile, score)
        
        return jsonify({
            'success': True,
            'data': {
                'coach_id': coach_id,
                'match_score': round(score, 2),
                'match_level': _get_match_level(score),
                'reasons': reasons,
                'breakdown': {
                    'specialty_match': round(recommendation_engine._specialty_match_score(user_profile, coach_profile), 2),
                    'price_compatibility': round(recommendation_engine._price_match_score(user_profile, coach_profile), 2),
                    'quality_score': round(recommendation_engine._quality_score(coach_profile), 2),
                    'location_proximity': round(recommendation_engine._location_proximity_score(user_profile, coach_profile), 2)
                }
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error calculating match score: {str(e)}")
        return jsonify({'error': 'Failed to calculate match score'}), 500


@recommendations_bp.route('/similar-coaches/<int:coach_id>', methods=['GET'])
@jwt_required()
def get_similar_coaches(coach_id):
    """Find coaches similar to a given coach"""
    try:
        from app.models.marketplace_models import User
        
        limit = min(int(request.args.get('limit', 5)), 20)
        
        # Get target coach profile
        target_profile = recommendation_engine.build_coach_profile(coach_id, db.session)
        if not target_profile:
            return jsonify({'error': 'Coach not found'}), 404
        
        # Get all other coaches
        other_coaches = User.query.filter(
            User.role == 'coach',
            User.is_active == True,
            User.id != coach_id
        ).all()
        
        # Calculate similarity scores
        similarities = []
        for coach in other_coaches:
            other_profile = recommendation_engine.build_coach_profile(coach.id, db.session)
            
            # Calculate similarity based on specialties, price, quality
            specialty_sim = _calculate_specialty_similarity(target_profile, other_profile)
            price_sim = _calculate_price_similarity(target_profile, other_profile)
            quality_sim = _calculate_quality_similarity(target_profile, other_profile)
            
            overall_sim = (specialty_sim * 0.5 + price_sim * 0.2 + quality_sim * 0.3)
            
            similarities.append({
                'coach': coach,
                'similarity_score': overall_sim,
                'profile': other_profile
            })
        
        # Sort and get top N
        similarities.sort(key=lambda x: x['similarity_score'], reverse=True)
        top_similar = similarities[:limit]
        
        # Format response
        results = []
        for sim in top_similar:
            coach = sim['coach']
            results.append({
                'id': coach.id,
                'first_name': coach.first_name,
                'last_name': coach.last_name,
                'specialties': coach.specialties or [],
                'hourly_rate': float(coach.hourly_rate) if coach.hourly_rate else 0,
                'avatar': coach.avatar,
                'similarity_score': round(sim['similarity_score'], 2),
                'avg_rating': sim['profile'].get('avg_rating', 0)
            })
        
        return jsonify({
            'success': True,
            'data': {
                'similar_coaches': results,
                'count': len(results)
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error finding similar coaches: {str(e)}")
        return jsonify({'error': 'Failed to find similar coaches'}), 500


@recommendations_bp.route('/trending', methods=['GET'])
def get_trending_coaches():
    """Get trending coaches (no auth required)"""
    try:
        from app.models.marketplace_models import User, Booking
        from sqlalchemy import func
        from datetime import datetime, timedelta
        
        limit = min(int(request.args.get('limit', 10)), 50)
        specialty = request.args.get('specialty')
        days = min(int(request.args.get('days', 7)), 30)
        
        # Get coaches with most bookings in last N days
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        
        query = db.session.query(
            User,
            func.count(Booking.id).label('booking_count')
        ).join(
            Booking, User.id == Booking.coach_id
        ).filter(
            User.role == 'coach',
            User.is_active == True,
            Booking.created_at >= cutoff_date
        ).group_by(User.id)
        
        if specialty:
            query = query.filter(User.specialties.contains([specialty]))
        
        trending = query.order_by(func.count(Booking.id).desc()).limit(limit).all()
        
        results = []
        for coach, booking_count in trending:
            profile = recommendation_engine.build_coach_profile(coach.id, db.session)
            results.append({
                'id': coach.id,
                'first_name': coach.first_name,
                'last_name': coach.last_name,
                'specialties': coach.specialties or [],
                'hourly_rate': float(coach.hourly_rate) if coach.hourly_rate else 0,
                'avatar': coach.avatar,
                'trending_score': booking_count,
                'avg_rating': profile.get('avg_rating', 0),
                'total_bookings': profile.get('total_bookings', 0)
            })
        
        return jsonify({
            'success': True,
            'data': {
                'trending_coaches': results,
                'period_days': days,
                'count': len(results)
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting trending coaches: {str(e)}")
        return jsonify({'error': 'Failed to get trending coaches'}), 500


# Helper functions

def _get_match_level(score: float) -> str:
    """Convert numerical score to match level"""
    if score >= 80:
        return 'excellent'
    elif score >= 60:
        return 'good'
    elif score >= 40:
        return 'fair'
    else:
        return 'low'


def _calculate_specialty_similarity(profile1: dict, profile2: dict) -> float:
    """Calculate specialty similarity between two coaches"""
    specs1 = set(profile1.get('specialties', []))
    specs2 = set(profile2.get('specialties', []))
    
    if not specs1 or not specs2:
        return 0.0
    
    intersection = len(specs1 & specs2)
    union = len(specs1 | specs2)
    
    return (intersection / union * 100) if union > 0 else 0.0


def _calculate_price_similarity(profile1: dict, profile2: dict) -> float:
    """Calculate price similarity"""
    price1 = profile1.get('hourly_rate', 0)
    price2 = profile2.get('hourly_rate', 0)
    
    if price1 == 0 or price2 == 0:
        return 50.0
    
    # Calculate percentage difference
    diff = abs(price1 - price2) / max(price1, price2)
    
    # Convert to similarity score (0-100)
    return max(100 - (diff * 100), 0)


def _calculate_quality_similarity(profile1: dict, profile2: dict) -> float:
    """Calculate quality similarity"""
    rating1 = profile1.get('avg_rating', 0)
    rating2 = profile2.get('avg_rating', 0)
    completion1 = profile1.get('completion_rate', 0)
    completion2 = profile2.get('completion_rate', 0)
    
    # Rating similarity
    rating_diff = abs(rating1 - rating2) / 5.0
    rating_sim = (1 - rating_diff) * 100
    
    # Completion rate similarity
    completion_diff = abs(completion1 - completion2)
    completion_sim = (1 - completion_diff) * 100
    
    # Average
    return (rating_sim + completion_sim) / 2
