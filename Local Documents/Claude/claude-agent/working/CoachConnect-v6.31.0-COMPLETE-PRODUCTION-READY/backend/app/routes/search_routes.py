"""
Search Routes for CoachConnect v4.7.0
Advanced search and filtering for coaches
"""

from flask import Blueprint, request, jsonify, current_app
from sqlalchemy import or_, and_, func
from datetime import datetime, time

from app.models.marketplace_models import db, Category
from app.models.coach_models import CoachProfile
from app.models.coach_models_v4_2 import Location
from app.services.search_service import search_service
from app.services.location_service import LocationService

search_bp = Blueprint('search', __name__, url_prefix='/api/v1/search')


# ===== COACH SEARCH =====

@search_bp.route('/coaches', methods=['GET'])
def search_coaches():
    """Advanced coach search with filters"""
    try:
        # Get search parameters
        query_text = request.args.get('q', '')
        category = request.args.get('category')
        sport = request.args.get('sport')  # NEW: Sport-specific search
        min_rating = request.args.get('min_rating', type=float)
        max_price = request.args.get('max_price', type=float)
        min_price = request.args.get('min_price', type=float)
        verified_only = request.args.get('verified', 'false').lower() == 'true'
        online_only = request.args.get('online', 'false').lower() == 'true'
        in_person_only = request.args.get('in_person', 'false').lower() == 'true'
        
        # Location filters
        latitude = request.args.get('lat', type=float)
        longitude = request.args.get('lng', type=float)
        radius = request.args.get('radius', 25, type=float)  # miles
        city = request.args.get('city')
        country = request.args.get('country')
        
        # Pagination
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 20, type=int)
        sort_by = request.args.get('sort', 'rating')  # rating, price, reviews
        
        # Build query
        query = CoachProfile.query.filter_by(is_active=True)
        
        # Text search
        if query_text:
            query = query.filter(
                or_(
                    CoachProfile.bio.ilike(f'%{query_text}%'),
                    CoachProfile.specialties.ilike(f'%{query_text}%')
                )
            )
        
        # Category filter
        if category:
            query = query.filter(CoachProfile.specialties.ilike(f'%{category}%'))
        
        # Sport filter (NEW for v4.7.0)
        if sport:
            query = query.filter(
                or_(
                    CoachProfile.specialties.ilike(f'%{sport}%'),
                    CoachProfile.sports.ilike(f'%{sport}%')
                )
            )
        
        # Rating filter
        if min_rating:
            query = query.filter(CoachProfile.average_rating >= min_rating)
        
        # Price filter
        if max_price:
            query = query.filter(CoachProfile.hourly_rate <= max_price)
        if min_price:
            query = query.filter(CoachProfile.hourly_rate >= min_price)
        
        # Verified filter
        if verified_only:
            query = query.filter(CoachProfile.is_verified == True)
        
        # Session type filters
        if online_only:
            query = query.filter(CoachProfile.offers_online == True)
        if in_person_only:
            query = query.filter(CoachProfile.offers_in_person == True)
        
        # Location filter
        if latitude and longitude:
            # Use PostGIS or distance calculation
            # For now, simple bounding box
            lat_range = radius / 69.0  # approx miles to degrees
            lng_range = radius / 69.0
            
            query = query.join(Location).filter(
                and_(
                    Location.latitude.between(latitude - lat_range, latitude + lat_range),
                    Location.longitude.between(longitude - lng_range, longitude + lng_range)
                )
            )
        
        if city:
            query = query.join(Location).filter(Location.city.ilike(f'%{city}%'))
        
        if country:
            query = query.join(Location).filter(Location.country == country)
        
        # Sorting
        if sort_by == 'rating':
            query = query.order_by(CoachProfile.average_rating.desc())
        elif sort_by == 'price_low':
            query = query.order_by(CoachProfile.hourly_rate.asc())
        elif sort_by == 'price_high':
            query = query.order_by(CoachProfile.hourly_rate.desc())
        elif sort_by == 'reviews':
            query = query.order_by(CoachProfile.review_count.desc())
        elif sort_by == 'newest':
            query = query.order_by(CoachProfile.created_at.desc())
        else:
            query = query.order_by(CoachProfile.average_rating.desc())
        
        # Pagination
        pagination = query.paginate(
            page=page, per_page=per_page, error_out=False
        )
        
        # Get facets/filters for UI
        facets = _get_search_facets(query)
        
        return jsonify({
            'success': True,
            'data': [coach.to_dict() for coach in pagination.items],
            'pagination': {
                'page': page,
                'per_page': per_page,
                'total': pagination.total,
                'pages': pagination.pages
            },
            'facets': facets
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error searching coaches: {str(e)}")
        return jsonify({'error': 'Failed to search coaches'}), 500


@search_bp.route('/categories', methods=['GET'])
def search_categories():
    """Search categories"""
    try:
        query_text = request.args.get('q', '')
        category_type = request.args.get('type')  # sports, life_coaching, all
        
        query = Category.query
        
        if query_text:
            query = query.filter(
                or_(
                    Category.name.ilike(f'%{query_text}%'),
                    Category.description.ilike(f'%{query_text}%')
                )
            )
        
        # Filter by type (sports vs life coaching)
        if category_type == 'sports':
            sport_keywords = ['soccer', 'basketball', 'tennis', 'swimming', 'baseball',
                            'football', 'volleyball', 'golf', 'martial', 'running',
                            'cycling', 'boxing', 'yoga', 'crossfit', 'sports']
            query = query.filter(
                or_(*[Category.slug.ilike(f'%{kw}%') for kw in sport_keywords])
            )
        elif category_type == 'life_coaching':
            coaching_keywords = ['life', 'business', 'career', 'executive', 'wellness',
                               'relationship', 'financial', 'mindfulness', 'leadership',
                               'performance', 'spiritual', 'entrepreneur', 'nutrition']
            query = query.filter(
                or_(*[Category.slug.ilike(f'%{kw}%') for kw in coaching_keywords])
            )
        
        categories = query.order_by(Category.sort_order).all()
        
        return jsonify({
            'success': True,
            'data': [cat.to_dict() for cat in categories]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error searching categories: {str(e)}")
        return jsonify({'error': 'Failed to search categories'}), 500


@search_bp.route('/autocomplete', methods=['GET'])
def autocomplete():
    """Autocomplete suggestions"""
    try:
        query_text = request.args.get('q', '')
        limit = request.args.get('limit', 10, type=int)
        
        if len(query_text) < 2:
            return jsonify({
                'success': True,
                'data': {
                    'coaches': [],
                    'categories': [],
                    'sports': []
                }
            }), 200
        
        # Search coaches
        coaches = CoachProfile.query.filter(
            or_(
                CoachProfile.bio.ilike(f'%{query_text}%'),
                CoachProfile.specialties.ilike(f'%{query_text}%')
            )
        ).filter_by(is_active=True).limit(limit).all()
        
        # Search categories
        categories = Category.query.filter(
            Category.name.ilike(f'%{query_text}%')
        ).limit(limit).all()
        
        # Get sports suggestions
        sports = Category.query.filter(
            or_(*[
                Category.slug.ilike(f'%{query_text}%'),
                Category.name.ilike(f'%{query_text}%')
            ])
        ).filter(
            or_(*[Category.slug.ilike(f'%{sport}%') for sport in 
                  ['soccer', 'basketball', 'tennis', 'swimming', 'baseball',
                   'football', 'volleyball', 'golf']])
        ).limit(5).all()
        
        return jsonify({
            'success': True,
            'data': {
                'coaches': [{'id': c.id, 'name': c.user.username, 'bio': c.bio[:100]} 
                           for c in coaches],
                'categories': [{'id': c.id, 'name': c.name, 'slug': c.slug} 
                              for c in categories],
                'sports': [{'id': s.id, 'name': s.name, 'slug': s.slug} 
                          for s in sports]
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error in autocomplete: {str(e)}")
        return jsonify({'error': 'Autocomplete failed'}), 500


@search_bp.route('/filters', methods=['GET'])
def get_available_filters():
    """Get available filter options"""
    try:
        # Get all categories grouped by type
        all_categories = Category.query.order_by(Category.sort_order).all()
        
        sports_categories = [c for c in all_categories if any(
            sport in c.slug for sport in ['soccer', 'basketball', 'tennis', 'swimming',
                                          'baseball', 'football', 'volleyball', 'golf',
                                          'martial', 'running', 'cycling', 'boxing',
                                          'yoga', 'crossfit', 'sports']
        )]
        
        coaching_categories = [c for c in all_categories if c not in sports_categories]
        
        # Get price ranges
        price_stats = db.session.query(
            func.min(CoachProfile.hourly_rate).label('min'),
            func.max(CoachProfile.hourly_rate).label('max')
        ).filter(CoachProfile.is_active == True).first()
        
        # Get rating distribution
        rating_dist = db.session.query(
            func.count(CoachProfile.id)
        ).filter(
            CoachProfile.is_active == True,
            CoachProfile.average_rating >= 4.0
        ).scalar()
        
        return jsonify({
            'success': True,
            'data': {
                'categories': {
                    'sports': [{'id': c.id, 'name': c.name, 'slug': c.slug, 'icon': c.icon} 
                              for c in sports_categories],
                    'coaching': [{'id': c.id, 'name': c.name, 'slug': c.slug, 'icon': c.icon} 
                                for c in coaching_categories]
                },
                'price_range': {
                    'min': float(price_stats.min or 0),
                    'max': float(price_stats.max or 500)
                },
                'rating_options': [
                    {'value': 4.5, 'label': '4.5+ stars'},
                    {'value': 4.0, 'label': '4.0+ stars'},
                    {'value': 3.5, 'label': '3.5+ stars'},
                    {'value': 3.0, 'label': '3.0+ stars'}
                ],
                'session_types': [
                    {'value': 'online', 'label': 'Online Sessions'},
                    {'value': 'in_person', 'label': 'In-Person Sessions'}
                ],
                'sort_options': [
                    {'value': 'rating', 'label': 'Highest Rated'},
                    {'value': 'reviews', 'label': 'Most Reviews'},
                    {'value': 'price_low', 'label': 'Price: Low to High'},
                    {'value': 'price_high', 'label': 'Price: High to Low'},
                    {'value': 'newest', 'label': 'Newest First'}
                ]
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching filters: {str(e)}")
        return jsonify({'error': 'Failed to fetch filters'}), 500


def _get_search_facets(query):
    """Calculate facets for search results"""
    try:
        # Category counts
        # Price ranges
        # Rating distribution
        return {
            'total_results': query.count(),
            'has_filters': True
        }
    except Exception as e:
        current_app.logger.error(f"Error calculating search facets: {str(e)}")
        return {}


@search_bp.route('/nearby', methods=['GET'])
def search_nearby():
    """Find coaches near a location"""
    try:
        latitude = request.args.get('lat', type=float)
        longitude = request.args.get('lng', type=float)
        radius = request.args.get('radius', 25, type=float)
        sport = request.args.get('sport')
        
        if not latitude or not longitude:
            return jsonify({'error': 'Latitude and longitude required'}), 400
        
        # Calculate bounding box
        lat_range = radius / 69.0
        lng_range = radius / 69.0
        
        query = CoachProfile.query.join(Location).filter(
            and_(
                Location.latitude.between(latitude - lat_range, latitude + lat_range),
                Location.longitude.between(longitude - lng_range, longitude + lng_range),
                CoachProfile.is_active == True
            )
        )
        
        if sport:
            query = query.filter(CoachProfile.sports.ilike(f'%{sport}%'))
        
        coaches = query.all()
        
        # Calculate actual distances using Haversine formula
        location_service = LocationService()
        coaches_with_distance = []
        
        for coach in coaches:
            if coach.location:
                distance = location_service.calculate_distance(
                    latitude, longitude,
                    coach.location.latitude, coach.location.longitude,
                    unit='miles'  # or 'km' based on preference
                )
                coach_data = coach.to_dict()
                coach_data['distance'] = distance
                coach_data['distance_unit'] = 'miles'
                coaches_with_distance.append(coach_data)
        
        # Sort by distance (closest first)
        coaches_with_distance.sort(key=lambda x: x['distance'])
        
        return jsonify({
            'success': True,
            'data': coaches_with_distance,
            'count': len(coaches_with_distance),
            'search_location': {'lat': latitude, 'lng': longitude},
            'radius': radius
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error searching nearby: {str(e)}")
        return jsonify({'error': 'Failed to search nearby coaches'}), 500
