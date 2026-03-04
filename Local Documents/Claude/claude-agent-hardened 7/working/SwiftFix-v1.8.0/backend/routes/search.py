"""
Advanced Search and Filtering Routes
"""
from flask import Blueprint, request, jsonify, current_app, g
from sqlalchemy import or_, and_, func, desc
from datetime import datetime, timedelta
from backend.models import db
from backend.models.provider import Provider
from backend.models.service_request import ServiceRequest
from backend.models.user import User
from backend.routes.reviews import Review

search_bp = Blueprint('search', __name__)


def _current_user_for_route():
    """Fetch the authenticated User from g.user_id set by @require_auth."""
    uid = getattr(g, 'user_id', None)
    if not uid:
        return None
    return User.query.get(uid)


@search_bp.route('/providers', methods=['GET'])
def search_providers():
    """
    Advanced provider search with multiple filters
    
    Query parameters:
    - q: Search query (company name, services)
    - service: Filter by service type
    - location: Filter by location
    - min_rating: Minimum rating (1-5)
    - max_distance: Maximum distance in miles
    - availability: Filter by availability (true/false)
    - sort: Sort by (rating, reviews, distance, name)
    - page: Page number
    - per_page: Results per page
    """
    try:
        # Get query parameters (cap text inputs at 200 chars to prevent LIKE DoS)
        query_text = request.args.get('q', '')[:200]
        service = (request.args.get('service') or '')[:200] or None
        location = (request.args.get('location') or '')[:200] or None
        min_rating = request.args.get('min_rating', type=float)
        availability = request.args.get('availability')
        sort = request.args.get('sort', 'rating')
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 20, type=int)
        
        # Build base query
        query = Provider.query.filter_by(is_active=True)
        
        # Text search (company name)
        if query_text:
            query = query.filter(
                Provider.company_name.ilike(f'%{query_text}%')
            )
        
        # Service filter
        if service:
            query = query.filter(
                Provider._services.ilike(f'%{service}%')
            )
        
        # Location filter
        if location:
            query = query.filter(
                Provider.location.ilike(f'%{location}%')
            )
        
        # Rating filter
        if min_rating:
            query = query.filter(Provider.rating >= min_rating)
        
        # Availability filter
        if availability:
            is_available = availability.lower() == 'true'
            query = query.filter_by(is_available=is_available)
        
        # Apply sorting
        if sort == 'rating':
            query = query.order_by(desc(Provider.rating))
        elif sort == 'reviews':
            query = query.order_by(desc(Provider.total_reviews))
        elif sort == 'name':
            query = query.order_by(Provider.company_name)
        else:
            query = query.order_by(desc(Provider.rating))
        
        # Paginate
        pagination = query.paginate(page=page, per_page=per_page, error_out=False)
        
        # Enhance results with review statistics
        results = []
        for provider in pagination.items:
            provider_dict = provider.to_dict()
            
            # Get review count and rating breakdown
            reviews = Review.query.filter_by(provider_id=provider.id, is_hidden=False).all()
            if reviews:
                rating_counts = {}
                for i in range(1, 6):
                    rating_counts[str(i)] = sum(1 for r in reviews if r.rating == i)
                
                provider_dict['review_stats'] = {
                    'total_reviews': len(reviews),
                    'rating_distribution': rating_counts,
                    'recent_reviews': [r.to_dict(include_user=False) for r in reviews[:3]]
                }
            
            results.append(provider_dict)
        
        return jsonify({
            'providers': results,
            'total': pagination.total,
            'pages': pagination.pages,
            'current_page': page,
            'per_page': per_page
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Search failed'}), 500


@search_bp.route('/services', methods=['GET'])
def search_services():
    """
    Search available services and get provider count
    
    Query parameters:
    - location: Filter by location
    - service_type: Specific service type
    """
    try:
        location = (request.args.get('location') or '')[:200] or None
        service_type = (request.args.get('service_type') or '')[:200] or None

        # Available services (from Provider model or config)
        AVAILABLE_SERVICES = [
            'plumbing', 'electrical', 'carpentry', 'painting', 'cleaning',
            'landscaping', 'hvac', 'roofing', 'flooring', 'pest_control',
            'appliance_repair', 'window_cleaning', 'gutter_cleaning',
            'pressure_washing', 'drywall_repair', 'tile_work',
            'fence_installation', 'deck_building', 'garage_door_repair',
            'locksmith', 'handyman', 'moving', 'junk_removal',
            'snow_removal', 'tree_service', 'masonry'
        ]
        
        results = []
        
        # If specific service type requested
        if service_type:
            query = Provider.query.filter(
                Provider.is_active == True,
                Provider._services.ilike(f'%{service_type}%')
            )
            
            if location:
                query = query.filter(Provider.location.ilike(f'%{location}%'))
            
            provider_count = query.count()
            available_providers = query.filter_by(is_available=True).count()
            avg_rating = db.session.query(func.avg(Provider.rating)).filter(
                Provider.is_active == True,
                Provider._services.ilike(f'%{service_type}%')
            ).scalar() or 0
            
            results.append({
                'service_type': service_type,
                'provider_count': provider_count,
                'available_now': available_providers,
                'average_rating': round(float(avg_rating), 2)
            })
        else:
            # Get counts for all services
            for service in AVAILABLE_SERVICES:
                query = Provider.query.filter(
                    Provider.is_active == True,
                    Provider._services.ilike(f'%{service}%')
                )
                
                if location:
                    query = query.filter(Provider.location.ilike(f'%{location}%'))
                
                provider_count = query.count()
                
                if provider_count > 0:
                    available_providers = query.filter_by(is_available=True).count()
                    avg_rating = db.session.query(func.avg(Provider.rating)).filter(
                        Provider.is_active == True,
                        Provider._services.ilike(f'%{service}%')
                    ).scalar() or 0
                    
                    results.append({
                        'service_type': service,
                        'provider_count': provider_count,
                        'available_now': available_providers,
                        'average_rating': round(float(avg_rating), 2)
                    })
        
        return jsonify({
            'services': results
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Service search failed'}), 500


@search_bp.route('/requests', methods=['GET'])
def search_requests():
    """
    Search and filter service requests
    Requires authentication
    
    Query parameters:
    - status: Filter by status
    - service_type: Filter by service type
    - from_date: Start date (ISO format)
    - to_date: End date (ISO format)
    - min_price: Minimum price
    - max_price: Maximum price
    - sort: Sort by (date, price, status)
    """
    try:
        from backend.middleware.auth import require_auth as _canonical_require_auth
        user = _current_user_for_route()
        
        if not user:
            return jsonify({'error': 'Authentication required'}), 401
        
        # Get query parameters
        status = request.args.get('status')
        service_type = request.args.get('service_type')
        from_date = request.args.get('from_date')
        to_date = request.args.get('to_date')
        min_price = request.args.get('min_price', type=float)
        max_price = request.args.get('max_price', type=float)
        sort = request.args.get('sort', 'date')
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 20, type=int)
        
        # Build query for user's requests
        query = ServiceRequest.query.filter_by(user_id=user.id)
        
        # Status filter
        if status:
            query = query.filter_by(status=status)
        
        # Service type filter
        if service_type:
            query = query.filter_by(service_type=service_type)
        
        # Date range filter
        if from_date:
            query = query.filter(ServiceRequest.created_at >= datetime.fromisoformat(from_date))
        if to_date:
            query = query.filter(ServiceRequest.created_at <= datetime.fromisoformat(to_date))
        
        # Price range filter
        if min_price:
            query = query.filter(ServiceRequest.total_price >= min_price)
        if max_price:
            query = query.filter(ServiceRequest.total_price <= max_price)
        
        # Apply sorting
        if sort == 'date':
            query = query.order_by(desc(ServiceRequest.created_at))
        elif sort == 'price':
            query = query.order_by(desc(ServiceRequest.total_price))
        elif sort == 'status':
            query = query.order_by(ServiceRequest.status)
        
        # Paginate
        pagination = query.paginate(page=page, per_page=per_page, error_out=False)
        
        return jsonify({
            'requests': [r.to_dict() for r in pagination.items],
            'total': pagination.total,
            'pages': pagination.pages,
            'current_page': page
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Request search failed'}), 500


@search_bp.route('/autocomplete', methods=['GET'])
def autocomplete():
    """
    Autocomplete suggestions for search
    
    Query parameters:
    - q: Search query
    - type: Type of search (providers, services, locations)
    """
    try:
        query_text = request.args.get('q', '')
        search_type = request.args.get('type', 'all')
        
        if len(query_text) < 2:
            return jsonify({'suggestions': []}), 200
        
        suggestions = []
        
        # Provider suggestions
        if search_type in ['all', 'providers']:
            providers = Provider.query.filter(
                Provider.is_active == True,
                Provider.company_name.ilike(f'%{query_text}%')
            ).limit(5).all()
            
            suggestions.extend([{
                'type': 'provider',
                'id': p.id,
                'name': p.company_name,
                'subtitle': f'{p.location} • ⭐ {p.rating:.1f}'
            } for p in providers])
        
        # Service suggestions
        if search_type in ['all', 'services']:
            AVAILABLE_SERVICES = [
                'plumbing', 'electrical', 'carpentry', 'painting', 'cleaning',
                'landscaping', 'hvac', 'roofing', 'flooring', 'pest_control',
                'appliance_repair', 'window_cleaning', 'gutter_cleaning',
                'pressure_washing', 'drywall_repair', 'tile_work',
                'fence_installation', 'deck_building', 'garage_door_repair',
                'locksmith', 'handyman', 'moving', 'junk_removal',
                'snow_removal', 'tree_service', 'masonry'
            ]
            
            matching_services = [
                s for s in AVAILABLE_SERVICES 
                if query_text.lower() in s.lower()
            ][:5]
            
            suggestions.extend([{
                'type': 'service',
                'name': s.replace('_', ' ').title(),
                'value': s
            } for s in matching_services])
        
        # Location suggestions
        if search_type in ['all', 'locations']:
            locations = db.session.query(
                Provider.location
            ).filter(
                Provider.is_active == True,
                Provider.location.ilike(f'%{query_text}%')
            ).distinct().limit(5).all()
            
            suggestions.extend([{
                'type': 'location',
                'name': loc[0],
                'value': loc[0]
            } for loc in locations])
        
        return jsonify({
            'suggestions': suggestions[:10]  # Limit total suggestions
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Autocomplete failed'}), 500


@search_bp.route('/trending', methods=['GET'])
def get_trending():
    """Get trending services and providers"""
    try:
        try:
            days = int(request.args.get('days', 7))
        except (TypeError, ValueError):
            return jsonify({'error': 'days must be an integer'}), 400
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        
        # Most requested services
        trending_services = db.session.query(
            ServiceRequest.service_type,
            func.count(ServiceRequest.id).label('count')
        ).filter(
            ServiceRequest.created_at >= cutoff_date
        ).group_by(
            ServiceRequest.service_type
        ).order_by(
            desc('count')
        ).limit(10).all()
        
        # Top rated providers (with recent activity)
        top_providers = Provider.query.filter(
            Provider.is_active == True,
            Provider.total_reviews >= 5
        ).order_by(
            desc(Provider.rating),
            desc(Provider.total_reviews)
        ).limit(10).all()
        
        return jsonify({
            'trending_services': [
                {
                    'service_type': s[0],
                    'request_count': s[1]
                }
                for s in trending_services
            ],
            'top_providers': [p.to_dict() for p in top_providers]
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to fetch trending data'}), 500


# ─────────────────────────────────────────────────────────────────────────────
# GET /providers/nearby  — real-time provider availability map
# ─────────────────────────────────────────────────────────────────────────────

@search_bp.route('/providers/nearby', methods=['GET'])
def providers_nearby():
    """
    Return providers within a radius of a GPS coordinate using the Haversine
    formula, ordered by distance ascending.

    Query params:
      lat            float  required  User latitude
      lng            float  required  User longitude
      radius         float  optional  Search radius in km (default 10, max 50)
      service_type   str    optional  Filter by service category slug
      limit          int    optional  Max results (default 30, max 100)
      available_only bool   optional  "true" to return only available providers

    Returns:
      { providers: [...], total: int, user_lat: float, user_lng: float, radius_km: float }
    """
    try:
        # ── Parse & validate params ─────────────────────────────────────────
        try:
            lat = float(request.args['lat'])
            lng = float(request.args['lng'])
        except (KeyError, ValueError):
            return jsonify({'error': 'lat and lng query params are required (float)'}), 400

        if not (-90 <= lat <= 90) or not (-180 <= lng <= 180):
            return jsonify({'error': 'lat/lng out of valid range'}), 400

        try:
            radius   = min(float(request.args.get('radius', 10)), 50.0)
            limit    = min(int(request.args.get('limit', 30)), 100)
        except (TypeError, ValueError):
            return jsonify({'error': 'radius must be a number and limit must be an integer'}), 400
        service_type = request.args.get('service_type', '').strip().lower()
        avail_only   = request.args.get('available_only', '').lower() == 'true'

        # ── Build query ─────────────────────────────────────────────────────
        # Base: only active providers with coordinates within radius
        query = db.session.query(
            Provider,
            db.func.round(
                db.cast(
                    6371 * db.func.acos(
                        db.func.cos(db.func.radians(lat))
                        * db.func.cos(db.func.radians(Provider.latitude))
                        * db.func.cos(db.func.radians(Provider.longitude) - db.func.radians(lng))
                        + db.func.sin(db.func.radians(lat))
                        * db.func.sin(db.func.radians(Provider.latitude))
                    ),
                    db.Float
                ),
                2
            ).label('distance_km'),
        ).filter(
            Provider.latitude.isnot(None),
            Provider.longitude.isnot(None),
            Provider.is_active == True,
        )

        if avail_only:
            query = query.filter(Provider.is_available == True)

        # HAVING-equivalent: filter by computed distance
        # We do this as a subquery to avoid repeating the formula
        subq = query.subquery()
        final = db.session.query(subq).filter(
            subq.c.distance_km <= radius
        ).order_by(subq.c.distance_km).limit(limit)

        rows = final.all()

        # ── Format results ──────────────────────────────────────────────────
        providers_out = []
        for row in rows:
            # row is a RowMapping from the subquery — extract Provider columns
            try:
                p_id       = row.id
                p_name     = row.full_name or row.business_name or 'Provider'
                p_service  = row.service_types or ''
                p_rating   = float(row.rating or 0)
                p_reviews  = int(row.total_reviews or 0)
                p_price    = float(row.hourly_rate or 0)
                p_lat      = float(row.latitude)
                p_lng      = float(row.longitude)
                p_avail    = bool(row.is_available)
                p_verified = bool(row.is_verified)
                p_photo    = row.profile_photo
                p_distance = float(row.distance_km)

                # Optional service filter (post-query, since service_types may be JSON/text)
                if service_type and service_type not in str(p_service).lower():
                    continue

                providers_out.append({
                    'id':           p_id,
                    'name':         p_name,
                    'service':      p_service,
                    'rating':       round(p_rating, 1),
                    'reviews':      p_reviews,
                    'price':        round(p_price),
                    'lat':          p_lat,
                    'lng':          p_lng,
                    'is_available': p_avail,
                    'is_verified':  p_verified,
                    'photo':        p_photo,
                    'distance':     p_distance,
                    'badge':        'Top Pro' if p_rating >= 4.8 and p_reviews >= 50 else
                                    ('Verified' if p_verified else None),
                    'desc':         '',
                })
            except Exception:
                continue

        return jsonify({
            'providers':  providers_out,
            'total':      len(providers_out),
            'user_lat':   lat,
            'user_lng':   lng,
            'radius_km':  radius,
        }), 200

    except Exception as e:
        current_app.logger.error('providers_nearby error: %s', e, exc_info=True)
        return jsonify({'error': 'Failed to fetch nearby providers', 'details': str(e)}), 500
