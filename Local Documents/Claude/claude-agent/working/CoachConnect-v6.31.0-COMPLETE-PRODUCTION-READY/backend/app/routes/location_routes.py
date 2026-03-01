"""
Location Management Routes
API endpoints for managing coaching session locations
"""

from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
from ..services.location_service import LocationService
from ..models.coach_models_v4_2 import SessionLocation, LocationType
from ..models.marketplace_models import db, User

location_bp = Blueprint('locations', __name__, url_prefix='/api/locations')
location_service = LocationService()


# ===== LOCATION CRUD =====

@location_bp.route('', methods=['POST'])
@jwt_required()
def create_location():
    """Create a new coaching location"""
    try:
        user_id = get_jwt_identity()
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['name', 'location_type', 'city', 'country']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Geocode address
        location_data = location_service.create_location(user_id, data)
        
        # Create database record
        location = SessionLocation(
            coach_id=user_id,
            name=data['name'],
            location_type=LocationType[data['location_type'].upper()],
            description=data.get('description'),
            street_address=data.get('street_address'),
            city=data['city'],
            state_province=data.get('state_province'),
            country=data['country'],
            postal_code=data.get('postal_code'),
            latitude=location_data.get('latitude'),
            longitude=location_data.get('longitude'),
            amenities=data.get('amenities', []),
            capacity=data.get('capacity'),
            private_space=data.get('private_space', True),
            access_instructions=data.get('access_instructions'),
            parking_info=data.get('parking_info'),
            public_transport_info=data.get('public_transport_info'),
            available_for_group=data.get('available_for_group', True),
            photos=data.get('photos', []),
        )
        
        db.session.add(location)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'location': location.to_dict()
        }), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@location_bp.route('/<int:location_id>', methods=['GET'])
def get_location(location_id):
    """Get location details"""
    try:
        location = SessionLocation.query.get_or_404(location_id)
        
        return jsonify({
            'success': True,
            'location': location.to_dict()
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@location_bp.route('/<int:location_id>', methods=['PUT'])
@jwt_required()
def update_location(location_id):
    """Update location"""
    try:
        user_id = get_jwt_identity()
        location = SessionLocation.query.get_or_404(location_id)
        
        # Check ownership
        if location.coach_id != user_id:
            return jsonify({'error': 'Unauthorized'}), 403
        
        data = request.get_json()
        
        # Update geocoding if address changed
        updated_data = location_service.update_location(location_id, data)
        
        # Update fields
        for key, value in updated_data.items():
            if hasattr(location, key):
                if key == 'location_type':
                    setattr(location, key, LocationType[value.upper()])
                else:
                    setattr(location, key, value)
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'location': location.to_dict()
        })
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@location_bp.route('/<int:location_id>', methods=['DELETE'])
@jwt_required()
def delete_location(location_id):
    """Delete or deactivate location"""
    try:
        user_id = get_jwt_identity()
        location = SessionLocation.query.get_or_404(location_id)
        
        # Check ownership
        if location.coach_id != user_id:
            return jsonify({'error': 'Unauthorized'}), 403
        
        # Soft delete by default
        location.is_active = False
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Location deactivated'
        })
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


# ===== LOCATION LISTING =====

@location_bp.route('/coach/<int:coach_id>', methods=['GET'])
def list_coach_locations(coach_id):
    """List all locations for a coach"""
    try:
        active_only = request.args.get('active_only', 'true').lower() == 'true'
        
        query = SessionLocation.query.filter_by(coach_id=coach_id)
        
        if active_only:
            query = query.filter_by(is_active=True)
        
        locations = query.all()
        
        return jsonify({
            'success': True,
            'count': len(locations),
            'locations': [loc.to_dict() for loc in locations]
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ===== LOCATION SEARCH =====

@location_bp.route('/search', methods=['GET'])
def search_locations():
    """Search locations"""
    try:
        query = request.args.get('q', '')
        city = request.args.get('city')
        country = request.args.get('country')
        location_type = request.args.get('type')
        amenities = request.args.getlist('amenities')
        
        filters = {}
        if city:
            filters['city'] = city
        if country:
            filters['country'] = country
        if location_type:
            filters['location_type'] = location_type
        if amenities:
            filters['amenities'] = amenities
        
        results = location_service.search_locations(query, filters)
        
        return jsonify({
            'success': True,
            'results': results
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@location_bp.route('/nearby', methods=['GET'])
def find_nearby():
    """Find nearby locations"""
    try:
        latitude = float(request.args.get('lat'))
        longitude = float(request.args.get('lng'))
        radius_km = float(request.args.get('radius', 10))
        location_type = request.args.get('type')
        max_results = int(request.args.get('limit', 20))
        
        results = location_service.find_nearby_locations(
            latitude,
            longitude,
            radius_km,
            location_type,
            max_results
        )
        
        return jsonify({
            'success': True,
            'results': results
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ===== GEOCODING =====

@location_bp.route('/geocode', methods=['GET'])
def geocode_address():
    """Geocode an address"""
    try:
        address = request.args.get('address')
        if not address:
            return jsonify({'error': 'Address parameter required'}), 400
        
        result = location_service.geocode_address(address)
        
        if result:
            return jsonify({
                'success': True,
                **result
            })
        else:
            return jsonify({'error': 'Could not geocode address'}), 404
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@location_bp.route('/reverse-geocode', methods=['GET'])
def reverse_geocode():
    """Reverse geocode coordinates"""
    try:
        latitude = float(request.args.get('lat'))
        longitude = float(request.args.get('lng'))
        
        result = location_service.reverse_geocode(latitude, longitude)
        
        if result:
            return jsonify({
                'success': True,
                **result
            })
        else:
            return jsonify({'error': 'Could not reverse geocode'}), 404
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ===== DISTANCE & DIRECTIONS =====

@location_bp.route('/distance', methods=['GET'])
def calculate_distance():
    """Calculate distance between two points"""
    try:
        lat1 = float(request.args.get('lat1'))
        lon1 = float(request.args.get('lng1'))
        lat2 = float(request.args.get('lat2'))
        lon2 = float(request.args.get('lng2'))
        unit = request.args.get('unit', 'km')
        
        distance = location_service.calculate_distance(lat1, lon1, lat2, lon2, unit)
        
        return jsonify({
            'success': True,
            'distance': distance,
            'unit': unit
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@location_bp.route('/directions', methods=['GET'])
def get_directions():
    """Get directions between two points"""
    try:
        origin_lat = float(request.args.get('origin_lat'))
        origin_lng = float(request.args.get('origin_lng'))
        dest_lat = float(request.args.get('dest_lat'))
        dest_lng = float(request.args.get('dest_lng'))
        mode = request.args.get('mode', 'driving')
        
        result = location_service.get_directions(
            (origin_lat, origin_lng),
            (dest_lat, dest_lng),
            mode
        )
        
        return jsonify({
            'success': True,
            **result
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ===== AVAILABILITY =====

@location_bp.route('/<int:location_id>/availability', methods=['GET'])
def check_availability(location_id):
    """Check location availability"""
    try:
        from datetime import datetime
        
        date_str = request.args.get('date')
        duration = int(request.args.get('duration', 60))
        capacity = int(request.args.get('capacity', 1))
        
        date = datetime.fromisoformat(date_str) if date_str else datetime.now()
        
        result = location_service.check_availability(
            location_id,
            date,
            duration,
            capacity
        )
        
        return jsonify({
            'success': True,
            **result
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ===== AMENITIES =====

@location_bp.route('/amenities', methods=['GET'])
def get_amenities():
    """Get list of common amenities"""
    try:
        amenities = location_service.get_common_amenities()
        
        return jsonify({
            'success': True,
            'amenities': amenities
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ===== ANALYTICS =====

@location_bp.route('/<int:location_id>/stats', methods=['GET'])
@jwt_required()
def get_location_stats(location_id):
    """Get location usage statistics"""
    try:
        user_id = get_jwt_identity()
        location = SessionLocation.query.get_or_404(location_id)
        
        # Check ownership
        if location.coach_id != user_id:
            return jsonify({'error': 'Unauthorized'}), 403
        
        stats = location_service.get_location_stats(location_id)
        
        return jsonify({
            'success': True,
            'stats': stats
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ===== STATIC MAPS =====

@location_bp.route('/<int:location_id>/map', methods=['GET'])
def get_static_map(location_id):
    """Get static map image URL"""
    try:
        location = SessionLocation.query.get_or_404(location_id)
        
        if not location.latitude or not location.longitude:
            return jsonify({'error': 'Location not geocoded'}), 400
        
        zoom = int(request.args.get('zoom', 15))
        width = int(request.args.get('width', 600))
        height = int(request.args.get('height', 400))
        
        map_url = location_service.generate_static_map_url(
            location.latitude,
            location.longitude,
            zoom,
            width,
            height
        )
        
        return jsonify({
            'success': True,
            'map_url': map_url
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
