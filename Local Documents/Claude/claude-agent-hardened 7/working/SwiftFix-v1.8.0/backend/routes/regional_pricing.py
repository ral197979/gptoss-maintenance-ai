"""
Regional Pricing API Routes
Provides endpoints for dynamic pricing based on location and experience
"""
from flask import Blueprint, request, jsonify
from backend.services.regional_pricing_service import get_pricing_service
from backend.middleware.auth import require_auth, optional_auth
from backend.extensions import limiter
from flask_caching import Cache

regional_pricing_bp = Blueprint('regional_pricing', __name__)
cache = Cache()

pricing_service = get_pricing_service()


@regional_pricing_bp.route('/detect-region', methods=['POST'])
@limiter.limit("100 per hour")
def detect_region():
    """
    Detect region and currency from location
    
    Request body:
    {
        "location": "New York, NY",
        "latitude": 40.7128,
        "longitude": -74.0060
    }
    """
    data = request.get_json() or {}

    location = data.get('location', '')
    latitude = data.get('latitude')
    longitude = data.get('longitude')

    # Validate lat/lon types if provided
    if latitude is not None:
        try:
            latitude = float(latitude)
        except (TypeError, ValueError):
            return jsonify({'success': False, 'error': 'latitude must be a number'}), 400
    if longitude is not None:
        try:
            longitude = float(longitude)
        except (TypeError, ValueError):
            return jsonify({'success': False, 'error': 'longitude must be a number'}), 400

    region_code, currency, currency_symbol = pricing_service.detect_region_from_location(
        location, latitude, longitude
    )
    
    return jsonify({
        'success': True,
        'region_code': region_code,
        'currency': currency,
        'currency_symbol': currency_symbol
    }), 200


@regional_pricing_bp.route('/calculate-task-price', methods=['POST'])
@limiter.limit("200 per hour")
@optional_auth
def calculate_task_price():
    """
    Calculate price for a single task based on location and experience
    
    Request body:
    {
        "service_type": "plumbing",
        "task_name": "Leak Repair",
        "region_code": "US",
        "city_name": "New York",
        "latitude": 40.7128,
        "longitude": -74.0060,
        "years_experience": 5.5,
        "provider_id": 123
    }
    """
    data = request.get_json() or {}
    
    required_fields = ['service_type', 'task_name']
    for field in required_fields:
        if field not in data:
            return jsonify({
                'success': False,
                'error': f'Missing required field: {field}'
            }), 400
    
    # Validate optional numeric fields
    lat = data.get('latitude')
    lon = data.get('longitude')
    exp = data.get('years_experience')
    if lat is not None:
        try:
            lat = float(lat)
        except (TypeError, ValueError):
            return jsonify({'success': False, 'error': 'latitude must be a number'}), 400
    if lon is not None:
        try:
            lon = float(lon)
        except (TypeError, ValueError):
            return jsonify({'success': False, 'error': 'longitude must be a number'}), 400
    if exp is not None:
        try:
            exp = float(exp)
        except (TypeError, ValueError):
            return jsonify({'success': False, 'error': 'years_experience must be a number'}), 400

    try:
        price_info = pricing_service.calculate_task_price(
            service_type=data['service_type'],
            task_name=data['task_name'],
            region_code=data.get('region_code', 'US'),
            city_name=data.get('city_name'),
            latitude=lat,
            longitude=lon,
            years_experience=exp,
            provider_id=data.get('provider_id')
        )
        
        return jsonify({
            'success': True,
            'pricing': price_info
        }), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': 'Operation failed'
        }), 500


@regional_pricing_bp.route('/calculate-request-total', methods=['POST'])
@limiter.limit("200 per hour")
@optional_auth
def calculate_request_total():
    """
    Calculate total price for a service request with multiple tasks
    
    Request body:
    {
        "service_type": "plumbing",
        "task_names": ["Leak Repair", "Drain Cleaning"],
        "region_code": "US",
        "city_name": "New York",
        "latitude": 40.7128,
        "longitude": -74.0060,
        "years_experience": 5.5,
        "urgency_multiplier": 1.3,
        "provider_id": 123
    }
    """
    data = request.get_json() or {}
    
    required_fields = ['service_type', 'task_names']
    for field in required_fields:
        if field not in data:
            return jsonify({
                'success': False,
                'error': f'Missing required field: {field}'
            }), 400
    
    if not isinstance(data['task_names'], list) or len(data['task_names']) == 0:
        return jsonify({
            'success': False,
            'error': 'task_names must be a non-empty list'
        }), 400
    
    try:
        total_info = pricing_service.calculate_service_request_total(
            service_type=data['service_type'],
            task_names=data['task_names'],
            region_code=data.get('region_code', 'US'),
            city_name=data.get('city_name'),
            latitude=data.get('latitude'),
            longitude=data.get('longitude'),
            years_experience=data.get('years_experience'),
            urgency_multiplier=data.get('urgency_multiplier', 1.0),
            provider_id=data.get('provider_id')
        )
        
        return jsonify({
            'success': True,
            'pricing': total_info
        }), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': 'Operation failed'
        }), 500


@regional_pricing_bp.route('/service-catalog', methods=['GET', 'POST'])
@limiter.limit("100 per hour")
@cache.cached(timeout=300, query_string=True)
def get_service_catalog():
    """
    Get complete service catalog with localized prices
    
    Query params or POST body:
    {
        "region_code": "US",
        "city_name": "New York",
        "latitude": 40.7128,
        "longitude": -74.0060,
        "years_experience": 5.5
    }
    """
    if request.method == 'POST':
        data = request.get_json() or {}
    else:
        data = {
            'region_code': request.args.get('region_code', 'US'),
            'city_name': request.args.get('city_name'),
            'latitude': request.args.get('latitude', type=float),
            'longitude': request.args.get('longitude', type=float),
            'years_experience': request.args.get('years_experience', type=float)
        }
    
    try:
        catalog = pricing_service.get_service_catalog_with_prices(
            region_code=data.get('region_code', 'US'),
            city_name=data.get('city_name'),
            latitude=data.get('latitude'),
            longitude=data.get('longitude'),
            years_experience=data.get('years_experience')
        )
        
        return jsonify({
            'success': True,
            'catalog': catalog,
            'region_code': data.get('region_code', 'US')
        }), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': 'Operation failed'
        }), 500


@regional_pricing_bp.route('/experience-levels', methods=['GET'])
@cache.cached(timeout=3600)
def get_experience_levels():
    """Get list of experience levels and their multipliers"""
    return jsonify({
        'success': True,
        'experience_levels': pricing_service.experience_adjustments
    }), 200


@regional_pricing_bp.route('/regions', methods=['GET'])
@cache.cached(timeout=3600)
def get_regions():
    """Get list of supported regions with currencies"""
    regions_info = {}
    
    for region_code, region_data in pricing_service.regions.items():
        if region_code == 'default':
            continue
            
        regions_info[region_code] = {
            'name': region_data.get('name'),
            'currency': region_data.get('currency'),
            'currency_symbol': region_data.get('currency_symbol'),
            'cities': list(region_data.get('cities', {}).keys())
        }
    
    return jsonify({
        'success': True,
        'regions': regions_info
    }), 200


@regional_pricing_bp.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'success': True,
        'service': 'regional_pricing',
        'status': 'healthy',
        'regions_loaded': len(pricing_service.regions),
        'services_loaded': len(pricing_service.base_prices)
    }), 200
