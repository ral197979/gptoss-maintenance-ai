"""
GPS Tracking API Routes for SwiftFix
RESTful endpoints for real-time location tracking
"""

from flask import Blueprint, request, jsonify, current_app
from flask import g
from backend.middleware.auth import require_auth
from backend.extensions import limiter
from datetime import datetime

tracking_bp = Blueprint('tracking', __name__, url_prefix='/api/v1/tracking')


def get_gps_service():
    """Get GPS service from app context"""
    from backend.app import gps_service
    return gps_service


# ============= PROVIDER ENDPOINTS =============

@tracking_bp.route('/provider/<provider_id>/update', methods=['POST'])
@require_auth
@limiter.limit("12 per minute")
def update_provider_location(provider_id):
    """
    Update provider's location (called by provider's app every 5 seconds)
    
    Body:
    {
        "latitude": 14.5995,
        "longitude": 120.9842,
        "accuracy": 10,
        "speed": 15.5,  // m/s (optional)
        "heading": 180  // degrees (optional)
    }
    """
    try:
        # Verify provider is updating their own location
        current_user_id = g.user_id
        if current_user_id != provider_id:
            return jsonify({'error': 'Unauthorized'}), 403
        
        data = request.get_json() or {}
        
        latitude = data.get('latitude')
        longitude = data.get('longitude')
        accuracy = data.get('accuracy')
        speed = data.get('speed')
        heading = data.get('heading')
        
        if not latitude or not longitude:
            return jsonify({'error': 'Latitude and longitude required'}), 400
        
        # Update location
        result = get_gps_service().update_location(
            provider_id,
            float(latitude),
            float(longitude),
            float(accuracy) if accuracy else None,
            float(speed) if speed else None,
            float(heading) if heading else None
        )
        
        if 'error' in result:
            return jsonify(result), 400
        
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({'error': 'Operation failed'}), 500


@tracking_bp.route('/provider/<provider_id>/location', methods=['GET'])
@require_auth
def get_provider_location(provider_id):
    """
    Get provider's current location
    """
    try:
        location = get_gps_service().get_current_location(provider_id)
        
        if not location:
            return jsonify({'error': 'Location not available'}), 404
        
        return jsonify(location), 200
        
    except Exception as e:
        return jsonify({'error': 'Operation failed'}), 500


@tracking_bp.route('/provider/<provider_id>/route', methods=['GET'])
@require_auth
def get_provider_route(provider_id):
    """
    Get provider's route history for current booking
    
    Query params:
    - booking_id: Booking ID
    - start_time: ISO format timestamp (optional)
    """
    try:
        booking_id = request.args.get('booking_id')
        
        if not booking_id:
            return jsonify({'error': 'booking_id required'}), 400
        
        start_time = request.args.get('start_time')
        if start_time:
            start_time = datetime.fromisoformat(start_time.replace('Z', '+00:00'))
        
        route = get_gps_service().get_provider_route(provider_id, booking_id, start_time)
        
        return jsonify({
            'provider_id': provider_id,
            'booking_id': booking_id,
            'route': route,
            'total_points': len(route)
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Operation failed'}), 500


@tracking_bp.route('/provider/<provider_id>/arrive', methods=['POST'])
@require_auth
def mark_provider_arrived(provider_id):
    """
    Manually mark provider as arrived (provider taps "I've Arrived")
    
    Body:
    {
        "booking_id": "..."
    }
    """
    try:
        # Verify provider
        current_user_id = g.user_id
        if current_user_id != provider_id:
            return jsonify({'error': 'Unauthorized'}), 403
        
        data = request.get_json() or {}
        booking_id = data.get('booking_id')
        
        if not booking_id:
            return jsonify({'error': 'booking_id required'}), 400
        
        result = get_gps_service().mark_arrived(booking_id, provider_id)
        
        if 'error' in result:
            return jsonify(result), 400
        
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({'error': 'Operation failed'}), 500


# ============= BOOKING ENDPOINTS =============

@tracking_bp.route('/booking/<booking_id>/start', methods=['POST'])
@require_auth
def start_tracking(booking_id):
    """
    Start tracking for a booking (when provider accepts)
    
    Body:
    {
        "provider_id": "..."
    }
    """
    try:
        data = request.get_json() or {}
        provider_id = data.get('provider_id')
        
        if not provider_id:
            return jsonify({'error': 'provider_id required'}), 400
        
        result = get_gps_service().start_tracking(booking_id, provider_id)
        
        if 'error' in result:
            return jsonify(result), 400
        
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({'error': 'Operation failed'}), 500


@tracking_bp.route('/booking/<booking_id>/stop', methods=['POST'])
@require_auth
def stop_tracking(booking_id):
    """
    Stop tracking for a booking (when job completes)
    """
    try:
        result = get_gps_service().stop_tracking(booking_id)
        
        if 'error' in result:
            return jsonify(result), 400
        
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({'error': 'Operation failed'}), 500


@tracking_bp.route('/booking/<booking_id>/status', methods=['GET'])
@require_auth
def get_tracking_status(booking_id):
    """
    Get current tracking status for a booking
    
    Returns:
    {
        "booking_id": "...",
        "provider_id": "...",
        "tracking_active": true,
        "current_location": {...},
        "distance_meters": 1250,
        "eta_minutes": 5,
        "status": "provider_en_route"
    }
    """
    try:
        status = get_gps_service().get_tracking_status(booking_id)
        
        if 'error' in status:
            return jsonify(status), 400
        
        return jsonify(status), 200
        
    except Exception as e:
        return jsonify({'error': 'Operation failed'}), 500


# ============= ADMIN/MONITORING ENDPOINTS =============

@tracking_bp.route('/admin/cleanup', methods=['POST'])
@require_auth
def cleanup_old_locations():
    """
    Cleanup old location history (admin only — FIX-12: admin role enforced)

    Body:
    {
        "days": 30  // Delete locations older than 30 days
    }
    """
    try:
        # FIX-12: Enforce admin role — only admins may bulk-delete GPS data
        from backend.middleware.rbac import resolve_identity_role
        role = resolve_identity_role()
        if role not in ('admin', 'super_admin', 'ops'):
            return jsonify({'error': 'Admin access required to delete location data'}), 403

        data = request.get_json() or {}
        days = data.get('days', 30)

        deleted_count = get_gps_service().cleanup_old_locations(days)

        return jsonify({
            'success': True,
            'deleted_count': deleted_count,
            'days': days
        }), 200

    except Exception as e:
        return jsonify({'error': 'Operation failed'}), 500


# ============= HEALTH CHECK =============

@tracking_bp.route('/health', methods=['GET'])
def health_check():
    """Check if tracking service is operational"""
    try:
        gps_svc = get_gps_service()
        if gps_svc:
            return jsonify({
                'status': 'healthy',
                'service': 'gps_tracking',
                'timestamp': datetime.utcnow().isoformat()
            }), 200
        else:
            return jsonify({
                'status': 'unhealthy',
                'error': 'GPS service not initialized'
            }), 503
    except Exception as e:
        return jsonify({
            'status': 'unhealthy',
            'error': 'Health check failed'
        }), 500
