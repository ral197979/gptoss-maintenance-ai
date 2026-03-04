"""
Navigation Routes - Customer to Provider real-time location and status
M-01 FIX: Migrated from non-canonical direct jwt.decode() to canonical @require_auth.
Previously this file had its own SECRET_KEY, bypassing token type enforcement,
the actor gate, and the token blacklist check added in H-03.
"""
from flask import Blueprint, request, jsonify, g
from backend.middleware.auth import require_auth
from backend.models import db
from backend.models.provider import Provider
from backend.models.service_request import ServiceRequest
from backend.models.user import User

navigation_bp = Blueprint('navigation', __name__)


@navigation_bp.route('/request/<int:request_id>/provider-location', methods=['GET'])
@require_auth
def get_provider_location(request_id):
    """Get provider's current location for active job"""
    try:
        service_req = ServiceRequest.query.filter_by(
            id=request_id,
            user_id=g.user_id
        ).first()
        
        if not service_req:
            return jsonify({'error': 'Request not found'}), 404
        
        if service_req.status not in ['accepted', 'in_progress']:
            return jsonify({'error': 'Job not active'}), 400
        
        if not service_req.provider_id:
            return jsonify({'error': 'No provider assigned'}), 400
        
        provider = Provider.query.get(service_req.provider_id)
        
        if not provider:
            return jsonify({'error': 'Provider not found'}), 404
        
        # Return provider location and info
        return jsonify({
            'provider': {
                'id': provider.id,
                'company_name': provider.company_name,
                'phone': provider.phone,
                'rating': float(provider.rating),
                'total_reviews': provider.total_reviews,
                'is_available': provider.is_available,
                'location': provider.location
            },
            'request': {
                'id': service_req.id,
                'status': service_req.status,
                'service_type': service_req.service_type,
                'scheduled_date': service_req.scheduled_date.isoformat() if service_req.scheduled_date else None,
                'accepted_at': service_req.accepted_at.isoformat() if service_req.accepted_at else None,
                'started_at': service_req.started_at.isoformat() if service_req.started_at else None
            },
            'navigation': {
                'provider_location': provider.location,
                'customer_location': service_req.location,
                'estimated_arrival': _calculate_eta(provider.location, service_req.location)
            }
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to get provider location'}), 500


def _calculate_eta(provider_location, customer_location):
    """Calculate estimated time of arrival (simplified)"""
    # This is a simplified version. In production, integrate with Google Maps API
    # or similar service for real ETA calculation
    return '15-20 minutes'


@navigation_bp.route('/request/<int:request_id>/status', methods=['GET'])
@require_auth
def get_job_status(request_id):
    """Get real-time job status"""
    try:
        service_req = ServiceRequest.query.filter_by(
            id=request_id,
            user_id=g.user_id
        ).first()
        
        if not service_req:
            return jsonify({'error': 'Request not found'}), 404
        
        response = {
            'request_id': service_req.id,
            'status': service_req.status,
            'service_type': service_req.service_type,
            'created_at': service_req.created_at.isoformat(),
            'updated_at': service_req.updated_at.isoformat()
        }
        
        # Add provider info if assigned
        if service_req.provider_id:
            provider = Provider.query.get(service_req.provider_id)
            if provider:
                response['provider'] = {
                    'id': provider.id,
                    'company_name': provider.company_name,
                    'phone': provider.phone,
                    'rating': float(provider.rating),
                    'location': provider.location
                }
        
        # Add timestamps based on status
        if service_req.accepted_at:
            response['accepted_at'] = service_req.accepted_at.isoformat()
        if service_req.started_at:
            response['started_at'] = service_req.started_at.isoformat()
        if service_req.completed_at:
            response['completed_at'] = service_req.completed_at.isoformat()
        
        return jsonify(response), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to get job status'}), 500


@navigation_bp.route('/request/<int:request_id>/contact-provider', methods=['POST'])
@require_auth
def contact_provider(request_id):
    """Send message to provider"""
    try:
        data = request.get_json() or {}
        message = data.get('message')

        if not message or not isinstance(message, str):
            return jsonify({'error': 'Message is required'}), 400
        
        service_req = ServiceRequest.query.filter_by(
            id=request_id,
            user_id=g.user_id
        ).first()
        
        if not service_req:
            return jsonify({'error': 'Request not found'}), 404
        
        if not service_req.provider_id:
            return jsonify({'error': 'No provider assigned'}), 400

        provider = Provider.query.get(service_req.provider_id)
        if not provider:
            return jsonify({'error': 'Provider not found'}), 404

        # Persist via messaging blueprint if available
        sent = False
        try:
            from backend.models.message import Message
            msg = Message(
                sender_id=g.user_id,
                recipient_id=str(provider.user_id or provider.id),
                content=message,
                service_request_id=request_id,
            )
            db.session.add(msg)
            db.session.commit()
            sent = True
        except Exception:
            db.session.rollback()

        return jsonify({
            'message': 'Message sent to provider' if sent else 'Message queued (delivery pending)',
            'delivered': sent,
            'provider': {
                'company_name': provider.company_name,
                'phone': provider.phone
            }
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to send message'}), 500


@navigation_bp.route('/request/<int:request_id>/cancel', methods=['POST'])
@require_auth
def cancel_request(request_id):
    """Cancel a service request"""
    try:
        data = request.get_json() or {}
        reason = data.get('reason', 'Customer cancelled')
        
        service_req = ServiceRequest.query.filter_by(
            id=request_id,
            user_id=g.user_id
        ).first()
        
        if not service_req:
            return jsonify({'error': 'Request not found'}), 404
        
        if service_req.status in ['completed', 'cancelled']:
            return jsonify({'error': 'Cannot cancel completed or already cancelled request'}), 400
        
        # Check if job is in progress
        if service_req.status == 'in_progress':
            return jsonify({'error': 'Cannot cancel job in progress. Please contact provider.'}), 400
        
        # Cancel the request
        service_req.status = 'cancelled'
        service_req.cancellation_reason = reason
        db.session.commit()
        
        # Notify provider if assigned
        if service_req.provider_id:
            from backend.utils.notification_service import NotificationService
            provider = Provider.query.get(service_req.provider_id)
            if provider:
                NotificationService.notify_request_cancelled(provider, service_req, User.query.get(g.user_id))
        
        return jsonify({
            'message': 'Request cancelled successfully',
            'request': service_req.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to cancel request'}), 500


@navigation_bp.route('/my-requests', methods=['GET'])
@require_auth
def get_my_requests():
    """Get all user's service requests"""
    try:
        status = request.args.get('status', 'all')
        
        query = ServiceRequest.query.filter_by(user_id=g.user_id)
        
        if status != 'all':
            query = query.filter_by(status=status)
        
        requests = query.order_by(ServiceRequest.created_at.desc()).all()
        
        return jsonify({
            'requests': [req.to_dict() for req in requests]
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to fetch requests'}), 500


@navigation_bp.route('/providers/nearby', methods=['GET'])
@require_auth
def get_nearby_providers():
    """Get nearby available providers"""
    try:
        service_type = request.args.get('service_type')
        location = request.args.get('location')
        
        query = Provider.query.filter_by(is_active=True, is_available=True)
        
        if service_type:
            # Filter providers who offer this service
            providers = [p for p in query.all() if service_type in p.services]
        else:
            providers = query.all()
        
        # In production, implement actual distance calculation
        # For now, return all available providers
        
        return jsonify({
            'providers': [{
                'id': p.id,
                'company_name': p.company_name,
                'location': p.location,
                'services': p.services,
                'rating': float(p.rating),
                'total_reviews': p.total_reviews,
                'service_radius': p.service_radius
            } for p in providers]
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to fetch providers'}), 500
