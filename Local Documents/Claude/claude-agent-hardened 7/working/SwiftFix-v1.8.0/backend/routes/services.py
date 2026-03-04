"""
Service Routes
"""
from flask import Blueprint, request, jsonify, g
from backend.models import db
from backend.models.service_request import ServiceRequest
from backend.models.user import User
from backend.middleware.auth import require_auth
from backend.events.bus import publish
from backend.utils.validation import (
    validate_request, 
    ServiceRequestSchema,
    ServiceRequestUpdateSchema,
    RatingSchema,
    PaginationSchema
)
from backend.utils.errors import NotFoundError, ValidationError, ForbiddenError
from backend.extensions import limiter
from backend.app import cache  # ARCH-03: use app-level cache (init_app already called)

services_bp = Blueprint('services', __name__)


@services_bp.route('/', methods=['GET'])
@cache.cached(timeout=300)  # Cache for 5 minutes
def get_services():
    """Get all available services — 3 categories: home, personal, staffing"""
    services = {
        'currency': 'PHP',
        'total_count': 62,
        'home_services': [
            # ── Repair & Maintenance ──
            {'id': 'plumbing',          'name': 'Plumbing',           'price_range': '500-2500',   'icon': '🔧', 'category': 'home', 'subcategory': 'repair'},
            {'id': 'electrical',        'name': 'Electrical',         'price_range': '450-3000',   'icon': '⚡', 'category': 'home', 'subcategory': 'repair'},
            {'id': 'appliance-repair',  'name': 'Appliance Repair',   'price_range': '500-2300',   'icon': '🔌', 'category': 'home', 'subcategory': 'repair'},
            {'id': 'hvac',              'name': 'HVAC / Aircon',      'price_range': '650-4000',   'icon': '❄️', 'category': 'home', 'subcategory': 'repair'},
            {'id': 'roofing',           'name': 'Roofing',            'price_range': '950-6500',   'icon': '🏠', 'category': 'home', 'subcategory': 'repair'},
            {'id': 'welding',           'name': 'Welding & Metalwork','price_range': '650-3500',   'icon': '🔩', 'category': 'home', 'subcategory': 'repair'},
            {'id': 'carpentry',         'name': 'Carpentry',          'price_range': '750-4500',   'icon': '🪚', 'category': 'home', 'subcategory': 'repair'},
            {'id': 'glass-repair',      'name': 'Glass & Window Repair','price_range': '450-2500', 'icon': '🪟', 'category': 'home', 'subcategory': 'repair'},
            # ── Cleaning ──
            {'id': 'cleaning',          'name': 'House Cleaning',     'price_range': '400-2500',   'icon': '🧽', 'category': 'home', 'subcategory': 'cleaning'},
            {'id': 'deep-cleaning',     'name': 'Deep Cleaning',      'price_range': '800-4000',   'icon': '🫧', 'category': 'home', 'subcategory': 'cleaning'},
            {'id': 'carpet-cleaning',   'name': 'Carpet Cleaning',    'price_range': '500-2000',   'icon': '🧹', 'category': 'home', 'subcategory': 'cleaning'},
            {'id': 'sofa-cleaning',     'name': 'Sofa & Upholstery',  'price_range': '500-2500',   'icon': '🛋️', 'category': 'home', 'subcategory': 'cleaning'},
            {'id': 'post-construction', 'name': 'Post-Construction Cleaning','price_range':'1200-5000','icon':'🏗️','category':'home','subcategory':'cleaning'},
            {'id': 'disinfection',      'name': 'Disinfection Service','price_range': '800-3500',  'icon': '🦠', 'category': 'home', 'subcategory': 'cleaning'},
            # ── Outdoor & Garden ──
            {'id': 'landscaping',       'name': 'Landscaping',        'price_range': '650-4000',   'icon': '🌳', 'category': 'home', 'subcategory': 'outdoor'},
            {'id': 'pest-control',      'name': 'Pest Control',       'price_range': '650-2000',   'icon': '🛡️', 'category': 'home', 'subcategory': 'outdoor'},
            {'id': 'pool-maintenance',  'name': 'Pool Maintenance',   'price_range': '650-3000',   'icon': '🏊', 'category': 'home', 'subcategory': 'outdoor'},
            {'id': 'gutter-services',   'name': 'Gutter Services',    'price_range': '650-2500',   'icon': '🏠', 'category': 'home', 'subcategory': 'outdoor'},
            {'id': 'tree-trimming',     'name': 'Tree Trimming',      'price_range': '800-4000',   'icon': '🌿', 'category': 'home', 'subcategory': 'outdoor'},
            # ── Renovation & Installation ──
            {'id': 'painting',          'name': 'Painting',           'price_range': '950-4500',   'icon': '🎨', 'category': 'home', 'subcategory': 'renovation'},
            {'id': 'flooring',          'name': 'Flooring',           'price_range': '1500-6000',  'icon': '🪵', 'category': 'home', 'subcategory': 'renovation'},
            {'id': 'hardscaping',       'name': 'Hardscaping',        'price_range': '3000-11500', 'icon': '🪨', 'category': 'home', 'subcategory': 'renovation'},
            {'id': 'garage-renovation', 'name': 'Garage Renovation',  'price_range': '2000-7500',  'icon': '🚪', 'category': 'home', 'subcategory': 'renovation'},
            {'id': 'tiling',            'name': 'Tiling',             'price_range': '1200-5500',  'icon': '🟦', 'category': 'home', 'subcategory': 'renovation'},
            {'id': 'ceiling-work',      'name': 'Ceiling / Drywall',  'price_range': '1000-5000',  'icon': '🔨', 'category': 'home', 'subcategory': 'renovation'},
            {'id': 'solar-installation','name': 'Solar Installation',  'price_range': '3000-12500', 'icon': '☀️', 'category': 'home', 'subcategory': 'renovation'},
            {'id': 'home-automation',   'name': 'Home Automation',    'price_range': '950-5000',   'icon': '📱', 'category': 'home', 'subcategory': 'renovation'},
            {'id': 'cctv-installation', 'name': 'CCTV Installation',  'price_range': '2500-8000',  'icon': '📷', 'category': 'home', 'subcategory': 'renovation'},
            # ── Auto ──
            {'id': 'car-maintenance',   'name': 'Car Maintenance',    'price_range': '450-2500',   'icon': '🚗', 'category': 'home', 'subcategory': 'auto'},
            {'id': 'car-wash',          'name': 'Car Wash (At-Home)', 'price_range': '250-800',    'icon': '🚿', 'category': 'home', 'subcategory': 'auto'},
        ],
        'personal_services': [
            # ── Beauty ──
            {'id': 'haircut-home',      'name': 'Haircut (Home Visit)','price_range': '200-600',   'icon': '✂️', 'category': 'personal', 'subcategory': 'beauty'},
            {'id': 'hair-color',        'name': 'Hair Coloring',      'price_range': '500-2500',   'icon': '💈', 'category': 'personal', 'subcategory': 'beauty'},
            {'id': 'hair-treatment',    'name': 'Hair Treatment',     'price_range': '400-1800',   'icon': '💆', 'category': 'personal', 'subcategory': 'beauty'},
            {'id': 'manicure-pedicure', 'name': 'Manicure & Pedicure','price_range': '300-900',    'icon': '💅', 'category': 'personal', 'subcategory': 'beauty'},
            {'id': 'facial',            'name': 'Facial Treatment',   'price_range': '400-1500',   'icon': '🧖', 'category': 'personal', 'subcategory': 'beauty'},
            {'id': 'makeup',            'name': 'Makeup Artist',      'price_range': '800-3500',   'icon': '💄', 'category': 'personal', 'subcategory': 'beauty'},
            {'id': 'eyebrow-lash',      'name': 'Eyebrow & Lash',     'price_range': '350-1200',   'icon': '👁️', 'category': 'personal', 'subcategory': 'beauty'},
            {'id': 'waxing',            'name': 'Waxing',             'price_range': '300-1000',   'icon': '🪮', 'category': 'personal', 'subcategory': 'beauty'},
            # ── Wellness ──
            {'id': 'massage-swedish',   'name': 'Swedish Massage',    'price_range': '450-1200',   'icon': '💆', 'category': 'personal', 'subcategory': 'wellness'},
            {'id': 'massage-shiatsu',   'name': 'Shiatsu Massage',    'price_range': '450-1200',   'icon': '🤲', 'category': 'personal', 'subcategory': 'wellness'},
            {'id': 'massage-hilot',     'name': 'Hilot (Traditional)','price_range': '350-900',    'icon': '🌿', 'category': 'personal', 'subcategory': 'wellness'},
            {'id': 'massage-sports',    'name': 'Sports Massage',     'price_range': '500-1500',   'icon': '🏃', 'category': 'personal', 'subcategory': 'wellness'},
            {'id': 'foot-reflexology',  'name': 'Foot Reflexology',   'price_range': '300-800',    'icon': '🦶', 'category': 'personal', 'subcategory': 'wellness'},
            {'id': 'personal-training', 'name': 'Personal Training',  'price_range': '400-1200',   'icon': '🏋️', 'category': 'personal', 'subcategory': 'wellness'},
            {'id': 'yoga-instructor',   'name': 'Yoga Instructor',    'price_range': '400-1000',   'icon': '🧘', 'category': 'personal', 'subcategory': 'wellness'},
            {'id': 'diet-consultation', 'name': 'Nutrition Consultation','price_range':'500-1500',  'icon': '🥗', 'category': 'personal', 'subcategory': 'wellness'},
            # ── Household Help ──
            {'id': 'laundry-service',   'name': 'Laundry Service',    'price_range': '150-600',    'icon': '👕', 'category': 'personal', 'subcategory': 'household'},
            {'id': 'ironing',           'name': 'Ironing',            'price_range': '100-400',    'icon': '🧺', 'category': 'personal', 'subcategory': 'household'},
            {'id': 'cooking',           'name': 'Personal Cook',      'price_range': '500-2000',   'icon': '👨‍🍳', 'category': 'personal', 'subcategory': 'household'},
            {'id': 'grocery-shopping',  'name': 'Grocery Shopping',   'price_range': '150-500',    'icon': '🛒', 'category': 'personal', 'subcategory': 'household'},
            {'id': 'errand-running',    'name': 'Errand Running',     'price_range': '150-500',    'icon': '📦', 'category': 'personal', 'subcategory': 'household'},
            {'id': 'pet-grooming',      'name': 'Pet Grooming',       'price_range': '350-1500',   'icon': '🐾', 'category': 'personal', 'subcategory': 'household'},
            {'id': 'pet-sitting',       'name': 'Pet Sitting',        'price_range': '300-800',    'icon': '🐶', 'category': 'personal', 'subcategory': 'household'},
            # ── Tutoring & Skills ──
            {'id': 'tutoring-academic', 'name': 'Academic Tutoring',  'price_range': '300-800',    'icon': '📚', 'category': 'personal', 'subcategory': 'tutoring'},
            {'id': 'music-lessons',     'name': 'Music Lessons',      'price_range': '350-900',    'icon': '🎵', 'category': 'personal', 'subcategory': 'tutoring'},
            {'id': 'language-tutoring', 'name': 'Language Tutoring',  'price_range': '300-800',    'icon': '🗣️', 'category': 'personal', 'subcategory': 'tutoring'},
            {'id': 'computer-lessons',  'name': 'Computer Lessons',   'price_range': '300-700',    'icon': '💻', 'category': 'personal', 'subcategory': 'tutoring'},
        ],
        'staffing_services': [
            {'id': 'restaurant-staff',  'name': 'Restaurant Staff',   'rate_range': '14-28',  'icon': '🍽️', 'category': 'staffing'},
            {'id': 'event-staff',       'name': 'Event Staff',        'rate_range': '15-35',  'icon': '🎉', 'category': 'staffing'},
            {'id': 'healthcare-support','name': 'Healthcare Support',  'rate_range': '18-38',  'icon': '🏥', 'category': 'staffing'},
            {'id': 'elderly-care',      'name': 'Elderly Care',       'rate_range': '16-42',  'icon': '👵', 'category': 'staffing'},
            {'id': 'hotel-staff',       'name': 'Hotel Staff',        'rate_range': '14-32',  'icon': '🏨', 'category': 'staffing'},
            {'id': 'office-support',    'name': 'Office Support',     'rate_range': '14-28',  'icon': '💼', 'category': 'staffing'},
            {'id': 'childcare',         'name': 'Childcare',          'rate_range': '12-35',  'icon': '👶', 'category': 'staffing'},
            {'id': 'retail-staff',      'name': 'Retail Staff',       'rate_range': '13-25',  'icon': '🛍️', 'category': 'staffing'},
        ]
    }

    return jsonify({
        'success': True,
        'services': services
    }), 200


@services_bp.route('/requests', methods=['POST'])
@require_auth
@limiter.limit("20 per hour")
@validate_request(ServiceRequestSchema)
def create_service_request():
    """Create a new service request"""
    data = g.validated_data
    
    # Create service request
    service_request = ServiceRequest(
        service_type=data['service_type'],
        urgency=data['urgency'],
        total_price=data['total_price'],
        location=data['location'],
        user_id=g.user_id,
        notes=data.get('notes'),
        scheduled_time=data.get('scheduled_time'),
        latitude=data.get('latitude'),
        longitude=data.get('longitude'),
        asset_id=data.get('asset_id'),  # v25.7.0: link booking to asset
    )
    
    # Set tasks
    service_request.tasks = data['selected_tasks']
    
    try:
        service_request.save()

        # Emit domain event (v7.6.0)
        publish("service_request.created", {
            "request_id": service_request.id,
            "user_id": g.user_id,
            "service_type": service_request.service_type,
            "urgency": service_request.urgency,
            "location": service_request.location,
        })

        return jsonify({
            'success': True,
            'message': 'Service request created successfully',
            'request': service_request.to_dict()
        }), 201
        
    except Exception as e:
        db.session.rollback()
        raise ValidationError('Failed to create service request')


@services_bp.route('/requests', methods=['GET'])
@require_auth
def get_user_service_requests():
    """Get all service requests for current user"""
    # Parse pagination parameters
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    status = request.args.get('status')
    
    # Build query
    query = ServiceRequest.query.filter_by(user_id=g.user_id)
    
    # Filter by status if provided
    if status:
        query = query.filter_by(status=status)
    
    # Order by creation date (newest first)
    query = query.order_by(ServiceRequest.created_at.desc())
    
    # Paginate
    pagination = query.paginate(page=page, per_page=per_page, error_out=False)
    
    return jsonify({
        'success': True,
        'requests': [req.to_dict() for req in pagination.items],
        'pagination': {
            'page': pagination.page,
            'per_page': pagination.per_page,
            'total': pagination.total,
            'pages': pagination.pages,
            'has_next': pagination.has_next,
            'has_prev': pagination.has_prev
        }
    }), 200


@services_bp.route('/requests/<int:request_id>', methods=['GET'])
@require_auth
def get_service_request(request_id):
    """Get a specific service request"""
    service_request = ServiceRequest.query.get(request_id)
    
    if not service_request:
        raise NotFoundError('Service request not found')
    
    # Check ownership
    if service_request.user_id != g.user_id:
        raise ForbiddenError('Access denied')
    
    return jsonify({
        'success': True,
        'request': service_request.to_dict()
    }), 200


@services_bp.route('/requests/<int:request_id>', methods=['PUT'])
@require_auth
@validate_request(ServiceRequestUpdateSchema)
def update_service_request(request_id):
    """Update a service request"""
    service_request = ServiceRequest.query.get(request_id)
    
    if not service_request:
        raise NotFoundError('Service request not found')
    
    # Check ownership
    if service_request.user_id != g.user_id:
        raise ForbiddenError('Access denied')
    
    data = g.validated_data
    
    try:
        # Update allowed fields
        for key, value in data.items():
            if hasattr(service_request, key):
                setattr(service_request, key, value)
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Service request updated successfully',
            'request': service_request.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        raise ValidationError('Update failed')


@services_bp.route('/requests/<int:request_id>/cancel', methods=['POST'])
@require_auth
def cancel_service_request(request_id):
    """Cancel a service request and trigger Stripe refund if payment was collected (FIX-10)"""
    service_request = ServiceRequest.query.get(request_id)
    
    if not service_request:
        raise NotFoundError('Service request not found')
    
    # Check ownership
    if service_request.user_id != g.user_id:
        raise ForbiddenError('Access denied')
    
    data = request.get_json() or {}
    reason = data.get('reason')
    
    try:
        service_request.mark_cancelled(reason)

        # FIX-10: Trigger Stripe refund if payment was collected
        refund_info = None
        if service_request.payment_status == 'paid' and service_request.transaction_id:
            try:
                import stripe, os
                stripe.api_key = os.getenv('STRIPE_SECRET_KEY')
                if stripe.api_key:
                    refund = stripe.Refund.create(
                        payment_intent=service_request.transaction_id,
                        metadata={
                            'service_request_id': str(service_request.id),
                            'reason': reason or 'Customer cancelled',
                        }
                    )
                    service_request.payment_status = 'refunded'
                    db.session.commit()
                    refund_info = {'refund_id': refund.id, 'status': refund.status}
                else:
                    import logging
                    logging.getLogger(__name__).warning(
                        f'STRIPE_SECRET_KEY not set — refund for request {service_request.id} must be processed manually.'
                    )
            except Exception as _refund_err:
                import logging
                logging.getLogger(__name__).error(
                    f'Stripe refund failed for request {service_request.id}: {_refund_err}'
                )
                # Non-fatal — cancellation still recorded; finance team must process manually

        response = {
            'success': True,
            'message': 'Service request cancelled',
            'request': service_request.to_dict()
        }
        if refund_info:
            response['refund'] = refund_info
            response['message'] = 'Service request cancelled. Refund initiated — funds will appear within 3–5 business days.'

        return jsonify(response), 200
        
    except ValueError:
        raise ValidationError('Invalid input value')


@services_bp.route('/requests/<int:request_id>/rate', methods=['POST'])
@require_auth
@validate_request(RatingSchema)
def rate_service_request(request_id):
    """Add rating to completed service request"""
    service_request = ServiceRequest.query.get(request_id)
    
    if not service_request:
        raise NotFoundError('Service request not found')
    
    # Check ownership
    if service_request.user_id != g.user_id:
        raise ForbiddenError('Access denied')
    
    data = g.validated_data
    
    try:
        service_request.add_rating(data['rating'], data.get('review'))
        
        # Update provider rating if provider exists
        if service_request.provider:
            service_request.provider.update_rating(data['rating'])
        
        return jsonify({
            'success': True,
            'message': 'Rating added successfully',
            'request': service_request.to_dict()
        }), 200
        
    except ValueError:
        raise ValidationError('Invalid input value')


@services_bp.route('/requests/<int:request_id>', methods=['DELETE'])
@require_auth
def delete_service_request(request_id):
    """Delete a service request (only if pending)"""
    service_request = ServiceRequest.query.get(request_id)
    
    if not service_request:
        raise NotFoundError('Service request not found')
    
    # Check ownership
    if service_request.user_id != g.user_id:
        raise ForbiddenError('Access denied')
    
    # Only allow deletion of pending requests
    if service_request.status != 'pending':
        raise ValidationError('Only pending requests can be deleted')
    
    try:
        service_request.delete()
        
        return jsonify({
            'success': True,
            'message': 'Service request deleted successfully'
        }), 200
        
    except Exception as e:
        db.session.rollback()
        raise ValidationError('Deletion failed')


# ── A1: Personal Services catalog helpers (added v25.1.0) ──────────────────

# Flat lookup used by search & matching — built once at import time
_ALL_SERVICES = None

def _build_flat_service_list():
    """Return a flat list of all services across all categories."""
    global _ALL_SERVICES
    if _ALL_SERVICES is not None:
        return _ALL_SERVICES
    from flask import current_app
    try:
        with current_app.app_context():
            # Inline the catalog so we don't duplicate the route cache
            home = [
                {'id':'plumbing','name':'Plumbing','price_range':'500-2500','icon':'🔧','category':'home','subcategory':'repair'},
                {'id':'electrical','name':'Electrical','price_range':'450-3000','icon':'⚡','category':'home','subcategory':'repair'},
                {'id':'appliance-repair','name':'Appliance Repair','price_range':'500-2300','icon':'🔌','category':'home','subcategory':'repair'},
                {'id':'hvac','name':'HVAC / Aircon','price_range':'650-4000','icon':'❄️','category':'home','subcategory':'repair'},
                {'id':'roofing','name':'Roofing','price_range':'950-6500','icon':'🏠','category':'home','subcategory':'repair'},
                {'id':'welding','name':'Welding & Metalwork','price_range':'650-3500','icon':'🔩','category':'home','subcategory':'repair'},
                {'id':'carpentry','name':'Carpentry','price_range':'750-4500','icon':'🪚','category':'home','subcategory':'repair'},
                {'id':'glass-repair','name':'Glass & Window Repair','price_range':'450-2500','icon':'🪟','category':'home','subcategory':'repair'},
                {'id':'cleaning','name':'House Cleaning','price_range':'400-2500','icon':'🧽','category':'home','subcategory':'cleaning'},
                {'id':'deep-cleaning','name':'Deep Cleaning','price_range':'800-4000','icon':'🫧','category':'home','subcategory':'cleaning'},
                {'id':'carpet-cleaning','name':'Carpet Cleaning','price_range':'500-2000','icon':'🧹','category':'home','subcategory':'cleaning'},
                {'id':'sofa-cleaning','name':'Sofa & Upholstery','price_range':'500-2500','icon':'🛋️','category':'home','subcategory':'cleaning'},
                {'id':'post-construction','name':'Post-Construction Cleaning','price_range':'1200-5000','icon':'🏗️','category':'home','subcategory':'cleaning'},
                {'id':'disinfection','name':'Disinfection Service','price_range':'800-3500','icon':'🦠','category':'home','subcategory':'cleaning'},
                {'id':'landscaping','name':'Landscaping','price_range':'650-4000','icon':'🌳','category':'home','subcategory':'outdoor'},
                {'id':'pest-control','name':'Pest Control','price_range':'650-2000','icon':'🛡️','category':'home','subcategory':'outdoor'},
                {'id':'pool-maintenance','name':'Pool Maintenance','price_range':'650-3000','icon':'🏊','category':'home','subcategory':'outdoor'},
                {'id':'gutter-services','name':'Gutter Services','price_range':'650-2500','icon':'🏠','category':'home','subcategory':'outdoor'},
                {'id':'tree-trimming','name':'Tree Trimming','price_range':'800-4000','icon':'🌿','category':'home','subcategory':'outdoor'},
                {'id':'painting','name':'Painting','price_range':'950-4500','icon':'🎨','category':'home','subcategory':'renovation'},
                {'id':'flooring','name':'Flooring','price_range':'1500-6000','icon':'🪵','category':'home','subcategory':'renovation'},
                {'id':'hardscaping','name':'Hardscaping','price_range':'3000-11500','icon':'🪨','category':'home','subcategory':'renovation'},
                {'id':'garage-renovation','name':'Garage Renovation','price_range':'2000-7500','icon':'🚪','category':'home','subcategory':'renovation'},
                {'id':'tiling','name':'Tiling','price_range':'1200-5500','icon':'🟦','category':'home','subcategory':'renovation'},
                {'id':'ceiling-work','name':'Ceiling / Drywall','price_range':'1000-5000','icon':'🔨','category':'home','subcategory':'renovation'},
                {'id':'solar-installation','name':'Solar Installation','price_range':'3000-12500','icon':'☀️','category':'home','subcategory':'renovation'},
                {'id':'home-automation','name':'Home Automation','price_range':'950-5000','icon':'📱','category':'home','subcategory':'renovation'},
                {'id':'cctv-installation','name':'CCTV Installation','price_range':'2500-8000','icon':'📷','category':'home','subcategory':'renovation'},
                {'id':'car-maintenance','name':'Car Maintenance','price_range':'450-2500','icon':'🚗','category':'home','subcategory':'auto'},
                {'id':'car-wash','name':'Car Wash (At-Home)','price_range':'250-800','icon':'🚿','category':'home','subcategory':'auto'},
            ]
            personal = [
                {'id':'haircut-home','name':'Haircut (Home Visit)','price_range':'200-600','icon':'✂️','category':'personal','subcategory':'beauty'},
                {'id':'hair-color','name':'Hair Coloring','price_range':'500-2500','icon':'💈','category':'personal','subcategory':'beauty'},
                {'id':'hair-treatment','name':'Hair Treatment','price_range':'400-1800','icon':'💆','category':'personal','subcategory':'beauty'},
                {'id':'manicure-pedicure','name':'Manicure & Pedicure','price_range':'300-900','icon':'💅','category':'personal','subcategory':'beauty'},
                {'id':'facial','name':'Facial Treatment','price_range':'400-1500','icon':'🧖','category':'personal','subcategory':'beauty'},
                {'id':'makeup','name':'Makeup Artist','price_range':'800-3500','icon':'💄','category':'personal','subcategory':'beauty'},
                {'id':'eyebrow-lash','name':'Eyebrow & Lash','price_range':'350-1200','icon':'👁️','category':'personal','subcategory':'beauty'},
                {'id':'waxing','name':'Waxing','price_range':'300-1000','icon':'🪮','category':'personal','subcategory':'beauty'},
                {'id':'massage-swedish','name':'Swedish Massage','price_range':'450-1200','icon':'💆','category':'personal','subcategory':'wellness'},
                {'id':'massage-shiatsu','name':'Shiatsu Massage','price_range':'450-1200','icon':'🤲','category':'personal','subcategory':'wellness'},
                {'id':'massage-hilot','name':'Hilot (Traditional)','price_range':'350-900','icon':'🌿','category':'personal','subcategory':'wellness'},
                {'id':'massage-sports','name':'Sports Massage','price_range':'500-1500','icon':'🏃','category':'personal','subcategory':'wellness'},
                {'id':'foot-reflexology','name':'Foot Reflexology','price_range':'300-800','icon':'🦶','category':'personal','subcategory':'wellness'},
                {'id':'personal-training','name':'Personal Training','price_range':'400-1200','icon':'🏋️','category':'personal','subcategory':'wellness'},
                {'id':'yoga-instructor','name':'Yoga Instructor','price_range':'400-1000','icon':'🧘','category':'personal','subcategory':'wellness'},
                {'id':'diet-consultation','name':'Nutrition Consultation','price_range':'500-1500','icon':'🥗','category':'personal','subcategory':'wellness'},
                {'id':'laundry-service','name':'Laundry Service','price_range':'150-600','icon':'👕','category':'personal','subcategory':'household'},
                {'id':'ironing','name':'Ironing','price_range':'100-400','icon':'🧺','category':'personal','subcategory':'household'},
                {'id':'cooking','name':'Personal Cook','price_range':'500-2000','icon':'👨‍🍳','category':'personal','subcategory':'household'},
                {'id':'grocery-shopping','name':'Grocery Shopping','price_range':'150-500','icon':'🛒','category':'personal','subcategory':'household'},
                {'id':'errand-running','name':'Errand Running','price_range':'150-500','icon':'📦','category':'personal','subcategory':'household'},
                {'id':'pet-grooming','name':'Pet Grooming','price_range':'350-1500','icon':'🐾','category':'personal','subcategory':'household'},
                {'id':'pet-sitting','name':'Pet Sitting','price_range':'300-800','icon':'🐶','category':'personal','subcategory':'household'},
                {'id':'tutoring-academic','name':'Academic Tutoring','price_range':'300-800','icon':'📚','category':'personal','subcategory':'tutoring'},
                {'id':'music-lessons','name':'Music Lessons','price_range':'350-900','icon':'🎵','category':'personal','subcategory':'tutoring'},
                {'id':'language-tutoring','name':'Language Tutoring','price_range':'300-800','icon':'🗣️','category':'personal','subcategory':'tutoring'},
                {'id':'computer-lessons','name':'Computer Lessons','price_range':'300-700','icon':'💻','category':'personal','subcategory':'tutoring'},
            ]
            staffing = [
                {'id':'restaurant-staff','name':'Restaurant Staff','rate_range':'14-28','icon':'🍽️','category':'staffing'},
                {'id':'event-staff','name':'Event Staff','rate_range':'15-35','icon':'🎉','category':'staffing'},
                {'id':'healthcare-support','name':'Healthcare Support','rate_range':'18-38','icon':'🏥','category':'staffing'},
                {'id':'elderly-care','name':'Elderly Care','rate_range':'16-42','icon':'👵','category':'staffing'},
                {'id':'hotel-staff','name':'Hotel Staff','rate_range':'14-32','icon':'🏨','category':'staffing'},
                {'id':'office-support','name':'Office Support','rate_range':'14-28','icon':'💼','category':'staffing'},
                {'id':'childcare','name':'Childcare','rate_range':'12-35','icon':'👶','category':'staffing'},
                {'id':'retail-staff','name':'Retail Staff','rate_range':'13-25','icon':'🛍️','category':'staffing'},
            ]
            _ALL_SERVICES = home + personal + staffing
    except RuntimeError:
        # Outside app context (e.g., tests) — return empty
        return []
    return _ALL_SERVICES


@services_bp.route('/catalog/search', methods=['GET'])
@cache.cached(timeout=300, query_string=True)
def search_catalog():
    """
    Search / filter the service catalog.
    Query params:
      q          — keyword search (name)
      category   — home | personal | staffing
      subcategory — beauty | wellness | household | tutoring | repair | cleaning | outdoor | renovation | auto
    Returns flat list of matching service definitions (not bookings).
    """
    q = (request.args.get('q') or '').strip().lower()
    category = (request.args.get('category') or '').strip().lower()
    subcategory = (request.args.get('subcategory') or '').strip().lower()

    results = _build_flat_service_list()

    if category:
        results = [s for s in results if s.get('category') == category]
    if subcategory:
        results = [s for s in results if s.get('subcategory') == subcategory]
    if q:
        results = [s for s in results if q in s['name'].lower()]

    return jsonify({
        'success': True,
        'count': len(results),
        'results': results,
        'filters_applied': {
            'q': q or None,
            'category': category or None,
            'subcategory': subcategory or None,
        }
    }), 200


@services_bp.route('/catalog/<string:service_id>', methods=['GET'])
@cache.cached(timeout=300)
def get_service_by_id(service_id):
    """Return a single service definition by its ID slug."""
    flat = _build_flat_service_list()
    match = next((s for s in flat if s['id'] == service_id), None)
    if not match:
        raise NotFoundError(f'Service "{service_id}" not found')
    return jsonify({'success': True, 'service': match}), 200
