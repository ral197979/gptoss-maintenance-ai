"""
Enhanced Provider Routes with Registration and Management
M-01 FIX: Migrated from non-canonical direct jwt.decode()/jwt.encode() to canonical
@require_auth decorator and jwt_utils.create_access_token(). Previously bypassed
token type enforcement, actor gate, and token blacklist check.
"""
from flask import Blueprint, request, jsonify, g
from backend.middleware.auth import require_auth
from datetime import datetime, timedelta
import logging
from backend.models import db
from backend.models.provider import Provider
from backend.models.service_request import ServiceRequest
from backend.models.user import User
from backend.utils.notification_service import NotificationService
from backend.utils.email_notifications import send_request_accepted_email
from backend.utils.jwt_utils import create_access_token

providers_enhanced_bp = Blueprint('providers_enhanced', __name__)
logger = logging.getLogger(__name__)

def _get_current_provider():
    """M-01 FIX: Load provider for the authenticated user via g.provider_id or user_id."""
    if getattr(g, 'provider_id', None):
        return Provider.query.get(g.provider_id)
    return Provider.query.filter_by(user_id=g.user_id).first()




@providers_enhanced_bp.route('/register', methods=['POST'])
def provider_register():
    """Register a new provider"""
    try:
        data = request.get_json() or {}
        
        # Validate required fields
        required_fields = ['email', 'password', 'company_name', 'phone', 
                          'location', 'services_offered']
        for field in required_fields:
            if not data.get(field):
                return jsonify({'error': f'{field} is required'}), 400
        
        # Check if provider already exists
        existing = Provider.query.filter_by(email=data['email']).first()
        if existing:
            return jsonify({'error': 'Email already registered'}), 409
        
        # Create provider — FIX-03: start inactive/unavailable pending admin approval
        provider = Provider(
            email=data['email'],
            company_name=data['company_name'],
            phone=data['phone'],
            location=data['location'],
            service_radius=data.get('service_radius', 25),
            business_license=data.get('business_license'),
            is_active=False,       # FIX-03: requires admin approval before going live
            is_available=False     # FIX-03: unavailable until approved
        )
        provider.set_password(data['password'])
        provider.services = data['services_offered']  # Uses property setter
        
        db.session.add(provider)
        db.session.commit()
        
        # Generate JWT token
        token = create_access_token(
            provider.id,
            provider.email,
            additional_claims={'actor': 'provider', 'provider_id': provider.id}
        )
        
        return jsonify({
            'message': 'Provider registered successfully. Your account is pending admin approval before you can accept jobs.',
            'status': 'pending_approval',
            'token': token,
            'provider': provider.to_dict()
        }), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Registration failed'}), 500


@providers_enhanced_bp.route('/login', methods=['POST'])
def provider_login():
    """Provider login"""
    try:
        data = request.get_json() or {}
        email = data.get('email')
        password = data.get('password')
        
        if not email or not password:
            return jsonify({'error': 'Email and password required'}), 400
        
        provider = Provider.query.filter_by(email=email).first()
        
        if not provider or not provider.check_password(password):
            return jsonify({'error': 'Invalid credentials'}), 401
        
        if not provider.is_active:
            return jsonify({'error': 'Account is inactive'}), 403
        
        # Generate JWT token using canonical jwt_utils (M-01 FIX: was raw jwt.encode)
        token = create_access_token(
            user_id=provider.user_id or provider.id,
            email=provider.email,
            additional_claims={'actor': 'provider', 'provider_id': provider.id}
        )
        
        # Update last login
        provider.record_login()
        
        return jsonify({
            'token': token,
            'provider': provider.to_dict()
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Login failed'}), 500


@providers_enhanced_bp.route('/dashboard', methods=['GET'])
@require_auth
def provider_dashboard():
    """Get provider dashboard data"""
    try:
        current_provider = _get_current_provider()
        if not current_provider:
            return jsonify({'error': 'Provider account not found'}), 403
        # Get statistics
        total_requests = ServiceRequest.query.filter_by(
            provider_id=current_provider.id
        ).count()
        
        active_requests = ServiceRequest.query.filter_by(
            provider_id=current_provider.id,
            status='in_progress'
        ).count()
        
        completed_requests = ServiceRequest.query.filter_by(
            provider_id=current_provider.id,
            status='completed'
        ).count()
        
        pending_requests = ServiceRequest.query.filter_by(
            status='pending'
        ).filter(
            ServiceRequest.service_type.in_(current_provider.services)
        ).count()
        
        # Calculate earnings (sum of completed requests)
        from sqlalchemy import func
        total_earnings = db.session.query(
            func.sum(ServiceRequest.total_price)
        ).filter_by(
            provider_id=current_provider.id,
            status='completed',
            payment_status='paid'
        ).scalar() or 0
        
        return jsonify({
            'provider': current_provider.to_dict(),
            'statistics': {
                'total_requests': total_requests,
                'active_requests': active_requests,
                'completed_requests': completed_requests,
                'pending_requests': pending_requests,
                'total_earnings': float(total_earnings),
                'rating': float(current_provider.rating),
                'total_reviews': current_provider.total_reviews
            }
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to fetch dashboard data'}), 500


@providers_enhanced_bp.route('/requests/available', methods=['GET'])
@require_auth
def get_available_requests():
    """Get available service requests for provider"""
    try:
        current_provider = _get_current_provider()
        if not current_provider:
            return jsonify({'error': 'Provider account not found'}), 403
        # Get pending requests matching provider's services
        requests = ServiceRequest.query.filter(
            ServiceRequest.status == 'pending',
            ServiceRequest.service_type.in_(current_provider.services)
        ).order_by(ServiceRequest.created_at.desc()).all()
        
        return jsonify({
            'requests': [r.to_dict() for r in requests]
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to fetch available requests'}), 500


@providers_enhanced_bp.route('/requests/<int:request_id>/accept', methods=['POST'])
@require_auth
def accept_request(request_id):
    """Accept a service request"""
    try:
        current_provider = _get_current_provider()
        if not current_provider:
            return jsonify({'error': 'Provider account not found'}), 403
        service_req = ServiceRequest.query.get(request_id)
        
        if not service_req:
            return jsonify({'error': 'Request not found'}), 404
        
        if service_req.status != 'pending':
            return jsonify({'error': 'Request is not available'}), 400
        
        if not current_provider.can_accept_request(service_req.service_type):
            return jsonify({'error': 'Cannot accept this request'}), 403
        
        # Accept the request
        service_req.mark_accepted(current_provider.id)
        
        # Send notification to user
        try:
            user = User.query.get(service_req.user_id)
            if user:
                NotificationService.notify_request_accepted(user, service_req, current_provider)
                # Also send email notification
                try:
                    send_request_accepted_email(user, service_req, current_provider)
                except Exception as e:
                    # Log email error but don't fail the request
                    logger.warning("Email notification failed: %s", e)
        except Exception as e:
            logger.warning("Notification failed: %s", e)
        
        return jsonify({
            'message': 'Request accepted successfully',
            'request': service_req.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to accept request'}), 500


@providers_enhanced_bp.route('/requests/<int:request_id>/decline', methods=['POST'])
@require_auth
def decline_request(request_id):
    """Decline a service request"""
    try:
        current_provider = _get_current_provider()
        if not current_provider:
            return jsonify({'error': 'Provider account not found'}), 403
        service_req = ServiceRequest.query.get(request_id)
        
        if not service_req:
            return jsonify({'error': 'Request not found'}), 404
        
        if service_req.provider_id != current_provider.id:
            return jsonify({'error': 'Not your request'}), 403
        
        if service_req.status not in ['pending', 'accepted']:
            return jsonify({'error': 'Cannot decline request in current status'}), 400
        
        # Reset provider assignment
        service_req.provider_id = None
        service_req.status = 'pending'
        db.session.commit()
        
        return jsonify({'message': 'Request declined'}), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to decline request'}), 500


@providers_enhanced_bp.route('/requests/<int:request_id>/start', methods=['POST'])
@require_auth
def start_request(request_id):
    """Mark request as started"""
    try:
        current_provider = _get_current_provider()
        if not current_provider:
            return jsonify({'error': 'Provider account not found'}), 403
        service_req = ServiceRequest.query.filter_by(
            id=request_id,
            provider_id=current_provider.id
        ).first()
        
        if not service_req:
            return jsonify({'error': 'Request not found'}), 404
        
        service_req.mark_in_progress()
        
        # Send notification to user
        try:
            user = User.query.get(service_req.user_id)
            if user:
                NotificationService.notify_request_in_progress(user, service_req, current_provider)
        except Exception as e:
            logger.warning("Notification failed: %s", e)
        
        return jsonify({
            'message': 'Request started',
            'request': service_req.to_dict()
        }), 200
        
    except ValueError as e:
        return jsonify({'error': 'Invalid request'}), 400
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to start request'}), 500


@providers_enhanced_bp.route('/requests/<int:request_id>/complete', methods=['POST'])
@require_auth
def complete_request(request_id):
    """Mark request as completed"""
    try:
        current_provider = _get_current_provider()
        if not current_provider:
            return jsonify({'error': 'Provider account not found'}), 403
        service_req = ServiceRequest.query.filter_by(
            id=request_id,
            provider_id=current_provider.id
        ).first()
        
        if not service_req:
            return jsonify({'error': 'Request not found'}), 404
        
        service_req.mark_completed()
        current_provider.total_jobs_completed += 1
        db.session.commit()

        # FIX-02: Trigger commission collection on every completed job
        try:
            from backend.utils.monetization_utils import CommissionCalculator
            CommissionCalculator.create_commission_record(service_req.id)
        except Exception as _comm_err:
            import logging
            logging.getLogger(__name__).warning(
                f"Commission record creation failed for request {service_req.id}: {_comm_err}"
            )
            # Non-fatal — job is already marked complete; commission can be backfilled
        
        # Send notification to user
        try:
            user = User.query.get(service_req.user_id)
            if user:
                NotificationService.notify_request_completed(user, service_req, current_provider)
                # Also send email notification
                try:
                    from backend.utils.email_notifications import send_service_completed_email
                    send_service_completed_email(user, service_req, current_provider)
                except Exception as e:
                    logger.warning("Email notification failed: %s", e)
        except Exception as e:
            logger.warning("Notification failed: %s", e)
        
        return jsonify({
            'message': 'Request completed',
            'request': service_req.to_dict()
        }), 200
        
    except ValueError as e:
        return jsonify({'error': 'Invalid request'}), 400
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to complete request'}), 500


@providers_enhanced_bp.route('/requests/my-jobs', methods=['GET'])
@require_auth
def get_my_jobs():
    """Get provider's assigned jobs"""
    try:
        current_provider = _get_current_provider()
        if not current_provider:
            return jsonify({'error': 'Provider account not found'}), 403
        status = request.args.get('status', 'all')
        
        query = ServiceRequest.query.filter_by(provider_id=current_provider.id)
        
        if status != 'all':
            query = query.filter_by(status=status)
        
        requests = query.order_by(ServiceRequest.created_at.desc()).all()
        
        return jsonify({
            'requests': [r.to_dict() for r in requests]
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to fetch jobs'}), 500


@providers_enhanced_bp.route('/profile', methods=['GET'])
@require_auth
def get_provider_profile():
    """Get provider profile"""
    current_provider = _get_current_provider()
    if not current_provider:
        return jsonify({'error': 'Provider account not found'}), 403
    return jsonify({'provider': current_provider.to_dict(include_sensitive=True)}), 200


@providers_enhanced_bp.route('/profile', methods=['PUT'])
@require_auth
def update_provider_profile():
    """Update provider profile"""
    try:
        current_provider = _get_current_provider()
        if not current_provider:
            return jsonify({'error': 'Provider account not found'}), 403
        data = request.get_json() or {}
        
        # Update allowed fields
        allowed_fields = ['company_name', 'phone', 'location', 'service_radius', 
                         'services_offered', 'business_license']
        
        for field in allowed_fields:
            if field in data:
                if field == 'services_offered':
                    current_provider.services = data[field]
                else:
                    setattr(current_provider, field, data[field])
        
        db.session.commit()
        
        return jsonify({
            'message': 'Profile updated successfully',
            'provider': current_provider.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Profile update failed'}), 500


@providers_enhanced_bp.route('/availability', methods=['POST'])
@require_auth
def toggle_availability():
    """Toggle provider availability"""
    try:
        current_provider = _get_current_provider()
        if not current_provider:
            return jsonify({'error': 'Provider account not found'}), 403
        data = request.get_json() or {}
        available = data.get('available', not current_provider.is_available)
        
        current_provider.set_availability(available)
        
        return jsonify({
            'message': f'Availability set to {"available" if available else "unavailable"}',
            'is_available': current_provider.is_available
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to update availability'}), 500


# ─── Stripe Connect Onboarding (FIX-06) ──────────────────────────────────────

@providers_enhanced_bp.route('/stripe-connect/onboard', methods=['POST'])
@providers_enhanced_bp.route('/stripe-connect', methods=['POST'])
@require_auth
def stripe_connect_onboard():
    """
    POST /api/providers/stripe-connect/onboard

    Creates a Stripe Connect account link so the provider can complete onboarding
    and receive payouts. Returns the Stripe account link URL for redirect.

    Requires: authenticated provider JWT
    """
    import stripe, os
    from backend.middleware.auth import require_auth

    stripe.api_key = os.getenv('STRIPE_SECRET_KEY')
    if not stripe.api_key:
        return jsonify({'error': 'Stripe is not configured on this server'}), 503

    try:
        current_provider = _get_current_provider()
        if not current_provider:
            return jsonify({'error': 'Provider account not found'}), 403

        # Create or retrieve Stripe Connect account
        if not current_provider.stripe_account_id:
            account = stripe.Account.create(
                type='express',
                country='PH',
                email=current_provider.email,
                capabilities={'transfers': {'requested': True}},
                business_profile={'product_description': 'SwiftFix home services provider'},
                metadata={'swiftfix_provider_id': str(current_provider.id)}
            )
            current_provider.stripe_account_id = account.id
            db.session.commit()
        else:
            account = stripe.Account.retrieve(current_provider.stripe_account_id)

        # Generate account onboarding link
        frontend_url = os.getenv('FRONTEND_BASE_URL', 'https://swiftfix.ph')
        link = stripe.AccountLink.create(
            account=account.id,
            refresh_url=f'{frontend_url}/provider-dashboard.html?stripe=refresh',
            return_url=f'{frontend_url}/provider-dashboard.html?stripe=success',
            type='account_onboarding',
        )

        return jsonify({
            'onboarding_url': link.url,
            'stripe_account_id': account.id,
            'charges_enabled': account.charges_enabled,
            'payouts_enabled': account.payouts_enabled,
            'details_submitted': account.details_submitted,
        }), 200

    except stripe.error.StripeError as e:
        return jsonify({'error': f'Stripe error: {e.user_message or "Payment failed"}'}), 400
    except Exception as e:
        return jsonify({'error': 'Connect onboarding failed'}), 500


@providers_enhanced_bp.route('/stripe-connect/status', methods=['GET'])
@require_auth
def stripe_connect_status():
    """GET /api/providers/stripe-connect/status — check payout readiness"""
    import stripe, os

    stripe.api_key = os.getenv('STRIPE_SECRET_KEY')

    try:
        current_provider = _get_current_provider()
        if not current_provider:
            return jsonify({'error': 'Provider account not found'}), 403

        if not current_provider.stripe_account_id:
            return jsonify({
                'connected': False,
                'payouts_enabled': False,
                'message': 'Stripe Connect not set up. POST /api/providers/stripe-connect/onboard to start.'
            }), 200

        if not stripe.api_key:
            return jsonify({'connected': True, 'stripe_account_id': current_provider.stripe_account_id,
                            'payouts_enabled': 'unknown (STRIPE_SECRET_KEY not set)'}), 200

        account = stripe.Account.retrieve(current_provider.stripe_account_id)
        return jsonify({
            'connected': True,
            'stripe_account_id': account.id,
            'charges_enabled': account.charges_enabled,
            'payouts_enabled': account.payouts_enabled,
            'details_submitted': account.details_submitted,
            'requirements': account.requirements.currently_due if account.requirements else [],
        }), 200

    except Exception as e:
        return jsonify({'error': 'Operation failed'}), 500
