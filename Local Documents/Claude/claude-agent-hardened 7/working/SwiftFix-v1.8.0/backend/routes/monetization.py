"""
Monetization Routes - Revenue Generation Endpoints
"""
from flask import Blueprint, request, jsonify, g
from functools import wraps
from datetime import datetime, timedelta
from decimal import Decimal
from sqlalchemy import func, desc
from backend.models import db
from backend.models.monetization import (
    ProviderSubscription, Commission, FeaturedListing, LeadFee,
    ServicePackage, UserMembership, BookingFee
)
from backend.models.provider import Provider
from backend.models.user import User
from backend.models.service_request import ServiceRequest
from backend.middleware.auth import require_auth as _canonical_require_auth
from backend.routes.providers_enhanced import _get_current_provider as get_current_provider
import stripe
import os

monetization_bp = Blueprint('monetization', __name__)


def _current_user_for_route():
    """Fetch the authenticated User from g.user_id set by @require_auth."""
    uid = getattr(g, 'user_id', None)
    if not uid:
        return None
    return User.query.get(uid)


# Stripe setup
stripe.api_key = os.getenv('STRIPE_SECRET_KEY')


def require_provider_auth(f):
    """Require provider authentication"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        provider = get_current_provider()
        if not provider:
            return jsonify({'error': 'Provider authentication required'}), 401
        return f(provider, *args, **kwargs)
    return decorated_function


def require_auth(f):
    """Require user authentication"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        user = _current_user_for_route()
        if not user:
            return jsonify({'error': 'Authentication required'}), 401
        return f(user, *args, **kwargs)
    return decorated_function


# ============ SUBSCRIPTION PLANS (PRICING CONFIG) ============

SUBSCRIPTION_PLANS = {
    # FIX-09: Prices converted to PHP (₱) — Philippine market.
    # Approximate conversion at ₱56/USD, rounded to clean local price points.
    'basic': {
        'name': 'Basic',
        'currency': 'PHP',
        'monthly': 0,
        'quarterly': 0,
        'yearly': 0,
        'features': {
            'max_service_types': 3,
            'monthly_leads': 10,
            'commission_rate': 15,  # 15% — competitive with market (was 20%, BIZ-03 fix)
            'featured_listings': False,
            'priority_support': False,
            'analytics': False,
            'review_responses': True,
            'profile_badge': None
        }
    },
    'pro': {
        'name': 'Pro',
        'currency': 'PHP',
        'monthly': 2799,      # was $49.99 → ₱2,799/mo
        'quarterly': 7499,    # 10% savings → ₱7,499/quarter
        'yearly': 27999,      # 17% savings → ₱27,999/yr
        'features': {
            'max_service_types': 10,
            'monthly_leads': 50,
            'commission_rate': 15,  # 15%
            'featured_listings': True,
            'priority_support': True,
            'analytics': True,
            'review_responses': True,
            'profile_badge': 'Pro'
        }
    },
    'premium': {
        'name': 'Premium',
        'currency': 'PHP',
        'monthly': 5599,      # was $99.99 → ₱5,599/mo
        'quarterly': 14999,   # 10% savings → ₱14,999/quarter
        'yearly': 54999,      # 17% savings → ₱54,999/yr
        'features': {
            'max_service_types': 'unlimited',
            'monthly_leads': 150,
            'commission_rate': 12,  # 12%
            'featured_listings': True,
            'priority_support': True,
            'analytics': True,
            'review_responses': True,
            'profile_badge': 'Premium'
        }
    },
    'enterprise': {
        'name': 'Enterprise',
        'currency': 'PHP',
        'monthly': 13999,     # was $249.99 → ₱13,999/mo
        'quarterly': 37999,   # 10% savings → ₱37,999/quarter
        'yearly': 139999,     # 17% savings → ₱139,999/yr
        'features': {
            'max_service_types': 'unlimited',
            'monthly_leads': 'unlimited',
            'commission_rate': 10,  # 10%
            'featured_listings': True,
            'priority_support': True,
            'analytics': True,
            'review_responses': True,
            'profile_badge': 'Enterprise',
            'dedicated_account_manager': True
        }
    }
}

MEMBERSHIP_TIERS = {
    'basic': {
        'name': 'Basic',
        'monthly': 0,
        'yearly': 0,
        'benefits': {
            'booking_fee_discount': 0,
            'service_discount': 0,
            'priority_booking': False,
            'concierge_service': False,
            'cancel_anytime': True
        }
    },
    'plus': {
        'name': 'SwiftFix Plus',
        'monthly': 9.99,
        'yearly': 99.99,  # 2 months free
        'benefits': {
            'booking_fee_discount': 50,  # 50% off booking fees
            'service_discount': 5,  # 5% off all services
            'priority_booking': True,
            'concierge_service': False,
            'cancel_anytime': True
        }
    },
    'premium': {
        'name': 'SwiftFix Premium',
        'monthly': 19.99,
        'yearly': 199.99,  # 2 months free
        'benefits': {
            'booking_fee_discount': 100,  # No booking fees
            'service_discount': 10,  # 10% off all services
            'priority_booking': True,
            'concierge_service': True,
            'cancel_anytime': True,
            'exclusive_providers': True
        }
    },
    'vip': {
        'name': 'SwiftFix VIP',
        'monthly': 49.99,
        'yearly': 499.99,  # 2 months free
        'benefits': {
            'booking_fee_discount': 100,  # No booking fees
            'service_discount': 20,  # 20% off all services
            'priority_booking': True,
            'concierge_service': True,
            'cancel_anytime': True,
            'exclusive_providers': True,
            'white_glove_service': True,
            'dedicated_support': True
        }
    }
}

LEAD_PRICING = {
    'standard': {
        'plumbing': 15.00,
        'electrical': 18.00,
        'hvac': 25.00,
        'roofing': 30.00,
        'default': 12.00
    },
    'premium': {
        'plumbing': 25.00,
        'electrical': 30.00,
        'hvac': 40.00,
        'roofing': 50.00,
        'default': 20.00
    },
    'guaranteed': {
        'plumbing': 40.00,
        'electrical': 45.00,
        'hvac': 60.00,
        'roofing': 75.00,
        'default': 35.00
    }
}


# ============ PROVIDER SUBSCRIPTIONS ============

@monetization_bp.route('/subscriptions/plans', methods=['GET'])
def get_subscription_plans():
    """Get available subscription plans"""
    return jsonify({
        'plans': SUBSCRIPTION_PLANS
    }), 200


@monetization_bp.route('/subscriptions/subscribe', methods=['POST'])
@require_provider_auth
def subscribe_to_plan(current_provider):
    """Subscribe provider to a plan"""
    try:
        data = request.get_json() or {}
        plan_type = data.get('plan_type')
        billing_cycle = data.get('billing_cycle', 'monthly')
        
        if plan_type not in SUBSCRIPTION_PLANS:
            return jsonify({'error': 'Invalid plan type'}), 400
        
        plan = SUBSCRIPTION_PLANS[plan_type]
        price = plan[billing_cycle]
        
        # Calculate end date
        if billing_cycle == 'monthly':
            end_date = datetime.utcnow() + timedelta(days=30)
            next_billing = end_date
        elif billing_cycle == 'quarterly':
            end_date = datetime.utcnow() + timedelta(days=90)
            next_billing = end_date
        else:  # yearly
            end_date = datetime.utcnow() + timedelta(days=365)
            next_billing = end_date
        
        # Create Stripe subscription if paid plan
        stripe_sub_id = None
        if price > 0:
            # Create subscription in Stripe
            try:
                stripe_subscription = stripe.Subscription.create(
                    customer=data.get('stripe_customer_id'),  # Provider should have this
                    items=[{'price': data.get('stripe_price_id')}],
                    metadata={
                        'provider_id': current_provider.id,
                        'plan_type': plan_type
                    }
                )
                stripe_sub_id = stripe_subscription.id
            except stripe.error.StripeError as e:
                return jsonify({'error': 'Payment failed'}), 400
        
        # Create subscription
        subscription = ProviderSubscription(
            provider_id=current_provider.id,
            plan_type=plan_type,
            status='active',
            billing_cycle=billing_cycle,
            price=price,
            start_date=datetime.utcnow(),
            end_date=end_date,
            next_billing_date=next_billing,
            features=plan['features'],
            stripe_subscription_id=stripe_sub_id,
            auto_renew=data.get('auto_renew', True)
        )
        
        db.session.add(subscription)
        db.session.commit()
        
        return jsonify({
            'message': 'Successfully subscribed',
            'subscription': subscription.to_dict()
        }), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Subscription failed'}), 500


@monetization_bp.route('/subscriptions/my-subscription', methods=['GET'])
@require_provider_auth
def get_my_subscription(current_provider):
    """Get provider's current subscription"""
    subscription = ProviderSubscription.query.filter_by(
        provider_id=current_provider.id,
        status='active'
    ).first()
    
    if not subscription:
        return jsonify({
            'subscription': None,
            'plan': SUBSCRIPTION_PLANS['basic']
        }), 200
    
    return jsonify({
        'subscription': subscription.to_dict()
    }), 200


@monetization_bp.route('/subscriptions/<int:sub_id>/cancel', methods=['POST'])
@require_provider_auth
def cancel_subscription(current_provider, sub_id):
    """Cancel a subscription"""
    try:
        subscription = ProviderSubscription.query.filter_by(
            id=sub_id,
            provider_id=current_provider.id
        ).first()
        
        if not subscription:
            return jsonify({'error': 'Subscription not found'}), 404
        
        data = request.get_json() or {}
        
        # Cancel in Stripe
        if subscription.stripe_subscription_id:
            try:
                stripe.Subscription.delete(subscription.stripe_subscription_id)
            except Exception:
                pass
        
        subscription.status = 'cancelled'
        subscription.cancelled_at = datetime.utcnow()
        subscription.cancellation_reason = data.get('reason')
        subscription.auto_renew = False
        
        db.session.commit()
        
        return jsonify({
            'message': 'Subscription cancelled',
            'subscription': subscription.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Cancellation failed'}), 500


# ============ FEATURED LISTINGS ============

FEATURED_LISTING_PRICES = {
    # FIX-09: Prices in PHP. Former USD amounts × 56, rounded to clean price points.
    'featured_top':     {'day': 2800, 'week': 16800, 'month': 56000},
    'featured_sidebar': {'day': 1700, 'week':  9999, 'month': 33600},
    'promoted':         {'day': 1100, 'week':  6700, 'month': 22400},
    'highlighted':      {'day':  560, 'week':  3360, 'month': 11200},
}


@monetization_bp.route('/featured/pricing', methods=['GET'])
def get_featured_pricing():
    """Get featured listing pricing"""
    return jsonify({
        'pricing': FEATURED_LISTING_PRICES
    }), 200


@monetization_bp.route('/featured/purchase', methods=['POST'])
@require_provider_auth
def purchase_featured_listing(current_provider):
    """Purchase a featured listing"""
    try:
        data = request.get_json() or {}
        
        listing_type = data.get('listing_type')
        duration = data.get('duration', 'week')  # day, week, month
        service_type = data.get('service_type')
        location = data.get('location')
        
        if listing_type not in FEATURED_LISTING_PRICES:
            return jsonify({'error': 'Invalid listing type'}), 400
        
        price = FEATURED_LISTING_PRICES[listing_type][duration]
        
        # Calculate dates
        if duration == 'day':
            end_date = datetime.utcnow() + timedelta(days=1)
        elif duration == 'week':
            end_date = datetime.utcnow() + timedelta(days=7)
        else:  # month
            end_date = datetime.utcnow() + timedelta(days=30)
        
        # Process payment via Stripe
        try:
            payment_intent = stripe.PaymentIntent.create(
                amount=int(price * 100),  # Convert to cents
                currency='php',  # FIX-09: PHP currency
                metadata={
                    'provider_id': current_provider.id,
                    'listing_type': listing_type,
                    'service_type': service_type
                }
            )
        except stripe.error.StripeError as e:
            return jsonify({'error': 'Payment failed'}), 400
        
        # Create featured listing
        listing = FeaturedListing(
            provider_id=current_provider.id,
            service_type=service_type,
            location=location,
            listing_type=listing_type,
            price_paid=price,
            start_date=datetime.utcnow(),
            end_date=end_date,
            status='active',
            stripe_payment_id=payment_intent.id
        )
        
        db.session.add(listing)
        db.session.commit()
        
        return jsonify({
            'message': 'Featured listing purchased',
            'listing': listing.to_dict(),
            'payment_intent_client_secret': payment_intent.client_secret
        }), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Purchase failed'}), 500


@monetization_bp.route('/featured/my-listings', methods=['GET'])
@require_provider_auth
def get_my_featured_listings(current_provider):
    """Get provider's featured listings"""
    listings = FeaturedListing.query.filter_by(
        provider_id=current_provider.id
    ).order_by(desc(FeaturedListing.created_at)).all()
    
    return jsonify({
        'listings': [l.to_dict() for l in listings]
    }), 200


@monetization_bp.route('/featured/<int:listing_id>/track', methods=['POST'])
@_canonical_require_auth
def track_featured_listing(listing_id):
    """Track impressions/clicks on featured listing"""
    try:
        listing = FeaturedListing.query.get(listing_id)
        if not listing:
            return jsonify({'error': 'Listing not found'}), 404
        
        data = request.get_json() or {}
        event_type = data.get('event_type')  # impression, click, conversion
        
        if event_type == 'impression':
            listing.impressions += 1
        elif event_type == 'click':
            listing.clicks += 1
        elif event_type == 'conversion':
            listing.conversions += 1
        
        db.session.commit()
        
        return jsonify({'message': 'Tracked'}), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Tracking failed'}), 500


# ============ LEAD FEES ============

@monetization_bp.route('/leads/pricing', methods=['GET'])
def get_lead_pricing():
    """Get lead pricing by service type"""
    return jsonify({
        'pricing': LEAD_PRICING
    }), 200


@monetization_bp.route('/leads/my-leads', methods=['GET'])
@require_provider_auth
def get_my_leads(current_provider):
    """Get provider's lead fees"""
    leads = LeadFee.query.filter_by(
        provider_id=current_provider.id
    ).order_by(desc(LeadFee.created_at)).limit(50).all()
    
    # Calculate statistics
    total_spent = sum(float(l.lead_price) for l in leads if not l.refunded)
    total_conversions = sum(1 for l in leads if l.service_completed)
    
    return jsonify({
        'leads': [l.to_dict() for l in leads],
        'statistics': {
            'total_leads': len(leads),
            'total_spent': total_spent,
            'total_conversions': total_conversions,
            'conversion_rate': (total_conversions / len(leads) * 100) if leads else 0
        }
    }), 200


# ============ SERVICE PACKAGES ============

@monetization_bp.route('/packages', methods=['GET'])
def get_service_packages():
    """Get available service packages"""
    packages = ServicePackage.query.filter_by(is_active=True).filter(
        (ServicePackage.valid_until == None) | 
        (ServicePackage.valid_until > datetime.utcnow())
    ).all()
    
    return jsonify({
        'packages': [p.to_dict() for p in packages]
    }), 200


@monetization_bp.route('/packages/<int:package_id>', methods=['GET'])
def get_package_details(package_id):
    """Get package details"""
    package = ServicePackage.query.get(package_id)
    if not package:
        return jsonify({'error': 'Package not found'}), 404
    
    return jsonify({
        'package': package.to_dict()
    }), 200


@monetization_bp.route('/packages/<int:package_id>/purchase', methods=['POST'])
@require_auth
def purchase_package(current_user, package_id):
    """Purchase a service package"""
    try:
        package = ServicePackage.query.get(package_id)
        if not package or not package.is_active:
            return jsonify({'error': 'Package not available'}), 404
        
        # Check availability
        if package.max_purchases and package.current_purchases >= package.max_purchases:
            return jsonify({'error': 'Package sold out'}), 400
        
        # Process payment via Stripe
        try:
            payment_intent = stripe.PaymentIntent.create(
                amount=int(float(package.package_price) * 100),
                currency='php',  # FIX-09: PHP currency
                metadata={
                    'user_id': current_user.id,
                    'package_id': package.id,
                    'type': 'package_purchase'
                }
            )
        except stripe.error.StripeError as e:
            return jsonify({'error': 'Payment failed'}), 400
        
        # Update purchase count
        package.current_purchases += 1
        db.session.commit()
        
        return jsonify({
            'message': 'Package purchased successfully',
            'package': package.to_dict(),
            'payment_intent_client_secret': payment_intent.client_secret
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Purchase failed'}), 500


# ============ USER MEMBERSHIPS ============

@monetization_bp.route('/memberships/tiers', methods=['GET'])
def get_membership_tiers():
    """Get available membership tiers"""
    return jsonify({
        'tiers': MEMBERSHIP_TIERS
    }), 200


@monetization_bp.route('/memberships/subscribe', methods=['POST'])
@require_auth
def subscribe_to_membership(current_user):
    """Subscribe user to membership"""
    try:
        data = request.get_json() or {}
        tier = data.get('tier')
        billing_cycle = data.get('billing_cycle', 'monthly')
        
        if tier not in MEMBERSHIP_TIERS:
            return jsonify({'error': 'Invalid tier'}), 400
        
        tier_info = MEMBERSHIP_TIERS[tier]
        price = tier_info[billing_cycle]
        
        # Calculate end date
        if billing_cycle == 'monthly':
            end_date = datetime.utcnow() + timedelta(days=30)
        else:  # yearly
            end_date = datetime.utcnow() + timedelta(days=365)
        
        # Create Stripe subscription
        stripe_sub_id = None
        if price > 0:
            try:
                stripe_subscription = stripe.Subscription.create(
                    customer=data.get('stripe_customer_id'),
                    items=[{'price': data.get('stripe_price_id')}],
                    metadata={
                        'user_id': current_user.id,
                        'tier': tier
                    }
                )
                stripe_sub_id = stripe_subscription.id
            except stripe.error.StripeError as e:
                return jsonify({'error': 'Payment failed'}), 400
        
        # Create membership
        membership = UserMembership(
            user_id=current_user.id,
            tier=tier,
            status='active',
            monthly_fee=price,
            billing_cycle=billing_cycle,
            start_date=datetime.utcnow(),
            end_date=end_date,
            next_billing_date=end_date,
            benefits=tier_info['benefits'],
            stripe_subscription_id=stripe_sub_id
        )
        
        db.session.add(membership)
        db.session.commit()
        
        return jsonify({
            'message': 'Membership activated',
            'membership': membership.to_dict()
        }), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Subscription failed'}), 500


@monetization_bp.route('/memberships/my-membership', methods=['GET'])
@require_auth
def get_my_membership(current_user):
    """Get user's current membership"""
    membership = UserMembership.query.filter_by(
        user_id=current_user.id,
        status='active'
    ).first()
    
    if not membership:
        return jsonify({
            'membership': None,
            'tier': MEMBERSHIP_TIERS['basic']
        }), 200
    
    return jsonify({
        'membership': membership.to_dict()
    }), 200



@monetization_bp.route('/memberships/<int:membership_id>/cancel', methods=['POST'])
@require_auth
def cancel_membership(current_user, membership_id):
    """Cancel a customer membership."""
    membership = UserMembership.query.filter_by(
        id=membership_id,
        user_id=current_user.id,
        status='active'
    ).first()
    if not membership:
        return jsonify({'error': 'Active membership not found'}), 404

    # Cancel in Stripe if applicable
    if getattr(membership, 'stripe_subscription_id', None):
        try:
            stripe.Subscription.modify(membership.stripe_subscription_id, cancel_at_period_end=True)
        except Exception:
            pass

    membership.status = 'cancelled'
    membership.auto_renew = False
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to cancel membership'}), 500
    return jsonify({'message': 'Membership cancelled. Benefits active until end of billing period.'}), 200


@monetization_bp.route('/subscriptions/<int:sub_id>/upgrade', methods=['POST'])
@require_provider_auth
def upgrade_subscription(current_provider, sub_id):
    """Upgrade or downgrade provider subscription plan."""
    data = request.get_json() or {}
    new_plan_type = data.get('plan_type')
    if new_plan_type not in SUBSCRIPTION_PLANS:
        return jsonify({'error': 'Invalid plan_type'}), 400

    sub = ProviderSubscription.query.filter_by(
        id=sub_id, provider_id=current_provider.id
    ).first()
    if not sub:
        return jsonify({'error': 'Subscription not found'}), 404

    old_plan = sub.plan_type
    plan = SUBSCRIPTION_PLANS[new_plan_type]
    billing_cycle = data.get('billing_cycle', sub.billing_cycle or 'monthly')
    price = plan[billing_cycle]

    sub.plan_type = new_plan_type
    sub.price = price
    sub.billing_cycle = billing_cycle
    sub.features = plan['features']
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to upgrade subscription'}), 500

    return jsonify({
        'message': f'Plan changed from {old_plan} to {new_plan_type}',
        'subscription': sub.to_dict()
    }), 200

# ============ COMMISSION TRACKING ============

@monetization_bp.route('/commissions/calculate', methods=['POST'])
def calculate_commission():
    """Calculate commission for a service (internal use)"""
    try:
        data = request.get_json() or {}
        if 'service_amount' not in data:
            return jsonify({'error': 'service_amount is required'}), 400
        try:
            service_amount = Decimal(str(data['service_amount']))
        except Exception:
            return jsonify({'error': 'service_amount must be a valid number'}), 400
        provider_id = data.get('provider_id')
        
        # Get provider's subscription to determine commission rate
        subscription = ProviderSubscription.query.filter_by(
            provider_id=provider_id,
            status='active'
        ).first()
        
        if subscription:
            commission_rate = Decimal(str(subscription.features.get('commission_rate', 15)))
        else:
            commission_rate = Decimal('15')  # Default for basic plan (BIZ-03 fix)
        
        commission_amount = service_amount * (commission_rate / 100)
        provider_payout = service_amount - commission_amount
        
        return jsonify({
            'service_amount': float(service_amount),
            'commission_rate': float(commission_rate),
            'commission_amount': float(commission_amount),
            'provider_payout': float(provider_payout)
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Calculation failed'}), 500


@monetization_bp.route('/commissions/provider', methods=['GET'])
@require_provider_auth
def get_provider_commissions(current_provider):
    """Get provider's commission history"""
    commissions = Commission.query.filter_by(
        provider_id=current_provider.id
    ).order_by(desc(Commission.created_at)).limit(50).all()
    
    # Calculate totals
    total_earned = sum(float(c.provider_payout) for c in commissions if c.status == 'paid_to_provider')
    total_pending = sum(float(c.provider_payout) for c in commissions if c.status in ['pending', 'collected'])
    
    return jsonify({
        'commissions': [c.to_dict() for c in commissions],
        'totals': {
            'total_earned': total_earned,
            'total_pending': total_pending
        }
    }), 200


# ============ ANALYTICS & REPORTS ============

@monetization_bp.route('/analytics/revenue', methods=['GET'])
def get_revenue_analytics():
    """Get platform revenue analytics — FIX-05: admin auth enforced"""
    from backend.routes.admin import require_admin_auth as _admin_auth

    # Inline admin auth check (can't use decorator on already-defined function;
    # using manual call pattern to honour the existing blueprint structure)
    try:
        from jose import jwt as _jwt, JWTError as _JWTError
        import hmac as _hmac
        import os as _os

        token = request.headers.get('Authorization', '').replace('Bearer ', '')
        if not token:
            return jsonify({'error': 'Admin authentication required'}), 401

        secret = _os.getenv('JWT_SECRET_KEY', _os.getenv('SECRET_KEY'))
        payload = _jwt.decode(token, secret, algorithms=['HS256'])
        if payload.get('type') != 'admin':
            return jsonify({'error': 'Admin access required'}), 403

        try:
            from backend.utils.token_blacklist import is_blacklisted
            if is_blacklisted(payload):
                return jsonify({'error': 'Token has been revoked'}), 401
        except Exception:
            pass
    except Exception:
        return jsonify({'error': 'Invalid or missing admin token'}), 401

    # FIX-05: Auth passed — proceed with analytics
    try:
        try:
            days = int(request.args.get('days', 30))
        except (TypeError, ValueError):
            return jsonify({'error': 'days must be an integer'}), 400

        # Commission revenue
        commission_revenue = db.session.query(
            func.sum(Commission.commission_amount)
        ).filter(
            Commission.status == 'collected',
            Commission.created_at >= datetime.utcnow() - timedelta(days=days)
        ).scalar() or 0
        
        # Subscription revenue
        subscription_revenue = db.session.query(
            func.sum(ProviderSubscription.price)
        ).filter(
            ProviderSubscription.status == 'active',
            ProviderSubscription.created_at >= datetime.utcnow() - timedelta(days=days)
        ).scalar() or 0
        
        # Featured listing revenue
        featured_revenue = db.session.query(
            func.sum(FeaturedListing.price_paid)
        ).filter(
            FeaturedListing.status == 'active',
            FeaturedListing.created_at >= datetime.utcnow() - timedelta(days=days)
        ).scalar() or 0
        
        # Lead fee revenue
        lead_revenue = db.session.query(
            func.sum(LeadFee.lead_price)
        ).filter(
            LeadFee.status == 'charged',
            LeadFee.created_at >= datetime.utcnow() - timedelta(days=days)
        ).scalar() or 0
        
        # Membership revenue
        membership_revenue = db.session.query(
            func.sum(UserMembership.monthly_fee)
        ).filter(
            UserMembership.status == 'active',
            UserMembership.created_at >= datetime.utcnow() - timedelta(days=days)
        ).scalar() or 0
        
        total_revenue = (
            float(commission_revenue) +
            float(subscription_revenue) +
            float(featured_revenue) +
            float(lead_revenue) +
            float(membership_revenue)
        )
        
        return jsonify({
            'period_days': days,
            'revenue_streams': {
                'commissions': float(commission_revenue),
                'subscriptions': float(subscription_revenue),
                'featured_listings': float(featured_revenue),
                'lead_fees': float(lead_revenue),
                'memberships': float(membership_revenue)
            },
            'total_revenue': total_revenue
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Analytics failed'}), 500
