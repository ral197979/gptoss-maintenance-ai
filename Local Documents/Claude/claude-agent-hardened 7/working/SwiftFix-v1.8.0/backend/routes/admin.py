"""
Admin Routes - Platform Management and Administration
H-NEW-01 FIX: require_admin_auth now checks the token blacklist so that
admin logout actually revokes tokens. SECRET_KEY read lazily at request
time (not module import time) to preserve C-04 deferred-read pattern.
"""
from flask import Blueprint, request, jsonify
from functools import wraps
from jose import jwt, JWTError
import os
import hmac
from backend.extensions import limiter
from datetime import datetime, timedelta
from sqlalchemy import func, desc, and_, or_
from backend.models import db
from backend.models.user import User
from backend.models.provider import Provider
from backend.models.service_request import ServiceRequest
from backend.models.payment import Payment
from backend.models.messaging import Message, Conversation
from backend.models.additional_features import (
    FavoriteProvider, Schedule, Notification, Referral, PromotionalCode
)
from backend.utils.notification_service import NotificationService
from backend.utils.admin_audit import audit_action

admin_bp = Blueprint('admin', __name__)

# H-NEW-01 FIX: SECRET_KEY is now read lazily inside _get_secret_key() so
# it is always fresh and never cached at module import time.
def _get_secret_key():
    return os.getenv('JWT_SECRET_KEY', os.getenv('SECRET_KEY'))

# C-04 FIX: Do NOT read env vars at module import time — that crashes the
# entire app (not just the admin blueprint) if vars are unset.
# Reads are now deferred to request time inside require_admin_auth() and
# the /login route so the app can still start in dev without these set.
def _get_admin_credentials():
    """Return (username, password) from env, or (None, None) if unconfigured."""
    return (
        os.environ.get('ADMIN_USERNAME'),
        os.environ.get('ADMIN_PASSWORD'),
    )


def require_admin_auth(f):
    """Require admin authentication.
    C-04: credentials read at request time (not module import time).
    H-NEW-01: token blacklist checked so admin logout revokes tokens.
    SEC: rate-limited to 30/min to prevent brute-force token enumeration."""
    @wraps(f)
    @limiter.limit("30 per minute")  # SEC: rate limit admin token verification
    def decorated_function(*args, **kwargs):
        admin_username, admin_password = _get_admin_credentials()
        if not admin_username or not admin_password:
            return jsonify({'error': 'Admin not configured on this server'}), 503

        try:
            token = request.headers.get('Authorization', '').replace('Bearer ', '')
            if not token:
                return jsonify({'error': 'Admin authentication required'}), 401

            secret = _get_secret_key()
            payload = jwt.decode(token, secret, algorithms=['HS256'])
            if payload.get('type') != 'admin':
                return jsonify({'error': 'Admin access required'}), 403

            # H-NEW-01 FIX: check blacklist so admin logout is a real security boundary
            try:
                from backend.utils.token_blacklist import is_blacklisted
                if is_blacklisted(payload):
                    return jsonify({'error': 'Token has been revoked'}), 401
            except Exception as _bl_err:
                import logging
                logging.getLogger(__name__).warning(f"Admin blacklist check failed: {_bl_err}")

            # OWN-02: expose admin identity to audit decorator
            from flask import g
            g.admin_username = payload.get('sub') or payload.get('username') or 'admin'
            g.admin_user     = g.admin_username

            return f(*args, **kwargs)
        except JWTError:
            return jsonify({'error': 'Invalid admin token'}), 401

    return decorated_function


@admin_bp.route('/login', methods=['POST'])
@limiter.limit("5 per hour")
def admin_login():
    """Admin login — rate-limited to 5 attempts/hour, constant-time comparison (SEC-01)"""
    try:
        data = request.get_json() or {}
        username = (data.get('username') or '').encode('utf-8')
        password = (data.get('password') or '').encode('utf-8')

        # C-04: Read credentials at request time (not module import time)
        _admin_user, _admin_pass = _get_admin_credentials()
        if not _admin_user or not _admin_pass:
            return jsonify({'error': 'Admin not configured on this server'}), 503

        # Constant-time comparison prevents timing-based enumeration
        username_ok = hmac.compare_digest(username, _admin_user.encode('utf-8'))
        password_ok = hmac.compare_digest(password, _admin_pass.encode('utf-8'))

        if username_ok and password_ok:
            token = jwt.encode({
                'type': 'admin',
                'username': data.get('username'),
                'exp': datetime.utcnow() + timedelta(hours=12)
            }, _get_secret_key(), algorithm='HS256')

            return jsonify({
                'token': token,
                'message': 'Admin login successful'
            }), 200
        else:
            return jsonify({'error': 'Invalid credentials'}), 401
    except Exception as e:
        return jsonify({'error': 'Login failed'}), 500


# ============ DASHBOARD & ANALYTICS ============

@admin_bp.route('/dashboard', methods=['GET'])
@require_admin_auth
def admin_dashboard():
    """Get admin dashboard overview"""
    try:
        # User statistics
        total_users = User.query.count()
        active_users = User.query.filter_by(is_active=True).count()
        new_users_today = User.query.filter(
            User.created_at >= datetime.utcnow().date()
        ).count()
        
        # Provider statistics
        total_providers = Provider.query.count()
        active_providers = Provider.query.filter_by(is_active=True).count()
        available_providers = Provider.query.filter_by(
            is_active=True,
            is_available=True
        ).count()
        
        # Request statistics
        total_requests = ServiceRequest.query.count()
        pending_requests = ServiceRequest.query.filter_by(status='pending').count()
        in_progress_requests = ServiceRequest.query.filter_by(status='in_progress').count()
        completed_requests = ServiceRequest.query.filter_by(status='completed').count()
        
        # Payment statistics
        total_payments = db.session.query(func.sum(Payment.amount)).filter_by(
            status='succeeded'
        ).scalar() or 0
        
        payments_today = db.session.query(func.sum(Payment.amount)).filter(
            Payment.status == 'succeeded',
            Payment.created_at >= datetime.utcnow().date()
        ).scalar() or 0
        
        # Messaging statistics
        total_messages = Message.query.count()
        total_conversations = Conversation.query.count()
        
        return jsonify({
            'users': {
                'total': total_users,
                'active': active_users,
                'new_today': new_users_today
            },
            'providers': {
                'total': total_providers,
                'active': active_providers,
                'available': available_providers
            },
            'requests': {
                'total': total_requests,
                'pending': pending_requests,
                'in_progress': in_progress_requests,
                'completed': completed_requests
            },
            'revenue': {
                'total': float(total_payments),
                'today': float(payments_today)
            },
            'messaging': {
                'total_messages': total_messages,
                'total_conversations': total_conversations
            }
        }), 200
    except Exception as e:
        return jsonify({'error': 'Failed to fetch dashboard data'}), 500


@admin_bp.route('/analytics/revenue', methods=['GET'])
@require_admin_auth
def revenue_analytics():
    """Get detailed revenue analytics"""
    try:
        try:
            days = min(int(request.args.get('days', 30)), 365)  # SEC: cap analytics lookback
        except (TypeError, ValueError):
            return jsonify({'error': 'days must be an integer'}), 400

        # Revenue by day
        revenue_by_day = db.session.query(
            func.date(Payment.created_at).label('date'),
            func.sum(Payment.amount).label('revenue'),
            func.count(Payment.id).label('transactions')
        ).filter(
            Payment.status == 'succeeded',
            Payment.created_at >= datetime.utcnow() - timedelta(days=days)
        ).group_by(func.date(Payment.created_at)).all()
        
        # Revenue by service type
        revenue_by_service = db.session.query(
            ServiceRequest.service_type,
            func.sum(ServiceRequest.total_price).label('revenue'),
            func.count(ServiceRequest.id).label('count')
        ).filter(
            ServiceRequest.payment_status == 'paid',
            ServiceRequest.created_at >= datetime.utcnow() - timedelta(days=days)
        ).group_by(ServiceRequest.service_type).all()
        
        return jsonify({
            'revenue_by_day': [
                {
                    'date': str(r.date),
                    'revenue': float(r.revenue),
                    'transactions': r.transactions
                }
                for r in revenue_by_day
            ],
            'revenue_by_service': [
                {
                    'service_type': r.service_type,
                    'revenue': float(r.revenue),
                    'count': r.count
                }
                for r in revenue_by_service
            ]
        }), 200
    except Exception as e:
        return jsonify({'error': 'Failed to fetch analytics'}), 500


# ============ USER MANAGEMENT ============

@admin_bp.route('/users', methods=['GET'])
@require_admin_auth
def get_all_users():
    """Get all users with pagination and filters"""
    try:
        try:
            page = int(request.args.get('page', 1))
            per_page = min(int(request.args.get('per_page', 50)), 100)  # SEC: cap page size
        except (TypeError, ValueError):
            return jsonify({'error': 'page and per_page must be integers'}), 400
        search = request.args.get('search', '')[:200]  # SEC: cap search length
        is_active = request.args.get('is_active')

        query = User.query

        if search:
            query = query.filter(
                or_(
                    User.email.ilike(f'%{search}%'),
                    User.full_name.ilike(f'%{search}%')
                )
            )
        
        if is_active is not None:
            query = query.filter_by(is_active=is_active == 'true')
        
        pagination = query.order_by(desc(User.created_at)).paginate(
            page=page, per_page=per_page, error_out=False
        )
        
        return jsonify({
            'users': [u.to_dict() for u in pagination.items],
            'total': pagination.total,
            'pages': pagination.pages,
            'current_page': page
        }), 200
    except Exception as e:
        return jsonify({'error': 'Failed to fetch users'}), 500


@admin_bp.route('/users/<int:user_id>', methods=['GET'])
@require_admin_auth
def get_user_details(user_id):
    """Get detailed user information"""
    try:
        user = User.query.get(user_id)
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        # Get user's requests
        requests = ServiceRequest.query.filter_by(user_id=user_id).all()
        
        # Get user's payments
        payments = Payment.query.filter_by(user_id=user_id).all()
        
        # Get user's messages
        message_count = Message.query.filter_by(sender_id=user_id, sender_type='user').count()
        
        return jsonify({
            'user': user.to_dict(),
            'statistics': {
                'total_requests': len(requests),
                'total_spent': sum(p.amount for p in payments if p.status == 'succeeded'),
                'messages_sent': message_count
            },
            'recent_requests': [r.to_dict() for r in requests[:10]],
            'recent_payments': [p.to_dict() for p in payments[:10]]
        }), 200
    except Exception as e:
        return jsonify({'error': 'Failed to fetch user details'}), 500


@admin_bp.route('/users/<int:user_id>/toggle-active', methods=['POST'])
@require_admin_auth
@audit_action("toggle_user_active", resource_type="user")
def toggle_user_active(user_id):
    """Activate or deactivate a user"""
    try:
        user = User.query.get(user_id)
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        user.is_active = not user.is_active
        db.session.commit()
        
        return jsonify({
            'message': f'User {"activated" if user.is_active else "deactivated"}',
            'is_active': user.is_active
        }), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to update user status'}), 500


# ============ PROVIDER MANAGEMENT ============

@admin_bp.route('/providers', methods=['GET'])
@require_admin_auth
def get_all_providers():
    """Get all providers with pagination and filters"""
    try:
        try:
            page = int(request.args.get('page', 1))
            per_page = min(int(request.args.get('per_page', 50)), 100)  # SEC: cap page size
        except (TypeError, ValueError):
            return jsonify({'error': 'page and per_page must be integers'}), 400
        search = request.args.get('search', '')[:200]  # SEC: cap search length
        is_active = request.args.get('is_active')

        query = Provider.query

        if search:
            query = query.filter(
                or_(
                    Provider.email.ilike(f'%{search}%'),
                    Provider.company_name.ilike(f'%{search}%')
                )
            )
        
        if is_active is not None:
            query = query.filter_by(is_active=is_active == 'true')
        
        pagination = query.order_by(desc(Provider.created_at)).paginate(
            page=page, per_page=per_page, error_out=False
        )
        
        return jsonify({
            'providers': [p.to_dict() for p in pagination.items],
            'total': pagination.total,
            'pages': pagination.pages,
            'current_page': page
        }), 200
    except Exception as e:
        return jsonify({'error': 'Failed to fetch providers'}), 500


@admin_bp.route('/providers/<int:provider_id>/toggle-active', methods=['POST'])
@require_admin_auth
def toggle_provider_active(provider_id):
    """Activate or deactivate a provider"""
    try:
        provider = Provider.query.get(provider_id)
        if not provider:
            return jsonify({'error': 'Provider not found'}), 404
        
        provider.is_active = not provider.is_active
        db.session.commit()
        
        return jsonify({
            'message': f'Provider {"activated" if provider.is_active else "deactivated"}',
            'is_active': provider.is_active
        }), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to update provider status'}), 500


# ============ SERVICE REQUEST MANAGEMENT ============

@admin_bp.route('/requests', methods=['GET'])
@require_admin_auth
def get_all_requests():
    """Get all service requests with filters"""
    try:
        try:
            page = int(request.args.get('page', 1))
            per_page = int(request.args.get('per_page', 50))
        except (TypeError, ValueError):
            return jsonify({'error': 'page and per_page must be integers'}), 400
        status = request.args.get('status')
        service_type = request.args.get('service_type')
        
        query = ServiceRequest.query
        
        if status:
            query = query.filter_by(status=status)
        
        if service_type:
            query = query.filter_by(service_type=service_type)
        
        pagination = query.order_by(desc(ServiceRequest.created_at)).paginate(
            page=page, per_page=per_page, error_out=False
        )
        
        return jsonify({
            'requests': [r.to_dict() for r in pagination.items],
            'total': pagination.total,
            'pages': pagination.pages,
            'current_page': page
        }), 200
    except Exception as e:
        return jsonify({'error': 'Failed to fetch requests'}), 500


# ============ PROMOTIONAL CODE MANAGEMENT ============

@admin_bp.route('/promo-codes', methods=['GET'])
@require_admin_auth
def get_promo_codes():
    """Get all promotional codes"""
    try:
        codes = PromotionalCode.query.order_by(desc(PromotionalCode.created_at)).all()
        return jsonify({
            'promo_codes': [c.to_dict() for c in codes]
        }), 200
    except Exception as e:
        return jsonify({'error': 'Failed to fetch promo codes'}), 500


@admin_bp.route('/promo-codes', methods=['POST'])
@require_admin_auth
def create_promo_code():
    """Create a new promotional code"""
    try:
        data = request.get_json() or {}

        for field in ('code', 'discount_type', 'discount_value'):
            if field not in data:
                return jsonify({'error': f'{field} is required'}), 400

        code = PromotionalCode(
            code=data['code'].upper(),
            discount_type=data['discount_type'],
            discount_value=data['discount_value'],
            max_uses=data.get('max_uses'),
            expiry_date=datetime.fromisoformat(data['expiry_date']) if data.get('expiry_date') else None,
            is_active=data.get('is_active', True)
        )
        
        db.session.add(code)
        db.session.commit()
        
        return jsonify({
            'message': 'Promo code created',
            'promo_code': code.to_dict()
        }), 201
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to create promo code'}), 500


@admin_bp.route('/promo-codes/<int:code_id>/toggle', methods=['POST'])
@require_admin_auth
def toggle_promo_code(code_id):
    """Activate or deactivate a promo code"""
    try:
        code = PromotionalCode.query.get(code_id)
        if not code:
            return jsonify({'error': 'Promo code not found'}), 404
        
        code.is_active = not code.is_active
        db.session.commit()
        
        return jsonify({
            'message': f'Promo code {"activated" if code.is_active else "deactivated"}',
            'promo_code': code.to_dict()
        }), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to update promo code'}), 500


# ============ NOTIFICATIONS ============

@admin_bp.route('/notifications/send', methods=['POST'])
@require_admin_auth
def send_admin_notification():
    """Send system notification to users"""
    try:
        data = request.get_json() or {}
        title = data.get('title')
        message = data.get('message')
        if not title or not message:
            return jsonify({'error': 'title and message are required'}), 400
        target = data.get('target', 'all')  # all, active, specific
        user_ids = data.get('user_ids', [])
        action_url = data.get('action_url')

        if target == 'all':
            user_ids = [u.id for u in User.query.all()]
        elif target == 'active':
            user_ids = [u.id for u in User.query.filter_by(is_active=True).all()]
        
        notifications = NotificationService.notify_system_announcement(
            user_ids=user_ids,
            title=title,
            message=message,
            action_url=action_url
        )
        
        return jsonify({
            'message': f'Sent {len(notifications)} notifications',
            'count': len(notifications)
        }), 200
    except Exception as e:
        return jsonify({'error': 'Failed to send notifications'}), 500


# ============ SYSTEM MAINTENANCE ============

@admin_bp.route('/maintenance/cleanup', methods=['POST'])
@require_admin_auth
def cleanup_old_data():
    """Cleanup old notifications and data"""
    try:
        try:
            days = int(request.args.get('days', 30))
        except (TypeError, ValueError):
            return jsonify({'error': 'days must be an integer'}), 400

        deleted_notifications = NotificationService.delete_old_notifications(days)
        
        return jsonify({
            'message': 'Cleanup completed',
            'deleted_notifications': deleted_notifications
        }), 200
    except Exception as e:
        return jsonify({'error': 'Cleanup failed'}), 500


@admin_bp.route('/stats/overview', methods=['GET'])
@require_admin_auth
def system_stats():
    """Get comprehensive system statistics"""
    try:
        stats = {
            'database': {
                'users': User.query.count(),
                'providers': Provider.query.count(),
                'requests': ServiceRequest.query.count(),
                'payments': Payment.query.count(),
                'messages': Message.query.count(),
                'notifications': Notification.query.count(),
            },
            'activity': {
                'requests_today': ServiceRequest.query.filter(
                    ServiceRequest.created_at >= datetime.utcnow().date()
                ).count(),
                'messages_today': Message.query.filter(
                    Message.created_at >= datetime.utcnow().date()
                ).count(),
                'active_providers': Provider.query.filter_by(
                    is_active=True, is_available=True
                ).count()
            }
        }
        
        return jsonify(stats), 200
    except Exception as e:
        return jsonify({'error': 'Failed to fetch stats'}), 500


# ============ PROVIDER APPROVAL QUEUE (FIX-03) ============

@admin_bp.route('/providers/pending', methods=['GET'])
@require_admin_auth
def get_pending_providers():
    """Get all providers awaiting approval (is_active=False)"""
    try:
        try:
            page     = int(request.args.get('page', 1))
            per_page = int(request.args.get('per_page', 50))
        except (TypeError, ValueError):
            return jsonify({'error': 'page and per_page must be integers'}), 400

        pagination = Provider.query.filter_by(is_active=False).order_by(
            desc(Provider.created_at)
        ).paginate(page=page, per_page=per_page, error_out=False)

        return jsonify({
            'providers': [p.to_dict() for p in pagination.items],
            'total': pagination.total,
            'pages': pagination.pages,
            'current_page': page
        }), 200
    except Exception as e:
        return jsonify({'error': 'Failed to fetch pending providers'}), 500


@admin_bp.route('/providers/<int:provider_id>/approve', methods=['POST'])
@require_admin_auth
@audit_action("approve_provider", resource_type="provider")  # SEC: audit trail for approvals
def approve_provider(provider_id):
    """Approve a provider — sets is_active=True and notifies them"""
    try:
        provider = Provider.query.get(provider_id)
        if not provider:
            return jsonify({'error': 'Provider not found'}), 404

        if provider.is_active:
            return jsonify({'message': 'Provider is already active', 'provider': provider.to_dict()}), 200

        provider.is_active    = True
        provider.is_available = True
        provider.approved_at  = datetime.utcnow()
        provider.approved_by  = getattr(g, 'admin_user', 'admin')
        db.session.commit()

        # Notify the provider
        try:
            NotificationService.send_notification(
                user_id=None,
                provider_id=provider.id,
                notification_type='account_approved',
                title='Account Approved!',
                message='Congratulations! Your SwiftFix provider account has been approved. You can now accept jobs.',
                action_url='/provider-dashboard.html'
            )
        except Exception:
            pass  # Notification failure is non-fatal

        return jsonify({
            'message': f'Provider {provider.company_name} approved and activated',
            'provider': provider.to_dict()
        }), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Approval failed'}), 500


@admin_bp.route('/providers/<int:provider_id>/reject', methods=['POST'])
@require_admin_auth
@audit_action("reject_provider", resource_type="provider")  # SEC: audit trail for rejections
def reject_provider(provider_id):
    """Reject a provider application with an optional reason"""
    try:
        provider = Provider.query.get(provider_id)
        if not provider:
            return jsonify({'error': 'Provider not found'}), 404

        data   = request.get_json() or {}
        reason = data.get('reason', 'Your application did not meet our current requirements.')

        # Keep is_active=False; mark with a rejection note if the model supports it
        # Notify the provider
        try:
            NotificationService.send_notification(
                user_id=None,
                provider_id=provider.id,
                notification_type='account_rejected',
                title='Application Update',
                message=f'We were unable to approve your application at this time. {reason}',
                action_url=None
            )
        except Exception:
            pass

        return jsonify({
            'message': f'Provider {provider.company_name} application rejected',
            'reason': reason
        }), 200
    except Exception as e:
        return jsonify({'error': 'Rejection failed'}), 500


@admin_bp.route('/providers/<int:provider_id>/suspend', methods=['POST'])
@require_admin_auth
@audit_action("suspend_provider", resource_type="provider")  # SEC: audit trail for suspensions
def suspend_provider(provider_id):
    """Suspend an active provider — cancels availability immediately"""
    try:
        provider = Provider.query.get(provider_id)
        if not provider:
            return jsonify({'error': 'Provider not found'}), 404

        data   = request.get_json() or {}
        reason = data.get('reason', 'Suspended by admin.')

        provider.is_active    = False
        provider.is_available = False
        db.session.commit()

        try:
            NotificationService.send_notification(
                user_id=None,
                provider_id=provider.id,
                notification_type='account_suspended',
                title='Account Suspended',
                message=f'Your provider account has been suspended. Reason: {reason}',
                action_url=None
            )
        except Exception:
            pass

        return jsonify({
            'message': f'Provider {provider.company_name} suspended',
            'provider': provider.to_dict()
        }), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Suspension failed'}), 500
