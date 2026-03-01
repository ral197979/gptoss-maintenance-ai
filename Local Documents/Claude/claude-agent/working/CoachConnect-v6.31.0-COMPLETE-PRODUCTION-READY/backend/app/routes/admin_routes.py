"""
Admin Routes for CoachConnect v4.7.0
Complete admin panel functionality
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from functools import wraps
from datetime import datetime, timedelta
from sqlalchemy import func

from app.models.marketplace_models import db, User, Category, Booking, Transaction
from app.models.coach_models import CoachProfile
from app.models.payment_gateway import PaymentGateway
from app.services.analytics_service import analytics_service

admin_bp = Blueprint('admin', __name__, url_prefix='/api/v1/admin')


def admin_required(fn):
    """Decorator to require admin role"""
    @wraps(fn)
    @jwt_required()
    def wrapper(*args, **kwargs):
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403
            
        return fn(*args, **kwargs)
    return wrapper


# ===== DASHBOARD & ANALYTICS =====

@admin_bp.route('/dashboard', methods=['GET'])
@admin_required
def get_dashboard():
    """Get admin dashboard overview"""
    try:
        # Time ranges
        today = datetime.utcnow().date()
        week_ago = today - timedelta(days=7)
        month_ago = today - timedelta(days=30)
        
        # User stats
        total_users = User.query.count()
        new_users_week = User.query.filter(
            User.created_at >= week_ago
        ).count()
        
        # Coach stats
        total_coaches = CoachProfile.query.count()
        verified_coaches = CoachProfile.query.filter_by(
            is_verified=True
        ).count()
        
        # Booking stats
        total_bookings = Booking.query.count()
        pending_bookings = Booking.query.filter_by(
            status='pending'
        ).count()
        completed_bookings = Booking.query.filter_by(
            status='completed'
        ).count()
        
        # Revenue stats
        total_revenue = db.session.query(
            func.sum(Transaction.amount)
        ).filter_by(status='completed').scalar() or 0
        
        monthly_revenue = db.session.query(
            func.sum(Transaction.amount)
        ).filter(
            Transaction.status == 'completed',
            Transaction.created_at >= month_ago
        ).scalar() or 0
        
        # Categories
        total_categories = Category.query.count()
        
        # Payment gateways
        active_gateways = PaymentGateway.query.filter_by(
            is_active=True
        ).count()
        
        return jsonify({
            'success': True,
            'data': {
                'users': {
                    'total': total_users,
                    'new_this_week': new_users_week
                },
                'coaches': {
                    'total': total_coaches,
                    'verified': verified_coaches,
                    'pending_verification': total_coaches - verified_coaches
                },
                'bookings': {
                    'total': total_bookings,
                    'pending': pending_bookings,
                    'completed': completed_bookings
                },
                'revenue': {
                    'total': float(total_revenue),
                    'this_month': float(monthly_revenue)
                },
                'categories': {
                    'total': total_categories
                },
                'payment_gateways': {
                    'active': active_gateways
                }
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching dashboard: {str(e)}")
        return jsonify({'error': 'Failed to fetch dashboard data'}), 500


@admin_bp.route('/users', methods=['GET'])
@admin_required
def get_users():
    """Get all users with filters"""
    try:
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 20, type=int)
        role = request.args.get('role')
        search = request.args.get('search')
        
        query = User.query
        
        if role:
            query = query.filter_by(role=role)
            
        if search:
            query = query.filter(
                User.email.ilike(f'%{search}%') |
                User.username.ilike(f'%{search}%')
            )
        
        pagination = query.order_by(User.created_at.desc()).paginate(
            page=page, per_page=per_page, error_out=False
        )
        
        return jsonify({
            'success': True,
            'data': [user.to_dict() for user in pagination.items],
            'pagination': {
                'page': page,
                'per_page': per_page,
                'total': pagination.total,
                'pages': pagination.pages
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching users: {str(e)}")
        return jsonify({'error': 'Failed to fetch users'}), 500


@admin_bp.route('/coaches/pending', methods=['GET'])
@admin_required
def get_pending_coaches():
    """Get coaches pending verification"""
    try:
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 20, type=int)
        
        pagination = CoachProfile.query.filter_by(
            is_verified=False
        ).order_by(CoachProfile.created_at.desc()).paginate(
            page=page, per_page=per_page, error_out=False
        )
        
        return jsonify({
            'success': True,
            'data': [coach.to_dict() for coach in pagination.items],
            'pagination': {
                'page': page,
                'per_page': per_page,
                'total': pagination.total,
                'pages': pagination.pages
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching pending coaches: {str(e)}")
        return jsonify({'error': 'Failed to fetch pending coaches'}), 500


@admin_bp.route('/coaches/<coach_id>/verify', methods=['POST'])
@admin_required
def verify_coach(coach_id):
    """Verify coach profile"""
    try:
        coach = CoachProfile.query.get(coach_id)
        if not coach:
            return jsonify({'error': 'Coach not found'}), 404
            
        coach.is_verified = True
        coach.verified_at = datetime.utcnow()
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Coach verified successfully'
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error verifying coach: {str(e)}")
        return jsonify({'error': 'Failed to verify coach'}), 500
