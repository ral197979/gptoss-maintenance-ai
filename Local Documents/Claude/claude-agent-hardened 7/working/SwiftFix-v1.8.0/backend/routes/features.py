"""
Routes for Additional Features: Favorites, Schedules, Notifications, Referrals
"""
from flask import Blueprint, request, jsonify
from functools import wraps
import secrets
from datetime import datetime, timedelta, date
import json
from backend.models import db
from backend.models.user import User
from backend.models.provider import Provider
from backend.models.additional_features import (
    FavoriteProvider, Schedule, Notification, Referral, PromotionalCode
)
from backend.middleware.auth import require_auth as _canonical_require_auth

features_bp = Blueprint('features', __name__)


# Use canonical require_auth from middleware — stores identity in g.user_id
from backend.middleware.auth import require_auth  # noqa: F811
from flask import g as _g

def _current_user_for_route():
    """Fetch User row from g.user_id populated by @require_auth."""
    uid = getattr(_g, 'user_id', None)
    if not uid:
        return None
    return User.query.get(uid)


# ============ FAVORITES ============

@features_bp.route('/favorites', methods=['GET'])
@require_auth
def get_favorites():
    """Get user's favorite providers"""
    try:
        favorites = FavoriteProvider.query.filter_by(user_id=_current_user_for_route().id).all()
        return jsonify({
            'favorites': [f.to_dict() for f in favorites]
        }), 200
    except Exception as e:
        return jsonify({'error': 'Failed to fetch favorites'}), 500


@features_bp.route('/favorites/<int:provider_id>', methods=['POST'])
@require_auth
def add_favorite(provider_id):
    """Add provider to favorites"""
    try:
        # Check if provider exists
        provider = Provider.query.get(provider_id)
        if not provider:
            return jsonify({'error': 'Provider not found'}), 404
        
        # Check if already favorited
        existing = FavoriteProvider.query.filter_by(
            user_id=_current_user_for_route().id,
            provider_id=provider_id
        ).first()
        
        if existing:
            return jsonify({'message': 'Already in favorites'}), 200
        
        # Add to favorites
        favorite = FavoriteProvider(
            user_id=_current_user_for_route().id,
            provider_id=provider_id
        )
        db.session.add(favorite)
        db.session.commit()
        
        return jsonify({
            'message': 'Added to favorites',
            'favorite': favorite.to_dict()
        }), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to add favorite'}), 500


@features_bp.route('/favorites/<int:provider_id>', methods=['DELETE'])
@require_auth
def remove_favorite(provider_id):
    """Remove provider from favorites"""
    try:
        favorite = FavoriteProvider.query.filter_by(
            user_id=_current_user_for_route().id,
            provider_id=provider_id
        ).first()
        
        if not favorite:
            return jsonify({'error': 'Not in favorites'}), 404
        
        db.session.delete(favorite)
        db.session.commit()
        
        return jsonify({'message': 'Removed from favorites'}), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to remove favorite'}), 500


# ============ SCHEDULES ============

@features_bp.route('/schedules', methods=['GET'])
@require_auth
def get_schedules():
    """Get user's recurring schedules"""
    try:
        schedules = Schedule.query.filter_by(
            user_id=_current_user_for_route().id,
            is_active=True
        ).order_by(Schedule.next_occurrence).all()
        
        return jsonify({
            'schedules': [s.to_dict() for s in schedules]
        }), 200
    except Exception as e:
        return jsonify({'error': 'Failed to fetch schedules'}), 500


@features_bp.route('/schedules', methods=['POST'])
@require_auth
def create_schedule():
    """Create a recurring schedule"""
    try:
        data = request.get_json() or {}
        
        # Validate required fields
        required = ['service_type', 'selected_tasks', 'frequency', 'start_date', 
                   'location', 'estimated_price']
        for field in required:
            if not data.get(field):
                return jsonify({'error': f'{field} is required'}), 400
        
        # Create schedule
        schedule = Schedule(
            user_id=_current_user_for_route().id,
            provider_id=data.get('provider_id'),
            service_type=data['service_type'],
            selected_tasks=json.dumps(data['selected_tasks']),
            frequency=data['frequency'],
            day_of_week=data.get('day_of_week'),
            day_of_month=data.get('day_of_month'),
            time_of_day=data.get('time_of_day'),
            start_date=datetime.fromisoformat(data['start_date']).date(),
            end_date=datetime.fromisoformat(data['end_date']).date() if data.get('end_date') else None,
            next_occurrence=datetime.fromisoformat(data['start_date']).date(),
            location=data['location'],
            estimated_price=data['estimated_price']
        )
        
        db.session.add(schedule)
        db.session.commit()
        
        return jsonify({
            'message': 'Schedule created successfully',
            'schedule': schedule.to_dict()
        }), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to create schedule'}), 500


@features_bp.route('/schedules/<int:schedule_id>', methods=['PUT'])
@require_auth
def update_schedule(schedule_id):
    """Update a schedule"""
    try:
        schedule = Schedule.query.filter_by(
            id=schedule_id,
            user_id=_current_user_for_route().id
        ).first()
        
        if not schedule:
            return jsonify({'error': 'Schedule not found'}), 404
        
        data = request.get_json() or {}
        
        # Update fields
        updateable = ['frequency', 'day_of_week', 'day_of_month', 'time_of_day',
                     'end_date', 'location', 'estimated_price', 'is_active']
        
        for field in updateable:
            if field in data:
                setattr(schedule, field, data[field])
        
        db.session.commit()
        
        return jsonify({
            'message': 'Schedule updated',
            'schedule': schedule.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to update schedule'}), 500


@features_bp.route('/schedules/<int:schedule_id>', methods=['DELETE'])
@require_auth
def delete_schedule(schedule_id):
    """Delete a schedule"""
    try:
        schedule = Schedule.query.filter_by(
            id=schedule_id,
            user_id=_current_user_for_route().id
        ).first()
        
        if not schedule:
            return jsonify({'error': 'Schedule not found'}), 404
        
        db.session.delete(schedule)
        db.session.commit()
        
        return jsonify({'message': 'Schedule deleted'}), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to delete schedule'}), 500


# ============ NOTIFICATIONS ============

@features_bp.route('/notifications', methods=['GET'])
@require_auth
def get_notifications():
    """Get user notifications"""
    try:
        unread_only = request.args.get('unread_only', 'false').lower() == 'true'
        try:
            limit = int(request.args.get('limit', 50))
        except (TypeError, ValueError):
            return jsonify({'error': 'limit must be an integer'}), 400
        
        query = Notification.query.filter_by(user_id=_current_user_for_route().id)
        
        if unread_only:
            query = query.filter_by(is_read=False)
        
        notifications = query.order_by(
            Notification.created_at.desc()
        ).limit(limit).all()
        
        return jsonify({
            'notifications': [n.to_dict() for n in notifications]
        }), 200
    except Exception as e:
        return jsonify({'error': 'Failed to fetch notifications'}), 500


@features_bp.route('/notifications/<int:notification_id>/read', methods=['POST'])
@require_auth
def mark_notification_read(notification_id):
    """Mark notification as read"""
    try:
        notification = Notification.query.filter_by(
            id=notification_id,
            user_id=_current_user_for_route().id
        ).first()
        
        if not notification:
            return jsonify({'error': 'Notification not found'}), 404
        
        notification.mark_as_read()
        
        return jsonify({'message': 'Notification marked as read'}), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to mark notification'}), 500


@features_bp.route('/notifications/mark-all-read', methods=['POST'])
@require_auth
def mark_all_notifications_read():
    """Mark all notifications as read"""
    try:
        Notification.query.filter_by(
            user_id=_current_user_for_route().id,
            is_read=False
        ).update({'is_read': True, 'read_at': datetime.utcnow()})
        
        db.session.commit()
        
        return jsonify({'message': 'All notifications marked as read'}), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to mark notifications'}), 500


@features_bp.route('/notifications/unread-count', methods=['GET'])
@require_auth
def get_unread_count():
    """Get unread notification count"""
    try:
        count = Notification.query.filter_by(
            user_id=_current_user_for_route().id,
            is_read=False
        ).count()
        
        return jsonify({'unread_count': count}), 200
    except Exception as e:
        return jsonify({'error': 'Failed to get count'}), 500


# ============ REFERRALS ============

@features_bp.route('/referrals/my-code', methods=['GET'])
@require_auth
def get_referral_code():
    """Get or create user's referral code"""
    try:
        # Check if user already has a referral
        referral = Referral.query.filter_by(referrer_id=_current_user_for_route().id).first()
        
        if not referral:
            # Generate unique code
            code = f"SF{secrets.token_hex(4).upper()}"
            
            # Create referral
            referral = Referral(
                referrer_id=_current_user_for_route().id,
                referral_code=code,
                referrer_reward=10.00,  # $10 for referrer
                referee_reward=10.00    # $10 for referee
            )
            db.session.add(referral)
            db.session.commit()
        
        return jsonify({
            'referral_code': referral.referral_code,
            'referrals_made': Referral.query.filter_by(
                referrer_id=_current_user_for_route().id,
                status='completed'
            ).count(),
            'total_rewards': float(referral.referrer_reward or 0) * Referral.query.filter_by(
                referrer_id=_current_user_for_route().id,
                status='completed',
                reward_claimed=True
            ).count()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to get referral code'}), 500


@features_bp.route('/referrals/validate/<code>', methods=['GET'])
def validate_referral_code(code):
    """Validate a referral code"""
    try:
        referral = Referral.query.filter_by(
            referral_code=code.upper(),
            status='pending'
        ).first()
        
        if not referral:
            return jsonify({'valid': False, 'message': 'Invalid referral code'}), 404
        
        return jsonify({
            'valid': True,
            'referee_reward': float(referral.referee_reward)
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to validate code'}), 500


# ============ PROMOTIONAL CODES ============

@features_bp.route('/promo-codes/validate/<code>', methods=['GET'])
@require_auth
def validate_promo_code(code):
    """Validate a promotional code"""
    try:
        promo = PromotionalCode.query.filter_by(code=code.upper()).first()
        
        if not promo:
            return jsonify({'valid': False, 'message': 'Invalid code'}), 404
        
        if not promo.is_valid():
            return jsonify({'valid': False, 'message': 'Code expired or limit reached'}), 400
        
        return jsonify({
            'valid': True,
            'promo': promo.to_dict()
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to validate code'}), 500
