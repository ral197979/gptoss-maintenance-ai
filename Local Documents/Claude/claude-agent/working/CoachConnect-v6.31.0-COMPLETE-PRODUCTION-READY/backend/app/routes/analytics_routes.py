"""
Analytics API Routes - v6.10.0
Endpoints for revenue dashboard, client lifecycle, and performance analytics
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import date, datetime, timedelta

from app.models.marketplace_models import db, User
from app.services.revenue_analytics_service import RevenueAnalyticsService
from app.services.client_lifecycle_service import ClientLifecycleService

analytics_bp = Blueprint('analytics', __name__, url_prefix='/api/v1/analytics')


# Revenue Dashboard Endpoints

@analytics_bp.route('/revenue/dashboard', methods=['GET'])
@jwt_required()
def get_revenue_dashboard():
    """Get comprehensive revenue dashboard"""
    try:
        current_user_id = get_jwt_identity()
        
        # Parse date range (default: last 30 days)
        end_date = date.today()
        start_date = end_date - timedelta(days=30)
        
        if request.args.get('start_date'):
            start_date = date.fromisoformat(request.args.get('start_date'))
        if request.args.get('end_date'):
            end_date = date.fromisoformat(request.args.get('end_date'))
        
        dashboard = RevenueAnalyticsService.get_revenue_dashboard(
            coach_id=current_user_id,
            start_date=start_date,
            end_date=end_date
        )
        
        return jsonify({'success': True, 'data': dashboard}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting dashboard: {str(e)}")
        return jsonify({'error': 'Failed to get dashboard'}), 500


@analytics_bp.route('/revenue/by-specialty', methods=['GET'])
@jwt_required()
def get_revenue_by_specialty():
    """Get revenue breakdown by coaching specialty"""
    try:
        current_user_id = get_jwt_identity()
        
        end_date = date.today()
        start_date = end_date - timedelta(days=30)
        
        if request.args.get('start_date'):
            start_date = date.fromisoformat(request.args.get('start_date'))
        if request.args.get('end_date'):
            end_date = date.fromisoformat(request.args.get('end_date'))
        
        breakdown = RevenueAnalyticsService.get_revenue_by_specialty(
            coach_id=current_user_id,
            start_date=start_date,
            end_date=end_date
        )
        
        return jsonify({'success': True, 'data': breakdown}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting breakdown: {str(e)}")
        return jsonify({'error': 'Failed to get breakdown'}), 500


@analytics_bp.route('/revenue/top-clients', methods=['GET'])
@jwt_required()
def get_top_clients():
    """Get top clients by revenue"""
    try:
        current_user_id = get_jwt_identity()
        
        end_date = date.today()
        start_date = end_date - timedelta(days=30)
        limit = request.args.get('limit', 10, type=int)
        
        if request.args.get('start_date'):
            start_date = date.fromisoformat(request.args.get('start_date'))
        if request.args.get('end_date'):
            end_date = date.fromisoformat(request.args.get('end_date'))
        
        top_clients = RevenueAnalyticsService.get_top_clients_by_revenue(
            coach_id=current_user_id,
            start_date=start_date,
            end_date=end_date,
            limit=limit
        )
        
        return jsonify({'success': True, 'data': top_clients}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting top clients: {str(e)}")
        return jsonify({'error': 'Failed to get top clients'}), 500


# Client Lifecycle Endpoints

@analytics_bp.route('/lifecycle/metrics/<int:client_id>', methods=['GET'])
@jwt_required()
def get_client_lifecycle_metrics(client_id):
    """Get lifecycle metrics for a specific client"""
    try:
        current_user_id = get_jwt_identity()
        
        metric = ClientLifecycleService.update_client_lifecycle(
            coach_id=current_user_id,
            client_id=client_id
        )
        
        if not metric:
            return jsonify({'error': 'No data available'}), 404
        
        return jsonify({'success': True, 'data': metric.to_dict()}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting lifecycle: {str(e)}")
        return jsonify({'error': 'Failed to get lifecycle metrics'}), 500


@analytics_bp.route('/lifecycle/acquisition-funnel', methods=['GET'])
@jwt_required()
def get_acquisition_funnel():
    """Get client acquisition funnel metrics"""
    try:
        current_user_id = get_jwt_identity()
        
        end_date = date.today()
        start_date = end_date - timedelta(days=30)
        
        if request.args.get('start_date'):
            start_date = date.fromisoformat(request.args.get('start_date'))
        if request.args.get('end_date'):
            end_date = date.fromisoformat(request.args.get('end_date'))
        
        funnel = ClientLifecycleService.get_acquisition_funnel(
            coach_id=current_user_id,
            start_date=start_date,
            end_date=end_date
        )
        
        return jsonify({'success': True, 'data': funnel}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting funnel: {str(e)}")
        return jsonify({'error': 'Failed to get funnel'}), 500


@analytics_bp.route('/lifecycle/retention', methods=['GET'])
@jwt_required()
def get_retention_metrics():
    """Get overall retention metrics"""
    try:
        current_user_id = get_jwt_identity()
        
        metrics = ClientLifecycleService.get_retention_metrics(
            coach_id=current_user_id
        )
        
        return jsonify({'success': True, 'data': metrics}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting retention: {str(e)}")
        return jsonify({'error': 'Failed to get retention'}), 500


@analytics_bp.route('/lifecycle/high-risk-clients', methods=['GET'])
@jwt_required()
def get_high_risk_clients():
    """Get clients at high risk of churning"""
    try:
        current_user_id = get_jwt_identity()
        risk_threshold = request.args.get('threshold', 0.7, type=float)
        
        high_risk = ClientLifecycleService.get_high_risk_clients(
            coach_id=current_user_id,
            risk_threshold=risk_threshold
        )
        
        return jsonify({'success': True, 'data': high_risk}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting high risk: {str(e)}")
        return jsonify({'error': 'Failed to get high risk clients'}), 500


# Calculation Triggers

@analytics_bp.route('/calculate/daily-metrics', methods=['POST'])
@jwt_required()
def calculate_daily_metrics():
    """Trigger daily metrics calculation"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json() or {}
        
        metric_date = date.today()
        if data.get('date'):
            metric_date = date.fromisoformat(data['date'])
        
        metric = RevenueAnalyticsService.calculate_daily_metrics(
            coach_id=current_user_id,
            metric_date=metric_date
        )
        
        return jsonify({'success': True, 'data': metric.to_dict()}), 200
    except Exception as e:
        current_app.logger.error(f"Error calculating metrics: {str(e)}")
        return jsonify({'error': 'Failed to calculate metrics'}), 500


@analytics_bp.route('/calculate/lifecycle/<int:client_id>', methods=['POST'])
@jwt_required()
def update_client_lifecycle(client_id):
    """Update lifecycle metrics for a client"""
    try:
        current_user_id = get_jwt_identity()
        
        metric = ClientLifecycleService.update_client_lifecycle(
            coach_id=current_user_id,
            client_id=client_id
        )
        
        if not metric:
            return jsonify({'error': 'No bookings found'}), 404
        
        return jsonify({'success': True, 'data': metric.to_dict()}), 200
    except Exception as e:
        current_app.logger.error(f"Error updating lifecycle: {str(e)}")
        return jsonify({'error': 'Failed to update lifecycle'}), 500
