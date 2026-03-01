"""
API Usage Dashboard Routes - v6.6.0
Real-time usage metrics, analytics, and cost projections per tenant
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import datetime, timedelta
from sqlalchemy import func
from decimal import Decimal

from app.models.marketplace_models import db, User
from app.models.api_key import APIKey
from app.models.api_usage import APIUsage
from app.models.api_overage import APIOverage, OverageBillingService

usage_dashboard_bp = Blueprint('usage_dashboard', __name__, url_prefix='/api/v1/usage')


@usage_dashboard_bp.route('/dashboard', methods=['GET'])
@jwt_required()
def get_dashboard():
    """Get comprehensive usage dashboard data"""
    try:
        current_user_id = get_jwt_identity()
        
        # Get user's API keys
        api_keys = APIKey.query.filter_by(user_id=current_user_id).all()
        
        if not api_keys:
            return jsonify({
                'success': True,
                'data': {
                    'has_api_key': False,
                    'message': 'No API keys found. Create one to get started.'
                }
            }), 200
        
        # Calculate current period
        now = datetime.utcnow()
        period_start = datetime(now.year, now.month, 1)
        
        dashboard_data = {
            'has_api_key': True,
            'current_period': {
                'start': period_start.isoformat(),
                'end': datetime(now.year, now.month + 1 if now.month < 12 else 1, 1).isoformat()
            },
            'api_keys': [],
            'summary': {
                'total_requests': 0,
                'total_quota': 0,
                'total_overage': 0,
                'total_cost': Decimal('0'),
                'utilization_percent': 0
            }
        }
        
        for api_key in api_keys:
            # Get current overage info
            overage = APIOverage.query.filter_by(
                api_key_id=api_key.id,
                period_start=period_start
            ).first()
            
            if overage:
                key_data = {
                    'id': api_key.id,
                    'name': api_key.name,
                    'tier': api_key.tier,
                    'usage': overage.to_dict()
                }
                dashboard_data['api_keys'].append(key_data)
                
                # Update summary
                dashboard_data['summary']['total_requests'] += overage.total_requests
                dashboard_data['summary']['total_quota'] += overage.base_quota
                dashboard_data['summary']['total_overage'] += overage.overage_requests
                dashboard_data['summary']['total_cost'] += overage.overage_amount
            else:
                # No usage yet this period
                dashboard_data['api_keys'].append({
                    'id': api_key.id,
                    'name': api_key.name,
                    'tier': api_key.tier,
                    'usage': {
                        'total_requests': 0,
                        'base_quota': api_key.monthly_quota,
                        'overage_requests': 0,
                        'overage_amount': 0,
                        'utilization_percent': 0
                    }
                })
                dashboard_data['summary']['total_quota'] += api_key.monthly_quota
        
        # Calculate summary utilization
        if dashboard_data['summary']['total_quota'] > 0:
            dashboard_data['summary']['utilization_percent'] = round(
                (dashboard_data['summary']['total_requests'] / dashboard_data['summary']['total_quota'] * 100), 2
            )
        
        # Convert Decimal to float for JSON
        dashboard_data['summary']['total_cost'] = float(dashboard_data['summary']['total_cost'])
        
        return jsonify({
            'success': True,
            'data': dashboard_data
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching usage dashboard: {str(e)}")
        return jsonify({'error': 'Failed to fetch dashboard data'}), 500


@usage_dashboard_bp.route('/analytics', methods=['GET'])
@jwt_required()
def get_analytics():
    """Get detailed analytics and usage patterns"""
    try:
        current_user_id = get_jwt_identity()
        api_key_id = request.args.get('api_key_id', type=int)
        days = request.args.get('days', 30, type=int)
        
        if not api_key_id:
            return jsonify({'error': 'api_key_id required'}), 400
        
        # Verify ownership
        api_key = APIKey.query.filter_by(id=api_key_id, user_id=current_user_id).first()
        if not api_key:
            return jsonify({'error': 'API key not found'}), 404
        
        # Get usage data for the period
        start_date = datetime.utcnow() - timedelta(days=days)
        
        usage_records = APIUsage.query.filter(
            APIUsage.api_key_id == api_key_id,
            APIUsage.created_at >= start_date
        ).all()
        
        # Group by endpoint
        endpoint_stats = {}
        daily_stats = {}
        
        for record in usage_records:
            # Endpoint breakdown
            endpoint = record.endpoint or 'unknown'
            if endpoint not in endpoint_stats:
                endpoint_stats[endpoint] = {
                    'count': 0,
                    'avg_response_time': 0,
                    'errors': 0
                }
            endpoint_stats[endpoint]['count'] += 1
            
            # Daily breakdown
            date_key = record.created_at.strftime('%Y-%m-%d')
            if date_key not in daily_stats:
                daily_stats[date_key] = 0
            daily_stats[date_key] += 1
        
        # Sort daily stats
        daily_usage = [{'date': k, 'requests': v} for k, v in sorted(daily_stats.items())]
        
        # Top endpoints
        top_endpoints = sorted(
            [{'endpoint': k, **v} for k, v in endpoint_stats.items()],
            key=lambda x: x['count'],
            reverse=True
        )[:10]
        
        analytics_data = {
            'api_key': {
                'id': api_key.id,
                'name': api_key.name,
                'tier': api_key.tier
            },
            'period': {
                'start': start_date.isoformat(),
                'end': datetime.utcnow().isoformat(),
                'days': days
            },
            'total_requests': len(usage_records),
            'daily_usage': daily_usage,
            'top_endpoints': top_endpoints,
            'endpoint_count': len(endpoint_stats)
        }
        
        return jsonify({
            'success': True,
            'data': analytics_data
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching analytics: {str(e)}")
        return jsonify({'error': 'Failed to fetch analytics'}), 500


@usage_dashboard_bp.route('/projections', methods=['GET'])
@jwt_required()
def get_cost_projections():
    """Calculate projected costs for current month"""
    try:
        current_user_id = get_jwt_identity()
        api_key_id = request.args.get('api_key_id', type=int)
        
        if not api_key_id:
            return jsonify({'error': 'api_key_id required'}), 400
        
        # Verify ownership
        api_key = APIKey.query.filter_by(id=api_key_id, user_id=current_user_id).first()
        if not api_key:
            return jsonify({'error': 'API key not found'}), 404
        
        # Get current month's usage
        now = datetime.utcnow()
        period_start = datetime(now.year, now.month, 1)
        
        overage = APIOverage.query.filter_by(
            api_key_id=api_key_id,
            period_start=period_start
        ).first()
        
        if not overage:
            return jsonify({
                'success': True,
                'data': {
                    'current_cost': 0,
                    'projected_cost': 0,
                    'days_elapsed': now.day,
                    'days_remaining': (period_start.replace(month=period_start.month + 1) - now).days,
                    'on_track': True
                }
            }), 200
        
        # Calculate projection
        from calendar import monthrange
        days_in_month = monthrange(now.year, now.month)[1]
        days_elapsed = now.day
        days_remaining = days_in_month - days_elapsed
        
        # Daily average
        daily_avg = overage.total_requests / days_elapsed if days_elapsed > 0 else 0
        projected_total = daily_avg * days_in_month
        
        # Projected overage
        projected_overage = max(0, projected_total - overage.base_quota)
        projected_cost = (Decimal(projected_overage) / 1000) * overage.overage_rate
        
        projections = {
            'current': {
                'requests': overage.total_requests,
                'overage_requests': overage.overage_requests,
                'cost': float(overage.overage_amount)
            },
            'projected': {
                'total_requests': int(projected_total),
                'overage_requests': int(projected_overage),
                'cost': float(projected_cost)
            },
            'period': {
                'days_elapsed': days_elapsed,
                'days_remaining': days_remaining,
                'days_total': days_in_month
            },
            'metrics': {
                'daily_average': round(daily_avg, 2),
                'quota': overage.base_quota,
                'overage_rate': float(overage.overage_rate),
                'on_track': projected_total <= overage.base_quota * 1.1  # Within 10% buffer
            }
        }
        
        return jsonify({
            'success': True,
            'data': projections
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error calculating projections: {str(e)}")
        return jsonify({'error': 'Failed to calculate projections'}), 500


@usage_dashboard_bp.route('/export', methods=['GET'])
@jwt_required()
def export_usage_data():
    """Export usage data in CSV format"""
    try:
        current_user_id = get_jwt_identity()
        api_key_id = request.args.get('api_key_id', type=int)
        format_type = request.args.get('format', 'csv')
        
        if not api_key_id:
            return jsonify({'error': 'api_key_id required'}), 400
        
        # Verify ownership
        api_key = APIKey.query.filter_by(id=api_key_id, user_id=current_user_id).first()
        if not api_key:
            return jsonify({'error': 'API key not found'}), 404
        
        # Get all usage records
        usage_records = APIUsage.query.filter_by(api_key_id=api_key_id).order_by(APIUsage.created_at.desc()).all()
        
        if format_type == 'csv':
            import csv
            import io
            
            output = io.StringIO()
            writer = csv.writer(output)
            
            # Headers
            writer.writerow(['Timestamp', 'Endpoint', 'Method', 'Status Code', 'Response Time (ms)'])
            
            # Data rows
            for record in usage_records:
                writer.writerow([
                    record.created_at.isoformat(),
                    record.endpoint or '',
                    record.method or '',
                    record.status_code or '',
                    record.response_time or ''
                ])
            
            csv_data = output.getvalue()
            
            return jsonify({
                'success': True,
                'data': {
                    'format': 'csv',
                    'content': csv_data,
                    'filename': f'api_usage_{api_key_id}_{datetime.utcnow().strftime("%Y%m%d")}.csv',
                    'record_count': len(usage_records)
                }
            }), 200
        
        elif format_type == 'json':
            return jsonify({
                'success': True,
                'data': {
                    'format': 'json',
                    'records': [record.to_dict() for record in usage_records],
                    'record_count': len(usage_records)
                }
            }), 200
        
        else:
            return jsonify({'error': 'Unsupported format. Use csv or json'}), 400
        
    except Exception as e:
        current_app.logger.error(f"Error exporting usage data: {str(e)}")
        return jsonify({'error': 'Failed to export data'}), 500


@usage_dashboard_bp.route('/billing-history', methods=['GET'])
@jwt_required()
def get_billing_history():
    """Get historical billing and overage records"""
    try:
        current_user_id = get_jwt_identity()
        api_key_id = request.args.get('api_key_id', type=int)
        
        if not api_key_id:
            return jsonify({'error': 'api_key_id required'}), 400
        
        # Verify ownership
        api_key = APIKey.query.filter_by(id=api_key_id, user_id=current_user_id).first()
        if not api_key:
            return jsonify({'error': 'API key not found'}), 404
        
        # Get all overage records
        overages = APIOverage.query.filter_by(api_key_id=api_key_id).order_by(
            APIOverage.period_start.desc()
        ).all()
        
        history = {
            'api_key': {
                'id': api_key.id,
                'name': api_key.name,
                'tier': api_key.tier
            },
            'billing_periods': [overage.to_dict() for overage in overages],
            'total_billed': sum(float(o.overage_amount) for o in overages if o.is_billed),
            'pending_amount': sum(float(o.overage_amount) for o in overages if not o.is_billed)
        }
        
        return jsonify({
            'success': True,
            'data': history
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching billing history: {str(e)}")
        return jsonify({'error': 'Failed to fetch billing history'}), 500
