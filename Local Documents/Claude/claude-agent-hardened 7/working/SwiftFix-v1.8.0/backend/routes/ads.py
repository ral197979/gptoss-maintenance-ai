"""
Advertisement Routes
"""
from flask import Blueprint, request, jsonify, g
from datetime import datetime, timedelta
from backend.models import db
from backend.models.ad_click import AdClick
from backend.middleware.auth import require_auth
from backend.utils.validation import validate_request, AdClickSchema
from backend.utils.errors import ValidationError
from backend.extensions import limiter
from sqlalchemy import func

ads_bp = Blueprint('ads', __name__)


@ads_bp.route('/click', methods=['POST'])
@limiter.limit("100 per hour")
@validate_request(AdClickSchema)
def track_ad_click():
    """Track advertisement click"""
    data = g.validated_data
    
    # Get user agent and other request info
    user_agent = request.user_agent.string
    
    # Parse device type from user agent
    device_type = 'desktop'
    if request.user_agent.platform in ['iphone', 'android']:
        device_type = 'mobile'
    elif request.user_agent.platform == 'ipad':
        device_type = 'tablet'
    
    # Create ad click record
    ad_click = AdClick(
        ad_name=data['ad_name'],
        ad_category=data['ad_category'],
        service_context=data.get('service_context'),
        ad_url=data.get('ad_url'),
        user_id=g.get('user_id'),  # May be None for anonymous users
        session_id=data.get('session_id'),
        ip_address=request.remote_addr,
        user_agent=user_agent,
        referrer=request.referrer,
        device_type=device_type,
        browser=request.user_agent.browser,
        os=request.user_agent.platform
    )
    
    try:
        ad_click.save()
        
        return jsonify({
            'success': True,
            'message': 'Ad click tracked',
            'click_id': ad_click.id
        }), 201
        
    except Exception as e:
        db.session.rollback()
        raise ValidationError(f'Failed to track ad click: {str(e)}')


@ads_bp.route('/click/<int:click_id>/convert', methods=['POST'])
@require_auth
def mark_conversion(click_id):
    """Mark an ad click as converted"""
    ad_click = AdClick.query.get(click_id)
    
    if not ad_click:
        return jsonify({
            'success': False,
            'error': 'Ad click not found'
        }), 404
    
    data = request.get_json() or {}
    conversion_value = data.get('value')
    
    try:
        ad_click.mark_converted(conversion_value)
        
        return jsonify({
            'success': True,
            'message': 'Conversion tracked'
        }), 200
        
    except Exception as e:
        db.session.rollback()
        raise ValidationError(f'Failed to track conversion: {str(e)}')


@ads_bp.route('/analytics', methods=['GET'])
@require_auth
def get_ad_analytics():
    """Get advertisement analytics (admin only)"""
    # In production, you'd want to check if user is admin
    # For now, we'll allow authenticated users
    
    # Get date range from query params
    days = request.args.get('days', 30, type=int)
    start_date = datetime.utcnow() - timedelta(days=days)
    
    # Get total clicks
    total_clicks = AdClick.query.filter(
        AdClick.created_at >= start_date
    ).count()
    
    # Get clicks by ad name
    clicks_by_ad = db.session.query(
        AdClick.ad_name,
        func.count(AdClick.id).label('clicks'),
        func.sum(func.cast(AdClick.converted, db.Integer)).label('conversions')
    ).filter(
        AdClick.created_at >= start_date
    ).group_by(AdClick.ad_name).all()
    
    # Get clicks by category
    clicks_by_category = db.session.query(
        AdClick.ad_category,
        func.count(AdClick.id).label('clicks')
    ).filter(
        AdClick.created_at >= start_date
    ).group_by(AdClick.ad_category).all()
    
    # Get clicks by device
    clicks_by_device = db.session.query(
        AdClick.device_type,
        func.count(AdClick.id).label('clicks')
    ).filter(
        AdClick.created_at >= start_date
    ).group_by(AdClick.device_type).all()
    
    # Get total conversions and value
    conversions_query = db.session.query(
        func.count(AdClick.id).label('total_conversions'),
        func.sum(AdClick.conversion_value).label('total_value')
    ).filter(
        AdClick.created_at >= start_date,
        AdClick.converted == True
    ).first()
    
    total_conversions = conversions_query.total_conversions or 0
    total_value = float(conversions_query.total_value or 0)
    
    return jsonify({
        'success': True,
        'analytics': {
            'period_days': days,
            'total_clicks': total_clicks,
            'total_conversions': total_conversions,
            'conversion_rate': (total_conversions / total_clicks * 100) if total_clicks > 0 else 0,
            'total_conversion_value': total_value,
            'by_ad': [
                {
                    'name': row.ad_name,
                    'clicks': row.clicks,
                    'conversions': row.conversions or 0,
                    'conversion_rate': (row.conversions / row.clicks * 100) if row.conversions and row.clicks > 0 else 0
                }
                for row in clicks_by_ad
            ],
            'by_category': [
                {'category': row.ad_category, 'clicks': row.clicks}
                for row in clicks_by_category
            ],
            'by_device': [
                {'device': row.device_type or 'unknown', 'clicks': row.clicks}
                for row in clicks_by_device
            ]
        }
    }), 200


@ads_bp.route('/top-performers', methods=['GET'])
@require_auth
def get_top_performing_ads():
    """Get top performing advertisements"""
    days = request.args.get('days', 30, type=int)
    limit = request.args.get('limit', 10, type=int)
    start_date = datetime.utcnow() - timedelta(days=days)
    
    # Get top ads by clicks
    top_ads = db.session.query(
        AdClick.ad_name,
        AdClick.ad_category,
        func.count(AdClick.id).label('clicks'),
        func.sum(func.cast(AdClick.converted, db.Integer)).label('conversions')
    ).filter(
        AdClick.created_at >= start_date
    ).group_by(
        AdClick.ad_name,
        AdClick.ad_category
    ).order_by(
        func.count(AdClick.id).desc()
    ).limit(limit).all()
    
    return jsonify({
        'success': True,
        'top_ads': [
            {
                'name': row.ad_name,
                'category': row.ad_category,
                'clicks': row.clicks,
                'conversions': row.conversions or 0,
                'conversion_rate': (row.conversions / row.clicks * 100) if row.conversions and row.clicks > 0 else 0
            }
            for row in top_ads
        ]
    }), 200


# ─── FIX-15: Serve ads-config.json with runtime affiliate ID substitution ────

@ads_bp.route('/config', methods=['GET'])
def get_ads_config():
    """
    GET /api/ads/config
    Serves the ads-config.json with SWIFTFIX_AFF_ID replaced by the
    AFFILIATE_ID environment variable at runtime.
    Allows affiliate ID rotation without a frontend redeployment.
    """
    import os, json as _json, re as _re

    # Locate config file relative to this file
    config_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        '..', '..', 'frontend', 'ads-config.json'
    )
    config_path = os.path.normpath(config_path)

    if not os.path.exists(config_path):
        return jsonify({'error': 'ads-config.json not found'}), 404

    with open(config_path, 'r', encoding='utf-8') as f:
        raw = f.read()

    # Substitute affiliate ID from environment
    affiliate_id = os.getenv('AFFILIATE_ID', 'SWIFTFIX_AFF_ID')
    raw = raw.replace('SWIFTFIX_AFF_ID', affiliate_id)

    try:
        config = _json.loads(raw)
    except _json.JSONDecodeError as e:
        return jsonify({'error': f'ads-config.json parse error: {e}'}), 500

    return jsonify(config), 200
