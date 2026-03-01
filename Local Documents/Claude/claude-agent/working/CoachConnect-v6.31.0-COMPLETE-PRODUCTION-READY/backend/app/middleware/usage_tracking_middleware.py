"""
API Usage Tracking Middleware
Tracks and meters API requests for billing
"""

from flask import request, g
from functools import wraps
from datetime import datetime
import time
from app import db
from app.models.api_key import APIKey
from app.models.api_usage import APIUsage


def track_api_usage(f):
    """
    Decorator to track API usage for billing.
    Use on routes that should be metered.
    """
    @wraps(f)
    def decorated_function(*args, **kwargs):
        # Start timing
        start_time = time.time()
        
        # Get API key from context (set by api_auth_middleware)
        api_key = getattr(g, 'api_key', None)
        
        if not api_key:
            # No API key = no tracking
            return f(*args, **kwargs)
        
        # Execute the route
        try:
            response = f(*args, **kwargs)
            status_code = getattr(response, 'status_code', 200) if hasattr(response, 'status_code') else 200
        except Exception as e:
            status_code = 500
            raise e
        finally:
            # Calculate response time
            response_time = (time.time() - start_time) * 1000  # milliseconds
            
            # Track the usage
            track_request(api_key, request, status_code, response_time)
        
        return response
    
    return decorated_function


def track_request(api_key, request_obj, status_code, response_time):
    """
    Track an API request for metering and billing.
    
    Args:
        api_key: APIKey model instance
        request_obj: Flask request object
        status_code: HTTP status code
        response_time: Response time in milliseconds
    """
    try:
        # Increment usage counter
        api_key.current_usage += 1
        api_key.last_used_at = datetime.utcnow()
        
        # Log the usage
        usage_log = APIUsage(
            api_key_id=api_key.id,
            endpoint=request_obj.path,
            method=request_obj.method,
            status_code=status_code,
            response_time=response_time,
            ip_address=request_obj.remote_addr,
            user_agent=request_obj.headers.get('User-Agent', '')[:500]
        )
        
        db.session.add(usage_log)
        db.session.commit()
        
    except Exception as e:
        db.session.rollback()
        # Log error but don't fail the request
        print(f"Error tracking API usage: {e}")


def check_and_enforce_quota(api_key):
    """
    Check if API key is over quota and enforce limits.
    
    Args:
        api_key: APIKey model instance
        
    Returns:
        tuple: (is_allowed, error_message)
    """
    if not api_key.is_active:
        return False, "API key is inactive"
    
    if api_key.is_over_quota():
        return False, f"Monthly quota exceeded ({api_key.current_usage}/{api_key.monthly_quota} requests used)"
    
    return True, None


def get_usage_stats(api_key, period='month'):
    """
    Get usage statistics for an API key.
    
    Args:
        api_key: APIKey model instance
        period: 'day', 'week', 'month', 'year'
        
    Returns:
        dict: Usage statistics
    """
    from datetime import timedelta
    from sqlalchemy import func
    
    # Define time period
    now = datetime.utcnow()
    if period == 'day':
        start_date = now - timedelta(days=1)
    elif period == 'week':
        start_date = now - timedelta(weeks=1)
    elif period == 'month':
        start_date = now - timedelta(days=30)
    elif period == 'year':
        start_date = now - timedelta(days=365)
    else:
        start_date = api_key.created_at
    
    # Query usage logs
    usage_logs = APIUsage.query.filter(
        APIUsage.api_key_id == api_key.id,
        APIUsage.timestamp >= start_date
    ).all()
    
    # Calculate stats
    total_requests = len(usage_logs)
    avg_response_time = sum(log.response_time for log in usage_logs) / total_requests if total_requests > 0 else 0
    error_count = sum(1 for log in usage_logs if log.status_code >= 400)
    error_rate = (error_count / total_requests * 100) if total_requests > 0 else 0
    
    # Group by endpoint
    endpoint_stats = {}
    for log in usage_logs:
        if log.endpoint not in endpoint_stats:
            endpoint_stats[log.endpoint] = {'count': 0, 'avg_time': 0}
        endpoint_stats[log.endpoint]['count'] += 1
    
    return {
        'period': period,
        'total_requests': total_requests,
        'current_usage': api_key.current_usage,
        'monthly_quota': api_key.monthly_quota,
        'quota_used_percent': (api_key.current_usage / api_key.monthly_quota * 100) if api_key.monthly_quota > 0 else 0,
        'avg_response_time_ms': round(avg_response_time, 2),
        'error_count': error_count,
        'error_rate_percent': round(error_rate, 2),
        'endpoint_stats': endpoint_stats,
        'tier': api_key.tier,
        'rate_limit_per_minute': api_key.rate_limit
    }


def reset_monthly_usage(api_key):
    """
    Reset monthly usage counter.
    Called by billing cycle job.
    """
    api_key.current_usage = 0
    api_key.last_reset_at = datetime.utcnow()
    db.session.commit()
    
    print(f"Reset usage for API key {api_key.id} (tier: {api_key.tier})")
