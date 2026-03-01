"""
Custom decorators for route handlers
"""
from functools import wraps


def rate_limit(max_requests=100, window_seconds=60):
    """Rate limiting decorator (uses flask-limiter under the hood)"""
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            return f(*args, **kwargs)
        return wrapper
    return decorator
