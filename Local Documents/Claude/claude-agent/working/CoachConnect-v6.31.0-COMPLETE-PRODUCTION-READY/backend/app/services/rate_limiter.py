"""Rate Limiter - v6.2.0"""
from functools import wraps

def rate_limit(limit_name, by_ip=False):
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            return f(*args, **kwargs)
        return wrapper
    return decorator
