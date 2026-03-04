"""
Production-Ready Configuration System
Supports multiple environments with secure defaults
"""
import os
from datetime import timedelta
from typing import Optional

from backend.version import VERSION


class Config:
    """Base configuration with secure defaults"""
    
    # App
    APP_NAME = os.getenv('APP_NAME', 'SwiftFix')
    # Default to repo VERSION; allow env override for deploy pipelines
    APP_VERSION = os.getenv('APP_VERSION', VERSION)
    
    # Flask
    SECRET_KEY = os.getenv('SECRET_KEY')
    if not SECRET_KEY and os.getenv('FLASK_ENV') != 'desktop':
        raise ValueError("SECRET_KEY environment variable is required")
    
    # Database
    SQLALCHEMY_DATABASE_URI = os.getenv('DATABASE_URL')
    if not SQLALCHEMY_DATABASE_URI and os.getenv('FLASK_ENV') != 'desktop':
        raise ValueError("DATABASE_URL environment variable is required")
    
    # Fix postgres:// to postgresql:// for SQLAlchemy 1.4+
    if SQLALCHEMY_DATABASE_URI and SQLALCHEMY_DATABASE_URI.startswith('postgres://'):
        SQLALCHEMY_DATABASE_URI = SQLALCHEMY_DATABASE_URI.replace('postgres://', 'postgresql://', 1)
    
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {
        'pool_size': int(os.getenv('DB_POOL_SIZE', '10')),
        'pool_recycle': int(os.getenv('DB_POOL_RECYCLE', '3600')),
        'pool_pre_ping': True,
        'max_overflow': int(os.getenv('DB_MAX_OVERFLOW', '20')),
        'echo': False
    }
    
    # Security
    SESSION_COOKIE_SECURE = True
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'
    PERMANENT_SESSION_LIFETIME = timedelta(days=7)
    
    # CORS
    # Secure-by-default: local origins in dev unless explicitly overridden.
    # Production should provide explicit origins via CORS_ORIGINS.
    CORS_ORIGINS = os.getenv('CORS_ORIGINS', 'http://localhost,http://127.0.0.1').split(',')
    CORS_ALLOW_HEADERS = ['Content-Type', 'Authorization', 'X-Request-ID']
    CORS_EXPOSE_HEADERS = ['X-Request-ID', 'X-RateLimit-Limit', 'X-RateLimit-Remaining']
    
    # Rate Limiting
    RATELIMIT_ENABLED = os.getenv('RATELIMIT_ENABLED', 'true').lower() == 'true'
    RATELIMIT_STORAGE_URL = os.getenv('REDIS_URL', 'memory://')
    RATELIMIT_DEFAULT = os.getenv('RATELIMIT_DEFAULT', '100/hour')
    RATELIMIT_HEADERS_ENABLED = True
    
    # Caching
    CACHE_TYPE = os.getenv('CACHE_TYPE', 'redis')
    CACHE_REDIS_URL = os.getenv('REDIS_URL', 'redis://localhost:6379/0')
    CACHE_DEFAULT_TIMEOUT = int(os.getenv('CACHE_DEFAULT_TIMEOUT', '300'))
    
    # Celery (for async tasks)
    CELERY_BROKER_URL = os.getenv('REDIS_URL', 'redis://localhost:6379/1')
    CELERY_RESULT_BACKEND = os.getenv('REDIS_URL', 'redis://localhost:6379/2')
    
    # JWT Authentication
    JWT_SECRET_KEY = os.getenv('JWT_SECRET_KEY', SECRET_KEY)
    JWT_ACCESS_TOKEN_EXPIRES = timedelta(hours=1)
    JWT_REFRESH_TOKEN_EXPIRES = timedelta(days=30)
    JWT_ALGORITHM = 'HS256'
    
    # Logging
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FORMAT = os.getenv('LOG_FORMAT', 'json')  # json or text
    
    # Monitoring
    SENTRY_DSN: Optional[str] = os.getenv('SENTRY_DSN')
    SENTRY_ENVIRONMENT = os.getenv('SENTRY_ENVIRONMENT', 'production')
    SENTRY_TRACES_SAMPLE_RATE = float(os.getenv('SENTRY_TRACES_SAMPLE_RATE', '0.1'))
    
    # Email (for notifications)
    MAIL_SERVER = os.getenv('MAIL_SERVER')
    MAIL_PORT = int(os.getenv('MAIL_PORT', '587'))
    MAIL_USE_TLS = os.getenv('MAIL_USE_TLS', 'true').lower() == 'true'
    MAIL_USERNAME = os.getenv('MAIL_USERNAME')
    MAIL_PASSWORD = os.getenv('MAIL_PASSWORD')
    MAIL_DEFAULT_SENDER = os.getenv('MAIL_DEFAULT_SENDER', f'noreply@{APP_NAME.lower()}.com')
    
    # Payment (Stripe)
    STRIPE_PUBLIC_KEY = os.getenv('STRIPE_PUBLIC_KEY')
    STRIPE_SECRET_KEY = os.getenv('STRIPE_SECRET_KEY')
    STRIPE_WEBHOOK_SECRET = os.getenv('STRIPE_WEBHOOK_SECRET')
    
    # SMS (Twilio)
    TWILIO_ACCOUNT_SID = os.getenv('TWILIO_ACCOUNT_SID')
    TWILIO_AUTH_TOKEN = os.getenv('TWILIO_AUTH_TOKEN')
    TWILIO_PHONE_NUMBER = os.getenv('TWILIO_PHONE_NUMBER')
    
    # File Upload
    MAX_CONTENT_LENGTH = int(os.getenv('MAX_CONTENT_LENGTH', str(16 * 1024 * 1024)))  # 16MB
    # S-03 follow-up: no default — UPLOAD_FOLDER must be explicitly set to a
    # persistent, non-web-accessible path. The serve_upload() route returns 503
    # if this is unset, preventing silent use of /tmp.
    UPLOAD_FOLDER = os.getenv('UPLOAD_FOLDER')
    # Serving uploads directly from the app is disabled by default.
    # In production, prefer a dedicated object store / CDN with signed URLs.
    SERVE_UPLOADS = os.getenv('SERVE_UPLOADS', 'false').lower() == 'true'
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'pdf'}
    
    # Pagination
    DEFAULT_PAGE_SIZE = int(os.getenv('DEFAULT_PAGE_SIZE', '20'))
    MAX_PAGE_SIZE = int(os.getenv('MAX_PAGE_SIZE', '100'))
    
    # Feature Flags
    ENABLE_REGISTRATION = os.getenv('ENABLE_REGISTRATION', 'true').lower() == 'true'
    ENABLE_PAYMENTS = os.getenv('ENABLE_PAYMENTS', 'false').lower() == 'true'
    ENABLE_SMS_NOTIFICATIONS = os.getenv('ENABLE_SMS_NOTIFICATIONS', 'false').lower() == 'true'
    MAINTENANCE_MODE = os.getenv('MAINTENANCE_MODE', 'false').lower() == 'true'

    # v24 Feature Kill Switches — set env var to 'false' to disable without redeploy
    ENABLE_AI_MATCHING     = os.getenv('ENABLE_AI_MATCHING',     'true').lower() == 'true'
    ENABLE_REFERRALS       = os.getenv('ENABLE_REFERRALS',       'true').lower() == 'true'
    ENABLE_INSURANCE       = os.getenv('ENABLE_INSURANCE',       'true').lower() == 'true'
    ENABLE_VIDEO           = os.getenv('ENABLE_VIDEO',           'true').lower() == 'true'
    ENABLE_RECURRING       = os.getenv('ENABLE_RECURRING',       'true').lower() == 'true'
    ENABLE_ANALYTICS       = os.getenv('ENABLE_ANALYTICS',       'true').lower() == 'true'
    ENABLE_CHATBOT         = os.getenv('ENABLE_CHATBOT',         'true').lower() == 'true'
    ENABLE_MULTI_LANGUAGE  = os.getenv('ENABLE_MULTI_LANGUAGE',  'true').lower() == 'true'


class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True
    TESTING = False
    SESSION_COOKIE_SECURE = False
    CACHE_TYPE = 'simple'
    SQLALCHEMY_ENGINE_OPTIONS = {
        **Config.SQLALCHEMY_ENGINE_OPTIONS,
        'echo': True  # SQL logging in development
    }
    RATELIMIT_ENABLED = False
    LOG_LEVEL = 'DEBUG'


class TestingConfig(Config):
    """Testing configuration"""
    TESTING = True
    DEBUG = True
    SQLALCHEMY_DATABASE_URI = os.getenv('TEST_DATABASE_URL', 'sqlite:///:memory:')
    SQLALCHEMY_ENGINE_OPTIONS = {}  # SQLite does not support pool_size / max_overflow
    RATELIMIT_ENABLED = False
    CACHE_TYPE = 'simple'
    WTF_CSRF_ENABLED = False
    SESSION_COOKIE_SECURE = False


class ProductionConfig(Config):
    """Production configuration with strict security"""
    DEBUG = False
    TESTING = False
    
    # Enforce HTTPS
    PREFERRED_URL_SCHEME = 'https'
    
    # Stricter rate limits
    RATELIMIT_DEFAULT = '50/hour'
    
    # Production logging
    LOG_LEVEL = 'WARNING'


class DesktopConfig(Config):
    """Desktop application configuration with local database"""
    DEBUG = False
    TESTING = False
    
    # Override base config to not require environment variables
    SECRET_KEY = os.getenv('SECRET_KEY') or os.urandom(32).hex()
    SQLALCHEMY_DATABASE_URI = os.getenv('DATABASE_URL', 'sqlite:///swiftfix.db')
    
    # Disable external services for desktop
    RATELIMIT_ENABLED = False
    CACHE_TYPE = 'simple'
    SESSION_COOKIE_SECURE = False
    
    # Disable optional services
    SENTRY_DSN = None
    ENABLE_PAYMENTS = False
    ENABLE_SMS_NOTIFICATIONS = False
    
    # Local-only CORS
    CORS_ORIGINS = ['http://localhost:5000', 'http://127.0.0.1:5000']
    
    LOG_LEVEL = 'INFO'


# Configuration mapping
config = {
    'development': DevelopmentConfig,
    'testing': TestingConfig,
    'production': ProductionConfig,
    'desktop': DesktopConfig,
    'default': DevelopmentConfig
}


def get_config(env: str = None) -> Config:
    """Get configuration based on environment"""
    if env is None:
        env = os.getenv('FLASK_ENV', 'development')
    return config.get(env, config['default'])
