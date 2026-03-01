"""
Marketplace Template - Flask Application Factory
Version: 1.0.0

Production-ready Flask application with all standard middleware and configurations.
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_jwt_extended import JWTManager
from flask_migrate import Migrate
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import logging
import os
import sentry_sdk
from sentry_sdk.integrations.flask import FlaskIntegration
from datetime import timedelta

from app.models.marketplace_models import db
from app.config.marketplace_config import marketplace_config

APP_VERSION = '6.31.0'

def get_version():
    """Return the application version"""
    return APP_VERSION

# Initialize extensions
jwt = JWTManager()
migrate = Migrate()
limiter = Limiter(
    key_func=get_remote_address,
    default_limits=["1000 per hour", "100 per minute"]
)


def create_app(config_name='development'):
    """Application factory pattern"""
    
    app = Flask(__name__)

    # Sentry (errors + performance)
    if os.getenv('SENTRY_DSN'):
        sentry_sdk.init(
            dsn=os.getenv('SENTRY_DSN'),
            integrations=[FlaskIntegration()],
            traces_sample_rate=float(os.getenv('SENTRY_TRACES_SAMPLE_RATE', '0.1')),
            environment=os.getenv('FLASK_ENV', 'production'),
            release=os.getenv('RELEASE', f'coachconnect-backend@{APP_VERSION}')
        )
    
    is_production = config_name == 'production' or os.getenv('FLASK_ENV') == 'production'

    # ===== CONFIGURATION =====
    secret_key = os.getenv('SECRET_KEY')
    jwt_secret = os.getenv('JWT_SECRET_KEY')
    if is_production and (not secret_key or not jwt_secret):
        raise RuntimeError('SECRET_KEY and JWT_SECRET_KEY must be set in production')
    app.config['SECRET_KEY'] = secret_key or 'dev-only-secret-key'
    app.config['JWT_SECRET_KEY'] = jwt_secret or 'dev-only-jwt-secret'
    app.config['JWT_ACCESS_TOKEN_EXPIRES'] = timedelta(hours=1)
    app.config['JWT_REFRESH_TOKEN_EXPIRES'] = timedelta(days=30)

    # Database
    db_url = os.getenv(
        'DATABASE_URL',
        'postgresql://marketplace:marketplace@localhost:5432/marketplace_db'
    )
    app.config['SQLALCHEMY_DATABASE_URI'] = db_url
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    if not db_url.startswith('sqlite'):
        app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
            'pool_size': 10,
            'pool_recycle': 3600,
            'pool_pre_ping': True
        }
    
    # CORS
    app.config['CORS_HEADERS'] = 'Content-Type'
    
    # File Upload
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
    app.config['UPLOAD_FOLDER'] = os.getenv('UPLOAD_FOLDER', '/tmp/uploads')
    
    # Redis (for caching and rate limiting)
    app.config['REDIS_URL'] = os.getenv('REDIS_URL', 'redis://localhost:6379/0')
    
    # Stripe (if using payments)
    app.config['STRIPE_SECRET_KEY'] = os.getenv('STRIPE_SECRET_KEY')
    app.config['STRIPE_PUBLISHABLE_KEY'] = os.getenv('STRIPE_PUBLISHABLE_KEY')
    app.config['STRIPE_WEBHOOK_SECRET'] = os.getenv('STRIPE_WEBHOOK_SECRET')
    
    # Email
    app.config['MAIL_SERVER'] = os.getenv('MAIL_SERVER', 'smtp.gmail.com')
    app.config['MAIL_PORT'] = int(os.getenv('MAIL_PORT', 587))
    app.config['MAIL_USE_TLS'] = os.getenv('MAIL_USE_TLS', 'True') == 'True'
    app.config['MAIL_USERNAME'] = os.getenv('MAIL_USERNAME')
    app.config['MAIL_PASSWORD'] = os.getenv('MAIL_PASSWORD')
    
    # Logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # ===== INITIALIZE EXTENSIONS =====
    db.init_app(app)
    jwt.init_app(app)
    migrate.init_app(app, db)
    limiter.init_app(app)

    allowed_origins = os.getenv('ALLOWED_ORIGINS', '')
    if is_production and (not allowed_origins or allowed_origins == '*'):
        app.logger.warning('ALLOWED_ORIGINS not set - defaulting to localhost only')
        allowed_origins = 'http://localhost:3000'
    origins = allowed_origins.split(',') if allowed_origins else ['*']
    CORS(app, resources={
        r"/api/*": {
            "origins": origins,
            "methods": ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            "allow_headers": ["Content-Type", "Authorization"]
        }
    })
    
    # ===== REGISTER BLUEPRINTS =====
    # Import all route blueprints with their correct variable names
    from app.routes.ab_testing_routes import ab_testing_bp
    from app.routes.admin_routes import admin_bp
    from app.routes.analytics_routes import analytics_bp
    from app.routes.api_key_routes import api_key_bp
    from app.routes.assignment_routes import assignments_bp
    from app.routes.audit_routes import audit_bp
    from app.routes.auth_routes import auth_bp
    from app.routes.biometric_routes import biometric_bp
    from app.routes.calendar_routes import calendar_bp
    from app.routes.chatbot_routes import chatbot_bp
    from app.routes.currency_routes import currency_bp
    from app.routes.custom_template_routes import templates_bp
    from app.routes.favorites_routes import favorites_bp
    from app.routes.file_sharing_routes import files_bp
    from app.routes.goal_tracking_routes import goal_tracking_bp
    from app.routes.habit_routes import habit_bp
    from app.routes.insights_routes import insights_bp
    from app.routes.language_routes import language_bp
    from app.routes.listing_routes import bp as listing_bp
    from app.routes.location_routes import location_bp
    from app.routes.message_routes import message_bp
    from app.routes.mobile_routes import mobile_bp
    from app.routes.notification_prefs_routes import notification_prefs_bp
    from app.routes.offline_sync_routes import offline_sync_bp
    from app.routes.payment_gateway_routes import payment_gateway_bp
    from app.routes.pricing_routes import pricing_bp
    from app.routes.progress_assessment_routes import progress_bp
    from app.routes.promo_routes import promo_bp
    from app.routes.push_notification_routes import push_bp
    from app.routes.recommendation_routes import recommendations_bp
    from app.routes.referral_routes import referral_bp
    from app.routes.report_routes import reports_bp
    from app.routes.reporting_routes import reporting_bp
    from app.routes.review_routes import review_bp
    from app.routes.screen_annotation_routes import screen_annotation_bp
    from app.routes.search_routes import search_bp
    from app.routes.session_recording_routes import recording_bp
    from app.routes.stripe_connect_routes import stripe_connect_bp
    from app.routes.stripe_webhook_handler import stripe_webhook_bp
    from app.routes.success_achievement_routes import success_bp
    from app.routes.tenant_routes import tenant_bp
    from app.routes.transaction_routes import bp as transaction_bp
    from app.routes.transcription_routes import transcription_bp
    from app.routes.usage_dashboard_routes import usage_dashboard_bp
    from app.routes.user_routes import user_bp
    from app.routes.video_routes import video_bp
    from app.routes.whiteboard_routes import whiteboard_bp
    from app.routes.zoom_routes import zoom_bp
    
    # Register all blueprints (note: some blueprints define their own url_prefix)
    app.register_blueprint(ab_testing_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(analytics_bp)
    app.register_blueprint(api_key_bp)
    app.register_blueprint(assignments_bp)
    app.register_blueprint(audit_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(biometric_bp)
    app.register_blueprint(calendar_bp)
    app.register_blueprint(chatbot_bp)
    app.register_blueprint(currency_bp)
    app.register_blueprint(templates_bp)
    app.register_blueprint(favorites_bp)
    app.register_blueprint(files_bp)
    app.register_blueprint(goal_tracking_bp)
    app.register_blueprint(habit_bp)
    app.register_blueprint(insights_bp)
    app.register_blueprint(language_bp)
    app.register_blueprint(listing_bp, url_prefix='/api/v1/listings')
    app.register_blueprint(location_bp)
    app.register_blueprint(message_bp)
    app.register_blueprint(mobile_bp)
    app.register_blueprint(notification_prefs_bp)
    app.register_blueprint(offline_sync_bp)
    app.register_blueprint(payment_gateway_bp)
    app.register_blueprint(pricing_bp)
    app.register_blueprint(progress_bp)
    app.register_blueprint(promo_bp)
    app.register_blueprint(push_bp)
    app.register_blueprint(recommendations_bp)
    app.register_blueprint(referral_bp)
    app.register_blueprint(reports_bp)
    app.register_blueprint(reporting_bp)
    app.register_blueprint(review_bp)
    app.register_blueprint(screen_annotation_bp)
    app.register_blueprint(search_bp)
    app.register_blueprint(recording_bp)
    app.register_blueprint(stripe_connect_bp)
    app.register_blueprint(stripe_webhook_bp)
    app.register_blueprint(success_bp)
    app.register_blueprint(tenant_bp)
    app.register_blueprint(transaction_bp, url_prefix='/api/v1/transactions')
    app.register_blueprint(transcription_bp)
    app.register_blueprint(usage_dashboard_bp)
    app.register_blueprint(user_bp)
    app.register_blueprint(video_bp)
    app.register_blueprint(whiteboard_bp)
    app.register_blueprint(zoom_bp)
    
    app.logger.info('All 47 route blueprints registered successfully')
    
    # ===== HEALTH CHECK =====
    @app.route('/health')
    def health_check():
        """Health check endpoint"""
        return jsonify({
            'status': 'healthy',
            'marketplace': marketplace_config.marketplace_name,
            'type': marketplace_config.marketplace_type.value,
            'version': APP_VERSION
        })
    
    # ===== MARKETPLACE INFO =====
    @app.route('/api/v1/marketplace/info')
    def marketplace_info():
        """Get marketplace configuration info (public)"""
        return jsonify(marketplace_config.to_dict())
    
    # ===== ERROR HANDLERS =====
    @app.errorhandler(400)
    def bad_request(error):
        return jsonify({'error': 'Bad request', 'message': 'The request was malformed'}), 400
    
    @app.errorhandler(401)
    def unauthorized(error):
        return jsonify({'error': 'Unauthorized', 'message': 'Authentication required'}), 401
    
    @app.errorhandler(403)
    def forbidden(error):
        return jsonify({'error': 'Forbidden', 'message': 'Insufficient permissions'}), 403
    
    @app.errorhandler(404)
    def not_found(error):
        return jsonify({'error': 'Not found', 'message': 'Resource not found'}), 404
    
    @app.errorhandler(429)
    def rate_limit_exceeded(error):
        return jsonify({'error': 'Rate limit exceeded', 'message': 'Too many requests'}), 429
    
    @app.errorhandler(500)
    def internal_error(error):
        app.logger.error(f'Internal error: {error}')
        return jsonify({'error': 'Internal server error', 'message': 'Something went wrong'}), 500
    
    # ===== REQUEST LOGGING =====
    @app.before_request
    def log_request():
        """Log incoming requests"""
        app.logger.debug(f'{request.method} {request.path}')
    
    @app.after_request
    def add_security_headers(response):
        """Add security headers and log responses"""
        app.logger.debug(f'Response: {response.status_code}')
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['X-XSS-Protection'] = '1; mode=block'
        response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
        if is_production:
            response.headers['Strict-Transport-Security'] = 'max-age=31536000; includeSubDomains'
        return response
    
    # ===== JWT HANDLERS =====
    @jwt.expired_token_loader
    def expired_token_callback(jwt_header, jwt_payload):
        return jsonify({'error': 'Token expired', 'message': 'The token has expired'}), 401
    
    @jwt.invalid_token_loader
    def invalid_token_callback(error):
        return jsonify({'error': 'Invalid token', 'message': 'Token verification failed'}), 401
    
    @jwt.unauthorized_loader
    def missing_token_callback(error):
        return jsonify({'error': 'Missing token', 'message': 'Authorization token required'}), 401
    
    # ===== CREATE TABLES =====
    with app.app_context():
        db.create_all()
        app.logger.info('Database tables created')
    
    app.logger.info(f'Marketplace app initialized: {marketplace_config.marketplace_name}')
    app.logger.info(f'Type: {marketplace_config.marketplace_type.value}')
    
    return app


if __name__ == '__main__':
    app = create_app()
    app.run(
        host=os.getenv('HOST', '0.0.0.0'),
        port=int(os.getenv('PORT', 5000)),
        debug=os.getenv('DEBUG', 'False') == 'True'
    )
