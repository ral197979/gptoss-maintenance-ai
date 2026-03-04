"""
Health Check and System Status Routes
"""
from flask import Blueprint, jsonify
from datetime import datetime
from backend.models import db
from sqlalchemy import text
from backend.middleware.auth import require_auth
import os

from backend.version import VERSION

health_bp = Blueprint('health', __name__)

# Read version from VERSION file
def get_app_version():
    # Allow deploy pipelines to override, but keep repo VERSION as default
    return os.getenv('APP_VERSION', VERSION)


@health_bp.route('/health', methods=['GET'])
def health_check():
    """
    Basic health check endpoint
    Used by load balancers and monitoring systems
    """
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'service': 'swiftfix-api',
        'version': get_app_version()
    }), 200


@health_bp.route('/health/detailed', methods=['GET'])
def detailed_health_check():
    """
    Detailed health check with component status
    Includes database connectivity check
    """
    health_status = {
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'service': 'swiftfix-api',
        'version': get_app_version(),
        'components': {}
    }
    
    # Check database
    try:
        db.session.execute(text('SELECT 1'))
        health_status['components']['database'] = {
            'status': 'healthy',
            'latency_ms': 0  # Could measure actual latency
        }
    except Exception as e:
        health_status['status'] = 'unhealthy'
        health_status['components']['database'] = {
            'status': 'unhealthy',
            'error': 'Database connectivity issue'  # OBS-02: redacted — full error in server logs
        }
    
    # Check cache (if configured)
    try:
        from flask import current_app
        if current_app.config.get('CACHE_TYPE') == 'redis':
            # Would check Redis connection here
            health_status['components']['cache'] = {
                'status': 'healthy'
            }
    except Exception as e:
        health_status['components']['cache'] = {
            'status': 'unhealthy',
            'error': 'Cache connectivity issue'  # OBS-02: redacted
        }
    
    # Overall status code
    status_code = 200 if health_status['status'] == 'healthy' else 503
    
    return jsonify(health_status), status_code


@health_bp.route('/ready', methods=['GET'])
def readiness_check():
    """
    Readiness check - indicates if service is ready to accept traffic
    Used by Kubernetes/orchestration systems
    """
    try:
        # Check if database is accessible
        db.session.execute(text('SELECT 1'))
        
        return jsonify({
            'status': 'ready',
            'timestamp': datetime.utcnow().isoformat()
        }), 200
        
    except Exception as e:
        return jsonify({
            'status': 'not_ready',
            'error': 'Service dependency unavailable',  # OBS-02: redacted — check server logs
            'timestamp': datetime.utcnow().isoformat()
        }), 503


@health_bp.route('/live', methods=['GET'])
def liveness_check():
    """
    Liveness check - indicates if service is alive
    Used by Kubernetes/orchestration systems
    """
    return jsonify({
        'status': 'alive',
        'timestamp': datetime.utcnow().isoformat()
    }), 200


@health_bp.route('/version', methods=['GET'])
def version_info():
    """
    Get application version information
    Returns version from VERSION file or environment variable
    """
    return jsonify({
        'version': get_app_version(),
        'service': 'swiftfix-api',
        'timestamp': datetime.utcnow().isoformat()
    }), 200



@health_bp.route('/health/celery', methods=['GET'])
def celery_health_check():
    """
    OPS-01: Celery worker connectivity health check.
    Returns 200 if at least one Celery worker is responsive, 503 otherwise.
    Operators should alert on non-200 responses — failed Celery workers mean
    nightly retention, escrow payouts, and audit verification will not run.
    """
    from flask import current_app
    try:
        celery_app = getattr(current_app, 'celery', None)
        if celery_app is None:
            return jsonify({
                'status': 'unconfigured',
                'message': 'Celery not bound to this Flask app (non-fatal in dev)',
                'timestamp': datetime.utcnow().isoformat()
            }), 200

        # Ping all workers; timeout after 3 seconds
        inspector = celery_app.control.inspect(timeout=3)
        active = inspector.active()

        if active:
            worker_names = list(active.keys())
            total_tasks = sum(len(tasks) for tasks in active.values())
            return jsonify({
                'status': 'healthy',
                'workers': len(worker_names),
                'worker_names': worker_names,
                'active_tasks': total_tasks,
                'timestamp': datetime.utcnow().isoformat()
            }), 200
        else:
            return jsonify({
                'status': 'unhealthy',
                'error': 'No Celery workers responded within 3s — background jobs will not run',
                'impact': [
                    'Nightly data retention purge will not run',
                    'Escrow payouts (every 30min) will not run',
                    'Audit chain verification (every 6h) will not run',
                ],
                'timestamp': datetime.utcnow().isoformat()
            }), 503
    except Exception as exc:
        return jsonify({
            'status': 'error',
            'error': 'Celery health check failed',
            'timestamp': datetime.utcnow().isoformat()
        }), 503


@health_bp.route('/stats', methods=['GET'])
@require_auth
def system_stats():
    """
    Get basic system statistics
    """
    from backend.models.user import User
    from backend.models.provider import Provider
    from backend.models.service_request import ServiceRequest
    from backend.models.ad_click import AdClick
    
    try:
        stats = {
            'total_users': User.query.count(),
            'total_providers': Provider.query.count(),
            'total_service_requests': ServiceRequest.query.count(),
            'total_ad_clicks': AdClick.query.count(),
            'active_providers': Provider.query.filter_by(is_available=True, is_verified=True).count(),
            'pending_requests': ServiceRequest.query.filter_by(status='pending').count(),
            'completed_requests': ServiceRequest.query.filter_by(status='completed').count()
        }
        
        return jsonify({
            'success': True,
            'stats': stats,
            'timestamp': datetime.utcnow().isoformat()
        }), 200
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': 'Unable to retrieve system statistics'  # OBS-02: redacted
        }), 500
