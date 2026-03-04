"""
Centralized Error Handling
"""
from flask import jsonify, g
from werkzeug.exceptions import HTTPException
from sqlalchemy.exc import IntegrityError, OperationalError
import logging

logger = logging.getLogger(__name__)


class APIError(Exception):
    """Base API Error"""
    status_code = 400
    
    def __init__(self, message, status_code=None, payload=None):
        super().__init__()
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        self.payload = payload
    
    def to_dict(self):
        rv = {
            'success': False,
            'error': self.message,
            'request_id': g.get('request_id')
        }
        if self.payload:
            rv['details'] = self.payload
        return rv


class ValidationError(APIError):
    """Validation Error (400)"""
    status_code = 400


class UnauthorizedError(APIError):
    """Unauthorized Error (401)"""
    status_code = 401


class ForbiddenError(APIError):
    """Forbidden Error (403)"""
    status_code = 403


class NotFoundError(APIError):
    """Not Found Error (404)"""
    status_code = 404


class ConflictError(APIError):
    """Conflict Error (409)"""
    status_code = 409


class RateLimitError(APIError):
    """Rate Limit Error (429)"""
    status_code = 429


class InternalServerError(APIError):
    """Internal Server Error (500)"""
    status_code = 500


def register_error_handlers(app):
    """Register error handlers with Flask app"""
    
    @app.errorhandler(APIError)
    def handle_api_error(error):
        """Handle custom API errors"""
        response = jsonify(error.to_dict())
        response.status_code = error.status_code
        return response
    
    @app.errorhandler(HTTPException)
    def handle_http_exception(error):
        """Handle HTTP exceptions"""
        logger.warning(f"HTTP exception: {error.code} - {error.description}")
        return jsonify({
            'success': False,
            'error': error.description,
            'request_id': g.get('request_id')
        }), error.code
    
    @app.errorhandler(IntegrityError)
    def handle_integrity_error(error):
        """Handle database integrity errors"""
        logger.error(f"Database integrity error: {str(error)}")
        
        # Check for common integrity violations
        error_msg = str(error.orig).lower()
        
        if 'unique' in error_msg or 'duplicate' in error_msg:
            message = 'Resource already exists'
            status_code = 409
        elif 'foreign key' in error_msg:
            message = 'Referenced resource does not exist'
            status_code = 400
        elif 'not null' in error_msg:
            message = 'Required field is missing'
            status_code = 400
        else:
            message = 'Database constraint violation'
            status_code = 400
        
        return jsonify({
            'success': False,
            'error': message,
            'request_id': g.get('request_id')
        }), status_code
    
    @app.errorhandler(OperationalError)
    def handle_operational_error(error):
        """Handle database operational errors"""
        logger.error(f"Database operational error: {str(error)}")
        return jsonify({
            'success': False,
            'error': 'Database connection error. Please try again.',
            'request_id': g.get('request_id')
        }), 503
    
    @app.errorhandler(ValueError)
    def handle_value_error(error):
        """Handle value errors"""
        logger.warning(f"Value error: {str(error)}")
        return jsonify({
            'success': False,
            'error': 'Invalid input value',
            'request_id': g.get('request_id')
        }), 400
    
    @app.errorhandler(Exception)
    def handle_unexpected_error(error):
        """Handle unexpected errors"""
        logger.exception(f"Unexpected error: {str(error)}")
        
        # Don't expose internal errors in production
        if app.config.get('DEBUG'):
            message = str(error)
        else:
            message = 'An unexpected error occurred'
        
        return jsonify({
            'success': False,
            'error': message,
            'request_id': g.get('request_id')
        }), 500
    
    @app.errorhandler(404)
    def handle_not_found(error):
        """Handle 404 errors — HTML for browsers, JSON for API clients"""
        from flask import request, send_from_directory
        if request.accept_mimetypes.accept_html and not request.path.startswith('/api/'):
            return send_from_directory(app.static_folder, '404.html'), 404
        return jsonify({
            'success': False,
            'error': 'Resource not found',
            'request_id': g.get('request_id')
        }), 404
    
    @app.errorhandler(405)
    def handle_method_not_allowed(error):
        """Handle 405 errors"""
        return jsonify({
            'success': False,
            'error': 'Method not allowed',
            'request_id': g.get('request_id')
        }), 405
    
    @app.errorhandler(500)
    def handle_internal_error(error):
        """Handle 500 errors"""
        logger.exception("Internal server error")
        return jsonify({
            'success': False,
            'error': 'Internal server error',
            'request_id': g.get('request_id')
        }), 500
