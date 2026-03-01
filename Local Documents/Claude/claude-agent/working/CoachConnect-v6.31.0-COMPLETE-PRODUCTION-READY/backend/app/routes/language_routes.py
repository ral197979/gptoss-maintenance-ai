"""
Language Routes - API endpoints for multi-language support
"""
import logging
from flask import Blueprint, jsonify, request
from flask_jwt_extended import jwt_required, get_jwt_identity
from functools import wraps
from app.services.language_service import LanguageService
from app import limiter
from app.models.marketplace_models import User

logger = logging.getLogger(__name__)

language_bp = Blueprint('language', __name__, url_prefix='/api/v1/language')


def admin_required(fn):
    """Decorator to require admin role"""
    @wraps(fn)
    @jwt_required()
    def wrapper(*args, **kwargs):
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)

        if not user or user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403

        return fn(*args, **kwargs)
    return wrapper


@language_bp.route('/languages', methods=['GET'])
@limiter.limit("60 per minute")
def get_languages():
    """Get all active languages"""
    try:
        languages = LanguageService.get_all_active_languages()
        return jsonify({
            'success': True,
            'languages': [lang.to_dict() for lang in languages]
        }), 200
    except Exception as e:
        logger.error(f'Failed to get languages: {e}')
        return jsonify({'success': False, 'error': 'An internal error occurred'}), 500


@language_bp.route('/translations', methods=['GET'])
@limiter.limit("60 per minute")
def get_translations():
    """Get all translations for a language"""
    language_code = request.args.get('language', 'en')
    context = request.args.get('context')

    try:
        translations = LanguageService.get_translations(language_code, context)
        return jsonify({
            'success': True,
            'language': language_code,
            'context': context,
            'translations': translations
        }), 200
    except Exception as e:
        logger.error(f'Failed to get translations: {e}')
        return jsonify({'success': False, 'error': 'An internal error occurred'}), 500


@language_bp.route('/translate', methods=['GET'])
@limiter.limit("120 per minute")
def translate_key():
    """Get translation for a specific key"""
    language_code = request.args.get('language', 'en')
    key = request.args.get('key')
    default = request.args.get('default')

    if not key:
        return jsonify({'success': False, 'error': 'Key is required'}), 400

    try:
        translation = LanguageService.get_translation(language_code, key, default)
        return jsonify({
            'success': True,
            'key': key,
            'language': language_code,
            'translation': translation
        }), 200
    except Exception as e:
        logger.error(f'Failed to translate key: {e}')
        return jsonify({'success': False, 'error': 'An internal error occurred'}), 500


@language_bp.route('/user-preference', methods=['GET'])
@jwt_required()
@limiter.limit("30 per minute")
def get_user_language_preference():
    """Get current user's language preference"""
    try:
        user_id = get_jwt_identity()
        language_code = LanguageService.get_user_language(user_id)

        return jsonify({
            'success': True,
            'language_code': language_code
        }), 200
    except Exception as e:
        logger.error(f'Failed to get user language preference: {e}')
        return jsonify({'success': False, 'error': 'An internal error occurred'}), 500


@language_bp.route('/user-preference', methods=['POST'])
@jwt_required()
@limiter.limit("10 per minute")
def set_user_language_preference():
    """Set current user's language preference"""
    data = request.get_json()

    if not data or 'language_code' not in data:
        return jsonify({'success': False, 'error': 'Language code is required'}), 400

    try:
        user_id = get_jwt_identity()
        language_code = data['language_code']

        preference = LanguageService.set_user_language(user_id, language_code)

        return jsonify({
            'success': True,
            'message': 'Language preference updated',
            'preference': preference.to_dict()
        }), 200
    except ValueError as e:
        logger.warning(f'Invalid language preference request: {e}')
        return jsonify({'success': False, 'error': 'Invalid request data'}), 400
    except Exception as e:
        logger.error(f'Failed to set user language preference: {e}')
        return jsonify({'success': False, 'error': 'An internal error occurred'}), 500


@language_bp.route('/bulk-translate', methods=['POST'])
@limiter.limit("30 per minute")
def bulk_translate():
    """Get multiple translations at once"""
    data = request.get_json()

    if not data or 'keys' not in data:
        return jsonify({'success': False, 'error': 'Keys array is required'}), 400

    language_code = data.get('language', 'en')
    keys = data['keys']

    if not isinstance(keys, list):
        return jsonify({'success': False, 'error': 'Keys must be an array'}), 400

    try:
        translations = {}
        for key in keys:
            translations[key] = LanguageService.get_translation(language_code, key, key)

        return jsonify({
            'success': True,
            'language': language_code,
            'translations': translations
        }), 200
    except Exception as e:
        logger.error(f'Failed to bulk translate: {e}')
        return jsonify({'success': False, 'error': 'An internal error occurred'}), 500


# Admin-only routes
@language_bp.route('/admin/set-translation', methods=['POST'])
@admin_required
@limiter.limit("30 per minute")
def admin_set_translation():
    """Set or update a translation (admin only)"""
    data = request.get_json()

    required_fields = ['language_code', 'key', 'value']
    if not data or not all(field in data for field in required_fields):
        return jsonify({'success': False, 'error': 'language_code, key, and value are required'}), 400

    try:
        language_code = data['language_code']
        key = data['key']
        value = data['value']
        context = data.get('context')

        translation = LanguageService.set_translation(language_code, key, value, context)

        return jsonify({
            'success': True,
            'message': 'Translation saved',
            'translation': translation.to_dict()
        }), 200
    except ValueError as e:
        logger.warning(f'Invalid translation request: {e}')
        return jsonify({'success': False, 'error': 'Invalid request data'}), 400
    except Exception as e:
        logger.error(f'Failed to set translation: {e}')
        return jsonify({'success': False, 'error': 'An internal error occurred'}), 500


@language_bp.route('/admin/bulk-load', methods=['POST'])
@admin_required
@limiter.limit("10 per minute")
def admin_bulk_load_translations():
    """Bulk load translations from JSON (admin only)"""
    data = request.get_json()

    if not data or 'language_code' not in data or 'translations' not in data:
        return jsonify({'success': False, 'error': 'language_code and translations dict are required'}), 400

    try:
        language_code = data['language_code']
        translations = data['translations']
        context = data.get('context')

        LanguageService.load_translations_from_dict(language_code, translations, context)

        return jsonify({
            'success': True,
            'message': f'Loaded {len(translations)} translations for {language_code}'
        }), 200
    except ValueError as e:
        logger.warning(f'Invalid bulk load request: {e}')
        return jsonify({'success': False, 'error': 'Invalid request data'}), 400
    except Exception as e:
        logger.error(f'Failed to bulk load translations: {e}')
        return jsonify({'success': False, 'error': 'An internal error occurred'}), 500
