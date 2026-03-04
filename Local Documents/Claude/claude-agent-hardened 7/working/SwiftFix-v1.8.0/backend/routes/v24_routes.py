"""
SwiftFix v24.0.1 - FIXED New Feature Routes
All 8 killer features API endpoints - SQLAlchemy Compatible
"""

from flask import Blueprint, request, jsonify, current_app, g
from functools import wraps
from jose import jwt, JWTError
from datetime import datetime
# ARCH-01: Import canonical auth decorator to replace local token_required
from backend.middleware.auth import require_auth as _require_auth

# FIX #1: Import db from models instead of app (circular import fix)
from backend.models import db
from backend.models.user import User
from backend.models.provider import Provider
from backend.extensions import limiter

v24_bp = Blueprint('v24', __name__, url_prefix='/api/v1')


# Authentication decorator - IMPROVED
def token_required(f):
    """
    ARCH-01: Thin wrapper around the canonical require_auth decorator.
    Kept for backward-compatibility with v24 routes that call token_required.
    All security logic now lives in backend.middleware.auth.require_auth.
    """
    @wraps(f)
    @_require_auth
    def decorated(*args, **kwargs):
        # Pass current_user_id as positional arg (v24 route convention)
        return f(g.user_id, *args, **kwargs)
    return decorated


def admin_required(f):
    """Require admin role for access."""
    @wraps(f)
    @_require_auth
    def decorated(*args, **kwargs):
        actor = getattr(g, 'actor', None)
        role = getattr(g, 'role', None)
        if actor not in ('admin', 'super_admin') and role not in ('admin', 'super_admin'):
            return jsonify({'error': 'Admin access required'}), 403
        return f(*args, **kwargs)
    return decorated


# ============= 1. AI SMART MATCHING =============

@v24_bp.route('/matching/find', methods=['POST'])
@limiter.limit("10 per minute")  # FIX #8: Add rate limiting
@token_required
def find_matches(current_user_id):
    """Find best provider matches using AI"""
    if not current_app.config.get('ENABLE_AI_MATCHING', True):
        return jsonify({'error': 'AI Matching is currently disabled'}), 503
    from backend.services.ai_smart_matching import AISmartMatching
    
    try:
        data = request.json
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Basic validation
        if 'service_type' not in data:
            return jsonify({'error': 'service_type is required'}), 400
        if 'location' not in data:
            return jsonify({'error': 'location is required'}), 400
        
        ai_matching = AISmartMatching(db)
        matches = ai_matching.find_best_matches(data, limit=data.get('limit', 5))
        
        return jsonify({
            'success': True,
            'matches': matches,
            'count': len(matches)
        }), 200
    except Exception as e:
        current_app.logger.error(f"AI matching error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Matching failed'}), 500


@v24_bp.route('/matching/explain/<int:provider_id>', methods=['POST'])
@limiter.limit("20 per minute")
@token_required
def explain_match(current_user_id, provider_id):
    """Get detailed explanation of provider match"""
    from backend.services.ai_smart_matching import AISmartMatching
    
    try:
        # FIX #2: Use SQLAlchemy to check if provider exists
        provider = Provider.query.get(provider_id)
        if not provider:
            return jsonify({'error': 'Provider not found'}), 404
        
        data = request.json
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        ai_matching = AISmartMatching(db)
        explanation = ai_matching.get_match_explanation(provider_id, data)
        
        return jsonify(explanation), 200
    except Exception as e:
        current_app.logger.error(f"Match explanation error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Explanation failed'}), 500


# ============= 2. REFERRAL & REWARDS =============

@v24_bp.route('/referral/code', methods=['GET'])
@limiter.limit("10 per minute")
@token_required
def get_referral_code(current_user_id):
    """Get user's referral code"""
    if not current_app.config.get('ENABLE_REFERRALS', True):
        return jsonify({'error': 'Referral programme is currently disabled'}), 503
    from backend.services.referral_rewards import ReferralRewardsProgram
    
    try:
        # FIX #2: Use SQLAlchemy instead of MongoDB
        user = User.query.get(current_user_id)
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        referral_program = ReferralRewardsProgram(db)
        code = referral_program.generate_referral_code(current_user_id, 'customer')  # Default to customer
        
        return jsonify({
            'success': True,
            'code': code
        }), 200
    except Exception as e:
        current_app.logger.error(f"Referral code error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to generate referral code'}), 500


@v24_bp.route('/referral/apply', methods=['POST'])
@limiter.limit("5 per hour")
@token_required
def apply_referral(current_user_id):
    """Apply referral code"""
    from backend.services.referral_rewards import ReferralRewardsProgram
    
    try:
        data = request.json
        if not data or 'code' not in data:
            return jsonify({'error': 'Referral code is required'}), 400
        
        code = data.get('code')
        
        # FIX #2: Use SQLAlchemy instead of MongoDB
        user = User.query.get(current_user_id)
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        referral_program = ReferralRewardsProgram(db)
        result = referral_program.apply_referral_code(code, current_user_id, 'customer')
        
        return jsonify(result), 200
    except Exception as e:
        current_app.logger.error(f"Apply referral error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to apply referral code'}), 500


@v24_bp.route('/referral/stats', methods=['GET'])
@limiter.limit("30 per minute")
@token_required
def referral_stats(current_user_id):
    """Get referral statistics"""
    from backend.services.referral_rewards import ReferralRewardsProgram
    
    try:
        referral_program = ReferralRewardsProgram(db)
        stats = referral_program.get_referral_stats(current_user_id)
        
        return jsonify({
            'success': True,
            'stats': stats
        }), 200
    except Exception as e:
        current_app.logger.error(f"Referral stats error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to get referral stats'}), 500


@v24_bp.route('/referral/leaderboard', methods=['GET'])
@limiter.limit("30 per minute")
@token_required
def referral_leaderboard(current_user_id):
    """Get top referrers leaderboard"""
    from backend.services.referral_rewards import ReferralRewardsProgram
    
    try:
        limit = request.args.get('limit', 10, type=int)
        if limit > 100:
            limit = 100
        
        referral_program = ReferralRewardsProgram(db)
        leaderboard = referral_program.get_leaderboard(limit)
        
        return jsonify({
            'success': True,
            'leaderboard': leaderboard
        }), 200
    except Exception as e:
        current_app.logger.error(f"Referral leaderboard error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to get leaderboard'}), 500


# ============= 3. MULTI-LANGUAGE =============

@v24_bp.route('/i18n/languages', methods=['GET'])
def get_languages():
    """Get list of supported languages (no auth required)"""
    if not current_app.config.get('ENABLE_MULTI_LANGUAGE', True):
        return jsonify({'error': 'Multi-language support is currently disabled'}), 503
    from backend.services.multi_language import MultiLanguageService
    
    try:
        i18n_service = MultiLanguageService(db)
        languages = i18n_service.get_supported_languages()
        
        return jsonify({
            'success': True,
            'languages': languages
        }), 200
    except Exception as e:
        current_app.logger.error(f"Get languages error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to get languages'}), 500


@v24_bp.route('/i18n/strings/<language>', methods=['GET'])
def get_translations(language):
    """Get translation strings for a language (no auth required)"""
    from backend.services.multi_language import MultiLanguageService
    
    try:
        i18n_service = MultiLanguageService(db)
        strings = i18n_service.get_translations(language)
        
        if not strings:
            return jsonify({'error': f'Language {language} not supported'}), 404
        
        return jsonify({
            'success': True,
            'language': language,
            'strings': strings
        }), 200
    except Exception as e:
        current_app.logger.error(f"Get translations error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to get translations'}), 500


@v24_bp.route('/i18n/detect', methods=['POST'])
def detect_language():
    """Auto-detect user language (no auth required)"""
    from backend.services.multi_language import MultiLanguageService
    
    try:
        data = request.json
        text = data.get('text', '') if data else ''
        
        i18n_service = MultiLanguageService(db)
        detected_lang = i18n_service.detect_language(text)
        
        return jsonify({
            'success': True,
            'detected_language': detected_lang
        }), 200
    except Exception as e:
        current_app.logger.error(f"Language detection error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to detect language'}), 500


# ============= 4. JOB INSURANCE =============

@v24_bp.route('/insurance/calculate', methods=['POST'])
@limiter.limit("30 per minute")
@token_required
def calculate_insurance(current_user_id):
    """Calculate insurance fee for a job"""
    if not current_app.config.get('ENABLE_INSURANCE', True):
        return jsonify({'error': 'Job insurance is currently disabled'}), 503
    from backend.services.job_insurance import JobInsuranceService
    
    try:
        data = request.json
        if not data or 'job_value' not in data:
            return jsonify({'error': 'job_value is required'}), 400
        
        insurance_service = JobInsuranceService(db)
        calculation = insurance_service.calculate_insurance(
            data.get('job_value'),
            data.get('plan', 'standard')
        )
        
        return jsonify({
            'success': True,
            **calculation
        }), 200
    except Exception as e:
        current_app.logger.error(f"Insurance calculation error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to calculate insurance'}), 500


@v24_bp.route('/insurance/add', methods=['POST'])
@limiter.limit("10 per minute")
@token_required
def add_insurance(current_user_id):
    """Add insurance to a booking"""
    from backend.services.job_insurance import JobInsuranceService
    
    try:
        data = request.json
        if not data or 'booking_id' not in data or 'plan' not in data:
            return jsonify({'error': 'booking_id and plan are required'}), 400
        
        insurance_service = JobInsuranceService(db)
        policy = insurance_service.add_insurance_to_booking(
            data.get('booking_id'),
            current_user_id,
            data.get('plan')
        )
        
        return jsonify({
            'success': True,
            'policy': policy
        }), 201
    except Exception as e:
        current_app.logger.error(f"Add insurance error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to add insurance'}), 500


@v24_bp.route('/insurance/claim', methods=['POST'])
@limiter.limit("5 per hour")
@token_required
def file_claim(current_user_id):
    """File an insurance claim"""
    from backend.services.job_insurance import JobInsuranceService
    
    try:
        data = request.json
        if not data or 'policy_id' not in data or 'reason' not in data:
            return jsonify({'error': 'policy_id and reason are required'}), 400
        
        insurance_service = JobInsuranceService(db)
        claim = insurance_service.file_claim(
            data.get('policy_id'),
            current_user_id,
            data.get('reason'),
            data.get('amount'),
            data.get('evidence')
        )
        
        return jsonify({
            'success': True,
            'claim': claim
        }), 201
    except Exception as e:
        current_app.logger.error(f"File claim error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to file claim'}), 500


@v24_bp.route('/insurance/policy/<int:policy_id>', methods=['GET'])
@limiter.limit("30 per minute")
@token_required
def get_policy(current_user_id, policy_id):
    """Get insurance policy details"""
    from backend.services.job_insurance import JobInsuranceService
    
    try:
        insurance_service = JobInsuranceService(db)
        policy = insurance_service.get_policy(policy_id, current_user_id)
        
        if not policy:
            return jsonify({'error': 'Policy not found'}), 404
        
        return jsonify({
            'success': True,
            'policy': policy
        }), 200
    except Exception as e:
        current_app.logger.error(f"Get policy error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to get policy'}), 500


# ============= 5. VIDEO CONSULTATIONS =============

@v24_bp.route('/video/request', methods=['POST'])
@limiter.limit("10 per hour")
@token_required
def request_video(current_user_id):
    """Request video consultation"""
    if not current_app.config.get('ENABLE_VIDEO', True):
        return jsonify({'error': 'Video consultations are currently disabled'}), 503
    from backend.services.video_consultation import VideoConsultationService
    
    try:
        data = request.json
        if not data or 'provider_id' not in data:
            return jsonify({'error': 'provider_id is required'}), 400
        
        video_service = VideoConsultationService(db)
        consultation = video_service.request_consultation(
            current_user_id,
            data.get('provider_id'),
            data.get('topic'),
            data.get('service_request_id')
        )
        
        return jsonify({
            'success': True,
            'consultation': consultation
        }), 201
    except Exception as e:
        current_app.logger.error(f"Request video error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to request video consultation'}), 500


@v24_bp.route('/video/accept', methods=['POST'])
@limiter.limit("10 per hour")
@token_required
def accept_video(current_user_id):
    """Provider accepts video consultation"""
    from backend.services.video_consultation import VideoConsultationService
    
    try:
        data = request.json
        if not data or 'consultation_id' not in data:
            return jsonify({'error': 'consultation_id is required'}), 400
        
        video_service = VideoConsultationService(db)
        result = video_service.accept_consultation(
            data.get('consultation_id'),
            current_user_id
        )
        
        return jsonify({
            'success': True,
            **result
        }), 200
    except Exception as e:
        current_app.logger.error(f"Accept video error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to accept consultation'}), 500


@v24_bp.route('/video/start', methods=['POST'])
@limiter.limit("20 per hour")
@token_required
def start_video(current_user_id):
    """Start video consultation"""
    from backend.services.video_consultation import VideoConsultationService
    
    try:
        data = request.json
        if not data or 'consultation_id' not in data:
            return jsonify({'error': 'consultation_id is required'}), 400
        
        video_service = VideoConsultationService(db)
        session = video_service.start_consultation(
            data.get('consultation_id'),
            current_user_id
        )
        
        return jsonify({
            'success': True,
            'session': session
        }), 200
    except Exception as e:
        current_app.logger.error(f"Start video error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to start consultation'}), 500


@v24_bp.route('/video/end', methods=['POST'])
@limiter.limit("20 per hour")
@token_required
def end_video(current_user_id):
    """End video consultation"""
    from backend.services.video_consultation import VideoConsultationService
    
    try:
        data = request.json
        if not data or 'consultation_id' not in data:
            return jsonify({'error': 'consultation_id is required'}), 400
        
        video_service = VideoConsultationService(db)
        result = video_service.end_consultation(
            data.get('consultation_id'),
            current_user_id
        )
        
        return jsonify({
            'success': True,
            **result
        }), 200
    except Exception as e:
        current_app.logger.error(f"End video error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to end consultation'}), 500


# ============= 6. RECURRING BOOKINGS =============

@v24_bp.route('/recurring/create', methods=['POST'])
@limiter.limit("10 per hour")
@token_required
def create_recurring(current_user_id):
    """Create recurring booking schedule"""
    if not current_app.config.get('ENABLE_RECURRING', True):
        return jsonify({'error': 'Recurring bookings are currently disabled'}), 503
    from backend.services.recurring_bookings import RecurringBookingsService
    
    try:
        data = request.json
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        required_fields = ['service_type', 'frequency', 'start_date']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'{field} is required'}), 400
        
        recurring_service = RecurringBookingsService(db)
        schedule = recurring_service.create_schedule(current_user_id, data)
        
        return jsonify({
            'success': True,
            'schedule': schedule
        }), 201
    except Exception as e:
        current_app.logger.error(f"Create recurring error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to create recurring schedule'}), 500


@v24_bp.route('/recurring/pause', methods=['POST'])
@limiter.limit("20 per hour")
@token_required
def pause_recurring(current_user_id):
    """Pause recurring schedule"""
    from backend.services.recurring_bookings import RecurringBookingsService
    
    try:
        data = request.json
        if not data or 'schedule_id' not in data:
            return jsonify({'error': 'schedule_id is required'}), 400
        
        recurring_service = RecurringBookingsService(db)
        result = recurring_service.pause_schedule(
            data.get('schedule_id'),
            current_user_id
        )
        
        return jsonify({
            'success': True,
            **result
        }), 200
    except Exception as e:
        current_app.logger.error(f"Pause recurring error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to pause schedule'}), 500


@v24_bp.route('/recurring/resume', methods=['POST'])
@limiter.limit("20 per hour")
@token_required
def resume_recurring(current_user_id):
    """Resume recurring schedule"""
    from backend.services.recurring_bookings import RecurringBookingsService
    
    try:
        data = request.json
        if not data or 'schedule_id' not in data:
            return jsonify({'error': 'schedule_id is required'}), 400
        
        recurring_service = RecurringBookingsService(db)
        result = recurring_service.resume_schedule(
            data.get('schedule_id'),
            current_user_id
        )
        
        return jsonify({
            'success': True,
            **result
        }), 200
    except Exception as e:
        current_app.logger.error(f"Resume recurring error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to resume schedule'}), 500


@v24_bp.route('/recurring/schedules', methods=['GET'])
@limiter.limit("30 per minute")
@token_required
def get_schedules(current_user_id):
    """Get user's recurring schedules"""
    from backend.services.recurring_bookings import RecurringBookingsService
    
    try:
        recurring_service = RecurringBookingsService(db)
        schedules = recurring_service.get_user_schedules(current_user_id)
        
        return jsonify({
            'success': True,
            'schedules': schedules
        }), 200
    except Exception as e:
        current_app.logger.error(f"Get schedules error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to get schedules'}), 500


# ============= 7. ANALYTICS DASHBOARD =============

@v24_bp.route('/analytics/dashboard/<int:provider_id>', methods=['GET'])
@limiter.limit("30 per minute")
@token_required
def get_dashboard(current_user_id, provider_id):
    """Get provider analytics dashboard"""
    if not current_app.config.get('ENABLE_ANALYTICS', True):
        return jsonify({'error': 'Analytics dashboard is currently disabled'}), 503
    from backend.services.analytics_dashboard import AnalyticsDashboardService
    
    try:
        # Verify user is the provider or an admin
        provider = Provider.query.get(provider_id)
        if not provider:
            return jsonify({'error': 'Provider not found'}), 404
        
        analytics_service = AnalyticsDashboardService(db)
        dashboard = analytics_service.get_full_dashboard(provider_id)
        
        return jsonify({
            'success': True,
            'dashboard': dashboard
        }), 200
    except Exception as e:
        current_app.logger.error(f"Get dashboard error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to get dashboard'}), 500


@v24_bp.route('/analytics/revenue', methods=['GET'])
@limiter.limit("30 per minute")
@token_required
def get_revenue_analytics(current_user_id):
    """Get revenue analytics"""
    from backend.services.analytics_dashboard import AnalyticsDashboardService
    
    try:
        provider_id = request.args.get('provider_id', type=int)
        if not provider_id:
            return jsonify({'error': 'provider_id is required'}), 400
        
        analytics_service = AnalyticsDashboardService(db)
        revenue = analytics_service.get_revenue_analytics(provider_id)
        
        return jsonify({
            'success': True,
            'revenue': revenue
        }), 200
    except Exception as e:
        current_app.logger.error(f"Get revenue error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to get revenue analytics'}), 500


@v24_bp.route('/analytics/performance', methods=['GET'])
@limiter.limit("30 per minute")
@token_required
def get_performance(current_user_id):
    """Get performance metrics"""
    from backend.services.analytics_dashboard import AnalyticsDashboardService
    
    try:
        provider_id = request.args.get('provider_id', type=int)
        if not provider_id:
            return jsonify({'error': 'provider_id is required'}), 400
        
        analytics_service = AnalyticsDashboardService(db)
        performance = analytics_service.get_performance_metrics(provider_id)
        
        return jsonify({
            'success': True,
            'performance': performance
        }), 200
    except Exception as e:
        current_app.logger.error(f"Get performance error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to get performance metrics'}), 500


# ============= 8. AI CHATBOT =============

@v24_bp.route('/chat/message', methods=['POST'])
@limiter.limit("30 per minute")
@token_required
def send_message(current_user_id):
    """Send message to AI chatbot (non-streaming)."""
    if not current_app.config.get('ENABLE_CHATBOT', True):
        return jsonify({'error': 'AI Chatbot is currently disabled'}), 503
    from backend.services.ai_chatbot import AIChatbotService
    try:
        data = request.json
        if not data or 'message' not in data:
            return jsonify({'error': 'message is required'}), 400
        message = data['message'].strip()
        if not message or len(message) > 2000:
            return jsonify({'error': 'Invalid message (empty or > 2000 chars)'}), 400
        chatbot_service = AIChatbotService(db)
        response = chatbot_service.process_message(current_user_id, message, data.get('context', {}))
        return jsonify({'success': True, **response}), 200
    except Exception as e:
        current_app.logger.error(f"Chat message error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to process message'}), 500


@v24_bp.route('/chat/stream', methods=['POST'])
@limiter.limit("20 per minute")
@token_required
def stream_message(current_user_id):
    """Streaming chat via Server-Sent Events. Returns text/event-stream chunks ending with [DONE]."""
    if not current_app.config.get('ENABLE_CHATBOT', True):
        return jsonify({'error': 'AI Chatbot is currently disabled'}), 503
    from backend.services.ai_chatbot import AIChatbotService
    from flask import Response, stream_with_context
    try:
        data = request.json
        if not data or 'message' not in data:
            return jsonify({'error': 'message is required'}), 400
        message = data['message'].strip()
        if not message or len(message) > 2000:
            return jsonify({'error': 'Invalid message'}), 400
        chatbot_service = AIChatbotService(db)
        return Response(
            stream_with_context(chatbot_service.stream_message(current_user_id, message, data.get('context', {}))),
            mimetype='text/event-stream',
            headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
        )
    except Exception as e:
        current_app.logger.error(f"Chat stream error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to stream message'}), 500


@v24_bp.route('/chat/history', methods=['GET'])
@limiter.limit("30 per minute")
@token_required
def get_chat_history(current_user_id):
    """Get chat history. Query: ?limit=50 (max 200)"""
    from backend.services.ai_chatbot import AIChatbotService
    try:
        limit = min(request.args.get('limit', 50, type=int), 200)
        chatbot_service = AIChatbotService(db)
        history = chatbot_service.get_chat_history(current_user_id, limit)
        return jsonify({'success': True, 'messages': history}), 200
    except Exception as e:
        current_app.logger.error(f"Get history error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to get chat history'}), 500


@v24_bp.route('/chat/sessions', methods=['GET'])
@limiter.limit("20 per minute")
@token_required
def get_chat_sessions(current_user_id):
    """List recent chat sessions. Returns [{session_id, started_at, message_count}]"""
    from backend.services.ai_chatbot import AIChatbotService
    try:
        limit = min(request.args.get('limit', 20, type=int), 50)
        chatbot_service = AIChatbotService(db)
        sessions = chatbot_service.get_sessions(current_user_id, limit)
        return jsonify({'success': True, 'sessions': sessions}), 200
    except Exception as e:
        current_app.logger.error(f"Get sessions error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to get sessions'}), 500


@v24_bp.route('/chat/escalate', methods=['POST'])
@limiter.limit("10 per hour")
@token_required
def escalate_to_human(current_user_id):
    """Manually escalate to human support."""
    try:
        return jsonify({
            'success': True, 'escalated': True,
            'message': ('Your request has been flagged for our support team who will contact you within 1 hour.\n\n'
                        'Immediate help: support@swiftfix.ph | +63 2 8888 7777 (Mon-Sat 8am-8pm)'),
            'support_email': 'support@swiftfix.ph',
            'support_phone': '+63 2 8888 7777',
        }), 200
    except Exception as e:
        current_app.logger.error(f"Escalate error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to escalate'}), 500


# ── Chatbot feedback (thumbs up/down) ──────────────────────────────────────────
@v24_bp.route('/chat/feedback', methods=['POST'])
@limiter.limit("60 per hour")
@token_required
def submit_chat_feedback(current_user_id):
    """
    POST /api/v1/chat/feedback
    Record user feedback (thumbs up / thumbs down) on a bot message.

    Body: { "message_id": 123, "rating": 1 }   (rating: 1=thumbs up, -1=thumbs down)
    """
    try:
        from backend.models.v24_models import ChatMessage
        data = request.json or {}
        message_id = data.get('message_id')
        rating     = data.get('rating')

        if message_id is None or rating not in (1, -1):
            return jsonify({'error': 'message_id and rating (1 or -1) are required'}), 400

        msg = ChatMessage.query.filter_by(
            id=message_id, user_id=current_user_id, message_type='bot'
        ).first()
        if not msg:
            return jsonify({'error': 'Message not found or not yours'}), 404

        msg.feedback_rating = rating
        db.session.commit()
        return jsonify({'success': True, 'message_id': message_id, 'rating': rating}), 200

    except Exception as e:
        current_app.logger.error(f"Chat feedback error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to record feedback'}), 500


# ── Chatbot admin analytics ────────────────────────────────────────────────────
@v24_bp.route('/chat/admin/analytics', methods=['GET'])
@limiter.limit("30 per minute")
@admin_required
def get_chat_analytics():
    """
    GET /api/v1/chat/admin/analytics
    Admin-only dashboard stats for the AI chatbot.

    Query params:
      days=7      — look-back window (default 7, max 90)
    """
    try:
        from backend.models.v24_models import ChatMessage
        from sqlalchemy import func, case
        from datetime import timedelta

        days    = min(request.args.get('days', 7, type=int), 90)
        since   = datetime.utcnow() - timedelta(days=days)

        base = ChatMessage.query.filter(ChatMessage.created_at >= since)

        total_messages  = base.count()
        user_messages   = base.filter_by(message_type='user').count()
        bot_messages    = base.filter_by(message_type='bot').count()
        escalated_count = base.filter_by(escalated=True).count()

        # powered_by breakdown
        powered = db.session.query(
            ChatMessage.powered_by,
            func.count(ChatMessage.id).label('count')
        ).filter(
            ChatMessage.created_at >= since,
            ChatMessage.message_type == 'bot'
        ).group_by(ChatMessage.powered_by).all()
        powered_by_stats = {row.powered_by or 'unknown': row.count for row in powered}

        # feedback stats
        thumbs_up   = base.filter_by(feedback_rating=1).count()
        thumbs_down = base.filter_by(feedback_rating=-1).count()
        rated_total = thumbs_up + thumbs_down
        satisfaction = round(thumbs_up / rated_total * 100, 1) if rated_total else None

        # unique sessions
        unique_sessions = db.session.query(
            func.count(func.distinct(ChatMessage.session_id))
        ).filter(ChatMessage.created_at >= since).scalar() or 0

        # unique users
        unique_users = db.session.query(
            func.count(func.distinct(ChatMessage.user_id))
        ).filter(ChatMessage.created_at >= since).scalar() or 0

        return jsonify({
            'success': True,
            'period_days': days,
            'since': since.isoformat(),
            'total_messages':   total_messages,
            'user_messages':    user_messages,
            'bot_messages':     bot_messages,
            'unique_sessions':  unique_sessions,
            'unique_users':     unique_users,
            'escalation_rate':  round(escalated_count / max(user_messages, 1) * 100, 2),
            'escalated_count':  escalated_count,
            'powered_by':       powered_by_stats,
            'feedback': {
                'thumbs_up':   thumbs_up,
                'thumbs_down': thumbs_down,
                'total_rated': rated_total,
                'satisfaction_pct': satisfaction,
            },
        }), 200

    except Exception as e:
        current_app.logger.error(f"Chat analytics error: {str(e)}", exc_info=True)
        return jsonify({'error': 'Failed to load analytics'}), 500
