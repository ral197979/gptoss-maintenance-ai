"""
AI Chatbot API Routes - v6.7.0
Conversational assistant for booking, search, and support
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from app.services.chatbot_service import ChatbotAssistant

chatbot_bp = Blueprint('chatbot', __name__, url_prefix='/api/v1/chatbot')

# Global chatbot instance
chatbot = ChatbotAssistant()


@chatbot_bp.route('/message', methods=['POST'])
def send_message():
    """
    Send message to chatbot
    
    Body:
        {
            "message": "I need a fitness coach",
            "conversation_id": "optional-uuid"
        }
    """
    try:
        data = request.get_json()
        message = data.get('message')
        
        if not message:
            return jsonify({'error': 'message required'}), 400
        
        conversation_id = data.get('conversation_id')
        
        # Try to get user ID if authenticated
        user_id = None
        try:
            user_id = get_jwt_identity()
        except:
            pass
        
        # Process message
        response = chatbot.process_message(
            message=message,
            user_id=user_id,
            conversation_id=conversation_id
        )
        
        return jsonify({
            'success': True,
            'data': response
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error processing chatbot message: {str(e)}")
        return jsonify({'error': 'Failed to process message'}), 500


@chatbot_bp.route('/faq/<question_key>', methods=['GET'])
def get_faq(question_key):
    """Get FAQ response"""
    try:
        response = chatbot.get_faq_response(question_key)
        
        return jsonify({
            'success': True,
            'data': {
                'question_key': question_key,
                'response': response
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting FAQ: {str(e)}")
        return jsonify({'error': 'Failed to get FAQ'}), 500


@chatbot_bp.route('/suggestions', methods=['GET'])
def get_suggestions():
    """Get conversation starter suggestions"""
    try:
        suggestions = [
            {
                'text': 'Find me a coach',
                'intent': 'coach_search'
            },
            {
                'text': 'Book a session',
                'intent': 'booking_inquiry'
            },
            {
                'text': 'How much does it cost?',
                'intent': 'pricing_question'
            },
            {
                'text': 'How does CoachConnect work?',
                'intent': 'faq'
            },
            {
                'text': 'I need help with my account',
                'intent': 'account_question'
            }
        ]
        
        return jsonify({
            'success': True,
            'data': {
                'suggestions': suggestions
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting suggestions: {str(e)}")
        return jsonify({'error': 'Failed to get suggestions'}), 500
