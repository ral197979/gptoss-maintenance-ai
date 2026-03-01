"""
AI Chatbot Service
CoachConnect v6.0.0

AI-powered customer support using OpenAI GPT-4 or Anthropic Claude
"""

import os
import time
import openai
from datetime import datetime

# Configure OpenAI
openai.api_key = os.getenv('OPENAI_API_KEY')

# Could also use Anthropic's API
ANTHROPIC_API_KEY = os.getenv('ANTHROPIC_API_KEY')


class AIChatbotService:
    """AI-powered chatbot service"""
    
    # System prompts for different contexts
    SYSTEM_PROMPTS = {
        'support': """You are a helpful customer support assistant for CoachConnect, a global coaching marketplace platform.

Your role:
- Help users find coaches
- Assist with booking sessions
- Answer questions about features
- Resolve account issues
- Provide platform guidance

Key features:
- Video/audio coaching sessions
- Calendar integration (Google/Outlook)
- Payment processing via Stripe
- 7 languages supported
- Video recording & AI transcription
- Zoom integration
- Referral program & promo codes

Guidelines:
- Be friendly, professional, and concise
- Provide specific, actionable help
- If you can't help, suggest contacting support
- Never share user data or make up information
- Guide users to appropriate features
- Ask clarifying questions when needed

Respond naturally and helpfully.""",
        
        'sales': """You are a sales assistant for CoachConnect. Help users understand our platform and encourage them to:
- Create an account
- Browse coaches
- Book their first session
- Become a coach (if interested)

Highlight benefits but don't be pushy. Be informative and helpful."""
    }
    
    @classmethod
    def get_ai_response(cls, messages, context='support', model='gpt-4', max_tokens=500):
        """
        Get AI response from OpenAI
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            context: Context for system prompt
            model: AI model to use
            max_tokens: Max tokens in response
        
        Returns:
            dict: Response with content, tokens, time
        """
        try:
            start_time = time.time()
            
            # Add system prompt
            system_prompt = cls.SYSTEM_PROMPTS.get(context, cls.SYSTEM_PROMPTS['support'])
            full_messages = [
                {'role': 'system', 'content': system_prompt}
            ] + messages
            
            # Call OpenAI API
            response = openai.ChatCompletion.create(
                model=model,
                messages=full_messages,
                max_tokens=max_tokens,
                temperature=0.7,
                top_p=0.9,
                frequency_penalty=0.5,
                presence_penalty=0.5
            )
            
            processing_time = time.time() - start_time
            
            return {
                'content': response.choices[0].message.content,
                'model': model,
                'tokens_used': response.usage.total_tokens,
                'processing_time': processing_time,
                'finish_reason': response.choices[0].finish_reason
            }
            
        except openai.error.RateLimitError:
            return {
                'error': True,
                'content': "I'm experiencing high demand right now. Please try again in a moment.",
                'error_type': 'rate_limit'
            }
        except openai.error.APIError as e:
            return {
                'error': True,
                'content': "I'm having trouble connecting right now. Please try again.",
                'error_type': 'api_error',
                'error_message': str(e)
            }
        except Exception as e:
            return {
                'error': True,
                'content': "Something went wrong. Please contact support if this continues.",
                'error_type': 'unknown',
                'error_message': str(e)
            }
    
    @classmethod
    def detect_intent(cls, message_content):
        """
        Detect user intent from message
        
        Returns:
            str: Intent category
        """
        content_lower = message_content.lower()
        
        # Intent keywords
        if any(word in content_lower for word in ['book', 'schedule', 'appointment', 'session']):
            return 'booking'
        elif any(word in content_lower for word in ['find', 'search', 'coach', 'trainer']):
            return 'search'
        elif any(word in content_lower for word in ['pay', 'payment', 'card', 'refund']):
            return 'payment'
        elif any(word in content_lower for word in ['help', 'support', 'problem', 'issue']):
            return 'support'
        elif any(word in content_lower for word in ['account', 'profile', 'settings']):
            return 'account'
        elif any(word in content_lower for word in ['price', 'cost', 'how much']):
            return 'pricing'
        elif any(word in content_lower for word in ['language', 'translate']):
            return 'language'
        else:
            return 'general'
    
    @classmethod
    def extract_entities(cls, message_content):
        """
        Extract entities from message
        
        Returns:
            dict: Extracted entities
        """
        entities = {}
        content_lower = message_content.lower()
        
        # Language detection
        languages = ['english', 'french', 'german', 'portuguese', 'chinese', 'arabic', 'hebrew']
        for lang in languages:
            if lang in content_lower:
                entities['language'] = lang
        
        # Specialty detection
        specialties = ['life coaching', 'business', 'sports', 'fitness', 'career', 'health']
        for specialty in specialties:
            if specialty in content_lower:
                entities['specialty'] = specialty
        
        return entities
    
    @classmethod
    def format_conversation_history(cls, messages, max_messages=10):
        """
        Format conversation history for AI context
        
        Args:
            messages: List of ChatMessage objects
            max_messages: Maximum messages to include
        
        Returns:
            list: Formatted messages for AI
        """
        formatted = []
        
        for msg in messages[-max_messages:]:
            formatted.append({
                'role': msg.role,
                'content': msg.content
            })
        
        return formatted
    
    @classmethod
    def get_suggested_actions(cls, intent):
        """
        Get suggested actions based on intent
        
        Returns:
            list: Action suggestions
        """
        suggestions = {
            'booking': [
                {'text': 'Browse Coaches', 'action': '/browse'},
                {'text': 'View My Sessions', 'action': '/sessions'}
            ],
            'search': [
                {'text': 'Browse All Coaches', 'action': '/browse'},
                {'text': 'Advanced Search', 'action': '/search'}
            ],
            'payment': [
                {'text': 'Payment Settings', 'action': '/settings/payment'},
                {'text': 'Transaction History', 'action': '/transactions'}
            ],
            'account': [
                {'text': 'Edit Profile', 'action': '/profile/edit'},
                {'text': 'Account Settings', 'action': '/settings'}
            ]
        }
        
        return suggestions.get(intent, [])
