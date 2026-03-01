"""
AI Chatbot Assistant - v6.7.0
NLP-powered chatbot for FAQ, booking assistance, and coach search
"""

import logging
from typing import Dict, List
import re

logger = logging.getLogger(__name__)


class ChatbotAssistant:
    """
    AI-powered chatbot assistant
    - Intent recognition
    - Entity extraction
    - Context management
    - Automated responses
    """
    
    # Intent patterns
    INTENTS = {
        'greeting': [
            r'\b(hi|hello|hey|good morning|good afternoon)\b',
            r'\bhow are you\b'
        ],
        'booking_inquiry': [
            r'\b(book|schedule|appointment|session|reservation)\b',
            r'\bwhen (can|could) (i|we)\b',
            r'\bavailable (times|slots|dates)\b'
        ],
        'coach_search': [
            r'\b(find|search|looking for|need) (a |an )?(coach|trainer|instructor)\b',
            r'\bwho (teaches|specializes|coaches)\b',
            r'\brecommend (a |an )?(coach|trainer)\b'
        ],
        'pricing_question': [
            r'\bhow much\b',
            r'\b(price|cost|rate|fee)\b',
            r'\bexpensive\b',
            r'\baffordable\b'
        ],
        'cancellation': [
            r'\b(cancel|refund)\b',
            r'\bcan[^a-z]t make it\b'
        ],
        'technical_support': [
            r'\b(help|support|problem|issue|error)\b',
            r'\b(not working|broken|bug)\b'
        ],
        'account_question': [
            r'\baccount\b',
            r'\bprofile\b',
            r'\bsettings\b',
            r'\b(login|sign in|password)\b'
        ]
    }
    
    # FAQ responses
    FAQ_RESPONSES = {
        'how_it_works': """CoachConnect connects you with professional coaches in 50+ specialties. Here's how:
1. Browse coaches by specialty
2. Book a session at a time that works for you
3. Meet via HD video call
4. Track your progress and achieve your goals

Ready to get started?""",
        
        'payment_methods': """We accept:
• Credit/debit cards (Visa, Mastercard, Amex)
• PayPal
• Apple Pay / Google Pay
• Split payments available for group sessions

All payments are secure and encrypted.""",
        
        'cancellation_policy': """Our cancellation policy:
• Free cancellation up to 24 hours before session
• 50% refund for cancellations 12-24 hours before
• No refund for cancellations less than 12 hours before
• Coaches can offer more flexible policies

Need to cancel a booking?""",
        
        'session_duration': """Session lengths:
• 30 minutes - Quick coaching
• 60 minutes - Standard session (most popular)
• 90 minutes - Deep dive
• 120 minutes - Intensive session

Most coaches offer flexible durations.""",
        
        'video_requirements': """For the best experience:
• Stable internet (5+ Mbps)
• Webcam and microphone
• Chrome, Firefox, or Safari browser
• Quiet environment
• Good lighting

We provide HD video, screen sharing, and recording options."""
    }
    
    def __init__(self):
        self.context = {}
    
    def process_message(
        self,
        message: str,
        user_id: int = None,
        conversation_id: str = None
    ) -> Dict:
        """
        Process user message and generate response
        
        Args:
            message: User's message
            user_id: Optional user ID for personalization
            conversation_id: Optional conversation ID for context
            
        Returns:
            Dict with response and actions
        """
        message_lower = message.lower().strip()
        
        # Detect intent
        intent = self._detect_intent(message_lower)
        
        # Extract entities
        entities = self._extract_entities(message_lower)
        
        # Generate response based on intent
        if intent == 'greeting':
            response = self._handle_greeting(user_id)
        
        elif intent == 'booking_inquiry':
            response = self._handle_booking_inquiry(entities, user_id)
        
        elif intent == 'coach_search':
            response = self._handle_coach_search(entities, user_id)
        
        elif intent == 'pricing_question':
            response = self._handle_pricing_question(entities)
        
        elif intent == 'cancellation':
            response = self._handle_cancellation(user_id)
        
        elif intent == 'technical_support':
            response = self._handle_tech_support()
        
        elif intent == 'account_question':
            response = self._handle_account_question()
        
        else:
            response = self._handle_unknown(message_lower)
        
        return {
            'message': response['text'],
            'intent': intent,
            'entities': entities,
            'actions': response.get('actions', []),
            'suggestions': response.get('suggestions', [])
        }
    
    def _detect_intent(self, message: str) -> str:
        """Detect user intent from message"""
        for intent, patterns in self.INTENTS.items():
            for pattern in patterns:
                if re.search(pattern, message, re.IGNORECASE):
                    return intent
        return 'unknown'
    
    def _extract_entities(self, message: str) -> Dict:
        """Extract entities from message"""
        entities = {}
        
        # Extract specialty
        specialties = [
            'fitness', 'yoga', 'nutrition', 'business', 'career',
            'music', 'piano', 'guitar', 'singing', 'voice',
            'sports', 'soccer', 'basketball', 'tennis', 'golf',
            'art', 'painting', 'photography', 'writing'
        ]
        
        for specialty in specialties:
            if specialty in message:
                entities['specialty'] = specialty
                break
        
        # Extract price mentions
        price_match = re.search(r'\$?(\d+)', message)
        if price_match:
            entities['price'] = int(price_match.group(1))
        
        # Extract time/date mentions
        if re.search(r'\b(today|tomorrow|tonight|weekend)\b', message):
            entities['time_preference'] = re.search(
                r'\b(today|tomorrow|tonight|weekend)\b', message
            ).group(1)
        
        return entities
    
    def _handle_greeting(self, user_id: int = None) -> Dict:
        """Handle greeting intent"""
        if user_id:
            from app.models.marketplace_models import User
            user = User.query.get(user_id)
            name = user.first_name if user and user.first_name else ""
            greeting = f"Hi {name}! " if name else "Hello! "
        else:
            greeting = "Hi there! "
        
        return {
            'text': f"""{greeting}I'm your CoachConnect assistant. I can help you:
• Find the perfect coach
• Book sessions
• Answer questions about pricing
• Manage your bookings

What would you like to do?""",
            'suggestions': [
                'Find a coach',
                'Book a session',
                'How does it work?',
                'Pricing info'
            ]
        }
    
    def _handle_booking_inquiry(self, entities: Dict, user_id: int = None) -> Dict:
        """Handle booking inquiry"""
        specialty = entities.get('specialty')
        
        if specialty:
            text = f"Great! I can help you book a {specialty} session. "
        else:
            text = "I can help you book a session. "
        
        text += "Would you like me to:\n• Show available coaches\n• Search by date and time\n• View your bookings"
        
        return {
            'text': text,
            'actions': [
                {'type': 'search_coaches', 'specialty': specialty} if specialty else None
            ],
            'suggestions': [
                'Show available coaches',
                'Search by time',
                'My bookings'
            ]
        }
    
    def _handle_coach_search(self, entities: Dict, user_id: int = None) -> Dict:
        """Handle coach search"""
        specialty = entities.get('specialty')
        price = entities.get('price')
        
        if specialty:
            text = f"I'll help you find a {specialty} coach. "
        else:
            text = "I'll help you find a coach. "
        
        if price:
            text += f"Looking for coaches around ${price}/hour. "
        
        text += "\n\nLet me search for you..."
        
        return {
            'text': text,
            'actions': [{
                'type': 'search_coaches',
                'specialty': specialty,
                'max_price': price
            }],
            'suggestions': [
                'Show top rated',
                'Filter by price',
                'Sort by availability'
            ]
        }
    
    def _handle_pricing_question(self, entities: Dict) -> Dict:
        """Handle pricing questions"""
        specialty = entities.get('specialty')
        
        text = "Our coaches set their own rates. "
        
        if specialty:
            text += f"For {specialty} coaching, typical rates are:\n"
            text += "• Budget: $40-70/hour\n"
            text += "• Standard: $70-120/hour\n"
            text += "• Premium: $120-200+/hour\n\n"
        else:
            text += "Typical rates range from $40-200+/hour depending on specialty and experience.\n\n"
        
        text += "All payments are secure and we offer:\n"
        text += "• Flexible scheduling\n• Package discounts\n• Money-back guarantee\n\n"
        text += "Want to see coaches in your budget?"
        
        return {
            'text': text,
            'suggestions': [
                'Show affordable coaches',
                'View pricing tiers',
                'Package deals'
            ]
        }
    
    def _handle_cancellation(self, user_id: int = None) -> Dict:
        """Handle cancellation request"""
        text = self.FAQ_RESPONSES['cancellation_policy']
        
        if user_id:
            text += "\n\nI can help you cancel. Which booking would you like to cancel?"
            
            actions = [{'type': 'show_bookings', 'user_id': user_id}]
        else:
            text += "\n\nPlease log in to manage your bookings."
            actions = [{'type': 'request_login'}]
        
        return {
            'text': text,
            'actions': actions,
            'suggestions': ['View my bookings', 'Cancellation policy']
        }
    
    def _handle_tech_support(self) -> Dict:
        """Handle technical support"""
        return {
            'text': """I'm here to help! Common issues:

**Video not working?**
• Check camera/microphone permissions
• Try refreshing your browser
• Ensure Chrome, Firefox, or Safari

**Can't log in?**
• Reset password via email
• Clear browser cache
• Try incognito mode

**Payment issues?**
• Verify card details
• Check with your bank
• Try different payment method

Still having trouble? I'll connect you with support.""",
            'actions': [{'type': 'offer_human_support'}],
            'suggestions': [
                'Video troubleshooting',
                'Password reset',
                'Contact support'
            ]
        }
    
    def _handle_account_question(self) -> Dict:
        """Handle account questions"""
        return {
            'text': """I can help with your account:

• **Profile settings**: Update name, photo, bio
• **Notifications**: Manage email and push alerts
• **Payment methods**: Add/remove cards
• **Privacy**: Control data and visibility
• **Security**: Change password, 2FA

What would you like to update?""",
            'suggestions': [
                'Update profile',
                'Notification settings',
                'Payment methods',
                'Security settings'
            ]
        }
    
    def _handle_unknown(self, message: str) -> Dict:
        """Handle unknown intent"""
        # Check if message matches FAQ
        if 'how' in message and 'work' in message:
            return {
                'text': self.FAQ_RESPONSES['how_it_works'],
                'suggestions': ['Find a coach', 'Pricing', 'Book session']
            }
        
        if 'payment' in message or 'pay' in message:
            return {
                'text': self.FAQ_RESPONSES['payment_methods'],
                'suggestions': ['Accepted cards', 'Refund policy']
            }
        
        if 'video' in message or 'camera' in message:
            return {
                'text': self.FAQ_RESPONSES['video_requirements'],
                'suggestions': ['Test my setup', 'Technical support']
            }
        
        # Default response
        return {
            'text': """I'm not sure I understood that. I can help you with:

• Finding and booking coaches
• Pricing and payments
• Managing your account
• Technical support

What would you like help with?""",
            'suggestions': [
                'Find a coach',
                'Book a session',
                'How does it work?',
                'Contact support'
            ]
        }
    
    def get_faq_response(self, question_key: str) -> str:
        """Get FAQ response by key"""
        return self.FAQ_RESPONSES.get(question_key, "I don't have information on that topic.")
