"""
Chat Models - AI Chatbot System
CoachConnect v6.0.0

Database models for AI-powered customer support chatbot
"""

from app import db
from datetime import datetime


class ChatSession(db.Model):
    """Chat Session for AI Chatbot"""
    
    __tablename__ = 'chat_sessions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    tenant_id = db.Column(db.Integer, db.ForeignKey("tenants.id"), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True)  # Nullable for anonymous users
    session_id = db.Column(db.String(100), unique=True, nullable=False, index=True)
    
    # Session metadata
    ip_address = db.Column(db.String(45))
    user_agent = db.Column(db.String(500))
    language = db.Column(db.String(10), default='en')
    
    # Session status
    status = db.Column(db.String(20), default='active')  # 'active', 'closed', 'transferred'
    
    # Context
    user_context = db.Column(db.JSON)  # User preferences, history, etc.
    
    # Ratings
    rating = db.Column(db.Integer)  # 1-5 stars
    feedback = db.Column(db.Text)
    
    # Timestamps
    started_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    last_activity = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    closed_at = db.Column(db.DateTime)
    
    # Relationships
    user = db.relationship('User', backref=db.backref('chat_sessions', lazy='dynamic'))
    messages = db.relationship('ChatMessage', backref='session', lazy='dynamic', cascade='all, delete-orphan')
    
    def __repr__(self):
        return f'<ChatSession {self.session_id}>'
    
    def to_dict(self):
        return {
            'id': self.id,
            'session_id': self.session_id,
            'user_id': self.user_id,
            'language': self.language,
            'status': self.status,
            'rating': self.rating,
            'started_at': self.started_at.isoformat() if self.started_at else None,
            'last_activity': self.last_activity.isoformat() if self.last_activity else None,
            'message_count': self.messages.count()
        }


class ChatMessage(db.Model):
    """Chat Message in AI Conversation"""
    
    __tablename__ = 'chat_messages'
    
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey('chat_sessions.id'), nullable=False)
    
    # Message details
    role = db.Column(db.String(20), nullable=False)  # 'user', 'assistant', 'system'
    content = db.Column(db.Text, nullable=False)
    
    # AI metadata
    model = db.Column(db.String(50))  # e.g., 'gpt-4', 'claude-3-opus'
    tokens_used = db.Column(db.Integer)
    processing_time = db.Column(db.Float)  # Seconds
    
    # Message metadata
    intent = db.Column(db.String(100))  # Detected intent (booking, support, etc.)
    entities = db.Column(db.JSON)  # Extracted entities
    confidence = db.Column(db.Float)  # AI confidence score
    
    # Status
    is_error = db.Column(db.Boolean, default=False)
    error_message = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    
    # Indexes
    __table_args__ = (
        db.Index('idx_session_created', 'session_id', 'created_at'),
        {'extend_existing': True},
    )
    
    def __repr__(self):
        return f'<ChatMessage {self.role}: {self.content[:50]}>'
    
    def to_dict(self):
        return {
            'id': self.id,
            'role': self.role,
            'content': self.content,
            'model': self.model,
            'intent': self.intent,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
