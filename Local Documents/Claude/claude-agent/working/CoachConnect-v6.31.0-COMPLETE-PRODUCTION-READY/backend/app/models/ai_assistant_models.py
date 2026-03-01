"""
AI Assistant Models - v6.15.0
AI coaching assistant, conversations, and chatbot functionality
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class AIAssistant(db.Model):
    """AI coaching assistant configuration"""
    __tablename__ = 'ai_assistants'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, unique=True)
    
    # Assistant Info
    name = db.Column(db.String(255), default='AI Assistant')
    personality = db.Column(db.String(100))  # supportive, direct, motivational, analytical
    
    # Configuration
    is_enabled = db.Column(db.Boolean, default=True)
    availability_24_7 = db.Column(db.Boolean, default=True)
    auto_respond = db.Column(db.Boolean, default=False)  # Auto-respond vs draft for approval
    
    # Capabilities
    can_answer_questions = db.Column(db.Boolean, default=True)
    can_provide_motivation = db.Column(db.Boolean, default=True)
    can_suggest_exercises = db.Column(db.Boolean, default=False)
    can_modify_programs = db.Column(db.Boolean, default=False)
    requires_coach_approval = db.Column(db.Boolean, default=True)
    
    # Training Data
    training_data_sources = db.Column(JSON, default=[])
    # ["session_notes", "programs", "client_messages", "coach_style"]
    custom_instructions = db.Column(db.Text)  # Coach-specific guidelines
    
    # Knowledge Base
    specialization_context = db.Column(JSON, default={})
    common_questions = db.Column(JSON, default=[])
    # [{"question": "How often should I train?", "answer": "..."}]
    
    # Performance
    total_conversations = db.Column(db.Integer, default=0)
    total_messages = db.Column(db.Integer, default=0)
    average_response_time_seconds = db.Column(db.Float)
    satisfaction_rating = db.Column(db.Float)  # 1-5
    
    # AI Model
    model_provider = db.Column(db.String(50), default='openai')  # openai, anthropic
    model_name = db.Column(db.String(100), default='gpt-4')
    temperature = db.Column(db.Float, default=0.7)
    max_tokens = db.Column(db.Integer, default=500)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    last_trained_at = db.Column(db.DateTime)
    
    # Relationships
    coach = db.relationship('User', backref='ai_assistant')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'personality': self.personality,
            'config': {
                'enabled': self.is_enabled,
                'availability_24_7': self.availability_24_7,
                'auto_respond': self.auto_respond,
                'requires_approval': self.requires_coach_approval
            },
            'capabilities': {
                'answer_questions': self.can_answer_questions,
                'provide_motivation': self.can_provide_motivation,
                'suggest_exercises': self.can_suggest_exercises,
                'modify_programs': self.can_modify_programs
            },
            'performance': {
                'total_conversations': self.total_conversations,
                'total_messages': self.total_messages,
                'avg_response_time': self.average_response_time_seconds,
                'satisfaction_rating': self.satisfaction_rating
            },
            'model': {
                'provider': self.model_provider,
                'name': self.model_name
            }
        }


class AIConversation(db.Model):
    """AI assistant conversation sessions"""
    __tablename__ = 'ai_conversations'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    assistant_id = db.Column(db.Integer, db.ForeignKey('ai_assistants.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Conversation Info
    title = db.Column(db.String(255))  # Auto-generated from first message
    topic = db.Column(db.String(100))  # motivation, exercise_advice, nutrition, scheduling
    
    # Context
    related_goal_id = db.Column(db.Integer, db.ForeignKey('goals.id'))
    related_program_id = db.Column(db.Integer, db.ForeignKey('group_programs.id'))
    
    # Status
    status = db.Column(db.String(50), default='active')  # active, archived, escalated_to_coach
    
    # Metrics
    message_count = db.Column(db.Integer, default=0)
    client_satisfaction = db.Column(db.Integer)  # 1-5, asked at end
    resolved = db.Column(db.Boolean, default=False)
    escalated_to_coach = db.Column(db.Boolean, default=False)
    escalation_reason = db.Column(db.String(255))
    
    # Timestamps
    started_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    last_message_at = db.Column(db.DateTime, default=datetime.utcnow)
    ended_at = db.Column(db.DateTime)
    
    # Relationships
    assistant = db.relationship('AIAssistant', backref='conversations')
    client = db.relationship('User', backref='ai_conversations')
    goal = db.relationship('Goal', backref='ai_conversations')
    
    def to_dict(self):
        return {
            'id': self.id,
            'assistant_id': self.assistant_id,
            'client_id': self.client_id,
            'title': self.title,
            'topic': self.topic,
            'status': self.status,
            'metrics': {
                'message_count': self.message_count,
                'satisfaction': self.client_satisfaction,
                'resolved': self.resolved,
                'escalated': self.escalated_to_coach
            },
            'started_at': self.started_at.isoformat() if self.started_at else None,
            'last_message_at': self.last_message_at.isoformat() if self.last_message_at else None
        }


class AIMessage(db.Model):
    """Individual messages in AI conversations"""
    __tablename__ = 'ai_messages'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    conversation_id = db.Column(db.Integer, db.ForeignKey('ai_conversations.id'), nullable=False)
    
    # Message Info
    role = db.Column(db.String(50), nullable=False)  # user, assistant, system
    content = db.Column(db.Text, nullable=False)
    
    # AI Generation
    model_used = db.Column(db.String(100))
    tokens_used = db.Column(db.Integer)
    generation_time_ms = db.Column(db.Integer)
    
    # Coach Approval (if required)
    requires_approval = db.Column(db.Boolean, default=False)
    approved_by_coach = db.Column(db.Boolean, default=False)
    coach_edited = db.Column(db.Boolean, default=False)
    original_content = db.Column(db.Text)  # Before coach edit
    
    # Feedback
    client_reaction = db.Column(db.String(50))  # helpful, not_helpful, confusing
    coach_feedback = db.Column(db.Text)
    
    # Intent & Entities
    detected_intent = db.Column(db.String(100))  # question, motivation_request, schedule_query
    extracted_entities = db.Column(JSON, default={})
    # {"exercise": "squats", "frequency": "3 times per week"}
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    sent_at = db.Column(db.DateTime)
    
    # Relationships
    conversation = db.relationship('AIConversation', backref='messages')
    
    def to_dict(self):
        return {
            'id': self.id,
            'conversation_id': self.conversation_id,
            'role': self.role,
            'content': self.content,
            'model_used': self.model_used,
            'tokens_used': self.tokens_used,
            'approval': {
                'requires_approval': self.requires_approval,
                'approved': self.approved_by_coach,
                'edited': self.coach_edited
            },
            'feedback': {
                'client_reaction': self.client_reaction,
                'coach_feedback': self.coach_feedback
            },
            'intent': self.detected_intent,
            'entities': self.extracted_entities,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class AITrainingData(db.Model):
    """Training data for personalizing AI assistant"""
    __tablename__ = 'ai_training_data'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    assistant_id = db.Column(db.Integer, db.ForeignKey('ai_assistants.id'), nullable=False)
    
    # Training Source
    source_type = db.Column(db.String(50), nullable=False)  # session_note, message, program, faq
    source_id = db.Column(db.Integer)  # ID in source table
    
    # Content
    input_text = db.Column(db.Text)  # Question or prompt
    output_text = db.Column(db.Text)  # Ideal response
    
    # Metadata
    topic = db.Column(db.String(100))
    keywords = db.Column(JSON, default=[])
    
    # Quality
    quality_score = db.Column(db.Float)  # 0-1, how good this training example is
    is_approved = db.Column(db.Boolean, default=True)
    
    # Usage
    times_used = db.Column(db.Integer, default=0)
    last_used_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    assistant = db.relationship('AIAssistant', backref='training_data')
    
    def to_dict(self):
        return {
            'id': self.id,
            'assistant_id': self.assistant_id,
            'source': {
                'type': self.source_type,
                'id': self.source_id
            },
            'content': {
                'input': self.input_text,
                'output': self.output_text
            },
            'topic': self.topic,
            'keywords': self.keywords,
            'quality_score': self.quality_score,
            'times_used': self.times_used
        }
