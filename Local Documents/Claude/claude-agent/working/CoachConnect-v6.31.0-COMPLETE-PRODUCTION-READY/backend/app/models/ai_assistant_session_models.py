"""
AI Session Prep & Communication - v6.31.0
AI-powered session preparation, smart replies, and meeting summaries
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class AISessionPrep(db.Model):
    """AI-generated session preparation briefs"""
    __tablename__ = 'ai_session_preps'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey('sessions.id'), nullable=False, unique=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Analysis Period
    analyzed_from = db.Column(db.Date)
    analyzed_to = db.Column(db.Date)
    
    # Last Session Summary
    last_session_date = db.Column(db.Date)
    days_since_last_session = db.Column(db.Integer)
    last_session_key_topics = db.Column(db.JSON, default=[])
    
    # Progress Overview
    goal_progress_summary = db.Column(db.Text)
    current_milestone = db.Column(db.String(500))
    completion_percentage = db.Column(db.Float)
    on_track_status = db.Column(db.String(50))
    # on_track, ahead, behind, at_risk
    
    # Recent Activity
    messages_exchanged = db.Column(db.Integer, default=0)
    last_login_date = db.Column(db.Date)
    engagement_level = db.Column(db.String(50))
    # high, normal, low, concerning
    
    # Client Mood Analysis
    sentiment_score = db.Column(db.Float)
    # -1 (negative) to +1 (positive)
    
    mood_assessment = db.Column(db.String(50))
    # very_positive, positive, neutral, concerned, frustrated
    
    mood_indicators = db.Column(db.JSON, default=[])
    # ["Recent messages upbeat", "Completed all tasks", etc.]
    
    # Suggested Talking Points
    talking_points = db.Column(db.JSON, default=[])
    # [
    #   {
    #     "priority": 1,
    #     "topic": "Follow up on difficult conversation",
    #     "context": "Client mentioned issue with Mark last session",
    #     "suggested_approach": "Ask open-ended question about outcome"
    #   }
    # ]
    
    # Areas Needing Attention
    attention_areas = db.Column(db.JSON, default=[])
    # [
    #   {
    #     "area": "Goal progress stalled",
    #     "severity": "medium",
    #     "suggestion": "Explore barriers"
    #   }
    # ]
    
    # Wins to Celebrate
    recent_wins = db.Column(db.JSON, default=[])
    # ["Completed leadership assessment", "Had difficult conversation"]
    
    # Action Items Follow-Up
    pending_action_items = db.Column(db.JSON, default=[])
    completed_action_items = db.Column(db.JSON, default=[])
    
    # Risk Flags
    has_risk_flags = db.Column(db.Boolean, default=False)
    risk_flags = db.Column(db.JSON, default=[])
    # ["Engagement dropping", "Missed last session", etc.]
    
    # Recommended Session Format
    recommended_duration = db.Column(db.Integer)
    recommended_approach = db.Column(db.String(100))
    # standard, intensive, check_in, celebration, intervention
    
    # AI Confidence
    confidence_score = db.Column(db.Float)
    # 0-100 how confident AI is in analysis
    
    # Generation Info
    ai_model = db.Column(db.String(100), default='gpt-4')
    processing_time_ms = db.Column(db.Integer)
    
    # Coach Interaction
    viewed_by_coach = db.Column(db.Boolean, default=False)
    viewed_at = db.Column(db.DateTime)
    coach_rating = db.Column(db.Integer)
    # 1-5 stars
    
    coach_feedback = db.Column(db.Text)
    
    # Timestamps
    generated_at = db.Column(db.DateTime, default=datetime.utcnow)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    session = db.relationship('Session', backref='ai_prep')
    client = db.relationship('User', foreign_keys=[client_id], backref='ai_session_preps')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coach_session_preps')
    
    def to_dict(self):
        return {
            'id': self.id,
            'session_id': self.session_id,
            'client_id': self.client_id,
            'coach_id': self.coach_id,
            'analysis_period': {
                'from': self.analyzed_from.isoformat() if self.analyzed_from else None,
                'to': self.analyzed_to.isoformat() if self.analyzed_to else None
            },
            'last_session': {
                'date': self.last_session_date.isoformat() if self.last_session_date else None,
                'days_ago': self.days_since_last_session,
                'key_topics': self.last_session_key_topics
            },
            'progress': {
                'summary': self.goal_progress_summary,
                'milestone': self.current_milestone,
                'completion': self.completion_percentage,
                'status': self.on_track_status
            },
            'activity': {
                'messages': self.messages_exchanged,
                'last_login': self.last_login_date.isoformat() if self.last_login_date else None,
                'engagement': self.engagement_level
            },
            'mood': {
                'score': self.sentiment_score,
                'assessment': self.mood_assessment,
                'indicators': self.mood_indicators
            },
            'talking_points': self.talking_points,
            'attention_areas': self.attention_areas,
            'wins': self.recent_wins,
            'action_items': {
                'pending': self.pending_action_items,
                'completed': self.completed_action_items
            },
            'risks': {
                'has_flags': self.has_risk_flags,
                'flags': self.risk_flags
            },
            'recommendation': {
                'duration': self.recommended_duration,
                'approach': self.recommended_approach
            },
            'ai_confidence': self.confidence_score,
            'coach_feedback': {
                'viewed': self.viewed_by_coach,
                'rating': self.coach_rating,
                'comments': self.coach_feedback
            }
        }


class AISmartReply(db.Model):
    """AI-generated reply suggestions"""
    __tablename__ = 'ai_smart_replies'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    message_id = db.Column(db.Integer, db.ForeignKey('messages.id'), nullable=False, index=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Original Message
    original_message = db.Column(db.Text, nullable=False)
    
    # Message Analysis
    message_sentiment = db.Column(db.Float)
    message_category = db.Column(db.String(100))
    # question, concern, update, celebration, crisis, routine
    
    urgency_level = db.Column(db.String(50))
    # low, normal, high, urgent
    
    key_topics = db.Column(db.JSON, default=[])
    
    # Generated Replies (3 options)
    reply_option_1 = db.Column(db.Text)
    reply_1_tone = db.Column(db.String(50))
    # empathetic, motivational, direct, supportive
    
    reply_1_approach = db.Column(db.String(100))
    # empathetic_action, quick_support, reflective_inquiry
    
    reply_option_2 = db.Column(db.Text)
    reply_2_tone = db.Column(db.String(50))
    reply_2_approach = db.Column(db.String(100))
    
    reply_option_3 = db.Column(db.Text)
    reply_3_tone = db.Column(db.String(50))
    reply_3_approach = db.Column(db.String(100))
    
    # Recommended Option
    recommended_option = db.Column(db.Integer)
    # 1, 2, or 3
    
    recommendation_reason = db.Column(db.Text)
    
    # Coach Selection
    selected_option = db.Column(db.Integer)
    was_edited = db.Column(db.Boolean, default=False)
    final_message_sent = db.Column(db.Text)
    
    # Response Time
    generated_in_ms = db.Column(db.Integer)
    time_saved_minutes = db.Column(db.Integer)
    # Estimated time saved vs manual response
    
    # AI Model
    ai_model = db.Column(db.String(100), default='gpt-4')
    
    # Coach Feedback
    coach_rating = db.Column(db.Integer)
    # 1-5 stars
    
    was_helpful = db.Column(db.Boolean)
    
    # Timestamps
    generated_at = db.Column(db.DateTime, default=datetime.utcnow)
    selected_at = db.Column(db.DateTime)
    
    # Relationships
    message = db.relationship('Message', backref='ai_replies')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='ai_reply_suggestions')
    client = db.relationship('User', foreign_keys=[client_id], backref='received_ai_replies')
    
    def to_dict(self):
        return {
            'id': self.id,
            'message_id': self.message_id,
            'original': {
                'text': self.original_message,
                'sentiment': self.message_sentiment,
                'category': self.message_category,
                'urgency': self.urgency_level,
                'topics': self.key_topics
            },
            'options': [
                {
                    'number': 1,
                    'text': self.reply_option_1,
                    'tone': self.reply_1_tone,
                    'approach': self.reply_1_approach
                },
                {
                    'number': 2,
                    'text': self.reply_option_2,
                    'tone': self.reply_2_tone,
                    'approach': self.reply_2_approach
                },
                {
                    'number': 3,
                    'text': self.reply_option_3,
                    'tone': self.reply_3_tone,
                    'approach': self.reply_3_approach
                }
            ],
            'recommendation': {
                'option': self.recommended_option,
                'reason': self.recommendation_reason
            },
            'coach_selection': {
                'selected': self.selected_option,
                'edited': self.was_edited,
                'final_sent': self.final_message_sent
            },
            'performance': {
                'generated_ms': self.generated_in_ms,
                'time_saved': self.time_saved_minutes
            },
            'feedback': {
                'rating': self.coach_rating,
                'helpful': self.was_helpful
            }
        }


class AIMeetingSummary(db.Model):
    """AI-generated meeting summaries"""
    __tablename__ = 'ai_meeting_summaries'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey('sessions.id'), nullable=False, unique=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Session Info
    session_date = db.Column(db.Date, nullable=False)
    session_duration_minutes = db.Column(db.Integer)
    
    # Input Sources
    has_transcript = db.Column(db.Boolean, default=False)
    has_notes = db.Column(db.Boolean, default=False)
    has_recordings = db.Column(db.Boolean, default=False)
    
    # Executive Summary
    executive_summary = db.Column(db.Text)
    # 2-3 sentence overview
    
    # Key Discussions
    key_discussions = db.Column(db.JSON, default=[])
    # [
    #   {
    #     "topic": "Mark situation resolution",
    #     "summary": "Sarah had conversation...",
    #     "outcome": "Positive response..."
    #   }
    # ]
    
    # Action Items
    action_items = db.Column(db.JSON, default=[])
    # [
    #   {
    #     "assignee": "coach",
    #     "action": "Send delegation resources",
    #     "due_date": "2026-01-30",
    #     "priority": "medium"
    #   }
    # ]
    
    # Progress Updates
    goal_progress = db.Column(db.JSON, default=[])
    # [
    #   {
    #     "goal": "Improve leadership skills",
    #     "previous": 75,
    #     "current": 80,
    #     "status": "on_track"
    #   }
    # ]
    
    # Decisions Made
    decisions = db.Column(db.JSON, default=[])
    
    # Breakthroughs/Insights
    breakthroughs = db.Column(db.JSON, default=[])
    
    # Challenges Discussed
    challenges = db.Column(db.JSON, default=[])
    
    # Next Session Planning
    next_session_focus = db.Column(db.Text)
    next_session_date = db.Column(db.Date)
    
    # Client Sentiment
    overall_mood = db.Column(db.String(50))
    session_energy_level = db.Column(db.String(50))
    # low, moderate, high, energized
    
    # Session Quality
    session_quality_score = db.Column(db.Float)
    # 0-100
    
    # Client-Facing Version
    client_summary = db.Column(db.Text)
    # Simplified version for client
    
    client_action_items = db.Column(db.JSON, default=[])
    # Only client's action items
    
    # Share Status
    shared_with_client = db.Column(db.Boolean, default=False)
    shared_at = db.Column(db.DateTime)
    client_viewed = db.Column(db.Boolean, default=False)
    client_viewed_at = db.Column(db.DateTime)
    
    # AI Generation
    ai_model = db.Column(db.String(100), default='gpt-4')
    processing_time_ms = db.Column(db.Integer)
    confidence_score = db.Column(db.Float)
    
    # Coach Editing
    was_edited_by_coach = db.Column(db.Boolean, default=False)
    edit_timestamp = db.Column(db.DateTime)
    
    # Coach Feedback
    coach_rating = db.Column(db.Integer)
    time_saved_minutes = db.Column(db.Integer)
    
    # Timestamps
    generated_at = db.Column(db.DateTime, default=datetime.utcnow)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    session = db.relationship('Session', backref='ai_summary')
    client = db.relationship('User', foreign_keys=[client_id], backref='ai_session_summaries')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coach_session_summaries')
    
    def to_dict(self):
        return {
            'id': self.id,
            'session_id': self.session_id,
            'session_info': {
                'date': self.session_date.isoformat() if self.session_date else None,
                'duration': self.session_duration_minutes
            },
            'sources': {
                'transcript': self.has_transcript,
                'notes': self.has_notes,
                'recordings': self.has_recordings
            },
            'summary': self.executive_summary,
            'discussions': self.key_discussions,
            'action_items': self.action_items,
            'progress': self.goal_progress,
            'decisions': self.decisions,
            'breakthroughs': self.breakthroughs,
            'challenges': self.challenges,
            'next_session': {
                'focus': self.next_session_focus,
                'date': self.next_session_date.isoformat() if self.next_session_date else None
            },
            'sentiment': {
                'mood': self.overall_mood,
                'energy': self.session_energy_level
            },
            'quality_score': self.session_quality_score,
            'client_version': {
                'summary': self.client_summary,
                'action_items': self.client_action_items,
                'shared': self.shared_with_client,
                'viewed': self.client_viewed
            },
            'ai': {
                'model': self.ai_model,
                'confidence': self.confidence_score
            },
            'coach': {
                'edited': self.was_edited_by_coach,
                'rating': self.coach_rating,
                'time_saved': self.time_saved_minutes
            }
        }


class AIContentSuggestion(db.Model):
    """AI-generated content recommendations"""
    __tablename__ = 'ai_content_suggestions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Trigger
    triggered_by = db.Column(db.String(100))
    # session_topic, client_question, progress_plateau, goal_update, manual
    
    trigger_context = db.Column(db.JSON, default={})
    
    # Content Type
    content_type = db.Column(db.String(100), nullable=False)
    # article, video, exercise, worksheet, book, podcast, tool, template
    
    # Content Details
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    url = db.Column(db.String(500))
    
    # Metadata
    author = db.Column(db.String(255))
    source = db.Column(db.String(255))
    duration_minutes = db.Column(db.Integer)
    difficulty_level = db.Column(db.String(50))
    # beginner, intermediate, advanced
    
    # Relevance
    relevance_score = db.Column(db.Float)
    # 0-100
    
    relevance_reason = db.Column(db.Text)
    # Why this is relevant to this client
    
    tags = db.Column(db.JSON, default=[])
    
    # Timing
    suggested_timing = db.Column(db.String(100))
    # before_session, after_session, this_week, when_ready
    
    # Delivery
    delivery_method = db.Column(db.String(50), default='suggestion')
    # suggestion, auto_send, scheduled_send
    
    sent_to_client = db.Column(db.Boolean, default=False)
    sent_at = db.Column(db.DateTime)
    
    # Client Interaction
    client_viewed = db.Column(db.Boolean, default=False)
    client_viewed_at = db.Column(db.DateTime)
    client_completed = db.Column(db.Boolean, default=False)
    client_rating = db.Column(db.Integer)
    client_feedback = db.Column(db.Text)
    
    # Coach Action
    coach_approved = db.Column(db.Boolean, default=False)
    coach_approved_at = db.Column(db.DateTime)
    coach_dismissed = db.Column(db.Boolean, default=False)
    coach_notes = db.Column(db.Text)
    
    # AI Model
    ai_model = db.Column(db.String(100), default='gpt-4')
    
    # Status
    status = db.Column(db.String(50), default='pending')
    # pending, approved, sent, viewed, completed, dismissed
    
    # Timestamps
    suggested_at = db.Column(db.DateTime, default=datetime.utcnow)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    client = db.relationship('User', foreign_keys=[client_id], backref='ai_content_suggestions')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coach_content_suggestions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'client_id': self.client_id,
            'trigger': {
                'by': self.triggered_by,
                'context': self.trigger_context
            },
            'content': {
                'type': self.content_type,
                'title': self.title,
                'description': self.description,
                'url': self.url,
                'author': self.author,
                'source': self.source,
                'duration': self.duration_minutes,
                'difficulty': self.difficulty_level
            },
            'relevance': {
                'score': self.relevance_score,
                'reason': self.relevance_reason,
                'tags': self.tags
            },
            'timing': self.suggested_timing,
            'delivery': {
                'method': self.delivery_method,
                'sent': self.sent_to_client,
                'sent_at': self.sent_at.isoformat() if self.sent_at else None
            },
            'client': {
                'viewed': self.client_viewed,
                'completed': self.client_completed,
                'rating': self.client_rating,
                'feedback': self.client_feedback
            },
            'coach': {
                'approved': self.coach_approved,
                'dismissed': self.coach_dismissed,
                'notes': self.coach_notes
            },
            'status': self.status
        }
