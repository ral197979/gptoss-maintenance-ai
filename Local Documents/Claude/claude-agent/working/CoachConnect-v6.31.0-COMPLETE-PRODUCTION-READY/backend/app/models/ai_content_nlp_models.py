"""
AI Content & NLP Models - v6.15.0
Content generation, NLP analysis, sentiment, and summarization
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class GeneratedContent(db.Model):
    """AI-generated content"""
    __tablename__ = 'generated_content'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    generated_by_user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Content Type
    content_type = db.Column(db.String(100), nullable=False)
    # program, email, workout, meal_plan, report, marketing_copy, blog_post
    
    # Generation Request
    prompt = db.Column(db.Text)  # User's request
    parameters = db.Column(db.JSON, default={})
    # {"tone": "motivational", "length": "medium", "target_audience": "beginners"}
    
    # Generated Output
    title = db.Column(db.String(500))
    content = db.Column(db.Text, nullable=False)
    extra_data = db.Column('metadata', db.JSON, default={})
    # Depends on content_type, e.g. {"duration_weeks": 12, "sessions_per_week": 3}
    
    # AI Model Info
    model_used = db.Column(db.String(100))
    tokens_used = db.Column(db.Integer)
    generation_time_ms = db.Column(db.Integer)
    cost_usd = db.Column(db.Float)
    
    # Quality & Editing
    quality_score = db.Column(db.Float)  # 0-1, automated quality check
    user_edited = db.Column(db.Boolean, default=False)
    edit_count = db.Column(db.Integer, default=0)
    original_content = db.Column(db.Text)  # Before user edits
    
    # Usage
    status = db.Column(db.String(50), default='draft')  # draft, published, archived
    used_in_entity_type = db.Column(db.String(50))  # program, email_campaign, etc.
    used_in_entity_id = db.Column(db.Integer)
    
    # Feedback
    user_rating = db.Column(db.Integer)  # 1-5
    user_feedback = db.Column(db.Text)
    
    # Timestamps
    generated_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    published_at = db.Column(db.DateTime)
    
    # Relationships
    generated_by = db.relationship('User', backref='generated_content')
    
    def to_dict(self):
        return {
            'id': self.id,
            'generated_by_user_id': self.generated_by_user_id,
            'content_type': self.content_type,
            'title': self.title,
            'content': self.content,
            'metadata': self.extra_data,
            'model': {
                'name': self.model_used,
                'tokens': self.tokens_used,
                'generation_time_ms': self.generation_time_ms,
                'cost_usd': self.cost_usd
            },
            'quality': {
                'score': self.quality_score,
                'edited': self.user_edited,
                'edit_count': self.edit_count
            },
            'status': self.status,
            'feedback': {
                'rating': self.user_rating,
                'comments': self.user_feedback
            },
            'generated_at': self.generated_at.isoformat() if self.generated_at else None
        }


class NLPAnalysis(db.Model):
    """NLP analysis of text content"""
    __tablename__ = 'nlp_analyses'
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Source
    source_type = db.Column(db.String(50), nullable=False)  # session_note, message, review, email
    source_id = db.Column(db.Integer, nullable=False)
    
    # Original Text
    analyzed_text = db.Column(db.Text, nullable=False)
    text_length = db.Column(db.Integer)
    
    # Sentiment Analysis
    sentiment = db.Column(db.String(50))  # positive, negative, neutral, mixed
    sentiment_score = db.Column(db.Float)  # -1 to 1
    sentiment_confidence = db.Column(db.Float)  # 0-1
    
    # Emotion Detection
    emotions = db.Column(db.JSON, default={})
    # {"joy": 0.3, "sadness": 0.1, "anger": 0.05, "fear": 0.0, "surprise": 0.2}
    dominant_emotion = db.Column(db.String(50))
    
    # Key Entities
    entities = db.Column(db.JSON, default=[])
    # [{"text": "weight loss", "type": "goal", "confidence": 0.9}]
    
    # Topics
    topics = db.Column(db.JSON, default=[])
    # [{"topic": "nutrition", "relevance": 0.8}, {"topic": "motivation", "relevance": 0.6}]
    
    # Key Phrases
    key_phrases = db.Column(db.JSON, default=[])
    # ["feeling stuck", "need accountability", "ready to commit"]
    
    # Summarization
    summary = db.Column(db.Text)  # AI-generated summary
    summary_length = db.Column(db.String(50))  # short, medium, long
    
    # Insights
    insights = db.Column(db.JSON, default=[])
    # ["Client expressing frustration", "Requesting more frequent check-ins"]
    
    action_items = db.Column(db.JSON, default=[])
    # ["Schedule follow-up call", "Send motivation resources"]
    
    # Language Stats
    readability_score = db.Column(db.Float)  # Flesch reading ease
    reading_level = db.Column(db.String(50))  # elementary, high_school, college
    language = db.Column(db.String(10), default='en')
    
    # Processing Info
    model_used = db.Column(db.String(100))
    processing_time_ms = db.Column(db.Integer)
    
    # Timestamps
    analyzed_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Index for source lookups
    __table_args__ = (
        db.Index('idx_nlp_source', 'source_type', 'source_id'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'source': {
                'type': self.source_type,
                'id': self.source_id
            },
            'text_length': self.text_length,
            'sentiment': {
                'sentiment': self.sentiment,
                'score': self.sentiment_score,
                'confidence': self.sentiment_confidence
            },
            'emotions': {
                'all': self.emotions,
                'dominant': self.dominant_emotion
            },
            'entities': self.entities,
            'topics': self.topics,
            'key_phrases': self.key_phrases,
            'summary': self.summary,
            'insights': self.insights,
            'action_items': self.action_items,
            'language_stats': {
                'readability': self.readability_score,
                'level': self.reading_level,
                'language': self.language
            },
            'analyzed_at': self.analyzed_at.isoformat() if self.analyzed_at else None
        }


class ComputerVisionAnalysis(db.Model):
    """Computer vision analysis of images/videos"""
    __tablename__ = 'computer_vision_analyses'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Source
    media_type = db.Column(db.String(50), nullable=False)  # image, video
    media_url = db.Column(db.String(500), nullable=False)
    
    # Context
    analysis_type = db.Column(db.String(100), nullable=False)
    # exercise_form, posture, progress_photo, meal_photo
    
    associated_entity_type = db.Column(db.String(50))  # booking, habit, goal
    associated_entity_id = db.Column(db.Integer)
    
    # Exercise Form Analysis
    detected_exercise = db.Column(db.String(100))
    form_score = db.Column(db.Float)  # 0-100
    form_issues = db.Column(db.JSON, default=[])
    # [{"issue": "knees too far forward", "severity": "high", "timestamp": 3.5}]
    
    form_improvements = db.Column(db.JSON, default=[])
    # ["Keep back straight", "Lower hips more", "Widen stance"]
    
    # Posture Analysis
    posture_score = db.Column(db.Float)  # 0-100
    posture_issues = db.Column(db.JSON, default=[])
    # [{"issue": "forward head", "severity": "medium"}]
    
    # Pose Landmarks
    pose_landmarks = db.Column(db.JSON, default=[])
    # [{"joint": "right_knee", "angle": 87, "x": 0.5, "y": 0.7}]
    
    # Body Measurements (if applicable)
    estimated_measurements = db.Column(db.JSON, default={})
    # {"shoulder_width": 45, "arm_length": 65} - in cm
    
    # Progress Comparison
    comparison_with_previous = db.Column(db.JSON, default={})
    # {"muscle_definition": "improved", "posture": "improved", "form_score_change": +12}
    
    # Object Detection
    detected_objects = db.Column(db.JSON, default=[])
    # [{"object": "dumbbell", "confidence": 0.95, "weight_estimate": "20lbs"}]
    
    # Quality Metrics
    image_quality_score = db.Column(db.Float)  # 0-1
    lighting_quality = db.Column(db.String(50))  # poor, adequate, good, excellent
    
    # AI Model Info
    model_used = db.Column(db.String(100))
    confidence_score = db.Column(db.Float)  # 0-1
    processing_time_ms = db.Column(db.Integer)
    
    # Coach Review
    coach_reviewed = db.Column(db.Boolean, default=False)
    coach_notes = db.Column(db.Text)
    coach_approved = db.Column(db.Boolean)
    
    # Timestamps
    analyzed_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    def to_dict(self):
        return {
            'id': self.id,
            'media': {
                'type': self.media_type,
                'url': self.media_url
            },
            'analysis_type': self.analysis_type,
            'exercise_form': {
                'detected_exercise': self.detected_exercise,
                'form_score': self.form_score,
                'issues': self.form_issues,
                'improvements': self.form_improvements
            } if self.analysis_type == 'exercise_form' else None,
            'posture': {
                'score': self.posture_score,
                'issues': self.posture_issues,
                'landmarks': self.pose_landmarks
            } if self.analysis_type == 'posture' else None,
            'measurements': self.estimated_measurements,
            'progress': self.comparison_with_previous,
            'detected_objects': self.detected_objects,
            'quality': {
                'image_score': self.image_quality_score,
                'lighting': self.lighting_quality
            },
            'model': {
                'name': self.model_used,
                'confidence': self.confidence_score
            },
            'coach_review': {
                'reviewed': self.coach_reviewed,
                'notes': self.coach_notes,
                'approved': self.coach_approved
            },
            'analyzed_at': self.analyzed_at.isoformat() if self.analyzed_at else None
        }


class VoiceAnalysis(db.Model):
    """Voice and audio analysis"""
    __tablename__ = 'voice_analyses'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Source
    audio_url = db.Column(db.String(500), nullable=False)
    duration_seconds = db.Column(db.Integer)
    
    # Context
    source_type = db.Column(db.String(50), nullable=False)  # session_recording, voice_note
    source_id = db.Column(db.Integer, nullable=False)
    
    # Transcription (already have Whisper, this enhances it)
    transcription_id = db.Column(db.Integer)  # Link to existing transcription
    
    # Emotion Analysis
    overall_emotion = db.Column(db.String(50))
    emotion_timeline = db.Column(db.JSON, default=[])
    # [{"timestamp": 0, "emotion": "neutral"}, {"timestamp": 30, "emotion": "excited"}]
    
    emotional_intensity = db.Column(db.Float)  # 0-1
    emotional_stability = db.Column(db.Float)  # 0-1, how stable emotions are
    
    # Engagement Metrics
    engagement_score = db.Column(db.Float)  # 0-100
    energy_level = db.Column(db.String(50))  # low, medium, high
    
    # Speech Characteristics
    speech_rate = db.Column(db.Float)  # words per minute
    pause_frequency = db.Column(db.Float)  # pauses per minute
    avg_pause_duration = db.Column(db.Float)  # seconds
    
    # Voice Quality
    confidence_in_speech = db.Column(db.Float)  # 0-1, how confident speaker sounds
    clarity_score = db.Column(db.Float)  # 0-1
    
    # Speaker Diarization (if multiple speakers)
    speakers_detected = db.Column(db.Integer)
    speaker_segments = db.Column(db.JSON, default=[])
    # [{"speaker": "coach", "start": 0, "end": 45}, {"speaker": "client", "start": 45, "end": 120}]
    
    talk_ratio = db.Column(db.JSON, default={})  # {"coach": 0.6, "client": 0.4}
    
    # Key Moments
    key_moments = db.Column(db.JSON, default=[])
    # [{"timestamp": 120, "type": "breakthrough", "description": "Client realizes..."}]
    
    highlights = db.Column(db.JSON, default=[])
    # [{"timestamp": 45, "duration": 15, "reason": "High engagement", "quote": "..."}]
    
    # AI Model Info
    model_used = db.Column(db.String(100))
    processing_time_ms = db.Column(db.Integer)
    
    # Timestamps
    analyzed_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    def to_dict(self):
        return {
            'id': self.id,
            'audio_url': self.audio_url,
            'duration_seconds': self.duration_seconds,
            'source': {
                'type': self.source_type,
                'id': self.source_id
            },
            'emotion': {
                'overall': self.overall_emotion,
                'timeline': self.emotion_timeline,
                'intensity': self.emotional_intensity,
                'stability': self.emotional_stability
            },
            'engagement': {
                'score': self.engagement_score,
                'energy_level': self.energy_level
            },
            'speech': {
                'rate': self.speech_rate,
                'pause_frequency': self.pause_frequency,
                'avg_pause_duration': self.avg_pause_duration,
                'confidence': self.confidence_in_speech,
                'clarity': self.clarity_score
            },
            'speakers': {
                'count': self.speakers_detected,
                'segments': self.speaker_segments,
                'talk_ratio': self.talk_ratio
            },
            'key_moments': self.key_moments,
            'highlights': self.highlights,
            'analyzed_at': self.analyzed_at.isoformat() if self.analyzed_at else None
        }
