"""
ML Prediction Models - v6.15.0
Machine learning predictions, recommendations, and smart matching
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class MLModel(db.Model):
    """Registered ML models"""
    __tablename__ = 'ml_models'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Model Info
    name = db.Column(db.String(255), unique=True, nullable=False)
    model_type = db.Column(db.String(100), nullable=False)
    # churn_prediction, success_prediction, matching, pricing_optimization, content_recommendation
    
    description = db.Column(db.Text)
    
    # Model Details
    algorithm = db.Column(db.String(100))  # random_forest, neural_network, gradient_boosting
    framework = db.Column(db.String(50))  # sklearn, tensorflow, pytorch
    version = db.Column(db.String(50), nullable=False)
    
    # Performance Metrics
    accuracy = db.Column(db.Float)
    precision = db.Column(db.Float)
    recall = db.Column(db.Float)
    f1_score = db.Column(db.Float)
    auc_roc = db.Column(db.Float)
    
    # Training Info
    training_samples = db.Column(db.Integer)
    training_features = db.Column(JSON, default=[])
    # ["sessions_completed", "avg_rating", "response_time", "program_adherence"]
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_production = db.Column(db.Boolean, default=False)
    
    # Usage Stats
    total_predictions = db.Column(db.Integer, default=0)
    
    # Timestamps
    trained_at = db.Column(db.DateTime)
    deployed_at = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'model_type': self.model_type,
            'description': self.description,
            'algorithm': self.algorithm,
            'version': self.version,
            'performance': {
                'accuracy': self.accuracy,
                'precision': self.precision,
                'recall': self.recall,
                'f1_score': self.f1_score,
                'auc_roc': self.auc_roc
            },
            'training': {
                'samples': self.training_samples,
                'features': self.training_features
            },
            'is_active': self.is_active,
            'is_production': self.is_production,
            'total_predictions': self.total_predictions,
            'trained_at': self.trained_at.isoformat() if self.trained_at else None
        }


class Prediction(db.Model):
    """ML model predictions"""
    __tablename__ = 'predictions'
    
    id = db.Column(db.Integer, primary_key=True)
    model_id = db.Column(db.Integer, db.ForeignKey('ml_models.id'), nullable=False)
    
    # Target
    entity_type = db.Column(db.String(50), nullable=False)  # client, booking, coach, goal
    entity_id = db.Column(db.Integer, nullable=False)
    
    # Prediction
    prediction_type = db.Column(db.String(100), nullable=False)
    # churn_risk, success_probability, optimal_price, match_score
    
    # Results
    prediction_value = db.Column(db.Float, nullable=False)  # Numeric prediction
    prediction_class = db.Column(db.String(50))  # Classification result (high/medium/low)
    confidence = db.Column(db.Float)  # 0-1, model confidence
    
    # Features Used
    input_features = db.Column(db.JSON, default={})
    # {"sessions_attended": 8, "avg_rating": 4.5, "days_since_last": 14}
    
    # Feature Importance
    feature_importance = db.Column(db.JSON, default={})
    # {"sessions_attended": 0.35, "avg_rating": 0.28, "days_since_last": 0.20}
    
    # Explainability
    explanation = db.Column(db.Text)  # Human-readable explanation
    contributing_factors = db.Column(db.JSON, default=[])
    # ["Low session attendance", "Declining engagement", "No bookings in 30 days"]
    
    # Actions
    recommended_actions = db.Column(db.JSON, default=[])
    # ["Send personalized check-in", "Offer discount", "Schedule call"]
    
    # Validation
    actual_outcome = db.Column(db.Float)  # Actual result (for model evaluation)
    outcome_date = db.Column(db.DateTime)
    prediction_accuracy = db.Column(db.Float)  # How close prediction was
    
    # Timestamps
    predicted_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    valid_until = db.Column(db.DateTime)  # Prediction expiry
    
    # Relationships
    model = db.relationship('MLModel', backref='predictions')
    
    # Index for entity lookups
    __table_args__ = (
        db.Index('idx_entity_lookup', 'entity_type', 'entity_id'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'model_id': self.model_id,
            'entity': {
                'type': self.entity_type,
                'id': self.entity_id
            },
            'prediction': {
                'type': self.prediction_type,
                'value': self.prediction_value,
                'class': self.prediction_class,
                'confidence': self.confidence
            },
            'explainability': {
                'explanation': self.explanation,
                'contributing_factors': self.contributing_factors,
                'feature_importance': self.feature_importance
            },
            'recommendations': self.recommended_actions,
            'validation': {
                'actual_outcome': self.actual_outcome,
                'accuracy': self.prediction_accuracy
            },
            'predicted_at': self.predicted_at.isoformat() if self.predicted_at else None,
            'valid_until': self.valid_until.isoformat() if self.valid_until else None
        }


class SmartMatch(db.Model):
    """AI-powered coach-client matching"""
    __tablename__ = 'smart_matches'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Match Score
    overall_score = db.Column(db.Float, nullable=False)  # 0-100
    
    # Component Scores
    specialty_match = db.Column(db.Float)  # 0-100
    personality_match = db.Column(db.Float)  # 0-100
    availability_match = db.Column(db.Float)  # 0-100
    price_match = db.Column(db.Float)  # 0-100
    location_match = db.Column(db.Float)  # 0-100
    success_probability = db.Column(db.Float)  # 0-100, predicted success
    
    # Reasoning
    match_reasons = db.Column(db.JSON, default=[])
    # ["Specializes in weight loss", "Similar past clients", "Highly rated"]
    
    potential_concerns = db.Column(db.JSON, default=[])
    # ["Higher price point", "Limited availability"]
    
    # Client Profile (snapshot at match time)
    client_goals = db.Column(db.JSON, default=[])
    client_preferences = db.Column(db.JSON, default={})
    
    # Coach Profile (snapshot at match time)
    coach_specializations = db.Column(db.JSON, default=[])
    coach_stats = db.Column(db.JSON, default={})
    
    # Result Tracking
    client_contacted = db.Column(db.Boolean, default=False)
    resulted_in_booking = db.Column(db.Boolean, default=False)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    client_satisfaction = db.Column(db.Integer)  # 1-5, from post-booking survey
    
    # Timestamps
    matched_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    contacted_at = db.Column(db.DateTime)
    
    # Relationships
    client = db.relationship('User', foreign_keys=[client_id], backref='smart_matches_as_client')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='smart_matches_as_coach')
    booking = db.relationship('Booking', backref='smart_match')
    
    def to_dict(self):
        return {
            'id': self.id,
            'client_id': self.client_id,
            'coach_id': self.coach_id,
            'overall_score': self.overall_score,
            'component_scores': {
                'specialty': self.specialty_match,
                'personality': self.personality_match,
                'availability': self.availability_match,
                'price': self.price_match,
                'location': self.location_match,
                'success_probability': self.success_probability
            },
            'reasoning': {
                'match_reasons': self.match_reasons,
                'concerns': self.potential_concerns
            },
            'result': {
                'contacted': self.client_contacted,
                'booked': self.resulted_in_booking,
                'satisfaction': self.client_satisfaction
            },
            'matched_at': self.matched_at.isoformat() if self.matched_at else None
        }


class PersonalizationProfile(db.Model):
    """User personalization preferences and learning"""
    __tablename__ = 'personalization_profiles'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, unique=True)
    
    # Learning Style
    learning_style = db.Column(db.String(50))  # visual, auditory, kinesthetic, reading
    preferred_content_format = db.Column(db.JSON, default=[])  # ["video", "text", "audio"]
    
    # Communication Preferences
    communication_style = db.Column(db.String(50))  # direct, supportive, analytical, casual
    optimal_message_length = db.Column(db.String(50))  # short, medium, detailed
    preferred_contact_times = db.Column(db.JSON, default=[])  # ["morning", "evening"]
    
    # Motivation Profile
    motivation_type = db.Column(db.String(50))  # intrinsic, extrinsic, social, competitive
    responds_to_challenges = db.Column(db.Boolean)
    responds_to_encouragement = db.Column(db.Boolean)
    responds_to_data = db.Column(db.Boolean)
    
    # Content Preferences
    topic_interests = db.Column(db.JSON, default={})
    # {"nutrition": 0.8, "strength_training": 0.9, "cardio": 0.4}
    content_engagement_history = db.Column(db.JSON, default={})
    # {"video": {"views": 50, "avg_completion": 0.75}, "articles": {"reads": 30, "avg_time": 180}}
    
    # Behavior Patterns
    typical_session_duration = db.Column(db.Integer)  # minutes
    peak_activity_hours = db.Column(db.JSON, default=[])  # [9, 10, 18, 19, 20]
    engagement_frequency = db.Column(db.String(50))  # daily, several_times_week, weekly
    
    # Success Factors
    key_success_drivers = db.Column(db.JSON, default=[])
    # ["accountability", "variety", "social_support", "progress_tracking"]
    
    # Adaptive Settings
    current_difficulty_level = db.Column(db.String(50))  # beginner, intermediate, advanced
    adaptation_speed = db.Column(db.String(50))  # slow, moderate, fast
    
    # ML Features
    embedding_vector = db.Column(db.JSON, default=[])  # User representation for similarity
    cluster_id = db.Column(db.Integer)  # User segment/cluster
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    last_analyzed_at = db.Column(db.DateTime)
    
    # Relationships
    user = db.relationship('User', backref='personalization_profile')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'learning': {
                'style': self.learning_style,
                'preferred_formats': self.preferred_content_format
            },
            'communication': {
                'style': self.communication_style,
                'message_length': self.optimal_message_length,
                'preferred_times': self.preferred_contact_times
            },
            'motivation': {
                'type': self.motivation_type,
                'responds_to': {
                    'challenges': self.responds_to_challenges,
                    'encouragement': self.responds_to_encouragement,
                    'data': self.responds_to_data
                }
            },
            'behavior': {
                'session_duration': self.typical_session_duration,
                'peak_hours': self.peak_activity_hours,
                'frequency': self.engagement_frequency
            },
            'success_drivers': self.key_success_drivers,
            'adaptive': {
                'difficulty_level': self.current_difficulty_level,
                'adaptation_speed': self.adaptation_speed
            },
            'segment': {
                'cluster_id': self.cluster_id
            }
        }
