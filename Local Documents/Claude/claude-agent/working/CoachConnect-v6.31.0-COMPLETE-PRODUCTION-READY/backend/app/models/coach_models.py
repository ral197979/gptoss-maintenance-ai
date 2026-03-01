"""
CoachConnect - Specialized Models for Coach Marketplace
Version: 4.0.0
Extends base marketplace models with coach-specific features
"""

from datetime import datetime, timedelta
from typing import Optional, List
import enum
from .marketplace_models import db, User, Listing, TransactionStatus
from sqlalchemy.dialects.postgresql import JSON, ARRAY


# ===== COACH-SPECIFIC ENUMS =====

class CoachSpecialty(enum.Enum):
    """Coaching specialties"""
    LIFE_COACHING = "life_coaching"
    BUSINESS_COACHING = "business_coaching"
    CAREER_COACHING = "career_coaching"
    EXECUTIVE_COACHING = "executive_coaching"
    HEALTH_WELLNESS = "health_wellness"
    FITNESS_COACHING = "fitness_coaching"
    RELATIONSHIP_COACHING = "relationship_coaching"
    FINANCIAL_COACHING = "financial_coaching"
    MINDFULNESS_MEDITATION = "mindfulness_meditation"
    LEADERSHIP_COACHING = "leadership_coaching"
    PERFORMANCE_COACHING = "performance_coaching"
    SPIRITUAL_COACHING = "spiritual_coaching"
    CAREER_TRANSITION = "career_transition"
    ENTREPRENEUR_COACHING = "entrepreneur_coaching"
    NUTRITION_COACHING = "nutrition_coaching"


class CertificationType(enum.Enum):
    """Coach certifications"""
    ICF_ACC = "icf_acc"  # Associate Certified Coach
    ICF_PCC = "icf_pcc"  # Professional Certified Coach
    ICF_MCC = "icf_mcc"  # Master Certified Coach
    EMCC_FOUNDATION = "emcc_foundation"
    EMCC_PRACTITIONER = "emcc_practitioner"
    EMCC_SENIOR = "emcc_senior"
    EMCC_MASTER = "emcc_master"
    NBC_HWC = "nbc_hwc"  # National Board Certified Health & Wellness Coach
    NBHWC = "nbhwc"  # National Board for Health & Wellness Coaching
    ACC_ACCREDITED = "acc_accredited"
    OTHER = "other"


class SessionType(enum.Enum):
    """Types of coaching sessions"""
    ONE_ON_ONE = "one_on_one"
    GROUP_COACHING = "group_coaching"
    WORKSHOP = "workshop"
    MASTERCLASS = "masterclass"
    MENTORSHIP_PROGRAM = "mentorship_program"
    PACKAGE_SESSIONS = "package_sessions"


class SessionFormat(enum.Enum):
    """Session delivery formats"""
    VIDEO_CALL = "video_call"
    PHONE_CALL = "phone_call"
    IN_PERSON = "in_person"
    CHAT_MESSAGING = "chat_messaging"
    EMAIL_COACHING = "email_coaching"


# ===== COACH-SPECIFIC MODELS =====

class CoachProfile(db.Model):
    """Extended profile for coaches with credentials and specialties"""
    __tablename__ = 'coach_profiles'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), unique=True, nullable=False)
    
    # Professional Info
    years_experience = db.Column(db.Integer)
    coaching_philosophy = db.Column(db.Text)
    approach_methodology = db.Column(db.Text)
    success_stories = db.Column(db.Text)
    
    # Specialties
    primary_specialty = db.Column(db.Enum(CoachSpecialty))
    specialties = db.Column(ARRAY(db.String))  # Multiple specialties
    
    # Credentials
    certifications = db.Column(JSON)  # List of certification objects
    education = db.Column(JSON)  # Educational background
    training_programs = db.Column(JSON)  # Completed training
    
    # Verification
    certification_verified = db.Column(db.Boolean, default=False)
    background_check_date = db.Column(db.DateTime)
    insurance_verified = db.Column(db.Boolean, default=False)
    
    # Availability
    available_hours_per_week = db.Column(db.Integer)
    timezone = db.Column(db.String(50))
    languages_spoken = db.Column(ARRAY(db.String))
    
    # Preferences
    min_session_price = db.Column(db.Float)
    max_clients = db.Column(db.Integer)
    preferred_session_formats = db.Column(ARRAY(db.String))
    
    # Stats
    total_clients_coached = db.Column(db.Integer, default=0)
    total_sessions_completed = db.Column(db.Integer, default=0)
    client_retention_rate = db.Column(db.Float)  # Percentage
    
    # Social Proof
    featured = db.Column(db.Boolean, default=False)
    top_rated = db.Column(db.Boolean, default=False)
    response_time_hours = db.Column(db.Float)  # Average response time
    
    # Metadata
    website_url = db.Column(db.String(500))
    linkedin_url = db.Column(db.String(500))
    video_intro_url = db.Column(db.String(500))
    portfolio_urls = db.Column(ARRAY(db.String))
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref=db.backref('coach_profile', uselist=False))
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'years_experience': self.years_experience,
            'coaching_philosophy': self.coaching_philosophy,
            'approach_methodology': self.approach_methodology,
            'primary_specialty': self.primary_specialty.value if self.primary_specialty else None,
            'specialties': self.specialties,
            'certifications': self.certifications,
            'education': self.education,
            'certification_verified': self.certification_verified,
            'languages_spoken': self.languages_spoken,
            'total_clients_coached': self.total_clients_coached,
            'total_sessions_completed': self.total_sessions_completed,
            'client_retention_rate': self.client_retention_rate,
            'featured': self.featured,
            'top_rated': self.top_rated,
            'response_time_hours': self.response_time_hours,
            'website_url': self.website_url,
            'linkedin_url': self.linkedin_url,
            'video_intro_url': self.video_intro_url,
            'timezone': self.timezone,
        }


class CoachingSession(db.Model):
    """Represents a coaching session/program listing"""
    __tablename__ = 'coaching_sessions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    listing_id = db.Column(db.Integer, db.ForeignKey('listings.id'), nullable=False)
    
    # Session Details
    session_type = db.Column(db.Enum(SessionType), nullable=False)
    session_format = db.Column(db.Enum(SessionFormat), nullable=False)
    duration_minutes = db.Column(db.Integer, nullable=False)
    
    # For packages/programs
    is_package = db.Column(db.Boolean, default=False)
    sessions_in_package = db.Column(db.Integer)
    package_duration_weeks = db.Column(db.Integer)
    
    # Capacity (for group sessions)
    min_participants = db.Column(db.Integer, default=1)
    max_participants = db.Column(db.Integer, default=1)
    
    # Session Structure
    includes_homework = db.Column(db.Boolean, default=False)
    includes_resources = db.Column(db.Boolean, default=False)
    includes_followup = db.Column(db.Boolean, default=False)
    session_outline = db.Column(JSON)  # Structured outline
    
    # Goals & Outcomes
    target_audience = db.Column(db.String(500))
    key_outcomes = db.Column(ARRAY(db.String))
    prerequisites = db.Column(db.Text)
    
    # Materials
    materials_included = db.Column(ARRAY(db.String))
    preparation_required = db.Column(db.Text)
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    listing = db.relationship('Listing', backref='coaching_session')
    
    def to_dict(self):
        return {
            'id': self.id,
            'listing_id': self.listing_id,
            'session_type': self.session_type.value,
            'session_format': self.session_format.value,
            'duration_minutes': self.duration_minutes,
            'is_package': self.is_package,
            'sessions_in_package': self.sessions_in_package,
            'max_participants': self.max_participants,
            'target_audience': self.target_audience,
            'key_outcomes': self.key_outcomes,
            'materials_included': self.materials_included,
        }


class CoachingBooking(db.Model):
    """Booking for coaching sessions"""
    __tablename__ = 'coaching_bookings'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # References
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    session_id = db.Column(db.Integer, db.ForeignKey('coaching_sessions.id'), nullable=False)
    
    # Booking Details
    scheduled_date = db.Column(db.DateTime, nullable=False)
    duration_minutes = db.Column(db.Integer, nullable=False)
    timezone = db.Column(db.String(50))
    
    # Session Info
    meeting_link = db.Column(db.String(500))
    meeting_platform = db.Column(db.String(50))  # Zoom, Teams, Google Meet, etc.
    location_address = db.Column(db.String(500))  # For in-person
    
    # Status
    status = db.Column(db.Enum(TransactionStatus), default=TransactionStatus.PENDING)
    confirmed_by_coach = db.Column(db.Boolean, default=False)
    confirmed_by_client = db.Column(db.Boolean, default=False)
    
    # Preparation
    client_goals = db.Column(db.Text)  # What client wants to achieve
    client_notes = db.Column(db.Text)
    coach_preparation_notes = db.Column(db.Text)
    
    # Follow-up
    session_notes = db.Column(db.Text)  # Coach's notes
    action_items = db.Column(JSON)  # List of action items
    homework_assigned = db.Column(db.Text)
    next_session_recommendation = db.Column(db.Text)
    
    # Completion
    completed_at = db.Column(db.DateTime)
    no_show = db.Column(db.Boolean, default=False)
    cancelled_at = db.Column(db.DateTime)
    cancellation_reason = db.Column(db.Text)
    
    # Payment
    amount_paid = db.Column(db.Float)
    payment_status = db.Column(db.String(20))
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    client = db.relationship('User', foreign_keys=[client_id], backref='client_bookings')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coach_bookings')
    session = db.relationship('CoachingSession', backref='bookings')
    
    def to_dict(self):
        return {
            'id': self.id,
            'client_id': self.client_id,
            'coach_id': self.coach_id,
            'session_id': self.session_id,
            'scheduled_date': self.scheduled_date.isoformat() if self.scheduled_date else None,
            'duration_minutes': self.duration_minutes,
            'status': self.status.value,
            'confirmed_by_coach': self.confirmed_by_coach,
            'confirmed_by_client': self.confirmed_by_client,
            'meeting_link': self.meeting_link,
            'meeting_platform': self.meeting_platform,
            'client_goals': self.client_goals,
            'completed_at': self.completed_at.isoformat() if self.completed_at else None,
        }


class ClientProgress(db.Model):
    """Track client progress across coaching sessions"""
    __tablename__ = 'client_progress'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Goals
    primary_goal = db.Column(db.Text)
    secondary_goals = db.Column(ARRAY(db.String))
    goal_deadline = db.Column(db.DateTime)
    
    # Progress Tracking
    milestones = db.Column(JSON)  # List of milestone objects
    achievements = db.Column(ARRAY(db.String))
    challenges = db.Column(db.Text)
    
    # Metrics
    progress_percentage = db.Column(db.Float)
    satisfaction_score = db.Column(db.Integer)  # 1-10
    engagement_level = db.Column(db.String(20))  # high, medium, low
    
    # Notes
    coach_observations = db.Column(db.Text)
    client_reflections = db.Column(db.Text)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    client = db.relationship('User', foreign_keys=[client_id])
    coach = db.relationship('User', foreign_keys=[coach_id])
    
    def to_dict(self):
        return {
            'id': self.id,
            'client_id': self.client_id,
            'coach_id': self.coach_id,
            'primary_goal': self.primary_goal,
            'secondary_goals': self.secondary_goals,
            'progress_percentage': self.progress_percentage,
            'satisfaction_score': self.satisfaction_score,
            'achievements': self.achievements,
            'is_active': self.is_active,
        }


class Testimonial(db.Model):
    """Client testimonials for coaches"""
    __tablename__ = 'testimonials'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    
    # Content
    title = db.Column(db.String(200))
    content = db.Column(db.Text, nullable=False)
    rating = db.Column(db.Integer, nullable=False)  # 1-5
    
    # Specifics
    transformation_achieved = db.Column(db.Text)
    would_recommend = db.Column(db.Boolean, default=True)
    
    # Verification
    verified = db.Column(db.Boolean, default=False)
    featured = db.Column(db.Boolean, default=False)
    
    # Moderation
    approved = db.Column(db.Boolean, default=False)
    moderation_notes = db.Column(db.Text)
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='received_testimonials')
    client = db.relationship('User', foreign_keys=[client_id], backref='given_testimonials')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'title': self.title,
            'content': self.content,
            'rating': self.rating,
            'transformation_achieved': self.transformation_achieved,
            'verified': self.verified,
            'featured': self.featured,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }


# ===== MESSAGING MODELS (v4.7.0) =====

class Conversation(db.Model):
    """Conversation between user and coach"""
    __tablename__ = 'conversations'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = db.Column(db.String(36), db.ForeignKey('users.id'), nullable=False)
    coach_id = db.Column(db.String(36), db.ForeignKey('users.id'), nullable=False)
    last_message = db.Column(db.Text)
    last_message_at = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    messages = db.relationship('Message', backref='conversation', lazy='dynamic')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'coach_id': self.coach_id,
            'last_message': self.last_message,
            'last_message_at': self.last_message_at.isoformat() if self.last_message_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }


class Message(db.Model):
    """Individual message in a conversation"""
    __tablename__ = 'messages'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    conversation_id = db.Column(db.String(36), db.ForeignKey('conversations.id'), nullable=False)
    sender_id = db.Column(db.String(36), db.ForeignKey('users.id'), nullable=False)
    recipient_id = db.Column(db.String(36), db.ForeignKey('users.id'), nullable=False)
    content = db.Column(db.Text, nullable=False)
    message_type = db.Column(db.String(20), default='text')  # text, image, file, booking
    is_read = db.Column(db.Boolean, default=False)
    read_at = db.Column(db.DateTime)
    is_deleted = db.Column(db.Boolean, default=False)
    deleted_at = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'conversation_id': self.conversation_id,
            'sender_id': self.sender_id,
            'recipient_id': self.recipient_id,
            'content': self.content,
            'message_type': self.message_type,
            'is_read': self.is_read,
            'read_at': self.read_at.isoformat() if self.read_at else None,
            'is_deleted': self.is_deleted,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


# ===== REVIEW MODELS (v4.7.0) =====

class Review(db.Model):
    """Coach reviews and ratings"""
    __tablename__ = 'reviews'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    coach_id = db.Column(db.String(36), db.ForeignKey('coach_profiles.id'), nullable=False)
    reviewer_id = db.Column(db.String(36), db.ForeignKey('users.id'), nullable=False)
    booking_id = db.Column(db.String(36), db.ForeignKey('coaching_bookings.id'))
    rating = db.Column(db.Integer, nullable=False)  # 1-5
    comment = db.Column(db.Text)
    coach_response = db.Column(db.Text)
    response_at = db.Column(db.DateTime)
    is_published = db.Column(db.Boolean, default=True)
    is_verified = db.Column(db.Boolean, default=False)
    is_edited = db.Column(db.Boolean, default=False)
    helpful_count = db.Column(db.Integer, default=0)
    is_reported = db.Column(db.Boolean, default=False)
    report_reason = db.Column(db.String(255))
    reported_by = db.Column(db.String(36))
    reported_at = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'reviewer_id': self.reviewer_id,
            'booking_id': self.booking_id,
            'rating': self.rating,
            'comment': self.comment,
            'coach_response': self.coach_response,
            'response_at': self.response_at.isoformat() if self.response_at else None,
            'is_published': self.is_published,
            'is_verified': self.is_verified,
            'is_edited': self.is_edited,
            'helpful_count': self.helpful_count,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }
