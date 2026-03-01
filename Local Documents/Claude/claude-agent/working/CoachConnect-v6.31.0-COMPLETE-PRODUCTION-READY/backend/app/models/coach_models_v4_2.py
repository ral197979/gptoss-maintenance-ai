"""
CoachConnect v4.2.0 - Enhanced Session Models
New Features:
- Localized in-person session locations
- Online group and individual sessions
- Video/voice recording capabilities
- Enhanced participant management
"""

from datetime import datetime
from typing import Optional, List
import enum
from .marketplace_models import db, User
from sqlalchemy.dialects.postgresql import JSON, ARRAY


# ===== NEW ENUMS FOR v4.2.0 =====

class LocationType(enum.Enum):
    """Types of physical locations"""
    COACH_OFFICE = "coach_office"
    CLIENT_LOCATION = "client_location"
    SHARED_SPACE = "shared_space"
    COWORKING = "coworking"
    CONFERENCE_ROOM = "conference_room"
    OUTDOOR = "outdoor"
    GYM_STUDIO = "gym_studio"
    CAFE = "cafe"
    OTHER = "other"


class RecordingType(enum.Enum):
    """Types of recordings"""
    VIDEO_AUDIO = "video_audio"
    AUDIO_ONLY = "audio_only"
    SCREEN_SHARE = "screen_share"
    TRANSCRIPT = "transcript"


class RecordingStatus(enum.Enum):
    """Recording processing status"""
    RECORDING = "recording"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"
    ARCHIVED = "archived"


class ParticipantRole(enum.Enum):
    """Participant roles in group sessions"""
    HOST = "host"
    CO_HOST = "co_host"
    PARTICIPANT = "participant"
    OBSERVER = "observer"


class ParticipantStatus(enum.Enum):
    """Participant attendance status"""
    REGISTERED = "registered"
    CONFIRMED = "confirmed"
    ATTENDED = "attended"
    NO_SHOW = "no_show"
    CANCELLED = "cancelled"


class VideoProvider(enum.Enum):
    """Video conferencing providers"""
    ZOOM = "zoom"
    GOOGLE_MEET = "google_meet"
    MICROSOFT_TEAMS = "microsoft_teams"
    WEBEX = "webex"
    CUSTOM = "custom"
    IN_APP = "in_app"


# ===== NEW MODELS FOR v4.2.0 =====

class SessionLocation(db.Model):
    """Physical locations for in-person coaching sessions"""
    __tablename__ = 'session_locations'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Location Details
    name = db.Column(db.String(200), nullable=False)
    location_type = db.Column(db.Enum(LocationType), nullable=False)
    description = db.Column(db.Text)
    
    # Address
    street_address = db.Column(db.String(500))
    city = db.Column(db.String(100), nullable=False)
    state_province = db.Column(db.String(100))
    country = db.Column(db.String(100), nullable=False)
    postal_code = db.Column(db.String(20))
    
    # Geocoding
    latitude = db.Column(db.Float)
    longitude = db.Column(db.Float)
    
    # Facilities
    amenities = db.Column(ARRAY(db.String))  # e.g., ["wifi", "parking", "wheelchair_accessible"]
    capacity = db.Column(db.Integer)
    private_space = db.Column(db.Boolean, default=True)
    
    # Access
    access_instructions = db.Column(db.Text)
    parking_info = db.Column(db.Text)
    public_transport_info = db.Column(db.Text)
    
    # Availability
    is_active = db.Column(db.Boolean, default=True)
    available_for_group = db.Column(db.Boolean, default=True)
    
    # Media
    photos = db.Column(ARRAY(db.String))
    virtual_tour_url = db.Column(db.String(500))
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='session_locations')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'location_type': self.location_type.value,
            'description': self.description,
            'street_address': self.street_address,
            'city': self.city,
            'state_province': self.state_province,
            'country': self.country,
            'postal_code': self.postal_code,
            'latitude': self.latitude,
            'longitude': self.longitude,
            'amenities': self.amenities,
            'capacity': self.capacity,
            'private_space': self.private_space,
            'access_instructions': self.access_instructions,
            'parking_info': self.parking_info,
            'available_for_group': self.available_for_group,
            'photos': self.photos,
            'is_active': self.is_active,
        }


class SessionParticipant(db.Model):
    """Participants in group coaching sessions"""
    __tablename__ = 'session_participants'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Participant Info
    role = db.Column(db.Enum(ParticipantRole), default=ParticipantRole.PARTICIPANT)
    status = db.Column(db.Enum(ParticipantStatus), default=ParticipantStatus.REGISTERED)
    
    # Registration
    registered_at = db.Column(db.DateTime, default=datetime.utcnow)
    confirmed_at = db.Column(db.DateTime)
    
    # Attendance
    joined_at = db.Column(db.DateTime)
    left_at = db.Column(db.DateTime)
    attendance_duration_minutes = db.Column(db.Integer)
    
    # Participant Goals/Notes
    personal_goals = db.Column(db.Text)
    preparation_notes = db.Column(db.Text)
    
    # Payment
    amount_paid = db.Column(db.Float)
    payment_status = db.Column(db.String(20))
    
    # Feedback
    session_feedback = db.Column(db.Text)
    rating = db.Column(db.Integer)  # 1-5
    
    # Cancellation
    cancelled_at = db.Column(db.DateTime)
    cancellation_reason = db.Column(db.Text)
    refund_amount = db.Column(db.Float)
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    booking = db.relationship('CoachingBooking', backref='participants')
    user = db.relationship('User', backref='session_participations')
    
    def to_dict(self):
        return {
            'id': self.id,
            'booking_id': self.booking_id,
            'user_id': self.user_id,
            'role': self.role.value,
            'status': self.status.value,
            'registered_at': self.registered_at.isoformat() if self.registered_at else None,
            'confirmed_at': self.confirmed_at.isoformat() if self.confirmed_at else None,
            'joined_at': self.joined_at.isoformat() if self.joined_at else None,
            'attendance_duration_minutes': self.attendance_duration_minutes,
            'personal_goals': self.personal_goals,
            'amount_paid': self.amount_paid,
            'payment_status': self.payment_status,
            'rating': self.rating,
        }


class VideoRecording(db.Model):
    """Recordings of coaching sessions"""
    __tablename__ = 'video_recordings'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'), nullable=False)
    
    # Recording Info
    recording_type = db.Column(db.Enum(RecordingType), nullable=False)
    status = db.Column(db.Enum(RecordingStatus), default=RecordingStatus.RECORDING)
    
    # File Info
    file_url = db.Column(db.String(1000))
    file_size_mb = db.Column(db.Float)
    duration_minutes = db.Column(db.Integer)
    
    # Streaming Info (for in-progress recordings)
    stream_url = db.Column(db.String(1000))
    hls_playlist_url = db.Column(db.String(1000))
    
    # Recording Metadata
    video_provider = db.Column(db.Enum(VideoProvider))
    provider_recording_id = db.Column(db.String(200))
    recording_start_time = db.Column(db.DateTime)
    recording_end_time = db.Column(db.DateTime)
    
    # Processing
    processing_started_at = db.Column(db.DateTime)
    processing_completed_at = db.Column(db.DateTime)
    processing_error = db.Column(db.Text)
    
    # Transcript
    transcript_url = db.Column(db.String(1000))
    transcript_text = db.Column(db.Text)
    has_transcript = db.Column(db.Boolean, default=False)
    
    # Access Control
    is_public = db.Column(db.Boolean, default=False)
    password_protected = db.Column(db.Boolean, default=False)
    password_hash = db.Column(db.String(255))
    
    # Sharing
    share_token = db.Column(db.String(100), unique=True)
    expires_at = db.Column(db.DateTime)
    download_enabled = db.Column(db.Boolean, default=True)
    
    # Analytics
    view_count = db.Column(db.Integer, default=0)
    download_count = db.Column(db.Integer, default=0)
    
    # Storage
    storage_provider = db.Column(db.String(50))  # s3, azure, gcp, local
    storage_path = db.Column(db.String(1000))
    
    # Retention
    auto_delete_at = db.Column(db.DateTime)
    archived = db.Column(db.Boolean, default=False)
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    booking = db.relationship('CoachingBooking', backref='recordings')
    
    def to_dict(self):
        return {
            'id': self.id,
            'booking_id': self.booking_id,
            'recording_type': self.recording_type.value,
            'status': self.status.value,
            'file_url': self.file_url if not self.password_protected else None,
            'file_size_mb': self.file_size_mb,
            'duration_minutes': self.duration_minutes,
            'recording_start_time': self.recording_start_time.isoformat() if self.recording_start_time else None,
            'recording_end_time': self.recording_end_time.isoformat() if self.recording_end_time else None,
            'has_transcript': self.has_transcript,
            'is_public': self.is_public,
            'password_protected': self.password_protected,
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'view_count': self.view_count,
            'download_enabled': self.download_enabled,
        }


class EnhancedCoachingBooking(db.Model):
    """
    Enhanced booking model for v4.2.0
    Extends base CoachingBooking with new features
    """
    __tablename__ = 'enhanced_coaching_bookings'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'), unique=True)
    
    # Location (for in-person)
    location_id = db.Column(db.Integer, db.ForeignKey('session_locations.id'))
    custom_location_name = db.Column(db.String(200))
    custom_location_address = db.Column(db.String(500))
    custom_location_latitude = db.Column(db.Float)
    custom_location_longitude = db.Column(db.Float)
    
    # Video Conferencing (enhanced)
    video_provider = db.Column(db.Enum(VideoProvider))
    video_room_id = db.Column(db.String(200))
    video_room_password = db.Column(db.String(200))
    waiting_room_enabled = db.Column(db.Boolean, default=True)
    
    # Recording Settings
    recording_enabled = db.Column(db.Boolean, default=False)
    recording_consent_coach = db.Column(db.Boolean, default=False)
    recording_consent_client = db.Column(db.Boolean, default=False)
    auto_record = db.Column(db.Boolean, default=False)
    record_audio_only = db.Column(db.Boolean, default=False)
    
    # Group Session Features
    is_group_session = db.Column(db.Boolean, default=False)
    current_participants = db.Column(db.Integer, default=0)
    max_participants = db.Column(db.Integer, default=1)
    allow_waitlist = db.Column(db.Boolean, default=False)
    waitlist_count = db.Column(db.Integer, default=0)
    
    # Interactive Features
    chat_enabled = db.Column(db.Boolean, default=True)
    screen_share_enabled = db.Column(db.Boolean, default=True)
    whiteboard_enabled = db.Column(db.Boolean, default=False)
    breakout_rooms_enabled = db.Column(db.Boolean, default=False)
    polls_enabled = db.Column(db.Boolean, default=False)
    
    # Session Materials
    pre_session_materials = db.Column(JSON)  # List of material URLs/files
    post_session_materials = db.Column(JSON)
    
    # Reminders
    reminder_sent_24h = db.Column(db.Boolean, default=False)
    reminder_sent_1h = db.Column(db.Boolean, default=False)
    reminder_sent_15m = db.Column(db.Boolean, default=False)
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    booking = db.relationship('CoachingBooking', backref=db.backref('enhanced_details', uselist=False))
    location = db.relationship('SessionLocation', backref='bookings')
    
    def to_dict(self):
        return {
            'id': self.id,
            'booking_id': self.booking_id,
            'location_id': self.location_id,
            'custom_location_name': self.custom_location_name,
            'custom_location_address': self.custom_location_address,
            'video_provider': self.video_provider.value if self.video_provider else None,
            'video_room_id': self.video_room_id,
            'waiting_room_enabled': self.waiting_room_enabled,
            'recording_enabled': self.recording_enabled,
            'recording_consent_coach': self.recording_consent_coach,
            'recording_consent_client': self.recording_consent_client,
            'is_group_session': self.is_group_session,
            'current_participants': self.current_participants,
            'max_participants': self.max_participants,
            'allow_waitlist': self.allow_waitlist,
            'waitlist_count': self.waitlist_count,
            'chat_enabled': self.chat_enabled,
            'screen_share_enabled': self.screen_share_enabled,
            'whiteboard_enabled': self.whiteboard_enabled,
        }


# Alias for backward compatibility
Location = SessionLocation
