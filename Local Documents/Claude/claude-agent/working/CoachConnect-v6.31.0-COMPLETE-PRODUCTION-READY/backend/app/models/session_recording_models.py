"""
Session Recording Models - v6.8.0 Phase 2
Cloud video storage with timestamps, bookmarks, and playback controls
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class SessionRecording(db.Model):
    """Video recordings of coaching sessions"""
    __tablename__ = 'session_recordings'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'), nullable=False, unique=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Recording Info
    title = db.Column(db.String(255))
    description = db.Column(db.Text)
    
    # Video File
    video_path = db.Column(db.String(500))  # S3/cloud path
    thumbnail_path = db.Column(db.String(500))
    duration_seconds = db.Column(db.Integer)
    file_size = db.Column(db.BigInteger)  # bytes
    
    # Video Metadata
    resolution = db.Column(db.String(20))  # 1920x1080, 1280x720
    codec = db.Column(db.String(50))
    bitrate = db.Column(db.Integer)
    fps = db.Column(db.Integer)
    
    # Processing Status
    processing_status = db.Column(db.String(50), default='pending')  # pending, processing, completed, failed
    processing_progress = db.Column(db.Integer, default=0)  # 0-100
    processing_error = db.Column(db.Text)
    
    # Access Control
    is_public = db.Column(db.Boolean, default=False)
    shared_with = db.Column(JSON, default=[])  # User IDs
    share_token = db.Column(db.String(100), unique=True)
    share_expires_at = db.Column(db.DateTime)
    
    # Privacy
    consent_given = db.Column(db.Boolean, default=False)
    consent_by = db.Column(db.Integer)  # User ID who consented
    consent_at = db.Column(db.DateTime)
    
    # Analytics
    view_count = db.Column(db.Integer, default=0)
    download_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    recorded_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    uploaded_at = db.Column(db.DateTime)
    processed_at = db.Column(db.DateTime)
    expires_at = db.Column(db.DateTime)  # Auto-delete date
    
    # Relationships
    booking = db.relationship('Booking', backref=db.backref('recording', uselist=False))
    coach = db.relationship('User', foreign_keys=[coach_id], backref='recordings_as_coach')
    client = db.relationship('User', foreign_keys=[client_id], backref='recordings_as_client')
    
    def to_dict(self, include_path=False):
        return {
            'id': self.id,
            'booking_id': self.booking_id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'title': self.title,
            'description': self.description,
            'video': {
                'path': self.video_path if include_path else None,
                'thumbnail': self.thumbnail_path,
                'duration_seconds': self.duration_seconds,
                'duration_formatted': self._format_duration() if self.duration_seconds else None,
                'file_size': self.file_size,
                'file_size_mb': round(self.file_size / (1024 * 1024), 2) if self.file_size else 0,
                'resolution': self.resolution,
                'codec': self.codec
            },
            'processing': {
                'status': self.processing_status,
                'progress': self.processing_progress,
                'error': self.processing_error
            },
            'access': {
                'is_public': self.is_public,
                'shared_with': self.shared_with,
                'share_token': self.share_token,
                'share_expires_at': self.share_expires_at.isoformat() if self.share_expires_at else None
            },
            'privacy': {
                'consent_given': self.consent_given,
                'consent_by': self.consent_by,
                'consent_at': self.consent_at.isoformat() if self.consent_at else None
            },
            'analytics': {
                'view_count': self.view_count,
                'download_count': self.download_count
            },
            'timestamps': {
                'recorded_at': self.recorded_at.isoformat() if self.recorded_at else None,
                'expires_at': self.expires_at.isoformat() if self.expires_at else None
            }
        }
    
    def _format_duration(self):
        """Format duration as HH:MM:SS"""
        if not self.duration_seconds:
            return "00:00:00"
        hours = self.duration_seconds // 3600
        minutes = (self.duration_seconds % 3600) // 60
        seconds = self.duration_seconds % 60
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class RecordingBookmark(db.Model):
    """Bookmarks/chapters within recordings"""
    __tablename__ = 'recording_bookmarks'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    recording_id = db.Column(db.Integer, db.ForeignKey('session_recordings.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Bookmark Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Timestamp
    timestamp_seconds = db.Column(db.Integer, nullable=False)
    
    # Category
    bookmark_type = db.Column(db.String(50), default='chapter')  # chapter, note, highlight, question
    
    # Tags
    tags = db.Column(JSON, default=[])
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    recording = db.relationship('SessionRecording', backref='bookmarks')
    user = db.relationship('User', backref='recording_bookmarks')
    
    def to_dict(self):
        return {
            'id': self.id,
            'recording_id': self.recording_id,
            'user_id': self.user_id,
            'title': self.title,
            'description': self.description,
            'timestamp_seconds': self.timestamp_seconds,
            'timestamp_formatted': self._format_timestamp(),
            'bookmark_type': self.bookmark_type,
            'tags': self.tags,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
    
    def _format_timestamp(self):
        """Format timestamp as MM:SS or HH:MM:SS"""
        if self.timestamp_seconds >= 3600:
            hours = self.timestamp_seconds // 3600
            minutes = (self.timestamp_seconds % 3600) // 60
            seconds = self.timestamp_seconds % 60
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        else:
            minutes = self.timestamp_seconds // 60
            seconds = self.timestamp_seconds % 60
            return f"{minutes:02d}:{seconds:02d}"


class RecordingView(db.Model):
    """Track recording views for analytics"""
    __tablename__ = 'recording_views'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    recording_id = db.Column(db.Integer, db.ForeignKey('session_recordings.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # View Info
    watch_duration_seconds = db.Column(db.Integer)  # How much watched
    completed = db.Column(db.Boolean, default=False)  # Watched to end
    
    # Progress
    last_position_seconds = db.Column(db.Integer)  # Resume position
    
    # Device
    device_type = db.Column(db.String(50))  # web, ios, android
    ip_address = db.Column(db.String(45))
    user_agent = db.Column(db.String(500))
    
    # Timestamps
    started_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    ended_at = db.Column(db.DateTime)
    
    # Relationships
    recording = db.relationship('SessionRecording', backref='views')
    user = db.relationship('User', backref='recording_views')
    
    def to_dict(self):
        return {
            'id': self.id,
            'recording_id': self.recording_id,
            'user_id': self.user_id,
            'watch_duration_seconds': self.watch_duration_seconds,
            'completed': self.completed,
            'last_position_seconds': self.last_position_seconds,
            'device_type': self.device_type,
            'started_at': self.started_at.isoformat() if self.started_at else None,
            'ended_at': self.ended_at.isoformat() if self.ended_at else None
        }


class RecordingTranscript(db.Model):
    """Transcripts of session recordings"""
    __tablename__ = 'recording_transcripts'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    recording_id = db.Column(db.Integer, db.ForeignKey('session_recordings.id'), nullable=False, unique=True)
    
    # Transcript Data
    full_transcript = db.Column(db.Text)
    transcript_segments = db.Column(JSON)  # Array of timestamped segments
    # Example: [
    #   {"start": 0, "end": 5, "speaker": "Coach", "text": "Let's begin"},
    #   {"start": 5, "end": 10, "speaker": "Client", "text": "Sounds good"}
    # ]
    
    # Processing
    language = db.Column(db.String(10), default='en')
    confidence_score = db.Column(db.Float)
    
    # Keywords
    keywords = db.Column(JSON, default=[])
    
    # Status
    status = db.Column(db.String(50), default='pending')  # pending, processing, completed, failed
    
    # Timestamps
    generated_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    recording = db.relationship('SessionRecording', backref=db.backref('transcript', uselist=False))
    
    def to_dict(self):
        return {
            'id': self.id,
            'recording_id': self.recording_id,
            'full_transcript': self.full_transcript,
            'transcript_segments': self.transcript_segments,
            'language': self.language,
            'confidence_score': self.confidence_score,
            'keywords': self.keywords,
            'status': self.status,
            'generated_at': self.generated_at.isoformat() if self.generated_at else None
        }
