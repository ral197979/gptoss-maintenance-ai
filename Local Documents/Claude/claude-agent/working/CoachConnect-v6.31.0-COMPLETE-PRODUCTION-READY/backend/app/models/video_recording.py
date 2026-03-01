"""
Video Recording Model - Session Video Management
CoachConnect v6.0.0

Database model for video recordings of coaching sessions
"""

from app import db
from datetime import datetime


class VideoRecording(db.Model):
    """Video Recording of Coaching Sessions"""
    
    __tablename__ = 'video_recordings'
    
    id = db.Column(db.Integer, primary_key=True)
    tenant_id = db.Column(db.Integer, db.ForeignKey("tenants.id"), nullable=False, index=True)
    session_id = db.Column(db.Integer, nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Video details
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # File information
    filename = db.Column(db.String(255), nullable=False)
    file_path = db.Column(db.String(500))  # Storage path
    file_size = db.Column(db.BigInteger)  # Bytes
    file_url = db.Column(db.String(500))  # CDN or storage URL
    
    # Video metadata
    duration = db.Column(db.Integer)  # Duration in seconds
    resolution = db.Column(db.String(20))  # e.g., "1920x1080"
    format = db.Column(db.String(20))  # e.g., "mp4", "webm"
    codec = db.Column(db.String(50))
    bitrate = db.Column(db.Integer)
    fps = db.Column(db.Integer)  # Frames per second
    
    # Thumbnail
    thumbnail_url = db.Column(db.String(500))
    thumbnail_path = db.Column(db.String(500))
    
    # Processing status
    processing_status = db.Column(db.String(20), default='pending')  # 'pending', 'processing', 'completed', 'failed'
    processing_progress = db.Column(db.Integer, default=0)  # 0-100
    processing_error = db.Column(db.Text)
    
    # Upload tracking
    upload_status = db.Column(db.String(20), default='pending')  # 'pending', 'uploading', 'completed', 'failed'
    upload_progress = db.Column(db.Integer, default=0)  # 0-100
    
    # Access control
    is_public = db.Column(db.Boolean, default=False)
    access_level = db.Column(db.String(20), default='private')  # 'private', 'participants', 'public'
    
    # Recording type
    recording_type = db.Column(db.String(20), default='session')  # 'session', 'screen', 'camera', 'both'
    
    # Transcription link
    has_transcription = db.Column(db.Boolean, default=False)
    
    # Metadata
    recorded_at = db.Column(db.DateTime)
    uploaded_at = db.Column(db.DateTime)
    processed_at = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref=db.backref('video_recordings', lazy='dynamic'))
    
    # Indexes
    __table_args__ = (
        db.Index('idx_session_user', 'session_id', 'user_id'),
        db.Index('idx_processing_status', 'processing_status'),
        {'extend_existing': True},
    )
    
    def __repr__(self):
        return f'<VideoRecording id={self.id} title={self.title}>'
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'session_id': self.session_id,
            'user_id': self.user_id,
            'title': self.title,
            'description': self.description,
            'filename': self.filename,
            'file_url': self.file_url,
            'file_size': self.file_size,
            'duration': self.duration,
            'resolution': self.resolution,
            'format': self.format,
            'thumbnail_url': self.thumbnail_url,
            'processing_status': self.processing_status,
            'processing_progress': self.processing_progress,
            'upload_status': self.upload_status,
            'upload_progress': self.upload_progress,
            'is_public': self.is_public,
            'access_level': self.access_level,
            'recording_type': self.recording_type,
            'has_transcription': self.has_transcription,
            'recorded_at': self.recorded_at.isoformat() if self.recorded_at else None,
            'uploaded_at': self.uploaded_at.isoformat() if self.uploaded_at else None,
            'processed_at': self.processed_at.isoformat() if self.processed_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class VideoView(db.Model):
    """Video View Tracking"""
    
    __tablename__ = 'video_views'
    
    id = db.Column(db.Integer, primary_key=True)
    video_id = db.Column(db.Integer, db.ForeignKey('video_recordings.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # View details
    duration_watched = db.Column(db.Integer, default=0)  # Seconds watched
    completion_percentage = db.Column(db.Integer, default=0)  # 0-100
    
    # Session info
    ip_address = db.Column(db.String(45))
    user_agent = db.Column(db.String(500))
    
    # Timestamps
    started_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_position = db.Column(db.Integer, default=0)  # Last playback position in seconds
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    video = db.relationship('VideoRecording', backref=db.backref('views', lazy='dynamic'))
    user = db.relationship('User', backref=db.backref('video_views', lazy='dynamic'))
    
    # Indexes
    __table_args__ = (
        db.Index('idx_video_user', 'video_id', 'user_id'),
        {'extend_existing': True},
    )
    
    def __repr__(self):
        return f'<VideoView video_id={self.video_id} user_id={self.user_id}>'
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'video_id': self.video_id,
            'user_id': self.user_id,
            'duration_watched': self.duration_watched,
            'completion_percentage': self.completion_percentage,
            'last_position': self.last_position,
            'started_at': self.started_at.isoformat() if self.started_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }
