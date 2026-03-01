"""
Video Calls, File Sharing & Analytics Models - v6.23.0
Built-in video conferencing, file management, and communication analytics
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class VideoCall(db.Model):
    """Built-in video calls (Zoom alternative)"""
    __tablename__ = 'video_calls'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Participants
    host_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    participant_ids = db.Column(db.JSON, default=[])  # Array of user IDs
    
    # Call Info
    call_type = db.Column(db.String(50), default='one_on_one')
    # one_on_one, group, webinar
    
    title = db.Column(db.String(500))
    
    # Schedule
    scheduled_for = db.Column(db.DateTime)
    started_at = db.Column(db.DateTime)
    ended_at = db.Column(db.DateTime)
    duration_seconds = db.Column(db.Integer)
    
    # Access
    call_url = db.Column(db.String(500), unique=True)
    call_code = db.Column(db.String(50))  # Short code for joining
    
    # Password Protection
    requires_password = db.Column(db.Boolean, default=False)
    password = db.Column(db.String(100))
    
    # Waiting Room
    has_waiting_room = db.Column(db.Boolean, default=False)
    
    # Features
    enable_screen_sharing = db.Column(db.Boolean, default=True)
    enable_recording = db.Column(db.Boolean, default=False)
    enable_chat = db.Column(db.Boolean, default=True)
    enable_reactions = db.Column(db.Boolean, default=True)
    
    # Recording
    is_recorded = db.Column(db.Boolean, default=False)
    recording_url = db.Column(db.String(500))
    recording_duration_seconds = db.Column(db.Integer)
    recording_size_bytes = db.Column(db.BigInteger)
    
    # Transcript
    has_transcript = db.Column(db.Boolean, default=False)
    transcript_url = db.Column(db.String(500))
    transcript_text = db.Column(db.Text)  # Full transcript
    
    # Status
    status = db.Column(db.String(50), default='scheduled')
    # scheduled, waiting, in_progress, ended, cancelled, no_show
    
    # Quality
    video_quality = db.Column(db.String(50), default='auto')
    # auto, 720p, 1080p, 4k
    
    # Connection Stats
    total_participants = db.Column(db.Integer, default=0)
    peak_participants = db.Column(db.Integer, default=0)
    
    # Screen Sharing
    screen_share_count = db.Column(db.Integer, default=0)
    
    # Related To
    appointment_id = db.Column(db.Integer, db.ForeignKey('appointments.id'))
    conversation_id = db.Column(db.Integer, db.ForeignKey('conversations.id'))
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    host = db.relationship('User', backref='hosted_calls')
    appointment = db.relationship('Appointment', backref='video_calls')
    conversation = db.relationship('Conversation', backref='video_calls')
    
    def to_dict(self):
        return {
            'id': self.id,
            'host_id': self.host_id,
            'participant_ids': self.participant_ids,
            'type': self.call_type,
            'title': self.title,
            'schedule': {
                'scheduled_for': self.scheduled_for.isoformat() if self.scheduled_for else None,
                'started_at': self.started_at.isoformat() if self.started_at else None,
                'ended_at': self.ended_at.isoformat() if self.ended_at else None,
                'duration': self.duration_seconds
            },
            'access': {
                'url': self.call_url,
                'code': self.call_code,
                'requires_password': self.requires_password,
                'has_waiting_room': self.has_waiting_room
            },
            'features': {
                'screen_sharing': self.enable_screen_sharing,
                'recording': self.enable_recording,
                'chat': self.enable_chat,
                'reactions': self.enable_reactions
            },
            'recording': {
                'is_recorded': self.is_recorded,
                'url': self.recording_url,
                'duration': self.recording_duration_seconds,
                'size': self.recording_size_bytes
            },
            'transcript': {
                'has': self.has_transcript,
                'url': self.transcript_url
            },
            'status': self.status,
            'quality': self.video_quality,
            'stats': {
                'total_participants': self.total_participants,
                'peak_participants': self.peak_participants,
                'screen_shares': self.screen_share_count
            },
            'related': {
                'appointment_id': self.appointment_id,
                'conversation_id': self.conversation_id
            }
        }


class CallParticipant(db.Model):
    """Individual participant activity in video calls"""
    __tablename__ = 'call_participants'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    call_id = db.Column(db.Integer, db.ForeignKey('video_calls.id'), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Join/Leave
    joined_at = db.Column(db.DateTime)
    left_at = db.Column(db.DateTime)
    duration_seconds = db.Column(db.Integer)
    
    # Status During Call
    is_host = db.Column(db.Boolean, default=False)
    is_moderator = db.Column(db.Boolean, default=False)
    
    # Audio/Video
    joined_with_audio = db.Column(db.Boolean, default=True)
    joined_with_video = db.Column(db.Boolean, default=True)
    
    # Time Muted
    total_muted_seconds = db.Column(db.Integer, default=0)
    total_video_off_seconds = db.Column(db.Integer, default=0)
    
    # Screen Sharing
    shared_screen = db.Column(db.Boolean, default=False)
    screen_share_duration_seconds = db.Column(db.Integer, default=0)
    
    # Chat Activity
    chat_messages_sent = db.Column(db.Integer, default=0)
    
    # Reactions
    reactions_sent = db.Column(db.JSON, default={})
    # {"👍": 5, "👏": 3, "❤️": 2}
    
    # Connection Quality
    average_connection_quality = db.Column(db.String(50))
    # excellent, good, fair, poor
    
    connection_issues_count = db.Column(db.Integer, default=0)
    
    # Device
    device_type = db.Column(db.String(50))
    # mobile, desktop, tablet
    
    browser = db.Column(db.String(100))
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    call = db.relationship('VideoCall', backref='participants')
    user = db.relationship('User', backref='call_participations')
    
    def to_dict(self):
        return {
            'id': self.id,
            'call_id': self.call_id,
            'user_id': self.user_id,
            'timing': {
                'joined': self.joined_at.isoformat() if self.joined_at else None,
                'left': self.left_at.isoformat() if self.left_at else None,
                'duration': self.duration_seconds
            },
            'role': {
                'is_host': self.is_host,
                'is_moderator': self.is_moderator
            },
            'av': {
                'joined_audio': self.joined_with_audio,
                'joined_video': self.joined_with_video,
                'muted_duration': self.total_muted_seconds,
                'video_off_duration': self.total_video_off_seconds
            },
            'screen_share': {
                'shared': self.shared_screen,
                'duration': self.screen_share_duration_seconds
            },
            'engagement': {
                'chat_messages': self.chat_messages_sent,
                'reactions': self.reactions_sent
            },
            'connection': {
                'quality': self.average_connection_quality,
                'issues': self.connection_issues_count
            },
            'device': {
                'type': self.device_type,
                'browser': self.browser
            }
        }


class SharedFile(db.Model):
    """Files shared between coach and client"""
    __tablename__ = 'shared_files'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Shared By
    shared_by_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Shared With
    shared_with_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # File Info
    file_name = db.Column(db.String(500), nullable=False)
    file_url = db.Column(db.String(500), nullable=False)
    file_size_bytes = db.Column(db.BigInteger)
    file_type = db.Column(db.String(100))  # MIME type
    
    # Category
    category = db.Column(db.String(100))
    # workout_plan, meal_plan, assessment, contract, invoice, 
    # progress_photo, sheet_music, lesson_material, other
    
    # Folder
    folder_id = db.Column(db.Integer, db.ForeignKey('file_folders.id'))
    
    # Description
    description = db.Column(db.Text)
    
    # Thumbnail
    thumbnail_url = db.Column(db.String(500))
    
    # Preview
    has_preview = db.Column(db.Boolean, default=False)
    preview_url = db.Column(db.String(500))
    
    # Permissions
    can_download = db.Column(db.Boolean, default=True)
    can_share = db.Column(db.Boolean, default=False)
    
    # Password Protection
    requires_password = db.Column(db.Boolean, default=False)
    password = db.Column(db.String(100))
    
    # Expiry
    expires_at = db.Column(db.DateTime)  # null = never
    
    # Version
    version = db.Column(db.Integer, default=1)
    is_latest_version = db.Column(db.Boolean, default=True)
    parent_file_id = db.Column(db.Integer, db.ForeignKey('shared_files.id'))
    
    # Access Tracking
    view_count = db.Column(db.Integer, default=0)
    download_count = db.Column(db.Integer, default=0)
    last_viewed_at = db.Column(db.DateTime)
    last_downloaded_at = db.Column(db.DateTime)
    
    # Status
    is_deleted = db.Column(db.Boolean, default=False)
    deleted_at = db.Column(db.DateTime)
    
    # Related To
    conversation_id = db.Column(db.Integer, db.ForeignKey('conversations.id'))
    message_id = db.Column(db.Integer, db.ForeignKey('messages.id'))
    
    # Timestamps
    shared_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    shared_by = db.relationship('User', foreign_keys=[shared_by_id], backref='files_shared')
    shared_with = db.relationship('User', foreign_keys=[shared_with_id], backref='files_received')
    folder = db.relationship('FileFolder', backref='files')
    parent_file = db.relationship('SharedFile', remote_side=[id], backref='versions')
    conversation = db.relationship('Conversation', backref='shared_files')
    message = db.relationship('Message', backref='shared_files')
    
    def to_dict(self):
        return {
            'id': self.id,
            'shared_by_id': self.shared_by_id,
            'shared_with_id': self.shared_with_id,
            'file': {
                'name': self.file_name,
                'url': self.file_url,
                'size': self.file_size_bytes,
                'type': self.file_type,
                'category': self.category
            },
            'folder_id': self.folder_id,
            'description': self.description,
            'thumbnail_url': self.thumbnail_url,
            'preview': {
                'has': self.has_preview,
                'url': self.preview_url
            },
            'permissions': {
                'download': self.can_download,
                'share': self.can_share,
                'requires_password': self.requires_password
            },
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'version': {
                'number': self.version,
                'is_latest': self.is_latest_version,
                'parent_id': self.parent_file_id
            },
            'tracking': {
                'views': self.view_count,
                'downloads': self.download_count,
                'last_viewed': self.last_viewed_at.isoformat() if self.last_viewed_at else None,
                'last_downloaded': self.last_downloaded_at.isoformat() if self.last_downloaded_at else None
            },
            'is_deleted': self.is_deleted,
            'shared_at': self.shared_at.isoformat() if self.shared_at else None
        }


class FileFolder(db.Model):
    """Organize shared files into folders"""
    __tablename__ = 'file_folders'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Folder Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Color
    color = db.Column(db.String(7))  # Hex color
    
    # Hierarchy
    parent_folder_id = db.Column(db.Integer, db.ForeignKey('file_folders.id'))
    
    # Stats
    file_count = db.Column(db.Integer, default=0)
    total_size_bytes = db.Column(db.BigInteger, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='file_folders')
    parent_folder = db.relationship('FileFolder', remote_side=[id], backref='subfolders')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'name': self.name,
            'description': self.description,
            'color': self.color,
            'parent_folder_id': self.parent_folder_id,
            'stats': {
                'file_count': self.file_count,
                'total_size': self.total_size_bytes
            }
        }


class CommunicationAnalytics(db.Model):
    """Daily analytics for communication metrics"""
    __tablename__ = 'communication_analytics'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Date
    analytics_date = db.Column(db.Date, nullable=False, index=True)
    
    # Messages
    messages_sent = db.Column(db.Integer, default=0)
    messages_received = db.Column(db.Integer, default=0)
    
    # Response Time
    average_response_time_minutes = db.Column(db.Integer)
    fastest_response_time_minutes = db.Column(db.Integer)
    slowest_response_time_minutes = db.Column(db.Integer)
    
    # Video Calls
    video_calls_hosted = db.Column(db.Integer, default=0)
    video_calls_attended = db.Column(db.Integer, default=0)
    total_call_time_minutes = db.Column(db.Integer, default=0)
    
    # Files
    files_shared = db.Column(db.Integer, default=0)
    files_received = db.Column(db.Integer, default=0)
    total_storage_used_bytes = db.Column(db.BigInteger, default=0)
    
    # Conversations
    active_conversations = db.Column(db.Integer, default=0)
    new_conversations_started = db.Column(db.Integer, default=0)
    
    # Engagement
    unread_messages = db.Column(db.Integer, default=0)
    missed_calls = db.Column(db.Integer, default=0)
    
    # Peak Times
    peak_messaging_hour = db.Column(db.Integer)  # 0-23
    peak_call_hour = db.Column(db.Integer)  # 0-23
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='communication_analytics')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('user_id', 'analytics_date', name='uq_user_date_comm'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'date': self.analytics_date.isoformat() if self.analytics_date else None,
            'messages': {
                'sent': self.messages_sent,
                'received': self.messages_received
            },
            'response_time': {
                'average': self.average_response_time_minutes,
                'fastest': self.fastest_response_time_minutes,
                'slowest': self.slowest_response_time_minutes
            },
            'calls': {
                'hosted': self.video_calls_hosted,
                'attended': self.video_calls_attended,
                'total_minutes': self.total_call_time_minutes
            },
            'files': {
                'shared': self.files_shared,
                'received': self.files_received,
                'storage_used': self.total_storage_used_bytes
            },
            'conversations': {
                'active': self.active_conversations,
                'new': self.new_conversations_started
            },
            'engagement': {
                'unread': self.unread_messages,
                'missed_calls': self.missed_calls
            },
            'peak_hours': {
                'messaging': self.peak_messaging_hour,
                'calls': self.peak_call_hour
            }
        }
