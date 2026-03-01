"""
Community Engagement Models - v6.12.0
Leaderboards, events, shared resources, and member interactions
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class Leaderboard(db.Model):
    """Community and program leaderboards"""
    __tablename__ = 'leaderboards'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Scope
    scope_type = db.Column(db.String(50), nullable=False)  # community, program, challenge
    scope_id = db.Column(db.Integer, nullable=False)
    
    # Leaderboard Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    leaderboard_type = db.Column(db.String(50))  # points, streak, completion, custom
    
    # Timeframe
    timeframe = db.Column(db.String(50))  # all_time, monthly, weekly, daily
    reset_frequency = db.Column(db.String(50))  # never, monthly, weekly, daily
    last_reset_at = db.Column(db.DateTime)
    
    # Display
    display_count = db.Column(db.Integer, default=10)  # Top N to display
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'scope': {
                'type': self.scope_type,
                'id': self.scope_id
            },
            'name': self.name,
            'description': self.description,
            'type': self.leaderboard_type,
            'timeframe': self.timeframe,
            'reset_frequency': self.reset_frequency,
            'last_reset': self.last_reset_at.isoformat() if self.last_reset_at else None,
            'display_count': self.display_count,
            'is_active': self.is_active,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class LeaderboardEntry(db.Model):
    """Individual entries on leaderboards"""
    __tablename__ = 'leaderboard_entries'
    
    id = db.Column(db.Integer, primary_key=True)
    leaderboard_id = db.Column(db.Integer, db.ForeignKey('leaderboards.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Ranking
    rank = db.Column(db.Integer, index=True)
    previous_rank = db.Column(db.Integer)
    
    # Score
    score = db.Column(db.Float, nullable=False)
    score_details = db.Column(JSON, default={})  # Breakdown of how score was calculated
    
    # Metadata
    streak_days = db.Column(db.Integer)
    milestones_completed = db.Column(db.Integer)
    
    # Timestamps
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    leaderboard = db.relationship('Leaderboard', backref='entries')
    user = db.relationship('User', backref='leaderboard_entries')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('leaderboard_id', 'user_id', name='uq_leaderboard_user'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'leaderboard_id': self.leaderboard_id,
            'user_id': self.user_id,
            'rank': self.rank,
            'previous_rank': self.previous_rank,
            'rank_change': (self.previous_rank - self.rank) if self.previous_rank and self.rank else 0,
            'score': self.score,
            'score_details': self.score_details,
            'streak_days': self.streak_days,
            'milestones_completed': self.milestones_completed,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }


class CommunityEvent(db.Model):
    """Community events"""
    __tablename__ = 'community_events'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    community_id = db.Column(db.Integer, db.ForeignKey('communities.id'), nullable=False)
    organizer_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Event Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    event_type = db.Column(db.String(50))  # meetup, webinar, challenge, social
    
    # Schedule
    start_time = db.Column(db.DateTime, nullable=False, index=True)
    end_time = db.Column(db.DateTime, nullable=False)
    timezone = db.Column(db.String(50), default='UTC')
    
    # Location
    location_type = db.Column(db.String(50))  # virtual, physical, hybrid
    location_details = db.Column(JSON, default={})  # Address or meeting URL
    
    # Capacity
    max_attendees = db.Column(db.Integer)
    current_attendees = db.Column(db.Integer, default=0)
    
    # RSVP
    rsvp_required = db.Column(db.Boolean, default=True)
    rsvp_deadline = db.Column(db.DateTime)
    
    # Visibility
    is_public = db.Column(db.Boolean, default=True)
    
    # Reminders
    reminder_sent = db.Column(db.Boolean, default=False)
    reminder_time_before_minutes = db.Column(db.Integer, default=60)
    
    # Status
    status = db.Column(db.String(50), default='scheduled')  # scheduled, in_progress, completed, cancelled
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    community = db.relationship('Community', backref='events')
    organizer = db.relationship('User', backref='organized_events')
    
    def to_dict(self):
        return {
            'id': self.id,
            'community_id': self.community_id,
            'organizer_id': self.organizer_id,
            'title': self.title,
            'description': self.description,
            'event_type': self.event_type,
            'schedule': {
                'start': self.start_time.isoformat() if self.start_time else None,
                'end': self.end_time.isoformat() if self.end_time else None,
                'timezone': self.timezone
            },
            'location': {
                'type': self.location_type,
                'details': self.location_details
            },
            'capacity': {
                'max': self.max_attendees,
                'current': self.current_attendees
            },
            'rsvp': {
                'required': self.rsvp_required,
                'deadline': self.rsvp_deadline.isoformat() if self.rsvp_deadline else None
            },
            'is_public': self.is_public,
            'status': self.status,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class EventRSVP(db.Model):
    """Event RSVP responses"""
    __tablename__ = 'event_rsvps'
    
    id = db.Column(db.Integer, primary_key=True)
    event_id = db.Column(db.Integer, db.ForeignKey('community_events.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Response
    response = db.Column(db.String(50), default='yes')  # yes, no, maybe
    
    # Attendance
    attended = db.Column(db.Boolean, default=False)
    check_in_time = db.Column(db.DateTime)
    
    # Notes
    notes = db.Column(db.Text)
    
    # Timestamps
    responded_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    event = db.relationship('CommunityEvent', backref='rsvps')
    user = db.relationship('User', backref='event_rsvps')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('event_id', 'user_id', name='uq_event_user_rsvp'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'event_id': self.event_id,
            'user_id': self.user_id,
            'response': self.response,
            'attended': self.attended,
            'check_in_time': self.check_in_time.isoformat() if self.check_in_time else None,
            'notes': self.notes,
            'responded_at': self.responded_at.isoformat() if self.responded_at else None
        }


class SharedResource(db.Model):
    """Shared resources in community"""
    __tablename__ = 'shared_resources'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    community_id = db.Column(db.Integer, db.ForeignKey('communities.id'), nullable=False)
    uploaded_by = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Resource Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    resource_type = db.Column(db.String(50))  # document, template, video, audio, link
    
    # File
    file_url = db.Column(db.String(500), nullable=False)
    file_size_bytes = db.Column(db.Integer)
    file_type = db.Column(db.String(100))
    
    # Categorization
    category = db.Column(db.String(100))
    tags = db.Column(JSON, default=[])
    
    # Access
    access_level = db.Column(db.String(50), default='members')  # public, members, premium
    
    # Engagement
    download_count = db.Column(db.Integer, default=0)
    view_count = db.Column(db.Integer, default=0)
    
    # Versioning
    version = db.Column(db.String(50), default='1.0')
    previous_version_id = db.Column(db.Integer, db.ForeignKey('shared_resources.id'))
    
    # Moderation
    is_approved = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    community = db.relationship('Community', backref='shared_resources')
    uploader = db.relationship('User', backref='uploaded_resources')
    previous_version = db.relationship('SharedResource', remote_side=[id], backref='newer_versions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'community_id': self.community_id,
            'uploaded_by': self.uploaded_by,
            'title': self.title,
            'description': self.description,
            'resource_type': self.resource_type,
            'file': {
                'url': self.file_url,
                'size_bytes': self.file_size_bytes,
                'type': self.file_type
            },
            'category': self.category,
            'tags': self.tags,
            'access_level': self.access_level,
            'engagement': {
                'downloads': self.download_count,
                'views': self.view_count
            },
            'version': self.version,
            'previous_version_id': self.previous_version_id,
            'is_approved': self.is_approved,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }


class MemberConnection(db.Model):
    """Connections between community members"""
    __tablename__ = 'member_connections'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    connected_user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Connection Type
    connection_type = db.Column(db.String(50), default='follow')  # follow, friend, accountability_partner
    
    # Status
    status = db.Column(db.String(50), default='active')  # pending, active, blocked
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', foreign_keys=[user_id], backref='connections')
    connected_user = db.relationship('User', foreign_keys=[connected_user_id], backref='connected_by')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('user_id', 'connected_user_id', name='uq_user_connection'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'connected_user_id': self.connected_user_id,
            'connection_type': self.connection_type,
            'status': self.status,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
