"""
Calendar Connection Model - Calendar Integration
CoachConnect v6.0.0

Database model for calendar connections (Google, Outlook)
"""

from app import db
from datetime import datetime
import json


class CalendarConnection(db.Model):
    """Calendar Provider Connections"""
    
    __tablename__ = 'calendar_connections'
    
    id = db.Column(db.Integer, primary_key=True)
    tenant_id = db.Column(db.Integer, db.ForeignKey("tenants.id"), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Provider details
    provider = db.Column(db.String(20), nullable=False)  # 'google', 'outlook'
    provider_account_id = db.Column(db.String(255))  # Email or account ID
    provider_account_name = db.Column(db.String(255))
    
    # OAuth tokens (encrypted in production)
    access_token = db.Column(db.Text)
    refresh_token = db.Column(db.Text)
    token_expires_at = db.Column(db.DateTime)
    
    # Calendar details
    calendar_id = db.Column(db.String(255))  # Primary calendar ID
    calendar_name = db.Column(db.String(255))
    
    # Sync settings
    sync_enabled = db.Column(db.Boolean, default=True, nullable=False)
    auto_sync_bookings = db.Column(db.Boolean, default=True)
    sync_direction = db.Column(db.String(20), default='one_way')  # 'one_way', 'two_way'
    
    # Sync status
    last_sync_at = db.Column(db.DateTime)
    last_sync_status = db.Column(db.String(20))  # 'success', 'failed'
    last_sync_error = db.Column(db.Text)
    
    # Status
    is_active = db.Column(db.Boolean, default=True, nullable=False)
    connection_status = db.Column(db.String(20), default='connected')  # 'connected', 'disconnected', 'error'
    
    # Metadata
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref=db.backref('calendar_connections', lazy='dynamic'))
    
    # Indexes
    __table_args__ = (
        db.Index('idx_user_provider', 'user_id', 'provider'),
        db.Index('idx_user_active', 'user_id', 'is_active'),
        {'extend_existing': True},
    )
    
    def __repr__(self):
        return f'<CalendarConnection user_id={self.user_id} provider={self.provider}>'
    
    def is_token_valid(self):
        """Check if access token is still valid"""
        if not self.token_expires_at:
            return False
        return datetime.utcnow() < self.token_expires_at
    
    def to_dict(self, include_tokens=False):
        """Convert to dictionary"""
        data = {
            'id': self.id,
            'user_id': self.user_id,
            'provider': self.provider,
            'provider_account_id': self.provider_account_id,
            'provider_account_name': self.provider_account_name,
            'calendar_id': self.calendar_id,
            'calendar_name': self.calendar_name,
            'sync_enabled': self.sync_enabled,
            'auto_sync_bookings': self.auto_sync_bookings,
            'sync_direction': self.sync_direction,
            'last_sync_at': self.last_sync_at.isoformat() if self.last_sync_at else None,
            'last_sync_status': self.last_sync_status,
            'is_active': self.is_active,
            'connection_status': self.connection_status,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'token_valid': self.is_token_valid()
        }
        
        if include_tokens:
            data['access_token'] = self.access_token
            data['refresh_token'] = self.refresh_token
            data['token_expires_at'] = self.token_expires_at.isoformat() if self.token_expires_at else None
        
        return data


class CalendarEvent(db.Model):
    """Calendar Event Sync Tracking"""
    
    __tablename__ = 'calendar_events'
    
    id = db.Column(db.Integer, primary_key=True)
    calendar_connection_id = db.Column(db.Integer, db.ForeignKey('calendar_connections.id'), nullable=False)
    booking_id = db.Column(db.Integer, nullable=False)  # CoachConnect booking ID
    
    # Provider event details
    provider_event_id = db.Column(db.String(255), nullable=False)  # ID from Google/Outlook
    provider_event_url = db.Column(db.String(500))
    
    # Event details
    title = db.Column(db.String(255))
    description = db.Column(db.Text)
    start_time = db.Column(db.DateTime, nullable=False)
    end_time = db.Column(db.DateTime, nullable=False)
    location = db.Column(db.String(255))
    
    # Sync status
    sync_status = db.Column(db.String(20), default='synced')  # 'synced', 'pending', 'error'
    last_synced_at = db.Column(db.DateTime)
    sync_error = db.Column(db.Text)
    
    # Metadata
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    calendar_connection = db.relationship('CalendarConnection', backref=db.backref('events', lazy='dynamic'))
    
    # Indexes
    __table_args__ = (
        db.Index('idx_connection_booking', 'calendar_connection_id', 'booking_id'),
        db.Index('idx_provider_event', 'provider_event_id'),
        {'extend_existing': True},
    )
    
    def __repr__(self):
        return f'<CalendarEvent booking_id={self.booking_id} provider_event_id={self.provider_event_id}>'
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'calendar_connection_id': self.calendar_connection_id,
            'booking_id': self.booking_id,
            'provider_event_id': self.provider_event_id,
            'provider_event_url': self.provider_event_url,
            'title': self.title,
            'description': self.description,
            'start_time': self.start_time.isoformat() if self.start_time else None,
            'end_time': self.end_time.isoformat() if self.end_time else None,
            'location': self.location,
            'sync_status': self.sync_status,
            'last_synced_at': self.last_synced_at.isoformat() if self.last_synced_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
