"""
Zoom Meeting Model - Zoom Integration
CoachConnect v6.0.0
"""

from app import db
from datetime import datetime


class ZoomMeeting(db.Model):
    """Zoom Meeting Integration"""
    
    __tablename__ = 'zoom_meetings'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    tenant_id = db.Column(db.Integer, db.ForeignKey("tenants.id"), nullable=False, index=True)
    session_id = db.Column(db.Integer, nullable=False, index=True)
    host_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Zoom details
    zoom_meeting_id = db.Column(db.String(50), unique=True)
    meeting_password = db.Column(db.String(50))
    join_url = db.Column(db.String(500))
    start_url = db.Column(db.String(500))
    
    # Meeting info
    topic = db.Column(db.String(255))
    duration = db.Column(db.Integer)  # Minutes
    start_time = db.Column(db.DateTime)
    timezone = db.Column(db.String(50), default='UTC')
    
    # Settings
    enable_recording = db.Column(db.Boolean, default=True)
    auto_recording = db.Column(db.String(20), default='cloud')  # 'local', 'cloud'
    waiting_room = db.Column(db.Boolean, default=True)
    
    # Status
    status = db.Column(db.String(20), default='scheduled')  # 'scheduled', 'started', 'ended'
    
    # Metadata
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    host = db.relationship('User', backref=db.backref('zoom_meetings', lazy='dynamic'))
    
    def to_dict(self):
        return {
            'id': self.id,
            'session_id': self.session_id,
            'zoom_meeting_id': self.zoom_meeting_id,
            'join_url': self.join_url,
            'start_url': self.start_url,
            'topic': self.topic,
            'duration': self.duration,
            'start_time': self.start_time.isoformat() if self.start_time else None,
            'status': self.status,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
