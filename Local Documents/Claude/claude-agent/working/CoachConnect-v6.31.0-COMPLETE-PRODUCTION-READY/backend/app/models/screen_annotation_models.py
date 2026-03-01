"""
Screen Annotation Models - v6.8.0 Phase 2
Real-time annotation overlay for screen sharing sessions
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class ScreenAnnotation(db.Model):
    """Annotations drawn during screen sharing"""
    __tablename__ = 'screen_annotations'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Session Info
    session_id = db.Column(db.String(100))  # Video session ID
    screen_id = db.Column(db.String(100))  # Which screen was annotated
    
    # Annotation Data
    annotation_type = db.Column(db.String(50))  # pen, highlighter, arrow, shape, text, spotlight
    annotation_data = db.Column(JSON)  # Points, color, size, etc.
    
    # Position & Size
    x = db.Column(db.Float)
    y = db.Column(db.Float)
    width = db.Column(db.Float)
    height = db.Column(db.Float)
    
    # Styling
    color = db.Column(db.String(7), default='#FF0000')  # Red default
    line_width = db.Column(db.Integer, default=3)
    opacity = db.Column(db.Float, default=0.8)
    
    # Timing
    timestamp_ms = db.Column(db.Integer)  # Milliseconds into session
    duration_ms = db.Column(db.Integer)  # How long annotation displayed
    
    # Status
    is_temporary = db.Column(db.Boolean, default=True)  # Auto-fade
    is_visible = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    cleared_at = db.Column(db.DateTime)
    
    # Relationships
    booking = db.relationship('Booking', backref='screen_annotations')
    user = db.relationship('User', backref='screen_annotations')
    
    def to_dict(self):
        return {
            'id': self.id,
            'booking_id': self.booking_id,
            'user_id': self.user_id,
            'session_id': self.session_id,
            'screen_id': self.screen_id,
            'annotation_type': self.annotation_type,
            'annotation_data': self.annotation_data,
            'position': {
                'x': self.x,
                'y': self.y,
                'width': self.width,
                'height': self.height
            },
            'style': {
                'color': self.color,
                'line_width': self.line_width,
                'opacity': self.opacity
            },
            'timing': {
                'timestamp_ms': self.timestamp_ms,
                'duration_ms': self.duration_ms
            },
            'is_temporary': self.is_temporary,
            'is_visible': self.is_visible,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class ScreenCapture(db.Model):
    """Screenshots taken during annotated screen shares"""
    __tablename__ = 'screen_captures'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Capture Info
    title = db.Column(db.String(255))
    description = db.Column(db.Text)
    
    # Image Data
    image_path = db.Column(db.String(500))  # S3/cloud path
    thumbnail_path = db.Column(db.String(500))
    width = db.Column(db.Integer)
    height = db.Column(db.Integer)
    file_size = db.Column(db.BigInteger)
    
    # Annotations on Capture
    has_annotations = db.Column(db.Boolean, default=False)
    annotation_count = db.Column(db.Integer, default=0)
    
    # Session Context
    session_timestamp_ms = db.Column(db.Integer)  # When in session
    
    # Sharing
    is_shared = db.Column(db.Boolean, default=False)
    shared_with = db.Column(JSON, default=[])  # User IDs
    
    # Timestamps
    captured_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    booking = db.relationship('Booking', backref='screen_captures')
    user = db.relationship('User', backref='screen_captures')
    
    def to_dict(self):
        return {
            'id': self.id,
            'booking_id': self.booking_id,
            'user_id': self.user_id,
            'title': self.title,
            'description': self.description,
            'image': {
                'path': self.image_path,
                'thumbnail': self.thumbnail_path,
                'width': self.width,
                'height': self.height,
                'file_size': self.file_size,
                'file_size_mb': round(self.file_size / (1024 * 1024), 2) if self.file_size else 0
            },
            'annotations': {
                'has_annotations': self.has_annotations,
                'count': self.annotation_count
            },
            'session_timestamp_ms': self.session_timestamp_ms,
            'is_shared': self.is_shared,
            'shared_with': self.shared_with,
            'captured_at': self.captured_at.isoformat() if self.captured_at else None
        }


class AnnotationPreset(db.Model):
    """Saved annotation tool presets"""
    __tablename__ = 'annotation_presets'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Preset Info
    name = db.Column(db.String(100), nullable=False)
    description = db.Column(db.String(255))
    
    # Tool Settings
    tool_type = db.Column(db.String(50))  # pen, highlighter, arrow, etc.
    color = db.Column(db.String(7))
    line_width = db.Column(db.Integer)
    opacity = db.Column(db.Float)
    
    # Additional Settings
    settings = db.Column(JSON, default={})
    
    # Usage
    is_default = db.Column(db.Boolean, default=False)
    use_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='annotation_presets')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'name': self.name,
            'description': self.description,
            'tool_settings': {
                'tool_type': self.tool_type,
                'color': self.color,
                'line_width': self.line_width,
                'opacity': self.opacity
            },
            'settings': self.settings,
            'is_default': self.is_default,
            'use_count': self.use_count,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
