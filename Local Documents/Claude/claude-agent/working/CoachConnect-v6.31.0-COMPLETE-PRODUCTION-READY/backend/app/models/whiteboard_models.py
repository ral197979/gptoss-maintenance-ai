"""
Interactive Whiteboard Models - v6.8.0
Real-time collaborative whiteboard for coaching sessions
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON, ARRAY

class Whiteboard(db.Model):
    """Whiteboard sessions for real-time collaboration"""
    __tablename__ = 'whiteboards'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Board Metadata
    title = db.Column(db.String(255), default='Untitled Board')
    description = db.Column(db.Text)
    template_type = db.Column(db.String(50), default='blank')  # blank, lined, grid, chart
    
    # Board Data (stored as JSON)
    canvas_data = db.Column(JSON, default={})  # Drawing objects, shapes, text
    canvas_width = db.Column(db.Integer, default=1920)
    canvas_height = db.Column(db.Integer, default=1080)
    background_color = db.Column(db.String(7), default='#FFFFFF')
    
    # Collaboration
    active_users = db.Column(ARRAY(db.Integer), default=[])  # Currently viewing/editing
    total_strokes = db.Column(db.Integer, default=0)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_locked = db.Column(db.Boolean, default=False)  # Prevent editing
    is_template = db.Column(db.Boolean, default=False)
    
    # Export & Sharing
    thumbnail_url = db.Column(db.String(500))
    share_token = db.Column(db.String(100), unique=True)
    view_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    last_edited_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='whiteboards_as_coach')
    client = db.relationship('User', foreign_keys=[client_id], backref='whiteboards_as_client')
    booking = db.relationship('Booking', backref='whiteboards')
    
    def to_dict(self, include_canvas=True):
        return {
            'id': self.id,
            'booking_id': self.booking_id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'title': self.title,
            'description': self.description,
            'template_type': self.template_type,
            'canvas': {
                'data': self.canvas_data if include_canvas else None,
                'width': self.canvas_width,
                'height': self.canvas_height,
                'background_color': self.background_color
            },
            'collaboration': {
                'active_users': self.active_users or [],
                'total_strokes': self.total_strokes
            },
            'status': {
                'is_active': self.is_active,
                'is_locked': self.is_locked,
                'is_template': self.is_template
            },
            'thumbnail_url': self.thumbnail_url,
            'share_token': self.share_token,
            'view_count': self.view_count,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
            'last_edited_at': self.last_edited_at.isoformat() if self.last_edited_at else None
        }


class WhiteboardStroke(db.Model):
    """Individual drawing strokes for versioning and replay"""
    __tablename__ = 'whiteboard_strokes'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    whiteboard_id = db.Column(db.Integer, db.ForeignKey('whiteboards.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Stroke Data
    stroke_type = db.Column(db.String(50))  # pen, line, rectangle, circle, text, image
    stroke_data = db.Column(JSON)  # Points, color, width, etc.
    
    # Positioning
    x = db.Column(db.Float)
    y = db.Column(db.Float)
    width = db.Column(db.Float)
    height = db.Column(db.Float)
    
    # Styling
    color = db.Column(db.String(7), default='#000000')
    line_width = db.Column(db.Integer, default=2)
    opacity = db.Column(db.Float, default=1.0)
    
    # Actions
    action = db.Column(db.String(20), default='add')  # add, update, delete
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    sequence_number = db.Column(db.Integer)  # For ordering strokes
    
    # Relationships
    whiteboard = db.relationship('Whiteboard', backref='strokes')
    user = db.relationship('User', backref='whiteboard_strokes')
    
    def to_dict(self):
        return {
            'id': self.id,
            'whiteboard_id': self.whiteboard_id,
            'user_id': self.user_id,
            'stroke_type': self.stroke_type,
            'stroke_data': self.stroke_data,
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
            'action': self.action,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'sequence_number': self.sequence_number
        }


class WhiteboardTemplate(db.Model):
    """Reusable whiteboard templates"""
    __tablename__ = 'whiteboard_templates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    creator_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Template Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    category = db.Column(db.String(50))  # fitness, business, music, etc.
    
    # Template Data
    template_data = db.Column(JSON)  # Pre-populated canvas objects
    canvas_width = db.Column(db.Integer, default=1920)
    canvas_height = db.Column(db.Integer, default=1080)
    background_color = db.Column(db.String(7), default='#FFFFFF')
    
    # Visibility
    is_public = db.Column(db.Boolean, default=False)
    is_featured = db.Column(db.Boolean, default=False)
    
    # Usage Stats
    use_count = db.Column(db.Integer, default=0)
    
    # Thumbnail
    thumbnail_url = db.Column(db.String(500))
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    creator = db.relationship('User', backref='whiteboard_templates')
    
    def to_dict(self):
        return {
            'id': self.id,
            'creator_id': self.creator_id,
            'name': self.name,
            'description': self.description,
            'category': self.category,
            'template_data': self.template_data,
            'canvas': {
                'width': self.canvas_width,
                'height': self.canvas_height,
                'background_color': self.background_color
            },
            'is_public': self.is_public,
            'is_featured': self.is_featured,
            'use_count': self.use_count,
            'thumbnail_url': self.thumbnail_url,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
