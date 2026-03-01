"""
Success Stories & Achievement Models - v6.9.0
Portfolio builder, testimonials, certificates, and achievement badges
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class SuccessStory(db.Model):
    """Client success stories and transformations"""
    __tablename__ = 'success_stories'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Story Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    story_text = db.Column(db.Text)
    
    # Transformation Data
    duration_days = db.Column(db.Integer)
    start_date = db.Column(db.Date)
    end_date = db.Column(db.Date)
    
    # Metrics
    metrics_before = db.Column(JSON, default={})
    metrics_after = db.Column(JSON, default={})
    # Example: {"weight": 80, "body_fat": 25, "strength": 60}
    
    # Media
    before_photos = db.Column(JSON, default=[])  # URLs
    after_photos = db.Column(JSON, default=[])
    video_url = db.Column(db.String(500))
    
    # Testimonial
    testimonial_text = db.Column(db.Text)
    client_name_display = db.Column(db.String(255))  # How to display name
    show_full_name = db.Column(db.Boolean, default=False)
    
    # Visibility
    is_published = db.Column(db.Boolean, default=False)
    is_featured = db.Column(db.Boolean, default=False)
    published_at = db.Column(db.DateTime)
    
    # Sharing
    share_to_profile = db.Column(db.Boolean, default=False)
    share_to_marketplace = db.Column(db.Boolean, default=False)
    
    # Analytics
    view_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    client = db.relationship('User', foreign_keys=[client_id], backref='success_stories')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coached_success_stories')
    
    def to_dict(self):
        return {
            'id': self.id,
            'client_id': self.client_id,
            'coach_id': self.coach_id,
            'title': self.title,
            'description': self.description,
            'story_text': self.story_text,
            'transformation': {
                'duration_days': self.duration_days,
                'start_date': self.start_date.isoformat() if self.start_date else None,
                'end_date': self.end_date.isoformat() if self.end_date else None,
                'metrics_before': self.metrics_before,
                'metrics_after': self.metrics_after
            },
            'media': {
                'before_photos': self.before_photos,
                'after_photos': self.after_photos,
                'video_url': self.video_url
            },
            'testimonial': {
                'text': self.testimonial_text,
                'client_name': self.client_name_display,
                'show_full_name': self.show_full_name
            },
            'visibility': {
                'is_published': self.is_published,
                'is_featured': self.is_featured,
                'published_at': self.published_at.isoformat() if self.published_at else None,
                'share_to_profile': self.share_to_profile,
                'share_to_marketplace': self.share_to_marketplace
            },
            'view_count': self.view_count,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class Certificate(db.Model):
    """Achievement certificates for clients"""
    __tablename__ = 'certificates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Certificate Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    certificate_type = db.Column(db.String(100))  # completion, achievement, mastery
    
    # Program Info
    program_name = db.Column(db.String(255))
    program_duration = db.Column(db.String(100))  # "8 weeks", "3 months"
    completion_date = db.Column(db.Date)
    
    # Design
    template_id = db.Column(db.String(50), default='default')
    color_scheme = db.Column(db.String(50), default='blue')
    logo_url = db.Column(db.String(500))
    
    # Signature
    coach_signature = db.Column(db.String(500))  # Image URL
    coach_title = db.Column(db.String(255))
    
    # Verification
    certificate_number = db.Column(db.String(100), unique=True)
    verification_url = db.Column(db.String(500))
    
    # File
    pdf_url = db.Column(db.String(500))
    image_url = db.Column(db.String(500))
    
    # Status
    is_issued = db.Column(db.Boolean, default=False)
    issued_at = db.Column(db.DateTime)
    
    # Sharing
    is_public = db.Column(db.Boolean, default=False)
    shared_on_linkedin = db.Column(db.Boolean, default=False)
    
    # Analytics
    view_count = db.Column(db.Integer, default=0)
    download_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    client = db.relationship('User', foreign_keys=[client_id], backref='certificates')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='issued_certificates')
    
    def to_dict(self):
        return {
            'id': self.id,
            'client_id': self.client_id,
            'coach_id': self.coach_id,
            'title': self.title,
            'description': self.description,
            'certificate_type': self.certificate_type,
            'program': {
                'name': self.program_name,
                'duration': self.program_duration,
                'completion_date': self.completion_date.isoformat() if self.completion_date else None
            },
            'design': {
                'template_id': self.template_id,
                'color_scheme': self.color_scheme,
                'logo_url': self.logo_url
            },
            'signature': {
                'image': self.coach_signature,
                'title': self.coach_title
            },
            'verification': {
                'certificate_number': self.certificate_number,
                'verification_url': self.verification_url
            },
            'files': {
                'pdf_url': self.pdf_url,
                'image_url': self.image_url
            },
            'status': {
                'is_issued': self.is_issued,
                'issued_at': self.issued_at.isoformat() if self.issued_at else None
            },
            'sharing': {
                'is_public': self.is_public,
                'shared_on_linkedin': self.shared_on_linkedin
            },
            'analytics': {
                'view_count': self.view_count,
                'download_count': self.download_count
            },
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class AchievementBadge(db.Model):
    """Achievement badges and rewards"""
    __tablename__ = 'achievement_badges'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Badge Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    category = db.Column(db.String(100))  # milestone, streak, completion, special
    
    # Visual
    icon = db.Column(db.String(50))  # emoji or icon name
    image_url = db.Column(db.String(500))
    color = db.Column(db.String(7), default='#FFD700')
    
    # Unlock Criteria
    criteria_type = db.Column(db.String(50))  # streak, goal_completion, sessions, etc.
    criteria_value = db.Column(db.Integer)
    # Example: streak_days=30, goals_completed=5, sessions_attended=50
    
    # Rarity
    rarity = db.Column(db.String(50), default='common')  # common, rare, epic, legendary
    points_value = db.Column(db.Integer, default=10)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_secret = db.Column(db.Boolean, default=False)  # Hidden until unlocked
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self, include_secret=False):
        if self.is_secret and not include_secret:
            return {
                'id': self.id,
                'name': '???',
                'description': 'Secret badge - unlock to reveal',
                'icon': '🔒',
                'is_secret': True
            }
        
        return {
            'id': self.id,
            'name': self.name,
            'description': self.description,
            'category': self.category,
            'visual': {
                'icon': self.icon,
                'image_url': self.image_url,
                'color': self.color
            },
            'criteria': {
                'type': self.criteria_type,
                'value': self.criteria_value
            },
            'rarity': self.rarity,
            'points_value': self.points_value,
            'is_active': self.is_active,
            'is_secret': self.is_secret,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class ClientBadge(db.Model):
    """Badges earned by clients"""
    __tablename__ = 'client_badges'
    
    id = db.Column(db.Integer, primary_key=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    badge_id = db.Column(db.Integer, db.ForeignKey('achievement_badges.id'), nullable=False)
    
    # Unlock Info
    unlocked_value = db.Column(db.Integer)  # Value when unlocked
    unlock_context = db.Column(db.String(255))  # What triggered it
    
    # Display
    is_displayed = db.Column(db.Boolean, default=True)
    display_order = db.Column(db.Integer, default=0)
    
    # Celebration
    celebration_shown = db.Column(db.Boolean, default=False)
    
    # Timestamps
    earned_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    client = db.relationship('User', backref='earned_badges')
    badge = db.relationship('AchievementBadge', backref='awarded_to')
    
    # Unique constraint: each badge earned once per client
    __table_args__ = (
        db.UniqueConstraint('client_id', 'badge_id', name='uq_client_badge'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'client_id': self.client_id,
            'badge': self.badge.to_dict(include_secret=True) if self.badge else None,
            'unlock_info': {
                'value': self.unlocked_value,
                'context': self.unlock_context
            },
            'display': {
                'is_displayed': self.is_displayed,
                'order': self.display_order
            },
            'celebration_shown': self.celebration_shown,
            'earned_at': self.earned_at.isoformat() if self.earned_at else None
        }
