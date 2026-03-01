"""
Testimonials & Reviews - v6.27.0
Automated testimonial collection, reviews, and video testimonials
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class Testimonial(db.Model):
    """Client testimonials and reviews"""
    __tablename__ = 'testimonials'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Testimonial Content
    title = db.Column(db.String(500))
    testimonial_text = db.Column(db.Text, nullable=False)
    
    # Rating
    rating = db.Column(db.Integer)  # 1-5 stars
    
    # Type
    testimonial_type = db.Column(db.String(50), default='text')
    # text, video, audio, combined
    
    # Video Testimonial
    video_url = db.Column(db.String(500))
    video_thumbnail_url = db.Column(db.String(500))
    video_duration_seconds = db.Column(db.Integer)
    
    # Audio Testimonial
    audio_url = db.Column(db.String(500))
    audio_duration_seconds = db.Column(db.Integer)
    
    # Client Info
    client_name = db.Column(db.String(255))
    client_title = db.Column(db.String(255))  # "CEO at Company"
    client_photo_url = db.Column(db.String(500))
    client_location = db.Column(db.String(255))  # "New York, NY"
    
    # Results/Transformation
    result_headline = db.Column(db.String(500))
    # "Lost 45 lbs in 12 weeks", "Promoted to VP in 6 months"
    
    specific_results = db.Column(db.JSON, default=[])
    # ["Lost 45 lbs", "Reduced body fat 10%", "Ran first 5K"]
    
    # Related Data
    before_after_id = db.Column(db.Integer, db.ForeignKey('before_after.id'))
    goal_id = db.Column(db.Integer, db.ForeignKey('goals.id'))
    
    # Request Info
    requested_at = db.Column(db.DateTime)
    request_trigger = db.Column(db.String(100))
    # milestone_reached, goal_completed, program_finished, manual
    
    # Response
    submitted_at = db.Column(db.DateTime, default=datetime.utcnow)
    response_time_hours = db.Column(db.Integer)
    
    # Permissions
    approved_by_client = db.Column(db.Boolean, default=True)
    allow_name_display = db.Column(db.Boolean, default=True)
    allow_photo_display = db.Column(db.Boolean, default=False)
    allow_video_share = db.Column(db.Boolean, default=False)
    allow_social_media = db.Column(db.Boolean, default=False)
    allow_marketing = db.Column(db.Boolean, default=False)
    
    # Status
    status = db.Column(db.String(50), default='pending')
    # pending, approved, featured, archived, declined
    
    is_featured = db.Column(db.Boolean, default=False)
    is_published = db.Column(db.Boolean, default=False)
    published_at = db.Column(db.DateTime)
    
    # Moderation
    reviewed_by_coach = db.Column(db.Boolean, default=False)
    coach_notes = db.Column(db.Text)
    
    # Display Settings
    show_on_website = db.Column(db.Boolean, default=True)
    show_on_landing_pages = db.Column(db.Boolean, default=True)
    display_order = db.Column(db.Integer)
    
    # Social Sharing
    shared_on_social = db.Column(db.Boolean, default=False)
    social_shares = db.Column(db.JSON, default={})
    # {"instagram": "post_id", "facebook": "post_id", "linkedin": "post_id"}
    
    # Engagement
    view_count = db.Column(db.Integer, default=0)
    helpful_count = db.Column(db.Integer, default=0)  # "Was this helpful?"
    
    # External Platform
    external_platform = db.Column(db.String(50))
    # google, yelp, facebook, trustpilot, custom
    
    external_review_id = db.Column(db.String(255))
    external_review_url = db.Column(db.String(500))
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='received_testimonials')
    client = db.relationship('User', foreign_keys=[client_id], backref='given_testimonials')
    before_after = db.relationship('BeforeAfter', backref='testimonials')
    goal = db.relationship('Goal', backref='testimonials')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'content': {
                'title': self.title,
                'text': self.testimonial_text,
                'rating': self.rating
            },
            'type': self.testimonial_type,
            'media': {
                'video_url': self.video_url,
                'video_thumbnail': self.video_thumbnail_url,
                'video_duration': self.video_duration_seconds,
                'audio_url': self.audio_url,
                'audio_duration': self.audio_duration_seconds
            },
            'client': {
                'name': self.client_name,
                'title': self.client_title,
                'photo': self.client_photo_url,
                'location': self.client_location
            },
            'results': {
                'headline': self.result_headline,
                'specific': self.specific_results
            },
            'related': {
                'before_after_id': self.before_after_id,
                'goal_id': self.goal_id
            },
            'request': {
                'requested_at': self.requested_at.isoformat() if self.requested_at else None,
                'trigger': self.request_trigger,
                'submitted_at': self.submitted_at.isoformat() if self.submitted_at else None,
                'response_hours': self.response_time_hours
            },
            'permissions': {
                'approved': self.approved_by_client,
                'show_name': self.allow_name_display,
                'show_photo': self.allow_photo_display,
                'share_video': self.allow_video_share,
                'social_media': self.allow_social_media,
                'marketing': self.allow_marketing
            },
            'status': self.status,
            'is_featured': self.is_featured,
            'is_published': self.is_published,
            'display': {
                'website': self.show_on_website,
                'landing_pages': self.show_on_landing_pages,
                'order': self.display_order
            },
            'social': {
                'shared': self.shared_on_social,
                'shares': self.social_shares
            },
            'engagement': {
                'views': self.view_count,
                'helpful': self.helpful_count
            },
            'external': {
                'platform': self.external_platform,
                'id': self.external_review_id,
                'url': self.external_review_url
            }
        }


class TestimonialRequest(db.Model):
    """Testimonial requests sent to clients"""
    __tablename__ = 'testimonial_requests'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Trigger
    trigger_type = db.Column(db.String(100))
    # milestone_reached, goal_completed, program_finished, session_count,
    # time_based, manual
    
    trigger_details = db.Column(db.JSON, default={})
    # {"milestone_id": 123, "goal_id": 45}
    
    # Request Message
    message = db.Column(db.Text)
    request_type = db.Column(db.String(50), default='text')
    # text, video, either
    
    # Request Settings
    include_questions = db.Column(db.Boolean, default=True)
    questions = db.Column(db.JSON, default=[])
    # [
    #   "What was your biggest challenge before working together?",
    #   "What results have you achieved?",
    #   "What would you say to someone considering coaching?"
    # ]
    
    # Delivery
    sent_via = db.Column(db.String(50), default='email')
    # email, sms, in_app, all
    
    sent_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Response
    status = db.Column(db.String(50), default='sent')
    # sent, opened, in_progress, submitted, declined, expired
    
    opened_at = db.Column(db.DateTime)
    responded_at = db.Column(db.DateTime)
    
    # Testimonial
    testimonial_id = db.Column(db.Integer, db.ForeignKey('testimonials.id'))
    
    # Reminders
    reminder_count = db.Column(db.Integer, default=0)
    last_reminder_sent = db.Column(db.DateTime)
    next_reminder_at = db.Column(db.DateTime)
    
    # Expiry
    expires_at = db.Column(db.DateTime)
    
    # Incentive
    offer_incentive = db.Column(db.Boolean, default=False)
    incentive_description = db.Column(db.String(500))
    # "Get 10% off your next package"
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='testimonial_requests_sent')
    client = db.relationship('User', foreign_keys=[client_id], backref='testimonial_requests_received')
    testimonial = db.relationship('Testimonial', backref='request')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'trigger': {
                'type': self.trigger_type,
                'details': self.trigger_details
            },
            'request': {
                'message': self.message,
                'type': self.request_type,
                'questions': self.questions if self.include_questions else None
            },
            'delivery': {
                'via': self.sent_via,
                'sent_at': self.sent_at.isoformat() if self.sent_at else None
            },
            'status': self.status,
            'response': {
                'opened_at': self.opened_at.isoformat() if self.opened_at else None,
                'responded_at': self.responded_at.isoformat() if self.responded_at else None
            },
            'testimonial_id': self.testimonial_id,
            'reminders': {
                'count': self.reminder_count,
                'last_sent': self.last_reminder_sent.isoformat() if self.last_reminder_sent else None,
                'next_at': self.next_reminder_at.isoformat() if self.next_reminder_at else None
            },
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'incentive': {
                'offered': self.offer_incentive,
                'description': self.incentive_description
            }
        }


class ReviewPlatform(db.Model):
    """External review platform integrations"""
    __tablename__ = 'review_platforms'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Platform
    platform_name = db.Column(db.String(100), nullable=False)
    # google, yelp, facebook, trustpilot, tripadvisor, custom
    
    # Connection
    is_connected = db.Column(db.Boolean, default=False)
    connection_status = db.Column(db.String(50), default='not_connected')
    # not_connected, connected, error, expired
    
    # Credentials
    api_key = db.Column(db.String(500))
    access_token = db.Column(db.String(500))
    refresh_token = db.Column(db.String(500))
    
    # Platform Details
    business_name = db.Column(db.String(255))
    business_id = db.Column(db.String(255))
    profile_url = db.Column(db.String(500))
    
    # Sync Settings
    auto_sync_enabled = db.Column(db.Boolean, default=True)
    sync_frequency_hours = db.Column(db.Integer, default=24)
    last_synced_at = db.Column(db.DateTime)
    next_sync_at = db.Column(db.DateTime)
    
    # Import Settings
    import_existing_reviews = db.Column(db.Boolean, default=True)
    min_rating_to_import = db.Column(db.Integer, default=4)  # 1-5
    
    # Request Settings
    auto_request_reviews = db.Column(db.Boolean, default=False)
    request_delay_days = db.Column(db.Integer, default=7)
    request_template = db.Column(db.Text)
    
    # Stats
    total_reviews = db.Column(db.Integer, default=0)
    average_rating = db.Column(db.Float)
    last_review_date = db.Column(db.Date)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    connected_at = db.Column(db.DateTime)
    
    # Relationships
    coach = db.relationship('User', backref='review_platforms')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'platform': self.platform_name,
            'connection': {
                'is_connected': self.is_connected,
                'status': self.connection_status,
                'connected_at': self.connected_at.isoformat() if self.connected_at else None
            },
            'business': {
                'name': self.business_name,
                'id': self.business_id,
                'url': self.profile_url
            },
            'sync': {
                'auto_enabled': self.auto_sync_enabled,
                'frequency_hours': self.sync_frequency_hours,
                'last_synced': self.last_synced_at.isoformat() if self.last_synced_at else None,
                'next_sync': self.next_sync_at.isoformat() if self.next_sync_at else None
            },
            'import': {
                'existing': self.import_existing_reviews,
                'min_rating': self.min_rating_to_import
            },
            'requests': {
                'auto_enabled': self.auto_request_reviews,
                'delay_days': self.request_delay_days,
                'template': self.request_template
            },
            'stats': {
                'total_reviews': self.total_reviews,
                'average_rating': self.average_rating,
                'last_review': self.last_review_date.isoformat() if self.last_review_date else None
            },
            'is_active': self.is_active
        }


class TestimonialWidget(db.Model):
    """Embeddable testimonial widgets for websites"""
    __tablename__ = 'testimonial_widgets'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Widget Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Widget Type
    widget_type = db.Column(db.String(50), default='carousel')
    # carousel, grid, list, featured, single, badge
    
    # Display Settings
    show_rating = db.Column(db.Boolean, default=True)
    show_photo = db.Column(db.Boolean, default=True)
    show_title = db.Column(db.Boolean, default=True)
    show_date = db.Column(db.Boolean, default=False)
    show_results = db.Column(db.Boolean, default=True)
    
    # Filter Settings
    testimonial_filter = db.Column(db.String(50), default='all')
    # all, featured, rating_5_only, recent, specific_ids
    
    specific_testimonial_ids = db.Column(db.JSON, default=[])
    min_rating = db.Column(db.Integer, default=4)
    
    # Layout
    layout = db.Column(db.String(50), default='card')
    # card, compact, detailed, minimal
    
    max_testimonials = db.Column(db.Integer, default=10)
    testimonials_per_page = db.Column(db.Integer, default=3)
    
    # Style
    theme = db.Column(db.String(50), default='light')
    # light, dark, custom
    
    primary_color = db.Column(db.String(7))  # Hex color
    background_color = db.Column(db.String(7))
    text_color = db.Column(db.String(7))
    
    custom_css = db.Column(db.Text)
    
    # Animation
    auto_rotate = db.Column(db.Boolean, default=True)
    rotation_speed_seconds = db.Column(db.Integer, default=5)
    
    # Embed Code
    embed_code = db.Column(db.Text)
    widget_url = db.Column(db.String(500))
    
    # Stats
    total_views = db.Column(db.Integer, default=0)
    total_clicks = db.Column(db.Integer, default=0)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='testimonial_widgets')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'type': self.widget_type,
            'display': {
                'rating': self.show_rating,
                'photo': self.show_photo,
                'title': self.show_title,
                'date': self.show_date,
                'results': self.show_results
            },
            'filter': {
                'type': self.testimonial_filter,
                'specific_ids': self.specific_testimonial_ids,
                'min_rating': self.min_rating
            },
            'layout': {
                'style': self.layout,
                'max': self.max_testimonials,
                'per_page': self.testimonials_per_page
            },
            'style': {
                'theme': self.theme,
                'primary_color': self.primary_color,
                'background': self.background_color,
                'text': self.text_color,
                'custom_css': self.custom_css
            },
            'animation': {
                'auto_rotate': self.auto_rotate,
                'speed': self.rotation_speed_seconds
            },
            'embed': {
                'code': self.embed_code,
                'url': self.widget_url
            },
            'stats': {
                'views': self.total_views,
                'clicks': self.total_clicks
            },
            'is_active': self.is_active
        }
