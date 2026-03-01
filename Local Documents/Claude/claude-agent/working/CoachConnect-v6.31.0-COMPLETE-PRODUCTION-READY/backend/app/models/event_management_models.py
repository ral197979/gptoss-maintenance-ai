"""
Event Chat, Analytics & Management Models - v6.21.0
Real-time chat, engagement analytics, and event management
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class EventChatMessage(db.Model):
    """Live chat messages during events"""
    __tablename__ = 'event_chat_messages'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    event_id = db.Column(db.Integer, db.ForeignKey('events.id'), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Message
    message_text = db.Column(db.Text, nullable=False)
    
    # Type
    message_type = db.Column(db.String(50), default='text')
    # text, emoji, link, image
    
    # Reply
    reply_to_id = db.Column(db.Integer, db.ForeignKey('event_chat_messages.id'))
    
    # Moderation
    is_deleted = db.Column(db.Boolean, default=False)
    is_flagged = db.Column(db.Boolean, default=False)
    deleted_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Reactions
    reactions = db.Column(db.JSON, default={})
    # {"👍": 5, "❤️": 3, "😂": 2}
    
    # Pinned
    is_pinned = db.Column(db.Boolean, default=False)
    pinned_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Timestamp
    sent_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    event = db.relationship('Event', backref='chat_messages')
    user = db.relationship('User', foreign_keys=[user_id], backref='event_messages')
    reply_to = db.relationship('EventChatMessage', remote_side=[id], backref='replies')
    deleted_by = db.relationship('User', foreign_keys=[deleted_by_id], backref='deleted_messages')
    pinned_by = db.relationship('User', foreign_keys=[pinned_by_id], backref='pinned_messages')
    
    def to_dict(self):
        return {
            'id': self.id,
            'event_id': self.event_id,
            'user_id': self.user_id,
            'message_text': self.message_text,
            'message_type': self.message_type,
            'reply_to_id': self.reply_to_id,
            'is_deleted': self.is_deleted,
            'is_flagged': self.is_flagged,
            'reactions': self.reactions,
            'is_pinned': self.is_pinned,
            'sent_at': self.sent_at.isoformat() if self.sent_at else None
        }


class EventRecording(db.Model):
    """Event recordings and replays"""
    __tablename__ = 'event_recordings'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    event_id = db.Column(db.Integer, db.ForeignKey('events.id'), nullable=False)
    
    # Recording Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Video
    video_url = db.Column(db.String(500), nullable=False)
    video_duration_seconds = db.Column(db.Integer)
    thumbnail_url = db.Column(db.String(500))
    
    # Processing
    processing_status = db.Column(db.String(50), default='processing')
    # processing, completed, failed
    
    # Quality
    video_qualities = db.Column(db.JSON, default=[])
    # [{"quality": "1080p", "url": "..."}, {"quality": "720p", "url": "..."}]
    
    # Transcription
    has_transcript = db.Column(db.Boolean, default=False)
    transcript_url = db.Column(db.String(500))
    
    # Chapters
    chapters = db.Column(db.JSON, default=[])
    # [{"title": "Introduction", "timestamp": 0}, {"title": "Main Content", "timestamp": 300}]
    
    # Access
    is_public = db.Column(db.Boolean, default=False)
    requires_registration = db.Column(db.Boolean, default=True)
    
    # Availability
    available_from = db.Column(db.DateTime)
    available_until = db.Column(db.DateTime)  # null = forever
    
    # Pricing
    is_free = db.Column(db.Boolean, default=False)
    price = db.Column(db.Float)
    currency = db.Column(db.String(3), default='USD')
    
    # Stats
    total_views = db.Column(db.Integer, default=0)
    total_watch_time_minutes = db.Column(db.Integer, default=0)
    average_watch_percentage = db.Column(db.Float)
    total_sales = db.Column(db.Integer, default=0)
    revenue = db.Column(db.Float, default=0)
    
    # Timestamps
    recorded_at = db.Column(db.DateTime, default=datetime.utcnow)
    processed_at = db.Column(db.DateTime)
    
    # Relationships
    event = db.relationship('Event', backref='recordings')
    
    def to_dict(self):
        return {
            'id': self.id,
            'event_id': self.event_id,
            'title': self.title,
            'description': self.description,
            'video': {
                'url': self.video_url,
                'duration': self.video_duration_seconds,
                'thumbnail': self.thumbnail_url,
                'qualities': self.video_qualities
            },
            'processing_status': self.processing_status,
            'transcript': {
                'has_transcript': self.has_transcript,
                'url': self.transcript_url
            },
            'chapters': self.chapters,
            'access': {
                'is_public': self.is_public,
                'requires_registration': self.requires_registration
            },
            'availability': {
                'from': self.available_from.isoformat() if self.available_from else None,
                'until': self.available_until.isoformat() if self.available_until else None
            },
            'pricing': {
                'is_free': self.is_free,
                'price': self.price,
                'currency': self.currency
            },
            'stats': {
                'views': self.total_views,
                'watch_time': self.total_watch_time_minutes,
                'avg_watch_percentage': self.average_watch_percentage,
                'sales': self.total_sales,
                'revenue': self.revenue
            },
            'recorded_at': self.recorded_at.isoformat() if self.recorded_at else None
        }


class EventAnalytics(db.Model):
    """Event performance analytics"""
    __tablename__ = 'event_analytics'
    
    id = db.Column(db.Integer, primary_key=True)
    event_id = db.Column(db.Integer, db.ForeignKey('events.id'), nullable=False)
    
    # Date
    analytics_date = db.Column(db.Date, nullable=False)
    
    # Registration
    new_registrations = db.Column(db.Integer, default=0)
    total_registrations = db.Column(db.Integer, default=0)
    cancellations = db.Column(db.Integer, default=0)
    
    # Attendance
    unique_attendees = db.Column(db.Integer, default=0)
    peak_concurrent = db.Column(db.Integer, default=0)
    average_watch_time_minutes = db.Column(db.Integer, default=0)
    
    # Engagement
    questions_asked = db.Column(db.Integer, default=0)
    poll_responses = db.Column(db.Integer, default=0)
    chat_messages = db.Column(db.Integer, default=0)
    
    # Replay
    replay_views = db.Column(db.Integer, default=0)
    replay_watch_time_minutes = db.Column(db.Integer, default=0)
    
    # Revenue
    ticket_sales = db.Column(db.Integer, default=0)
    revenue = db.Column(db.Float, default=0)
    replay_sales = db.Column(db.Integer, default=0)
    replay_revenue = db.Column(db.Float, default=0)
    
    # Traffic Sources
    traffic_sources = db.Column(db.JSON, default={})
    # {"organic": 45, "email": 30, "social": 15, "referral": 10}
    
    # Demographics
    demographics = db.Column(db.JSON, default={})
    # {"countries": {"US": 150, "UK": 50}, "devices": {"mobile": 100, "desktop": 100}}
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    event = db.relationship('Event', backref='analytics')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('event_id', 'analytics_date', name='uq_event_date'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'event_id': self.event_id,
            'date': self.analytics_date.isoformat() if self.analytics_date else None,
            'registration': {
                'new': self.new_registrations,
                'total': self.total_registrations,
                'cancellations': self.cancellations
            },
            'attendance': {
                'unique': self.unique_attendees,
                'peak_concurrent': self.peak_concurrent,
                'avg_watch_time': self.average_watch_time_minutes
            },
            'engagement': {
                'questions': self.questions_asked,
                'poll_responses': self.poll_responses,
                'chat_messages': self.chat_messages
            },
            'replay': {
                'views': self.replay_views,
                'watch_time': self.replay_watch_time_minutes
            },
            'revenue': {
                'ticket_sales': self.ticket_sales,
                'ticket_revenue': self.revenue,
                'replay_sales': self.replay_sales,
                'replay_revenue': self.replay_revenue
            },
            'traffic_sources': self.traffic_sources,
            'demographics': self.demographics
        }


class EventLandingPage(db.Model):
    """Custom landing pages for events"""
    __tablename__ = 'event_landing_pages'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    event_id = db.Column(db.Integer, db.ForeignKey('events.id'), nullable=False, unique=True)
    
    # URL
    custom_url = db.Column(db.String(500), unique=True, index=True)
    
    # Content
    hero_headline = db.Column(db.String(500))
    hero_subheadline = db.Column(db.Text)
    hero_image_url = db.Column(db.String(500))
    
    # Sections
    sections = db.Column(db.JSON, default=[])
    # [
    #   {"type": "text", "content": "..."},
    #   {"type": "image", "url": "..."},
    #   {"type": "video", "url": "..."},
    #   {"type": "testimonials", "items": [...]}
    # ]
    
    # What They'll Learn
    learning_outcomes = db.Column(db.JSON, default=[])
    
    # Who Should Attend
    target_audience = db.Column(db.JSON, default=[])
    
    # Speaker Bio
    speaker_section = db.Column(db.JSON, default={})
    # {"name": "...", "bio": "...", "photo": "...", "credentials": [...]}
    
    # Testimonials
    testimonials = db.Column(db.JSON, default=[])
    # [{"name": "John Doe", "role": "CEO", "text": "...", "photo": "..."}]
    
    # CTA
    cta_button_text = db.Column(db.String(100), default='Register Now')
    cta_button_color = db.Column(db.String(7))  # Hex color
    
    # FAQ
    faqs = db.Column(db.JSON, default=[])
    # [{"question": "...", "answer": "..."}]
    
    # Countdown
    show_countdown = db.Column(db.Boolean, default=True)
    
    # Social Proof
    show_attendee_count = db.Column(db.Boolean, default=True)
    show_testimonials = db.Column(db.Boolean, default=True)
    
    # Tracking
    facebook_pixel = db.Column(db.String(100))
    google_analytics = db.Column(db.String(100))
    
    # SEO
    meta_title = db.Column(db.String(255))
    meta_description = db.Column(db.Text)
    og_image_url = db.Column(db.String(500))
    
    # Stats
    page_views = db.Column(db.Integer, default=0)
    conversion_rate = db.Column(db.Float)  # Percentage
    
    # Status
    is_published = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    published_at = db.Column(db.DateTime)
    
    # Relationships
    event = db.relationship('Event', backref='landing_page')
    
    def to_dict(self):
        return {
            'id': self.id,
            'event_id': self.event_id,
            'custom_url': self.custom_url,
            'hero': {
                'headline': self.hero_headline,
                'subheadline': self.hero_subheadline,
                'image': self.hero_image_url
            },
            'sections': self.sections,
            'learning_outcomes': self.learning_outcomes,
            'target_audience': self.target_audience,
            'speaker': self.speaker_section,
            'testimonials': self.testimonials,
            'cta': {
                'text': self.cta_button_text,
                'color': self.cta_button_color
            },
            'faqs': self.faqs,
            'settings': {
                'show_countdown': self.show_countdown,
                'show_attendee_count': self.show_attendee_count,
                'show_testimonials': self.show_testimonials
            },
            'tracking': {
                'facebook_pixel': self.facebook_pixel,
                'google_analytics': self.google_analytics
            },
            'seo': {
                'meta_title': self.meta_title,
                'meta_description': self.meta_description,
                'og_image': self.og_image_url
            },
            'stats': {
                'views': self.page_views,
                'conversion_rate': self.conversion_rate
            },
            'is_published': self.is_published,
            'published_at': self.published_at.isoformat() if self.published_at else None
        }


class EventReminder(db.Model):
    """Email/SMS reminders for events"""
    __tablename__ = 'event_reminders'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    event_id = db.Column(db.Integer, db.ForeignKey('events.id'), nullable=False)
    registration_id = db.Column(db.Integer, db.ForeignKey('event_registrations.id'), nullable=False)
    
    # Reminder Type
    reminder_type = db.Column(db.String(50), nullable=False)
    # 24_hours_before, 1_hour_before, 10_minutes_before, starting_now, replay_available
    
    # Delivery
    send_email = db.Column(db.Boolean, default=True)
    send_sms = db.Column(db.Boolean, default=False)
    send_push = db.Column(db.Boolean, default=True)
    
    # Status
    status = db.Column(db.String(50), default='scheduled')
    # scheduled, sent, failed, cancelled
    
    # Delivery Time
    scheduled_for = db.Column(db.DateTime, nullable=False)
    sent_at = db.Column(db.DateTime)
    
    # Open/Click Tracking
    email_opened = db.Column(db.Boolean, default=False)
    email_clicked = db.Column(db.Boolean, default=False)
    
    # Error
    error_message = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    event = db.relationship('Event', backref='reminders')
    registration = db.relationship('EventRegistration', backref='reminders')
    
    def to_dict(self):
        return {
            'id': self.id,
            'event_id': self.event_id,
            'registration_id': self.registration_id,
            'reminder_type': self.reminder_type,
            'delivery': {
                'email': self.send_email,
                'sms': self.send_sms,
                'push': self.send_push
            },
            'status': self.status,
            'scheduled_for': self.scheduled_for.isoformat() if self.scheduled_for else None,
            'sent_at': self.sent_at.isoformat() if self.sent_at else None,
            'tracking': {
                'email_opened': self.email_opened,
                'email_clicked': self.email_clicked
            },
            'error_message': self.error_message
        }
