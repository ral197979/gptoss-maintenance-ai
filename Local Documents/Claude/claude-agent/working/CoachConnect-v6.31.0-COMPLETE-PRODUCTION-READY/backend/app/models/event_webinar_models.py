"""
Event & Webinar Models - v6.21.0
Live streaming, webinars, and virtual events for all coach types
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class Event(db.Model):
    """Virtual events, webinars, and live sessions"""
    __tablename__ = 'events'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Event Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Type
    event_type = db.Column(db.String(50), nullable=False)
    # webinar, workshop, masterclass, live_class, virtual_summit, conference, Q&A_session
    
    # Category
    category = db.Column(db.String(100))
    # business, career, leadership, fitness, sports, yoga, music, art, photography
    
    # Format
    format = db.Column(db.String(50), default='single_session')
    # single_session, multi_session, series, conference
    
    # Date & Time
    start_datetime = db.Column(db.DateTime, nullable=False, index=True)
    end_datetime = db.Column(db.DateTime, nullable=False)
    timezone = db.Column(db.String(100), default='UTC')
    
    duration_minutes = db.Column(db.Integer)
    
    # Access
    is_free = db.Column(db.Boolean, default=False)
    ticket_price = db.Column(db.Float)
    currency = db.Column(db.String(3), default='USD')
    
    # Capacity
    max_attendees = db.Column(db.Integer)  # null = unlimited
    current_attendees = db.Column(db.Integer, default=0)
    is_full = db.Column(db.Boolean, default=False)
    
    # Registration
    registration_opens_at = db.Column(db.DateTime)
    registration_closes_at = db.Column(db.DateTime)
    requires_approval = db.Column(db.Boolean, default=False)
    
    # Streaming
    streaming_platform = db.Column(db.String(50), default='native')
    # native, zoom, youtube_live, vimeo_live, custom
    
    streaming_url = db.Column(db.String(500))  # For attendees
    streaming_key = db.Column(db.String(500))  # For broadcasting
    
    # Recording
    is_recorded = db.Column(db.Boolean, default=True)
    recording_url = db.Column(db.String(500))
    recording_available_until = db.Column(db.DateTime)  # null = forever
    
    # Replay Access
    replay_price = db.Column(db.Float)  # Can sell replay separately
    replay_available = db.Column(db.Boolean, default=True)
    
    # Materials
    has_slides = db.Column(db.Boolean, default=False)
    slides_url = db.Column(db.String(500))
    
    has_handouts = db.Column(db.Boolean, default=False)
    handouts = db.Column(db.JSON, default=[])
    # [{"name": "Workbook.pdf", "url": "..."}]
    
    # Features
    enable_qa = db.Column(db.Boolean, default=True)
    enable_chat = db.Column(db.Boolean, default=True)
    enable_polls = db.Column(db.Boolean, default=False)
    enable_breakout_rooms = db.Column(db.Boolean, default=False)
    
    # Promotion
    banner_image_url = db.Column(db.String(500))
    thumbnail_url = db.Column(db.String(500))
    promo_video_url = db.Column(db.String(500))
    
    # SEO
    slug = db.Column(db.String(500), unique=True, index=True)
    meta_description = db.Column(db.Text)
    
    # Status
    status = db.Column(db.String(50), default='draft')
    # draft, scheduled, live, completed, cancelled
    
    is_public = db.Column(db.Boolean, default=True)
    is_featured = db.Column(db.Boolean, default=False)
    
    # Stats
    total_registrations = db.Column(db.Integer, default=0)
    total_attendees = db.Column(db.Integer, default=0)
    attendance_rate = db.Column(db.Float)  # Percentage
    total_revenue = db.Column(db.Float, default=0)
    
    # Engagement
    total_questions = db.Column(db.Integer, default=0)
    total_poll_responses = db.Column(db.Integer, default=0)
    total_chat_messages = db.Column(db.Integer, default=0)
    
    average_watch_time_minutes = db.Column(db.Integer)
    replay_views = db.Column(db.Integer, default=0)
    
    # Reminders
    send_reminder_24h = db.Column(db.Boolean, default=True)
    send_reminder_1h = db.Column(db.Boolean, default=True)
    
    # Co-hosts
    co_hosts = db.Column(db.JSON, default=[])  # User IDs of co-hosts
    
    # Tags
    tags = db.Column(db.JSON, default=[])
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='hosted_events')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'title': self.title,
            'description': self.description,
            'event_type': self.event_type,
            'category': self.category,
            'format': self.format,
            'schedule': {
                'start': self.start_datetime.isoformat() if self.start_datetime else None,
                'end': self.end_datetime.isoformat() if self.end_datetime else None,
                'timezone': self.timezone,
                'duration_minutes': self.duration_minutes
            },
            'pricing': {
                'is_free': self.is_free,
                'ticket_price': self.ticket_price,
                'currency': self.currency,
                'replay_price': self.replay_price
            },
            'capacity': {
                'max': self.max_attendees,
                'current': self.current_attendees,
                'is_full': self.is_full
            },
            'registration': {
                'opens': self.registration_opens_at.isoformat() if self.registration_opens_at else None,
                'closes': self.registration_closes_at.isoformat() if self.registration_closes_at else None,
                'requires_approval': self.requires_approval
            },
            'streaming': {
                'platform': self.streaming_platform,
                'url': self.streaming_url
            },
            'recording': {
                'is_recorded': self.is_recorded,
                'url': self.recording_url,
                'available_until': self.recording_available_until.isoformat() if self.recording_available_until else None,
                'replay_available': self.replay_available
            },
            'materials': {
                'has_slides': self.has_slides,
                'slides_url': self.slides_url,
                'has_handouts': self.has_handouts,
                'handouts': self.handouts
            },
            'features': {
                'qa': self.enable_qa,
                'chat': self.enable_chat,
                'polls': self.enable_polls,
                'breakout_rooms': self.enable_breakout_rooms
            },
            'media': {
                'banner': self.banner_image_url,
                'thumbnail': self.thumbnail_url,
                'promo_video': self.promo_video_url
            },
            'status': self.status,
            'is_public': self.is_public,
            'is_featured': self.is_featured,
            'stats': {
                'registrations': self.total_registrations,
                'attendees': self.total_attendees,
                'attendance_rate': self.attendance_rate,
                'revenue': self.total_revenue,
                'questions': self.total_questions,
                'poll_responses': self.total_poll_responses,
                'chat_messages': self.total_chat_messages,
                'avg_watch_time': self.average_watch_time_minutes,
                'replay_views': self.replay_views
            },
            'co_hosts': self.co_hosts,
            'tags': self.tags,
            'slug': self.slug
        }


class EventSession(db.Model):
    """Individual sessions within multi-session events"""
    __tablename__ = 'event_sessions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    event_id = db.Column(db.Integer, db.ForeignKey('events.id'), nullable=False)
    
    # Session Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Order
    session_number = db.Column(db.Integer, nullable=False)
    
    # Date & Time
    start_datetime = db.Column(db.DateTime, nullable=False)
    end_datetime = db.Column(db.DateTime, nullable=False)
    duration_minutes = db.Column(db.Integer)
    
    # Speaker
    speaker_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    speaker_name = db.Column(db.String(255))
    speaker_bio = db.Column(db.Text)
    
    # Recording
    recording_url = db.Column(db.String(500))
    
    # Materials
    slides_url = db.Column(db.String(500))
    resources = db.Column(db.JSON, default=[])
    
    # Status
    status = db.Column(db.String(50), default='scheduled')
    # scheduled, live, completed, cancelled
    
    # Stats
    attendees = db.Column(db.Integer, default=0)
    average_watch_time_minutes = db.Column(db.Integer)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    event = db.relationship('Event', backref='sessions')
    speaker = db.relationship('User', backref='speaking_sessions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'event_id': self.event_id,
            'title': self.title,
            'description': self.description,
            'session_number': self.session_number,
            'schedule': {
                'start': self.start_datetime.isoformat() if self.start_datetime else None,
                'end': self.end_datetime.isoformat() if self.end_datetime else None,
                'duration': self.duration_minutes
            },
            'speaker': {
                'id': self.speaker_id,
                'name': self.speaker_name,
                'bio': self.speaker_bio
            },
            'recording_url': self.recording_url,
            'slides_url': self.slides_url,
            'resources': self.resources,
            'status': self.status,
            'stats': {
                'attendees': self.attendees,
                'avg_watch_time': self.average_watch_time_minutes
            }
        }


class EventRegistration(db.Model):
    """User registration for events"""
    __tablename__ = 'event_registrations'
    
    id = db.Column(db.Integer, primary_key=True)
    event_id = db.Column(db.Integer, db.ForeignKey('events.id'), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Registration Info
    registration_source = db.Column(db.String(50))  # website, referral, social, email
    
    # Payment
    payment_id = db.Column(db.Integer, db.ForeignKey('payments.id'))
    amount_paid = db.Column(db.Float)
    currency = db.Column(db.String(3), default='USD')
    
    # Ticket Type
    ticket_type = db.Column(db.String(50), default='general')
    # general, vip, early_bird, group
    
    # Status
    status = db.Column(db.String(50), default='confirmed')
    # pending, confirmed, cancelled, refunded, waitlist
    
    # Attendance
    attended = db.Column(db.Boolean, default=False)
    join_time = db.Column(db.DateTime)
    leave_time = db.Column(db.DateTime)
    watch_time_minutes = db.Column(db.Integer, default=0)
    
    # Engagement
    asked_questions = db.Column(db.Integer, default=0)
    poll_responses = db.Column(db.Integer, default=0)
    chat_messages = db.Column(db.Integer, default=0)
    
    # Replay Access
    has_replay_access = db.Column(db.Boolean, default=True)
    replay_views = db.Column(db.Integer, default=0)
    last_replay_view_at = db.Column(db.DateTime)
    
    # Certificate
    certificate_issued = db.Column(db.Boolean, default=False)
    certificate_id = db.Column(db.Integer)
    
    # Custom Fields
    registration_data = db.Column(db.JSON, default={})
    # {"company": "Acme Inc", "job_title": "Manager"}
    
    # Reminders
    reminder_24h_sent = db.Column(db.Boolean, default=False)
    reminder_1h_sent = db.Column(db.Boolean, default=False)
    
    # Timestamps
    registered_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    cancelled_at = db.Column(db.DateTime)
    
    # Relationships
    event = db.relationship('Event', backref='registrations')
    user = db.relationship('User', backref='event_registrations')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('event_id', 'user_id', name='uq_event_user'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'event_id': self.event_id,
            'user_id': self.user_id,
            'registration_source': self.registration_source,
            'payment': {
                'amount': self.amount_paid,
                'currency': self.currency
            },
            'ticket_type': self.ticket_type,
            'status': self.status,
            'attendance': {
                'attended': self.attended,
                'join_time': self.join_time.isoformat() if self.join_time else None,
                'leave_time': self.leave_time.isoformat() if self.leave_time else None,
                'watch_time': self.watch_time_minutes
            },
            'engagement': {
                'questions': self.asked_questions,
                'polls': self.poll_responses,
                'chat': self.chat_messages
            },
            'replay': {
                'has_access': self.has_replay_access,
                'views': self.replay_views,
                'last_view': self.last_replay_view_at.isoformat() if self.last_replay_view_at else None
            },
            'certificate': {
                'issued': self.certificate_issued,
                'id': self.certificate_id
            },
            'registered_at': self.registered_at.isoformat() if self.registered_at else None
        }


class EventQuestion(db.Model):
    """Q&A questions during events"""
    __tablename__ = 'event_questions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    event_id = db.Column(db.Integer, db.ForeignKey('events.id'), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Question
    question_text = db.Column(db.Text, nullable=False)
    
    # Status
    status = db.Column(db.String(50), default='pending')
    # pending, answered, dismissed, featured
    
    # Answer
    answer_text = db.Column(db.Text)
    answered_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    answered_at = db.Column(db.DateTime)
    
    # Engagement
    upvotes = db.Column(db.Integer, default=0)
    is_featured = db.Column(db.Boolean, default=False)
    
    # Timing
    asked_at_minute = db.Column(db.Integer)  # Minute mark in event
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    event = db.relationship('Event', backref='questions')
    user = db.relationship('User', foreign_keys=[user_id], backref='event_questions')
    answered_by = db.relationship('User', foreign_keys=[answered_by_id], backref='answered_questions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'event_id': self.event_id,
            'user_id': self.user_id,
            'question_text': self.question_text,
            'status': self.status,
            'answer': {
                'text': self.answer_text,
                'answered_by_id': self.answered_by_id,
                'answered_at': self.answered_at.isoformat() if self.answered_at else None
            },
            'upvotes': self.upvotes,
            'is_featured': self.is_featured,
            'asked_at_minute': self.asked_at_minute,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class EventPoll(db.Model):
    """Polls during events"""
    __tablename__ = 'event_polls'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    event_id = db.Column(db.Integer, db.ForeignKey('events.id'), nullable=False)
    
    # Poll Info
    question = db.Column(db.String(500), nullable=False)
    
    # Type
    poll_type = db.Column(db.String(50), default='multiple_choice')
    # multiple_choice, yes_no, rating, text_response
    
    # Options
    options = db.Column(db.JSON, default=[], nullable=False)
    # [{"id": 1, "text": "Option A", "votes": 0}]
    
    # Settings
    allow_multiple_answers = db.Column(db.Boolean, default=False)
    is_anonymous = db.Column(db.Boolean, default=True)
    show_results_immediately = db.Column(db.Boolean, default=True)
    
    # Status
    status = db.Column(db.String(50), default='draft')
    # draft, active, closed
    
    # Timing
    launched_at = db.Column(db.DateTime)
    closed_at = db.Column(db.DateTime)
    
    # Stats
    total_responses = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    event = db.relationship('Event', backref='polls')
    
    def to_dict(self):
        return {
            'id': self.id,
            'event_id': self.event_id,
            'question': self.question,
            'poll_type': self.poll_type,
            'options': self.options,
            'settings': {
                'allow_multiple': self.allow_multiple_answers,
                'is_anonymous': self.is_anonymous,
                'show_results': self.show_results_immediately
            },
            'status': self.status,
            'timing': {
                'launched': self.launched_at.isoformat() if self.launched_at else None,
                'closed': self.closed_at.isoformat() if self.closed_at else None
            },
            'total_responses': self.total_responses
        }


class EventPollResponse(db.Model):
    """User responses to polls"""
    __tablename__ = 'event_poll_responses'
    
    id = db.Column(db.Integer, primary_key=True)
    poll_id = db.Column(db.Integer, db.ForeignKey('event_polls.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Response
    selected_options = db.Column(db.JSON, default=[])  # Option IDs
    text_response = db.Column(db.Text)  # For text-based polls
    rating = db.Column(db.Integer)  # For rating polls
    
    # Timestamp
    responded_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    poll = db.relationship('EventPoll', backref='responses')
    user = db.relationship('User', backref='poll_responses')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('poll_id', 'user_id', name='uq_poll_user'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'poll_id': self.poll_id,
            'user_id': self.user_id,
            'selected_options': self.selected_options,
            'text_response': self.text_response,
            'rating': self.rating,
            'responded_at': self.responded_at.isoformat() if self.responded_at else None
        }
