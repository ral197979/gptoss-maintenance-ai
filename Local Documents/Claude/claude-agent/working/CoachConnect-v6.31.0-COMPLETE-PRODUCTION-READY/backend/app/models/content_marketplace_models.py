"""
Content Library & Marketplace Models - v6.18.0
Reusable content library, course marketplace, and course discovery
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class ContentLibraryItem(db.Model):
    """Reusable content modules"""
    __tablename__ = 'content_library_items'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Item Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Type
    content_type = db.Column(db.String(50), nullable=False)
    # video, document, quiz, workout, meal_plan, template
    
    # Category
    category = db.Column(db.String(100))
    tags = db.Column(db.JSON, default=[])
    
    # Content
    content_url = db.Column(db.String(500))
    content_data = db.Column(db.JSON, default={})
    
    # Video
    video_duration_seconds = db.Column(db.Integer)
    video_thumbnail_url = db.Column(db.String(500))
    
    # File
    file_size_bytes = db.Column(db.Integer)
    file_type = db.Column(db.String(50))
    
    # Usage
    times_used = db.Column(db.Integer, default=0)
    courses_used_in = db.Column(db.JSON, default=[])  # List of course IDs
    
    # Sharing
    is_shareable = db.Column(db.Boolean, default=False)  # Share with other coaches
    is_public = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='content_library')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'title': self.title,
            'description': self.description,
            'content_type': self.content_type,
            'category': self.category,
            'tags': self.tags,
            'content': {
                'url': self.content_url,
                'data': self.content_data
            },
            'video': {
                'duration': self.video_duration_seconds,
                'thumbnail': self.video_thumbnail_url
            } if self.content_type == 'video' else None,
            'file': {
                'size': self.file_size_bytes,
                'type': self.file_type
            },
            'usage': {
                'times_used': self.times_used,
                'courses': self.courses_used_in
            },
            'sharing': {
                'shareable': self.is_shareable,
                'public': self.is_public
            }
        }


class CourseReview(db.Model):
    """Course reviews and ratings"""
    __tablename__ = 'course_reviews'
    
    id = db.Column(db.Integer, primary_key=True)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    student_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    enrollment_id = db.Column(db.Integer, db.ForeignKey('course_enrollments.id'), nullable=False)
    
    # Rating
    overall_rating = db.Column(db.Integer, nullable=False)  # 1-5 stars
    
    # Component Ratings
    content_quality = db.Column(db.Integer)  # 1-5
    instructor_quality = db.Column(db.Integer)  # 1-5
    value_for_money = db.Column(db.Integer)  # 1-5
    
    # Review
    review_title = db.Column(db.String(500))
    review_text = db.Column(db.Text)
    
    # Progress at Review Time
    completion_percentage = db.Column(db.Float)
    
    # Recommendation
    would_recommend = db.Column(db.Boolean)
    
    # Photos
    review_photos = db.Column(db.JSON, default=[])
    # [{"url": "...", "caption": "Before/After"}]
    
    # Status
    status = db.Column(db.String(50), default='published')
    # pending, published, hidden, flagged
    
    # Moderation
    is_verified_purchase = db.Column(db.Boolean, default=True)
    is_featured = db.Column(db.Boolean, default=False)
    
    # Helpful
    helpful_count = db.Column(db.Integer, default=0)
    not_helpful_count = db.Column(db.Integer, default=0)
    
    # Coach Response
    coach_response = db.Column(db.Text)
    coach_responded_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    course = db.relationship('Course', backref='reviews')
    student = db.relationship('User', backref='course_reviews')
    enrollment = db.relationship('CourseEnrollment', backref='review')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('course_id', 'student_id', name='uq_course_review'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'course_id': self.course_id,
            'student_id': self.student_id,
            'rating': {
                'overall': self.overall_rating,
                'content': self.content_quality,
                'instructor': self.instructor_quality,
                'value': self.value_for_money
            },
            'review': {
                'title': self.review_title,
                'text': self.review_text,
                'photos': self.review_photos
            },
            'completion': self.completion_percentage,
            'would_recommend': self.would_recommend,
            'status': self.status,
            'is_verified': self.is_verified_purchase,
            'is_featured': self.is_featured,
            'helpful': {
                'helpful_count': self.helpful_count,
                'not_helpful_count': self.not_helpful_count
            },
            'coach_response': self.coach_response,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class CourseCategory(db.Model):
    """Course categories for marketplace"""
    __tablename__ = 'course_categories'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Category Info
    name = db.Column(db.String(255), unique=True, nullable=False)
    slug = db.Column(db.String(255), unique=True, nullable=False, index=True)
    description = db.Column(db.Text)
    
    # Parent Category (for subcategories)
    parent_id = db.Column(db.Integer, db.ForeignKey('course_categories.id'))
    
    # Display
    icon = db.Column(db.String(100))
    color = db.Column(db.String(7))  # Hex color
    display_order = db.Column(db.Integer, default=0)
    
    # Stats
    course_count = db.Column(db.Integer, default=0)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_featured = db.Column(db.Boolean, default=False)
    
    # SEO
    meta_title = db.Column(db.String(255))
    meta_description = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    parent = db.relationship('CourseCategory', remote_side=[id], backref='subcategories')
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'slug': self.slug,
            'description': self.description,
            'parent_id': self.parent_id,
            'display': {
                'icon': self.icon,
                'color': self.color,
                'order': self.display_order
            },
            'course_count': self.course_count,
            'is_active': self.is_active,
            'is_featured': self.is_featured
        }


class VideoAsset(db.Model):
    """Video hosting and streaming"""
    __tablename__ = 'video_assets'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Video Info
    title = db.Column(db.String(500))
    description = db.Column(db.Text)
    
    # File
    original_filename = db.Column(db.String(500))
    file_size_bytes = db.Column(db.Integer)
    
    # Storage
    storage_provider = db.Column(db.String(50))  # aws_s3, cloudflare, native
    storage_url = db.Column(db.String(500))
    storage_key = db.Column(db.String(500))
    
    # Video Properties
    duration_seconds = db.Column(db.Integer)
    width = db.Column(db.Integer)
    height = db.Column(db.Integer)
    fps = db.Column(db.Integer)
    bitrate = db.Column(db.Integer)
    codec = db.Column(db.String(50))
    
    # Processing
    processing_status = db.Column(db.String(50), default='pending')
    # pending, processing, completed, failed
    
    processing_progress = db.Column(db.Integer, default=0)  # 0-100
    processing_error = db.Column(db.Text)
    
    # Transcoding
    transcoded_versions = db.Column(db.JSON, default=[])
    # [
    #   {"quality": "1080p", "url": "...", "size": 50000000},
    #   {"quality": "720p", "url": "...", "size": 25000000},
    #   {"quality": "480p", "url": "...", "size": 10000000}
    # ]
    
    # Thumbnails
    thumbnail_url = db.Column(db.String(500))
    thumbnails = db.Column(db.JSON, default=[])
    # [{"time": 0, "url": "..."}, {"time": 30, "url": "..."}]
    
    # Subtitles/Captions
    has_subtitles = db.Column(db.Boolean, default=False)
    subtitle_files = db.Column(db.JSON, default=[])
    # [{"language": "en", "url": "...", "label": "English"}]
    
    # Usage
    used_in_lesson_ids = db.Column(db.JSON, default=[])
    
    # Stats
    total_views = db.Column(db.Integer, default=0)
    total_watch_time_seconds = db.Column(db.Integer, default=0)
    
    # Security
    is_public = db.Column(db.Boolean, default=False)
    requires_authentication = db.Column(db.Boolean, default=True)
    
    # CDN
    cdn_url = db.Column(db.String(500))
    
    # Timestamps
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)
    processed_at = db.Column(db.DateTime)
    
    # Relationships
    coach = db.relationship('User', backref='video_assets')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'title': self.title,
            'description': self.description,
            'file': {
                'original_filename': self.original_filename,
                'size': self.file_size_bytes
            },
            'storage': {
                'provider': self.storage_provider,
                'url': self.storage_url
            },
            'properties': {
                'duration': self.duration_seconds,
                'width': self.width,
                'height': self.height,
                'fps': self.fps,
                'bitrate': self.bitrate
            },
            'processing': {
                'status': self.processing_status,
                'progress': self.processing_progress,
                'error': self.processing_error
            },
            'versions': self.transcoded_versions,
            'thumbnails': {
                'primary': self.thumbnail_url,
                'all': self.thumbnails
            },
            'subtitles': {
                'has_subtitles': self.has_subtitles,
                'files': self.subtitle_files
            },
            'usage': {
                'lessons': self.used_in_lesson_ids,
                'views': self.total_views,
                'watch_time': self.total_watch_time_seconds
            },
            'security': {
                'is_public': self.is_public,
                'requires_auth': self.requires_authentication
            },
            'cdn_url': self.cdn_url,
            'uploaded_at': self.uploaded_at.isoformat() if self.uploaded_at else None
        }


class CourseBundle(db.Model):
    """Course bundles (multiple courses together)"""
    __tablename__ = 'course_bundles'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Bundle Info
    name = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Courses
    course_ids = db.Column(db.JSON, default=[], nullable=False)
    # [course_id_1, course_id_2, course_id_3]
    
    # Pricing
    individual_price_total = db.Column(db.Float)  # Sum of individual course prices
    bundle_price = db.Column(db.Float, nullable=False)
    discount_percentage = db.Column(db.Float)  # Savings percentage
    currency = db.Column(db.String(3), default='USD')
    
    # Media
    thumbnail_url = db.Column(db.String(500))
    
    # Stats
    total_purchases = db.Column(db.Integer, default=0)
    total_revenue = db.Column(db.Float, default=0)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_featured = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='course_bundles')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'courses': self.course_ids,
            'pricing': {
                'individual_total': self.individual_price_total,
                'bundle_price': self.bundle_price,
                'discount_percentage': self.discount_percentage,
                'currency': self.currency
            },
            'thumbnail': self.thumbnail_url,
            'stats': {
                'purchases': self.total_purchases,
                'revenue': self.total_revenue
            },
            'is_active': self.is_active,
            'is_featured': self.is_featured
        }


class CourseAnalytics(db.Model):
    """Course performance analytics"""
    __tablename__ = 'course_analytics'
    
    id = db.Column(db.Integer, primary_key=True)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    
    # Date
    analytics_date = db.Column(db.Date, nullable=False)
    
    # Enrollments
    new_enrollments = db.Column(db.Integer, default=0)
    total_enrollments = db.Column(db.Integer, default=0)
    active_students = db.Column(db.Integer, default=0)
    
    # Progress
    students_completed = db.Column(db.Integer, default=0)
    average_completion_rate = db.Column(db.Float, default=0)
    
    # Engagement
    total_video_views = db.Column(db.Integer, default=0)
    total_watch_time_minutes = db.Column(db.Integer, default=0)
    average_watch_time_per_student = db.Column(db.Integer, default=0)
    
    # Quiz Performance
    quizzes_attempted = db.Column(db.Integer, default=0)
    average_quiz_score = db.Column(db.Float, default=0)
    quiz_pass_rate = db.Column(db.Float, default=0)
    
    # Revenue
    revenue = db.Column(db.Float, default=0)
    refunds = db.Column(db.Float, default=0)
    net_revenue = db.Column(db.Float, default=0)
    
    # Reviews
    new_reviews = db.Column(db.Integer, default=0)
    average_rating = db.Column(db.Float)
    
    # Traffic Sources
    traffic_sources = db.Column(db.JSON, default={})
    # {"organic": 50, "referral": 20, "social": 15, "email": 15}
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    course = db.relationship('Course', backref='daily_analytics')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('course_id', 'analytics_date', name='uq_course_date'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'course_id': self.course_id,
            'date': self.analytics_date.isoformat() if self.analytics_date else None,
            'enrollments': {
                'new': self.new_enrollments,
                'total': self.total_enrollments,
                'active': self.active_students
            },
            'progress': {
                'completed': self.students_completed,
                'completion_rate': self.average_completion_rate
            },
            'engagement': {
                'video_views': self.total_video_views,
                'watch_time_minutes': self.total_watch_time_minutes,
                'avg_per_student': self.average_watch_time_per_student
            },
            'quizzes': {
                'attempted': self.quizzes_attempted,
                'avg_score': self.average_quiz_score,
                'pass_rate': self.quiz_pass_rate
            },
            'revenue': {
                'gross': self.revenue,
                'refunds': self.refunds,
                'net': self.net_revenue
            },
            'reviews': {
                'new': self.new_reviews,
                'rating': self.average_rating
            },
            'traffic': self.traffic_sources
        }
