"""
Course & Curriculum Models - v6.18.0
Course creation, curriculum structure, and course management
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class Course(db.Model):
    """Online courses created by coaches"""
    __tablename__ = 'courses'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Course Info
    title = db.Column(db.String(500), nullable=False)
    subtitle = db.Column(db.String(500))
    description = db.Column(db.Text)
    
    # Category
    category = db.Column(db.String(100))  # fitness, nutrition, sports, business, wellness
    sub_category = db.Column(db.String(100))  # yoga, soccer, strength_training, etc.
    
    # Level
    level = db.Column(db.String(50))  # beginner, intermediate, advanced, all_levels
    
    # Media
    thumbnail_url = db.Column(db.String(500))
    preview_video_url = db.Column(db.String(500))
    promo_video_url = db.Column(db.String(500))
    
    # Pricing
    price = db.Column(db.Float, nullable=False)
    currency = db.Column(db.String(3), default='USD')
    is_free = db.Column(db.Boolean, default=False)
    
    # Sales
    discount_price = db.Column(db.Float)
    discount_until = db.Column(db.DateTime)
    
    # What Students Will Learn
    learning_objectives = db.Column(db.JSON, default=[])
    # ["Master the golf swing", "Reduce score by 10 strokes", "Develop consistent putting"]
    
    # Requirements
    prerequisites = db.Column(db.JSON, default=[])
    # ["Basic fitness level", "Access to gym equipment"]
    
    # Course Structure
    total_modules = db.Column(db.Integer, default=0)
    total_lessons = db.Column(db.Integer, default=0)
    total_duration_minutes = db.Column(db.Integer, default=0)
    
    # Content Release
    release_schedule = db.Column(db.String(50), default='all_at_once')
    # all_at_once, drip_daily, drip_weekly, custom
    
    drip_days_between = db.Column(db.Integer)  # Days between content releases
    
    # Access
    lifetime_access = db.Column(db.Boolean, default=True)
    access_duration_days = db.Column(db.Integer)  # If not lifetime
    
    # Certificate
    has_certificate = db.Column(db.Boolean, default=False)
    certificate_template_id = db.Column(db.Integer)
    
    # Language
    language = db.Column(db.String(50), default='en')
    has_subtitles = db.Column(db.Boolean, default=False)
    subtitle_languages = db.Column(db.JSON, default=[])
    
    # Status
    status = db.Column(db.String(50), default='draft')
    # draft, under_review, published, archived
    
    published_at = db.Column(db.DateTime)
    
    # Visibility
    is_public = db.Column(db.Boolean, default=True)
    is_featured = db.Column(db.Boolean, default=False)
    
    # Stats
    total_enrollments = db.Column(db.Integer, default=0)
    active_students = db.Column(db.Integer, default=0)
    completion_rate = db.Column(db.Float, default=0)  # Percentage
    average_rating = db.Column(db.Float)
    total_reviews = db.Column(db.Integer, default=0)
    
    # Revenue
    total_revenue = db.Column(db.Float, default=0)
    
    # SEO
    slug = db.Column(db.String(500), unique=True, index=True)
    meta_title = db.Column(db.String(255))
    meta_description = db.Column(db.Text)
    keywords = db.Column(db.JSON, default=[])
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='online_courses')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'title': self.title,
            'subtitle': self.subtitle,
            'description': self.description,
            'category': self.category,
            'sub_category': self.sub_category,
            'level': self.level,
            'media': {
                'thumbnail': self.thumbnail_url,
                'preview_video': self.preview_video_url,
                'promo_video': self.promo_video_url
            },
            'pricing': {
                'price': self.price,
                'discount_price': self.discount_price,
                'currency': self.currency,
                'is_free': self.is_free
            },
            'learning_objectives': self.learning_objectives,
            'prerequisites': self.prerequisites,
            'structure': {
                'modules': self.total_modules,
                'lessons': self.total_lessons,
                'duration_minutes': self.total_duration_minutes
            },
            'release': {
                'schedule': self.release_schedule,
                'drip_days': self.drip_days_between
            },
            'access': {
                'lifetime': self.lifetime_access,
                'duration_days': self.access_duration_days
            },
            'certificate': {
                'has_certificate': self.has_certificate,
                'template_id': self.certificate_template_id
            },
            'status': self.status,
            'published_at': self.published_at.isoformat() if self.published_at else None,
            'stats': {
                'enrollments': self.total_enrollments,
                'active_students': self.active_students,
                'completion_rate': self.completion_rate,
                'rating': self.average_rating,
                'reviews': self.total_reviews
            },
            'revenue': self.total_revenue,
            'slug': self.slug
        }


class CourseModule(db.Model):
    """Course modules/sections"""
    __tablename__ = 'course_modules'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    
    # Module Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Order
    order_index = db.Column(db.Integer, nullable=False)
    
    # Stats
    total_lessons = db.Column(db.Integer, default=0)
    total_duration_minutes = db.Column(db.Integer, default=0)
    
    # Drip
    unlock_after_days = db.Column(db.Integer, default=0)  # Days after enrollment
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    course = db.relationship('Course', backref='course_modules')
    
    def to_dict(self):
        return {
            'id': self.id,
            'course_id': self.course_id,
            'title': self.title,
            'description': self.description,
            'order_index': self.order_index,
            'total_lessons': self.total_lessons,
            'total_duration_minutes': self.total_duration_minutes,
            'unlock_after_days': self.unlock_after_days
        }


class Lesson(db.Model):
    """Individual lessons within modules"""
    __tablename__ = 'lessons'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    module_id = db.Column(db.Integer, db.ForeignKey('course_modules.id'), nullable=False)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    
    # Lesson Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Type
    lesson_type = db.Column(db.String(50), nullable=False)
    # video, text, quiz, assignment, download, live_session
    
    # Order
    order_index = db.Column(db.Integer, nullable=False)
    
    # Content
    content = db.Column(db.Text)  # For text lessons
    
    # Video
    video_url = db.Column(db.String(500))
    video_duration_seconds = db.Column(db.Integer)
    video_thumbnail_url = db.Column(db.String(500))
    video_provider = db.Column(db.String(50))  # native, youtube, vimeo
    video_provider_id = db.Column(db.String(255))
    
    # Files
    attachments = db.Column(db.JSON, default=[])
    # [{"name": "Workout Plan.pdf", "url": "...", "size": 1024000}]
    
    # Settings
    is_preview = db.Column(db.Boolean, default=False)  # Free preview
    is_required = db.Column(db.Boolean, default=True)
    can_download = db.Column(db.Boolean, default=False)
    
    # Drip
    unlock_after_days = db.Column(db.Integer, default=0)
    unlock_after_lesson_id = db.Column(db.Integer, db.ForeignKey('lessons.id'))
    
    # Stats
    total_views = db.Column(db.Integer, default=0)
    average_completion_time_seconds = db.Column(db.Integer)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    module = db.relationship('CourseModule', backref='module_lessons')
    course = db.relationship('Course', backref='course_lessons')
    unlock_after_lesson = db.relationship('Lesson', remote_side=[id], backref='lesson_unlocks')
    
    def to_dict(self):
        return {
            'id': self.id,
            'module_id': self.module_id,
            'course_id': self.course_id,
            'title': self.title,
            'description': self.description,
            'lesson_type': self.lesson_type,
            'order_index': self.order_index,
            'content': self.content,
            'video': {
                'url': self.video_url,
                'duration': self.video_duration_seconds,
                'thumbnail': self.video_thumbnail_url,
                'provider': self.video_provider
            } if self.lesson_type == 'video' else None,
            'attachments': self.attachments,
            'settings': {
                'is_preview': self.is_preview,
                'is_required': self.is_required,
                'can_download': self.can_download
            },
            'drip': {
                'unlock_after_days': self.unlock_after_days,
                'unlock_after_lesson_id': self.unlock_after_lesson_id
            },
            'stats': {
                'views': self.total_views,
                'avg_completion_time': self.average_completion_time_seconds
            }
        }


class CourseEnrollment(db.Model):
    """Student enrollment in courses"""
    __tablename__ = 'course_enrollments'
    
    id = db.Column(db.Integer, primary_key=True)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    student_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Enrollment Info
    enrollment_source = db.Column(db.String(50))  # purchase, gift, promo, admin
    
    # Payment
    payment_id = db.Column(db.Integer, db.ForeignKey('payments.id'))
    price_paid = db.Column(db.Float)
    currency = db.Column(db.String(3), default='USD')
    
    # Access
    access_until = db.Column(db.DateTime)  # If not lifetime
    
    # Progress
    progress_percentage = db.Column(db.Float, default=0)  # 0-100
    lessons_completed = db.Column(db.Integer, default=0)
    total_lessons = db.Column(db.Integer)
    
    # Time
    total_watch_time_seconds = db.Column(db.Integer, default=0)
    last_accessed_at = db.Column(db.DateTime)
    
    # Completion
    is_completed = db.Column(db.Boolean, default=False)
    completed_at = db.Column(db.DateTime)
    completion_time_days = db.Column(db.Integer)  # Days from enrollment to completion
    
    # Certificate
    certificate_issued = db.Column(db.Boolean, default=False)
    certificate_issued_at = db.Column(db.DateTime)
    certificate_id = db.Column(db.Integer)
    
    # Status
    status = db.Column(db.String(50), default='active')  # active, paused, expired, refunded
    
    # Review
    has_reviewed = db.Column(db.Boolean, default=False)
    
    # Timestamps
    enrolled_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    course = db.relationship('Course', backref='student_enrollments')
    student = db.relationship('User', backref='enrolled_courses')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('course_id', 'student_id', name='uq_course_student'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'course_id': self.course_id,
            'student_id': self.student_id,
            'enrollment_source': self.enrollment_source,
            'payment': {
                'amount': self.price_paid,
                'currency': self.currency
            },
            'progress': {
                'percentage': self.progress_percentage,
                'lessons_completed': self.lessons_completed,
                'total_lessons': self.total_lessons
            },
            'time': {
                'watch_time': self.total_watch_time_seconds,
                'last_accessed': self.last_accessed_at.isoformat() if self.last_accessed_at else None
            },
            'completion': {
                'is_completed': self.is_completed,
                'completed_at': self.completed_at.isoformat() if self.completed_at else None,
                'completion_days': self.completion_time_days
            },
            'certificate': {
                'issued': self.certificate_issued,
                'issued_at': self.certificate_issued_at.isoformat() if self.certificate_issued_at else None,
                'certificate_id': self.certificate_id
            },
            'status': self.status,
            'enrolled_at': self.enrolled_at.isoformat() if self.enrolled_at else None
        }


class LessonProgress(db.Model):
    """Student progress through individual lessons"""
    __tablename__ = 'lesson_progress'
    
    id = db.Column(db.Integer, primary_key=True)
    enrollment_id = db.Column(db.Integer, db.ForeignKey('course_enrollments.id'), nullable=False)
    lesson_id = db.Column(db.Integer, db.ForeignKey('lessons.id'), nullable=False)
    student_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Progress
    is_completed = db.Column(db.Boolean, default=False)
    completion_percentage = db.Column(db.Float, default=0)  # For videos
    
    # Video Progress
    last_position_seconds = db.Column(db.Integer, default=0)
    total_watch_time_seconds = db.Column(db.Integer, default=0)
    watch_count = db.Column(db.Integer, default=0)
    
    # Status
    is_unlocked = db.Column(db.Boolean, default=False)
    unlocked_at = db.Column(db.DateTime)
    
    # Timestamps
    started_at = db.Column(db.DateTime)
    completed_at = db.Column(db.DateTime)
    last_accessed_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    enrollment = db.relationship('CourseEnrollment', backref='progress_records')
    lesson = db.relationship('Lesson', backref='progress_records')
    student = db.relationship('User', backref='course_progress')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('enrollment_id', 'lesson_id', name='uq_enrollment_lesson'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'enrollment_id': self.enrollment_id,
            'lesson_id': self.lesson_id,
            'student_id': self.student_id,
            'progress': {
                'is_completed': self.is_completed,
                'percentage': self.completion_percentage,
                'last_position': self.last_position_seconds
            },
            'watch': {
                'total_time': self.total_watch_time_seconds,
                'count': self.watch_count
            },
            'is_unlocked': self.is_unlocked,
            'started_at': self.started_at.isoformat() if self.started_at else None,
            'completed_at': self.completed_at.isoformat() if self.completed_at else None,
            'last_accessed': self.last_accessed_at.isoformat() if self.last_accessed_at else None
        }
