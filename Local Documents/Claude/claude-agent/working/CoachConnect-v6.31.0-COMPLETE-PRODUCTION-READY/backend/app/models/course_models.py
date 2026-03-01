"""
Course & Curriculum Models - v6.18.0
Courses, modules, lessons, and curriculum structure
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
    category = db.Column(db.String(100))  # fitness, sports, wellness, business, life
    subcategory = db.Column(db.String(100))  # soccer, golf, tennis, yoga, nutrition
    
    # Level
    level = db.Column(db.String(50))  # beginner, intermediate, advanced, all_levels
    
    # Media
    thumbnail_url = db.Column(db.String(500))
    promo_video_url = db.Column(db.String(500))
    
    # Pricing
    price = db.Column(db.Float, default=0)
    currency = db.Column(db.String(3), default='USD')
    is_free = db.Column(db.Boolean, default=False)
    
    # Course Structure
    total_modules = db.Column(db.Integer, default=0)
    total_lessons = db.Column(db.Integer, default=0)
    total_duration_minutes = db.Column(db.Integer, default=0)
    
    # Content
    learning_objectives = db.Column(db.JSON, default=[])
    # ["Master the proper golf swing", "Reduce your handicap by 5 strokes"]
    
    requirements = db.Column(db.JSON, default=[])
    # ["Basic golf knowledge", "Access to driving range"]
    
    target_audience = db.Column(db.JSON, default=[])
    # ["Amateur golfers", "High handicappers looking to improve"]
    
    # Features
    includes = db.Column(db.JSON, default=[])
    # ["36 HD video lessons", "Downloadable drills PDF", "Certificate of completion"]
    
    # Content Delivery
    drip_enabled = db.Column(db.Boolean, default=False)
    drip_schedule = db.Column(db.String(50))  # daily, weekly, custom
    drip_interval_days = db.Column(db.Integer)
    
    # Access
    lifetime_access = db.Column(db.Boolean, default=True)
    access_duration_days = db.Column(db.Integer)  # If not lifetime
    
    # Completion
    completion_certificate = db.Column(db.Boolean, default=True)
    certificate_template_id = db.Column(db.Integer)
    
    # Status
    status = db.Column(db.String(50), default='draft')
    # draft, published, archived, private
    
    # Publishing
    published_at = db.Column(db.DateTime)
    last_updated_at = db.Column(db.DateTime)
    
    # Stats
    total_enrollments = db.Column(db.Integer, default=0)
    total_completions = db.Column(db.Integer, default=0)
    average_rating = db.Column(db.Float, default=0)
    total_reviews = db.Column(db.Integer, default=0)
    total_revenue = db.Column(db.Float, default=0)
    
    # SEO
    slug = db.Column(db.String(500), unique=True, index=True)
    meta_title = db.Column(db.String(255))
    meta_description = db.Column(db.String(500))
    keywords = db.Column(db.JSON, default=[])
    
    # Settings
    allow_reviews = db.Column(db.Boolean, default=True)
    allow_questions = db.Column(db.Boolean, default=True)
    show_progress = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='courses')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'title': self.title,
            'subtitle': self.subtitle,
            'description': self.description,
            'category': self.category,
            'subcategory': self.subcategory,
            'level': self.level,
            'media': {
                'thumbnail': self.thumbnail_url,
                'promo_video': self.promo_video_url
            },
            'pricing': {
                'price': self.price,
                'currency': self.currency,
                'is_free': self.is_free
            },
            'structure': {
                'modules': self.total_modules,
                'lessons': self.total_lessons,
                'duration_minutes': self.total_duration_minutes
            },
            'content': {
                'objectives': self.learning_objectives,
                'requirements': self.requirements,
                'audience': self.target_audience,
                'includes': self.includes
            },
            'delivery': {
                'drip_enabled': self.drip_enabled,
                'drip_schedule': self.drip_schedule,
                'drip_interval_days': self.drip_interval_days
            },
            'access': {
                'lifetime': self.lifetime_access,
                'duration_days': self.access_duration_days
            },
            'certificate': self.completion_certificate,
            'status': self.status,
            'stats': {
                'enrollments': self.total_enrollments,
                'completions': self.total_completions,
                'rating': self.average_rating,
                'reviews': self.total_reviews,
                'revenue': self.total_revenue
            },
            'slug': self.slug,
            'published_at': self.published_at.isoformat() if self.published_at else None
        }


class CourseModule(db.Model):
    """Course modules (chapters/sections)"""
    __tablename__ = 'course_modules'
    
    id = db.Column(db.Integer, primary_key=True)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    
    # Module Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Order
    display_order = db.Column(db.Integer, nullable=False)
    
    # Stats
    total_lessons = db.Column(db.Integer, default=0)
    total_duration_minutes = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    course = db.relationship('Course', backref='modules')
    
    # Unique constraint
    __table_args__ = (
        db.Index('idx_course_module_order', 'course_id', 'display_order'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'course_id': self.course_id,
            'title': self.title,
            'description': self.description,
            'display_order': self.display_order,
            'stats': {
                'lessons': self.total_lessons,
                'duration_minutes': self.total_duration_minutes
            }
        }


class Lesson(db.Model):
    """Individual lessons within modules"""
    __tablename__ = 'lessons'
    
    id = db.Column(db.Integer, primary_key=True)
    module_id = db.Column(db.Integer, db.ForeignKey('course_modules.id'), nullable=False)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    
    # Lesson Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Content Type
    content_type = db.Column(db.String(50), nullable=False)
    # video, article, pdf, quiz, assignment, live_session
    
    # Order
    display_order = db.Column(db.Integer, nullable=False)
    
    # Video Content
    video_url = db.Column(db.String(500))
    video_duration_seconds = db.Column(db.Integer)
    video_thumbnail_url = db.Column(db.String(500))
    video_provider = db.Column(db.String(50))  # vimeo, youtube, cloudflare, s3
    video_embed_code = db.Column(db.Text)
    
    # Text Content
    article_content = db.Column(db.Text)  # Rich text / HTML
    
    # File Content
    file_url = db.Column(db.String(500))
    file_name = db.Column(db.String(255))
    file_size_bytes = db.Column(db.Integer)
    file_type = db.Column(db.String(50))  # pdf, docx, xlsx, zip
    
    # Quiz
    quiz_id = db.Column(db.Integer, db.ForeignKey('quizzes.id'))
    
    # Settings
    is_preview = db.Column(db.Boolean, default=False)  # Free preview lesson
    is_required = db.Column(db.Boolean, default=True)
    allow_comments = db.Column(db.Boolean, default=True)
    allow_downloads = db.Column(db.Boolean, default=True)
    
    # Resources
    downloadable_resources = db.Column(db.JSON, default=[])
    # [{"name": "Drill sheet", "url": "...", "type": "pdf"}]
    
    # Completion
    estimated_time_minutes = db.Column(db.Integer)
    
    # Status
    is_published = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    module = db.relationship('CourseModule', backref='lessons')
    course = db.relationship('Course', backref='lessons')
    
    # Index
    __table_args__ = (
        db.Index('idx_module_lesson_order', 'module_id', 'display_order'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        data = {
            'id': self.id,
            'module_id': self.module_id,
            'course_id': self.course_id,
            'title': self.title,
            'description': self.description,
            'content_type': self.content_type,
            'display_order': self.display_order,
            'is_preview': self.is_preview,
            'is_required': self.is_required,
            'estimated_time_minutes': self.estimated_time_minutes,
            'is_published': self.is_published
        }
        
        if self.content_type == 'video':
            data['video'] = {
                'url': self.video_url,
                'duration_seconds': self.video_duration_seconds,
                'thumbnail': self.video_thumbnail_url,
                'provider': self.video_provider
            }
        elif self.content_type == 'article':
            data['article'] = {
                'content': self.article_content
            }
        elif self.content_type in ['pdf', 'file']:
            data['file'] = {
                'url': self.file_url,
                'name': self.file_name,
                'size_bytes': self.file_size_bytes,
                'type': self.file_type
            }
        elif self.content_type == 'quiz':
            data['quiz_id'] = self.quiz_id
        
        data['resources'] = self.downloadable_resources
        
        return data


class ContentLibrary(db.Model):
    """Reusable content modules"""
    __tablename__ = 'content_library'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Content Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Type
    content_type = db.Column(db.String(50), nullable=False)
    # video, article, pdf, quiz, worksheet, drill, exercise
    
    # Category
    category = db.Column(db.String(100))
    tags = db.Column(db.JSON, default=[])
    
    # Content
    video_url = db.Column(db.String(500))
    video_duration_seconds = db.Column(db.Integer)
    article_content = db.Column(db.Text)
    file_url = db.Column(db.String(500))
    file_name = db.Column(db.String(255))
    
    # Metadata
    thumbnail_url = db.Column(db.String(500))
    
    # Usage
    times_used = db.Column(db.Integer, default=0)
    used_in_courses = db.Column(db.JSON, default=[])  # Course IDs
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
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
            'thumbnail': self.thumbnail_url,
            'usage': {
                'times_used': self.times_used,
                'used_in_courses': self.used_in_courses
            },
            'is_active': self.is_active,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
