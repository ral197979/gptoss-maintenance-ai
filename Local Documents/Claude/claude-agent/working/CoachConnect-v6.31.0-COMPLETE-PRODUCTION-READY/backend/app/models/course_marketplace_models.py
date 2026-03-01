"""
Course Marketplace Models - v6.18.0
Course discovery, categories, and marketplace features
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class CourseCategory(db.Model):
    """Course categories for organization"""
    __tablename__ = 'course_categories'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Category Info
    name = db.Column(db.String(255), unique=True, nullable=False)
    slug = db.Column(db.String(255), unique=True, nullable=False, index=True)
    description = db.Column(db.Text)
    
    # Hierarchy
    parent_category_id = db.Column(db.Integer, db.ForeignKey('course_categories.id'))
    
    # Display
    icon = db.Column(db.String(100))
    color = db.Column(db.String(7))  # Hex color
    display_order = db.Column(db.Integer, default=0)
    
    # Stats
    course_count = db.Column(db.Integer, default=0)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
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
            'parent_category_id': self.parent_category_id,
            'icon': self.icon,
            'color': self.color,
            'display_order': self.display_order,
            'course_count': self.course_count,
            'is_active': self.is_active
        }


class CourseSearch(db.Model):
    """Course search queries for analytics"""
    __tablename__ = 'course_searches'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Search Query
    search_query = db.Column(db.String(500), nullable=False, index=True)
    
    # Filters
    category_filter = db.Column(db.String(100))
    level_filter = db.Column(db.String(50))
    price_filter = db.Column(db.String(50))  # free, paid, under_50, etc
    
    # User
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Results
    results_count = db.Column(db.Integer)
    result_course_ids = db.Column(db.JSON, default=[])  # Top 20 results
    
    # Click Tracking
    clicked_course_id = db.Column(db.Integer, db.ForeignKey('courses.id'))
    clicked_position = db.Column(db.Integer)
    resulted_in_enrollment = db.Column(db.Boolean, default=False)
    
    # Timestamps
    searched_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    user = db.relationship('User', backref='course_searches')
    clicked_course = db.relationship('Course', backref='search_clicks')
    
    def to_dict(self):
        return {
            'id': self.id,
            'search_query': self.search_query,
            'filters': {
                'category': self.category_filter,
                'level': self.level_filter,
                'price': self.price_filter
            },
            'user_id': self.user_id,
            'results_count': self.results_count,
            'clicked': {
                'course_id': self.clicked_course_id,
                'position': self.clicked_position,
                'enrolled': self.resulted_in_enrollment
            },
            'searched_at': self.searched_at.isoformat() if self.searched_at else None
        }


class CourseView(db.Model):
    """Course page views for analytics"""
    __tablename__ = 'course_views'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    
    # Viewer
    viewer_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Request Info
    ip_address = db.Column(db.String(50))
    user_agent = db.Column(db.String(500))
    
    # Source
    referrer_url = db.Column(db.String(1000))
    source_type = db.Column(db.String(50))  # search, direct, social, email, recommendation
    utm_source = db.Column(db.String(255))
    utm_medium = db.Column(db.String(255))
    utm_campaign = db.Column(db.String(255))
    
    # Engagement
    time_on_page_seconds = db.Column(db.Integer)
    scrolled_percentage = db.Column(db.Integer)  # 0-100
    watched_promo_video = db.Column(db.Boolean, default=False)
    clicked_enroll = db.Column(db.Boolean, default=False)
    resulted_in_enrollment = db.Column(db.Boolean, default=False)
    
    # Timestamp
    viewed_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    course = db.relationship('Course', backref='views')
    viewer = db.relationship('User', backref='course_views')
    
    def to_dict(self):
        return {
            'id': self.id,
            'course_id': self.course_id,
            'viewer_id': self.viewer_id,
            'source': {
                'referrer': self.referrer_url,
                'type': self.source_type,
                'utm_source': self.utm_source,
                'utm_medium': self.utm_medium,
                'utm_campaign': self.utm_campaign
            },
            'engagement': {
                'time_on_page': self.time_on_page_seconds,
                'scrolled_percentage': self.scrolled_percentage,
                'watched_promo': self.watched_promo_video,
                'clicked_enroll': self.clicked_enroll,
                'enrolled': self.resulted_in_enrollment
            },
            'viewed_at': self.viewed_at.isoformat() if self.viewed_at else None
        }


class CourseCollection(db.Model):
    """Curated course collections"""
    __tablename__ = 'course_collections'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Collection Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    slug = db.Column(db.String(500), unique=True, nullable=False)
    
    # Curator
    created_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Appearance
    thumbnail_url = db.Column(db.String(500))
    banner_url = db.Column(db.String(500))
    
    # Courses
    course_ids = db.Column(db.JSON, default=[])
    course_count = db.Column(db.Integer, default=0)
    
    # Visibility
    is_public = db.Column(db.Boolean, default=True)
    is_featured = db.Column(db.Boolean, default=False)
    
    # Stats
    view_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    created_by = db.relationship('User', backref='course_collections')
    
    def to_dict(self):
        return {
            'id': self.id,
            'title': self.title,
            'description': self.description,
            'slug': self.slug,
            'created_by_id': self.created_by_id,
            'media': {
                'thumbnail': self.thumbnail_url,
                'banner': self.banner_url
            },
            'courses': {
                'ids': self.course_ids,
                'count': self.course_count
            },
            'is_public': self.is_public,
            'is_featured': self.is_featured,
            'view_count': self.view_count
        }


class CourseBundleSchema(db.Model):
    """Course bundles for package deals"""
    __tablename__ = 'course_bundles'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Bundle Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    slug = db.Column(db.String(500), unique=True, nullable=False)
    
    # Courses
    course_ids = db.Column(db.JSON, default=[], nullable=False)
    
    # Pricing
    individual_total_price = db.Column(db.Float, nullable=False)
    bundle_price = db.Column(db.Float, nullable=False)
    currency = db.Column(db.String(3), default='USD')
    discount_percentage = db.Column(db.Float)
    
    # Media
    thumbnail_url = db.Column(db.String(500))
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Stats
    total_sales = db.Column(db.Integer, default=0)
    total_revenue = db.Column(db.Float, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='course_bundles')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'title': self.title,
            'description': self.description,
            'slug': self.slug,
            'course_ids': self.course_ids,
            'pricing': {
                'individual_total': self.individual_total_price,
                'bundle_price': self.bundle_price,
                'currency': self.currency,
                'discount_percentage': self.discount_percentage,
                'savings': self.individual_total_price - self.bundle_price
            },
            'thumbnail': self.thumbnail_url,
            'is_active': self.is_active,
            'stats': {
                'sales': self.total_sales,
                'revenue': self.total_revenue
            }
        }


class CourseWishlist(db.Model):
    """User course wishlists"""
    __tablename__ = 'course_wishlists'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    
    # Notification
    notify_on_discount = db.Column(db.Boolean, default=True)
    notify_on_update = db.Column(db.Boolean, default=False)
    
    # Timestamp
    added_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='course_wishlist')
    course = db.relationship('Course', backref='wishlisted_by')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('user_id', 'course_id', name='uq_user_course_wishlist'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'course_id': self.course_id,
            'notifications': {
                'discount': self.notify_on_discount,
                'update': self.notify_on_update
            },
            'added_at': self.added_at.isoformat() if self.added_at else None
        }


class CoachingLead(db.Model):
    """Leads from course students for 1-on-1 coaching"""
    __tablename__ = 'coaching_leads'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    student_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Lead Info
    interest_level = db.Column(db.String(50))  # high, medium, low
    message = db.Column(db.Text)
    
    # Context
    lesson_id = db.Column(db.Integer, db.ForeignKey('lessons.id'))  # Where they clicked
    course_progress_percentage = db.Column(db.Float)
    
    # Status
    status = db.Column(db.String(50), default='new')
    # new, contacted, scheduled, converted, not_interested
    
    # Follow-up
    coach_contacted_at = db.Column(db.DateTime)
    coach_notes = db.Column(db.Text)
    converted_to_booking = db.Column(db.Boolean, default=False)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    
    # Timestamp
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    course = db.relationship('Course', backref='coaching_leads')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='received_coaching_leads')
    student = db.relationship('User', foreign_keys=[student_id], backref='coaching_inquiries')
    lesson = db.relationship('Lesson', backref='coaching_leads')
    booking = db.relationship('Booking', backref='lead_source_course')
    
    def to_dict(self):
        return {
            'id': self.id,
            'course_id': self.course_id,
            'coach_id': self.coach_id,
            'student_id': self.student_id,
            'interest_level': self.interest_level,
            'message': self.message,
            'context': {
                'lesson_id': self.lesson_id,
                'progress': self.course_progress_percentage
            },
            'status': self.status,
            'converted': self.converted_to_booking,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
