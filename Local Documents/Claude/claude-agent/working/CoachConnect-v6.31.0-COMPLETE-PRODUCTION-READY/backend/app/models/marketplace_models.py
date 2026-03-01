"""
Universal Marketplace Models
Version: 1.0.0

These models work for ANY marketplace type through configuration.
Terminology adapts based on marketplace_config settings.
"""

from datetime import datetime, timedelta
from typing import Optional, List
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy.dialects.postgresql import JSON, ARRAY
from werkzeug.security import generate_password_hash, check_password_hash
import enum

db = SQLAlchemy()


# ===== ENUMS =====

class UserRole(enum.Enum):
    """User roles in the marketplace"""
    CUSTOMER = "customer"
    PROVIDER = "provider"
    ADMIN = "admin"


class UserStatus(enum.Enum):
    """User account status"""
    ACTIVE = "active"
    INACTIVE = "inactive"
    SUSPENDED = "suspended"
    PENDING_VERIFICATION = "pending_verification"


class ListingStatus(enum.Enum):
    """Status of listings/services/products"""
    DRAFT = "draft"
    ACTIVE = "active"
    INACTIVE = "inactive"
    SUSPENDED = "suspended"
    DELETED = "deleted"


class TransactionStatus(enum.Enum):
    """Status of bookings/orders/transactions"""
    PENDING = "pending"
    CONFIRMED = "confirmed"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    REFUNDED = "refunded"
    DISPUTED = "disputed"


class PaymentStatus(enum.Enum):
    """Payment status"""
    PENDING = "pending"
    AUTHORIZED = "authorized"
    CAPTURED = "captured"
    FAILED = "failed"
    REFUNDED = "refunded"
    PARTIALLY_REFUNDED = "partially_refunded"


# ===== CORE MODELS =====

class User(db.Model):
    """Universal user model - works for customers, providers, and admins"""
    __tablename__ = 'users'
    __table_args__ = {'extend_existing': True}

    id = db.Column(db.Integer, primary_key=True)
    
    # MULTI-TENANT: Tenant isolation
    tenant_id = db.Column(db.Integer, db.ForeignKey('tenants.id'), nullable=False, index=True)
    
    # Basic Info
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    phone = db.Column(db.String(20))
    
    # Profile
    first_name = db.Column(db.String(100))
    last_name = db.Column(db.String(100))
    display_name = db.Column(db.String(200))
    avatar_url = db.Column(db.String(500))
    bio = db.Column(db.Text)
    
    # Role & Status
    role = db.Column(db.Enum(UserRole), nullable=False, default=UserRole.CUSTOMER)
    status = db.Column(db.Enum(UserStatus), nullable=False, default=UserStatus.ACTIVE)
    
    # Verification
    email_verified = db.Column(db.Boolean, default=False)
    phone_verified = db.Column(db.Boolean, default=False)
    identity_verified = db.Column(db.Boolean, default=False)
    background_check_completed = db.Column(db.Boolean, default=False)
    background_check_date = db.Column(db.DateTime)
    
    # Location
    address = db.Column(db.String(500))
    city = db.Column(db.String(100))
    state = db.Column(db.String(100))
    zip_code = db.Column(db.String(20))
    country = db.Column(db.String(100), default="USA")
    latitude = db.Column(db.Float)
    longitude = db.Column(db.Float)
    
    # Ratings & Stats
    average_rating = db.Column(db.Float, default=0.0)
    total_reviews = db.Column(db.Integer, default=0)
    total_transactions = db.Column(db.Integer, default=0)
    total_spent = db.Column(db.Float, default=0.0)  # For customers
    total_earned = db.Column(db.Float, default=0.0)  # For providers
    
    # Provider-specific fields
    is_provider = db.Column(db.Boolean, default=False)
    provider_type = db.Column(db.String(100))  # "individual", "company", "team"
    business_name = db.Column(db.String(200))
    business_license = db.Column(db.String(100))
    insurance_number = db.Column(db.String(100))
    tax_id = db.Column(db.String(100))
    
    # Preferences & Settings
    language = db.Column(db.String(10), default="en")
    currency = db.Column(db.String(3), default="USD")
    timezone = db.Column(db.String(50), default="America/New_York")
    notifications_enabled = db.Column(db.Boolean, default=True)
    marketing_emails_enabled = db.Column(db.Boolean, default=True)
    
    # Metadata
    extra_data = db.Column('metadata', JSON)  # Flexible field for marketplace-specific data
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    last_login_at = db.Column(db.DateTime)
    last_activity_at = db.Column(db.DateTime)
    
    # Relationships
    listings = db.relationship('Listing', backref='provider', lazy='dynamic', foreign_keys='Listing.provider_id')
    transactions_as_customer = db.relationship('Transaction', backref='customer', lazy='dynamic', foreign_keys='Transaction.customer_id')
    transactions_as_provider = db.relationship('Transaction', backref='provider', lazy='dynamic', foreign_keys='Transaction.provider_id')
    reviews_given = db.relationship('Review', backref='reviewer', lazy='dynamic', foreign_keys='Review.reviewer_id')
    reviews_received = db.relationship('Review', backref='reviewee', lazy='dynamic', foreign_keys='Review.reviewee_id')
    
    def set_password(self, password: str):
        """Hash and set password"""
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password: str) -> bool:
        """Verify password"""
        return check_password_hash(self.password_hash, password)
    
    def to_dict(self, include_sensitive=False):
        """Convert to dictionary"""
        data = {
            'id': self.id,
            'email': self.email if include_sensitive else None,
            'phone': self.phone if include_sensitive else None,
            'first_name': self.first_name,
            'last_name': self.last_name,
            'display_name': self.display_name,
            'avatar_url': self.avatar_url,
            'bio': self.bio,
            'role': self.role.value,
            'status': self.status.value,
            'email_verified': self.email_verified,
            'phone_verified': self.phone_verified,
            'identity_verified': self.identity_verified,
            'city': self.city,
            'state': self.state,
            'country': self.country,
            'average_rating': self.average_rating,
            'total_reviews': self.total_reviews,
            'total_transactions': self.total_transactions,
            'is_provider': self.is_provider,
            'business_name': self.business_name,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }
        return {k: v for k, v in data.items() if v is not None}


class Category(db.Model):
    """Categories for organizing listings"""
    __tablename__ = 'categories'
    __table_args__ = {'extend_existing': True}

    id = db.Column(db.Integer, primary_key=True)
    tenant_id = db.Column(db.Integer, db.ForeignKey('tenants.id'), nullable=False, index=True)
    name = db.Column(db.String(100), nullable=False)
    slug = db.Column(db.String(100), unique=True, nullable=False, index=True)
    description = db.Column(db.Text)
    icon = db.Column(db.String(100))  # Icon name or emoji
    image_url = db.Column(db.String(500))
    parent_id = db.Column(db.Integer, db.ForeignKey('categories.id'))
    sort_order = db.Column(db.Integer, default=0)
    is_active = db.Column(db.Boolean, default=True)
    extra_data = db.Column('metadata', JSON)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    subcategories = db.relationship('Category', backref=db.backref('parent', remote_side=[id]))
    listings = db.relationship('Listing', backref='category', lazy='dynamic')
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'slug': self.slug,
            'description': self.description,
            'icon': self.icon,
            'image_url': self.image_url,
            'parent_id': self.parent_id,
            'sort_order': self.sort_order,
        }


class Listing(db.Model):
    """Universal listing model - adapts to services, products, rentals, gigs, etc."""
    __tablename__ = 'listings'
    __table_args__ = {'extend_existing': True}

    id = db.Column(db.Integer, primary_key=True)

    # MULTI-TENANT: Tenant isolation
    tenant_id = db.Column(db.Integer, db.ForeignKey('tenants.id'), nullable=False, index=True)
    
    # Basic Info
    title = db.Column(db.String(200), nullable=False)
    slug = db.Column(db.String(200), unique=True, index=True)
    description = db.Column(db.Text, nullable=False)
    short_description = db.Column(db.String(500))
    
    # Provider
    provider_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Categorization
    category_id = db.Column(db.Integer, db.ForeignKey('categories.id'), index=True)
    tags = db.Column(ARRAY(db.String), default=[])
    
    # Pricing
    price = db.Column(db.Float)  # Base price
    price_type = db.Column(db.String(20))  # "fixed", "hourly", "daily", "negotiable"
    currency = db.Column(db.String(3), default="USD")
    min_price = db.Column(db.Float)
    max_price = db.Column(db.Float)
    
    # Availability
    status = db.Column(db.Enum(ListingStatus), default=ListingStatus.DRAFT)
    is_available = db.Column(db.Boolean, default=True)
    min_booking_duration = db.Column(db.Integer)  # Minutes
    max_booking_duration = db.Column(db.Integer)  # Minutes
    instant_booking_enabled = db.Column(db.Boolean, default=False)
    
    # Location (for location-based services)
    service_location = db.Column(db.String(500))
    service_radius_miles = db.Column(db.Integer)
    latitude = db.Column(db.Float)
    longitude = db.Column(db.Float)
    
    # Media
    images = db.Column(ARRAY(db.String), default=[])
    videos = db.Column(ARRAY(db.String), default=[])
    primary_image = db.Column(db.String(500))
    
    # Stats & Performance
    views_count = db.Column(db.Integer, default=0)
    favorites_count = db.Column(db.Integer, default=0)
    bookings_count = db.Column(db.Integer, default=0)
    average_rating = db.Column(db.Float, default=0.0)
    total_reviews = db.Column(db.Integer, default=0)
    total_revenue = db.Column(db.Float, default=0.0)
    
    # SEO & Discovery
    is_featured = db.Column(db.Boolean, default=False)
    is_promoted = db.Column(db.Boolean, default=False)
    promoted_until = db.Column(db.DateTime)
    search_keywords = db.Column(ARRAY(db.String), default=[])
    
    # Marketplace-specific data
    requirements = db.Column(JSON)  # What customer needs to provide
    inclusions = db.Column(JSON)  # What's included in the service
    exclusions = db.Column(JSON)  # What's not included
    faq = db.Column(JSON)  # Frequently asked questions
    cancellation_policy = db.Column(db.Text)
    extra_data = db.Column('metadata', JSON)  # Flexible field for custom data
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    published_at = db.Column(db.DateTime)
    
    # Relationships
    transactions = db.relationship('Transaction', backref='listing', lazy='dynamic')
    reviews = db.relationship('Review', backref='listing', lazy='dynamic')
    
    def to_dict(self, include_provider=False):
        data = {
            'id': self.id,
            'title': self.title,
            'slug': self.slug,
            'description': self.description,
            'short_description': self.short_description,
            'provider_id': self.provider_id,
            'category_id': self.category_id,
            'tags': self.tags,
            'price': self.price,
            'price_type': self.price_type,
            'currency': self.currency,
            'status': self.status.value,
            'is_available': self.is_available,
            'instant_booking_enabled': self.instant_booking_enabled,
            'service_location': self.service_location,
            'images': self.images,
            'primary_image': self.primary_image,
            'average_rating': self.average_rating,
            'total_reviews': self.total_reviews,
            'is_featured': self.is_featured,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }
        
        if include_provider and self.provider:
            data['provider'] = self.provider.to_dict()
        
        return data


class Transaction(db.Model):
    """Universal transaction model - bookings, orders, purchases, hires"""
    __tablename__ = 'transactions'
    __table_args__ = {'extend_existing': True}

    id = db.Column(db.Integer, primary_key=True)
    transaction_number = db.Column(db.String(50), unique=True, nullable=False, index=True)
    
    # MULTI-TENANT: Tenant isolation
    tenant_id = db.Column(db.Integer, db.ForeignKey('tenants.id'), nullable=False, index=True)
    
    # Parties
    customer_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    provider_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    listing_id = db.Column(db.Integer, db.ForeignKey('listings.id'), index=True)
    
    # Status
    status = db.Column(db.Enum(TransactionStatus), default=TransactionStatus.PENDING)
    
    # Scheduling (for services/rentals)
    scheduled_date = db.Column(db.Date)
    scheduled_time = db.Column(db.Time)
    scheduled_datetime = db.Column(db.DateTime)
    duration_minutes = db.Column(db.Integer)
    end_datetime = db.Column(db.DateTime)
    
    # Location
    service_address = db.Column(db.String(500))
    service_city = db.Column(db.String(100))
    service_state = db.Column(db.String(100))
    service_zip = db.Column(db.String(20))
    latitude = db.Column(db.Float)
    longitude = db.Column(db.Float)
    
    # Pricing
    subtotal = db.Column(db.Float, nullable=False)
    platform_fee = db.Column(db.Float, default=0.0)
    service_fee = db.Column(db.Float, default=0.0)
    tax = db.Column(db.Float, default=0.0)
    tip = db.Column(db.Float, default=0.0)
    total = db.Column(db.Float, nullable=False)
    currency = db.Column(db.String(3), default="USD")
    
    # Payment
    payment_status = db.Column(db.Enum(PaymentStatus), default=PaymentStatus.PENDING)
    payment_method = db.Column(db.String(50))
    payment_intent_id = db.Column(db.String(100))  # Stripe/payment gateway ID
    paid_at = db.Column(db.DateTime)
    
    # Provider Payout
    provider_payout = db.Column(db.Float)
    provider_paid = db.Column(db.Boolean, default=False)
    provider_paid_at = db.Column(db.DateTime)
    
    # Details
    customer_notes = db.Column(db.Text)
    provider_notes = db.Column(db.Text)
    special_requirements = db.Column(JSON)
    
    # Completion
    started_at = db.Column(db.DateTime)
    completed_at = db.Column(db.DateTime)
    cancelled_at = db.Column(db.DateTime)
    cancellation_reason = db.Column(db.Text)
    cancelled_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Refund
    refund_amount = db.Column(db.Float, default=0.0)
    refund_status = db.Column(db.String(50))
    refund_reason = db.Column(db.Text)
    refunded_at = db.Column(db.DateTime)
    
    # Metadata
    extra_data = db.Column('metadata', JSON)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    review = db.relationship('Review', backref='transaction', uselist=False)
    
    def to_dict(self, include_users=False):
        data = {
            'id': self.id,
            'transaction_number': self.transaction_number,
            'customer_id': self.customer_id,
            'provider_id': self.provider_id,
            'listing_id': self.listing_id,
            'status': self.status.value,
            'scheduled_datetime': self.scheduled_datetime.isoformat() if self.scheduled_datetime else None,
            'duration_minutes': self.duration_minutes,
            'service_address': self.service_address,
            'subtotal': self.subtotal,
            'platform_fee': self.platform_fee,
            'total': self.total,
            'currency': self.currency,
            'payment_status': self.payment_status.value,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }
        
        if include_users:
            if self.customer:
                data['customer'] = self.customer.to_dict()
            if self.provider:
                data['provider'] = self.provider.to_dict()
        
        return data


class Review(db.Model):
    """Universal review/rating system"""
    __tablename__ = 'reviews'
    __table_args__ = {'extend_existing': True}

    id = db.Column(db.Integer, primary_key=True)
    tenant_id = db.Column(db.Integer, db.ForeignKey('tenants.id'), nullable=False, index=True)
    
    # Parties
    reviewer_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    reviewee_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    listing_id = db.Column(db.Integer, db.ForeignKey('listings.id'))
    transaction_id = db.Column(db.Integer, db.ForeignKey('transactions.id'))
    
    # Rating & Content
    rating = db.Column(db.Integer, nullable=False)  # 1-5 stars
    review_text = db.Column(db.Text)
    review_title = db.Column(db.String(200))
    
    # Categories (optional detailed ratings)
    communication_rating = db.Column(db.Integer)
    quality_rating = db.Column(db.Integer)
    timeliness_rating = db.Column(db.Integer)
    professionalism_rating = db.Column(db.Integer)
    
    # Status
    is_verified = db.Column(db.Boolean, default=False)
    is_published = db.Column(db.Boolean, default=True)
    is_featured = db.Column(db.Boolean, default=False)
    
    # Response
    provider_response = db.Column(db.Text)
    provider_responded_at = db.Column(db.DateTime)
    
    # Engagement
    helpful_count = db.Column(db.Integer, default=0)
    
    # Metadata
    extra_data = db.Column('metadata', JSON)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def to_dict(self, include_users=False):
        data = {
            'id': self.id,
            'reviewer_id': self.reviewer_id,
            'reviewee_id': self.reviewee_id,
            'listing_id': self.listing_id,
            'transaction_id': self.transaction_id,
            'rating': self.rating,
            'review_text': self.review_text,
            'review_title': self.review_title,
            'is_verified': self.is_verified,
            'provider_response': self.provider_response,
            'helpful_count': self.helpful_count,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }
        
        if include_users and self.reviewer:
            data['reviewer'] = self.reviewer.to_dict()
        
        return data


class ReviewHelpful(db.Model):
    """Track which users marked reviews as helpful (prevents duplicates)"""
    __tablename__ = 'review_helpful'

    id = db.Column(db.Integer, primary_key=True)
    review_id = db.Column(db.Integer, db.ForeignKey('reviews.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    __table_args__ = (
        db.UniqueConstraint('review_id', 'user_id', name='unique_review_helpful'),
        {'extend_existing': True},
    )


class Message(db.Model):
    """Messaging system for customer-provider communication"""
    __tablename__ = 'messages'
    __table_args__ = {'extend_existing': True}

    id = db.Column(db.Integer, primary_key=True)
    tenant_id = db.Column(db.Integer, db.ForeignKey('tenants.id'), nullable=False, index=True)
    conversation_id = db.Column(db.String(100), index=True)
    
    # Parties
    sender_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    receiver_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Content
    message_text = db.Column(db.Text, nullable=False)
    attachments = db.Column(ARRAY(db.String), default=[])
    
    # Related
    transaction_id = db.Column(db.Integer, db.ForeignKey('transactions.id'))
    listing_id = db.Column(db.Integer, db.ForeignKey('listings.id'))
    
    # Status
    is_read = db.Column(db.Boolean, default=False)
    read_at = db.Column(db.DateTime)
    
    # Metadata
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    sender = db.relationship('User', foreign_keys=[sender_id])
    receiver = db.relationship('User', foreign_keys=[receiver_id])
    
    def to_dict(self):
        return {
            'id': self.id,
            'conversation_id': self.conversation_id,
            'sender_id': self.sender_id,
            'receiver_id': self.receiver_id,
            'message_text': self.message_text,
            'attachments': self.attachments,
            'is_read': self.is_read,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }


class Favorite(db.Model):
    """User favorites/wishlist"""
    __tablename__ = 'favorites'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    listing_id = db.Column(db.Integer, db.ForeignKey('listings.id'), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    __table_args__ = (
        db.UniqueConstraint('user_id', 'listing_id', name='unique_user_favorite'),
        {'extend_existing': True},
    )


# Alias for backward compatibility - many routes import Booking
Booking = Transaction
