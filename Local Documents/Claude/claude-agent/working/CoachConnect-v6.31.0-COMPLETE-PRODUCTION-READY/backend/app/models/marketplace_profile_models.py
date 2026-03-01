"""
Marketplace Profile Models - v6.14.0
Public coach profiles, portfolios, and media for marketplace discovery
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class CoachProfile(db.Model):
    """Public coach profile for marketplace"""
    __tablename__ = 'coach_profiles'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, unique=True)
    
    # Visibility
    is_public = db.Column(db.Boolean, default=True)
    is_accepting_clients = db.Column(db.Boolean, default=True)
    
    # Profile Content
    headline = db.Column(db.String(255))  # "Transform Your Life in 90 Days"
    bio = db.Column(db.Text)  # Extended bio
    tagline = db.Column(db.String(255))  # Short description
    
    # Expertise
    specializations = db.Column(JSON, default=[])  # ["weight loss", "strength training", "nutrition"]
    coaching_style = db.Column(db.String(100))  # supportive, direct, holistic, analytical
    target_audience = db.Column(JSON, default=[])  # ["busy professionals", "new moms", "athletes"]
    
    # Experience
    years_experience = db.Column(db.Integer)
    total_clients_coached = db.Column(db.Integer, default=0)
    success_rate_percentage = db.Column(db.Float)
    
    # Credentials
    certifications = db.Column(JSON, default=[])
    # [{"name": "NASM CPT", "issuer": "NASM", "year": 2020, "verified": true}]
    education = db.Column(JSON, default=[])
    # [{"degree": "BS Exercise Science", "school": "UCLA", "year": 2018}]
    
    # Media
    profile_photo_url = db.Column(db.String(500))
    cover_photo_url = db.Column(db.String(500))
    intro_video_url = db.Column(db.String(500))
    
    # Location
    city = db.Column(db.String(255))
    state = db.Column(db.String(100))
    country = db.Column(db.String(100))
    timezone = db.Column(db.String(50))
    offers_online = db.Column(db.Boolean, default=True)
    offers_in_person = db.Column(db.Boolean, default=False)
    service_radius_miles = db.Column(db.Integer)  # For in-person
    
    # Pricing
    starting_price = db.Column(db.Float)
    price_currency = db.Column(db.String(3), default='USD')
    pricing_model = db.Column(db.String(50))  # per_session, monthly, package
    offers_free_consultation = db.Column(db.Boolean, default=False)
    
    # Availability
    typical_response_time_hours = db.Column(db.Integer)
    available_days = db.Column(JSON, default=[])  # ["monday", "wednesday", "friday"]
    available_times = db.Column(JSON, default=[])  # ["morning", "afternoon", "evening"]
    
    # Stats
    total_reviews = db.Column(db.Integer, default=0)
    average_rating = db.Column(db.Float, default=0)
    profile_views = db.Column(db.Integer, default=0)
    profile_clicks = db.Column(db.Integer, default=0)
    
    # SEO
    slug = db.Column(db.String(255), unique=True, index=True)  # john-smith-fitness-coach
    meta_title = db.Column(db.String(255))
    meta_description = db.Column(db.String(500))
    keywords = db.Column(JSON, default=[])
    
    # Featured
    is_featured = db.Column(db.Boolean, default=False)
    featured_until = db.Column(db.DateTime)
    featured_placement = db.Column(db.Integer)  # 1 = top spot
    
    # Verification
    is_verified = db.Column(db.Boolean, default=False)
    verification_level = db.Column(db.String(50))  # basic, enhanced, premium
    
    # Rankings
    marketplace_score = db.Column(db.Float, default=0)  # 0-100 algorithm score
    popularity_score = db.Column(db.Float, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    published_at = db.Column(db.DateTime)
    
    # Relationships
    coach = db.relationship('User', backref='marketplace_profile')
    
    def to_dict(self, include_private=False):
        data = {
            'id': self.id,
            'coach_id': self.coach_id,
            'slug': self.slug,
            'headline': self.headline,
            'bio': self.bio,
            'tagline': self.tagline,
            'expertise': {
                'specializations': self.specializations,
                'coaching_style': self.coaching_style,
                'target_audience': self.target_audience
            },
            'experience': {
                'years': self.years_experience,
                'clients_coached': self.total_clients_coached,
                'success_rate': self.success_rate_percentage
            },
            'credentials': {
                'certifications': self.certifications,
                'education': self.education
            },
            'media': {
                'profile_photo': self.profile_photo_url,
                'cover_photo': self.cover_photo_url,
                'intro_video': self.intro_video_url
            },
            'location': {
                'city': self.city,
                'state': self.state,
                'country': self.country,
                'timezone': self.timezone,
                'offers_online': self.offers_online,
                'offers_in_person': self.offers_in_person,
                'service_radius_miles': self.service_radius_miles
            },
            'pricing': {
                'starting_price': self.starting_price,
                'currency': self.price_currency,
                'model': self.pricing_model,
                'free_consultation': self.offers_free_consultation
            },
            'availability': {
                'response_time_hours': self.typical_response_time_hours,
                'days': self.available_days,
                'times': self.available_times
            },
            'stats': {
                'total_reviews': self.total_reviews,
                'average_rating': self.average_rating,
                'profile_views': self.profile_views
            },
            'is_verified': self.is_verified,
            'verification_level': self.verification_level,
            'is_featured': self.is_featured,
            'marketplace_score': self.marketplace_score
        }
        
        if include_private:
            data['is_accepting_clients'] = self.is_accepting_clients
            data['profile_clicks'] = self.profile_clicks
            data['seo'] = {
                'meta_title': self.meta_title,
                'meta_description': self.meta_description,
                'keywords': self.keywords
            }
        
        return data


class CoachPortfolioItem(db.Model):
    """Portfolio items showcasing coach's work"""
    __tablename__ = 'coach_portfolio_items'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Item Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    item_type = db.Column(db.String(50), nullable=False)  # success_story, transformation, video, article, certification
    
    # Media
    media_url = db.Column(db.String(500))
    media_type = db.Column(db.String(50))  # image, video, document
    thumbnail_url = db.Column(db.String(500))
    
    # Success Story Details
    client_name = db.Column(db.String(255))  # "Sarah M." (anonymized)
    client_photo_url = db.Column(db.String(500))
    before_photo_url = db.Column(db.String(500))
    after_photo_url = db.Column(db.String(500))
    timeframe_weeks = db.Column(db.Integer)
    results_achieved = db.Column(JSON, default=[])  # ["Lost 30 lbs", "Ran first 5K"]
    client_testimonial = db.Column(db.Text)
    
    # Display
    display_order = db.Column(db.Integer, default=0)
    is_featured = db.Column(db.Boolean, default=False)
    is_visible = db.Column(db.Boolean, default=True)
    
    # Engagement
    view_count = db.Column(db.Integer, default=0)
    like_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='portfolio_items')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'title': self.title,
            'description': self.description,
            'item_type': self.item_type,
            'media': {
                'url': self.media_url,
                'type': self.media_type,
                'thumbnail': self.thumbnail_url
            },
            'success_story': {
                'client_name': self.client_name,
                'client_photo': self.client_photo_url,
                'before_photo': self.before_photo_url,
                'after_photo': self.after_photo_url,
                'timeframe_weeks': self.timeframe_weeks,
                'results': self.results_achieved,
                'testimonial': self.client_testimonial
            } if self.item_type == 'success_story' else None,
            'display_order': self.display_order,
            'is_featured': self.is_featured,
            'engagement': {
                'views': self.view_count,
                'likes': self.like_count
            },
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class CoachSpecialty(db.Model):
    """Coach specialty tags for discovery"""
    __tablename__ = 'coach_specialties'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Specialty Info
    name = db.Column(db.String(100), unique=True, nullable=False)
    category = db.Column(db.String(100))  # fitness, wellness, business, life, sports
    display_name = db.Column(db.String(100))
    description = db.Column(db.Text)
    
    # SEO
    slug = db.Column(db.String(100), unique=True, index=True)
    
    # Stats
    coach_count = db.Column(db.Integer, default=0)
    search_count = db.Column(db.Integer, default=0)
    
    # Display
    icon = db.Column(db.String(50))
    color = db.Column(db.String(7))  # Hex color
    is_featured = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'category': self.category,
            'display_name': self.display_name,
            'description': self.description,
            'slug': self.slug,
            'coach_count': self.coach_count,
            'icon': self.icon,
            'color': self.color,
            'is_featured': self.is_featured
        }


class CoachAvailability(db.Model):
    """Real-time availability for instant booking"""
    __tablename__ = 'coach_availability'
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Time Slot
    date = db.Column(db.Date, nullable=False, index=True)
    start_time = db.Column(db.Time, nullable=False)
    end_time = db.Column(db.Time, nullable=False)
    timezone = db.Column(db.String(50), default='UTC')
    
    # Status
    is_available = db.Column(db.Boolean, default=True)
    is_booked = db.Column(db.Boolean, default=False)
    is_blocked = db.Column(db.Boolean, default=False)
    
    # Session Info
    session_type = db.Column(db.String(100))  # discovery, full_session, quick_check
    duration_minutes = db.Column(db.Integer)
    price = db.Column(db.Float)
    
    # Booking
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='availability_slots')
    booking = db.relationship('Booking', backref='availability_slot')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('coach_id', 'date', 'start_time', name='uq_coach_datetime'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'date': self.date.isoformat() if self.date else None,
            'start_time': self.start_time.isoformat() if self.start_time else None,
            'end_time': self.end_time.isoformat() if self.end_time else None,
            'timezone': self.timezone,
            'is_available': self.is_available and not self.is_booked and not self.is_blocked,
            'session_type': self.session_type,
            'duration_minutes': self.duration_minutes,
            'price': self.price
        }
