"""
Marketplace Discovery Models - v6.14.0
Featured listings, search analytics, and instant booking leads
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class FeaturedListing(db.Model):
    """Premium featured coach listings"""
    __tablename__ = 'featured_listings'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Listing Type
    listing_type = db.Column(db.String(50), nullable=False)  # top_banner, category_featured, search_boost, homepage
    
    # Placement
    placement_area = db.Column(db.String(100))  # "homepage_top", "fitness_category", "search_results"
    position = db.Column(db.Integer)  # Position within area
    
    # Duration
    start_date = db.Column(db.DateTime, nullable=False)
    end_date = db.Column(db.DateTime, nullable=False)
    
    # Pricing
    price_paid = db.Column(db.Float)
    currency = db.Column(db.String(3), default='USD')
    billing_period = db.Column(db.String(50))  # daily, weekly, monthly
    
    # Performance
    impressions = db.Column(db.Integer, default=0)
    clicks = db.Column(db.Integer, default=0)
    click_through_rate = db.Column(db.Float, default=0)
    conversions = db.Column(db.Integer, default=0)  # Bookings from this listing
    conversion_rate = db.Column(db.Float, default=0)
    
    # Status
    status = db.Column(db.String(50), default='active')  # active, paused, completed, cancelled
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='featured_listings')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'listing_type': self.listing_type,
            'placement': {
                'area': self.placement_area,
                'position': self.position
            },
            'duration': {
                'start': self.start_date.isoformat() if self.start_date else None,
                'end': self.end_date.isoformat() if self.end_date else None
            },
            'pricing': {
                'price': self.price_paid,
                'currency': self.currency,
                'billing_period': self.billing_period
            },
            'performance': {
                'impressions': self.impressions,
                'clicks': self.clicks,
                'ctr': self.click_through_rate,
                'conversions': self.conversions,
                'conversion_rate': self.conversion_rate
            },
            'status': self.status
        }


class MarketplaceSearch(db.Model):
    """Search queries and analytics"""
    __tablename__ = 'marketplace_searches'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Search Query
    search_query = db.Column(db.String(500), index=True)
    filters = db.Column(JSON, default={})
    # Example: {"specialty": "fitness", "location": "New York", "price_max": 100}
    
    # User Info
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))  # Null if anonymous
    ip_address = db.Column(db.String(50))
    user_agent = db.Column(db.String(500))
    
    # Results
    results_count = db.Column(db.Integer, default=0)
    result_coach_ids = db.Column(JSON, default=[])  # Top 20 coaches shown
    
    # Interaction
    clicked_coach_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    clicked_position = db.Column(db.Integer)  # Position in results
    
    # Conversion
    resulted_in_booking = db.Column(db.Boolean, default=False)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    
    # Timestamps
    searched_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    user = db.relationship('User', foreign_keys=[user_id], backref='marketplace_searches')
    clicked_coach = db.relationship('User', foreign_keys=[clicked_coach_id], backref='search_clicks')
    booking = db.relationship('Booking', backref='originating_search')
    
    def to_dict(self):
        return {
            'id': self.id,
            'search_query': self.search_query,
            'filters': self.filters,
            'results_count': self.results_count,
            'clicked_coach_id': self.clicked_coach_id,
            'clicked_position': self.clicked_position,
            'resulted_in_booking': self.resulted_in_booking,
            'searched_at': self.searched_at.isoformat() if self.searched_at else None
        }


class CoachProfileView(db.Model):
    """Profile view analytics"""
    __tablename__ = 'coach_profile_views'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Viewer
    viewer_id = db.Column(db.Integer, db.ForeignKey('users.id'))  # Null if anonymous
    ip_address = db.Column(db.String(50))
    user_agent = db.Column(db.String(500))
    
    # Source
    referrer_url = db.Column(db.String(500))
    source_type = db.Column(db.String(50))  # search, featured, direct, social, email
    utm_source = db.Column(db.String(100))
    utm_medium = db.Column(db.String(100))
    utm_campaign = db.Column(db.String(100))
    
    # Engagement
    time_on_page_seconds = db.Column(db.Integer)
    scrolled_percentage = db.Column(db.Integer)  # 0-100
    clicked_book_button = db.Column(db.Boolean, default=False)
    clicked_contact_button = db.Column(db.Boolean, default=False)
    viewed_portfolio = db.Column(db.Boolean, default=False)
    viewed_reviews = db.Column(db.Boolean, default=False)
    
    # Conversion
    resulted_in_booking = db.Column(db.Boolean, default=False)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    
    # Timestamps
    viewed_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='profile_views')
    viewer = db.relationship('User', foreign_keys=[viewer_id], backref='viewed_profiles')
    booking = db.relationship('Booking', backref='profile_view')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'viewer_id': self.viewer_id,
            'source': {
                'type': self.source_type,
                'referrer': self.referrer_url,
                'utm_source': self.utm_source,
                'utm_medium': self.utm_medium,
                'utm_campaign': self.utm_campaign
            },
            'engagement': {
                'time_on_page': self.time_on_page_seconds,
                'scrolled_percentage': self.scrolled_percentage,
                'clicked_book': self.clicked_book_button,
                'clicked_contact': self.clicked_contact_button,
                'viewed_portfolio': self.viewed_portfolio,
                'viewed_reviews': self.viewed_reviews
            },
            'resulted_in_booking': self.resulted_in_booking,
            'viewed_at': self.viewed_at.isoformat() if self.viewed_at else None
        }


class InstantBookingLead(db.Model):
    """Leads from instant booking (no account required)"""
    __tablename__ = 'instant_booking_leads'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Lead Info
    name = db.Column(db.String(255), nullable=False)
    email = db.Column(db.String(255), nullable=False)
    phone = db.Column(db.String(50))
    
    # Booking Request
    requested_date = db.Column(db.Date)
    requested_time = db.Column(db.String(50))  # "morning", "afternoon", specific time
    session_type = db.Column(db.String(100))
    message = db.Column(db.Text)
    
    # Source
    source = db.Column(db.String(50))  # marketplace_search, coach_profile, featured_listing
    referrer_url = db.Column(db.String(500))
    
    # Status
    status = db.Column(db.String(50), default='new')  # new, contacted, booked, declined, expired
    
    # Conversion
    converted_to_booking = db.Column(db.Boolean, default=False)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    converted_to_user_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Follow-up
    coach_contacted_at = db.Column(db.DateTime)
    last_contact_at = db.Column(db.DateTime)
    contact_attempts = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    expires_at = db.Column(db.DateTime)  # Auto-expire after 7 days
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='instant_leads')
    booking = db.relationship('Booking', backref='lead')
    converted_user = db.relationship('User', foreign_keys=[converted_to_user_id], backref='lead_conversions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'lead': {
                'name': self.name,
                'email': self.email,
                'phone': self.phone
            },
            'booking_request': {
                'requested_date': self.requested_date.isoformat() if self.requested_date else None,
                'requested_time': self.requested_time,
                'session_type': self.session_type,
                'message': self.message
            },
            'source': self.source,
            'status': self.status,
            'converted_to_booking': self.converted_to_booking,
            'follow_up': {
                'coach_contacted_at': self.coach_contacted_at.isoformat() if self.coach_contacted_at else None,
                'last_contact': self.last_contact_at.isoformat() if self.last_contact_at else None,
                'attempts': self.contact_attempts
            },
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'expires_at': self.expires_at.isoformat() if self.expires_at else None
        }


class CoachComparison(db.Model):
    """Track when users compare coaches"""
    __tablename__ = 'coach_comparisons'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # User
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))  # Null if anonymous
    session_id = db.Column(db.String(100))  # Browser session
    
    # Coaches Compared
    coach_ids = db.Column(JSON, nullable=False)  # List of coach IDs [123, 456, 789]
    
    # Selected Coach
    selected_coach_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Conversion
    resulted_in_booking = db.Column(db.Boolean, default=False)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    
    # Timestamps
    compared_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', foreign_keys=[user_id], backref='coach_comparisons')
    selected_coach = db.relationship('User', foreign_keys=[selected_coach_id], backref='comparison_selections')
    booking = db.relationship('Booking', backref='comparison')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'coach_ids': self.coach_ids,
            'selected_coach_id': self.selected_coach_id,
            'resulted_in_booking': self.resulted_in_booking,
            'compared_at': self.compared_at.isoformat() if self.compared_at else None
        }
