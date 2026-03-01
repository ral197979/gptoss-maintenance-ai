"""
Success Stories, Social Sharing & Analytics - v6.27.0
Case studies, social media automation, and testimonial analytics
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class SuccessStory(db.Model):
    """Detailed client success stories and case studies"""
    __tablename__ = 'success_stories'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Story Info
    title = db.Column(db.String(500), nullable=False)
    subtitle = db.Column(db.String(500))
    slug = db.Column(db.String(500), unique=True, index=True)
    
    # Client Info
    client_name = db.Column(db.String(255))
    client_title = db.Column(db.String(255))
    client_photo_url = db.Column(db.String(500))
    client_location = db.Column(db.String(255))
    client_age = db.Column(db.Integer)
    client_occupation = db.Column(db.String(255))
    
    # Story Structure
    sections = db.Column(db.JSON, default=[], nullable=False)
    # [
    #   {
    #     "type": "intro",
    #     "heading": "The Challenge",
    #     "content": "Sarah was struggling with..."
    #   },
    #   {
    #     "type": "journey",
    #     "heading": "The Journey",
    #     "content": "Over 6 months, we focused on..."
    #   },
    #   {
    #     "type": "results",
    #     "heading": "The Results",
    #     "content": "Sarah achieved...",
    #     "metrics": [...]
    #   },
    #   {
    #     "type": "testimonial",
    #     "quote": "Working with this coach changed my life"
    #   }
    # ]
    
    # Challenge
    challenge_description = db.Column(db.Text)
    starting_point = db.Column(db.Text)
    
    # Solution/Journey
    coaching_approach = db.Column(db.Text)
    timeline = db.Column(db.String(255))  # "6 months", "12 weeks"
    key_milestones = db.Column(db.JSON, default=[])
    
    # Results
    results_summary = db.Column(db.Text, nullable=False)
    quantifiable_results = db.Column(db.JSON, default=[])
    # [
    #   {"metric": "Weight", "before": 185, "after": 165, "unit": "lbs", "change": -20},
    #   {"metric": "Body Fat", "before": 28, "after": 18, "unit": "%", "change": -10}
    # ]
    
    # Media
    hero_image_url = db.Column(db.String(500))
    before_photo_url = db.Column(db.String(500))
    after_photo_url = db.Column(db.String(500))
    additional_photos = db.Column(db.JSON, default=[])
    video_url = db.Column(db.String(500))
    
    # Related Content
    testimonial_id = db.Column(db.Integer, db.ForeignKey('testimonials.id'))
    before_after_id = db.Column(db.Integer, db.ForeignKey('before_after.id'))
    goal_ids = db.Column(db.JSON, default=[])
    
    # SEO
    meta_title = db.Column(db.String(255))
    meta_description = db.Column(db.Text)
    meta_keywords = db.Column(db.String(500))
    
    # Permissions
    client_approved = db.Column(db.Boolean, default=False)
    approved_at = db.Column(db.DateTime)
    
    allow_full_name = db.Column(db.Boolean, default=False)
    allow_photo = db.Column(db.Boolean, default=False)
    allow_specifics = db.Column(db.Boolean, default=True)
    
    # Status
    status = db.Column(db.String(50), default='draft')
    # draft, pending_approval, approved, published, archived
    
    is_published = db.Column(db.Boolean, default=False)
    is_featured = db.Column(db.Boolean, default=False)
    published_at = db.Column(db.DateTime)
    
    # Display
    show_on_website = db.Column(db.Boolean, default=True)
    display_order = db.Column(db.Integer)
    
    # Social Sharing
    shared_on_social = db.Column(db.Boolean, default=False)
    social_shares = db.Column(db.JSON, default={})
    
    # Engagement
    total_views = db.Column(db.Integer, default=0)
    total_shares = db.Column(db.Integer, default=0)
    average_read_time_seconds = db.Column(db.Integer)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='success_stories')
    client = db.relationship('User', foreign_keys=[client_id], backref='client_success_stories')
    testimonial = db.relationship('Testimonial', backref='success_story')
    before_after = db.relationship('BeforeAfter', backref='success_story')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'info': {
                'title': self.title,
                'subtitle': self.subtitle,
                'slug': self.slug
            },
            'client': {
                'name': self.client_name,
                'title': self.client_title,
                'photo': self.client_photo_url,
                'location': self.client_location,
                'age': self.client_age,
                'occupation': self.client_occupation
            },
            'sections': self.sections,
            'challenge': {
                'description': self.challenge_description,
                'starting_point': self.starting_point
            },
            'journey': {
                'approach': self.coaching_approach,
                'timeline': self.timeline,
                'milestones': self.key_milestones
            },
            'results': {
                'summary': self.results_summary,
                'metrics': self.quantifiable_results
            },
            'media': {
                'hero': self.hero_image_url,
                'before': self.before_photo_url,
                'after': self.after_photo_url,
                'additional': self.additional_photos,
                'video': self.video_url
            },
            'related': {
                'testimonial_id': self.testimonial_id,
                'before_after_id': self.before_after_id,
                'goal_ids': self.goal_ids
            },
            'seo': {
                'title': self.meta_title,
                'description': self.meta_description,
                'keywords': self.meta_keywords
            },
            'permissions': {
                'approved': self.client_approved,
                'approved_at': self.approved_at.isoformat() if self.approved_at else None,
                'full_name': self.allow_full_name,
                'photo': self.allow_photo,
                'specifics': self.allow_specifics
            },
            'status': self.status,
            'is_published': self.is_published,
            'is_featured': self.is_featured,
            'display': {
                'website': self.show_on_website,
                'order': self.display_order
            },
            'social': {
                'shared': self.shared_on_social,
                'shares': self.social_shares
            },
            'engagement': {
                'views': self.total_views,
                'shares': self.total_shares,
                'avg_read_time': self.average_read_time_seconds
            }
        }


class SocialProofPost(db.Model):
    """Social media posts featuring testimonials"""
    __tablename__ = 'social_proof_posts'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Content Source
    source_type = db.Column(db.String(50), nullable=False)
    # testimonial, success_story, before_after, milestone
    
    testimonial_id = db.Column(db.Integer, db.ForeignKey('testimonials.id'))
    success_story_id = db.Column(db.Integer, db.ForeignKey('success_stories.id'))
    before_after_id = db.Column(db.Integer, db.ForeignKey('before_after.id'))
    
    # Post Content
    caption = db.Column(db.Text, nullable=False)
    hashtags = db.Column(db.JSON, default=[])
    mentions = db.Column(db.JSON, default=[])
    
    # Media
    media_urls = db.Column(db.JSON, default=[])
    # [{"type": "image", "url": "..."}]
    
    # Platforms
    platforms = db.Column(db.JSON, default=[])
    # ["instagram", "facebook", "linkedin", "twitter", "tiktok"]
    
    # Scheduling
    scheduled_for = db.Column(db.DateTime, index=True)
    timezone = db.Column(db.String(100), default='UTC')
    
    # Status
    status = db.Column(db.String(50), default='scheduled')
    # scheduled, published, failed, cancelled
    
    # Published
    published_at = db.Column(db.DateTime)
    published_post_ids = db.Column(db.JSON, default={})
    # {"instagram": "post_id", "facebook": "post_id"}
    
    published_urls = db.Column(db.JSON, default={})
    
    # Engagement (aggregated from all platforms)
    total_likes = db.Column(db.Integer, default=0)
    total_comments = db.Column(db.Integer, default=0)
    total_shares = db.Column(db.Integer, default=0)
    total_views = db.Column(db.Integer, default=0)
    total_clicks = db.Column(db.Integer, default=0)
    
    engagement_rate = db.Column(db.Float)
    
    # Auto-Generated
    is_auto_generated = db.Column(db.Boolean, default=False)
    
    # Error
    error_message = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='social_proof_posts')
    testimonial = db.relationship('Testimonial', backref='social_posts')
    success_story = db.relationship('SuccessStory', backref='social_posts')
    before_after = db.relationship('BeforeAfter', backref='social_posts')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'source': {
                'type': self.source_type,
                'testimonial_id': self.testimonial_id,
                'success_story_id': self.success_story_id,
                'before_after_id': self.before_after_id
            },
            'content': {
                'caption': self.caption,
                'hashtags': self.hashtags,
                'mentions': self.mentions,
                'media': self.media_urls
            },
            'platforms': self.platforms,
            'schedule': {
                'for': self.scheduled_for.isoformat() if self.scheduled_for else None,
                'timezone': self.timezone
            },
            'status': self.status,
            'published': {
                'at': self.published_at.isoformat() if self.published_at else None,
                'post_ids': self.published_post_ids,
                'urls': self.published_urls
            },
            'engagement': {
                'likes': self.total_likes,
                'comments': self.total_comments,
                'shares': self.total_shares,
                'views': self.total_views,
                'clicks': self.total_clicks,
                'rate': self.engagement_rate
            },
            'is_auto_generated': self.is_auto_generated,
            'error': self.error_message
        }


class TrustBadge(db.Model):
    """Trust badges and social proof statistics"""
    __tablename__ = 'trust_badges'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, unique=True)
    
    # Statistics
    total_clients_served = db.Column(db.Integer, default=0)
    total_testimonials = db.Column(db.Integer, default=0)
    average_rating = db.Column(db.Float)
    five_star_percentage = db.Column(db.Float)
    
    # Milestones
    years_in_business = db.Column(db.Integer)
    total_sessions_conducted = db.Column(db.Integer, default=0)
    total_transformations = db.Column(db.Integer, default=0)
    
    # External Reviews
    google_rating = db.Column(db.Float)
    google_review_count = db.Column(db.Integer, default=0)
    
    yelp_rating = db.Column(db.Float)
    yelp_review_count = db.Column(db.Integer, default=0)
    
    facebook_rating = db.Column(db.Float)
    facebook_review_count = db.Column(db.Integer, default=0)
    
    # Achievements
    certifications = db.Column(db.JSON, default=[])
    awards = db.Column(db.JSON, default=[])
    featured_in = db.Column(db.JSON, default=[])
    # ["Forbes", "Entrepreneur Magazine", "TEDx Speaker"]
    
    # Success Metrics
    client_satisfaction_rate = db.Column(db.Float)  # Percentage
    goal_completion_rate = db.Column(db.Float)  # Percentage
    average_results_timeline = db.Column(db.String(100))  # "12 weeks"
    
    # Display Settings
    display_clients_served = db.Column(db.Boolean, default=True)
    display_rating = db.Column(db.Boolean, default=True)
    display_years = db.Column(db.Boolean, default=True)
    display_sessions = db.Column(db.Boolean, default=False)
    
    # Badge Style
    badge_style = db.Column(db.String(50), default='modern')
    # modern, classic, minimal, bold
    
    badge_color = db.Column(db.String(7))  # Hex color
    
    # Last Updated
    last_calculated_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='trust_badge')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'statistics': {
                'clients_served': self.total_clients_served,
                'testimonials': self.total_testimonials,
                'average_rating': self.average_rating,
                'five_star_percentage': self.five_star_percentage
            },
            'milestones': {
                'years': self.years_in_business,
                'sessions': self.total_sessions_conducted,
                'transformations': self.total_transformations
            },
            'external_reviews': {
                'google': {
                    'rating': self.google_rating,
                    'count': self.google_review_count
                },
                'yelp': {
                    'rating': self.yelp_rating,
                    'count': self.yelp_review_count
                },
                'facebook': {
                    'rating': self.facebook_rating,
                    'count': self.facebook_review_count
                }
            },
            'achievements': {
                'certifications': self.certifications,
                'awards': self.awards,
                'featured_in': self.featured_in
            },
            'metrics': {
                'satisfaction_rate': self.client_satisfaction_rate,
                'goal_completion': self.goal_completion_rate,
                'avg_timeline': self.average_results_timeline
            },
            'display': {
                'clients': self.display_clients_served,
                'rating': self.display_rating,
                'years': self.display_years,
                'sessions': self.display_sessions
            },
            'style': {
                'badge_style': self.badge_style,
                'color': self.badge_color
            },
            'last_calculated': self.last_calculated_at.isoformat() if self.last_calculated_at else None
        }


class TestimonialAnalytics(db.Model):
    """Daily testimonial and social proof analytics"""
    __tablename__ = 'testimonial_analytics'
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Date
    analytics_date = db.Column(db.Date, nullable=False, index=True)
    
    # Testimonials
    new_testimonials_received = db.Column(db.Integer, default=0)
    testimonial_requests_sent = db.Column(db.Integer, default=0)
    testimonial_response_rate = db.Column(db.Float)
    average_rating_received = db.Column(db.Float)
    
    # Video Testimonials
    video_testimonials_received = db.Column(db.Integer, default=0)
    video_views = db.Column(db.Integer, default=0)
    average_video_watch_time = db.Column(db.Integer)
    
    # Reviews
    google_reviews_new = db.Column(db.Integer, default=0)
    yelp_reviews_new = db.Column(db.Integer, default=0)
    facebook_reviews_new = db.Column(db.Integer, default=0)
    
    # Social Proof Posts
    social_posts_published = db.Column(db.Integer, default=0)
    social_engagement_total = db.Column(db.Integer, default=0)
    social_reach = db.Column(db.Integer, default=0)
    
    # Website Impact
    testimonial_page_views = db.Column(db.Integer, default=0)
    widget_views = db.Column(db.Integer, default=0)
    widget_clicks = db.Column(db.Integer, default=0)
    
    # Success Stories
    success_story_views = db.Column(db.Integer, default=0)
    success_story_shares = db.Column(db.Integer, default=0)
    
    # Conversion Impact
    leads_from_testimonials = db.Column(db.Integer, default=0)
    conversions_attributed = db.Column(db.Integer, default=0)
    testimonial_conversion_rate = db.Column(db.Float)
    
    # Trust Badge
    trust_badge_displays = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='testimonial_analytics')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('coach_id', 'analytics_date', name='uq_coach_date_testimonial'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'date': self.analytics_date.isoformat() if self.analytics_date else None,
            'testimonials': {
                'new': self.new_testimonials_received,
                'requests_sent': self.testimonial_requests_sent,
                'response_rate': self.testimonial_response_rate,
                'avg_rating': self.average_rating_received
            },
            'video': {
                'new': self.video_testimonials_received,
                'views': self.video_views,
                'avg_watch_time': self.average_video_watch_time
            },
            'reviews': {
                'google': self.google_reviews_new,
                'yelp': self.yelp_reviews_new,
                'facebook': self.facebook_reviews_new
            },
            'social': {
                'posts': self.social_posts_published,
                'engagement': self.social_engagement_total,
                'reach': self.social_reach
            },
            'website': {
                'page_views': self.testimonial_page_views,
                'widget_views': self.widget_views,
                'widget_clicks': self.widget_clicks
            },
            'success_stories': {
                'views': self.success_story_views,
                'shares': self.success_story_shares
            },
            'conversion': {
                'leads': self.leads_from_testimonials,
                'conversions': self.conversions_attributed,
                'rate': self.testimonial_conversion_rate
            },
            'trust_badge_displays': self.trust_badge_displays
        }
