"""
Sales Funnels, Referrals, Affiliates & Social Media - v6.24.0
Complete marketing automation for viral growth
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class SalesFunnel(db.Model):
    """Multi-step conversion funnels"""
    __tablename__ = 'sales_funnels'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Funnel Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Goal
    funnel_goal = db.Column(db.String(100))
    # consultation_booking, course_purchase, membership, coaching_package
    
    # Steps Configuration
    steps = db.Column(db.JSON, default=[])
    # [
    #   {"step": 1, "type": "landing_page", "id": 123, "name": "Lead Capture"},
    #   {"step": 2, "type": "lead_magnet", "id": 45, "name": "Free Guide"},
    #   {"step": 3, "type": "email_campaign", "id": 67, "name": "5-Day Nurture"},
    #   {"step": 4, "type": "landing_page", "id": 89, "name": "Sales Page"}
    # ]
    
    total_steps = db.Column(db.Integer, default=0)
    
    # Stats
    total_entered = db.Column(db.Integer, default=0)
    total_completed = db.Column(db.Integer, default=0)
    completion_rate = db.Column(db.Float)
    
    # Revenue
    total_revenue = db.Column(db.Float, default=0)
    average_value_per_lead = db.Column(db.Float)
    
    # Drop-off Analysis
    dropoff_by_step = db.Column(db.JSON, default={})
    # {"1": 1000, "2": 800, "3": 600, "4": 300}
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='sales_funnels')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'goal': self.funnel_goal,
            'steps': self.steps,
            'total_steps': self.total_steps,
            'stats': {
                'entered': self.total_entered,
                'completed': self.total_completed,
                'completion_rate': self.completion_rate
            },
            'revenue': {
                'total': self.total_revenue,
                'avg_per_lead': self.average_value_per_lead
            },
            'dropoff': self.dropoff_by_step,
            'is_active': self.is_active
        }


class ReferralProgram(db.Model):
    """Referral programs for viral growth"""
    __tablename__ = 'referral_programs'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Program Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Rewards
    referrer_reward_type = db.Column(db.String(50), default='credit')
    # credit, discount, cash, free_session, product
    
    referrer_reward_value = db.Column(db.Float)
    referrer_reward_currency = db.Column(db.String(3), default='USD')
    
    referred_reward_type = db.Column(db.String(50), default='discount')
    referred_reward_value = db.Column(db.Float)
    referred_reward_currency = db.Column(db.String(3), default='USD')
    
    # Conditions
    min_purchase_required = db.Column(db.Boolean, default=False)
    min_purchase_amount = db.Column(db.Float)
    
    max_referrals_per_user = db.Column(db.Integer)  # null = unlimited
    
    # Timing
    reward_timing = db.Column(db.String(50), default='after_purchase')
    # immediate, after_purchase, after_first_session, after_30_days
    
    # Expiry
    reward_expires_days = db.Column(db.Integer)  # null = never
    
    # Stats
    total_referrers = db.Column(db.Integer, default=0)
    total_referrals = db.Column(db.Integer, default=0)
    conversion_rate = db.Column(db.Float)
    
    total_rewards_given = db.Column(db.Float, default=0)
    total_revenue_generated = db.Column(db.Float, default=0)
    roi = db.Column(db.Float)  # Revenue / Rewards
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='referral_programs')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'rewards': {
                'referrer': {
                    'type': self.referrer_reward_type,
                    'value': self.referrer_reward_value,
                    'currency': self.referrer_reward_currency
                },
                'referred': {
                    'type': self.referred_reward_type,
                    'value': self.referred_reward_value,
                    'currency': self.referred_reward_currency
                }
            },
            'conditions': {
                'min_purchase': self.min_purchase_required,
                'min_amount': self.min_purchase_amount,
                'max_referrals': self.max_referrals_per_user
            },
            'timing': {
                'reward_timing': self.reward_timing,
                'expires_days': self.reward_expires_days
            },
            'stats': {
                'referrers': self.total_referrers,
                'referrals': self.total_referrals,
                'conversion_rate': self.conversion_rate,
                'rewards_given': self.total_rewards_given,
                'revenue': self.total_revenue_generated,
                'roi': self.roi
            },
            'is_active': self.is_active
        }


class Referral(db.Model):
    """Individual referral tracking"""
    __tablename__ = 'referrals'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    program_id = db.Column(db.Integer, db.ForeignKey('referral_programs.id'), nullable=False)
    
    # Referrer
    referrer_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    referral_code = db.Column(db.String(50), unique=True, index=True)
    
    # Referred Person
    referred_email = db.Column(db.String(255), nullable=False)
    referred_name = db.Column(db.String(255))
    referred_user_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Status
    status = db.Column(db.String(50), default='pending')
    # pending, signed_up, converted, rewarded
    
    # Conversion
    converted_at = db.Column(db.DateTime)
    conversion_value = db.Column(db.Float)
    
    # Rewards
    referrer_reward_given = db.Column(db.Boolean, default=False)
    referrer_reward_value = db.Column(db.Float)
    referrer_reward_given_at = db.Column(db.DateTime)
    
    referred_reward_given = db.Column(db.Boolean, default=False)
    referred_reward_value = db.Column(db.Float)
    referred_reward_given_at = db.Column(db.DateTime)
    
    # Expiry
    expires_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    program = db.relationship('ReferralProgram', backref='referrals')
    referrer = db.relationship('User', foreign_keys=[referrer_id], backref='referrals_made')
    referred_user = db.relationship('User', foreign_keys=[referred_user_id], backref='referred_by')
    
    def to_dict(self):
        return {
            'id': self.id,
            'program_id': self.program_id,
            'referrer': {
                'id': self.referrer_id,
                'code': self.referral_code
            },
            'referred': {
                'email': self.referred_email,
                'name': self.referred_name,
                'user_id': self.referred_user_id
            },
            'status': self.status,
            'conversion': {
                'at': self.converted_at.isoformat() if self.converted_at else None,
                'value': self.conversion_value
            },
            'rewards': {
                'referrer': {
                    'given': self.referrer_reward_given,
                    'value': self.referrer_reward_value,
                    'at': self.referrer_reward_given_at.isoformat() if self.referrer_reward_given_at else None
                },
                'referred': {
                    'given': self.referred_reward_given,
                    'value': self.referred_reward_value,
                    'at': self.referred_reward_given_at.isoformat() if self.referred_reward_given_at else None
                }
            },
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class AffiliateProgram(db.Model):
    """Affiliate/partner programs"""
    __tablename__ = 'affiliate_programs'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Program Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Commission Structure
    commission_type = db.Column(db.String(50), default='percentage')
    # percentage, fixed_amount, tiered
    
    commission_percentage = db.Column(db.Float)  # e.g., 20.0 for 20%
    commission_fixed_amount = db.Column(db.Float)
    commission_currency = db.Column(db.String(3), default='USD')
    
    # Tiered Commission
    commission_tiers = db.Column(db.JSON, default=[])
    # [{"sales": 10, "rate": 20}, {"sales": 50, "rate": 25}, {"sales": 100, "rate": 30}]
    
    # Cookie Duration
    cookie_duration_days = db.Column(db.Integer, default=30)
    
    # Payment Terms
    payment_threshold = db.Column(db.Float, default=100)  # Min to cash out
    payment_frequency = db.Column(db.String(50), default='monthly')
    # weekly, biweekly, monthly
    
    # Application
    requires_approval = db.Column(db.Boolean, default=True)
    application_url = db.Column(db.String(500))
    
    # Resources
    promotional_materials = db.Column(db.JSON, default=[])
    # [{"type": "banner", "url": "...", "size": "300x250"}]
    
    # Stats
    total_affiliates = db.Column(db.Integer, default=0)
    active_affiliates = db.Column(db.Integer, default=0)
    total_sales = db.Column(db.Integer, default=0)
    total_revenue = db.Column(db.Float, default=0)
    total_commissions_paid = db.Column(db.Float, default=0)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='affiliate_programs')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'commission': {
                'type': self.commission_type,
                'percentage': self.commission_percentage,
                'fixed_amount': self.commission_fixed_amount,
                'currency': self.commission_currency,
                'tiers': self.commission_tiers
            },
            'cookie_duration': self.cookie_duration_days,
            'payment': {
                'threshold': self.payment_threshold,
                'frequency': self.payment_frequency
            },
            'application': {
                'requires_approval': self.requires_approval,
                'url': self.application_url
            },
            'resources': self.promotional_materials,
            'stats': {
                'affiliates': self.total_affiliates,
                'active_affiliates': self.active_affiliates,
                'sales': self.total_sales,
                'revenue': self.total_revenue,
                'commissions_paid': self.total_commissions_paid
            },
            'is_active': self.is_active
        }


class Affiliate(db.Model):
    """Individual affiliate partners"""
    __tablename__ = 'affiliates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    program_id = db.Column(db.Integer, db.ForeignKey('affiliate_programs.id'), nullable=False)
    
    # Affiliate Info
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))  # If they're a user
    name = db.Column(db.String(255), nullable=False)
    email = db.Column(db.String(255), nullable=False)
    
    # Affiliate Code
    affiliate_code = db.Column(db.String(50), unique=True, nullable=False, index=True)
    
    # Commission Tier
    current_tier = db.Column(db.Integer, default=0)
    commission_rate = db.Column(db.Float)
    
    # Stats
    total_clicks = db.Column(db.Integer, default=0)
    total_sales = db.Column(db.Integer, default=0)
    conversion_rate = db.Column(db.Float)
    
    total_revenue_generated = db.Column(db.Float, default=0)
    total_commissions_earned = db.Column(db.Float, default=0)
    total_commissions_paid = db.Column(db.Float, default=0)
    pending_commissions = db.Column(db.Float, default=0)
    
    # Payment Info
    payment_method = db.Column(db.String(50))
    # bank_transfer, paypal, stripe, check
    
    payment_details = db.Column(db.JSON, default={})
    # {"paypal_email": "...", "bank_account": "..."}
    
    # Status
    status = db.Column(db.String(50), default='pending')
    # pending, approved, active, suspended, terminated
    
    approved_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_sale_at = db.Column(db.DateTime)
    
    # Relationships
    program = db.relationship('AffiliateProgram', backref='affiliates')
    user = db.relationship('User', backref='affiliate_accounts')
    
    def to_dict(self):
        return {
            'id': self.id,
            'program_id': self.program_id,
            'info': {
                'user_id': self.user_id,
                'name': self.name,
                'email': self.email,
                'code': self.affiliate_code
            },
            'commission': {
                'tier': self.current_tier,
                'rate': self.commission_rate
            },
            'stats': {
                'clicks': self.total_clicks,
                'sales': self.total_sales,
                'conversion_rate': self.conversion_rate,
                'revenue_generated': self.total_revenue_generated,
                'commissions_earned': self.total_commissions_earned,
                'commissions_paid': self.total_commissions_paid,
                'pending': self.pending_commissions
            },
            'payment': {
                'method': self.payment_method,
                'details': self.payment_details
            },
            'status': self.status,
            'approved_at': self.approved_at.isoformat() if self.approved_at else None,
            'last_sale_at': self.last_sale_at.isoformat() if self.last_sale_at else None
        }


class SocialPost(db.Model):
    """Scheduled social media posts"""
    __tablename__ = 'social_posts'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Post Content
    caption = db.Column(db.Text, nullable=False)
    
    # Media
    media_urls = db.Column(db.JSON, default=[])
    # [{"type": "image", "url": "..."}]
    
    # Platforms
    platforms = db.Column(db.JSON, default=[])
    # ["instagram", "facebook", "twitter", "linkedin", "tiktok"]
    
    # Scheduling
    scheduled_for = db.Column(db.DateTime, nullable=False, index=True)
    timezone = db.Column(db.String(100), default='UTC')
    
    # Status
    status = db.Column(db.String(50), default='scheduled')
    # scheduled, published, failed, cancelled
    
    # Published
    published_at = db.Column(db.DateTime)
    published_post_ids = db.Column(db.JSON, default={})
    # {"instagram": "12345", "facebook": "67890"}
    
    # Hashtags
    hashtags = db.Column(db.JSON, default=[])
    
    # Mentions
    mentions = db.Column(db.JSON, default=[])
    
    # Link
    link_url = db.Column(db.String(500))
    
    # Engagement (aggregated from all platforms)
    total_likes = db.Column(db.Integer, default=0)
    total_comments = db.Column(db.Integer, default=0)
    total_shares = db.Column(db.Integer, default=0)
    total_views = db.Column(db.Integer, default=0)
    
    # Error
    error_message = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='social_posts')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'content': {
                'caption': self.caption,
                'media': self.media_urls,
                'hashtags': self.hashtags,
                'mentions': self.mentions,
                'link': self.link_url
            },
            'platforms': self.platforms,
            'schedule': {
                'for': self.scheduled_for.isoformat() if self.scheduled_for else None,
                'timezone': self.timezone
            },
            'status': self.status,
            'published': {
                'at': self.published_at.isoformat() if self.published_at else None,
                'post_ids': self.published_post_ids
            },
            'engagement': {
                'likes': self.total_likes,
                'comments': self.total_comments,
                'shares': self.total_shares,
                'views': self.total_views
            },
            'error': self.error_message
        }


class MarketingAnalytics(db.Model):
    """Daily marketing performance metrics"""
    __tablename__ = 'marketing_analytics'
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Date
    analytics_date = db.Column(db.Date, nullable=False, index=True)
    
    # Landing Pages
    landing_page_views = db.Column(db.Integer, default=0)
    landing_page_submissions = db.Column(db.Integer, default=0)
    landing_page_conversion_rate = db.Column(db.Float)
    
    # Leads
    new_leads = db.Column(db.Integer, default=0)
    qualified_leads = db.Column(db.Integer, default=0)
    converted_leads = db.Column(db.Integer, default=0)
    lead_to_client_rate = db.Column(db.Float)
    
    # Email
    emails_sent = db.Column(db.Integer, default=0)
    emails_opened = db.Column(db.Integer, default=0)
    emails_clicked = db.Column(db.Integer, default=0)
    email_open_rate = db.Column(db.Float)
    email_click_rate = db.Column(db.Float)
    
    # Referrals
    new_referrals = db.Column(db.Integer, default=0)
    referral_conversions = db.Column(db.Integer, default=0)
    referral_revenue = db.Column(db.Float, default=0)
    
    # Affiliates
    affiliate_sales = db.Column(db.Integer, default=0)
    affiliate_revenue = db.Column(db.Float, default=0)
    affiliate_commissions = db.Column(db.Float, default=0)
    
    # Social Media
    social_posts_published = db.Column(db.Integer, default=0)
    social_engagement = db.Column(db.Integer, default=0)
    social_clicks = db.Column(db.Integer, default=0)
    
    # Revenue Attribution
    total_marketing_revenue = db.Column(db.Float, default=0)
    cost_per_lead = db.Column(db.Float)
    cost_per_acquisition = db.Column(db.Float)
    roi = db.Column(db.Float)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='marketing_analytics')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('coach_id', 'analytics_date', name='uq_coach_date_marketing'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'date': self.analytics_date.isoformat() if self.analytics_date else None,
            'landing_pages': {
                'views': self.landing_page_views,
                'submissions': self.landing_page_submissions,
                'conversion_rate': self.landing_page_conversion_rate
            },
            'leads': {
                'new': self.new_leads,
                'qualified': self.qualified_leads,
                'converted': self.converted_leads,
                'conversion_rate': self.lead_to_client_rate
            },
            'email': {
                'sent': self.emails_sent,
                'opened': self.emails_opened,
                'clicked': self.emails_clicked,
                'open_rate': self.email_open_rate,
                'click_rate': self.email_click_rate
            },
            'referrals': {
                'new': self.new_referrals,
                'conversions': self.referral_conversions,
                'revenue': self.referral_revenue
            },
            'affiliates': {
                'sales': self.affiliate_sales,
                'revenue': self.affiliate_revenue,
                'commissions': self.affiliate_commissions
            },
            'social': {
                'posts': self.social_posts_published,
                'engagement': self.social_engagement,
                'clicks': self.social_clicks
            },
            'performance': {
                'revenue': self.total_marketing_revenue,
                'cost_per_lead': self.cost_per_lead,
                'cost_per_acquisition': self.cost_per_acquisition,
                'roi': self.roi
            }
        }
