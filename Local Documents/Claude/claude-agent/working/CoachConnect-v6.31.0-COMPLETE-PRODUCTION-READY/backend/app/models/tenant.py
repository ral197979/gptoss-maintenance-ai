"""
Tenant Model - Multi-Tenant / White-Label System
CoachConnect v6.1.0

Enables multiple organizations to use the platform with isolated data
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSONB


class Tenant(db.Model):
    """Organization/Company using the platform"""
    
    __tablename__ = 'tenants'
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Identification
    name = db.Column(db.String(200), nullable=False)
    slug = db.Column(db.String(100), unique=True, nullable=False, index=True)
    
    # Domain configuration
    subdomain = db.Column(db.String(100), unique=True, index=True)
    custom_domain = db.Column(db.String(200), unique=True, index=True)
    
    # White-label branding
    logo_url = db.Column(db.String(500))
    favicon_url = db.Column(db.String(500))
    primary_color = db.Column(db.String(7), default='#667eea')  # Hex color
    secondary_color = db.Column(db.String(7), default='#764ba2')
    
    # Contact information
    contact_email = db.Column(db.String(200))
    contact_phone = db.Column(db.String(50))
    support_email = db.Column(db.String(200))
    
    # Subscription & billing
    plan = db.Column(db.String(50), default='trial')  # trial, basic, professional, enterprise
    max_users = db.Column(db.Integer, default=10)
    max_coaches = db.Column(db.Integer, default=5)
    stripe_customer_id = db.Column(db.String(100))
    stripe_subscription_id = db.Column(db.String(100))
    
    # Status
    is_active = db.Column(db.Boolean, default=True, nullable=False)
    trial_ends_at = db.Column(db.DateTime)
    suspended_at = db.Column(db.DateTime)
    
    # Settings
    settings = db.Column(JSONB, default={})  # Flexible JSON settings
    
    # Features enabled
    features = db.Column(JSONB, default={
        'video_recording': True,
        'ai_transcription': True,
        'zoom_integration': True,
        'calendar_sync': True,
        'referral_program': True,
        'promo_codes': True,
        'ai_chatbot': True,
        'push_notifications': True,
        'white_label': False,
        'api_access': False
    })
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    users = db.relationship('User', backref='tenant', lazy='dynamic')
    listings = db.relationship('Listing', backref='tenant', lazy='dynamic')
    
    # Indexes
    __table_args__ = (
        db.Index('idx_tenant_slug', 'slug'),
        db.Index('idx_tenant_subdomain', 'subdomain'),
        db.Index('idx_tenant_custom_domain', 'custom_domain'),
        db.Index('idx_tenant_active', 'is_active'),
        {'extend_existing': True},
    )
    
    def __repr__(self):
        return f'<Tenant {self.name}>'
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'name': self.name,
            'slug': self.slug,
            'subdomain': self.subdomain,
            'custom_domain': self.custom_domain,
            'branding': {
                'logo_url': self.logo_url,
                'favicon_url': self.favicon_url,
                'primary_color': self.primary_color,
                'secondary_color': self.secondary_color
            },
            'contact': {
                'email': self.contact_email,
                'phone': self.contact_phone,
                'support_email': self.support_email
            },
            'plan': self.plan,
            'is_active': self.is_active,
            'features': self.features,
            'settings': self.settings,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
    
    def get_url(self):
        """Get tenant URL"""
        if self.custom_domain:
            return f'https://{self.custom_domain}'
        elif self.subdomain:
            return f'https://{self.subdomain}.coachconnect.com'
        return 'https://coachconnect.com'
    
    def is_feature_enabled(self, feature_name):
        """Check if feature is enabled for tenant"""
        return self.features.get(feature_name, False)
    
    def get_user_count(self):
        """Get current user count"""
        return self.users.count()
    
    def get_coach_count(self):
        """Get current coach count"""
        return self.users.filter_by(role='coach').count()
    
    def is_over_limit(self):
        """Check if tenant is over user limits"""
        return (
            self.get_user_count() > self.max_users or
            self.get_coach_count() > self.max_coaches
        )
    
    def is_trial_expired(self):
        """Check if trial has expired"""
        if not self.trial_ends_at:
            return False
        return datetime.utcnow() > self.trial_ends_at
    
    @staticmethod
    def get_by_domain(domain):
        """Get tenant by domain or subdomain"""
        # Check custom domain first
        tenant = Tenant.query.filter_by(custom_domain=domain, is_active=True).first()
        if tenant:
            return tenant
        
        # Check subdomain
        if '.' in domain:
            subdomain = domain.split('.')[0]
            tenant = Tenant.query.filter_by(subdomain=subdomain, is_active=True).first()
            return tenant
        
        return None
