"""
Enterprise Organization Models - v6.16.0
Multi-tenant organizations, white label branding, and team structures
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class Organization(db.Model):
    """Multi-tenant organization/company"""
    __tablename__ = 'organizations'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Organization Info
    name = db.Column(db.String(255), nullable=False)
    slug = db.Column(db.String(255), unique=True, nullable=False, index=True)
    legal_name = db.Column(db.String(255))
    
    # Type
    organization_type = db.Column(db.String(50), default='business')
    # business, enterprise, white_label_partner, gym, coaching_company
    
    # Contact Info
    primary_email = db.Column(db.String(255))
    primary_phone = db.Column(db.String(50))
    website = db.Column(db.String(500))
    
    # Address
    address_line1 = db.Column(db.String(255))
    address_line2 = db.Column(db.String(255))
    city = db.Column(db.String(100))
    state = db.Column(db.String(100))
    postal_code = db.Column(db.String(20))
    country = db.Column(db.String(100))
    
    # Plan
    plan_tier = db.Column(db.String(50), default='starter')
    # starter, professional, enterprise, white_label
    
    # Limits
    max_coaches = db.Column(db.Integer)
    max_clients = db.Column(db.Integer)
    max_storage_gb = db.Column(db.Integer)
    
    # Usage
    current_coaches = db.Column(db.Integer, default=0)
    current_clients = db.Column(db.Integer, default=0)
    current_storage_gb = db.Column(db.Float, default=0)
    
    # Features
    enabled_features = db.Column(db.JSON, default=[])
    # ["ai_assistant", "white_label", "sso", "api_access", "custom_domain"]
    
    # Settings
    settings = db.Column(db.JSON, default={})
    # {"require_2fa": true, "data_retention_days": 365, "allowed_domains": ["@company.com"]}
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_verified = db.Column(db.Boolean, default=False)
    verification_date = db.Column(db.DateTime)
    
    # Trial
    trial_ends_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'slug': self.slug,
            'legal_name': self.legal_name,
            'type': self.organization_type,
            'contact': {
                'email': self.primary_email,
                'phone': self.primary_phone,
                'website': self.website
            },
            'address': {
                'line1': self.address_line1,
                'line2': self.address_line2,
                'city': self.city,
                'state': self.state,
                'postal_code': self.postal_code,
                'country': self.country
            },
            'plan': {
                'tier': self.plan_tier,
                'limits': {
                    'coaches': self.max_coaches,
                    'clients': self.max_clients,
                    'storage_gb': self.max_storage_gb
                },
                'usage': {
                    'coaches': self.current_coaches,
                    'clients': self.current_clients,
                    'storage_gb': self.current_storage_gb
                }
            },
            'features': self.enabled_features,
            'is_active': self.is_active,
            'is_verified': self.is_verified,
            'trial_ends_at': self.trial_ends_at.isoformat() if self.trial_ends_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class OrganizationMember(db.Model):
    """Members of an organization with roles"""
    __tablename__ = 'organization_members'
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Role
    role = db.Column(db.String(50), nullable=False)
    # owner, admin, coach_manager, coach, billing_admin, member
    
    # Department/Team
    department = db.Column(db.String(100))
    team = db.Column(db.String(100))
    
    # Permissions
    permissions = db.Column(db.JSON, default=[])
    # ["manage_coaches", "view_billing", "manage_settings", "access_api"]
    
    # Manager
    reports_to_id = db.Column(db.Integer, db.ForeignKey('organization_members.id'))
    
    # Status
    status = db.Column(db.String(50), default='active')  # active, inactive, suspended
    
    # Employment
    employee_id = db.Column(db.String(100))
    job_title = db.Column(db.String(255))
    start_date = db.Column(db.Date)
    
    # Timestamps
    joined_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_active_at = db.Column(db.DateTime)
    
    # Relationships
    organization = db.relationship('Organization', backref='members')
    user = db.relationship('User', backref='organization_memberships')
    reports_to = db.relationship('OrganizationMember', remote_side=[id], backref='direct_reports')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('organization_id', 'user_id', name='uq_org_user'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'user_id': self.user_id,
            'role': self.role,
            'department': self.department,
            'team': self.team,
            'permissions': self.permissions,
            'reports_to_id': self.reports_to_id,
            'status': self.status,
            'employment': {
                'employee_id': self.employee_id,
                'job_title': self.job_title,
                'start_date': self.start_date.isoformat() if self.start_date else None
            },
            'joined_at': self.joined_at.isoformat() if self.joined_at else None,
            'last_active_at': self.last_active_at.isoformat() if self.last_active_at else None
        }


class WhiteLabelBranding(db.Model):
    """White label branding configuration"""
    __tablename__ = 'white_label_branding'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False, unique=True)
    
    # Brand Identity
    brand_name = db.Column(db.String(255))
    tagline = db.Column(db.String(500))
    
    # Logos
    logo_url = db.Column(db.String(500))
    logo_dark_url = db.Column(db.String(500))  # For dark mode
    favicon_url = db.Column(db.String(500))
    
    # Colors
    primary_color = db.Column(db.String(7))  # Hex color
    secondary_color = db.Column(db.String(7))
    accent_color = db.Column(db.String(7))
    background_color = db.Column(db.String(7))
    text_color = db.Column(db.String(7))
    
    # Typography
    font_family = db.Column(db.String(100))
    heading_font = db.Column(db.String(100))
    
    # Custom CSS
    custom_css = db.Column(db.Text)
    
    # Email Branding
    email_logo_url = db.Column(db.String(500))
    email_footer_text = db.Column(db.Text)
    email_signature = db.Column(db.Text)
    
    # Contact Info (displayed to end users)
    support_email = db.Column(db.String(255))
    support_phone = db.Column(db.String(50))
    support_url = db.Column(db.String(500))
    
    # Legal
    terms_url = db.Column(db.String(500))
    privacy_url = db.Column(db.String(500))
    
    # Social Media
    social_links = db.Column(db.JSON, default={})
    # {"facebook": "...", "twitter": "...", "instagram": "...", "linkedin": "..."}
    
    # Custom Domain
    custom_domain = db.Column(db.String(255))
    domain_verified = db.Column(db.Boolean, default=False)
    domain_verified_at = db.Column(db.DateTime)
    
    # Features
    hide_coachconnect_branding = db.Column(db.Boolean, default=False)
    custom_login_page = db.Column(db.Boolean, default=False)
    custom_dashboard = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    organization = db.relationship('Organization', backref='white_label')
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'brand': {
                'name': self.brand_name,
                'tagline': self.tagline
            },
            'logos': {
                'primary': self.logo_url,
                'dark': self.logo_dark_url,
                'favicon': self.favicon_url,
                'email': self.email_logo_url
            },
            'colors': {
                'primary': self.primary_color,
                'secondary': self.secondary_color,
                'accent': self.accent_color,
                'background': self.background_color,
                'text': self.text_color
            },
            'typography': {
                'body': self.font_family,
                'heading': self.heading_font
            },
            'contact': {
                'support_email': self.support_email,
                'support_phone': self.support_phone,
                'support_url': self.support_url
            },
            'legal': {
                'terms_url': self.terms_url,
                'privacy_url': self.privacy_url
            },
            'social': self.social_links,
            'domain': {
                'custom': self.custom_domain,
                'verified': self.domain_verified,
                'verified_at': self.domain_verified_at.isoformat() if self.domain_verified_at else None
            },
            'features': {
                'hide_coachconnect': self.hide_coachconnect_branding,
                'custom_login': self.custom_login_page,
                'custom_dashboard': self.custom_dashboard
            }
        }


class CustomDomain(db.Model):
    """Custom domain configuration"""
    __tablename__ = 'custom_domains'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False)
    
    # Domain Info
    domain = db.Column(db.String(255), unique=True, nullable=False, index=True)
    subdomain = db.Column(db.String(100))  # If using subdomain.coachconnect.com
    
    # Verification
    verification_token = db.Column(db.String(255))
    verification_method = db.Column(db.String(50))  # dns_txt, dns_cname, file_upload
    is_verified = db.Column(db.Boolean, default=False)
    verified_at = db.Column(db.DateTime)
    
    # DNS Configuration
    dns_records = db.Column(db.JSON, default=[])
    # [{"type": "CNAME", "name": "@", "value": "proxy.coachconnect.com"}]
    
    # SSL/TLS
    ssl_enabled = db.Column(db.Boolean, default=False)
    ssl_certificate = db.Column(db.Text)  # Encrypted
    ssl_expires_at = db.Column(db.DateTime)
    auto_renew_ssl = db.Column(db.Boolean, default=True)
    
    # Routing
    is_primary = db.Column(db.Boolean, default=False)  # Primary domain for org
    redirect_to_primary = db.Column(db.Boolean, default=True)
    
    # Status
    status = db.Column(db.String(50), default='pending')  # pending, active, suspended, error
    last_error = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_checked_at = db.Column(db.DateTime)
    
    # Relationships
    organization = db.relationship('Organization', backref='custom_domains')
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'domain': self.domain,
            'subdomain': self.subdomain,
            'verification': {
                'token': self.verification_token,
                'method': self.verification_method,
                'is_verified': self.is_verified,
                'verified_at': self.verified_at.isoformat() if self.verified_at else None
            },
            'dns_records': self.dns_records,
            'ssl': {
                'enabled': self.ssl_enabled,
                'expires_at': self.ssl_expires_at.isoformat() if self.ssl_expires_at else None,
                'auto_renew': self.auto_renew_ssl
            },
            'routing': {
                'is_primary': self.is_primary,
                'redirect_to_primary': self.redirect_to_primary
            },
            'status': self.status,
            'last_error': self.last_error,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class TeamHierarchy(db.Model):
    """Team/Department structure within organization"""
    __tablename__ = 'team_hierarchies'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False)
    
    # Team Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    team_type = db.Column(db.String(50))  # department, division, team, group
    
    # Hierarchy
    parent_team_id = db.Column(db.Integer, db.ForeignKey('team_hierarchies.id'))
    level = db.Column(db.Integer, default=0)  # 0 = top level
    
    # Leadership
    team_lead_id = db.Column(db.Integer, db.ForeignKey('organization_members.id'))
    
    # Members
    member_count = db.Column(db.Integer, default=0)
    
    # Settings
    settings = db.Column(db.JSON, default={})
    # {"default_permissions": [], "auto_assign_coaches": true}
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    organization = db.relationship('Organization', backref='teams')
    parent_team = db.relationship('TeamHierarchy', remote_side=[id], backref='sub_teams')
    team_lead = db.relationship('OrganizationMember', backref='led_teams')
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'name': self.name,
            'description': self.description,
            'team_type': self.team_type,
            'hierarchy': {
                'parent_team_id': self.parent_team_id,
                'level': self.level
            },
            'team_lead_id': self.team_lead_id,
            'member_count': self.member_count,
            'settings': self.settings,
            'is_active': self.is_active,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
