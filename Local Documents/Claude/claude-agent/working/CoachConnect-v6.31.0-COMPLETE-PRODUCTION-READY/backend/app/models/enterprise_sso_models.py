"""
Enterprise SSO & Authentication Models - v6.16.0
SAML, OAuth, SSO providers, and enterprise authentication
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class SSOProvider(db.Model):
    """SSO provider configuration for organizations"""
    __tablename__ = 'sso_providers'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False)
    
    # Provider Info
    provider_name = db.Column(db.String(100), nullable=False)
    provider_type = db.Column(db.String(50), nullable=False)  # saml, oauth2, oidc, ldap
    
    # Display
    display_name = db.Column(db.String(255))
    logo_url = db.Column(db.String(500))
    
    # SAML Configuration
    saml_entity_id = db.Column(db.String(500))
    saml_sso_url = db.Column(db.String(500))
    saml_slo_url = db.Column(db.String(500))
    saml_certificate = db.Column(db.Text)
    saml_sign_requests = db.Column(db.Boolean, default=True)
    
    # OAuth2/OIDC Configuration
    oauth_client_id = db.Column(db.String(255))
    oauth_client_secret = db.Column(db.Text)  # Encrypted
    oauth_authorize_url = db.Column(db.String(500))
    oauth_token_url = db.Column(db.String(500))
    oauth_userinfo_url = db.Column(db.String(500))
    oauth_scopes = db.Column(db.JSON, default=[])
    
    # LDAP Configuration
    ldap_url = db.Column(db.String(500))
    ldap_bind_dn = db.Column(db.String(255))
    ldap_bind_password = db.Column(db.Text)  # Encrypted
    ldap_user_search_base = db.Column(db.String(255))
    ldap_user_filter = db.Column(db.String(255))
    
    # Attribute Mapping
    attribute_mapping = db.Column(db.JSON, default={})
    # {"email": "mail", "first_name": "givenName", "last_name": "sn", "groups": "memberOf"}
    
    # Settings
    is_default = db.Column(db.Boolean, default=False)
    auto_provision_users = db.Column(db.Boolean, default=True)
    default_role = db.Column(db.String(50), default='member')
    allowed_domains = db.Column(db.JSON, default=[])  # ["@company.com"]
    
    # Security
    require_mfa = db.Column(db.Boolean, default=False)
    session_timeout_minutes = db.Column(db.Integer, default=480)  # 8 hours
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Stats
    total_logins = db.Column(db.Integer, default=0)
    last_login_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    organization = db.relationship('Organization', backref='sso_providers')
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'provider_name': self.provider_name,
            'provider_type': self.provider_type,
            'display_name': self.display_name,
            'logo_url': self.logo_url,
            'saml': {
                'entity_id': self.saml_entity_id,
                'sso_url': self.saml_sso_url,
                'sign_requests': self.saml_sign_requests
            } if self.provider_type == 'saml' else None,
            'oauth': {
                'client_id': self.oauth_client_id,
                'authorize_url': self.oauth_authorize_url,
                'scopes': self.oauth_scopes
            } if self.provider_type in ['oauth2', 'oidc'] else None,
            'attribute_mapping': self.attribute_mapping,
            'settings': {
                'is_default': self.is_default,
                'auto_provision': self.auto_provision_users,
                'default_role': self.default_role,
                'allowed_domains': self.allowed_domains,
                'require_mfa': self.require_mfa,
                'session_timeout': self.session_timeout_minutes
            },
            'is_active': self.is_active,
            'stats': {
                'total_logins': self.total_logins,
                'last_login': self.last_login_at.isoformat() if self.last_login_at else None
            }
        }


class SSOSession(db.Model):
    """SSO login sessions"""
    __tablename__ = 'sso_sessions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    provider_id = db.Column(db.Integer, db.ForeignKey('sso_providers.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Session Info
    session_id = db.Column(db.String(255), unique=True, nullable=False, index=True)
    saml_session_index = db.Column(db.String(255))  # For SAML SLO
    
    # Authentication
    authenticated_at = db.Column(db.DateTime, default=datetime.utcnow)
    expires_at = db.Column(db.DateTime, nullable=False)
    
    # Client Info
    ip_address = db.Column(db.String(50))
    user_agent = db.Column(db.String(500))
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    terminated_at = db.Column(db.DateTime)
    termination_reason = db.Column(db.String(100))  # logout, timeout, admin_terminated, security
    
    # MFA
    mfa_verified = db.Column(db.Boolean, default=False)
    mfa_method = db.Column(db.String(50))  # totp, sms, email
    
    # Timestamps
    last_activity_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    provider = db.relationship('SSOProvider', backref='sessions')
    user = db.relationship('User', backref='sso_sessions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'provider_id': self.provider_id,
            'user_id': self.user_id,
            'session_id': self.session_id,
            'authenticated_at': self.authenticated_at.isoformat() if self.authenticated_at else None,
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'client': {
                'ip': self.ip_address,
                'user_agent': self.user_agent
            },
            'is_active': self.is_active,
            'mfa_verified': self.mfa_verified,
            'last_activity': self.last_activity_at.isoformat() if self.last_activity_at else None
        }


class DirectorySync(db.Model):
    """Directory synchronization (e.g., Azure AD, Okta)"""
    __tablename__ = 'directory_syncs'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False)
    
    # Provider
    provider = db.Column(db.String(100), nullable=False)  # azure_ad, okta, google_workspace, jumpcloud
    
    # Configuration
    sync_enabled = db.Column(db.Boolean, default=True)
    sync_frequency_hours = db.Column(db.Integer, default=24)
    
    # Credentials (encrypted)
    api_endpoint = db.Column(db.String(500))
    api_key = db.Column(db.Text)  # Encrypted
    api_secret = db.Column(db.Text)  # Encrypted
    tenant_id = db.Column(db.String(255))
    
    # Sync Settings
    sync_users = db.Column(db.Boolean, default=True)
    sync_groups = db.Column(db.Boolean, default=True)
    sync_deactivations = db.Column(db.Boolean, default=True)
    
    # Filtering
    included_groups = db.Column(db.JSON, default=[])  # Only sync users in these groups
    excluded_groups = db.Column(db.JSON, default=[])
    
    # Mapping
    group_to_role_mapping = db.Column(db.JSON, default={})
    # {"Engineering": "coach", "Admins": "admin"}
    
    # Status
    last_sync_at = db.Column(db.DateTime)
    next_sync_at = db.Column(db.DateTime)
    sync_status = db.Column(db.String(50))  # success, partial, failed
    last_error = db.Column(db.Text)
    
    # Stats
    total_syncs = db.Column(db.Integer, default=0)
    users_synced = db.Column(db.Integer, default=0)
    users_added = db.Column(db.Integer, default=0)
    users_updated = db.Column(db.Integer, default=0)
    users_deactivated = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    organization = db.relationship('Organization', backref='directory_sync')
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'provider': self.provider,
            'sync': {
                'enabled': self.sync_enabled,
                'frequency_hours': self.sync_frequency_hours,
                'last_sync': self.last_sync_at.isoformat() if self.last_sync_at else None,
                'next_sync': self.next_sync_at.isoformat() if self.next_sync_at else None,
                'status': self.sync_status
            },
            'settings': {
                'sync_users': self.sync_users,
                'sync_groups': self.sync_groups,
                'sync_deactivations': self.sync_deactivations
            },
            'filtering': {
                'included_groups': self.included_groups,
                'excluded_groups': self.excluded_groups
            },
            'stats': {
                'total_syncs': self.total_syncs,
                'users_synced': self.users_synced,
                'added': self.users_added,
                'updated': self.users_updated,
                'deactivated': self.users_deactivated
            },
            'last_error': self.last_error
        }


class MFAConfiguration(db.Model):
    """Multi-factor authentication settings"""
    __tablename__ = 'mfa_configurations'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False, unique=True)
    
    # Enforcement
    enforce_mfa = db.Column(db.Boolean, default=False)
    enforce_for_roles = db.Column(db.JSON, default=[])  # ["admin", "owner"]
    grace_period_days = db.Column(db.Integer, default=14)
    
    # Methods
    allowed_methods = db.Column(db.JSON, default=['totp', 'sms', 'email'])
    # totp (authenticator app), sms, email, hardware_token, backup_codes
    
    preferred_method = db.Column(db.String(50), default='totp')
    
    # TOTP Settings
    totp_issuer = db.Column(db.String(255))
    totp_digits = db.Column(db.Integer, default=6)
    totp_period = db.Column(db.Integer, default=30)
    
    # SMS Settings
    sms_provider = db.Column(db.String(50))  # twilio, aws_sns
    
    # Backup Codes
    backup_codes_count = db.Column(db.Integer, default=10)
    
    # Session
    remember_device_days = db.Column(db.Integer, default=30)
    require_mfa_frequency_days = db.Column(db.Integer, default=0)  # 0 = every login
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    organization = db.relationship('Organization', backref='mfa_config')
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'enforcement': {
                'enforce_mfa': self.enforce_mfa,
                'enforce_for_roles': self.enforce_for_roles,
                'grace_period_days': self.grace_period_days
            },
            'methods': {
                'allowed': self.allowed_methods,
                'preferred': self.preferred_method
            },
            'totp': {
                'issuer': self.totp_issuer,
                'digits': self.totp_digits,
                'period': self.totp_period
            },
            'session': {
                'remember_device_days': self.remember_device_days,
                'require_frequency_days': self.require_mfa_frequency_days
            }
        }
