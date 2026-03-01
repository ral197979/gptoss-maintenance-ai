"""
Integration Marketplace Models - v6.13.0
Core integration infrastructure for third-party service connections
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class IntegrationProvider(db.Model):
    """Available integration providers"""
    __tablename__ = 'integration_providers'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Provider Info
    name = db.Column(db.String(255), nullable=False, unique=True)
    display_name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    category = db.Column(db.String(100))  # calendar, payment, crm, communication, wearable, video, marketing, analytics
    
    # Branding
    logo_url = db.Column(db.String(500))
    primary_color = db.Column(db.String(7))  # Hex color
    
    # Technical
    auth_type = db.Column(db.String(50))  # oauth2, api_key, basic, custom
    api_base_url = db.Column(db.String(500))
    documentation_url = db.Column(db.String(500))
    
    # OAuth Configuration
    oauth_authorize_url = db.Column(db.String(500))
    oauth_token_url = db.Column(db.String(500))
    oauth_scopes = db.Column(JSON, default=[])
    
    # Features
    features = db.Column(JSON, default=[])
    # Example: ["calendar_sync", "two_way_sync", "webhooks", "batch_operations"]
    
    # Webhooks
    supports_webhooks = db.Column(db.Boolean, default=False)
    webhook_events = db.Column(JSON, default=[])
    
    # Rate Limits
    rate_limit_per_minute = db.Column(db.Integer)
    rate_limit_per_hour = db.Column(db.Integer)
    
    # Pricing
    requires_subscription = db.Column(db.Boolean, default=False)
    pricing_tier = db.Column(db.String(50))  # free, basic, premium, enterprise
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_beta = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'display_name': self.display_name,
            'description': self.description,
            'category': self.category,
            'branding': {
                'logo_url': self.logo_url,
                'primary_color': self.primary_color
            },
            'auth_type': self.auth_type,
            'api_base_url': self.api_base_url,
            'documentation_url': self.documentation_url,
            'oauth': {
                'authorize_url': self.oauth_authorize_url,
                'token_url': self.oauth_token_url,
                'scopes': self.oauth_scopes
            } if self.auth_type == 'oauth2' else None,
            'features': self.features,
            'webhooks': {
                'supported': self.supports_webhooks,
                'events': self.webhook_events
            },
            'rate_limits': {
                'per_minute': self.rate_limit_per_minute,
                'per_hour': self.rate_limit_per_hour
            },
            'pricing': {
                'requires_subscription': self.requires_subscription,
                'tier': self.pricing_tier
            },
            'is_active': self.is_active,
            'is_beta': self.is_beta
        }


class UserIntegration(db.Model):
    """User's connected integrations"""
    __tablename__ = 'user_integrations'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    provider_id = db.Column(db.Integer, db.ForeignKey('integration_providers.id'), nullable=False)
    
    # Connection Info
    connection_name = db.Column(db.String(255))  # User-friendly name
    external_account_id = db.Column(db.String(255))  # ID in external system
    external_account_email = db.Column(db.String(255))
    
    # Status
    status = db.Column(db.String(50), default='connected')  # connected, disconnected, error, expired
    
    # Sync Settings
    sync_enabled = db.Column(db.Boolean, default=True)
    sync_frequency_minutes = db.Column(db.Integer, default=15)
    last_sync_at = db.Column(db.DateTime)
    next_sync_at = db.Column(db.DateTime)
    
    # Sync Statistics
    total_syncs = db.Column(db.Integer, default=0)
    successful_syncs = db.Column(db.Integer, default=0)
    failed_syncs = db.Column(db.Integer, default=0)
    
    # Error Tracking
    last_error = db.Column(db.Text)
    error_count = db.Column(db.Integer, default=0)
    
    # Configuration
    settings = db.Column(JSON, default={})
    # Example: {"calendar_id": "primary", "sync_past_days": 30, "sync_future_days": 90}
    
    # Timestamps
    connected_at = db.Column(db.DateTime, default=datetime.utcnow)
    disconnected_at = db.Column(db.DateTime)
    
    # Relationships
    user = db.relationship('User', backref='integrations')
    provider = db.relationship('IntegrationProvider', backref='user_connections')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('user_id', 'provider_id', 'external_account_id', name='uq_user_provider_account'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'provider_id': self.provider_id,
            'connection_name': self.connection_name,
            'external_account': {
                'id': self.external_account_id,
                'email': self.external_account_email
            },
            'status': self.status,
            'sync': {
                'enabled': self.sync_enabled,
                'frequency_minutes': self.sync_frequency_minutes,
                'last_sync': self.last_sync_at.isoformat() if self.last_sync_at else None,
                'next_sync': self.next_sync_at.isoformat() if self.next_sync_at else None
            },
            'statistics': {
                'total_syncs': self.total_syncs,
                'successful_syncs': self.successful_syncs,
                'failed_syncs': self.failed_syncs,
                'success_rate': round((self.successful_syncs / self.total_syncs * 100), 1) if self.total_syncs > 0 else 0
            },
            'errors': {
                'last_error': self.last_error,
                'count': self.error_count
            },
            'settings': self.settings,
            'connected_at': self.connected_at.isoformat() if self.connected_at else None
        }


class IntegrationCredential(db.Model):
    """Encrypted credentials for integrations"""
    __tablename__ = 'integration_credentials'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    integration_id = db.Column(db.Integer, db.ForeignKey('user_integrations.id'), nullable=False)
    
    # Credentials (encrypted)
    access_token = db.Column(db.Text)  # Encrypted
    refresh_token = db.Column(db.Text)  # Encrypted
    api_key = db.Column(db.Text)  # Encrypted
    api_secret = db.Column(db.Text)  # Encrypted
    
    # Token Management
    token_type = db.Column(db.String(50), default='Bearer')
    expires_at = db.Column(db.DateTime)
    scope = db.Column(db.String(500))
    
    # Additional Auth Data
    auth_data = db.Column(JSON, default={})  # Other auth params (encrypted)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    integration = db.relationship('UserIntegration', backref='credentials')
    
    def to_dict(self, include_secrets=False):
        result = {
            'id': self.id,
            'integration_id': self.integration_id,
            'token_type': self.token_type,
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'scope': self.scope,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
        
        if include_secrets:
            result['access_token'] = self.access_token  # Would be decrypted
            result['refresh_token'] = self.refresh_token
        
        return result


class IntegrationSync(db.Model):
    """Sync history and logs"""
    __tablename__ = 'integration_syncs'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    integration_id = db.Column(db.Integer, db.ForeignKey('user_integrations.id'), nullable=False)
    
    # Sync Info
    sync_type = db.Column(db.String(50))  # full, incremental, webhook
    sync_direction = db.Column(db.String(50))  # inbound, outbound, bidirectional
    
    # Execution
    started_at = db.Column(db.DateTime, default=datetime.utcnow)
    completed_at = db.Column(db.DateTime)
    duration_seconds = db.Column(db.Integer)
    
    # Results
    status = db.Column(db.String(50))  # success, partial, failed
    items_processed = db.Column(db.Integer, default=0)
    items_created = db.Column(db.Integer, default=0)
    items_updated = db.Column(db.Integer, default=0)
    items_deleted = db.Column(db.Integer, default=0)
    items_failed = db.Column(db.Integer, default=0)
    
    # Error Details
    error_message = db.Column(db.Text)
    error_details = db.Column(JSON)
    
    # Metadata
    trigger = db.Column(db.String(50))  # manual, scheduled, webhook, real_time
    extra_data = db.Column('metadata', JSON, default={})
    
    # Relationships
    integration = db.relationship('UserIntegration', backref='sync_history')
    
    def to_dict(self):
        return {
            'id': self.id,
            'integration_id': self.integration_id,
            'sync_type': self.sync_type,
            'sync_direction': self.sync_direction,
            'execution': {
                'started_at': self.started_at.isoformat() if self.started_at else None,
                'completed_at': self.completed_at.isoformat() if self.completed_at else None,
                'duration_seconds': self.duration_seconds
            },
            'status': self.status,
            'results': {
                'processed': self.items_processed,
                'created': self.items_created,
                'updated': self.items_updated,
                'deleted': self.items_deleted,
                'failed': self.items_failed
            },
            'error': {
                'message': self.error_message,
                'details': self.error_details
            } if self.error_message else None,
            'trigger': self.trigger,
            'metadata': self.extra_data
        }


class IntegrationWebhook(db.Model):
    """Webhook configurations for integrations"""
    __tablename__ = 'integration_webhooks'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    integration_id = db.Column(db.Integer, db.ForeignKey('user_integrations.id'), nullable=False)
    
    # Webhook Info
    webhook_url = db.Column(db.String(500), nullable=False)
    webhook_secret = db.Column(db.String(255))  # For signature verification
    external_webhook_id = db.Column(db.String(255))  # ID in external system
    
    # Events
    subscribed_events = db.Column(JSON, default=[])
    # Example: ["booking.created", "booking.updated", "booking.cancelled"]
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Delivery Stats
    total_deliveries = db.Column(db.Integer, default=0)
    successful_deliveries = db.Column(db.Integer, default=0)
    failed_deliveries = db.Column(db.Integer, default=0)
    last_delivery_at = db.Column(db.DateTime)
    last_failure_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    integration = db.relationship('UserIntegration', backref='webhooks')
    
    def to_dict(self):
        return {
            'id': self.id,
            'integration_id': self.integration_id,
            'webhook_url': self.webhook_url,
            'external_webhook_id': self.external_webhook_id,
            'subscribed_events': self.subscribed_events,
            'is_active': self.is_active,
            'statistics': {
                'total_deliveries': self.total_deliveries,
                'successful_deliveries': self.successful_deliveries,
                'failed_deliveries': self.failed_deliveries,
                'success_rate': round((self.successful_deliveries / self.total_deliveries * 100), 1) if self.total_deliveries > 0 else 0
            },
            'last_delivery': self.last_delivery_at.isoformat() if self.last_delivery_at else None,
            'last_failure': self.last_failure_at.isoformat() if self.last_failure_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class IntegrationMapping(db.Model):
    """Field mappings between CoachConnect and external systems"""
    __tablename__ = 'integration_mappings'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    integration_id = db.Column(db.Integer, db.ForeignKey('user_integrations.id'), nullable=False)
    
    # Mapping Info
    entity_type = db.Column(db.String(100), nullable=False)  # booking, client, coach, event
    mapping_direction = db.Column(db.String(50))  # inbound, outbound, bidirectional
    
    # Field Mappings
    field_mappings = db.Column(JSON, nullable=False)
    # Example: {
    #   "email": "contact.email",
    #   "phone": "contact.phone",
    #   "booking_date": "event.start_time"
    # }
    
    # Transformation Rules
    transformations = db.Column(JSON, default={})
    # Example: {
    #   "phone": {"type": "format", "pattern": "e164"},
    #   "booking_date": {"type": "timezone", "from": "UTC", "to": "America/New_York"}
    # }
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    integration = db.relationship('UserIntegration', backref='mappings')
    
    def to_dict(self):
        return {
            'id': self.id,
            'integration_id': self.integration_id,
            'entity_type': self.entity_type,
            'mapping_direction': self.mapping_direction,
            'field_mappings': self.field_mappings,
            'transformations': self.transformations,
            'is_active': self.is_active,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
