"""
Mobile Device & PWA Models - v6.11.0
Device registration, PWA installation, and mobile app configuration
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class MobileDevice(db.Model):
    """Registered mobile devices"""
    __tablename__ = 'mobile_devices'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Device Info
    device_id = db.Column(db.String(255), unique=True, nullable=False, index=True)
    device_name = db.Column(db.String(255))
    device_type = db.Column(db.String(50))  # ios, android, web
    os_version = db.Column(db.String(50))
    app_version = db.Column(db.String(50))
    
    # Browser/Platform
    browser = db.Column(db.String(100))
    user_agent = db.Column(db.String(500))
    platform = db.Column(db.String(100))
    
    # PWA Info
    is_pwa_installed = db.Column(db.Boolean, default=False)
    pwa_install_date = db.Column(db.DateTime)
    pwa_display_mode = db.Column(db.String(50))  # standalone, browser, fullscreen
    
    # Capabilities
    supports_push = db.Column(db.Boolean, default=False)
    supports_biometric = db.Column(db.Boolean, default=False)
    supports_camera = db.Column(db.Boolean, default=False)
    supports_geolocation = db.Column(db.Boolean, default=False)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    last_seen_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Timestamps
    registered_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='mobile_devices')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'device_id': self.device_id,
            'device_name': self.device_name,
            'device_type': self.device_type,
            'os_version': self.os_version,
            'app_version': self.app_version,
            'pwa': {
                'installed': self.is_pwa_installed,
                'install_date': self.pwa_install_date.isoformat() if self.pwa_install_date else None,
                'display_mode': self.pwa_display_mode
            },
            'capabilities': {
                'push': self.supports_push,
                'biometric': self.supports_biometric,
                'camera': self.supports_camera,
                'geolocation': self.supports_geolocation
            },
            'is_active': self.is_active,
            'last_seen': self.last_seen_at.isoformat() if self.last_seen_at else None,
            'registered_at': self.registered_at.isoformat() if self.registered_at else None
        }


class PushSubscription(db.Model):
    """Web Push notification subscriptions"""
    __tablename__ = 'push_subscriptions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    device_id = db.Column(db.Integer, db.ForeignKey('mobile_devices.id'))
    
    # Subscription Info (Web Push API format)
    endpoint = db.Column(db.String(500), unique=True, nullable=False)
    p256dh_key = db.Column(db.String(255), nullable=False)  # Public key
    auth_key = db.Column(db.String(255), nullable=False)  # Auth secret
    
    # Notification Preferences
    enabled = db.Column(db.Boolean, default=True)
    notification_types = db.Column(JSON, default=['bookings', 'messages', 'reminders'])
    
    # Status
    is_valid = db.Column(db.Boolean, default=True)
    last_notification_at = db.Column(db.DateTime)
    failure_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    expires_at = db.Column(db.DateTime)
    
    # Relationships
    user = db.relationship('User', backref='push_subscriptions')
    device = db.relationship('MobileDevice', backref='push_subscription')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'device_id': self.device_id,
            'endpoint': self.endpoint,
            'enabled': self.enabled,
            'notification_types': self.notification_types,
            'is_valid': self.is_valid,
            'last_notification': self.last_notification_at.isoformat() if self.last_notification_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class BiometricCredential(db.Model):
    """Biometric authentication credentials (WebAuthn)"""
    __tablename__ = 'biometric_credentials'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    device_id = db.Column(db.Integer, db.ForeignKey('mobile_devices.id'))
    
    # WebAuthn Info
    credential_id = db.Column(db.String(255), unique=True, nullable=False, index=True)
    public_key = db.Column(db.Text, nullable=False)
    aaguid = db.Column(db.String(100))  # Authenticator identifier
    
    # Credential Metadata
    credential_type = db.Column(db.String(50), default='public-key')
    transports = db.Column(JSON, default=['internal'])  # internal, usb, nfc, ble
    
    # Biometric Type
    biometric_type = db.Column(db.String(50))  # fingerprint, face, iris
    
    # Usage Tracking
    sign_count = db.Column(db.Integer, default=0)
    last_used_at = db.Column(db.DateTime)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='biometric_credentials')
    device = db.relationship('MobileDevice', backref='biometric_credentials')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'device_id': self.device_id,
            'credential_id': self.credential_id,
            'biometric_type': self.biometric_type,
            'transports': self.transports,
            'sign_count': self.sign_count,
            'last_used': self.last_used_at.isoformat() if self.last_used_at else None,
            'is_active': self.is_active,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class QuickAction(db.Model):
    """User-configured quick actions"""
    __tablename__ = 'quick_actions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Action Info
    action_type = db.Column(db.String(50), nullable=False)  # book_session, quick_note, view_schedule
    action_label = db.Column(db.String(100), nullable=False)
    action_icon = db.Column(db.String(50))
    
    # Configuration
    action_config = db.Column(JSON, default={})
    # Example: {"coach_id": 123, "specialty": "fitness", "duration": 60}
    
    # Display
    display_order = db.Column(db.Integer, default=0)
    is_pinned = db.Column(db.Boolean, default=False)
    
    # Usage
    use_count = db.Column(db.Integer, default=0)
    last_used_at = db.Column(db.DateTime)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='quick_actions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'action_type': self.action_type,
            'label': self.action_label,
            'icon': self.action_icon,
            'config': self.action_config,
            'display_order': self.display_order,
            'is_pinned': self.is_pinned,
            'use_count': self.use_count,
            'last_used': self.last_used_at.isoformat() if self.last_used_at else None,
            'is_active': self.is_active,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
