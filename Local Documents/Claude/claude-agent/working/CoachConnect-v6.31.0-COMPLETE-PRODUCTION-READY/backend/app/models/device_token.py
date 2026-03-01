"""Device Token Model - Push Notifications"""
from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSONB

class DeviceToken(db.Model):
    __tablename__ = 'device_tokens'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    tenant_id = db.Column(db.Integer, db.ForeignKey('tenants.id'))
    
    token = db.Column(db.String(500), unique=True, nullable=False, index=True)
    platform = db.Column(db.String(20), nullable=False)  # 'ios', 'android', 'web'
    
    device_info = db.Column(JSONB, default={})
    is_active = db.Column(db.Boolean, default=True)
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_used_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    user = db.relationship('User', backref=db.backref('device_tokens', lazy='dynamic'))
    
    def to_dict(self):
        return {
            'id': self.id,
            'platform': self.platform,
            'is_active': self.is_active,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
