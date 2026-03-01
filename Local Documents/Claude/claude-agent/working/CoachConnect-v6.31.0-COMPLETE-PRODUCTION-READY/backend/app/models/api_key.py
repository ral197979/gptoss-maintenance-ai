"""API Key Model - API Monetization"""
from app import db
from datetime import datetime
import secrets

class APIKey(db.Model):
    __tablename__ = 'api_keys'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    tenant_id = db.Column(db.Integer, db.ForeignKey('tenants.id'))
    
    key = db.Column(db.String(64), unique=True, nullable=False, index=True)
    name = db.Column(db.String(200), nullable=False)
    
    tier = db.Column(db.String(50), default='free')  # free, starter, professional, enterprise
    rate_limit = db.Column(db.Integer, default=60)  # requests per minute
    monthly_quota = db.Column(db.Integer, default=1000)  # requests per month
    
    current_usage = db.Column(db.Integer, default=0)
    last_reset_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    is_active = db.Column(db.Boolean, default=True)
    last_used_at = db.Column(db.DateTime)
    
    stripe_subscription_id = db.Column(db.String(100))
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    user = db.relationship('User', backref=db.backref('api_keys', lazy='dynamic'))
    
    @staticmethod
    def generate_key():
        return 'cc_' + secrets.token_urlsafe(32)
    
    def to_dict(self, include_key=False):
        data = {
            'id': self.id,
            'name': self.name,
            'tier': self.tier,
            'rate_limit': self.rate_limit,
            'monthly_quota': self.monthly_quota,
            'current_usage': self.current_usage,
            'is_active': self.is_active,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
        if include_key:
            data['key'] = self.key
        return data
    
    def is_over_quota(self):
        return self.current_usage >= self.monthly_quota
    
    def reset_usage(self):
        self.current_usage = 0
        self.last_reset_at = datetime.utcnow()
