"""Pricing Tier Model"""
from app import db

class PricingTier(db.Model):
    __tablename__ = 'pricing_tiers'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(50), unique=True, nullable=False)
    display_name = db.Column(db.String(100))
    
    price_monthly = db.Column(db.Integer, default=0)  # in cents
    requests_per_month = db.Column(db.Integer)
    rate_limit_per_minute = db.Column(db.Integer)
    
    features = db.Column(db.JSON, default=[])
    
    stripe_price_id = db.Column(db.String(100))
    
    is_active = db.Column(db.Boolean, default=True)
    sort_order = db.Column(db.Integer, default=0)
    
    def to_dict(self):
        return {
            'name': self.name,
            'display_name': self.display_name,
            'price_monthly': self.price_monthly / 100,
            'requests_per_month': self.requests_per_month,
            'rate_limit_per_minute': self.rate_limit_per_minute,
            'features': self.features
        }
