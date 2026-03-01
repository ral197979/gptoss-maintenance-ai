"""
Stripe Account Model - Stripe Connect Integration
CoachConnect v6.0.0

Database model for coach Stripe Connect accounts
"""

from app import db
from datetime import datetime


class StripeAccount(db.Model):
    """Coach Stripe Connect Account"""
    
    __tablename__ = 'stripe_accounts'
    
    id = db.Column(db.Integer, primary_key=True)
    tenant_id = db.Column(db.Integer, db.ForeignKey("tenants.id"), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, unique=True)
    
    # Stripe account details
    stripe_account_id = db.Column(db.String(255), unique=True, nullable=False, index=True)
    stripe_account_type = db.Column(db.String(20))  # 'express', 'standard', 'custom'
    
    # Onboarding status
    charges_enabled = db.Column(db.Boolean, default=False)
    payouts_enabled = db.Column(db.Boolean, default=False)
    details_submitted = db.Column(db.Boolean, default=False)
    
    # Account info
    email = db.Column(db.String(120))
    country = db.Column(db.String(2))  # ISO country code
    currency = db.Column(db.String(3), default='USD')  # ISO currency code
    
    # Payout settings
    payout_schedule = db.Column(db.String(20), default='daily')  # 'daily', 'weekly', 'monthly', 'manual'
    payout_delay_days = db.Column(db.Integer, default=2)
    
    # Status
    account_status = db.Column(db.String(20), default='pending')  # 'pending', 'active', 'restricted', 'disabled'
    verification_status = db.Column(db.String(20))  # 'unverified', 'pending', 'verified'
    
    # Metadata
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref=db.backref('stripe_account', uselist=False))
    
    # Indexes
    __table_args__ = (
        db.Index('idx_user_status', 'user_id', 'account_status'),
        {'extend_existing': True},
    )
    
    def __repr__(self):
        return f'<StripeAccount user_id={self.user_id} stripe_account_id={self.stripe_account_id}>'
    
    def is_fully_onboarded(self):
        """Check if account is fully onboarded"""
        return self.charges_enabled and self.payouts_enabled and self.details_submitted
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'user_id': self.user_id,
            'stripe_account_id': self.stripe_account_id,
            'stripe_account_type': self.stripe_account_type,
            'charges_enabled': self.charges_enabled,
            'payouts_enabled': self.payouts_enabled,
            'details_submitted': self.details_submitted,
            'email': self.email,
            'country': self.country,
            'currency': self.currency,
            'payout_schedule': self.payout_schedule,
            'payout_delay_days': self.payout_delay_days,
            'account_status': self.account_status,
            'verification_status': self.verification_status,
            'is_fully_onboarded': self.is_fully_onboarded(),
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }
