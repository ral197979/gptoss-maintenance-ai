"""
Referral Model - Referral Program System
CoachConnect v6.0.0

Database model for user referrals and rewards
"""

from app import db
from datetime import datetime
import secrets
import string


class Referral(db.Model):
    """User Referral Tracking"""
    
    __tablename__ = 'referrals'
    
    id = db.Column(db.Integer, primary_key=True)
    tenant_id = db.Column(db.Integer, db.ForeignKey("tenants.id"), nullable=False, index=True)
    
    # Referrer (person who refers)
    referrer_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    referral_code = db.Column(db.String(20), unique=True, nullable=False, index=True)
    
    # Referee (person who was referred)
    referee_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True)  # Null until signup
    referee_email = db.Column(db.String(120))  # Track by email before signup
    
    # Status
    status = db.Column(db.String(20), default='pending', nullable=False)  # 'pending', 'signed_up', 'converted', 'rewarded'
    
    # Rewards
    referrer_reward_type = db.Column(db.String(20))  # 'credit', 'discount', 'cash'
    referrer_reward_amount = db.Column(db.Float, default=0)
    referrer_reward_given = db.Column(db.Boolean, default=False)
    
    referee_reward_type = db.Column(db.String(20))  # 'credit', 'discount', 'cash'
    referee_reward_amount = db.Column(db.Float, default=0)
    referee_reward_given = db.Column(db.Boolean, default=False)
    
    # Conversion tracking
    converted_at = db.Column(db.DateTime)  # When referee made first purchase
    conversion_amount = db.Column(db.Float)  # Amount of first purchase
    
    # Metadata
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    referrer = db.relationship('User', foreign_keys=[referrer_id], backref=db.backref('referrals_made', lazy='dynamic'))
    referee = db.relationship('User', foreign_keys=[referee_id], backref=db.backref('referred_by_relation', uselist=False))
    
    # Indexes
    __table_args__ = (
        db.Index('idx_referrer', 'referrer_id'),
        db.Index('idx_referee', 'referee_id'),
        db.Index('idx_status', 'status'),
        db.Index('idx_code', 'referral_code'),
        {'extend_existing': True},
    )
    
    def __repr__(self):
        return f'<Referral code={self.referral_code} status={self.status}>'
    
    @staticmethod
    def generate_code(length=8):
        """Generate unique referral code"""
        chars = string.ascii_uppercase + string.digits
        while True:
            code = ''.join(secrets.choice(chars) for _ in range(length))
            # Ensure uniqueness
            if not Referral.query.filter_by(referral_code=code).first():
                return code
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'referrer_id': self.referrer_id,
            'referral_code': self.referral_code,
            'referee_id': self.referee_id,
            'referee_email': self.referee_email,
            'status': self.status,
            'referrer_reward_type': self.referrer_reward_type,
            'referrer_reward_amount': self.referrer_reward_amount,
            'referrer_reward_given': self.referrer_reward_given,
            'referee_reward_type': self.referee_reward_type,
            'referee_reward_amount': self.referee_reward_amount,
            'referee_reward_given': self.referee_reward_given,
            'converted_at': self.converted_at.isoformat() if self.converted_at else None,
            'conversion_amount': self.conversion_amount,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }


class ReferralReward(db.Model):
    """Referral Reward Tracking"""
    
    __tablename__ = 'referral_rewards'
    
    id = db.Column(db.Integer, primary_key=True)
    tenant_id = db.Column(db.Integer, db.ForeignKey("tenants.id"), nullable=False, index=True)
    referral_id = db.Column(db.Integer, db.ForeignKey('referrals.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Reward details
    reward_type = db.Column(db.String(20), nullable=False)  # 'credit', 'discount', 'cash'
    amount = db.Column(db.Float, nullable=False)
    
    # Status
    status = db.Column(db.String(20), default='pending', nullable=False)  # 'pending', 'issued', 'used', 'expired'
    
    # Expiration
    expires_at = db.Column(db.DateTime)
    
    # Metadata
    issued_at = db.Column(db.DateTime)
    used_at = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    
    # Relationships
    referral = db.relationship('Referral', backref=db.backref('rewards', lazy='dynamic'))
    user = db.relationship('User', backref=db.backref('referral_rewards', lazy='dynamic'))
    
    # Indexes
    __table_args__ = (
        db.Index('idx_user_status', 'user_id', 'status'),
        db.Index('idx_referral', 'referral_id'),
        {'extend_existing': True},
    )
    
    def __repr__(self):
        return f'<ReferralReward user_id={self.user_id} amount={self.amount}>'
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'referral_id': self.referral_id,
            'user_id': self.user_id,
            'reward_type': self.reward_type,
            'amount': self.amount,
            'status': self.status,
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'issued_at': self.issued_at.isoformat() if self.issued_at else None,
            'used_at': self.used_at.isoformat() if self.used_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
