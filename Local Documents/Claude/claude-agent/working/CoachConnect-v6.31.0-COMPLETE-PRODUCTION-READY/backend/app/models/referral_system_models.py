"""
Referral System Models - v6.9.0
Built-in referral program with rewards and commission tracking
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class ReferralProgram(db.Model):
    """Referral program settings for coaches"""
    __tablename__ = 'referral_programs'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, unique=True)
    
    # Program Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Rewards
    referrer_reward_type = db.Column(db.String(50), default='credit')  # credit, cash, discount, free_session
    referrer_reward_value = db.Column(db.Float)  # Amount or percentage
    referee_reward_type = db.Column(db.String(50), default='discount')
    referee_reward_value = db.Column(db.Float)
    
    # Commission
    commission_enabled = db.Column(db.Boolean, default=False)
    commission_percentage = db.Column(db.Float, default=0)
    commission_duration_months = db.Column(db.Integer)  # How long commission lasts
    
    # Requirements
    min_sessions_for_reward = db.Column(db.Integer, default=1)
    min_spend_for_reward = db.Column(db.Float)
    
    # Limits
    max_referrals_per_month = db.Column(db.Integer)
    max_total_reward_value = db.Column(db.Float)
    
    # Auto-approval
    auto_approve_referrals = db.Column(db.Boolean, default=True)
    
    # Custom Settings
    custom_message = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref=db.backref('referral_program', uselist=False))
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'is_active': self.is_active,
            'rewards': {
                'referrer': {
                    'type': self.referrer_reward_type,
                    'value': self.referrer_reward_value
                },
                'referee': {
                    'type': self.referee_reward_type,
                    'value': self.referee_reward_value
                }
            },
            'commission': {
                'enabled': self.commission_enabled,
                'percentage': self.commission_percentage,
                'duration_months': self.commission_duration_months
            },
            'requirements': {
                'min_sessions': self.min_sessions_for_reward,
                'min_spend': self.min_spend_for_reward
            },
            'limits': {
                'max_referrals_per_month': self.max_referrals_per_month,
                'max_total_reward': self.max_total_reward_value
            },
            'auto_approve': self.auto_approve_referrals,
            'custom_message': self.custom_message,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class Referral(db.Model):
    """Individual referral records"""
    __tablename__ = 'referrals'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    referrer_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)  # Who referred
    referee_id = db.Column(db.Integer, db.ForeignKey('users.id'))  # Who was referred
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)  # Coach being referred to
    
    # Referral Code
    referral_code = db.Column(db.String(50), unique=True, index=True)
    referral_link = db.Column(db.String(500))
    
    # Contact Info (before signup)
    referee_email = db.Column(db.String(255))
    referee_name = db.Column(db.String(255))
    
    # Status
    status = db.Column(db.String(50), default='pending')  # pending, signed_up, qualified, rewarded, expired
    
    # Tracking
    clicked_at = db.Column(db.DateTime)
    signed_up_at = db.Column(db.DateTime)
    first_booking_at = db.Column(db.DateTime)
    qualified_at = db.Column(db.DateTime)  # Met minimum requirements
    
    # Metrics
    total_bookings = db.Column(db.Integer, default=0)
    total_spend = db.Column(db.Float, default=0)
    
    # Rewards
    referrer_reward_issued = db.Column(db.Boolean, default=False)
    referrer_reward_amount = db.Column(db.Float)
    referrer_reward_issued_at = db.Column(db.DateTime)
    
    referee_reward_issued = db.Column(db.Boolean, default=False)
    referee_reward_amount = db.Column(db.Float)
    referee_reward_issued_at = db.Column(db.DateTime)
    
    # Commission
    commission_active = db.Column(db.Boolean, default=False)
    commission_earned = db.Column(db.Float, default=0)
    commission_paid = db.Column(db.Float, default=0)
    commission_end_date = db.Column(db.DateTime)
    
    # Source
    source = db.Column(db.String(100))  # email, social, link, etc.
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    referrer = db.relationship('User', foreign_keys=[referrer_id], backref='referrals_made')
    referee = db.relationship('User', foreign_keys=[referee_id], backref='referred_by')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='referrals_received')
    
    def to_dict(self):
        return {
            'id': self.id,
            'referrer_id': self.referrer_id,
            'referee_id': self.referee_id,
            'coach_id': self.coach_id,
            'referral_code': self.referral_code,
            'referral_link': self.referral_link,
            'referee': {
                'email': self.referee_email,
                'name': self.referee_name
            },
            'status': self.status,
            'tracking': {
                'clicked_at': self.clicked_at.isoformat() if self.clicked_at else None,
                'signed_up_at': self.signed_up_at.isoformat() if self.signed_up_at else None,
                'first_booking_at': self.first_booking_at.isoformat() if self.first_booking_at else None,
                'qualified_at': self.qualified_at.isoformat() if self.qualified_at else None
            },
            'metrics': {
                'total_bookings': self.total_bookings,
                'total_spend': self.total_spend
            },
            'rewards': {
                'referrer': {
                    'issued': self.referrer_reward_issued,
                    'amount': self.referrer_reward_amount,
                    'issued_at': self.referrer_reward_issued_at.isoformat() if self.referrer_reward_issued_at else None
                },
                'referee': {
                    'issued': self.referee_reward_issued,
                    'amount': self.referee_reward_amount,
                    'issued_at': self.referee_reward_issued_at.isoformat() if self.referee_reward_issued_at else None
                }
            },
            'commission': {
                'active': self.commission_active,
                'earned': self.commission_earned,
                'paid': self.commission_paid,
                'end_date': self.commission_end_date.isoformat() if self.commission_end_date else None
            },
            'source': self.source,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class ReferralReward(db.Model):
    """Referral reward transactions"""
    __tablename__ = 'referral_rewards'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    referral_id = db.Column(db.Integer, db.ForeignKey('referrals.id'), nullable=False)
    recipient_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Reward Info
    reward_type = db.Column(db.String(50), nullable=False)  # credit, cash, discount
    reward_amount = db.Column(db.Float, nullable=False)
    recipient_type = db.Column(db.String(50))  # referrer or referee
    
    # Status
    status = db.Column(db.String(50), default='pending')  # pending, issued, redeemed, expired
    
    # Redemption
    redeemed_at = db.Column(db.DateTime)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))  # Where reward was used
    
    # Expiration
    expires_at = db.Column(db.DateTime)
    
    # Timestamps
    issued_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    referral = db.relationship('Referral', backref='rewards')
    recipient = db.relationship('User', backref='referral_rewards_received')
    booking = db.relationship('Booking', backref='referral_rewards_applied')
    
    def to_dict(self):
        return {
            'id': self.id,
            'referral_id': self.referral_id,
            'recipient_id': self.recipient_id,
            'reward_type': self.reward_type,
            'reward_amount': self.reward_amount,
            'recipient_type': self.recipient_type,
            'status': self.status,
            'redeemed_at': self.redeemed_at.isoformat() if self.redeemed_at else None,
            'booking_id': self.booking_id,
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'issued_at': self.issued_at.isoformat() if self.issued_at else None
        }


class ReferralCommission(db.Model):
    """Commission payments from referrals"""
    __tablename__ = 'referral_commissions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    referral_id = db.Column(db.Integer, db.ForeignKey('referrals.id'), nullable=False)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'), nullable=False)
    referrer_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Commission Info
    booking_amount = db.Column(db.Float, nullable=False)
    commission_percentage = db.Column(db.Float, nullable=False)
    commission_amount = db.Column(db.Float, nullable=False)
    
    # Status
    status = db.Column(db.String(50), default='pending')  # pending, approved, paid, disputed
    
    # Payment
    paid_at = db.Column(db.DateTime)
    payment_method = db.Column(db.String(50))
    payment_reference = db.Column(db.String(255))
    
    # Timestamps
    earned_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    referral = db.relationship('Referral', backref='commissions')
    booking = db.relationship('Booking', backref='referral_commissions')
    referrer = db.relationship('User', backref='commissions_earned')
    
    def to_dict(self):
        return {
            'id': self.id,
            'referral_id': self.referral_id,
            'booking_id': self.booking_id,
            'referrer_id': self.referrer_id,
            'booking_amount': self.booking_amount,
            'commission_percentage': self.commission_percentage,
            'commission_amount': self.commission_amount,
            'status': self.status,
            'payment': {
                'paid_at': self.paid_at.isoformat() if self.paid_at else None,
                'method': self.payment_method,
                'reference': self.payment_reference
            },
            'earned_at': self.earned_at.isoformat() if self.earned_at else None
        }
