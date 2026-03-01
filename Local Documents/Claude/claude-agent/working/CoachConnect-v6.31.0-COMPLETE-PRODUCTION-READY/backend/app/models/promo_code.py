"""
PromoCode Model - Promotional Code System
CoachConnect v6.0.0

Database model for promotional codes and discounts
"""

from app import db
from datetime import datetime


class PromoCode(db.Model):
    """Promotional Codes"""
    
    __tablename__ = 'promo_codes'
    
    id = db.Column(db.Integer, primary_key=True)
    tenant_id = db.Column(db.Integer, db.ForeignKey("tenants.id"), nullable=False, index=True)
    
    # Code details
    code = db.Column(db.String(50), unique=True, nullable=False, index=True)
    description = db.Column(db.String(200))
    
    # Discount configuration
    discount_type = db.Column(db.String(20), nullable=False)  # 'percentage', 'fixed_amount'
    discount_value = db.Column(db.Float, nullable=False)  # Percentage (0-100) or fixed amount
    max_discount_amount = db.Column(db.Float)  # Cap for percentage discounts
    min_purchase_amount = db.Column(db.Float, default=0)  # Minimum order value
    
    # Usage limits
    max_uses = db.Column(db.Integer)  # Total uses allowed (null = unlimited)
    max_uses_per_user = db.Column(db.Integer, default=1)  # Per user limit
    current_uses = db.Column(db.Integer, default=0)  # Current usage count
    
    # Validity period
    valid_from = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    valid_until = db.Column(db.DateTime)  # null = no expiration
    
    # Restrictions
    applicable_categories = db.Column(db.JSON, default=list)  # Empty = all categories
    applicable_coaches = db.Column(db.JSON, default=list)  # Empty = all coaches
    new_users_only = db.Column(db.Boolean, default=False)
    
    # Status
    is_active = db.Column(db.Boolean, default=True, nullable=False)
    
    # Metadata
    created_by = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    creator = db.relationship('User', backref=db.backref('promo_codes_created', lazy='dynamic'))
    redemptions = db.relationship('PromoRedemption', backref='promo_code', lazy='dynamic')
    
    # Indexes
    __table_args__ = (
        db.Index('idx_code_active', 'code', 'is_active'),
        db.Index('idx_valid_dates', 'valid_from', 'valid_until'),
        {'extend_existing': True},
    )
    
    def __repr__(self):
        return f'<PromoCode {self.code}>'
    
    def is_valid(self):
        """Check if promo code is currently valid"""
        now = datetime.utcnow()
        
        # Check if active
        if not self.is_active:
            return False, "Promo code is inactive"
        
        # Check validity period
        if self.valid_from and now < self.valid_from:
            return False, "Promo code not yet valid"
        
        if self.valid_until and now > self.valid_until:
            return False, "Promo code has expired"
        
        # Check usage limits
        if self.max_uses and self.current_uses >= self.max_uses:
            return False, "Promo code usage limit reached"
        
        return True, "Valid"
    
    def can_be_used_by(self, user_id, purchase_amount=0):
        """Check if code can be used by specific user"""
        # Check if code is valid
        is_valid, message = self.is_valid()
        if not is_valid:
            return False, message
        
        # Check minimum purchase amount
        if purchase_amount < self.min_purchase_amount:
            return False, f"Minimum purchase amount is ${self.min_purchase_amount}"
        
        # Check per-user usage limit
        user_redemptions = PromoRedemption.query.filter_by(
            promo_code_id=self.id,
            user_id=user_id
        ).count()
        
        if user_redemptions >= self.max_uses_per_user:
            return False, "You have already used this promo code"
        
        return True, "Can be used"
    
    def calculate_discount(self, amount):
        """Calculate discount for given amount"""
        if self.discount_type == 'percentage':
            discount = amount * (self.discount_value / 100)
            if self.max_discount_amount:
                discount = min(discount, self.max_discount_amount)
        else:  # fixed_amount
            discount = self.discount_value
        
        return round(min(discount, amount), 2)  # Can't discount more than total
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'code': self.code,
            'description': self.description,
            'discount_type': self.discount_type,
            'discount_value': self.discount_value,
            'max_discount_amount': self.max_discount_amount,
            'min_purchase_amount': self.min_purchase_amount,
            'max_uses': self.max_uses,
            'max_uses_per_user': self.max_uses_per_user,
            'current_uses': self.current_uses,
            'valid_from': self.valid_from.isoformat() if self.valid_from else None,
            'valid_until': self.valid_until.isoformat() if self.valid_until else None,
            'applicable_categories': self.applicable_categories,
            'applicable_coaches': self.applicable_coaches,
            'new_users_only': self.new_users_only,
            'is_active': self.is_active,
            'created_by': self.created_by,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class PromoRedemption(db.Model):
    """Promo Code Redemption Tracking"""
    
    __tablename__ = 'promo_redemptions'
    
    id = db.Column(db.Integer, primary_key=True)
    promo_code_id = db.Column(db.Integer, db.ForeignKey('promo_codes.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Redemption details
    original_amount = db.Column(db.Float, nullable=False)
    discount_amount = db.Column(db.Float, nullable=False)
    final_amount = db.Column(db.Float, nullable=False)
    
    # Transaction reference
    transaction_id = db.Column(db.Integer, db.ForeignKey('transactions.id'))
    booking_id = db.Column(db.Integer)
    
    # Metadata
    redeemed_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    
    # Relationships
    user = db.relationship('User', backref=db.backref('promo_redemptions', lazy='dynamic'))
    transaction = db.relationship('Transaction', backref=db.backref('promo_redemption', uselist=False))
    
    # Indexes
    __table_args__ = (
        db.Index('idx_user_promo', 'user_id', 'promo_code_id'),
        db.Index('idx_redeemed_at', 'redeemed_at'),
        {'extend_existing': True},
    )
    
    def __repr__(self):
        return f'<PromoRedemption user_id={self.user_id} promo_code_id={self.promo_code_id}>'
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'promo_code_id': self.promo_code_id,
            'user_id': self.user_id,
            'original_amount': self.original_amount,
            'discount_amount': self.discount_amount,
            'final_amount': self.final_amount,
            'transaction_id': self.transaction_id,
            'booking_id': self.booking_id,
            'redeemed_at': self.redeemed_at.isoformat() if self.redeemed_at else None
        }
