"""
Transaction Model - FIXED v6.0.1
Uses Decimal for precise monetary calculations
"""

from app import db
from datetime import datetime
from decimal import Decimal

class Transaction(db.Model):
    """Financial Transaction - Using Decimal for precision"""
    
    __tablename__ = 'transactions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    listing_id = db.Column(db.Integer, db.ForeignKey('listings.id'), nullable=False)
    
    # FIXED: Use Numeric instead of Float for money
    amount = db.Column(db.Numeric(10, 2), nullable=False)  # Stores as Decimal
    
    # Currency and payment
    currency = db.Column(db.String(3), default='USD', nullable=False)
    payment_method = db.Column(db.String(50))
    payment_intent_id = db.Column(db.String(200), unique=True)
    
    # Status
    status = db.Column(db.String(20), default='pending', nullable=False)
    # 'pending', 'completed', 'failed', 'refunded'
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    completed_at = db.Column(db.DateTime)
    
    # Relationships
    user = db.relationship('User', backref=db.backref('transactions', lazy='dynamic'))
    listing = db.relationship('Listing', backref=db.backref('transactions', lazy='dynamic'))
    
    def __repr__(self):
        return f'<Transaction {self.id}: {self.amount} {self.currency}>'
    
    def to_dict(self):
        """Convert to dictionary with proper Decimal handling"""
        return {
            'id': self.id,
            'user_id': self.user_id,
            'listing_id': self.listing_id,
            'amount': str(self.amount),  # Convert Decimal to string for JSON
            'currency': self.currency,
            'status': self.status,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'completed_at': self.completed_at.isoformat() if self.completed_at else None
        }
    
    @staticmethod
    def calculate_platform_fee(amount):
        """Calculate platform fee - returns Decimal"""
        # 10% platform fee
        fee_rate = Decimal('0.10')
        return (amount * fee_rate).quantize(Decimal('0.01'))
    
    @staticmethod
    def calculate_coach_payout(amount):
        """Calculate coach payout after fees - returns Decimal"""
        fee = Transaction.calculate_platform_fee(amount)
        return (amount - fee).quantize(Decimal('0.01'))
