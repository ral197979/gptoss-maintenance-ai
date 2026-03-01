"""
Payment Plan & Installment Models - v6.17.0
Payment plans, installments, and flexible payment schedules
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class PaymentPlan(db.Model):
    """Payment plan for splitting purchases into installments"""
    __tablename__ = 'payment_plans'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Plan Info
    name = db.Column(db.String(255))
    description = db.Column(db.Text)
    
    # Related Purchase
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    program_id = db.Column(db.Integer)
    package_id = db.Column(db.Integer)
    
    # Total Amount
    total_amount = db.Column(db.Float, nullable=False)
    currency = db.Column(db.String(3), default='USD')
    
    # Down Payment
    down_payment_amount = db.Column(db.Float, default=0)
    down_payment_paid = db.Column(db.Boolean, default=False)
    down_payment_paid_at = db.Column(db.DateTime)
    
    # Installment Schedule
    installment_count = db.Column(db.Integer, nullable=False)
    installment_amount = db.Column(db.Float, nullable=False)
    installment_frequency = db.Column(db.String(50), default='monthly')  # weekly, biweekly, monthly
    
    # Interest
    interest_rate = db.Column(db.Float, default=0)  # Annual percentage rate
    interest_amount = db.Column(db.Float, default=0)
    
    # Fees
    processing_fee = db.Column(db.Float, default=0)
    late_fee = db.Column(db.Float, default=0)
    
    # Schedule
    first_payment_date = db.Column(db.Date, nullable=False)
    final_payment_date = db.Column(db.Date)
    
    # Status
    status = db.Column(db.String(50), default='pending')
    # pending, active, completed, defaulted, canceled
    
    # Payment Method
    payment_method_id = db.Column(db.Integer, db.ForeignKey('payment_methods.id'))
    auto_charge_enabled = db.Column(db.Boolean, default=True)
    
    # Progress
    installments_paid = db.Column(db.Integer, default=0)
    total_paid = db.Column(db.Float, default=0)
    remaining_balance = db.Column(db.Float)
    
    # Default Handling
    missed_payments = db.Column(db.Integer, default=0)
    days_overdue = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    activated_at = db.Column(db.DateTime)
    completed_at = db.Column(db.DateTime)
    
    # Relationships
    client = db.relationship('User', foreign_keys=[client_id], backref='payment_plans')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coach_payment_plans')
    booking = db.relationship('Booking', backref='payment_plan')
    payment_method = db.relationship('PaymentMethod', backref='payment_plans')
    
    def to_dict(self):
        return {
            'id': self.id,
            'client_id': self.client_id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'amounts': {
                'total': self.total_amount,
                'down_payment': self.down_payment_amount,
                'installment': self.installment_amount,
                'interest': self.interest_amount,
                'currency': self.currency
            },
            'schedule': {
                'installment_count': self.installment_count,
                'frequency': self.installment_frequency,
                'first_payment': self.first_payment_date.isoformat() if self.first_payment_date else None,
                'final_payment': self.final_payment_date.isoformat() if self.final_payment_date else None
            },
            'status': self.status,
            'progress': {
                'installments_paid': self.installments_paid,
                'total_paid': self.total_paid,
                'remaining': self.remaining_balance
            },
            'default_info': {
                'missed_payments': self.missed_payments,
                'days_overdue': self.days_overdue
            },
            'auto_charge': self.auto_charge_enabled
        }


class Installment(db.Model):
    """Individual installment payments"""
    __tablename__ = 'installments'
    
    id = db.Column(db.Integer, primary_key=True)
    payment_plan_id = db.Column(db.Integer, db.ForeignKey('payment_plans.id'), nullable=False)
    
    # Installment Info
    installment_number = db.Column(db.Integer, nullable=False)  # 1, 2, 3, etc.
    
    # Amount
    amount_due = db.Column(db.Float, nullable=False)
    amount_paid = db.Column(db.Float, default=0)
    currency = db.Column(db.String(3), default='USD')
    
    # Schedule
    due_date = db.Column(db.Date, nullable=False, index=True)
    
    # Status
    status = db.Column(db.String(50), default='scheduled')
    # scheduled, pending, paid, failed, refunded, waived
    
    # Payment
    payment_id = db.Column(db.Integer, db.ForeignKey('payments.id'))
    paid_at = db.Column(db.DateTime)
    
    # Retry
    payment_attempts = db.Column(db.Integer, default=0)
    last_attempt_at = db.Column(db.DateTime)
    next_retry_at = db.Column(db.DateTime)
    
    # Late Payment
    is_late = db.Column(db.Boolean, default=False)
    days_late = db.Column(db.Integer, default=0)
    late_fee_charged = db.Column(db.Float, default=0)
    
    # Reminder
    reminder_sent = db.Column(db.Boolean, default=False)
    reminder_sent_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    payment_plan = db.relationship('PaymentPlan', backref='installments')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('payment_plan_id', 'installment_number', name='uq_plan_installment'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'payment_plan_id': self.payment_plan_id,
            'installment_number': self.installment_number,
            'amount': {
                'due': self.amount_due,
                'paid': self.amount_paid,
                'currency': self.currency
            },
            'due_date': self.due_date.isoformat() if self.due_date else None,
            'status': self.status,
            'paid_at': self.paid_at.isoformat() if self.paid_at else None,
            'retry': {
                'attempts': self.payment_attempts,
                'last_attempt': self.last_attempt_at.isoformat() if self.last_attempt_at else None,
                'next_retry': self.next_retry_at.isoformat() if self.next_retry_at else None
            },
            'late': {
                'is_late': self.is_late,
                'days_late': self.days_late,
                'late_fee': self.late_fee_charged
            },
            'reminder_sent': self.reminder_sent
        }


class PaymentMethod(db.Model):
    """Stored payment methods"""
    __tablename__ = 'payment_methods'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Type
    method_type = db.Column(db.String(50), nullable=False)
    # card, bank_account, paypal, apple_pay, google_pay, crypto
    
    # External IDs
    stripe_payment_method_id = db.Column(db.String(255))
    paypal_billing_agreement_id = db.Column(db.String(255))
    
    # Card Details
    card_brand = db.Column(db.String(50))  # visa, mastercard, amex, discover
    card_last4 = db.Column(db.String(4))
    card_exp_month = db.Column(db.Integer)
    card_exp_year = db.Column(db.Integer)
    card_fingerprint = db.Column(db.String(255))  # For duplicate detection
    
    # Bank Account Details
    bank_name = db.Column(db.String(255))
    bank_account_last4 = db.Column(db.String(4))
    bank_account_type = db.Column(db.String(50))  # checking, savings
    bank_routing_number = db.Column(db.String(20))  # Encrypted
    
    # Billing Details
    billing_name = db.Column(db.String(255))
    billing_email = db.Column(db.String(255))
    billing_phone = db.Column(db.String(50))
    billing_address_line1 = db.Column(db.String(255))
    billing_address_line2 = db.Column(db.String(255))
    billing_city = db.Column(db.String(100))
    billing_state = db.Column(db.String(100))
    billing_postal_code = db.Column(db.String(20))
    billing_country = db.Column(db.String(100))
    
    # Settings
    is_default = db.Column(db.Boolean, default=False)
    
    # Verification
    is_verified = db.Column(db.Boolean, default=False)
    verification_method = db.Column(db.String(50))  # instant, micro_deposits, manual
    verified_at = db.Column(db.DateTime)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Stats
    total_transactions = db.Column(db.Integer, default=0)
    total_amount_charged = db.Column(db.Float, default=0)
    last_used_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    expires_at = db.Column(db.DateTime)  # Card expiration converted to datetime
    
    # Relationships
    user = db.relationship('User', backref='payment_methods')
    
    def to_dict(self):
        data = {
            'id': self.id,
            'user_id': self.user_id,
            'method_type': self.method_type,
            'is_default': self.is_default,
            'is_active': self.is_active,
            'is_verified': self.is_verified
        }
        
        if self.method_type == 'card':
            data['card'] = {
                'brand': self.card_brand,
                'last4': self.card_last4,
                'exp_month': self.card_exp_month,
                'exp_year': self.card_exp_year
            }
        elif self.method_type == 'bank_account':
            data['bank'] = {
                'name': self.bank_name,
                'last4': self.bank_account_last4,
                'type': self.bank_account_type
            }
        
        data['billing'] = {
            'name': self.billing_name,
            'city': self.billing_city,
            'state': self.billing_state,
            'postal_code': self.billing_postal_code,
            'country': self.billing_country
        }
        
        data['stats'] = {
            'total_transactions': self.total_transactions,
            'total_charged': self.total_amount_charged,
            'last_used': self.last_used_at.isoformat() if self.last_used_at else None
        }
        
        return data


class DiscountCode(db.Model):
    """Discount and promo codes"""
    __tablename__ = 'discount_codes'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Code Info
    code = db.Column(db.String(100), unique=True, nullable=False, index=True)
    description = db.Column(db.Text)
    
    # Discount Type
    discount_type = db.Column(db.String(50), nullable=False)  # percentage, fixed_amount, free_trial
    
    # Discount Value
    percentage_off = db.Column(db.Float)  # 0-100
    amount_off = db.Column(db.Float)
    currency = db.Column(db.String(3), default='USD')
    free_trial_days = db.Column(db.Integer)
    
    # Application
    applies_to = db.Column(db.String(50), default='all')  # all, subscription, booking, specific_plan
    specific_plan_ids = db.Column(db.JSON, default=[])
    
    # Limits
    max_redemptions = db.Column(db.Integer)  # Total redemptions allowed
    max_per_user = db.Column(db.Integer, default=1)
    minimum_purchase_amount = db.Column(db.Float)
    
    # Duration (for subscriptions)
    duration = db.Column(db.String(50), default='once')  # once, forever, repeating
    duration_in_months = db.Column(db.Integer)  # For repeating
    
    # Validity
    valid_from = db.Column(db.DateTime)
    valid_until = db.Column(db.DateTime)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Stats
    times_redeemed = db.Column(db.Integer, default=0)
    total_discount_given = db.Column(db.Float, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='discount_codes')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'code': self.code,
            'description': self.description,
            'discount': {
                'type': self.discount_type,
                'percentage_off': self.percentage_off,
                'amount_off': self.amount_off,
                'currency': self.currency,
                'free_trial_days': self.free_trial_days
            },
            'application': {
                'applies_to': self.applies_to,
                'specific_plans': self.specific_plan_ids,
                'minimum_purchase': self.minimum_purchase_amount
            },
            'limits': {
                'max_redemptions': self.max_redemptions,
                'max_per_user': self.max_per_user
            },
            'duration': {
                'duration': self.duration,
                'months': self.duration_in_months
            },
            'validity': {
                'from': self.valid_from.isoformat() if self.valid_from else None,
                'until': self.valid_until.isoformat() if self.valid_until else None
            },
            'is_active': self.is_active,
            'stats': {
                'times_redeemed': self.times_redeemed,
                'total_discount': self.total_discount_given
            }
        }


class DiscountRedemption(db.Model):
    """Discount code redemptions"""
    __tablename__ = 'discount_redemptions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    discount_code_id = db.Column(db.Integer, db.ForeignKey('discount_codes.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Applied To
    subscription_id = db.Column(db.Integer, db.ForeignKey('subscriptions.id'))
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    payment_plan_id = db.Column(db.Integer, db.ForeignKey('payment_plans.id'))
    
    # Discount Applied
    discount_amount = db.Column(db.Float, nullable=False)
    currency = db.Column(db.String(3), default='USD')
    
    # Timestamp
    redeemed_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    discount_code = db.relationship('DiscountCode', backref='redemptions')
    user = db.relationship('User', backref='discount_redemptions')
    subscription = db.relationship('Subscription', backref='discount_redemption')
    booking = db.relationship('Booking', backref='discount_redemption')
    payment_plan = db.relationship('PaymentPlan', backref='discount_redemption')
    
    def to_dict(self):
        return {
            'id': self.id,
            'discount_code_id': self.discount_code_id,
            'user_id': self.user_id,
            'discount_amount': self.discount_amount,
            'currency': self.currency,
            'redeemed_at': self.redeemed_at.isoformat() if self.redeemed_at else None
        }
