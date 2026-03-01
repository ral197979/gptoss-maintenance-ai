"""
Subscription & Recurring Billing Models - v6.17.0
Recurring subscriptions, billing cycles, and subscription management
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class SubscriptionPlan(db.Model):
    """Subscription plan templates"""
    __tablename__ = 'subscription_plans'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Plan Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    plan_type = db.Column(db.String(50))  # coaching, membership, program, group
    
    # Pricing
    price = db.Column(db.Float, nullable=False)
    currency = db.Column(db.String(3), default='USD')
    
    # Billing Cycle
    billing_interval = db.Column(db.String(50), nullable=False)  # daily, weekly, monthly, quarterly, annually
    billing_interval_count = db.Column(db.Integer, default=1)  # e.g., every 2 weeks
    
    # Trial
    trial_period_days = db.Column(db.Integer, default=0)
    trial_price = db.Column(db.Float, default=0)
    
    # Setup Fee
    setup_fee = db.Column(db.Float, default=0)
    
    # Contract
    minimum_commitment_cycles = db.Column(db.Integer)  # Minimum subscription length
    cancellation_notice_days = db.Column(db.Integer, default=0)  # Notice required to cancel
    
    # Features/Benefits
    features = db.Column(db.JSON, default=[])
    # ["1-on-1 sessions", "Weekly check-ins", "Custom meal plan", "24/7 chat support"]
    
    # Limits
    sessions_per_cycle = db.Column(db.Integer)
    message_limit_per_cycle = db.Column(db.Integer)
    
    # Visibility
    is_public = db.Column(db.Boolean, default=True)
    is_active = db.Column(db.Boolean, default=True)
    
    # Stats
    active_subscriptions = db.Column(db.Integer, default=0)
    total_revenue = db.Column(db.Float, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='subscription_plans')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'plan_type': self.plan_type,
            'pricing': {
                'price': self.price,
                'currency': self.currency,
                'setup_fee': self.setup_fee
            },
            'billing': {
                'interval': self.billing_interval,
                'interval_count': self.billing_interval_count
            },
            'trial': {
                'days': self.trial_period_days,
                'price': self.trial_price
            },
            'contract': {
                'minimum_cycles': self.minimum_commitment_cycles,
                'cancellation_notice_days': self.cancellation_notice_days
            },
            'features': self.features,
            'limits': {
                'sessions': self.sessions_per_cycle,
                'messages': self.message_limit_per_cycle
            },
            'is_public': self.is_public,
            'is_active': self.is_active,
            'stats': {
                'active_subscriptions': self.active_subscriptions,
                'total_revenue': self.total_revenue
            }
        }


class Subscription(db.Model):
    """Active subscriptions"""
    __tablename__ = 'subscriptions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    plan_id = db.Column(db.Integer, db.ForeignKey('subscription_plans.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # External IDs
    stripe_subscription_id = db.Column(db.String(255))
    
    # Status
    status = db.Column(db.String(50), default='active')
    # trialing, active, past_due, canceled, unpaid, paused
    
    # Pricing (locked at subscription time)
    price = db.Column(db.Float, nullable=False)
    currency = db.Column(db.String(3), default='USD')
    billing_interval = db.Column(db.String(50))
    
    # Billing Dates
    current_period_start = db.Column(db.DateTime, nullable=False)
    current_period_end = db.Column(db.DateTime, nullable=False)
    
    # Trial
    trial_start = db.Column(db.DateTime)
    trial_end = db.Column(db.DateTime)
    
    # Cancellation
    cancel_at_period_end = db.Column(db.Boolean, default=False)
    canceled_at = db.Column(db.DateTime)
    cancellation_reason = db.Column(db.String(255))
    cancellation_feedback = db.Column(db.Text)
    
    # Pause
    pause_collection = db.Column(db.Boolean, default=False)
    paused_at = db.Column(db.DateTime)
    resume_at = db.Column(db.DateTime)
    
    # Usage
    cycles_completed = db.Column(db.Integer, default=0)
    sessions_used_this_cycle = db.Column(db.Integer, default=0)
    messages_used_this_cycle = db.Column(db.Integer, default=0)
    
    # Payment
    payment_method_id = db.Column(db.Integer, db.ForeignKey('payment_methods.id'))
    
    # Discount
    discount_code = db.Column(db.String(100))
    discount_percentage = db.Column(db.Float)
    discount_amount = db.Column(db.Float)
    
    # Metadata
    extra_data = db.Column('metadata', db.JSON, default={})
    
    # Timestamps
    started_at = db.Column(db.DateTime, default=datetime.utcnow)
    ended_at = db.Column(db.DateTime)
    
    # Relationships
    plan = db.relationship('SubscriptionPlan', backref='subscriptions')
    client = db.relationship('User', foreign_keys=[client_id], backref='subscriptions')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coached_subscriptions')
    payment_method = db.relationship('PaymentMethod', backref='subscriptions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'plan_id': self.plan_id,
            'client_id': self.client_id,
            'coach_id': self.coach_id,
            'status': self.status,
            'pricing': {
                'price': self.price,
                'currency': self.currency,
                'interval': self.billing_interval
            },
            'current_period': {
                'start': self.current_period_start.isoformat() if self.current_period_start else None,
                'end': self.current_period_end.isoformat() if self.current_period_end else None
            },
            'trial': {
                'start': self.trial_start.isoformat() if self.trial_start else None,
                'end': self.trial_end.isoformat() if self.trial_end else None
            },
            'cancellation': {
                'cancel_at_period_end': self.cancel_at_period_end,
                'canceled_at': self.canceled_at.isoformat() if self.canceled_at else None,
                'reason': self.cancellation_reason
            },
            'pause': {
                'paused': self.pause_collection,
                'paused_at': self.paused_at.isoformat() if self.paused_at else None,
                'resume_at': self.resume_at.isoformat() if self.resume_at else None
            },
            'usage': {
                'cycles_completed': self.cycles_completed,
                'sessions_used': self.sessions_used_this_cycle,
                'messages_used': self.messages_used_this_cycle
            },
            'discount': {
                'code': self.discount_code,
                'percentage': self.discount_percentage,
                'amount': self.discount_amount
            },
            'started_at': self.started_at.isoformat() if self.started_at else None,
            'ended_at': self.ended_at.isoformat() if self.ended_at else None
        }


class SubscriptionInvoice(db.Model):
    """Invoices for subscription billing"""
    __tablename__ = 'subscription_invoices'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    subscription_id = db.Column(db.Integer, db.ForeignKey('subscriptions.id'), nullable=False)
    
    # Invoice Info
    invoice_number = db.Column(db.String(100), unique=True, nullable=False)
    
    # Period
    period_start = db.Column(db.DateTime, nullable=False)
    period_end = db.Column(db.DateTime, nullable=False)
    
    # Amounts
    subtotal = db.Column(db.Float, nullable=False)
    tax = db.Column(db.Float, default=0)
    discount = db.Column(db.Float, default=0)
    total = db.Column(db.Float, nullable=False)
    amount_due = db.Column(db.Float, nullable=False)
    amount_paid = db.Column(db.Float, default=0)
    
    currency = db.Column(db.String(3), default='USD')
    
    # Line Items
    line_items = db.Column(db.JSON, default=[])
    
    # Status
    status = db.Column(db.String(50), default='draft')
    # draft, open, paid, void, uncollectible
    
    # Billing
    due_date = db.Column(db.DateTime)
    
    # Payment
    payment_attempted = db.Column(db.Boolean, default=False)
    payment_intent_id = db.Column(db.String(255))
    charge_id = db.Column(db.String(255))
    
    # Attempts
    attempt_count = db.Column(db.Integer, default=0)
    next_payment_attempt = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    finalized_at = db.Column(db.DateTime)
    paid_at = db.Column(db.DateTime)
    
    # Relationships
    subscription = db.relationship('Subscription', backref='invoices')
    
    def to_dict(self):
        return {
            'id': self.id,
            'subscription_id': self.subscription_id,
            'invoice_number': self.invoice_number,
            'period': {
                'start': self.period_start.isoformat() if self.period_start else None,
                'end': self.period_end.isoformat() if self.period_end else None
            },
            'amounts': {
                'subtotal': self.subtotal,
                'tax': self.tax,
                'discount': self.discount,
                'total': self.total,
                'due': self.amount_due,
                'paid': self.amount_paid,
                'currency': self.currency
            },
            'line_items': self.line_items,
            'status': self.status,
            'due_date': self.due_date.isoformat() if self.due_date else None,
            'payment': {
                'attempted': self.payment_attempted,
                'attempt_count': self.attempt_count,
                'next_attempt': self.next_payment_attempt.isoformat() if self.next_payment_attempt else None
            },
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'paid_at': self.paid_at.isoformat() if self.paid_at else None
        }


class SubscriptionEvent(db.Model):
    """Subscription lifecycle events"""
    __tablename__ = 'subscription_events'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    subscription_id = db.Column(db.Integer, db.ForeignKey('subscriptions.id'), nullable=False)
    
    # Event
    event_type = db.Column(db.String(100), nullable=False)
    # created, trial_started, trial_ended, activated, renewed, canceled, paused, resumed, expired
    
    # Details
    description = db.Column(db.Text)
    extra_data = db.Column('metadata', db.JSON, default={})
    
    # Timestamp
    occurred_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    subscription = db.relationship('Subscription', backref='events')
    
    def to_dict(self):
        return {
            'id': self.id,
            'subscription_id': self.subscription_id,
            'event_type': self.event_type,
            'description': self.description,
            'metadata': self.extra_data,
            'occurred_at': self.occurred_at.isoformat() if self.occurred_at else None
        }
