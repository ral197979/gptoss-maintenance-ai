"""
Dunning & Revenue Recognition Models - v6.17.0
Failed payment recovery, dunning management, and revenue accounting
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class DunningCampaign(db.Model):
    """Automated dunning campaigns for failed payments"""
    __tablename__ = 'dunning_campaigns'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Campaign Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Target
    applies_to = db.Column(db.String(50), default='all')  # all, subscriptions, installments
    
    # Schedule
    retry_schedule = db.Column(db.JSON, default=[])
    # [
    #   {"days": 1, "action": "email"},
    #   {"days": 3, "action": "email"},
    #   {"days": 7, "action": "email_and_retry"},
    #   {"days": 14, "action": "email_and_retry"},
    #   {"days": 30, "action": "cancel"}
    # ]
    
    max_retries = db.Column(db.Integer, default=4)
    
    # Actions
    send_email = db.Column(db.Boolean, default=True)
    send_sms = db.Column(db.Boolean, default=False)
    send_push = db.Column(db.Boolean, default=False)
    
    # Retry Payment
    auto_retry_payment = db.Column(db.Boolean, default=True)
    retry_different_card = db.Column(db.Boolean, default=False)  # Try other payment methods
    
    # Grace Period
    grace_period_days = db.Column(db.Integer, default=3)
    
    # Suspension
    suspend_after_days = db.Column(db.Integer)
    cancel_after_days = db.Column(db.Integer)
    
    # Email Templates
    email_templates = db.Column(db.JSON, default={})
    # {
    #   "payment_failed": "template_id_1",
    #   "reminder_1": "template_id_2",
    #   "final_notice": "template_id_3"
    # }
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Stats
    total_triggered = db.Column(db.Integer, default=0)
    payments_recovered = db.Column(db.Integer, default=0)
    recovery_rate = db.Column(db.Float, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='dunning_campaigns')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'applies_to': self.applies_to,
            'schedule': {
                'retry_schedule': self.retry_schedule,
                'max_retries': self.max_retries,
                'grace_period_days': self.grace_period_days
            },
            'actions': {
                'email': self.send_email,
                'sms': self.send_sms,
                'push': self.send_push,
                'auto_retry': self.auto_retry_payment
            },
            'suspension': {
                'suspend_after_days': self.suspend_after_days,
                'cancel_after_days': self.cancel_after_days
            },
            'is_active': self.is_active,
            'stats': {
                'triggered': self.total_triggered,
                'recovered': self.payments_recovered,
                'recovery_rate': self.recovery_rate
            }
        }


class DunningAttempt(db.Model):
    """Individual dunning attempts"""
    __tablename__ = 'dunning_attempts'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    campaign_id = db.Column(db.Integer, db.ForeignKey('dunning_campaigns.id'), nullable=False)
    
    # Target
    subscription_id = db.Column(db.Integer, db.ForeignKey('subscriptions.id'))
    installment_id = db.Column(db.Integer, db.ForeignKey('installments.id'))
    payment_id = db.Column(db.Integer, db.ForeignKey('payments.id'))
    
    # User
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Attempt Info
    attempt_number = db.Column(db.Integer, nullable=False)
    days_since_failure = db.Column(db.Integer)
    
    # Actions Taken
    actions_taken = db.Column(db.JSON, default=[])
    # ["email_sent", "payment_retry", "sms_sent"]
    
    # Communication
    email_sent = db.Column(db.Boolean, default=False)
    email_opened = db.Column(db.Boolean, default=False)
    email_clicked = db.Column(db.Boolean, default=False)
    
    sms_sent = db.Column(db.Boolean, default=False)
    push_sent = db.Column(db.Boolean, default=False)
    
    # Payment Retry
    payment_retried = db.Column(db.Boolean, default=False)
    payment_retry_result = db.Column(db.String(50))  # succeeded, failed, pending
    
    # Result
    status = db.Column(db.String(50), default='pending')
    # pending, in_progress, recovered, failed, canceled
    
    recovered = db.Column(db.Boolean, default=False)
    recovered_at = db.Column(db.DateTime)
    recovery_amount = db.Column(db.Float)
    
    # Next Step
    next_attempt_scheduled = db.Column(db.DateTime)
    
    # Timestamps
    scheduled_at = db.Column(db.DateTime)
    executed_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    campaign = db.relationship('DunningCampaign', backref='attempts')
    user = db.relationship('User', backref='dunning_attempts')
    subscription = db.relationship('Subscription', backref='dunning_attempts')
    installment = db.relationship('Installment', backref='dunning_attempts')
    
    def to_dict(self):
        return {
            'id': self.id,
            'campaign_id': self.campaign_id,
            'user_id': self.user_id,
            'attempt_number': self.attempt_number,
            'days_since_failure': self.days_since_failure,
            'actions_taken': self.actions_taken,
            'communication': {
                'email_sent': self.email_sent,
                'email_opened': self.email_opened,
                'sms_sent': self.sms_sent,
                'push_sent': self.push_sent
            },
            'payment': {
                'retried': self.payment_retried,
                'result': self.payment_retry_result
            },
            'status': self.status,
            'recovered': self.recovered,
            'recovered_at': self.recovered_at.isoformat() if self.recovered_at else None,
            'recovery_amount': self.recovery_amount,
            'next_attempt': self.next_attempt_scheduled.isoformat() if self.next_attempt_scheduled else None
        }


class RevenueRecognition(db.Model):
    """Revenue recognition for accounting"""
    __tablename__ = 'revenue_recognition'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Source
    payment_id = db.Column(db.Integer, db.ForeignKey('payments.id'))
    subscription_id = db.Column(db.Integer, db.ForeignKey('subscriptions.id'))
    subscription_invoice_id = db.Column(db.Integer, db.ForeignKey('subscription_invoices.id'))
    
    # Coach
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Revenue Info
    total_revenue = db.Column(db.Float, nullable=False)
    recognized_revenue = db.Column(db.Float, default=0)
    deferred_revenue = db.Column(db.Float, default=0)
    currency = db.Column(db.String(3), default='USD')
    
    # Recognition Schedule
    recognition_method = db.Column(db.String(50), default='straight_line')
    # straight_line, immediate, milestone_based
    
    service_period_start = db.Column(db.Date, nullable=False)
    service_period_end = db.Column(db.Date, nullable=False)
    
    # Status
    status = db.Column(db.String(50), default='in_progress')
    # in_progress, completed, refunded, disputed
    
    # Milestones (if milestone-based)
    milestones = db.Column(db.JSON, default=[])
    # [
    #   {"milestone": "Session 1", "percentage": 25, "completed": true, "date": "..."},
    #   {"milestone": "Session 2", "percentage": 25, "completed": false}
    # ]
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_recognized_at = db.Column(db.DateTime)
    completed_at = db.Column(db.DateTime)
    
    # Relationships
    coach = db.relationship('User', backref='revenue_recognition')
    subscription = db.relationship('Subscription', backref='revenue_recognition')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'revenue': {
                'total': self.total_revenue,
                'recognized': self.recognized_revenue,
                'deferred': self.deferred_revenue,
                'currency': self.currency
            },
            'recognition': {
                'method': self.recognition_method,
                'period_start': self.service_period_start.isoformat() if self.service_period_start else None,
                'period_end': self.service_period_end.isoformat() if self.service_period_end else None
            },
            'status': self.status,
            'milestones': self.milestones,
            'last_recognized': self.last_recognized_at.isoformat() if self.last_recognized_at else None
        }


class RevenueSchedule(db.Model):
    """Scheduled revenue recognition entries"""
    __tablename__ = 'revenue_schedules'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    revenue_recognition_id = db.Column(db.Integer, db.ForeignKey('revenue_recognition.id'), nullable=False)
    
    # Schedule Entry
    entry_date = db.Column(db.Date, nullable=False, index=True)
    amount = db.Column(db.Float, nullable=False)
    currency = db.Column(db.String(3), default='USD')
    
    # Description
    description = db.Column(db.String(500))
    
    # Status
    is_recognized = db.Column(db.Boolean, default=False)
    recognized_at = db.Column(db.DateTime)
    
    # Accounting
    journal_entry_id = db.Column(db.String(100))  # External accounting system reference
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    revenue_recognition = db.relationship('RevenueRecognition', backref='schedule_entries')
    
    def to_dict(self):
        return {
            'id': self.id,
            'revenue_recognition_id': self.revenue_recognition_id,
            'entry_date': self.entry_date.isoformat() if self.entry_date else None,
            'amount': self.amount,
            'currency': self.currency,
            'description': self.description,
            'is_recognized': self.is_recognized,
            'recognized_at': self.recognized_at.isoformat() if self.recognized_at else None,
            'journal_entry_id': self.journal_entry_id
        }


class PayoutSchedule(db.Model):
    """Coach payout scheduling"""
    __tablename__ = 'payout_schedules'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Period
    period_start = db.Column(db.Date, nullable=False)
    period_end = db.Column(db.Date, nullable=False)
    
    # Amounts
    gross_revenue = db.Column(db.Float, nullable=False)
    platform_fee = db.Column(db.Float, default=0)
    processing_fees = db.Column(db.Float, default=0)
    refunds = db.Column(db.Float, default=0)
    chargebacks = db.Column(db.Float, default=0)
    net_payout = db.Column(db.Float, nullable=False)
    currency = db.Column(db.String(3), default='USD')
    
    # Breakdown
    revenue_breakdown = db.Column(db.JSON, default={})
    # {"subscriptions": 5000, "bookings": 2000, "packages": 3000}
    
    # Status
    status = db.Column(db.String(50), default='pending')
    # pending, processing, paid, failed, on_hold
    
    # Payout Details
    payout_method = db.Column(db.String(50))  # bank_transfer, paypal, stripe
    payout_reference = db.Column(db.String(255))
    
    # Schedule
    scheduled_payout_date = db.Column(db.Date, nullable=False)
    paid_at = db.Column(db.DateTime)
    
    # Hold
    on_hold = db.Column(db.Boolean, default=False)
    hold_reason = db.Column(db.Text)
    hold_until = db.Column(db.Date)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='payout_schedules')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'period': {
                'start': self.period_start.isoformat() if self.period_start else None,
                'end': self.period_end.isoformat() if self.period_end else None
            },
            'amounts': {
                'gross_revenue': self.gross_revenue,
                'platform_fee': self.platform_fee,
                'processing_fees': self.processing_fees,
                'refunds': self.refunds,
                'chargebacks': self.chargebacks,
                'net_payout': self.net_payout,
                'currency': self.currency
            },
            'breakdown': self.revenue_breakdown,
            'status': self.status,
            'payout': {
                'method': self.payout_method,
                'reference': self.payout_reference,
                'scheduled_date': self.scheduled_payout_date.isoformat() if self.scheduled_payout_date else None,
                'paid_at': self.paid_at.isoformat() if self.paid_at else None
            },
            'hold': {
                'on_hold': self.on_hold,
                'reason': self.hold_reason,
                'until': self.hold_until.isoformat() if self.hold_until else None
            }
        }
