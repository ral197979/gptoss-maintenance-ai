"""
Enterprise Billing & API Models - v6.16.0
Organization billing, usage tracking, API keys, and webhooks
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class OrganizationBilling(db.Model):
    """Organization-level billing configuration"""
    __tablename__ = 'organization_billing'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False, unique=True)
    
    # Billing Contact
    billing_email = db.Column(db.String(255))
    billing_name = db.Column(db.String(255))
    billing_phone = db.Column(db.String(50))
    
    # Payment Method
    payment_method = db.Column(db.String(50))  # credit_card, ach, wire, invoice
    stripe_customer_id = db.Column(db.String(255))
    stripe_payment_method_id = db.Column(db.String(255))
    
    # Subscription
    subscription_id = db.Column(db.String(255))
    subscription_status = db.Column(db.String(50))  # active, past_due, canceled, trialing
    current_period_start = db.Column(db.DateTime)
    current_period_end = db.Column(db.DateTime)
    
    # Pricing
    billing_model = db.Column(db.String(50))  # per_seat, usage_based, flat_fee, custom
    per_seat_price = db.Column(db.Float)
    minimum_seats = db.Column(db.Integer)
    
    # Invoicing
    invoice_frequency = db.Column(db.String(50), default='monthly')  # monthly, quarterly, annually
    invoice_day = db.Column(db.Integer, default=1)  # Day of month
    net_terms = db.Column(db.Integer, default=30)  # Payment terms in days
    
    # Tax
    tax_id = db.Column(db.String(100))  # VAT/Tax ID
    tax_rate = db.Column(db.Float, default=0)
    tax_exempt = db.Column(db.Boolean, default=False)
    
    # Purchase Order
    requires_po = db.Column(db.Boolean, default=False)
    default_po_number = db.Column(db.String(100))
    
    # Spending
    spending_limit_enabled = db.Column(db.Boolean, default=False)
    monthly_spending_limit = db.Column(db.Float)
    current_month_spending = db.Column(db.Float, default=0)
    
    # Status
    payment_status = db.Column(db.String(50), default='current')  # current, past_due, suspended
    last_payment_date = db.Column(db.DateTime)
    last_payment_amount = db.Column(db.Float)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    organization = db.relationship('Organization', backref='billing')
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'contact': {
                'email': self.billing_email,
                'name': self.billing_name,
                'phone': self.billing_phone
            },
            'payment': {
                'method': self.payment_method,
                'stripe_customer_id': self.stripe_customer_id
            },
            'subscription': {
                'id': self.subscription_id,
                'status': self.subscription_status,
                'period_start': self.current_period_start.isoformat() if self.current_period_start else None,
                'period_end': self.current_period_end.isoformat() if self.current_period_end else None
            },
            'pricing': {
                'model': self.billing_model,
                'per_seat_price': self.per_seat_price,
                'minimum_seats': self.minimum_seats
            },
            'invoicing': {
                'frequency': self.invoice_frequency,
                'day': self.invoice_day,
                'net_terms': self.net_terms
            },
            'tax': {
                'id': self.tax_id,
                'rate': self.tax_rate,
                'exempt': self.tax_exempt
            },
            'spending': {
                'limit_enabled': self.spending_limit_enabled,
                'monthly_limit': self.monthly_spending_limit,
                'current_month': self.current_month_spending
            },
            'status': {
                'payment_status': self.payment_status,
                'last_payment_date': self.last_payment_date.isoformat() if self.last_payment_date else None,
                'last_payment_amount': self.last_payment_amount
            }
        }


class UsageMetric(db.Model):
    """Usage tracking for billing"""
    __tablename__ = 'usage_metrics'
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False)
    
    # Metric
    metric_name = db.Column(db.String(100), nullable=False)
    # active_coaches, active_clients, sessions_held, storage_gb, api_calls, ai_tokens
    
    # Period
    period_start = db.Column(db.DateTime, nullable=False)
    period_end = db.Column(db.DateTime, nullable=False)
    
    # Usage
    quantity = db.Column(db.Float, nullable=False)
    unit = db.Column(db.String(50))  # seats, sessions, gb, calls, tokens
    
    # Cost
    unit_price = db.Column(db.Float)
    total_cost = db.Column(db.Float)
    
    # Metadata
    extra_data = db.Column('metadata', db.JSON, default={})
    
    # Timestamps
    recorded_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    organization = db.relationship('Organization', backref='usage_metrics')
    
    # Index for queries
    __table_args__ = (
        db.Index('idx_org_metric_period', 'organization_id', 'metric_name', 'period_start'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'metric': {
                'name': self.metric_name,
                'quantity': self.quantity,
                'unit': self.unit
            },
            'period': {
                'start': self.period_start.isoformat() if self.period_start else None,
                'end': self.period_end.isoformat() if self.period_end else None
            },
            'cost': {
                'unit_price': self.unit_price,
                'total': self.total_cost
            },
            'recorded_at': self.recorded_at.isoformat() if self.recorded_at else None
        }


class OrganizationInvoice(db.Model):
    """Invoices for organizations"""
    __tablename__ = 'organization_invoices'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False)
    
    # Invoice Info
    invoice_number = db.Column(db.String(100), unique=True, nullable=False, index=True)
    invoice_date = db.Column(db.Date, nullable=False)
    due_date = db.Column(db.Date, nullable=False)
    
    # Period
    billing_period_start = db.Column(db.Date)
    billing_period_end = db.Column(db.Date)
    
    # Amounts
    subtotal = db.Column(db.Float, nullable=False)
    tax_amount = db.Column(db.Float, default=0)
    discount_amount = db.Column(db.Float, default=0)
    total_amount = db.Column(db.Float, nullable=False)
    amount_paid = db.Column(db.Float, default=0)
    amount_due = db.Column(db.Float, nullable=False)
    
    # Currency
    currency = db.Column(db.String(3), default='USD')
    
    # Line Items
    line_items = db.Column(db.JSON, default=[])
    # [{"description": "...", "quantity": 10, "unit_price": 50, "amount": 500}]
    
    # Purchase Order
    po_number = db.Column(db.String(100))
    
    # Status
    status = db.Column(db.String(50), default='draft')  # draft, sent, paid, past_due, void
    
    # Payment
    paid_at = db.Column(db.DateTime)
    payment_method = db.Column(db.String(50))
    transaction_id = db.Column(db.String(255))
    
    # Document
    pdf_url = db.Column(db.String(500))
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    sent_at = db.Column(db.DateTime)
    
    # Relationships
    organization = db.relationship('Organization', backref='invoices')
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'invoice_number': self.invoice_number,
            'dates': {
                'invoice_date': self.invoice_date.isoformat() if self.invoice_date else None,
                'due_date': self.due_date.isoformat() if self.due_date else None,
                'billing_period_start': self.billing_period_start.isoformat() if self.billing_period_start else None,
                'billing_period_end': self.billing_period_end.isoformat() if self.billing_period_end else None
            },
            'amounts': {
                'subtotal': self.subtotal,
                'tax': self.tax_amount,
                'discount': self.discount_amount,
                'total': self.total_amount,
                'paid': self.amount_paid,
                'due': self.amount_due,
                'currency': self.currency
            },
            'line_items': self.line_items,
            'po_number': self.po_number,
            'status': self.status,
            'payment': {
                'paid_at': self.paid_at.isoformat() if self.paid_at else None,
                'method': self.payment_method,
                'transaction_id': self.transaction_id
            },
            'pdf_url': self.pdf_url
        }


class APIKey(db.Model):
    """API keys for programmatic access"""
    __tablename__ = 'api_keys'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False)
    created_by_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Key Info
    name = db.Column(db.String(255), nullable=False)
    key_prefix = db.Column(db.String(20), nullable=False)  # First chars for display
    key_hash = db.Column(db.String(255), nullable=False, unique=True)  # Hashed key
    
    # Permissions
    scopes = db.Column(db.JSON, default=[])
    # ["read:bookings", "write:clients", "read:analytics", "write:programs"]
    
    # Rate Limiting
    rate_limit_per_minute = db.Column(db.Integer, default=60)
    rate_limit_per_hour = db.Column(db.Integer, default=1000)
    rate_limit_per_day = db.Column(db.Integer, default=10000)
    
    # IP Whitelist
    ip_whitelist = db.Column(db.JSON, default=[])
    
    # Usage
    total_requests = db.Column(db.Integer, default=0)
    last_used_at = db.Column(db.DateTime)
    last_used_ip = db.Column(db.String(50))
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    expires_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    revoked_at = db.Column(db.DateTime)
    revoked_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Relationships
    organization = db.relationship('Organization', backref='api_keys')
    created_by = db.relationship('User', foreign_keys=[created_by_id], backref='created_api_keys')
    revoked_by = db.relationship('User', foreign_keys=[revoked_by_id], backref='revoked_api_keys')
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'name': self.name,
            'key_prefix': self.key_prefix,
            'scopes': self.scopes,
            'rate_limits': {
                'per_minute': self.rate_limit_per_minute,
                'per_hour': self.rate_limit_per_hour,
                'per_day': self.rate_limit_per_day
            },
            'ip_whitelist': self.ip_whitelist,
            'usage': {
                'total_requests': self.total_requests,
                'last_used_at': self.last_used_at.isoformat() if self.last_used_at else None,
                'last_used_ip': self.last_used_ip
            },
            'is_active': self.is_active,
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class OrganizationWebhook(db.Model):
    """Webhook endpoints for organization events"""
    __tablename__ = 'organization_webhooks'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False)
    
    # Webhook Info
    url = db.Column(db.String(500), nullable=False)
    description = db.Column(db.String(500))
    
    # Security
    secret = db.Column(db.String(255))  # For HMAC signature
    
    # Events
    subscribed_events = db.Column(db.JSON, default=[])
    # ["booking.created", "booking.completed", "client.created", "payment.received"]
    
    # Configuration
    content_type = db.Column(db.String(50), default='application/json')
    timeout_seconds = db.Column(db.Integer, default=30)
    retry_attempts = db.Column(db.Integer, default=3)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Delivery Stats
    total_deliveries = db.Column(db.Integer, default=0)
    successful_deliveries = db.Column(db.Integer, default=0)
    failed_deliveries = db.Column(db.Integer, default=0)
    last_delivery_at = db.Column(db.DateTime)
    last_success_at = db.Column(db.DateTime)
    last_failure_at = db.Column(db.DateTime)
    last_failure_reason = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    organization = db.relationship('Organization', backref='webhooks')
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'url': self.url,
            'description': self.description,
            'subscribed_events': self.subscribed_events,
            'config': {
                'content_type': self.content_type,
                'timeout_seconds': self.timeout_seconds,
                'retry_attempts': self.retry_attempts
            },
            'is_active': self.is_active,
            'delivery_stats': {
                'total': self.total_deliveries,
                'successful': self.successful_deliveries,
                'failed': self.failed_deliveries,
                'success_rate': round((self.successful_deliveries / self.total_deliveries * 100), 1) if self.total_deliveries > 0 else 0
            },
            'last_delivery': {
                'at': self.last_delivery_at.isoformat() if self.last_delivery_at else None,
                'last_success': self.last_success_at.isoformat() if self.last_success_at else None,
                'last_failure': self.last_failure_at.isoformat() if self.last_failure_at else None,
                'failure_reason': self.last_failure_reason
            },
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
