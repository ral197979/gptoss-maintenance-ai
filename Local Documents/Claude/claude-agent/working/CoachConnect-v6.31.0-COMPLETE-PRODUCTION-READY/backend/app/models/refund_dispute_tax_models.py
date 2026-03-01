"""
Refund, Dispute & Tax Models - v6.17.0
Refunds, chargebacks, disputes, and tax management
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class Refund(db.Model):
    """Payment refunds"""
    __tablename__ = 'refunds'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    payment_id = db.Column(db.Integer, db.ForeignKey('payments.id'), nullable=False)
    
    # Refund Info
    refund_number = db.Column(db.String(100), unique=True, nullable=False)
    
    # Amount
    amount = db.Column(db.Float, nullable=False)
    currency = db.Column(db.String(3), default='USD')
    
    # Reason
    reason = db.Column(db.String(100), nullable=False)
    # duplicate, fraudulent, requested_by_customer, service_not_provided, other
    
    reason_notes = db.Column(db.Text)
    
    # Status
    status = db.Column(db.String(50), default='pending')
    # pending, succeeded, failed, canceled
    
    # External IDs
    stripe_refund_id = db.Column(db.String(255))
    
    # Processing
    refund_fee = db.Column(db.Float, default=0)  # Fees retained by processor
    net_refund = db.Column(db.Float)  # Amount actually returned
    
    # Requested By
    requested_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    approved_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Timestamps
    requested_at = db.Column(db.DateTime, default=datetime.utcnow)
    approved_at = db.Column(db.DateTime)
    processed_at = db.Column(db.DateTime)
    
    # Relationships
    requested_by = db.relationship('User', foreign_keys=[requested_by_id], backref='requested_refunds')
    approved_by = db.relationship('User', foreign_keys=[approved_by_id], backref='approved_refunds')
    
    def to_dict(self):
        return {
            'id': self.id,
            'payment_id': self.payment_id,
            'refund_number': self.refund_number,
            'amount': {
                'refund': self.amount,
                'fee': self.refund_fee,
                'net': self.net_refund,
                'currency': self.currency
            },
            'reason': {
                'code': self.reason,
                'notes': self.reason_notes
            },
            'status': self.status,
            'requested_by_id': self.requested_by_id,
            'approved_by_id': self.approved_by_id,
            'timestamps': {
                'requested': self.requested_at.isoformat() if self.requested_at else None,
                'approved': self.approved_at.isoformat() if self.approved_at else None,
                'processed': self.processed_at.isoformat() if self.processed_at else None
            }
        }


class Dispute(db.Model):
    """Payment disputes and chargebacks"""
    __tablename__ = 'disputes'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    payment_id = db.Column(db.Integer, db.ForeignKey('payments.id'), nullable=False)
    
    # Dispute Info
    dispute_number = db.Column(db.String(100), unique=True, nullable=False)
    
    # External IDs
    stripe_dispute_id = db.Column(db.String(255))
    
    # Amount
    amount = db.Column(db.Float, nullable=False)
    currency = db.Column(db.String(3), default='USD')
    
    # Reason
    reason = db.Column(db.String(100), nullable=False)
    # fraudulent, unrecognized, duplicate, product_not_received, product_unacceptable,
    # subscription_canceled, credit_not_processed, general
    
    # Status
    status = db.Column(db.String(50), default='warning_needs_response')
    # warning_needs_response, warning_under_review, warning_closed, needs_response,
    # under_review, charge_refunded, won, lost
    
    # Evidence
    evidence_submitted = db.Column(db.Boolean, default=False)
    evidence_due_by = db.Column(db.DateTime)
    
    evidence_details = db.Column(db.JSON, default={})
    # {
    #   "customer_name": "...",
    #   "customer_email": "...",
    #   "customer_purchase_ip": "...",
    #   "receipt_url": "...",
    #   "service_date": "...",
    #   "service_documentation": "..."
    # }
    
    # Financial Impact
    dispute_fee = db.Column(db.Float, default=15.00)  # Typical chargeback fee
    is_refunded = db.Column(db.Boolean, default=False)
    
    # Resolution
    resolved_at = db.Column(db.DateTime)
    resolution_reason = db.Column(db.Text)
    
    # Assignee
    assigned_to_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    assigned_to = db.relationship('User', backref='assigned_disputes')
    
    def to_dict(self):
        return {
            'id': self.id,
            'payment_id': self.payment_id,
            'dispute_number': self.dispute_number,
            'amount': {
                'disputed': self.amount,
                'fee': self.dispute_fee,
                'currency': self.currency
            },
            'reason': self.reason,
            'status': self.status,
            'evidence': {
                'submitted': self.evidence_submitted,
                'due_by': self.evidence_due_by.isoformat() if self.evidence_due_by else None
            },
            'financial': {
                'refunded': self.is_refunded,
                'fee': self.dispute_fee
            },
            'assigned_to_id': self.assigned_to_id,
            'resolved_at': self.resolved_at.isoformat() if self.resolved_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class TaxRate(db.Model):
    """Tax rates for different jurisdictions"""
    __tablename__ = 'tax_rates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Location
    country = db.Column(db.String(100), nullable=False)
    state = db.Column(db.String(100))
    county = db.Column(db.String(100))
    city = db.Column(db.String(100))
    postal_code = db.Column(db.String(20))
    
    # Tax Info
    tax_name = db.Column(db.String(255), nullable=False)  # "California Sales Tax", "VAT", etc.
    tax_type = db.Column(db.String(50), nullable=False)  # sales_tax, vat, gst, service_tax
    
    # Rate
    percentage = db.Column(db.Float, nullable=False)  # e.g., 7.25 for 7.25%
    
    # External IDs
    stripe_tax_rate_id = db.Column(db.String(255))
    
    # Applicability
    applies_to = db.Column(db.String(50), default='all')  # all, goods, services, digital
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Validity Period
    effective_from = db.Column(db.Date)
    effective_until = db.Column(db.Date)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'location': {
                'country': self.country,
                'state': self.state,
                'county': self.county,
                'city': self.city,
                'postal_code': self.postal_code
            },
            'tax': {
                'name': self.tax_name,
                'type': self.tax_type,
                'percentage': self.percentage
            },
            'applies_to': self.applies_to,
            'is_active': self.is_active,
            'effective': {
                'from': self.effective_from.isoformat() if self.effective_from else None,
                'until': self.effective_until.isoformat() if self.effective_until else None
            }
        }


class TaxTransaction(db.Model):
    """Tax collected on transactions"""
    __tablename__ = 'tax_transactions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Transaction
    payment_id = db.Column(db.Integer, db.ForeignKey('payments.id'))
    subscription_invoice_id = db.Column(db.Integer, db.ForeignKey('subscription_invoices.id'))
    
    # Tax Details
    tax_rate_id = db.Column(db.Integer, db.ForeignKey('tax_rates.id'), nullable=False)
    
    # Amounts
    taxable_amount = db.Column(db.Float, nullable=False)
    tax_amount = db.Column(db.Float, nullable=False)
    currency = db.Column(db.String(3), default='USD')
    
    # Location (snapshot at time of transaction)
    tax_jurisdiction = db.Column(db.String(255))
    customer_location = db.Column(db.JSON, default={})
    
    # Status
    status = db.Column(db.String(50), default='collected')  # collected, remitted, refunded
    
    # Remittance
    remitted_at = db.Column(db.DateTime)
    remittance_batch_id = db.Column(db.String(100))
    
    # Timestamps
    collected_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    tax_rate = db.relationship('TaxRate', backref='transactions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'payment_id': self.payment_id,
            'tax_rate_id': self.tax_rate_id,
            'amounts': {
                'taxable': self.taxable_amount,
                'tax': self.tax_amount,
                'currency': self.currency
            },
            'jurisdiction': self.tax_jurisdiction,
            'status': self.status,
            'collected_at': self.collected_at.isoformat() if self.collected_at else None,
            'remitted_at': self.remitted_at.isoformat() if self.remitted_at else None
        }


class TaxExemption(db.Model):
    """Tax exemptions for organizations/users"""
    __tablename__ = 'tax_exemptions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Entity
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'))
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Exemption Info
    exemption_type = db.Column(db.String(100), nullable=False)
    # non_profit, government, educational, religious, resale_certificate
    
    exemption_certificate_number = db.Column(db.String(255))
    
    # Jurisdiction
    jurisdiction_country = db.Column(db.String(100), nullable=False)
    jurisdiction_state = db.Column(db.String(100))
    
    # Status
    status = db.Column(db.String(50), default='pending')  # pending, approved, rejected, expired
    
    # Documentation
    certificate_url = db.Column(db.String(500))
    
    # Validity
    valid_from = db.Column(db.Date)
    valid_until = db.Column(db.Date)
    
    # Review
    reviewed_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    reviewed_at = db.Column(db.DateTime)
    review_notes = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    organization = db.relationship('Organization', backref='tax_exemptions')
    user = db.relationship('User', foreign_keys=[user_id], backref='tax_exemptions')
    reviewed_by = db.relationship('User', foreign_keys=[reviewed_by_id], backref='reviewed_tax_exemptions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'user_id': self.user_id,
            'exemption': {
                'type': self.exemption_type,
                'certificate_number': self.exemption_certificate_number
            },
            'jurisdiction': {
                'country': self.jurisdiction_country,
                'state': self.jurisdiction_state
            },
            'status': self.status,
            'validity': {
                'from': self.valid_from.isoformat() if self.valid_from else None,
                'until': self.valid_until.isoformat() if self.valid_until else None
            },
            'reviewed_by_id': self.reviewed_by_id,
            'reviewed_at': self.reviewed_at.isoformat() if self.reviewed_at else None
        }
