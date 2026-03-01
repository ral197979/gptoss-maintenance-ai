"""
Payment Gateway Model
CoachConnect v4.5.0
"""

from datetime import datetime
from typing import Dict, List, Optional
from sqlalchemy import Column, String, Integer, Float, Boolean, JSON, DateTime, Enum, Text, Index
from sqlalchemy.dialects.postgresql import UUID, ARRAY
from sqlalchemy.ext.hybrid import hybrid_property
import uuid
import enum

from app.models.marketplace_models import db


class PaymentRegion(enum.Enum):
    """Payment regions enum"""
    NORTH_AMERICA = "north_america"
    EUROPE = "europe"
    ASIA_PACIFIC = "asia_pacific"
    MIDDLE_EAST_AFRICA = "middle_east_africa"
    LATIN_AMERICA = "latin_america"
    SOUTH_ASIA = "south_asia"


class PaymentStatus(enum.Enum):
    """Payment transaction status enum"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    REFUNDED = "refunded"
    PARTIALLY_REFUNDED = "partially_refunded"


class PaymentGateway(db.Model):
    """Payment gateway configuration model"""
    __tablename__ = 'payment_gateways'
    
    # Primary key
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    gateway_id = Column(String(50), unique=True, nullable=False, index=True)
    
    # Basic information
    name = Column(String(100), nullable=False)
    region = Column(Enum(PaymentRegion), nullable=False, index=True)
    description = Column(Text)
    logo_url = Column(String(500))
    documentation_url = Column(String(500))
    
    # Supported features
    supported_currencies = Column(ARRAY(String), nullable=False)
    supported_countries = Column(ARRAY(String), nullable=False)
    supported_payment_methods = Column(ARRAY(String), default=['card'])
    
    # Fees
    transaction_fee_percent = Column(Float, nullable=False)
    fixed_fee_cents = Column(Integer, nullable=False, default=0)
    international_fee_percent = Column(Float, default=0)
    currency_conversion_fee_percent = Column(Float, default=0)
    
    # Limits
    min_amount_cents = Column(Integer, default=50)
    max_amount_cents = Column(Integer, default=99999999)
    
    # Settlement
    settlement_days = Column(Integer, nullable=False, default=2)
    settlement_currency = Column(String(3))
    
    # Features
    supports_recurring = Column(Boolean, default=False)
    supports_refunds = Column(Boolean, default=True)
    supports_partial_refunds = Column(Boolean, default=True)
    supports_3ds = Column(Boolean, default=False)
    supports_webhooks = Column(Boolean, default=True)
    supports_instant_payouts = Column(Boolean, default=False)
    supports_saved_cards = Column(Boolean, default=True)
    
    # API Configuration
    api_version = Column(String(50))
    webhook_version = Column(String(50))
    test_mode_available = Column(Boolean, default=True)
    
    # Configuration
    config = Column(JSON, default={})
    required_fields = Column(ARRAY(String), default=[])
    optional_fields = Column(ARRAY(String), default=[])
    
    # Status
    is_active = Column(Boolean, default=True, index=True)
    is_test_mode = Column(Boolean, default=True)
    priority = Column(Integer, default=100)  # Lower number = higher priority
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    
    # Indexes
    __table_args__ = (
        Index('idx_gateway_region_active', 'region', 'is_active'),
        Index('idx_gateway_priority', 'priority', 'is_active'),
        {'extend_existing': True},
    )
    
    @hybrid_property
    def total_countries(self) -> int:
        """Total number of supported countries"""
        return len(self.supported_countries) if self.supported_countries else 0
    
    @hybrid_property
    def total_currencies(self) -> int:
        """Total number of supported currencies"""
        return len(self.supported_currencies) if self.supported_currencies else 0
    
    def calculate_fee(self, amount: int, currency: str, international: bool = False) -> Dict[str, int]:
        """Calculate transaction fee for given amount"""
        base_fee = (amount * self.transaction_fee_percent / 100) + self.fixed_fee_cents
        
        if international:
            base_fee += amount * self.international_fee_percent / 100
            
        return {
            'transaction_fee': int(base_fee),
            'net_amount': amount - int(base_fee),
            'total_fee_percent': (base_fee / amount) * 100 if amount > 0 else 0
        }
    
    def supports_currency(self, currency: str) -> bool:
        """Check if gateway supports a currency"""
        return currency in self.supported_currencies
    
    def supports_country(self, country_code: str) -> bool:
        """Check if gateway supports a country"""
        return country_code in self.supported_countries
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for API response"""
        return {
            'id': str(self.id),
            'gateway_id': self.gateway_id,
            'name': self.name,
            'region': self.region.value,
            'description': self.description,
            'logo_url': self.logo_url,
            'supported_currencies': self.supported_currencies,
            'supported_countries': self.supported_countries,
            'supported_payment_methods': self.supported_payment_methods,
            'fees': {
                'transaction_percent': self.transaction_fee_percent,
                'fixed_cents': self.fixed_fee_cents,
                'international_percent': self.international_fee_percent,
                'currency_conversion_percent': self.currency_conversion_fee_percent
            },
            'limits': {
                'min_amount_cents': self.min_amount_cents,
                'max_amount_cents': self.max_amount_cents
            },
            'settlement': {
                'days': self.settlement_days,
                'currency': self.settlement_currency
            },
            'features': {
                'recurring': self.supports_recurring,
                'refunds': self.supports_refunds,
                'partial_refunds': self.supports_partial_refunds,
                '3ds': self.supports_3ds,
                'webhooks': self.supports_webhooks,
                'instant_payouts': self.supports_instant_payouts,
                'saved_cards': self.supports_saved_cards
            },
            'is_active': self.is_active,
            'is_test_mode': self.is_test_mode,
            'priority': self.priority
        }


class GatewayTransaction(db.Model):
    """Payment transaction through gateway"""
    __tablename__ = 'gateway_transactions'
    
    # Primary key
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    
    # References
    gateway_id = Column(String(50), nullable=False, index=True)
    transaction_id = Column(String(255), unique=True, nullable=False, index=True)
    booking_id = Column(UUID(as_uuid=True), db.ForeignKey('coaching_bookings.id'), index=True)
    user_id = Column(UUID(as_uuid=True), db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Transaction details
    amount = Column(Integer, nullable=False)
    currency = Column(String(3), nullable=False)
    fee = Column(Integer, default=0)
    net_amount = Column(Integer)
    
    # Status
    status = Column(Enum(PaymentStatus), nullable=False, default=PaymentStatus.PENDING, index=True)
    
    # Payment method
    payment_method_type = Column(String(50))  # card, bank, wallet, etc.
    payment_method_last4 = Column(String(4))
    payment_method_brand = Column(String(50))
    
    # Customer info
    customer_email = Column(String(255))
    customer_name = Column(String(255))
    customer_country = Column(String(2))
    
    # Gateway response
    gateway_response = Column(JSON, default={})
    gateway_error_code = Column(String(100))
    gateway_error_message = Column(Text)
    
    # Webhook data
    webhook_data = Column(JSON, default={})
    webhook_received_at = Column(DateTime)
    
    # Settlement
    settlement_date = Column(DateTime)
    settlement_amount = Column(Integer)
    settlement_currency = Column(String(3))
    
    # Refund information
    refunded_amount = Column(Integer, default=0)
    refund_count = Column(Integer, default=0)
    refund_data = Column(JSON, default={})
    
    # 3D Secure
    three_ds_required = Column(Boolean, default=False)
    three_ds_succeeded = Column(Boolean)
    
    # Metadata
    extra_data = Column('metadata', JSON, default={})
    description = Column(Text)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    completed_at = Column(DateTime)
    failed_at = Column(DateTime)
    refunded_at = Column(DateTime)
    
    # Relationships
    booking = db.relationship('Booking', backref='gateway_transaction', lazy=True)
    user = db.relationship('User', backref='gateway_transactions', lazy=True)
    
    # Indexes
    __table_args__ = (
        Index('idx_transaction_status_gateway', 'status', 'gateway_id'),
        Index('idx_transaction_user_status', 'user_id', 'status'),
        Index('idx_transaction_created_at', 'created_at'),
        {'extend_existing': True},
    )
    
    @hybrid_property
    def is_successful(self) -> bool:
        """Check if transaction was successful"""
        return self.status == PaymentStatus.COMPLETED
    
    @hybrid_property
    def is_refunded(self) -> bool:
        """Check if transaction was refunded"""
        return self.status in [PaymentStatus.REFUNDED, PaymentStatus.PARTIALLY_REFUNDED]
    
    @hybrid_property
    def refund_percentage(self) -> float:
        """Calculate refund percentage"""
        if self.amount > 0:
            return (self.refunded_amount / self.amount) * 100
        return 0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for API response"""
        return {
            'id': str(self.id),
            'gateway_id': self.gateway_id,
            'transaction_id': self.transaction_id,
            'booking_id': str(self.booking_id) if self.booking_id else None,
            'amount': self.amount,
            'currency': self.currency,
            'fee': self.fee,
            'net_amount': self.net_amount,
            'status': self.status.value,
            'payment_method': {
                'type': self.payment_method_type,
                'last4': self.payment_method_last4,
                'brand': self.payment_method_brand
            },
            'customer': {
                'email': self.customer_email,
                'name': self.customer_name,
                'country': self.customer_country
            },
            'settlement': {
                'date': self.settlement_date.isoformat() if self.settlement_date else None,
                'amount': self.settlement_amount,
                'currency': self.settlement_currency
            },
            'refund': {
                'amount': self.refunded_amount,
                'count': self.refund_count,
                'percentage': self.refund_percentage
            },
            '3ds': {
                'required': self.three_ds_required,
                'succeeded': self.three_ds_succeeded
            },
            'metadata': self.extra_data,
            'description': self.description,
            'created_at': self.created_at.isoformat(),
            'updated_at': self.updated_at.isoformat(),
            'completed_at': self.completed_at.isoformat() if self.completed_at else None
        }


class UserPaymentPreference(db.Model):
    """User payment preferences and saved methods"""
    __tablename__ = 'user_payment_preferences'
    __table_args__ = {'extend_existing': True}
    
    # Primary key
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), db.ForeignKey('users.id'), unique=True, nullable=False)
    
    # Preferred gateways by region
    preferred_gateways = Column(JSON, default={})
    
    # Saved payment methods
    saved_payment_methods = Column(JSON, default=[])
    
    # Billing information
    billing_address = Column(JSON, default={})
    tax_id = Column(String(100))
    
    # Preferences
    preferred_currency = Column(String(3))
    auto_select_gateway = Column(Boolean, default=True)
    save_payment_methods = Column(Boolean, default=True)
    
    # Statistics
    total_transactions = Column(Integer, default=0)
    total_amount_spent = Column(Integer, default=0)
    last_transaction_date = Column(DateTime)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    
    # Relationship
    user = db.relationship('User', backref=db.backref('payment_preference', uselist=False), lazy=True)
    
    def add_saved_method(self, method_data: Dict) -> bool:
        """Add a saved payment method"""
        if not self.saved_payment_methods:
            self.saved_payment_methods = []
        
        # Check for duplicates
        for method in self.saved_payment_methods:
            if method.get('token') == method_data.get('token'):
                return False
                
        self.saved_payment_methods.append(method_data)
        return True
    
    def remove_saved_method(self, method_id: str) -> bool:
        """Remove a saved payment method"""
        if not self.saved_payment_methods:
            return False
            
        original_count = len(self.saved_payment_methods)
        self.saved_payment_methods = [
            m for m in self.saved_payment_methods 
            if m.get('id') != method_id
        ]
        
        return len(self.saved_payment_methods) < original_count
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for API response"""
        return {
            'id': str(self.id),
            'user_id': str(self.user_id),
            'preferred_gateways': self.preferred_gateways,
            'saved_payment_methods': self.saved_payment_methods,
            'billing_address': self.billing_address,
            'preferences': {
                'currency': self.preferred_currency,
                'auto_select_gateway': self.auto_select_gateway,
                'save_payment_methods': self.save_payment_methods
            },
            'statistics': {
                'total_transactions': self.total_transactions,
                'total_amount_spent': self.total_amount_spent,
                'last_transaction_date': self.last_transaction_date.isoformat() if self.last_transaction_date else None
            }
        }
