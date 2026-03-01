"""
API Overage Billing System - v6.6.0
Soft limits with automatic overage charges instead of hard cutoffs
"""

from app import db
from datetime import datetime
from decimal import Decimal
from sqlalchemy.dialects.postgresql import JSON
import logging

logger = logging.getLogger(__name__)


class APIOverage(db.Model):
    """Track API usage overages for billing"""
    __tablename__ = 'api_overages'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    api_key_id = db.Column(db.Integer, db.ForeignKey('api_keys.id'), nullable=False)
    
    # Billing Period
    period_start = db.Column(db.DateTime, nullable=False)
    period_end = db.Column(db.DateTime, nullable=False)
    
    # Usage Metrics
    base_quota = db.Column(db.Integer, nullable=False)  # Included in tier
    total_requests = db.Column(db.Integer, default=0)
    overage_requests = db.Column(db.Integer, default=0)
    
    # Pricing
    overage_rate = db.Column(db.Numeric(10, 6), nullable=False)  # Cost per request
    overage_amount = db.Column(db.Numeric(10, 2), default=0)  # Total overage cost
    
    # Status
    is_billed = db.Column(db.Boolean, default=False)
    billed_at = db.Column(db.DateTime)
    invoice_id = db.Column(db.String(100))  # Stripe invoice ID
    
    # Notification tracking
    warning_sent = db.Column(db.Boolean, default=False)
    warning_sent_at = db.Column(db.DateTime)
    
    # Metadata
    details = db.Column(JSON)  # Endpoint breakdown, timestamps, etc.
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    api_key = db.relationship('APIKey', backref=db.backref('overages', lazy='dynamic'))
    
    def to_dict(self):
        return {
            'id': self.id,
            'api_key_id': self.api_key_id,
            'period': {
                'start': self.period_start.isoformat() if self.period_start else None,
                'end': self.period_end.isoformat() if self.period_end else None
            },
            'usage': {
                'base_quota': self.base_quota,
                'total_requests': self.total_requests,
                'overage_requests': self.overage_requests,
                'utilization_percent': round((self.total_requests / self.base_quota * 100), 2) if self.base_quota > 0 else 0
            },
            'billing': {
                'overage_rate': float(self.overage_rate) if self.overage_rate else 0,
                'overage_amount': float(self.overage_amount) if self.overage_amount else 0,
                'is_billed': self.is_billed,
                'billed_at': self.billed_at.isoformat() if self.billed_at else None,
                'invoice_id': self.invoice_id
            },
            'warning_sent': self.warning_sent,
            'details': self.details,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }


class OverageBillingService:
    """Service to handle API overage billing logic"""
    
    # Overage rates per tier (cost per 1000 requests beyond quota)
    OVERAGE_RATES = {
        'free': Decimal('0.10'),        # $0.10 per 1000 requests
        'starter': Decimal('0.05'),     # $0.05 per 1000 requests
        'professional': Decimal('0.03'), # $0.03 per 1000 requests
        'enterprise': Decimal('0.01')    # $0.01 per 1000 requests
    }
    
    # Warning thresholds (percentage of quota)
    WARNING_THRESHOLDS = [75, 90, 100, 125, 150]
    
    @classmethod
    def record_api_request(cls, api_key, endpoint=None):
        """
        Record an API request and check for overages
        
        Args:
            api_key: APIKey model instance
            endpoint: Optional endpoint path for tracking
        
        Returns:
            Dict with overage info
        """
        from datetime import datetime, timedelta
        from calendar import monthrange
        
        # Get current billing period
        now = datetime.utcnow()
        period_start = datetime(now.year, now.month, 1)
        last_day = monthrange(now.year, now.month)[1]
        period_end = datetime(now.year, now.month, last_day, 23, 59, 59)
        
        # Get or create overage record
        overage = APIOverage.query.filter_by(
            api_key_id=api_key.id,
            period_start=period_start
        ).first()
        
        if not overage:
            overage = APIOverage(
                api_key_id=api_key.id,
                period_start=period_start,
                period_end=period_end,
                base_quota=api_key.monthly_quota,
                overage_rate=cls.OVERAGE_RATES.get(api_key.tier, Decimal('0.10'))
            )
            db.session.add(overage)
        
        # Increment request count
        overage.total_requests += 1
        
        # Calculate overage
        if overage.total_requests > overage.base_quota:
            overage.overage_requests = overage.total_requests - overage.base_quota
            # Calculate cost (rate is per 1000 requests)
            overage.overage_amount = (Decimal(overage.overage_requests) / 1000) * overage.overage_rate
        
        # Update details
        if not overage.details:
            overage.details = {'endpoints': {}}
        
        if endpoint:
            endpoints = overage.details.get('endpoints', {})
            endpoints[endpoint] = endpoints.get(endpoint, 0) + 1
            overage.details['endpoints'] = endpoints
        
        db.session.commit()
        
        # Check if warning should be sent
        utilization = (overage.total_requests / overage.base_quota * 100) if overage.base_quota > 0 else 0
        cls._check_and_send_warning(api_key, overage, utilization)
        
        return {
            'total_requests': overage.total_requests,
            'quota': overage.base_quota,
            'overage_requests': overage.overage_requests,
            'overage_amount': float(overage.overage_amount),
            'utilization_percent': round(utilization, 2),
            'in_overage': overage.overage_requests > 0
        }
    
    @classmethod
    def _check_and_send_warning(cls, api_key, overage, utilization):
        """Send warning emails at threshold levels"""
        # Only send one warning per period
        if overage.warning_sent:
            return
        
        # Check if we've crossed a threshold
        threshold_crossed = None
        for threshold in cls.WARNING_THRESHOLDS:
            if utilization >= threshold:
                threshold_crossed = threshold
        
        if threshold_crossed and threshold_crossed >= 75:
            # Send warning email
            try:
                from app.email.email_service import EmailService
                from app.models.api_key import APIKey
                
                user = api_key.user
                
                message = f"""
                <h2>API Usage Alert</h2>
                <p>Your API key has reached {threshold_crossed}% of its monthly quota.</p>
                <ul>
                    <li><strong>Current Usage:</strong> {overage.total_requests:,} requests</li>
                    <li><strong>Monthly Quota:</strong> {overage.base_quota:,} requests</li>
                    <li><strong>Overage:</strong> {overage.overage_requests:,} requests</li>
                    <li><strong>Overage Cost:</strong> ${float(overage.overage_amount):.2f}</li>
                </ul>
                <p>You won't be cut off - overage requests are automatically billed at ${float(overage.overage_rate):.2f} per 1,000 requests.</p>
                <p><a href="{EmailService.WEB_BASE_URL}/api-dashboard">View Usage Dashboard</a></p>
                """
                
                EmailService.send_admin_notification(
                    subject=f"API Usage at {threshold_crossed}% - {user.email}",
                    message=message,
                    admin_email=user.email
                )
                
                overage.warning_sent = True
                overage.warning_sent_at = datetime.utcnow()
                db.session.commit()
                
                logger.info(f"Sent overage warning for API key {api_key.id} at {threshold_crossed}%")
                
            except Exception as e:
                logger.error(f"Failed to send overage warning: {e}")
    
    @classmethod
    def generate_monthly_invoice(cls, api_key, period_start):
        """
        Generate invoice for API overage charges
        
        Args:
            api_key: APIKey instance
            period_start: Start of billing period
        
        Returns:
            Invoice data or None
        """
        overage = APIOverage.query.filter_by(
            api_key_id=api_key.id,
            period_start=period_start,
            is_billed=False
        ).first()
        
        if not overage or overage.overage_requests == 0:
            return None
        
        # Create Stripe invoice item for overage
        try:
            import stripe
            stripe.api_key = os.getenv('STRIPE_SECRET_KEY')
            
            if not api_key.user.stripe_customer_id:
                logger.warning(f"No Stripe customer for user {api_key.user.id}")
                return None
            
            # Create invoice item
            invoice_item = stripe.InvoiceItem.create(
                customer=api_key.user.stripe_customer_id,
                amount=int(overage.overage_amount * 100),  # Convert to cents
                currency='usd',
                description=f"API Overage - {overage.overage_requests:,} requests beyond quota",
                metadata={
                    'api_key_id': api_key.id,
                    'period_start': period_start.isoformat(),
                    'overage_requests': overage.overage_requests,
                    'tier': api_key.tier
                }
            )
            
            # Create and finalize invoice
            invoice = stripe.Invoice.create(
                customer=api_key.user.stripe_customer_id,
                auto_advance=True,  # Auto-finalize
                collection_method='charge_automatically'
            )
            
            # Mark as billed
            overage.is_billed = True
            overage.billed_at = datetime.utcnow()
            overage.invoice_id = invoice.id
            db.session.commit()
            
            logger.info(f"Created invoice {invoice.id} for overage {overage.id}")
            
            return {
                'invoice_id': invoice.id,
                'amount': float(overage.overage_amount),
                'overage_requests': overage.overage_requests
            }
            
        except Exception as e:
            logger.error(f"Failed to create invoice: {e}")
            return None
    
    @classmethod
    def get_current_overage(cls, api_key_id):
        """Get current month's overage status"""
        from datetime import datetime
        
        now = datetime.utcnow()
        period_start = datetime(now.year, now.month, 1)
        
        overage = APIOverage.query.filter_by(
            api_key_id=api_key_id,
            period_start=period_start
        ).first()
        
        return overage.to_dict() if overage else None
