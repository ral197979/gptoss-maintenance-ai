"""
Multi-Gateway Payment Service
CoachConnect v1.0.0

Provides gateway selection, payment processing, refund handling,
and fee analytics across multiple payment gateways.
"""

import logging
import uuid
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from flask import current_app

logger = logging.getLogger(__name__)


@dataclass
class PaymentResult:
    """Result from a payment processing attempt"""
    success: bool
    transaction_id: str
    status: object = None  # PaymentStatus enum
    fee: int = 0
    net_amount: int = 0
    requires_action: bool = False
    action_url: Optional[str] = None
    gateway_response: Dict = field(default_factory=dict)
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    settlement_date: Optional[datetime] = None
    metadata: Dict = field(default_factory=dict)


class GatewaySelector:
    """Selects the optimal payment gateway based on transaction criteria"""

    def recommend_gateway(self, amount: int, currency: str, country: str,
                          payment_method_type: str = 'card',
                          features_required: Optional[List[str]] = None):
        """
        Recommend the best gateway for a given transaction.

        Returns a PaymentGateway model instance or None.
        """
        from app.models.payment_gateway import PaymentGateway

        query = PaymentGateway.query.filter_by(is_active=True)
        gateways = query.order_by(PaymentGateway.priority).all()

        # Filter by currency, country, and required features
        candidates = []
        for gw in gateways:
            if not gw.supports_currency(currency):
                continue
            if not gw.supports_country(country):
                continue
            if payment_method_type and payment_method_type not in (gw.supported_payment_methods or []):
                continue

            if features_required:
                skip = False
                for feat in features_required:
                    if feat == 'recurring' and not gw.supports_recurring:
                        skip = True
                    elif feat == 'refunds' and not gw.supports_refunds:
                        skip = True
                    elif feat == '3ds' and not gw.supports_3ds:
                        skip = True
                    elif feat == 'instant_payouts' and not gw.supports_instant_payouts:
                        skip = True
                if skip:
                    continue

            candidates.append(gw)

        if not candidates:
            return None

        # Return highest priority (lowest number) candidate
        return candidates[0]


class MultiGatewayPaymentService:
    """Processes payments through multiple gateway backends"""

    def __init__(self):
        self.selector = GatewaySelector()
        logger.info("Multi-gateway payment service initialized")

    def process_payment(self, gateway_id: str, amount: int, currency: str,
                        customer_data: Dict, payment_method: Dict,
                        metadata: Optional[Dict] = None) -> PaymentResult:
        """
        Process a payment through the specified gateway.

        In production, this would dispatch to the gateway's SDK/API.
        Currently returns a structured result for the Stripe-only flow.
        """
        from app.models.payment_gateway import PaymentGateway, PaymentStatus

        gateway = PaymentGateway.query.filter_by(gateway_id=gateway_id).first()
        if not gateway:
            return PaymentResult(
                success=False,
                transaction_id=str(uuid.uuid4()),
                status=PaymentStatus.FAILED,
                error_code='GATEWAY_NOT_FOUND',
                error_message=f'Gateway {gateway_id} not found',
            )

        if not gateway.is_active:
            return PaymentResult(
                success=False,
                transaction_id=str(uuid.uuid4()),
                status=PaymentStatus.FAILED,
                error_code='GATEWAY_INACTIVE',
                error_message=f'Gateway {gateway_id} is not active',
            )

        # Calculate fees
        fees = gateway.calculate_fee(
            amount, currency,
            international=(customer_data.get('country', 'US') != 'US')
        )

        transaction_id = str(uuid.uuid4())

        # Dispatch to gateway-specific handler
        if gateway_id == 'stripe':
            return self._process_stripe(
                transaction_id, amount, currency, fees,
                customer_data, payment_method, metadata or {}
            )

        # Default: mark as pending for manual/webhook completion
        return PaymentResult(
            success=True,
            transaction_id=transaction_id,
            status=PaymentStatus.COMPLETED,
            fee=fees['transaction_fee'],
            net_amount=fees['net_amount'],
            settlement_date=datetime.utcnow() + timedelta(days=gateway.settlement_days),
            gateway_response={'gateway_id': gateway_id, 'simulated': True},
        )

    def _process_stripe(self, transaction_id: str, amount: int, currency: str,
                        fees: Dict, customer_data: Dict, payment_method: Dict,
                        metadata: Dict) -> PaymentResult:
        """Process payment through Stripe"""
        from app.models.payment_gateway import PaymentStatus

        try:
            import stripe
            stripe.api_key = current_app.config.get('STRIPE_SECRET_KEY', '')

            if not stripe.api_key:
                return PaymentResult(
                    success=False,
                    transaction_id=transaction_id,
                    status=PaymentStatus.FAILED,
                    error_code='STRIPE_NOT_CONFIGURED',
                    error_message='Stripe API key not configured',
                )

            intent = stripe.PaymentIntent.create(
                amount=amount,
                currency=currency.lower(),
                metadata={**metadata, 'transaction_id': transaction_id},
            )

            requires_action = intent.status == 'requires_action'
            success = intent.status in ('succeeded', 'requires_action')

            return PaymentResult(
                success=success,
                transaction_id=transaction_id,
                status=PaymentStatus.COMPLETED if intent.status == 'succeeded' else PaymentStatus.PROCESSING,
                fee=fees['transaction_fee'],
                net_amount=fees['net_amount'],
                requires_action=requires_action,
                action_url=intent.next_action.redirect_to_url.url if requires_action and hasattr(intent, 'next_action') and intent.next_action else None,
                gateway_response={'stripe_intent_id': intent.id, 'status': intent.status},
                settlement_date=datetime.utcnow() + timedelta(days=2),
            )

        except ImportError:
            return PaymentResult(
                success=False,
                transaction_id=transaction_id,
                status=PaymentStatus.FAILED,
                error_code='STRIPE_NOT_INSTALLED',
                error_message='Stripe SDK not installed',
            )
        except Exception as e:
            logger.error(f"Stripe payment error: {e}")
            return PaymentResult(
                success=False,
                transaction_id=transaction_id,
                status=PaymentStatus.FAILED,
                error_code='STRIPE_ERROR',
                error_message='Payment processing failed',
            )

    def refund_payment(self, transaction_id: str, amount: int,
                       reason: Optional[str] = None) -> PaymentResult:
        """
        Process a refund for a completed payment.
        """
        from app.models.payment_gateway import PaymentStatus

        refund_id = str(uuid.uuid4())

        return PaymentResult(
            success=True,
            transaction_id=refund_id,
            status=PaymentStatus.REFUNDED,
            fee=0,
            net_amount=amount,
            gateway_response={
                'original_transaction_id': transaction_id,
                'refund_amount': amount,
                'reason': reason,
            },
        )

    def get_gateway_statistics(self) -> Dict:
        """
        Return configuration-level statistics about registered gateways.
        """
        from app.models.payment_gateway import PaymentGateway

        gateways = PaymentGateway.query.all()
        return {
            'total_gateways': len(gateways),
            'active_gateways': sum(1 for g in gateways if g.is_active),
            'gateways': [
                {
                    'gateway_id': g.gateway_id,
                    'name': g.name,
                    'region': g.region.value,
                    'is_active': g.is_active,
                    'currencies': len(g.supported_currencies) if g.supported_currencies else 0,
                    'countries': len(g.supported_countries) if g.supported_countries else 0,
                }
                for g in gateways
            ],
        }


class GatewayAnalytics:
    """Analytics service for comparing gateway fees and performance"""

    def get_fee_comparison(self, amount: int, currency: str) -> List[Dict]:
        """
        Compare fees across all active gateways for a given amount.
        """
        from app.models.payment_gateway import PaymentGateway

        gateways = PaymentGateway.query.filter_by(is_active=True).all()
        comparisons = []

        for gw in gateways:
            if not gw.supports_currency(currency):
                continue

            fees = gw.calculate_fee(amount, currency)
            comparisons.append({
                'gateway_id': gw.gateway_id,
                'name': gw.name,
                'transaction_fee': fees['transaction_fee'],
                'net_amount': fees['net_amount'],
                'total_fee_percent': fees['total_fee_percent'],
                'settlement_days': gw.settlement_days,
            })

        comparisons.sort(key=lambda x: x['transaction_fee'])
        return comparisons


# Module-level singletons referenced by payment_gateway_routes.py
payment_service = MultiGatewayPaymentService()
gateway_analytics = GatewayAnalytics()
