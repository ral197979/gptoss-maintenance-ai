"""
Payment Service
Version: 2.0.0

Complete Stripe integration with payments, subscriptions, payouts, and webhooks.
"""

import os
import logging
from typing import Optional, Dict, List
from decimal import Decimal

logger = logging.getLogger(__name__)


class PaymentService:
    """Complete Stripe payment integration"""
    
    def __init__(self):
        self.api_key = os.getenv('STRIPE_SECRET_KEY', '')
        self.publishable_key = os.getenv('STRIPE_PUBLISHABLE_KEY', '')
        self.webhook_secret = os.getenv('STRIPE_WEBHOOK_SECRET', '')
        
        self.enabled = bool(self.api_key)
        self.stripe = None
        
        if self.enabled:
            try:
                import stripe
                self.stripe = stripe
                self.stripe.api_key = self.api_key
                logger.info("Stripe payment service initialized")
            except ImportError:
                logger.error("Stripe not installed. Install with: pip install stripe")
                self.enabled = False
        else:
            logger.warning("Stripe not configured. Set STRIPE_SECRET_KEY in .env")
    
    def create_customer(self, email: str, name: str, metadata: Optional[Dict] = None) -> Optional[str]:
        """
        Create Stripe customer
        
        Returns:
            Customer ID or None
        """
        if not self.enabled:
            return None
        
        try:
            customer = self.stripe.Customer.create(
                email=email,
                name=name,
                metadata=metadata or {}
            )
            logger.info(f"Created Stripe customer: {customer.id}")
            return customer.id
        except Exception as e:
            logger.error(f"Failed to create Stripe customer: {e}")
            return None
    
    def create_payment_intent(
        self,
        amount: float,
        currency: str = 'usd',
        customer_id: Optional[str] = None,
        metadata: Optional[Dict] = None
    ) -> Optional[Dict]:
        """
        Create payment intent
        
        Args:
            amount: Amount in dollars
            currency: Currency code
            customer_id: Optional Stripe customer ID
            metadata: Optional metadata
            
        Returns:
            Dict with client_secret and payment_intent_id
        """
        if not self.enabled:
            return None
        
        try:
            # Convert to cents
            amount_cents = int(amount * 100)
            
            intent = self.stripe.PaymentIntent.create(
                amount=amount_cents,
                currency=currency.lower(),
                customer=customer_id,
                metadata=metadata or {},
                automatic_payment_methods={'enabled': True}
            )
            
            return {
                'client_secret': intent.client_secret,
                'payment_intent_id': intent.id,
                'amount': amount,
                'currency': currency
            }
            
        except Exception as e:
            logger.error(f"Failed to create payment intent: {e}")
            return None
    
    def confirm_payment(self, payment_intent_id: str) -> bool:
        """Confirm payment was successful"""
        if not self.enabled:
            return False
        
        try:
            intent = self.stripe.PaymentIntent.retrieve(payment_intent_id)
            return intent.status == 'succeeded'
        except Exception as e:
            logger.error(f"Failed to confirm payment: {e}")
            return False
    
    def refund_payment(
        self,
        payment_intent_id: str,
        amount: Optional[float] = None,
        reason: Optional[str] = None
    ) -> Optional[str]:
        """
        Refund a payment
        
        Args:
            payment_intent_id: Payment intent ID
            amount: Partial refund amount (None for full refund)
            reason: Refund reason
            
        Returns:
            Refund ID or None
        """
        if not self.enabled:
            return None
        
        try:
            refund_data = {'payment_intent': payment_intent_id}
            
            if amount:
                refund_data['amount'] = int(amount * 100)
            
            if reason:
                refund_data['reason'] = reason
            
            refund = self.stripe.Refund.create(**refund_data)
            logger.info(f"Created refund: {refund.id}")
            return refund.id
            
        except Exception as e:
            logger.error(f"Failed to create refund: {e}")
            return None
    
    def create_connect_account(
        self,
        email: str,
        country: str = 'US',
        account_type: str = 'express'
    ) -> Optional[str]:
        """
        Create Stripe Connect account for providers
        
        Args:
            email: Provider email
            country: Country code
            account_type: 'express' or 'standard'
            
        Returns:
            Account ID or None
        """
        if not self.enabled:
            return None
        
        try:
            account = self.stripe.Account.create(
                type=account_type,
                country=country,
                email=email,
                capabilities={
                    'card_payments': {'requested': True},
                    'transfers': {'requested': True}
                }
            )
            logger.info(f"Created Connect account: {account.id}")
            return account.id
        except Exception as e:
            logger.error(f"Failed to create Connect account: {e}")
            return None
    
    def create_account_link(self, account_id: str, refresh_url: str, return_url: str) -> Optional[str]:
        """
        Create onboarding link for Connect account
        
        Returns:
            Onboarding URL or None
        """
        if not self.enabled:
            return None
        
        try:
            account_link = self.stripe.AccountLink.create(
                account=account_id,
                refresh_url=refresh_url,
                return_url=return_url,
                type='account_onboarding'
            )
            return account_link.url
        except Exception as e:
            logger.error(f"Failed to create account link: {e}")
            return None
    
    def create_transfer(
        self,
        amount: float,
        destination_account_id: str,
        currency: str = 'usd',
        metadata: Optional[Dict] = None
    ) -> Optional[str]:
        """
        Transfer funds to provider
        
        Returns:
            Transfer ID or None
        """
        if not self.enabled:
            return None
        
        try:
            transfer = self.stripe.Transfer.create(
                amount=int(amount * 100),
                currency=currency.lower(),
                destination=destination_account_id,
                metadata=metadata or {}
            )
            logger.info(f"Created transfer: {transfer.id}")
            return transfer.id
        except Exception as e:
            logger.error(f"Failed to create transfer: {e}")
            return None
    
    def create_subscription(
        self,
        customer_id: str,
        price_id: str,
        metadata: Optional[Dict] = None
    ) -> Optional[Dict]:
        """
        Create subscription
        
        Returns:
            Dict with subscription info or None
        """
        if not self.enabled:
            return None
        
        try:
            subscription = self.stripe.Subscription.create(
                customer=customer_id,
                items=[{'price': price_id}],
                metadata=metadata or {},
                payment_behavior='default_incomplete',
                payment_settings={'save_default_payment_method': 'on_subscription'},
                expand=['latest_invoice.payment_intent']
            )
            
            return {
                'subscription_id': subscription.id,
                'client_secret': subscription.latest_invoice.payment_intent.client_secret,
                'status': subscription.status
            }
        except Exception as e:
            logger.error(f"Failed to create subscription: {e}")
            return None
    
    def cancel_subscription(self, subscription_id: str) -> bool:
        """Cancel subscription"""
        if not self.enabled:
            return False
        
        try:
            self.stripe.Subscription.delete(subscription_id)
            logger.info(f"Canceled subscription: {subscription_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to cancel subscription: {e}")
            return False
    
    def verify_webhook(self, payload: bytes, signature: str) -> Optional[Dict]:
        """
        Verify and parse webhook event
        
        Returns:
            Event dict or None if invalid
        """
        if not self.enabled or not self.webhook_secret:
            return None
        
        try:
            event = self.stripe.Webhook.construct_event(
                payload,
                signature,
                self.webhook_secret
            )
            return event
        except Exception as e:
            logger.error(f"Webhook verification failed: {e}")
            return None
    
    def calculate_platform_fee(
        self,
        amount: float,
        commission_rate: float
    ) -> Dict:
        """
        Calculate platform fees and provider payout
        
        Args:
            amount: Total transaction amount
            commission_rate: Commission rate (0.15 = 15%)
            
        Returns:
            Dict with breakdown
        """
        platform_fee = round(amount * commission_rate, 2)
        provider_payout = round(amount - platform_fee, 2)
        
        return {
            'total_amount': amount,
            'platform_fee': platform_fee,
            'provider_payout': provider_payout,
            'commission_rate': commission_rate
        }


# Singleton instance
payment_service = PaymentService()
