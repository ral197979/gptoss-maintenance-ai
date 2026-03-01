"""
Stripe Subscription Service for API Monetization
Handles subscription lifecycle for API access tiers
"""

import stripe
import os
import logging
from datetime import datetime
from app import db
from app.models.api_key import APIKey
from app.models.pricing_tier import PricingTier

stripe.api_key = os.getenv('STRIPE_SECRET_KEY')
logger = logging.getLogger(__name__)


class StripeSubscriptionService:
    """Handle Stripe subscriptions for API tiers"""
    
    # Map tier names to Stripe price IDs (configure in environment)
    TIER_PRICE_IDS = {
        'starter': os.getenv('STRIPE_PRICE_STARTER', 'price_starter'),
        'professional': os.getenv('STRIPE_PRICE_PRO', 'price_pro'),
        'enterprise': os.getenv('STRIPE_PRICE_ENTERPRISE', 'price_enterprise')
    }
    
    @classmethod
    def create_subscription(cls, user, api_key, tier='starter'):
        """
        Create a Stripe subscription when user upgrades API tier.
        
        Args:
            user: User model instance
            api_key: APIKey model instance
            tier: Tier name ('starter', 'professional', 'enterprise')
            
        Returns:
            Stripe Subscription object
        """
        if tier == 'free':
            # Free tier doesn't need subscription
            return None
        
        if tier not in cls.TIER_PRICE_IDS:
            raise ValueError(f"Invalid tier: {tier}")
        
        try:
            # Create or get Stripe customer
            if not user.stripe_customer_id:
                customer = stripe.Customer.create(
                    email=user.email,
                    name=f"{user.first_name} {user.last_name}",
                    metadata={
                        'user_id': user.id,
                        'tenant_id': user.tenant_id
                    }
                )
                user.stripe_customer_id = customer.id
                db.session.commit()
            else:
                customer = stripe.Customer.retrieve(user.stripe_customer_id)
            
            # Create subscription
            subscription = stripe.Subscription.create(
                customer=customer.id,
                items=[{
                    'price': cls.TIER_PRICE_IDS[tier]
                }],
                metadata={
                    'api_key_id': api_key.id,
                    'user_id': user.id,
                    'tier': tier
                }
            )
            
            # Update API key with subscription ID
            api_key.stripe_subscription_id = subscription.id
            db.session.commit()
            
            logger.info(f"Created subscription {subscription.id} for tier {tier}")
            return subscription
            
        except stripe.error.StripeError as e:
            logger.error(f"Stripe error creating subscription: {e}")
            raise e
    
    @classmethod
    def cancel_subscription(cls, api_key):
        """
        Cancel a Stripe subscription.
        
        Args:
            api_key: APIKey model instance
        """
        if not api_key.stripe_subscription_id:
            return None
        
        try:
            subscription = stripe.Subscription.delete(
                api_key.stripe_subscription_id
            )
            
            # Update API key
            api_key.stripe_subscription_id = None
            api_key.tier = 'free'
            api_key.rate_limit = 60
            api_key.monthly_quota = 1000
            db.session.commit()
            
            logger.info(f"Canceled subscription for API key {api_key.id}")
            return subscription
            
        except stripe.error.StripeError as e:
            logger.error(f"Stripe error canceling subscription: {e}")
            raise e
    
    @classmethod
    def upgrade_subscription(cls, api_key, new_tier):
        """
        Upgrade or downgrade a subscription to a new tier.
        
        Args:
            api_key: APIKey model instance
            new_tier: New tier name
        """
        if not api_key.stripe_subscription_id:
            # No existing subscription, create new one
            return cls.create_subscription(api_key.user, api_key, new_tier)
        
        try:
            # Get existing subscription
            subscription = stripe.Subscription.retrieve(api_key.stripe_subscription_id)
            
            # Update subscription item
            stripe.Subscription.modify(
                api_key.stripe_subscription_id,
                items=[{
                    'id': subscription['items']['data'][0].id,
                    'price': cls.TIER_PRICE_IDS[new_tier]
                }],
                proration_behavior='create_prorations',
                metadata={
                    'tier': new_tier
                }
            )
            
            # Update API key tier and limits
            tier_limits = {
                'starter': {'rate_limit': 120, 'monthly_quota': 10000},
                'professional': {'rate_limit': 300, 'monthly_quota': 100000},
                'enterprise': {'rate_limit': 1000, 'monthly_quota': 1000000}
            }
            
            limits = tier_limits.get(new_tier, tier_limits['starter'])
            api_key.tier = new_tier
            api_key.rate_limit = limits['rate_limit']
            api_key.monthly_quota = limits['monthly_quota']
            db.session.commit()
            
            logger.info(f"Upgraded subscription to {new_tier}")
            return subscription
            
        except stripe.error.StripeError as e:
            logger.error(f"Stripe error upgrading subscription: {e}")
            raise e
    
    @classmethod
    def handle_webhook_event(cls, event):
        """
        Handle Stripe webhook events.
        
        Args:
            event: Stripe Event object
        """
        event_type = event['type']
        
        if event_type == 'customer.subscription.created':
            cls._handle_subscription_created(event['data']['object'])
        
        elif event_type == 'customer.subscription.updated':
            cls._handle_subscription_updated(event['data']['object'])
        
        elif event_type == 'customer.subscription.deleted':
            cls._handle_subscription_deleted(event['data']['object'])
        
        elif event_type == 'invoice.payment_succeeded':
            cls._handle_payment_succeeded(event['data']['object'])
        
        elif event_type == 'invoice.payment_failed':
            cls._handle_payment_failed(event['data']['object'])
    
    @classmethod
    def _handle_subscription_created(cls, subscription):
        """Handle subscription.created webhook"""
        api_key_id = subscription['metadata'].get('api_key_id')
        if api_key_id:
            api_key = APIKey.query.get(api_key_id)
            if api_key:
                api_key.stripe_subscription_id = subscription['id']
                api_key.is_active = True
                db.session.commit()
    
    @classmethod
    def _handle_subscription_updated(cls, subscription):
        """Handle subscription.updated webhook"""
        # Find API key by subscription ID
        api_key = APIKey.query.filter_by(stripe_subscription_id=subscription['id']).first()
        if api_key:
            # Update status based on subscription status
            if subscription['status'] == 'active':
                api_key.is_active = True
            elif subscription['status'] in ['past_due', 'canceled', 'unpaid']:
                api_key.is_active = False
            
            db.session.commit()
    
    @classmethod
    def _handle_subscription_deleted(cls, subscription):
        """Handle subscription.deleted webhook"""
        api_key = APIKey.query.filter_by(stripe_subscription_id=subscription['id']).first()
        if api_key:
            api_key.stripe_subscription_id = None
            api_key.tier = 'free'
            api_key.is_active = False
            db.session.commit()
    
    @classmethod
    def _handle_payment_succeeded(cls, invoice):
        """Handle invoice.payment_succeeded webhook"""
        subscription_id = invoice.get('subscription')
        if subscription_id:
            api_key = APIKey.query.filter_by(stripe_subscription_id=subscription_id).first()
            if api_key:
                api_key.is_active = True
                db.session.commit()
    
    @classmethod
    def _handle_payment_failed(cls, invoice):
        """Handle invoice.payment_failed webhook"""
        subscription_id = invoice.get('subscription')
        if subscription_id:
            api_key = APIKey.query.filter_by(stripe_subscription_id=subscription_id).first()
            if api_key:
                # Suspend API key on payment failure
                api_key.is_active = False
                db.session.commit()
                
                logger.warning(f"API key {api_key.id} suspended due to payment failure")
