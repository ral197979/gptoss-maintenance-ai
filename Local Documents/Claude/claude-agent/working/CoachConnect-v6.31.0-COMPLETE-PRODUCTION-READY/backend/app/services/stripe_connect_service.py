"""
Stripe Connect Service - FIXED v6.0.1
CoachConnect v6.0.1

Enhanced with environment validation and error handling
"""

import os
import stripe
import logging

logger = logging.getLogger(__name__)

stripe.api_key = os.getenv('STRIPE_SECRET_KEY')


class StripeConnectService:
    """Stripe Connect service with validation"""
    
    STRIPE_SECRET_KEY = os.getenv('STRIPE_SECRET_KEY')
    STRIPE_WEBHOOK_SECRET = os.getenv('STRIPE_WEBHOOK_SECRET')
    
    @classmethod
    def validate_config(cls):
        """Validate Stripe configuration on startup"""
        errors = []
        
        if not cls.STRIPE_SECRET_KEY:
            errors.append("STRIPE_SECRET_KEY not set")
        elif not cls.STRIPE_SECRET_KEY.startswith('sk_'):
            errors.append("STRIPE_SECRET_KEY has invalid format (should start with sk_)")
        
        if not cls.STRIPE_WEBHOOK_SECRET:
            logger.warning("STRIPE_WEBHOOK_SECRET not set - webhooks will not work")
        
        if errors:
            error_msg = "Stripe configuration errors: " + ", ".join(errors)
            logger.error(error_msg)
            raise EnvironmentError(error_msg)
        
        logger.info("Stripe configuration validated successfully")
        return True
    
    @classmethod
    def create_connect_account(cls, email, country='US'):
        """Create Stripe Connect account"""
        try:
            cls.validate_config()
            
            account = stripe.Account.create(
                type='express',
                country=country,
                email=email,
                capabilities={
                    'card_payments': {'requested': True},
                    'transfers': {'requested': True},
                },
            )
            
            logger.info(f"Created Stripe account for {email}")
            return account
            
        except stripe.error.StripeError as e:
            logger.error(f"Stripe error creating account: {str(e)}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error creating account: {str(e)}")
            raise
    
    @classmethod
    def create_account_link(cls, account_id, refresh_url, return_url):
        """Create onboarding link"""
        try:
            cls.validate_config()
            
            account_link = stripe.AccountLink.create(
                account=account_id,
                refresh_url=refresh_url,
                return_url=return_url,
                type='account_onboarding',
            )
            
            return account_link
            
        except stripe.error.StripeError as e:
            logger.error(f"Stripe error creating link: {str(e)}")
            raise
    
    @classmethod
    def get_account(cls, account_id):
        """Get Stripe account details"""
        try:
            cls.validate_config()
            return stripe.Account.retrieve(account_id)
        except stripe.error.StripeError as e:
            logger.error(f"Stripe error retrieving account: {str(e)}")
            raise
    
    @classmethod
    def create_payout(cls, account_id, amount, currency='usd'):
        """Create payout to connected account"""
        try:
            cls.validate_config()
            
            transfer = stripe.Transfer.create(
                amount=int(amount * 100),  # Convert to cents
                currency=currency,
                destination=account_id,
            )
            
            logger.info(f"Created payout of {amount} {currency} to {account_id}")
            return transfer
            
        except stripe.error.StripeError as e:
            logger.error(f"Stripe error creating payout: {str(e)}")
            raise
