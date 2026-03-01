"""
Stripe Webhook Handler - NEW in v6.0.1
Handles Stripe Connect account updates
"""

from flask import Blueprint, request, jsonify
import stripe
import os
from app.models.marketplace_models import db
from app.models.stripe_account import StripeAccount
import logging

logger = logging.getLogger(__name__)

stripe_webhook_bp = Blueprint('stripe_webhook', __name__, url_prefix='/api/stripe')

@stripe_webhook_bp.route('/webhook', methods=['POST'])
def stripe_webhook():
    """Handle Stripe webhooks"""
    payload = request.get_data()
    sig_header = request.headers.get('Stripe-Signature')
    
    webhook_secret = os.getenv('STRIPE_WEBHOOK_SECRET')
    
    if not webhook_secret:
        logger.error("STRIPE_WEBHOOK_SECRET not configured")
        return jsonify({'error': 'Webhook not configured'}), 500
    
    try:
        event = stripe.Webhook.construct_event(
            payload, sig_header, webhook_secret
        )
    except ValueError:
        logger.error("Invalid webhook payload")
        return jsonify({'error': 'Invalid payload'}), 400
    except stripe.error.SignatureVerificationError:
        logger.error("Invalid webhook signature")
        return jsonify({'error': 'Invalid signature'}), 400
    
    # Handle the event
    event_type = event['type']
    
    if event_type == 'account.updated':
        handle_account_updated(event)
    elif event_type == 'account.application.deauthorized':
        handle_account_deauthorized(event)
    else:
        logger.info(f"Unhandled event type: {event_type}")
    
    return jsonify({'received': True}), 200

def handle_account_updated(event):
    """Handle account.updated event"""
    try:
        account_id = event['data']['object']['id']
        
        stripe_account = StripeAccount.query.filter_by(
            stripe_account_id=account_id
        ).first()
        
        if not stripe_account:
            logger.warning(f"Received webhook for unknown account: {account_id}")
            return
        
        # Fetch latest account data
        account_data = stripe.Account.retrieve(account_id)
        
        # Update account status
        stripe_account.charges_enabled = account_data.charges_enabled
        stripe_account.payouts_enabled = account_data.payouts_enabled
        stripe_account.details_submitted = account_data.details_submitted
        
        # Update requirements
        if hasattr(account_data, 'requirements'):
            stripe_account.requirements = {
                'currently_due': account_data.requirements.currently_due,
                'eventually_due': account_data.requirements.eventually_due,
                'past_due': account_data.requirements.past_due
            }
        
        db.session.commit()
        logger.info(f"Updated Stripe account {account_id}")
        
    except Exception as e:
        logger.error(f"Error handling account.updated: {str(e)}")
        db.session.rollback()

def handle_account_deauthorized(event):
    """Handle account.application.deauthorized event"""
    try:
        account_id = event['data']['object']['id']
        
        stripe_account = StripeAccount.query.filter_by(
            stripe_account_id=account_id
        ).first()
        
        if stripe_account:
            # Mark as deauthorized
            stripe_account.charges_enabled = False
            stripe_account.payouts_enabled = False
            db.session.commit()
            logger.info(f"Deauthorized Stripe account {account_id}")
        
    except Exception as e:
        logger.error(f"Error handling account.deauthorized: {str(e)}")
        db.session.rollback()
