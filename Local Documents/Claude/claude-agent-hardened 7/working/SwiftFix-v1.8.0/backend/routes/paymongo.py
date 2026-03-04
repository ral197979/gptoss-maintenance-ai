"""
SwiftFix — PayMongo Payment Routes  (F2)

Supports:
  GCash   — redirect-based source flow  (payment_method_type='gcash')
  Maya    — redirect-based source flow  (payment_method_type='paymaya')
  Card    — PaymentIntent + PaymentMethod attach (payment_method_type='card')

Endpoints (all under /api/payments/paymongo):
  POST /create-source        — create GCash or Maya Source, return checkout_url
  POST /create-intent        — create card PaymentIntent, return client_key for JS SDK
  GET  /return               — customer lands here after GCash/Maya redirect
  POST /webhook              — PayMongo webhook (payment.paid, source.chargeable, etc.)
  POST /refund/<payment_id>  — issue full or partial refund via PayMongo

Config (env vars):
  PAYMONGO_SECRET_KEY   — sk_live_xxx or sk_test_xxx
  PAYMONGO_PUBLIC_KEY   — pk_live_xxx or pk_test_xxx (sent to frontend)
  PAYMONGO_WEBHOOK_SECRET — whsec_xxx for signature verification
  FRONTEND_BASE_URL     — base URL for return redirect (e.g. https://swiftfix.ph)

PayMongo docs: https://developers.paymongo.com
"""

import base64
import hashlib
import hmac
import json
import logging
import os
import urllib.parse
import urllib.request
from datetime import datetime

from flask import Blueprint, current_app, g, jsonify, redirect, request
from backend.middleware.auth import require_auth  # C-02: canonical auth
from backend.extensions import limiter           # M-06: rate limiting for webhook

from backend.models import db
from backend.models.payment import Payment
from backend.models.service_request import ServiceRequest

logger = logging.getLogger(__name__)

paymongo_bp = Blueprint('paymongo', __name__)

# ── PayMongo API base ─────────────────────────────────────────────────────────
PM_API = 'https://api.paymongo.com/v1'

# Payment method type strings (PayMongo canonical names)
PM_GCASH  = 'gcash'
PM_MAYA   = 'paymaya'
PM_CARD   = 'card'


# ── Auth helpers ──────────────────────────────────────────────────────────────

def _get_current_user_id():
    """C-02 FIX: was flask_jwt_extended (never initialized).
    Now reads g.user_id set by canonical @require_auth decorator."""
    from flask import g
    return str(g.user_id) if getattr(g, 'user_id', None) else None

def _require_auth():
    uid = _get_current_user_id()
    if not uid:
        return None, (jsonify({'error': 'Authentication required'}), 401)
    return uid, None


# ── HTTP helper (stdlib — no requests dependency) ─────────────────────────────

def _pm_request(method, path, payload=None, secret_key=None):
    """
    Make an authenticated request to the PayMongo API.
    Returns (http_status_code, response_dict).
    """
    sk = secret_key or current_app.config.get('PAYMONGO_SECRET_KEY', '')
    if not sk:
        return 503, {'error': 'PAYMONGO_SECRET_KEY not configured'}

    # PayMongo uses HTTP Basic Auth: base64(secret_key + ':')
    token = base64.b64encode(f'{sk}:'.encode()).decode()
    headers = {
        'Authorization':  f'Basic {token}',
        'Content-Type':   'application/json',
        'Accept':         'application/json',
    }
    body = json.dumps(payload).encode() if payload else None
    url  = f'{PM_API}{path}'
    req  = urllib.request.Request(url, data=body, headers=headers, method=method.upper())

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        try:
            err_body = json.loads(e.read())
        except Exception:
            err_body = {'error': 'Payment gateway error'}
        return e.code, err_body
    except Exception as exc:
        logger.error(f'PayMongo {method} {path} failed: {exc}')
        return 0, {'error': 'Payment gateway error'}


# ── Amount helpers ─────────────────────────────────────────────────────────────

def _to_centavos(amount_php):
    """Convert ₱ amount (float/Decimal) to integer centavos."""
    return int(float(amount_php) * 100)

def _from_centavos(centavos):
    """Convert centavos back to ₱."""
    return round(centavos / 100, 2)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. CREATE SOURCE  (GCash / Maya redirect flow)
# ═══════════════════════════════════════════════════════════════════════════════

@require_auth
@paymongo_bp.route('/create-source', methods=['POST'])
def create_source():
    """
    Create a PayMongo Source for GCash or Maya.
    The response includes a checkout_url — redirect the customer there.
    After payment, PayMongo redirects to /api/payments/paymongo/return?...

    Request JSON:
      {
        "service_request_id": 42,
        "payment_method": "gcash" | "maya",
        "success_url": "https://...",   // optional override
        "failed_url": "https://..."     // optional override
      }
    """
    uid, err = _require_auth()
    if err:
        return err

    data               = request.get_json() or {}
    service_request_id = data.get('service_request_id')
    method             = data.get('payment_method', PM_GCASH).lower()

    if method not in (PM_GCASH, PM_MAYA, 'maya'):
        return jsonify({'error': f'Unsupported method for source flow: {method}'}), 400

    # Normalize 'maya' → PayMongo canonical 'paymaya'
    pm_method = PM_MAYA if method in ('maya', PM_MAYA) else PM_GCASH

    # Validate service request
    sr = ServiceRequest.query.filter_by(id=service_request_id, customer_id=uid).first()
    if not sr:
        # Also try user_id field name variant
        sr = ServiceRequest.query.filter_by(id=service_request_id).first()
    if not sr:
        return jsonify({'error': 'Service request not found'}), 404

    try:
        amount_php = float(sr.total_price or sr.price or 0)
    except (TypeError, ValueError):
        return jsonify({'error': 'Invalid price in service request'}), 400
    if amount_php <= 0:
        return jsonify({'error': 'Invalid amount — service request has no price'}), 400

    # SEC: Enforce maximum payment amount to prevent accidental or malicious overcharges
    max_amount = float(current_app.config.get('MAX_PAYMENT_AMOUNT_PHP', 500000))
    if amount_php > max_amount:
        logger.warning(f'Payment amount {amount_php} exceeds max {max_amount} for SR {service_request_id}')
        return jsonify({'error': f'Amount exceeds maximum allowed ({max_amount} PHP)'}), 400

    # Build return URLs
    frontend_base = current_app.config.get('FRONTEND_BASE_URL', '').rstrip('/')
    return_base   = f'{request.host_url.rstrip("/")}/api/payments/paymongo/return'
    success_url   = data.get('success_url') or f'{frontend_base}/customer-dashboard.html?payment=success&booking={service_request_id}'
    failed_url    = data.get('failed_url')  or f'{frontend_base}/customer-dashboard.html?payment=failed&booking={service_request_id}'
    redirect_url  = f'{return_base}?booking_id={service_request_id}&method={pm_method}'

    status_code, resp = _pm_request('POST', '/sources', {
        'data': {
            'attributes': {
                'amount':   _to_centavos(amount_php),
                'currency': 'PHP',
                'type':     pm_method,
                'redirect': {
                    'success': redirect_url + '&status=success',
                    'failed':  redirect_url + '&status=failed',
                },
                'billing': {
                    'name':    getattr(sr, 'customer_name', 'SwiftFix Customer'),
                    'email':   getattr(sr, 'customer_email', ''),
                    'phone':   getattr(sr, 'customer_phone', ''),
                    'address': {
                        'line1':   getattr(sr, 'location', ''),
                        'country': 'PH',
                    },
                },
                'metadata': {
                    'service_request_id': str(service_request_id),
                    'user_id':            str(uid),
                    'service_type':       getattr(sr, 'service_type', ''),
                },
            }
        }
    })

    if status_code not in (200, 201):
        logger.error(f'PayMongo create-source failed {status_code}: {resp}')
        return jsonify({'error': 'PayMongo source creation failed', 'details': resp}), 502

    source_data   = resp['data']
    source_id     = source_data['id']
    checkout_url  = source_data['attributes']['redirect']['checkout_url']

    # Persist to Payment record
    payment = Payment.query.filter_by(service_request_id=service_request_id).first()
    if not payment:
        payment = Payment(
            user_id=str(uid),
            service_request_id=service_request_id,
            amount=amount_php,
            currency='PHP',
            status='pending',
        )
        db.session.add(payment)

    payment.payment_gateway      = 'paymongo'
    payment.payment_method_type  = pm_method
    payment.paymongo_source_id   = source_id
    payment.checkout_url         = checkout_url
    payment.return_url           = redirect_url
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to create payment'}), 500

    return jsonify({
        'success':      True,
        'source_id':    source_id,
        'checkout_url': checkout_url,
        'method':       pm_method,
        'amount_php':   amount_php,
    }), 201


# ═══════════════════════════════════════════════════════════════════════════════
# 2. CREATE PAYMENT INTENT  (card via PayMongo JS SDK)
# ═══════════════════════════════════════════════════════════════════════════════

@require_auth
@paymongo_bp.route('/create-intent', methods=['POST'])
def create_payment_intent():
    """
    Create a PayMongo PaymentIntent for card payments.
    Returns client_key for frontend JS SDK confirmation.

    Request JSON: { "service_request_id": 42 }
    """
    uid, err = _require_auth()
    if err:
        return err

    data               = request.get_json() or {}
    service_request_id = data.get('service_request_id')

    sr = ServiceRequest.query.filter_by(id=service_request_id, customer_id=uid).first()
    if not sr:
        sr = ServiceRequest.query.filter_by(id=service_request_id).first()
    if not sr:
        return jsonify({'error': 'Service request not found'}), 404

    try:
        amount_php = float(sr.total_price or sr.price or 0)
    except (TypeError, ValueError):
        return jsonify({'error': 'Invalid price in service request'}), 400
    if amount_php <= 0:
        return jsonify({'error': 'Invalid amount'}), 400

    # SEC: Enforce maximum payment amount
    max_amount = float(current_app.config.get('MAX_PAYMENT_AMOUNT_PHP', 500000))
    if amount_php > max_amount:
        logger.warning(f'Card payment amount {amount_php} exceeds max {max_amount} for SR {service_request_id}')
        return jsonify({'error': f'Amount exceeds maximum allowed ({max_amount} PHP)'}), 400

    status_code, resp = _pm_request('POST', '/payment_intents', {
        'data': {
            'attributes': {
                'amount':                  _to_centavos(amount_php),
                'payment_method_allowed':  ['card', PM_GCASH, PM_MAYA],
                'currency':                'PHP',
                'description':             f'SwiftFix Booking #{service_request_id}',
                'statement_descriptor':    'SWIFTFIX',
                'metadata': {
                    'service_request_id': str(service_request_id),
                    'user_id':            str(uid),
                },
            }
        }
    })

    if status_code not in (200, 201):
        logger.error(f'PayMongo create-intent failed {status_code}: {resp}')
        return jsonify({'error': 'PaymentIntent creation failed', 'details': resp}), 502

    intent_data = resp['data']
    intent_id   = intent_data['id']
    client_key  = intent_data['attributes'].get('client_key', '')

    # Persist
    payment = Payment.query.filter_by(service_request_id=service_request_id).first()
    if not payment:
        payment = Payment(
            user_id=str(uid),
            service_request_id=service_request_id,
            amount=amount_php,
            currency='PHP',
            status='pending',
        )
        db.session.add(payment)

    payment.payment_gateway               = 'paymongo'
    payment.payment_method_type           = 'card'
    payment.paymongo_payment_intent_id    = intent_id
    payment.paymongo_client_key           = client_key
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to create payment intent'}), 500

    public_key = current_app.config.get('PAYMONGO_PUBLIC_KEY', '')

    return jsonify({
        'success':    True,
        'intent_id':  intent_id,
        'client_key': client_key,
        'public_key': public_key,
        'amount_php': amount_php,
    }), 201


# ═══════════════════════════════════════════════════════════════════════════════
# 3. RETURN HANDLER  (customer redirected back from GCash / Maya)
# ═══════════════════════════════════════════════════════════════════════════════

@paymongo_bp.route('/return', methods=['GET'])
def payment_return():
    """
    GET /api/payments/paymongo/return
    PayMongo redirects the customer here after GCash/Maya payment.
    Query params: booking_id, method, status (success|failed)
    """
    booking_id = request.args.get('booking_id')
    status     = request.args.get('status', 'unknown')
    method     = request.args.get('method', '')
    source_id  = request.args.get('source_id', '')    # PayMongo may append this
    frontend   = current_app.config.get('FRONTEND_BASE_URL', '').rstrip('/')

    if status == 'success':
        # Mark payment as chargeable (webhook will confirm final paid state)
        payment = Payment.query.filter_by(service_request_id=booking_id).first()
        if payment and payment.payment_gateway == 'paymongo':
            payment.status = 'chargeable'
            if source_id:
                payment.paymongo_source_id = source_id
            try:
                db.session.commit()
            except Exception:
                db.session.rollback()
            logger.info(f'GCash/Maya return: booking {booking_id} chargeable')

        return redirect(f'{frontend}/customer-dashboard.html?payment=processing&booking={booking_id}&method={method}')
    else:
        # Failed or cancelled
        payment = Payment.query.filter_by(service_request_id=booking_id).first()
        if payment and payment.payment_gateway == 'paymongo':
            payment.status = 'failed'
            try:
                db.session.commit()
            except Exception:
                db.session.rollback()

        return redirect(f'{frontend}/customer-dashboard.html?payment=failed&booking={booking_id}')


# ═══════════════════════════════════════════════════════════════════════════════
# 4. WEBHOOK
# ═══════════════════════════════════════════════════════════════════════════════

@paymongo_bp.route('/webhook', methods=['POST'])
@limiter.limit("120 per minute")   # M-06 FIX: no rate limiting before; flood protection added
def paymongo_webhook():
    """
    POST /api/payments/paymongo/webhook
    Receives PayMongo webhook events.

    Register this URL in: PayMongo Dashboard → Developers → Webhooks
    Events to subscribe: payment.paid, payment.failed, source.chargeable

    Verifies signature using PAYMONGO_WEBHOOK_SECRET (whsec_xxx).
    """
    raw_body   = request.get_data()
    signature  = request.headers.get('Paymongo-Signature', '')
    secret     = current_app.config.get('PAYMONGO_WEBHOOK_SECRET', '')

    # FIX-13: Enforce HMAC verification — reject if secret is not configured or signature is absent.
    # Prevents spoofed payment confirmations from triggering fulfilment.
    if not secret:
        logger.error(
            'PAYMONGO_WEBHOOK_SECRET is not set. Configure it to enable webhook processing. '
            'Rejecting webhook to prevent unauthenticated payment confirmations.'
        )
        # SEC: Return 401 (not 503) so PayMongo stops retrying unverifiable webhooks.
        # 503 causes PayMongo to retry indefinitely, accumulating unverified events.
        return jsonify({'error': 'Webhook verification unavailable'}), 401

    if not signature:
        logger.warning('PayMongo webhook received without Paymongo-Signature header — rejected')
        return jsonify({'error': 'Missing signature'}), 401

    # Verify signature (HMAC-SHA256 of raw body with webhook secret)
    try:
        # PayMongo signature format: "t=<timestamp>,te=<hash>,li=<hash>"
        parts      = dict(p.split('=', 1) for p in signature.split(',') if '=' in p)
        timestamp  = parts.get('t', '')
        sig_hash   = parts.get('te') or parts.get('li', '')
        signed_msg = f'{timestamp}.{raw_body.decode()}'.encode()
        expected   = hmac.new(secret.encode(), signed_msg, hashlib.sha256).hexdigest()
        if not sig_hash or not hmac.compare_digest(expected, sig_hash):
            logger.warning('PayMongo webhook: signature mismatch — possible spoofed event')
            return jsonify({'error': 'Invalid signature'}), 401
    except Exception as sig_err:
        logger.warning(f'PayMongo webhook signature check error: {sig_err}')
        return jsonify({'error': 'Signature verification failed'}), 401

    try:
        payload    = json.loads(raw_body)
        event_type = payload.get('data', {}).get('attributes', {}).get('type', '')
        event_data = payload.get('data', {}).get('attributes', {}).get('data', {})
    except (json.JSONDecodeError, Exception) as e:
        logger.error(f'PayMongo webhook parse error: {e}')
        return jsonify({'error': 'Invalid JSON'}), 400

    logger.info(f'PayMongo webhook event: {event_type}')

    if event_type == 'payment.paid':
        _handle_payment_paid(event_data)
    elif event_type == 'payment.failed':
        _handle_payment_failed(event_data)
    elif event_type == 'source.chargeable':
        _handle_source_chargeable(event_data)
    else:
        logger.info(f'PayMongo webhook: unhandled event type {event_type}')

    # Always return 200 to acknowledge receipt
    return jsonify({'received': True}), 200


def _handle_payment_paid(event_data):
    """Mark the Payment row as completed when PayMongo confirms payment.paid."""
    try:
        attrs      = event_data.get('attributes', {})
        source     = attrs.get('source', {})
        source_id  = source.get('id', '')
        intent_id  = attrs.get('payment_intent_id', '')
        meta       = attrs.get('metadata', {})
        booking_id = meta.get('service_request_id') or meta.get('booking_id')

        payment = None
        if intent_id:
            payment = Payment.query.filter_by(paymongo_payment_intent_id=intent_id).first()
        if not payment and source_id:
            payment = Payment.query.filter_by(paymongo_source_id=source_id).first()
        if not payment and booking_id:
            payment = Payment.query.filter_by(service_request_id=booking_id).first()

        if payment:
            payment.status = 'completed'
            payment.updated_at = datetime.utcnow()
            # Optionally mark the service request as paid
            sr = ServiceRequest.query.get(payment.service_request_id)
            if sr:
                sr.payment_status = 'paid'
            db.session.commit()
            logger.info(f'payment.paid: payment {payment.id} → completed')

            # Send payment confirmation email to customer
            try:
                from backend.models.user import User
                from backend.utils.email_notifications import send_payment_confirmation
                customer = User.query.get(payment.user_id) if hasattr(payment, 'user_id') else None
                if not customer and sr:
                    customer = User.query.get(sr.user_id)
                if customer:
                    send_payment_confirmation(
                        user_email=customer.email,
                        user_name=customer.full_name or customer.email,
                        amount=float(payment.amount or 0),
                        transaction_id=str(payment.id),
                        booking_id=payment.service_request_id or 0,
                        service_type=sr.service_type if sr else 'Service',
                        payment_method='GCash / Maya (PayMongo)',
                        paid_at=datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC'),
                    )
            except Exception as _email_err:
                logger.warning(f'Payment confirmation email failed (non-fatal): {_email_err}')
    except Exception as e:
        db.session.rollback()
        logger.error(f'_handle_payment_paid error: {e}', exc_info=True)


def _handle_payment_failed(event_data):
    """Mark payment as failed on payment.failed event."""
    try:
        attrs     = event_data.get('attributes', {})
        meta      = attrs.get('metadata', {})
        intent_id = attrs.get('payment_intent_id', '')
        booking_id= meta.get('service_request_id')

        payment = None
        if intent_id:
            payment = Payment.query.filter_by(paymongo_payment_intent_id=intent_id).first()
        if not payment and booking_id:
            payment = Payment.query.filter_by(service_request_id=booking_id).first()

        if payment:
            payment.status = 'failed'
            db.session.commit()
            logger.info(f'payment.failed: payment {payment.id} → failed')
    except Exception as e:
        db.session.rollback()
        logger.error(f'_handle_payment_failed error: {e}', exc_info=True)


def _handle_source_chargeable(event_data):
    """
    When GCash/Maya Source becomes chargeable, immediately create a Payment
    against it to capture the funds.
    """
    try:
        source_id  = event_data.get('id', '')
        attrs      = event_data.get('attributes', {})
        amount     = attrs.get('amount', 0)
        currency   = attrs.get('currency', 'PHP')
        meta       = attrs.get('metadata', {})
        booking_id = meta.get('service_request_id')

        payment = Payment.query.filter_by(paymongo_source_id=source_id).first()
        if not payment:
            logger.warning(f'source.chargeable: no Payment found for source {source_id}')
            return

        # Create a PayMongo Payment against the source
        status_code, resp = _pm_request('POST', '/payments', {
            'data': {
                'attributes': {
                    'amount':      amount,
                    'currency':    currency,
                    'source': {
                        'id':   source_id,
                        'type': 'source',
                    },
                    'description': f'SwiftFix Booking #{booking_id}',
                }
            }
        })

        if status_code in (200, 201):
            pm_payment = resp['data']
            pm_status  = pm_payment['attributes'].get('status', '')
            if pm_status == 'paid':
                payment.status = 'completed'
                sr = ServiceRequest.query.get(payment.service_request_id)
                if sr:
                    sr.payment_status = 'paid'
                db.session.commit()
                logger.info(f'source.chargeable: captured payment for booking {booking_id}')
            else:
                logger.warning(f'source.chargeable: capture returned status {pm_status}')
        else:
            logger.error(f'source.chargeable: capture failed {status_code}: {resp}')
    except Exception as e:
        db.session.rollback()
        logger.error(f'_handle_source_chargeable error: {e}', exc_info=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. REFUND
# ═══════════════════════════════════════════════════════════════════════════════

@require_auth
@paymongo_bp.route('/refund/<int:payment_id>', methods=['POST'])
def refund_payment(payment_id):
    """
    POST /api/payments/paymongo/refund/<payment_id>
    Issue a full or partial refund via PayMongo.

    Request JSON: { "amount": 500.00, "reason": "duplicate" }
    reason: 'duplicate' | 'fraudulent' | 'requested_by_customer'
    """
    uid, err = _require_auth()
    if err:
        return err

    payment = Payment.query.get(payment_id)
    if not payment or str(payment.user_id) != str(uid):
        return jsonify({'error': 'Payment not found'}), 404
    if payment.payment_gateway != 'paymongo':
        return jsonify({'error': 'This payment was not processed by PayMongo'}), 400
    if payment.status not in ('completed',):
        return jsonify({'error': f'Cannot refund payment in status: {payment.status}'}), 400

    data           = request.get_json() or {}
    refund_amount  = data.get('amount', float(payment.amount))
    reason         = data.get('reason', 'requested_by_customer')

    # Find the PayMongo Payment ID to refund
    # We need to look it up from the intent if we don't store it directly
    pm_payment_id = None
    if payment.paymongo_payment_intent_id:
        st, pi_resp = _pm_request('GET', f'/payment_intents/{payment.paymongo_payment_intent_id}')
        if st == 200:
            payments_list = pi_resp['data']['attributes'].get('payments', [])
            paid_payments = [p for p in payments_list if p.get('attributes', {}).get('status') == 'paid']
            if paid_payments:
                pm_payment_id = paid_payments[0]['id']

    if not pm_payment_id:
        return jsonify({'error': 'Could not locate PayMongo payment to refund'}), 400

    status_code, resp = _pm_request('POST', '/refunds', {
        'data': {
            'attributes': {
                'amount':     _to_centavos(refund_amount),
                'payment_id': pm_payment_id,
                'reason':     reason,
                'notes':      f'SwiftFix refund for booking {payment.service_request_id}',
                'metadata': {
                    'booking_id': str(payment.service_request_id),
                    'user_id':    str(uid),
                },
            }
        }
    })

    if status_code in (200, 201):
        payment.status = 'refunded'
        try:
            db.session.commit()
        except Exception:
            db.session.rollback()
            return jsonify({'error': 'Failed to record refund'}), 500
        refund_data = resp.get('data', {})
        return jsonify({
            'success':   True,
            'refund_id': refund_data.get('id'),
            'amount':    refund_amount,
            'status':    'refunded',
        }), 200
    else:
        logger.error(f'PayMongo refund failed {status_code}: {resp}')
        return jsonify({'error': 'Refund failed', 'details': resp}), 502


# ═══════════════════════════════════════════════════════════════════════════════
# 6. STATUS CHECK
# ═══════════════════════════════════════════════════════════════════════════════

@require_auth
@paymongo_bp.route('/status/<int:payment_id>', methods=['GET'])
def payment_status(payment_id):
    """
    GET /api/payments/paymongo/status/<payment_id>
    Poll payment status — used by frontend after returning from GCash/Maya.
    """
    uid, err = _require_auth()
    if err:
        return err

    payment = Payment.query.get(payment_id)
    if not payment or str(payment.user_id) != str(uid):
        return jsonify({'error': 'Not found'}), 404

    return jsonify({
        'payment_id':   payment.id,
        'status':       payment.status,
        'gateway':      payment.payment_gateway,
        'method':       payment.payment_method_type,
        'amount':       float(payment.amount),
        'currency':     payment.currency,
        'checkout_url': payment.checkout_url,
        'updated_at':   payment.updated_at.isoformat() if payment.updated_at else None,
    }), 200


# ═══════════════════════════════════════════════════════════════════════════════
# 7. PUBLIC KEY ENDPOINT  (frontend needs this to init PayMongo.js)
# ═══════════════════════════════════════════════════════════════════════════════

@paymongo_bp.route('/config', methods=['GET'])
def paymongo_config():
    """
    GET /api/payments/paymongo/config
    Returns the public key and enabled methods for the frontend.
    Safe to call without auth.
    """
    pk = current_app.config.get('PAYMONGO_PUBLIC_KEY', '')
    enabled = bool(pk)
    return jsonify({
        'enabled':     enabled,
        'public_key':  pk if enabled else None,
        'methods':     ['gcash', 'maya', 'card'] if enabled else [],
        'currency':    'PHP',
        'demo_mode':   not enabled,
        'setup_docs':  'https://developers.paymongo.com' if not enabled else None,
    }), 200
