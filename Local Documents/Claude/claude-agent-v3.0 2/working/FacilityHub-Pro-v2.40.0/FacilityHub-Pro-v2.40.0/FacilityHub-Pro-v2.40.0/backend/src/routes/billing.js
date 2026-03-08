/**
 * Billing Routes — /api/billing
 *
 * GET  /api/billing/plans           — Public plan listing
 * GET  /api/billing/subscription    — Current org subscription status
 * POST /api/billing/checkout        — Create Stripe Checkout session
 * POST /api/billing/portal          — Create Stripe Customer Portal session
 * POST /api/billing/webhook         — Stripe webhook receiver (public, sig-verified)
 *
 * Requires: STRIPE_SECRET_KEY and STRIPE_WEBHOOK_SECRET env vars.
 * Without them, endpoints return 503 with setup instructions.
 */

const router   = require('express').Router();
const { body, validationResult } = require('express-validator');
const { query } = require('../config/db');
const { authenticate, requireRole } = require('../middleware/auth');
const { requireOrg } = require('../middleware/tenancy');
const logger = require('../config/logger');

// ── Stripe client (lazy-init — graceful degradation when not configured) ──────
let stripe = null;
const getStripe = () => {
  if (stripe) return stripe;
  const key = process.env.STRIPE_SECRET_KEY;
  if (!key) return null;
  stripe = require('stripe')(key);
  return stripe;
};

const stripeRequired = (req, res, next) => {
  if (!getStripe()) {
    return res.status(503).json({
      error: 'Billing not configured',
      code:  'STRIPE_NOT_CONFIGURED',
      detail: 'Set STRIPE_SECRET_KEY and STRIPE_WEBHOOK_SECRET environment variables to enable billing.',
    });
  }
  next();
};

// ── GET /api/billing/plans — Public plan listing ──────────────
router.get('/plans', async (req, res, next) => {
  try {
    const { rows } = await query(
      `SELECT plan, display_name, seat_limit, price_monthly_usd, price_yearly_usd, features
       FROM billing_plans ORDER BY seat_limit ASC`
    );
    res.json({ plans: rows });
  } catch (err) { next(err); }
});

// ── GET /api/billing/subscription — Org subscription status ──
router.get('/subscription', [authenticate, requireOrg], async (req, res, next) => {
  try {
    const { rows } = await query(
      `SELECT
         o.plan, o.seat_limit, o.billing_status,
         o.current_period_start, o.current_period_end,
         o.cancel_at, o.trial_ends_at,
         o.payment_method_last4, o.payment_method_brand,
         COUNT(u.id) FILTER (WHERE u.is_active) AS active_seats,
         bp.display_name, bp.price_monthly_usd, bp.price_yearly_usd, bp.features
       FROM organizations o
       LEFT JOIN users u          ON u.organization_id = o.id
       LEFT JOIN billing_plans bp ON bp.plan::text = o.plan
       WHERE o.id = $1
       GROUP BY o.plan, o.seat_limit, o.billing_status, o.current_period_start,
                o.current_period_end, o.cancel_at, o.trial_ends_at,
                o.payment_method_last4, o.payment_method_brand,
                bp.display_name, bp.price_monthly_usd, bp.price_yearly_usd, bp.features`,
      [req.orgId]
    );
    if (!rows.length) return res.status(404).json({ error: 'Organization not found' });
    res.json(rows[0]);
  } catch (err) { next(err); }
});

// ── POST /api/billing/checkout — Create Stripe Checkout session ─
router.post('/checkout', [authenticate, requireOrg, requireRole('admin', 'facility_manager'), stripeRequired,
  body('plan').notEmpty().trim().isLength({ max: 50 }).withMessage('plan is required'),
  body('interval').optional().isIn(['month', 'year']).withMessage('interval must be month or year'),
], async (req, res, next) => {
  try {
    const errors = validationResult(req);
    if (!errors.isEmpty()) return res.status(400).json({ errors: errors.array() });
    const { plan, interval = 'month' } = req.body; // interval: 'month' | 'year'

    // Resolve Stripe Price ID from billing_plans
    const priceCol = interval === 'year' ? 'stripe_yearly_price_id' : 'stripe_monthly_price_id';
    const { rows: planRows } = await query(
      `SELECT ${priceCol} AS price_id, display_name FROM billing_plans WHERE plan = $1`,
      [plan]
    );
    if (!planRows.length || !planRows[0].price_id) {
      return res.status(400).json({ error: 'Selected plan or billing interval is not available. Contact your administrator.' });
    }

    const { rows: orgRows } = await query(
      'SELECT stripe_customer_id, name, billing_email FROM organizations WHERE id = $1',
      [req.orgId]
    );
    const org = orgRows[0];

    const s = getStripe();

    // Create or reuse Stripe customer
    let customerId = org.stripe_customer_id;
    if (!customerId) {
      const customer = await s.customers.create({
        name:  org.name,
        email: org.billing_email || req.user.email,
        metadata: { organization_id: req.orgId, plan },
      });
      customerId = customer.id;
      await query(
        'UPDATE organizations SET stripe_customer_id = $1, updated_at = NOW() WHERE id = $2',
        [customerId, req.orgId]
      );
    }

    const frontendUrl = process.env.FRONTEND_URL || 'http://localhost:5173';
    const session = await s.checkout.sessions.create({
      customer: customerId,
      payment_method_types: ['card'],
      line_items: [{ price: planRows[0].price_id, quantity: 1 }],
      mode: 'subscription',
      success_url: `${frontendUrl}/settings?tab=billing&checkout=success&session_id={CHECKOUT_SESSION_ID}`,
      cancel_url:  `${frontendUrl}/settings?tab=billing&checkout=cancelled`,
      subscription_data: {
        metadata: { organization_id: req.orgId, plan },
      },
      metadata: { organization_id: req.orgId, plan },
    });

    logger.info('Stripe checkout session created', {
      orgId: req.orgId, plan, interval, sessionId: session.id,
    });

    res.json({ url: session.url, sessionId: session.id });
  } catch (err) { next(err); }
});

// ── POST /api/billing/portal — Stripe Customer Portal ────────
router.post('/portal', [authenticate, requireOrg, requireRole('admin', 'facility_manager'), stripeRequired], async (req, res, next) => {
  try {
    const { rows } = await query(
      'SELECT stripe_customer_id FROM organizations WHERE id = $1', [req.orgId]
    );
    const customerId = rows[0]?.stripe_customer_id;
    if (!customerId) {
      return res.status(400).json({
        error: 'No billing account found. Complete a checkout first.',
        code:  'NO_STRIPE_CUSTOMER',
      });
    }

    const frontendUrl = process.env.FRONTEND_URL || 'http://localhost:5173';
    const session = await getStripe().billingPortal.sessions.create({
      customer:   customerId,
      return_url: `${frontendUrl}/settings?tab=billing`,
    });

    res.json({ url: session.url });
  } catch (err) { next(err); }
});

// ── POST /api/billing/webhook — Stripe webhook receiver ───────
// NOTE: This route uses express.raw body parser — must be mounted BEFORE
// express.json() in server.js, OR use the raw body trick below.
// The router reads the raw body via req.rawBody set by a custom middleware.
router.post('/webhook', express_raw_handler, async (req, res) => {
  const webhookSecret = process.env.STRIPE_WEBHOOK_SECRET;
  const s = getStripe();

  if (!webhookSecret || !s) {
    logger.warn('Stripe webhook received but STRIPE_WEBHOOK_SECRET not configured');
    return res.status(200).json({ received: true }); // Always 200 to Stripe
  }

  let event;
  try {
    const sig = req.headers['stripe-signature'];
    event = s.webhooks.constructEvent(req.rawBody || req.body, sig, webhookSecret);
  } catch (err) {
    logger.warn('Stripe webhook signature verification failed', { err: err.message });
    return res.status(400).json({ error: 'Invalid signature' });
  }

  // Idempotency: skip if already processed
  const { rows: existing } = await query(
    'SELECT id FROM billing_events WHERE stripe_event_id = $1', [event.id]
  ).catch(() => ({ rows: [] }));

  if (existing.length) {
    return res.status(200).json({ received: true, duplicate: true });
  }

  let processingError = null;

  try {
    await processWebhookEvent(event);
  } catch (err) {
    logger.error('Stripe webhook processing error', { eventId: event.id, err: err.message });
    // LOW-SEC FIX: Truncate error to prevent unbounded data in billing_events table
    processingError = String(err.message || 'processing_error').slice(0, 500);
  }

  // Persist event regardless of processing outcome (for audit + retry)
  await query(
    `INSERT INTO billing_events (event_type, stripe_event_id, payload, error)
     VALUES ($1, $2, $3, $4)
     ON CONFLICT (stripe_event_id) DO NOTHING`,
    [event.type, event.id, JSON.stringify(event.data.object), processingError]
  ).catch(e => logger.error('Failed to persist billing_event', { e: e.message }));

  res.status(200).json({ received: true });
});

// ── Webhook event processor ───────────────────────────────────
async function processWebhookEvent(event) {
  const data = event.data.object;

  switch (event.type) {
    case 'checkout.session.completed': {
      if (data.mode !== 'subscription') break;
      const orgId = data.metadata?.organization_id;
      if (!orgId) break;
      await query(
        `UPDATE organizations SET
           stripe_sub_id = $1, billing_status = 'active', updated_at = NOW()
         WHERE id = $2`,
        [data.subscription, orgId]
      );
      logger.info('Stripe: subscription activated', { orgId, subId: data.subscription });
      break;
    }

    case 'customer.subscription.updated': {
      const orgId = data.metadata?.organization_id;
      if (!orgId) break;

      // Map Stripe plan to our plan tier
      const priceId  = data.items?.data?.[0]?.price?.id;
      const { rows } = await query(
        `SELECT plan FROM billing_plans WHERE stripe_monthly_price_id = $1 OR stripe_yearly_price_id = $1`,
        [priceId]
      );
      const plan      = rows[0]?.plan || data.metadata?.plan;
      const seatLimit = await getPlanSeatLimit(plan);

      await query(
        `UPDATE organizations SET
           plan = COALESCE($1, plan),
           seat_limit = COALESCE($2, seat_limit),
           billing_status = $3,
           stripe_sub_id = $4,
           current_period_start = to_timestamp($5),
           current_period_end   = to_timestamp($6),
           cancel_at = $7,
           updated_at = NOW()
         WHERE id = $8`,
        [
          plan, seatLimit,
          mapStripeStatus(data.status),
          data.id,
          data.current_period_start,
          data.current_period_end,
          data.cancel_at ? new Date(data.cancel_at * 1000).toISOString() : null,
          orgId,
        ]
      );
      logger.info('Stripe: subscription updated', { orgId, plan, status: data.status });
      break;
    }

    case 'customer.subscription.deleted': {
      const orgId = data.metadata?.organization_id;
      if (!orgId) break;
      await query(
        `UPDATE organizations SET billing_status = 'canceled', updated_at = NOW() WHERE id = $1`,
        [orgId]
      );
      logger.warn('Stripe: subscription cancelled', { orgId });
      break;
    }

    case 'invoice.payment_failed': {
      const customerId = data.customer;
      await query(
        `UPDATE organizations SET billing_status = 'past_due', updated_at = NOW()
         WHERE stripe_customer_id = $1`,
        [customerId]
      );
      logger.warn('Stripe: payment failed', { customerId });
      break;
    }

    case 'invoice.payment_succeeded': {
      const customerId = data.customer;
      await query(
        `UPDATE organizations SET billing_status = 'active', updated_at = NOW()
         WHERE stripe_customer_id = $1`,
        [customerId]
      );
      break;
    }

    default:
      logger.debug('Stripe: unhandled event type', { type: event.type });
  }
}

async function getPlanSeatLimit(plan) {
  if (!plan) return null;
  const { rows } = await query('SELECT seat_limit FROM billing_plans WHERE plan = $1', [plan]);
  return rows[0]?.seat_limit || null;
}

function mapStripeStatus(stripeStatus) {
  const map = {
    active:            'active',
    past_due:          'past_due',
    canceled:          'canceled',
    trialing:          'trialing',
    paused:            'paused',
    incomplete:        'past_due',
    incomplete_expired:'canceled',
    unpaid:            'past_due',
  };
  return map[stripeStatus] || 'active';
}

// Raw body extraction for Stripe signature verification
function express_raw_handler(req, res, next) {
  // If already have raw body (set by server.js verify callback), skip
  if (req.rawBody) return next();
  const chunks = [];
  req.on('data', c => chunks.push(c));
  req.on('end', () => { req.rawBody = Buffer.concat(chunks); next(); });
  req.on('error', next);
}

module.exports = router;
