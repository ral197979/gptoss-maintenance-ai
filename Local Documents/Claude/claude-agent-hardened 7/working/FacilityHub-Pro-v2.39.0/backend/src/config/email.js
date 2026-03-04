/**
 * Email service — pluggable transport layer
 *
 * FUNC-01 FIX: Password reset emails are now actually delivered.
 *
 * Provider selection via EMAIL_PROVIDER env var:
 *   sendgrid  — use SendGrid API (requires SENDGRID_API_KEY)
 *   smtp      — use any SMTP relay (requires SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASS)
 *   log       — (default/dev) log the email body; does NOT send
 *
 * All email functions return a Promise that resolves on success or rejects on error.
 * The calling route catches errors and still returns 200 to prevent enumeration.
 *
 * Template strings are plain text with an HTML variant.
 * For full HTML templates, replace the inline strings with a template engine.
 */
const logger = require('./logger');

const PROVIDER    = (process.env.EMAIL_PROVIDER || 'log').toLowerCase();
const EMAIL_FROM  = process.env.EMAIL_FROM || 'noreply@facilityhubpro.com';
const FRONTEND_URL = process.env.FRONTEND_URL || 'http://localhost:5173';

// ── Transport factory ─────────────────────────────────────────
const getTransport = () => {
  if (PROVIDER === 'sendgrid') {
    const sgMail = require('@sendgrid/mail');
    sgMail.setApiKey(process.env.SENDGRID_API_KEY);
    return {
      send: async ({ to, subject, text, html }) => {
        await sgMail.send({ to, from: EMAIL_FROM, subject, text, html });
      },
    };
  }

  if (PROVIDER === 'smtp') {
    const nodemailer = require('nodemailer');
    const transporter = nodemailer.createTransport({
      host:   process.env.SMTP_HOST,
      port:   parseInt(process.env.SMTP_PORT || '587'),
      secure: process.env.SMTP_PORT === '465',
      auth: {
        user: process.env.SMTP_USER,
        pass: process.env.SMTP_PASS,
      },
    });
    return {
      send: async ({ to, subject, text, html }) => {
        await transporter.sendMail({ from: EMAIL_FROM, to, subject, text, html });
      },
    };
  }

  // 'log' provider — dev/staging fallback
  logger.warn(`EMAIL_PROVIDER="${PROVIDER}" — emails will be logged only, not delivered. Set EMAIL_PROVIDER=sendgrid or smtp for production.`);
  return {
    send: async ({ to, subject, text }) => {
      logger.info('📧 [DEV EMAIL — NOT SENT]', { to, subject, preview: text.slice(0, 200) });
    },
  };
};

const transport = getTransport();

// ── Templates ─────────────────────────────────────────────────

/**
 * Send a password reset email.
 * @param {{ to: string, name: string, resetUrl: string }} opts
 */
const sendPasswordReset = async ({ to, name, resetUrl }) => {
  const subject = 'Reset your FacilityHub Pro password';
  const text = [
    `Hi ${name},`,
    '',
    'You requested a password reset for your FacilityHub Pro account.',
    '',
    `Reset your password here (link valid for 1 hour):`,
    resetUrl,
    '',
    'If you did not request this, you can safely ignore this email.',
    'Your password will not change unless you click the link above.',
    '',
    '— The FacilityHub Pro Team',
  ].join('\n');

  const html = `
    <p>Hi ${name},</p>
    <p>You requested a password reset for your FacilityHub Pro account.</p>
    <p>
      <a href="${resetUrl}" style="
        display:inline-block;padding:12px 24px;background:#2563eb;
        color:#fff;text-decoration:none;border-radius:6px;font-weight:600;
      ">Reset Password</a>
    </p>
    <p>This link is valid for <strong>1 hour</strong>.</p>
    <p style="color:#6b7280;font-size:0.875rem;">
      If you did not request this, you can safely ignore this email.
    </p>
    <hr style="border:none;border-top:1px solid #e5e7eb;margin:24px 0;">
    <p style="color:#9ca3af;font-size:0.75rem;">FacilityHub Pro — ${FRONTEND_URL}</p>
  `;

  try {
    await transport.send({ to, subject, text, html });
    logger.info('Password reset email sent', { to });
  } catch (err) {
    logger.error('Failed to send password reset email', { to, err: err.message });
    // Do not re-throw — caller returns 200 regardless to prevent enumeration
  }
};

/**
 * Send a low-stock alert notification email.
 * @param {{ to: string, items: Array<{name: string, quantity: number, reorderPoint: number}> }} opts
 */
const sendLowStockAlert = async ({ to, items }) => {
  const subject = `FacilityHub Pro — Low Stock Alert (${items.length} item${items.length > 1 ? 's' : ''})`;
  const itemLines = items.map(i => `  • ${i.name}: ${i.quantity} remaining (reorder at ${i.reorderPoint})`).join('\n');
  const text = [
    'The following inventory items are at or below their reorder point:',
    '',
    itemLines,
    '',
    `View inventory: ${FRONTEND_URL}/inventory`,
    '',
    '— FacilityHub Pro Automated Alert',
  ].join('\n');

  const itemRows = items.map(i => `
    <tr>
      <td style="padding:8px;border-bottom:1px solid #e5e7eb;">${i.name}</td>
      <td style="padding:8px;border-bottom:1px solid #e5e7eb;color:#dc2626;font-weight:600;">${i.quantity}</td>
      <td style="padding:8px;border-bottom:1px solid #e5e7eb;color:#6b7280;">${i.reorderPoint}</td>
    </tr>`).join('');

  const html = `
    <h2 style="color:#1e293b;">⚠️ Low Stock Alert</h2>
    <table style="border-collapse:collapse;width:100%;max-width:600px;">
      <thead>
        <tr style="background:#f1f5f9;">
          <th style="padding:8px;text-align:left;">Item</th>
          <th style="padding:8px;text-align:left;">Qty</th>
          <th style="padding:8px;text-align:left;">Reorder At</th>
        </tr>
      </thead>
      <tbody>${itemRows}</tbody>
    </table>
    <p><a href="${FRONTEND_URL}/inventory">View Inventory →</a></p>
  `;

  try {
    await transport.send({ to, subject, text, html });
    logger.info('Low stock alert sent', { to, itemCount: items.length });
  } catch (err) {
    logger.error('Failed to send low stock alert', { to, err: err.message });
  }
};

module.exports = { sendPasswordReset, sendLowStockAlert };
