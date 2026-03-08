import nodemailer from 'nodemailer';
import logger from '../utils/logger';

/** Escape HTML entities to prevent XSS in email templates */
const escHtml = (s: string): string =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

interface EmailOptions {
  to: string;
  subject: string;
  text: string;
  html: string;
}

const SENDGRID_API_KEY = process.env.SENDGRID_API_KEY;
const FROM_EMAIL = process.env.FROM_EMAIL || 'noreply@farmconnect.app';
const FROM_NAME = process.env.FROM_NAME || 'FarmConnect';

// Create transporter
const createTransporter = () => {
  if (SENDGRID_API_KEY) {
    // Use SendGrid
    return nodemailer.createTransporter({
      host: 'smtp.sendgrid.net',
      port: 587,
      auth: {
        user: 'apikey',
        pass: SENDGRID_API_KEY
      }
    });
  } else if (process.env.SMTP_HOST && process.env.SMTP_USER && process.env.SMTP_PASS) {
    // Use custom SMTP for development/testing — credentials must come from env vars
    return nodemailer.createTransporter({
      host: process.env.SMTP_HOST,
      port: parseInt(process.env.SMTP_PORT || '587', 10),
      auth: {
        user: process.env.SMTP_USER,
        pass: process.env.SMTP_PASS
      }
    });
  } else {
    logger.warn('No email transport configured — emails will not be sent');
    return null;
  }
};

export const sendEmail = async (options: EmailOptions): Promise<boolean> => {
  try {
    const transporter = createTransporter();

    if (!transporter) {
      logger.warn('Email not sent — no transport configured');
      return false;
    }

    const info = await transporter.sendMail({
      from: `"${FROM_NAME}" <${FROM_EMAIL}>`,
      to: options.to,
      subject: options.subject,
      text: options.text,
      html: options.html
    });

    logger.info('Email sent:', info.messageId);
    return true;
  } catch (error) {
    logger.error('Email sending failed:', error);
    return false;
  }
};

export const sendWelcomeEmail = async (email: string, name: string) => {
  return sendEmail({
    to: email,
    subject: 'Welcome to FarmConnect!',
    text: `Hello ${name},\n\nWelcome to FarmConnect! Your account has been created successfully.\n\nBest regards,\nFarmConnect Team`,
    html: `
      <div style="font-family: Arial, sans-serif; max-width: 600px; margin: 0 auto;">
        <h2 style="color: #059669;">Welcome to FarmConnect!</h2>
        <p>Hello ${escHtml(name)},</p>
        <p>Welcome to FarmConnect! Your account has been created successfully.</p>
        <p>You can now:</p>
        <ul>
          <li>Browse fresh produce from local farmers</li>
          <li>Track harvest forecasts with AI</li>
          <li>Join collective bargaining groups</li>
          <li>Connect directly with buyers</li>
        </ul>
        <p>Best regards,<br>The FarmConnect Team</p>
      </div>
    `
  });
};

export const sendOrderConfirmation = async (email: string, name: string, orderNumber: string, total: number) => {
  return sendEmail({
    to: email,
    subject: `Order Confirmation - #${orderNumber}`,
    text: `Hello ${name},\n\nYour order #${orderNumber} has been confirmed!\n\nTotal: $${total.toFixed(2)}\n\nThank you for your purchase!\n\nBest regards,\nFarmConnect Team`,
    html: `
      <div style="font-family: Arial, sans-serif; max-width: 600px; margin: 0 auto;">
        <h2 style="color: #059669;">Order Confirmed!</h2>
        <p>Hello ${escHtml(name)},</p>
        <p>Your order <strong>#${escHtml(orderNumber)}</strong> has been confirmed!</p>
        <p style="font-size: 24px; color: #059669;"><strong>Total: $${total.toFixed(2)}</strong></p>
        <p>We'll send you another email when your order ships.</p>
        <p>Best regards,<br>The FarmConnect Team</p>
      </div>
    `
  });
};

export const sendHarvestAlert = async (email: string, name: string, alertTitle: string, alertMessage: string) => {
  return sendEmail({
    to: email,
    subject: `Market Alert: ${alertTitle}`,
    text: `Hello ${name},\n\n${alertTitle}\n\n${alertMessage}\n\nBest regards,\nFarmConnect Team`,
    html: `
      <div style="font-family: Arial, sans-serif; max-width: 600px; margin: 0 auto;">
        <h2 style="color: #059669;">Market Alert</h2>
        <p>Hello ${escHtml(name)},</p>
        <h3>${escHtml(alertTitle)}</h3>
        <p>${escHtml(alertMessage)}</p>
        <p>Login to FarmConnect to take action.</p>
        <p>Best regards,<br>The FarmConnect Team</p>
      </div>
    `
  });
};

export const sendPasswordResetEmail = async (email: string, name: string, resetToken: string) => {
  const resetUrl = `${process.env.FRONTEND_URL}/reset-password?token=${resetToken}`;
  
  return sendEmail({
    to: email,
    subject: 'Password Reset Request',
    text: `Hello ${name},\n\nYou requested a password reset. Click the link below to reset your password:\n\n${resetUrl}\n\nThis link expires in 1 hour.\n\nIf you didn't request this, please ignore this email.\n\nBest regards,\nFarmConnect Team`,
    html: `
      <div style="font-family: Arial, sans-serif; max-width: 600px; margin: 0 auto;">
        <h2 style="color: #059669;">Password Reset Request</h2>
        <p>Hello ${escHtml(name)},</p>
        <p>You requested a password reset. Click the button below to reset your password:</p>
        <p style="text-align: center; margin: 30px 0;">
          <a href="${resetUrl}" style="background-color: #059669; color: white; padding: 12px 30px; text-decoration: none; border-radius: 5px; display: inline-block;">Reset Password</a>
        </p>
        <p>This link expires in 1 hour.</p>
        <p>If you didn't request this, please ignore this email.</p>
        <p>Best regards,<br>The FarmConnect Team</p>
      </div>
    `
  });
};
