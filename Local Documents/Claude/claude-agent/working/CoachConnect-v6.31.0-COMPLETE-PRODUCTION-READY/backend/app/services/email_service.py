"""
Email Service
Version: 2.0.0

Complete email functionality including SMTP, verification, password reset,
and notification emails.
"""

import os
import secrets
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime, timedelta
from typing import Optional, Dict, List
import logging

logger = logging.getLogger(__name__)


class EmailService:
    """Centralized email service for all email operations"""
    
    def __init__(self):
        self.smtp_server = os.getenv('SMTP_SERVER', 'smtp.gmail.com')
        self.smtp_port = int(os.getenv('SMTP_PORT', '587'))
        self.smtp_username = os.getenv('SMTP_USERNAME', '')
        self.smtp_password = os.getenv('SMTP_PASSWORD', '')
        self.from_email = os.getenv('FROM_EMAIL', 'noreply@marketplace.com')
        self.from_name = os.getenv('FROM_NAME', 'Marketplace')
        self.frontend_url = os.getenv('FRONTEND_URL', 'http://localhost:3000')
        
        # Email enabled flag
        self.enabled = bool(self.smtp_username and self.smtp_password)
        
        if not self.enabled:
            logger.warning("Email service not configured. Set SMTP credentials in .env")
    
    def send_email(
        self, 
        to_email: str, 
        subject: str, 
        html_body: str, 
        text_body: Optional[str] = None
    ) -> bool:
        """
        Send an email
        
        Args:
            to_email: Recipient email address
            subject: Email subject
            html_body: HTML email body
            text_body: Plain text fallback
            
        Returns:
            bool: True if sent successfully
        """
        if not self.enabled:
            logger.info(f"Email service disabled. Would send to {to_email}: {subject}")
            return False
        
        try:
            # Create message
            message = MIMEMultipart('alternative')
            message['Subject'] = subject
            message['From'] = f"{self.from_name} <{self.from_email}>"
            message['To'] = to_email
            
            # Add text and HTML parts
            if text_body:
                part1 = MIMEText(text_body, 'plain')
                message.attach(part1)
            
            part2 = MIMEText(html_body, 'html')
            message.attach(part2)
            
            # Send email
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.smtp_username, self.smtp_password)
                server.send_message(message)
            
            logger.info(f"Email sent successfully to {to_email}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to send email to {to_email}: {str(e)}")
            return False
    
    def send_verification_email(self, user_email: str, verification_token: str) -> bool:
        """Send email verification link"""
        verification_url = f"{self.frontend_url}/verify-email?token={verification_token}"
        
        subject = "Verify Your Email Address"
        
        html_body = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .button {{ 
                    display: inline-block; 
                    padding: 12px 24px; 
                    background-color: #2563eb; 
                    color: white; 
                    text-decoration: none; 
                    border-radius: 5px; 
                    margin: 20px 0;
                }}
                .footer {{ margin-top: 30px; font-size: 12px; color: #666; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h2>Welcome to {self.from_name}!</h2>
                <p>Thank you for registering. Please verify your email address to activate your account.</p>
                <p>Click the button below to verify your email:</p>
                <a href="{verification_url}" class="button">Verify Email Address</a>
                <p>Or copy and paste this link into your browser:</p>
                <p>{verification_url}</p>
                <p>This verification link will expire in 24 hours.</p>
                <div class="footer">
                    <p>If you didn't create an account, please ignore this email.</p>
                    <p>&copy; {datetime.now().year} {self.from_name}. All rights reserved.</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        text_body = f"""
        Welcome to {self.from_name}!
        
        Thank you for registering. Please verify your email address to activate your account.
        
        Click this link to verify your email:
        {verification_url}
        
        This verification link will expire in 24 hours.
        
        If you didn't create an account, please ignore this email.
        """
        
        return self.send_email(user_email, subject, html_body, text_body)
    
    def send_password_reset_email(self, user_email: str, reset_token: str) -> bool:
        """Send password reset link"""
        reset_url = f"{self.frontend_url}/reset-password?token={reset_token}"
        
        subject = "Reset Your Password"
        
        html_body = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .button {{ 
                    display: inline-block; 
                    padding: 12px 24px; 
                    background-color: #dc2626; 
                    color: white; 
                    text-decoration: none; 
                    border-radius: 5px; 
                    margin: 20px 0;
                }}
                .warning {{ background-color: #fef3c7; padding: 15px; border-radius: 5px; margin: 20px 0; }}
                .footer {{ margin-top: 30px; font-size: 12px; color: #666; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h2>Password Reset Request</h2>
                <p>We received a request to reset your password. Click the button below to create a new password:</p>
                <a href="{reset_url}" class="button">Reset Password</a>
                <p>Or copy and paste this link into your browser:</p>
                <p>{reset_url}</p>
                <div class="warning">
                    <p><strong>⚠️ Security Notice:</strong></p>
                    <p>This password reset link will expire in 1 hour.</p>
                    <p>If you didn't request a password reset, please ignore this email and your password will remain unchanged.</p>
                </div>
                <div class="footer">
                    <p>&copy; {datetime.now().year} {self.from_name}. All rights reserved.</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        text_body = f"""
        Password Reset Request
        
        We received a request to reset your password. Click this link to create a new password:
        {reset_url}
        
        This password reset link will expire in 1 hour.
        
        If you didn't request a password reset, please ignore this email and your password will remain unchanged.
        """
        
        return self.send_email(user_email, subject, html_body, text_body)
    
    def send_welcome_email(self, user_email: str, user_name: str) -> bool:
        """Send welcome email after verification"""
        subject = f"Welcome to {self.from_name}!"
        
        html_body = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .button {{ 
                    display: inline-block; 
                    padding: 12px 24px; 
                    background-color: #2563eb; 
                    color: white; 
                    text-decoration: none; 
                    border-radius: 5px; 
                    margin: 20px 0;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <h2>Welcome, {user_name}!</h2>
                <p>Your email has been verified and your account is now active.</p>
                <p>You can now access all features of our marketplace:</p>
                <ul>
                    <li>Browse listings</li>
                    <li>Create bookings</li>
                    <li>Message providers</li>
                    <li>Leave reviews</li>
                </ul>
                <a href="{self.frontend_url}/dashboard" class="button">Go to Dashboard</a>
                <p>Thank you for joining us!</p>
            </div>
        </body>
        </html>
        """
        
        return self.send_email(user_email, subject, html_body)
    
    def send_booking_confirmation(
        self, 
        user_email: str, 
        booking_details: Dict
    ) -> bool:
        """Send booking confirmation email"""
        subject = "Booking Confirmation"
        
        html_body = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .details {{ background-color: #f3f4f6; padding: 15px; border-radius: 5px; margin: 20px 0; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h2>Booking Confirmed!</h2>
                <p>Your booking has been confirmed. Here are the details:</p>
                <div class="details">
                    <p><strong>Booking ID:</strong> {booking_details.get('id')}</p>
                    <p><strong>Service:</strong> {booking_details.get('service_name')}</p>
                    <p><strong>Date:</strong> {booking_details.get('date')}</p>
                    <p><strong>Total:</strong> ${booking_details.get('total', 0):.2f}</p>
                </div>
                <p>You will receive updates about your booking via email.</p>
            </div>
        </body>
        </html>
        """
        
        return self.send_email(user_email, subject, html_body)
    
    def send_2fa_code(self, user_email: str, code: str) -> bool:
        """Send 2FA verification code"""
        subject = "Your Verification Code"
        
        html_body = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .code {{ 
                    font-size: 32px; 
                    font-weight: bold; 
                    color: #2563eb; 
                    text-align: center; 
                    padding: 20px; 
                    background-color: #f3f4f6; 
                    border-radius: 5px; 
                    letter-spacing: 5px;
                    margin: 20px 0;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <h2>Your Verification Code</h2>
                <p>Enter this code to complete your login:</p>
                <div class="code">{code}</div>
                <p>This code will expire in 10 minutes.</p>
                <p>If you didn't request this code, please ignore this email.</p>
            </div>
        </body>
        </html>
        """
        
        text_body = f"""
        Your Verification Code
        
        Enter this code to complete your login: {code}
        
        This code will expire in 10 minutes.
        
        If you didn't request this code, please ignore this email.
        """
        
        return self.send_email(user_email, subject, html_body, text_body)


# Singleton instance
email_service = EmailService()


def send_email(to_email, subject, html_body, text_body=None):
    """Module-level convenience function"""
    return email_service.send_email(to_email, subject, html_body, text_body)
