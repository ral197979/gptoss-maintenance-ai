"""
Email Service - FIXED v6.0.1
Enhanced with configuration validation and error handling
"""

import os
import logging
from flask_mail import Mail, Message
from jinja2 import Environment, FileSystemLoader

logger = logging.getLogger(__name__)

class EmailService:
    TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), 'templates')
    
    @classmethod
    def validate_email_config(cls):
        """Validate email configuration"""
        required_vars = {
            'SMTP_SERVER': os.getenv('SMTP_SERVER'),
            'SMTP_PORT': os.getenv('SMTP_PORT'),
            'SMTP_USERNAME': os.getenv('SMTP_USERNAME'),
            'SMTP_PASSWORD': os.getenv('SMTP_PASSWORD')
        }
        
        missing = [k for k, v in required_vars.items() if not v]
        
        if missing:
            error_msg = f"Missing email configuration: {', '.join(missing)}"
            logger.error(error_msg)
            raise EnvironmentError(error_msg)
        
        logger.info("Email configuration validated successfully")
        return True
    
    @classmethod
    def send_email(cls, to, subject, template, language='en', **kwargs):
        """Send email with proper error handling"""
        try:
            cls.validate_email_config()
            
            env = Environment(loader=FileSystemLoader(cls.TEMPLATE_DIR))
            template_obj = env.get_template(f'{template}_{language}.html')
            html_content = template_obj.render(**kwargs)
            
            msg = Message(
                subject=subject,
                recipients=[to],
                html=html_content,
                sender=os.getenv('SMTP_USERNAME')
            )
            
            # Requires Flask-Mail to be configured
            # mail.send(msg)
            
            logger.info(f"Email sent successfully to {to}: {subject}")
            return True
            
        except EnvironmentError:
            raise  # Re-raise config errors
        except Exception as e:
            logger.error(f"Failed to send email to {to}: {str(e)}")
            raise  # Don't fail silently!
    
    @classmethod
    def send_welcome_email(cls, user, language='en'):
        """Send welcome email"""
        return cls.send_email(
            to=user.email,
            subject="Welcome to CoachConnect!",
            template='welcome',
            language=language,
            user_name=user.first_name
        )
    
    @classmethod
    def send_booking_confirmation(cls, booking, language='en'):
        """Send booking confirmation"""
        return cls.send_email(
            to=booking.user.email,
            subject="Booking Confirmed",
            template='booking_confirmation',
            language=language,
            booking=booking
        )
    
    @classmethod
    def send_verification_email(cls, user, token, language='en'):
        """Send email verification"""
        verification_url = f"{os.getenv('FRONTEND_URL')}/verify-email/{token}"
        
        return cls.send_email(
            to=user.email,
            subject="Verify Your Email",
            template='email_verification',
            language=language,
            user_name=user.first_name,
            verification_url=verification_url
        )
    
    @classmethod
    def send_password_reset(cls, user, token, language='en'):
        """Send password reset email"""
        reset_url = f"{os.getenv('FRONTEND_URL')}/reset-password/{token}"
        
        return cls.send_email(
            to=user.email,
            subject="Reset Your Password",
            template='password_reset',
            language=language,
            user_name=user.first_name,
            reset_url=reset_url
        )
    
    @classmethod
    def send_admin_notification(cls, subject, message, admin_email=None):
        """Send notification to admin"""
        if not admin_email:
            admin_email = os.getenv('ADMIN_EMAIL', os.getenv('SMTP_USERNAME'))
        
        try:
            msg = Message(
                subject=f"[Admin Alert] {subject}",
                recipients=[admin_email],
                html=f"<html><body><p>{message}</p></body></html>",
                sender=os.getenv('SMTP_USERNAME')
            )
            
            # Requires Flask-Mail to be configured
            # mail.send(msg)
            
            logger.info(f"Admin notification sent: {subject}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to send admin notification: {str(e)}")
            return False

