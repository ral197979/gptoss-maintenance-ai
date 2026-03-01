"""
Email Service
Sends transactional emails via SMTP with template rendering.
"""

import os
import smtplib
import logging
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from jinja2 import Environment, FileSystemLoader

logger = logging.getLogger(__name__)


class EmailService:
    TEMPLATE_DIR = os.path.join(os.path.dirname(__file__), 'templates')

    @classmethod
    def _get_smtp_config(cls):
        """Return SMTP configuration from environment."""
        server = os.getenv('SMTP_SERVER')
        port = os.getenv('SMTP_PORT')
        username = os.getenv('SMTP_USERNAME')
        password = os.getenv('SMTP_PASSWORD')

        if not all([server, port, username, password]):
            missing = [k for k, v in {
                'SMTP_SERVER': server,
                'SMTP_PORT': port,
                'SMTP_USERNAME': username,
                'SMTP_PASSWORD': password,
            }.items() if not v]
            raise EnvironmentError(f"Missing email configuration: {', '.join(missing)}")

        return {
            'server': server,
            'port': int(port),
            'username': username,
            'password': password,
            'from_name': os.getenv('SMTP_FROM_NAME', 'CoachConnect'),
            'from_email': os.getenv('SMTP_FROM_EMAIL', username),
        }

    @classmethod
    def _send_smtp(cls, to, subject, html_content):
        """Send an email via SMTP."""
        config = cls._get_smtp_config()

        msg = MIMEMultipart('alternative')
        msg['Subject'] = subject
        msg['From'] = f"{config['from_name']} <{config['from_email']}>"
        msg['To'] = to
        msg.attach(MIMEText(html_content, 'html'))

        with smtplib.SMTP(config['server'], config['port']) as server:
            server.ehlo()
            if config['port'] == 587:
                server.starttls()
                server.ehlo()
            server.login(config['username'], config['password'])
            server.sendmail(config['from_email'], [to], msg.as_string())

        logger.info(f"Email sent to {to}: {subject}")

    @classmethod
    def send_email(cls, to, subject, template, language='en', **kwargs):
        """Send a templated email."""
        try:
            env = Environment(loader=FileSystemLoader(cls.TEMPLATE_DIR))
            template_file = f'{template}_{language}.html'
            template_obj = env.get_template(template_file)
            html_content = template_obj.render(**kwargs)

            cls._send_smtp(to, subject, html_content)
            return True

        except EnvironmentError:
            raise
        except Exception as e:
            logger.error(f"Failed to send email to {to}: {e}")
            raise

    @classmethod
    def send_welcome_email(cls, user, language='en'):
        """Send welcome email."""
        return cls.send_email(
            to=user.email,
            subject="Welcome to CoachConnect",
            template='welcome',
            language=language,
            user_name=user.first_name,
        )

    @classmethod
    def send_booking_confirmation(cls, booking, language='en'):
        """Send booking confirmation."""
        return cls.send_email(
            to=booking.user.email,
            subject="Booking Confirmed",
            template='booking_confirmation',
            language=language,
            booking=booking,
        )

    @classmethod
    def send_verification_email(cls, user, token, language='en'):
        """Send email verification link."""
        verification_url = f"{os.getenv('FRONTEND_URL', 'http://localhost:3000')}/verify-email/{token}"
        return cls.send_email(
            to=user.email,
            subject="Verify Your Email",
            template='email_verification',
            language=language,
            user_name=user.first_name,
            verification_url=verification_url,
        )

    @classmethod
    def send_password_reset(cls, user, token, language='en'):
        """Send password reset email."""
        reset_url = f"{os.getenv('FRONTEND_URL', 'http://localhost:3000')}/reset-password/{token}"
        return cls.send_email(
            to=user.email,
            subject="Reset Your Password",
            template='password_reset',
            language=language,
            user_name=user.first_name,
            reset_url=reset_url,
        )

    @classmethod
    def send_admin_notification(cls, subject, message, admin_email=None):
        """Send notification to admin."""
        if not admin_email:
            admin_email = os.getenv('ADMIN_EMAIL', os.getenv('SMTP_USERNAME'))

        try:
            html = f"<html><body><p>{message}</p></body></html>"
            cls._send_smtp(admin_email, f"[Admin] {subject}", html)
            return True
        except Exception as e:
            logger.error(f"Failed to send admin notification: {e}")
            return False
