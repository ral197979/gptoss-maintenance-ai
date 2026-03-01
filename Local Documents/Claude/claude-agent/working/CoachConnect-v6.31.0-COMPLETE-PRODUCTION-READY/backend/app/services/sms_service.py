"""
SMS Service
Version: 2.0.0

SMS notifications via Twilio with fallback to log-only mode.
"""

import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class SMSService:
    """SMS service with Twilio integration"""
    
    def __init__(self):
        self.account_sid = os.getenv('TWILIO_ACCOUNT_SID', '')
        self.auth_token = os.getenv('TWILIO_AUTH_TOKEN', '')
        self.from_number = os.getenv('TWILIO_FROM_NUMBER', '')
        
        self.enabled = bool(self.account_sid and self.auth_token and self.from_number)
        self.client = None
        
        if self.enabled:
            try:
                from twilio.rest import Client
                self.client = Client(self.account_sid, self.auth_token)
                logger.info("SMS service initialized with Twilio")
            except ImportError:
                logger.warning("Twilio not installed. Install with: pip install twilio")
                self.enabled = False
            except Exception as e:
                logger.error(f"Failed to initialize Twilio: {e}")
                self.enabled = False
        else:
            logger.warning("SMS service not configured. Set Twilio credentials in .env")
    
    def send_sms(self, to_number: str, message: str) -> bool:
        """
        Send SMS message
        
        Args:
            to_number: Recipient phone number (E.164 format: +1234567890)
            message: Message text (max 160 characters)
            
        Returns:
            bool: True if sent successfully
        """
        if not self.enabled:
            logger.info(f"SMS service disabled. Would send to {to_number}: {message}")
            return False
        
        try:
            message_obj = self.client.messages.create(
                body=message,
                from_=self.from_number,
                to=to_number
            )
            
            logger.info(f"SMS sent to {to_number}. SID: {message_obj.sid}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to send SMS to {to_number}: {e}")
            return False
    
    def send_verification_code(self, phone_number: str, code: str) -> bool:
        """Send verification code via SMS"""
        message = f"Your verification code is: {code}. Valid for 10 minutes."
        return self.send_sms(phone_number, message)
    
    def send_booking_alert(self, phone_number: str, booking_id: str) -> bool:
        """Send booking confirmation SMS"""
        message = f"Booking confirmed! ID: {booking_id}. Check your email for details."
        return self.send_sms(phone_number, message)
    
    def send_reminder(self, phone_number: str, reminder_text: str) -> bool:
        """Send reminder SMS"""
        return self.send_sms(phone_number, reminder_text)


# Singleton instance
sms_service = SMSService()
