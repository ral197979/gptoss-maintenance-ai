"""
Two-Factor Authentication Service
Version: 2.0.0

Provides TOTP-based 2FA and email/SMS verification codes.
"""

import os
import secrets
import pyotp
import qrcode
import io
import base64
from datetime import datetime, timedelta
from typing import Optional, Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class TwoFactorService:
    """Two-factor authentication service"""
    
    def __init__(self):
        self.app_name = os.getenv('APP_NAME', 'Marketplace')
        self.code_expiry_minutes = 10
        # In-memory code storage (should use Redis in production)
        self._verification_codes = {}
    
    def generate_totp_secret(self) -> str:
        """Generate a new TOTP secret for a user"""
        return pyotp.random_base32()
    
    def get_totp_uri(self, user_email: str, secret: str) -> str:
        """Get TOTP provisioning URI for QR code"""
        return pyotp.totp.TOTP(secret).provisioning_uri(
            name=user_email,
            issuer_name=self.app_name
        )
    
    def generate_qr_code(self, totp_uri: str) -> str:
        """
        Generate QR code as base64 image
        
        Returns:
            Base64 encoded PNG image
        """
        try:
            qr = qrcode.QRCode(version=1, box_size=10, border=5)
            qr.add_data(totp_uri)
            qr.make(fit=True)
            
            img = qr.make_image(fill_color="black", back_color="white")
            
            # Convert to base64
            buffer = io.BytesIO()
            img.save(buffer, format='PNG')
            img_str = base64.b64encode(buffer.getvalue()).decode()
            
            return f"data:image/png;base64,{img_str}"
            
        except Exception as e:
            logger.error(f"Failed to generate QR code: {e}")
            return ""
    
    def verify_totp_code(self, secret: str, code: str) -> bool:
        """
        Verify TOTP code
        
        Args:
            secret: User's TOTP secret
            code: 6-digit code from authenticator app
            
        Returns:
            bool: True if code is valid
        """
        try:
            totp = pyotp.TOTP(secret)
            # Allow 1 time step before and after (30 second window each)
            return totp.verify(code, valid_window=1)
        except Exception as e:
            logger.error(f"TOTP verification failed: {e}")
            return False
    
    def generate_verification_code(self, user_id: int, method: str = 'email') -> str:
        """
        Generate 6-digit verification code
        
        Args:
            user_id: User ID
            method: 'email' or 'sms'
            
        Returns:
            str: 6-digit code
        """
        # Generate random 6-digit code
        code = ''.join([str(secrets.randbelow(10)) for _ in range(6)])
        
        # Store with expiry
        key = f"{user_id}:{method}"
        self._verification_codes[key] = {
            'code': code,
            'expires_at': datetime.utcnow() + timedelta(minutes=self.code_expiry_minutes),
            'attempts': 0
        }
        
        logger.info(f"Generated verification code for user {user_id} via {method}")
        return code
    
    def verify_code(
        self, 
        user_id: int, 
        code: str, 
        method: str = 'email',
        max_attempts: int = 3
    ) -> Tuple[bool, Optional[str]]:
        """
        Verify email/SMS code
        
        Args:
            user_id: User ID
            code: 6-digit code
            method: 'email' or 'sms'
            max_attempts: Maximum verification attempts
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        key = f"{user_id}:{method}"
        
        if key not in self._verification_codes:
            return False, "No verification code found. Please request a new code."
        
        stored = self._verification_codes[key]
        
        # Check expiry
        if datetime.utcnow() > stored['expires_at']:
            del self._verification_codes[key]
            return False, "Verification code has expired. Please request a new code."
        
        # Check attempts
        if stored['attempts'] >= max_attempts:
            del self._verification_codes[key]
            return False, "Too many failed attempts. Please request a new code."
        
        # Verify code
        if stored['code'] == code:
            del self._verification_codes[key]
            logger.info(f"Verification successful for user {user_id}")
            return True, None
        else:
            stored['attempts'] += 1
            remaining = max_attempts - stored['attempts']
            return False, f"Invalid code. {remaining} attempts remaining."
    
    def invalidate_code(self, user_id: int, method: str = 'email'):
        """Invalidate verification code"""
        key = f"{user_id}:{method}"
        if key in self._verification_codes:
            del self._verification_codes[key]
    
    def enable_2fa_for_user(self, user_id: int) -> Dict:
        """
        Enable 2FA for user
        
        Returns:
            Dict with secret and QR code
        """
        secret = self.generate_totp_secret()
        
        # In production, you would:
        # 1. Store secret in database (encrypted)
        # 2. Mark user as 2FA enabled after verification
        
        return {
            'secret': secret,
            'qr_code': None,  # Will be generated with user email
            'backup_codes': self.generate_backup_codes()
        }
    
    def generate_backup_codes(self, count: int = 10) -> list:
        """
        Generate backup codes for 2FA recovery
        
        Args:
            count: Number of backup codes to generate
            
        Returns:
            List of 8-character backup codes
        """
        codes = []
        for _ in range(count):
            code = secrets.token_hex(4).upper()  # 8 characters
            # Format as XXXX-XXXX
            formatted = f"{code[:4]}-{code[4:]}"
            codes.append(formatted)
        
        return codes
    
    def validate_backup_code(self, user_id: int, code: str) -> bool:
        """
        Validate backup code
        
        In production:
        - Check against stored backup codes in database
        - Mark code as used (one-time use only)
        - Log usage for security
        """
        # Placeholder - implement database check
        logger.info(f"Backup code validation attempted for user {user_id}")
        return False


# Singleton instance
two_factor_service = TwoFactorService()
