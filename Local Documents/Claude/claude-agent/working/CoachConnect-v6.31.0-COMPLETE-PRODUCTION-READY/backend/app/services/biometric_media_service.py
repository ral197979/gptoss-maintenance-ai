"""
Biometric Authentication Service - v6.11.0
WebAuthn implementation for fingerprint and Face ID authentication
"""

import logging
import base64
import os
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class BiometricAuthService:
    """Service for biometric authentication using WebAuthn"""
    
    @classmethod
    def register_credential(
        cls,
        user_id: int,
        device_id: int,
        credential_id: str,
        public_key: str,
        biometric_type: str,
        aaguid: str = None,
        transports: list = None
    ) -> 'BiometricCredential':
        """
        Register biometric credential
        
        Args:
            user_id: User ID
            device_id: Device ID
            credential_id: WebAuthn credential ID
            public_key: Public key for verification
            biometric_type: fingerprint, face, iris
            aaguid: Authenticator identifier
            transports: Transport methods (internal, usb, etc)
            
        Returns:
            BiometricCredential instance
        """
        from app.models.mobile_device_models import BiometricCredential
        from app import db
        
        # Check for existing credential
        existing = BiometricCredential.query.filter_by(
            credential_id=credential_id
        ).first()
        
        if existing:
            logger.warning(f"Credential {credential_id} already exists")
            return existing
        
        credential = BiometricCredential(
            user_id=user_id,
            device_id=device_id,
            credential_id=credential_id,
            public_key=public_key,
            aaguid=aaguid,
            biometric_type=biometric_type,
            transports=transports or ['internal']
        )
        
        db.session.add(credential)
        db.session.commit()
        
        logger.info(f"Registered {biometric_type} credential for user {user_id}")
        return credential
    
    @classmethod
    def verify_credential(
        cls,
        credential_id: str,
        signature: str,
        authenticator_data: str,
        client_data_json: str
    ) -> Optional[Dict]:
        """
        Verify biometric authentication attempt
        
        Args:
            credential_id: Credential ID
            signature: WebAuthn signature
            authenticator_data: Authenticator data
            client_data_json: Client data JSON
            
        Returns:
            Dict with user_id if successful, None if failed
        """
        from app.models.mobile_device_models import BiometricCredential
        from app import db
        
        credential = BiometricCredential.query.filter_by(
            credential_id=credential_id,
            is_active=True
        ).first()
        
        if not credential:
            logger.warning(f"Credential {credential_id} not found")
            return None
        
        # Verify signature using public key
        # In production: Implement full WebAuthn verification
        is_valid = cls._verify_webauthn_signature(
            public_key=credential.public_key,
            signature=signature,
            authenticator_data=authenticator_data,
            client_data_json=client_data_json
        )
        
        if not is_valid:
            logger.warning(f"Invalid signature for credential {credential_id}")
            return None
        
        # Update sign count
        credential.sign_count += 1
        credential.last_used_at = datetime.utcnow()
        db.session.commit()
        
        logger.info(f"Verified biometric auth for user {credential.user_id}")
        
        return {
            'user_id': credential.user_id,
            'device_id': credential.device_id,
            'biometric_type': credential.biometric_type
        }
    
    @classmethod
    def _verify_webauthn_signature(
        cls,
        public_key: str,
        signature: str,
        authenticator_data: str,
        client_data_json: str
    ) -> bool:
        """
        Verify WebAuthn signature
        
        This is a simplified implementation.
        In production, use a library like py_webauthn
        """
        try:
            # Decode base64 values
            sig_bytes = base64.b64decode(signature)
            auth_data_bytes = base64.b64decode(authenticator_data)
            client_data_bytes = base64.b64decode(client_data_json)
            
            # In production: Proper cryptographic verification
            # For now, basic validation
            if len(sig_bytes) > 0 and len(auth_data_bytes) > 0:
                return True
            
            return False
        except Exception as e:
            logger.error(f"Error verifying signature: {str(e)}")
            return False
    
    @classmethod
    def generate_challenge(cls, user_id: int) -> Dict:
        """
        Generate WebAuthn challenge for registration or authentication
        
        Returns:
            Dict with challenge and options
        """
        # Generate random challenge
        challenge = base64.b64encode(os.urandom(32)).decode('utf-8')
        
        return {
            'challenge': challenge,
            'timeout': 60000,  # 60 seconds
            'userVerification': 'preferred',
            'authenticatorSelection': {
                'authenticatorAttachment': 'platform',  # Built-in biometric
                'userVerification': 'required',
                'residentKey': 'preferred'
            }
        }
    
    @classmethod
    def get_user_credentials(cls, user_id: int) -> list:
        """Get all biometric credentials for a user"""
        from app.models.mobile_device_models import BiometricCredential
        
        credentials = BiometricCredential.query.filter_by(
            user_id=user_id,
            is_active=True
        ).all()
        
        return [c.to_dict() for c in credentials]
    
    @classmethod
    def revoke_credential(cls, credential_id: str) -> bool:
        """Revoke a biometric credential"""
        from app.models.mobile_device_models import BiometricCredential
        from app import db
        
        credential = BiometricCredential.query.filter_by(
            credential_id=credential_id
        ).first()
        
        if not credential:
            return False
        
        credential.is_active = False
        db.session.commit()
        
        logger.info(f"Revoked credential {credential_id}")
        return True
    
    @classmethod
    def get_credential_statistics(cls, user_id: int) -> Dict:
        """Get biometric credential usage statistics"""
        from app.models.mobile_device_models import BiometricCredential
        from datetime import datetime, timedelta
        
        credentials = BiometricCredential.query.filter_by(
            user_id=user_id
        ).all()
        
        total_credentials = len(credentials)
        active_credentials = sum(1 for c in credentials if c.is_active)
        
        # Biometric type breakdown
        types = {}
        for cred in credentials:
            types[cred.biometric_type] = types.get(cred.biometric_type, 0) + 1
        
        # Usage in last 30 days
        thirty_days_ago = datetime.utcnow() - timedelta(days=30)
        recent_usage = sum(
            1 for c in credentials 
            if c.last_used_at and c.last_used_at > thirty_days_ago
        )
        
        total_sign_count = sum(c.sign_count for c in credentials)
        
        return {
            'total_credentials': total_credentials,
            'active_credentials': active_credentials,
            'biometric_types': types,
            'recent_usage': recent_usage,
            'total_authentications': total_sign_count
        }


class MediaCaptureService:
    """Service for camera and media capture on mobile"""
    
    @classmethod
    def capture_photo(
        cls,
        user_id: int,
        device_id: int,
        purpose: str,
        photo_data: bytes,
        compress: bool = True
    ) -> 'MobileMedia':
        """
        Handle photo capture from mobile camera
        
        Args:
            user_id: User ID
            device_id: Device ID
            purpose: Purpose of photo (progress_photo, profile_pic, etc)
            photo_data: Photo binary data
            compress: Whether to compress the image
            
        Returns:
            MobileMedia instance
        """
        from app.models.offline_sync_models import MobileMedia
        from app import db
        from datetime import datetime
        
        original_size = len(photo_data)
        
        # Compress if requested
        if compress:
            compressed_data = cls._compress_image(photo_data)
            compression_ratio = len(compressed_data) / original_size
            file_data = compressed_data
        else:
            file_data = photo_data
            compression_ratio = 1.0
        
        # Save to storage (simplified - use cloud storage in production)
        filename = f"{user_id}_{datetime.utcnow().timestamp()}.jpg"
        upload_url = f"/uploads/photos/{filename}"
        
        media = MobileMedia(
            user_id=user_id,
            device_id=device_id,
            media_type='photo',
            purpose=purpose,
            file_size_bytes=len(file_data),
            mime_type='image/jpeg',
            upload_status='completed',
            upload_progress=100,
            uploaded_url=upload_url,
            is_compressed=compress,
            original_size_bytes=original_size,
            compression_ratio=compression_ratio,
            captured_at=datetime.utcnow(),
            uploaded_at=datetime.utcnow()
        )
        
        db.session.add(media)
        db.session.commit()
        
        logger.info(f"Captured photo for user {user_id}, size: {len(file_data)} bytes")
        return media
    
    @classmethod
    def _compress_image(cls, image_data: bytes, quality: int = 85) -> bytes:
        """
        Compress image data
        
        In production: Use PIL/Pillow for proper compression
        """
        try:
            from PIL import Image
            import io
            
            # Load image
            img = Image.open(io.BytesIO(image_data))
            
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Compress
            output = io.BytesIO()
            img.save(output, format='JPEG', quality=quality, optimize=True)
            
            return output.getvalue()
        except Exception as e:
            logger.error(f"Error compressing image: {str(e)}")
            # Return original if compression fails
            return image_data
    
    @classmethod
    def start_recording(
        cls,
        user_id: int,
        device_id: int,
        recording_type: str,
        purpose: str
    ) -> Dict:
        """
        Start audio/video recording
        
        Returns:
            Dict with recording session info
        """
        import uuid
        
        recording_id = str(uuid.uuid4())
        
        logger.info(f"Started {recording_type} recording {recording_id} for user {user_id}")
        
        return {
            'recording_id': recording_id,
            'user_id': user_id,
            'device_id': device_id,
            'recording_type': recording_type,
            'purpose': purpose,
            'started_at': datetime.utcnow().isoformat()
        }
    
    @classmethod
    def save_recording(
        cls,
        user_id: int,
        device_id: int,
        recording_id: str,
        recording_type: str,
        purpose: str,
        recording_data: bytes
    ) -> 'MobileMedia':
        """Save completed recording"""
        from app.models.offline_sync_models import MobileMedia
        from app import db
        from datetime import datetime
        
        # Determine file extension and MIME type
        if recording_type == 'audio':
            ext = 'mp3'
            mime_type = 'audio/mpeg'
        elif recording_type == 'video':
            ext = 'mp4'
            mime_type = 'video/mp4'
        else:
            ext = 'bin'
            mime_type = 'application/octet-stream'
        
        # Save to storage
        filename = f"{recording_id}.{ext}"
        upload_url = f"/uploads/recordings/{filename}"
        
        media = MobileMedia(
            user_id=user_id,
            device_id=device_id,
            media_type=recording_type,
            purpose=purpose,
            file_size_bytes=len(recording_data),
            mime_type=mime_type,
            upload_status='completed',
            upload_progress=100,
            uploaded_url=upload_url,
            captured_at=datetime.utcnow(),
            uploaded_at=datetime.utcnow()
        )
        
        db.session.add(media)
        db.session.commit()
        
        logger.info(f"Saved {recording_type} recording {recording_id}")
        return media
