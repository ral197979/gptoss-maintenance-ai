"""
File Storage Service
Version: 2.0.0

Handles file uploads with support for local storage and S3-compatible cloud storage.
Includes image processing, file validation, and CDN integration.
"""

import os
import uuid
import hashlib
import mimetypes
from pathlib import Path
from typing import Optional, Tuple, Dict, List
from datetime import datetime
import logging
from werkzeug.utils import secure_filename
from PIL import Image
import io

logger = logging.getLogger(__name__)


class FileStorageService:
    """File storage with local and S3 support"""
    
    # Allowed file extensions by type
    ALLOWED_IMAGES = {'png', 'jpg', 'jpeg', 'gif', 'webp'}
    ALLOWED_DOCUMENTS = {'pdf', 'doc', 'docx', 'txt', 'xls', 'xlsx'}
    ALLOWED_ALL = ALLOWED_IMAGES | ALLOWED_DOCUMENTS
    
    # File size limits (in bytes)
    MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10MB
    MAX_DOCUMENT_SIZE = 50 * 1024 * 1024  # 50MB
    
    def __init__(self):
        self.storage_type = os.getenv('STORAGE_TYPE', 'local')  # 'local' or 's3'
        self.upload_folder = os.getenv('UPLOAD_FOLDER', '/app/uploads')
        self.cdn_url = os.getenv('CDN_URL', '')
        
        # S3 configuration
        self.s3_bucket = os.getenv('S3_BUCKET', '')
        self.s3_region = os.getenv('S3_REGION', 'us-east-1')
        self.s3_access_key = os.getenv('S3_ACCESS_KEY', '')
        self.s3_secret_key = os.getenv('S3_SECRET_KEY', '')
        
        # Create upload folder if using local storage
        if self.storage_type == 'local':
            Path(self.upload_folder).mkdir(parents=True, exist_ok=True)
            for subdir in ['images', 'documents', 'avatars', 'temp']:
                Path(f"{self.upload_folder}/{subdir}").mkdir(parents=True, exist_ok=True)
        
        # Initialize S3 client if configured
        self.s3_client = None
        if self.storage_type == 's3' and self.s3_bucket:
            try:
                import boto3
                self.s3_client = boto3.client(
                    's3',
                    aws_access_key_id=self.s3_access_key,
                    aws_secret_access_key=self.s3_secret_key,
                    region_name=self.s3_region
                )
                logger.info("S3 storage initialized")
            except ImportError:
                logger.error("boto3 not installed. Install with: pip install boto3")
                self.storage_type = 'local'
            except Exception as e:
                logger.error(f"Failed to initialize S3: {e}")
                self.storage_type = 'local'
    
    def _get_file_extension(self, filename: str) -> str:
        """Get file extension"""
        return filename.rsplit('.', 1)[1].lower() if '.' in filename else ''
    
    def _is_allowed_file(self, filename: str, allowed_extensions: set) -> bool:
        """Check if file extension is allowed"""
        return self._get_file_extension(filename) in allowed_extensions
    
    def _generate_unique_filename(self, original_filename: str) -> str:
        """Generate unique filename with timestamp and UUID"""
        ext = self._get_file_extension(original_filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_id = uuid.uuid4().hex[:8]
        return f"{timestamp}_{unique_id}.{ext}"
    
    def _get_file_hash(self, file_data: bytes) -> str:
        """Calculate SHA256 hash of file"""
        return hashlib.sha256(file_data).hexdigest()
    
    def validate_file(
        self, 
        file_data: bytes, 
        filename: str, 
        file_type: str = 'image'
    ) -> Tuple[bool, Optional[str]]:
        """
        Validate file
        
        Args:
            file_data: File bytes
            filename: Original filename
            file_type: 'image' or 'document'
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check file extension
        allowed = self.ALLOWED_IMAGES if file_type == 'image' else self.ALLOWED_DOCUMENTS
        if not self._is_allowed_file(filename, allowed):
            return False, f"File type not allowed. Allowed: {', '.join(allowed)}"
        
        # Check file size
        max_size = self.MAX_IMAGE_SIZE if file_type == 'image' else self.MAX_DOCUMENT_SIZE
        if len(file_data) > max_size:
            return False, f"File too large. Max size: {max_size / 1024 / 1024:.1f}MB"
        
        # Validate image files
        if file_type == 'image':
            try:
                img = Image.open(io.BytesIO(file_data))
                img.verify()
            except Exception as e:
                return False, f"Invalid image file: {str(e)}"
        
        return True, None
    
    def save_file(
        self, 
        file_data: bytes, 
        filename: str, 
        folder: str = 'images',
        metadata: Optional[Dict] = None
    ) -> Optional[Dict]:
        """
        Save file to storage
        
        Args:
            file_data: File bytes
            filename: Original filename
            folder: Subfolder ('images', 'documents', 'avatars')
            metadata: Optional metadata dict
            
        Returns:
            Dict with file info or None if failed
        """
        try:
            # Generate unique filename
            unique_filename = self._generate_unique_filename(filename)
            file_path = f"{folder}/{unique_filename}"
            
            # Calculate file hash
            file_hash = self._get_file_hash(file_data)
            
            # Save based on storage type
            if self.storage_type == 's3' and self.s3_client:
                # Upload to S3
                extra_args = {
                    'ContentType': mimetypes.guess_type(filename)[0] or 'application/octet-stream'
                }
                if metadata:
                    extra_args['Metadata'] = {k: str(v) for k, v in metadata.items()}
                
                self.s3_client.put_object(
                    Bucket=self.s3_bucket,
                    Key=file_path,
                    Body=file_data,
                    **extra_args
                )
                
                # Generate URL
                if self.cdn_url:
                    url = f"{self.cdn_url}/{file_path}"
                else:
                    url = f"https://{self.s3_bucket}.s3.{self.s3_region}.amazonaws.com/{file_path}"
            else:
                # Save locally
                full_path = f"{self.upload_folder}/{file_path}"
                Path(full_path).parent.mkdir(parents=True, exist_ok=True)
                
                with open(full_path, 'wb') as f:
                    f.write(file_data)
                
                url = f"/uploads/{file_path}"
            
            return {
                'filename': unique_filename,
                'original_filename': filename,
                'path': file_path,
                'url': url,
                'size': len(file_data),
                'hash': file_hash,
                'mimetype': mimetypes.guess_type(filename)[0],
                'uploaded_at': datetime.utcnow().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Failed to save file: {e}")
            return None
    
    def delete_file(self, file_path: str) -> bool:
        """Delete file from storage"""
        try:
            if self.storage_type == 's3' and self.s3_client:
                self.s3_client.delete_object(Bucket=self.s3_bucket, Key=file_path)
            else:
                full_path = f"{self.upload_folder}/{file_path}"
                if os.path.exists(full_path):
                    os.remove(full_path)
            
            logger.info(f"Deleted file: {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete file: {e}")
            return False
    
    def resize_image(
        self, 
        file_data: bytes, 
        max_width: int = 1920, 
        max_height: int = 1080,
        quality: int = 85
    ) -> Optional[bytes]:
        """
        Resize image maintaining aspect ratio
        
        Args:
            file_data: Original image bytes
            max_width: Maximum width
            max_height: Maximum height
            quality: JPEG quality (1-100)
            
        Returns:
            Resized image bytes or None
        """
        try:
            img = Image.open(io.BytesIO(file_data))
            
            # Convert RGBA to RGB if needed
            if img.mode in ('RGBA', 'LA', 'P'):
                background = Image.new('RGB', img.size, (255, 255, 255))
                if img.mode == 'P':
                    img = img.convert('RGBA')
                background.paste(img, mask=img.split()[-1] if img.mode == 'RGBA' else None)
                img = background
            
            # Resize
            img.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
            
            # Save to bytes
            output = io.BytesIO()
            img.save(output, format='JPEG', quality=quality, optimize=True)
            return output.getvalue()
            
        except Exception as e:
            logger.error(f"Failed to resize image: {e}")
            return None
    
    def create_thumbnail(
        self, 
        file_data: bytes, 
        size: Tuple[int, int] = (300, 300)
    ) -> Optional[bytes]:
        """
        Create square thumbnail
        
        Args:
            file_data: Original image bytes
            size: Thumbnail size (width, height)
            
        Returns:
            Thumbnail bytes or None
        """
        try:
            img = Image.open(io.BytesIO(file_data))
            
            # Convert to RGB if needed
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Crop to square
            width, height = img.size
            min_dim = min(width, height)
            left = (width - min_dim) // 2
            top = (height - min_dim) // 2
            right = left + min_dim
            bottom = top + min_dim
            img = img.crop((left, top, right, bottom))
            
            # Resize
            img.thumbnail(size, Image.Resampling.LANCZOS)
            
            # Save to bytes
            output = io.BytesIO()
            img.save(output, format='JPEG', quality=85, optimize=True)
            return output.getvalue()
            
        except Exception as e:
            logger.error(f"Failed to create thumbnail: {e}")
            return None
    
    def save_avatar(self, file_data: bytes, filename: str, user_id: int) -> Optional[Dict]:
        """Save user avatar with resizing and thumbnail"""
        try:
            # Validate
            is_valid, error = self.validate_file(file_data, filename, 'image')
            if not is_valid:
                logger.error(f"Avatar validation failed: {error}")
                return None
            
            # Resize main image
            resized = self.resize_image(file_data, max_width=800, max_height=800)
            if not resized:
                return None
            
            # Create thumbnail
            thumbnail = self.create_thumbnail(file_data, size=(200, 200))
            
            # Save main image
            main_result = self.save_file(
                resized, 
                filename, 
                folder='avatars',
                metadata={'user_id': user_id, 'type': 'avatar'}
            )
            
            if not main_result:
                return None
            
            # Save thumbnail
            if thumbnail:
                thumb_filename = f"thumb_{main_result['filename']}"
                thumb_result = self.save_file(
                    thumbnail,
                    thumb_filename,
                    folder='avatars',
                    metadata={'user_id': user_id, 'type': 'avatar_thumb'}
                )
                if thumb_result:
                    main_result['thumbnail_url'] = thumb_result['url']
            
            return main_result
            
        except Exception as e:
            logger.error(f"Failed to save avatar: {e}")
            return None


# Singleton instance
storage_service = FileStorageService()
