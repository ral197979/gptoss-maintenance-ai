"""
File Sharing Service - v6.8.0
Secure file management with version control and access permissions
"""

import os
import uuid
import hashlib
import mimetypes
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class FileShareService:
    """Service for managing file sharing operations"""
    
    # File size limits (in bytes)
    MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB
    
    # Allowed file types
    ALLOWED_EXTENSIONS = {
        # Documents
        'pdf', 'doc', 'docx', 'txt', 'rtf', 'odt',
        # Spreadsheets
        'xls', 'xlsx', 'csv',
        # Presentations
        'ppt', 'pptx',
        # Images
        'jpg', 'jpeg', 'png', 'gif', 'webp', 'svg',
        # Videos
        'mp4', 'mov', 'avi', 'wmv', 'webm',
        # Audio
        'mp3', 'wav', 'ogg', 'm4a',
        # Archives
        'zip', 'rar', '7z',
        # Code
        'py', 'js', 'html', 'css', 'json'
    }
    
    @classmethod
    def upload_file(
        cls,
        file,
        owner_id: int,
        title: str = None,
        description: str = None,
        folder_id: int = None,
        booking_id: int = None,
        tags: List[str] = None
    ) -> 'SharedFile':
        """
        Upload a new file
        
        Args:
            file: File object from request
            owner_id: User uploading the file
            title: Optional file title
            description: Optional description
            folder_id: Optional folder ID
            booking_id: Optional booking ID
            tags: Optional tags
            
        Returns:
            SharedFile instance
        """
        from app.models.file_sharing_models import SharedFile
        from app import db
        
        # Validate file
        filename = file.filename
        file_extension = filename.rsplit('.', 1)[1].lower() if '.' in filename else ''
        
        if file_extension not in cls.ALLOWED_EXTENSIONS:
            raise ValueError(f"File type .{file_extension} not allowed")
        
        # Check file size
        file.seek(0, os.SEEK_END)
        file_size = file.tell()
        file.seek(0)
        
        if file_size > cls.MAX_FILE_SIZE:
            raise ValueError(f"File size exceeds {cls.MAX_FILE_SIZE / (1024*1024)}MB limit")
        
        # Generate unique filename
        unique_filename = f"{uuid.uuid4().hex}_{filename}"
        
        # In production, would upload to S3 or cloud storage
        # For now, simulate with local path
        file_path = f"/storage/files/{owner_id}/{unique_filename}"
        
        # Calculate file hash for deduplication
        file_hash = cls._calculate_file_hash(file)
        file.seek(0)
        
        # Detect MIME type
        mime_type = mimetypes.guess_type(filename)[0] or 'application/octet-stream'
        
        # Generate share token
        share_token = str(uuid.uuid4())
        
        # Create database record
        shared_file = SharedFile(
            owner_id=owner_id,
            booking_id=booking_id,
            folder_id=folder_id,
            filename=unique_filename,
            original_filename=filename,
            file_path=file_path,
            file_size=file_size,
            mime_type=mime_type,
            file_extension=file_extension,
            title=title or filename,
            description=description,
            tags=tags or [],
            share_token=share_token,
            virus_scanned=False,
            scan_result='pending'
        )
        
        db.session.add(shared_file)
        db.session.commit()
        
        # Queue virus scan (async)
        # cls._queue_virus_scan(shared_file.id)
        
        logger.info(f"File {filename} uploaded by user {owner_id}")
        return shared_file
    
    @classmethod
    def create_new_version(
        cls,
        file,
        original_file_id: int,
        user_id: int
    ) -> 'SharedFile':
        """
        Upload a new version of existing file
        
        Args:
            file: New file version
            original_file_id: ID of file to create version for
            user_id: User uploading the version
            
        Returns:
            New SharedFile instance
        """
        from app.models.file_sharing_models import SharedFile
        from app import db
        
        # Get original file
        original = SharedFile.query.get(original_file_id)
        if not original:
            raise ValueError("Original file not found")
        
        # Check permission
        if original.owner_id != user_id:
            raise ValueError("Only file owner can create versions")
        
        # Upload new file
        new_version = cls.upload_file(
            file=file,
            owner_id=user_id,
            title=original.title,
            description=original.description,
            folder_id=original.folder_id,
            booking_id=original.booking_id,
            tags=original.tags
        )
        
        # Set version info
        new_version.parent_file_id = original_file_id
        new_version.version = original.version + 1
        new_version.shared_with = original.shared_with
        
        db.session.commit()
        
        logger.info(f"Created version {new_version.version} of file {original_file_id}")
        return new_version
    
    @classmethod
    def share_file(
        cls,
        file_id: int,
        shared_with_ids: List[int],
        expires_hours: int = None
    ) -> bool:
        """
        Share file with specific users
        
        Args:
            file_id: File to share
            shared_with_ids: List of user IDs to share with
            expires_hours: Optional expiration time
            
        Returns:
            Success boolean
        """
        from app.models.file_sharing_models import SharedFile
        from app import db
        
        file = SharedFile.query.get(file_id)
        if not file:
            return False
        
        # Update shared_with list
        current_shared = set(file.shared_with or [])
        current_shared.update(shared_with_ids)
        file.shared_with = list(current_shared)
        
        # Set expiration if provided
        if expires_hours:
            file.share_expires_at = datetime.utcnow() + timedelta(hours=expires_hours)
        
        db.session.commit()
        
        # Send notification to shared users
        # cls._notify_file_shared(file_id, shared_with_ids)
        
        return True
    
    @classmethod
    def create_folder(
        cls,
        owner_id: int,
        name: str,
        parent_folder_id: int = None,
        description: str = None
    ) -> 'FileFolder':
        """Create a new folder"""
        from app.models.file_sharing_models import FileFolder
        from app import db
        
        folder = FileFolder(
            owner_id=owner_id,
            parent_folder_id=parent_folder_id,
            name=name,
            description=description
        )
        
        db.session.add(folder)
        db.session.commit()
        
        return folder
    
    @classmethod
    def track_download(
        cls,
        file_id: int,
        user_id: int = None,
        ip_address: str = None,
        user_agent: str = None
    ):
        """Track file download"""
        from app.models.file_sharing_models import SharedFile, FileDownload
        from app import db
        
        file = SharedFile.query.get(file_id)
        if not file:
            return
        
        # Increment counter
        file.download_count += 1
        
        # Create download record
        download = FileDownload(
            file_id=file_id,
            user_id=user_id,
            ip_address=ip_address,
            user_agent=user_agent,
            download_method='direct'
        )
        
        db.session.add(download)
        db.session.commit()
    
    @classmethod
    def add_comment(
        cls,
        file_id: int,
        user_id: int,
        comment: str,
        parent_comment_id: int = None
    ) -> 'FileComment':
        """Add comment to file"""
        from app.models.file_sharing_models import FileComment
        from app import db
        
        file_comment = FileComment(
            file_id=file_id,
            user_id=user_id,
            parent_comment_id=parent_comment_id,
            comment=comment
        )
        
        db.session.add(file_comment)
        db.session.commit()
        
        return file_comment
    
    @classmethod
    def get_version_history(cls, file_id: int) -> List[Dict]:
        """Get all versions of a file"""
        from app.models.file_sharing_models import SharedFile
        
        versions = []
        current_file = SharedFile.query.get(file_id)
        
        if not current_file:
            return versions
        
        # Get all versions (newer and older)
        file = current_file
        
        # Go to original
        while file.parent_file_id:
            file = SharedFile.query.get(file.parent_file_id)
        
        # Collect all versions forward
        versions.append(file.to_dict())
        
        def collect_newer_versions(file_obj):
            for newer in file_obj.newer_versions:
                versions.append(newer.to_dict())
                collect_newer_versions(newer)
        
        collect_newer_versions(file)
        
        return sorted(versions, key=lambda x: x['version'])
    
    @classmethod
    def check_access(cls, file_id: int, user_id: int) -> bool:
        """Check if user has access to file"""
        from app.models.file_sharing_models import SharedFile
        
        file = SharedFile.query.get(file_id)
        if not file:
            return False
        
        # Owner always has access
        if file.owner_id == user_id:
            return True
        
        # Check if shared with user
        if user_id in (file.shared_with or []):
            # Check expiration
            if file.share_expires_at:
                if datetime.utcnow() > file.share_expires_at:
                    return False
            return True
        
        # Check booking access
        if file.booking_id:
            from app.models.marketplace_models import Booking
            booking = Booking.query.get(file.booking_id)
            if booking and (booking.coach_id == user_id or booking.client_id == user_id):
                return True
        
        return False
    
    @classmethod
    def delete_file(cls, file_id: int, user_id: int) -> bool:
        """Soft delete a file"""
        from app.models.file_sharing_models import SharedFile
        from app import db
        
        file = SharedFile.query.get(file_id)
        if not file:
            return False
        
        # Only owner can delete
        if file.owner_id != user_id:
            return False
        
        file.is_deleted = True
        file.deleted_at = datetime.utcnow()
        
        db.session.commit()
        
        return True
    
    # Helper methods
    
    @staticmethod
    def _calculate_file_hash(file) -> str:
        """Calculate SHA256 hash of file"""
        sha256 = hashlib.sha256()
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)
        return sha256.hexdigest()
    
    @staticmethod
    def _queue_virus_scan(file_id: int):
        """Queue file for virus scanning (async)"""
        # In production, would integrate with ClamAV or cloud service
        logger.info(f"Queued virus scan for file {file_id}")
