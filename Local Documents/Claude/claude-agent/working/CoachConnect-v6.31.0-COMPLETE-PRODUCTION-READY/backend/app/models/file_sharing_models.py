"""
File Sharing Hub Models - v6.8.0
Secure file exchange with version control and permissions
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class SharedFile(db.Model):
    """Files shared between coaches and clients"""
    __tablename__ = 'shared_files'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Ownership
    owner_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    folder_id = db.Column(db.Integer, db.ForeignKey('file_folders.id'))
    
    # File Info
    filename = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255))
    file_path = db.Column(db.String(500), nullable=False)  # S3/cloud path
    file_size = db.Column(db.BigInteger)  # bytes
    mime_type = db.Column(db.String(100))
    file_extension = db.Column(db.String(10))
    
    # Metadata
    title = db.Column(db.String(255))
    description = db.Column(db.Text)
    tags = db.Column(JSON, default=[])
    
    # Version Control
    version = db.Column(db.Integer, default=1)
    parent_file_id = db.Column(db.Integer, db.ForeignKey('shared_files.id'))  # Previous version
    
    # Access Control
    is_public = db.Column(db.Boolean, default=False)
    shared_with = db.Column(JSON, default=[])  # List of user IDs
    share_token = db.Column(db.String(100), unique=True)
    share_expires_at = db.Column(db.DateTime)
    
    # Security
    virus_scanned = db.Column(db.Boolean, default=False)
    scan_result = db.Column(db.String(50))  # clean, infected, pending
    is_encrypted = db.Column(db.Boolean, default=False)
    
    # Usage Stats
    download_count = db.Column(db.Integer, default=0)
    view_count = db.Column(db.Integer, default=0)
    
    # Status
    is_deleted = db.Column(db.Boolean, default=False)
    deleted_at = db.Column(db.DateTime)
    
    # Timestamps
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    owner = db.relationship('User', foreign_keys=[owner_id], backref='uploaded_files')
    booking = db.relationship('Booking', backref='shared_files')
    folder = db.relationship('FileFolder', backref='files')
    previous_version = db.relationship('SharedFile', remote_side=[id], backref='newer_versions')
    
    def to_dict(self, include_path=False):
        return {
            'id': self.id,
            'owner_id': self.owner_id,
            'booking_id': self.booking_id,
            'folder_id': self.folder_id,
            'filename': self.filename,
            'original_filename': self.original_filename,
            'file_path': self.file_path if include_path else None,
            'file_size': self.file_size,
            'file_size_mb': round(self.file_size / (1024 * 1024), 2) if self.file_size else 0,
            'mime_type': self.mime_type,
            'file_extension': self.file_extension,
            'title': self.title,
            'description': self.description,
            'tags': self.tags,
            'version': self.version,
            'parent_file_id': self.parent_file_id,
            'access': {
                'is_public': self.is_public,
                'shared_with': self.shared_with,
                'share_token': self.share_token,
                'share_expires_at': self.share_expires_at.isoformat() if self.share_expires_at else None
            },
            'security': {
                'virus_scanned': self.virus_scanned,
                'scan_result': self.scan_result,
                'is_encrypted': self.is_encrypted
            },
            'stats': {
                'download_count': self.download_count,
                'view_count': self.view_count
            },
            'uploaded_at': self.uploaded_at.isoformat() if self.uploaded_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }


class FileFolder(db.Model):
    """Folders for organizing shared files"""
    __tablename__ = 'file_folders'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    owner_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    parent_folder_id = db.Column(db.Integer, db.ForeignKey('file_folders.id'))
    
    # Folder Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    color = db.Column(db.String(7), default='#3B82F6')  # Blue default
    
    # Access
    is_shared = db.Column(db.Boolean, default=False)
    shared_with = db.Column(JSON, default=[])
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    owner = db.relationship('User', backref='file_folders')
    parent_folder = db.relationship('FileFolder', remote_side=[id], backref='subfolders')
    
    def to_dict(self):
        return {
            'id': self.id,
            'owner_id': self.owner_id,
            'parent_folder_id': self.parent_folder_id,
            'name': self.name,
            'description': self.description,
            'color': self.color,
            'is_shared': self.is_shared,
            'shared_with': self.shared_with,
            'file_count': len(self.files) if self.files else 0,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class FileDownload(db.Model):
    """Track file download history"""
    __tablename__ = 'file_downloads'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    file_id = db.Column(db.Integer, db.ForeignKey('shared_files.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Download Info
    ip_address = db.Column(db.String(45))
    user_agent = db.Column(db.String(500))
    download_method = db.Column(db.String(50))  # direct, link, api
    
    # Timestamps
    downloaded_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    file = db.relationship('SharedFile', backref='downloads')
    user = db.relationship('User', backref='file_downloads')
    
    def to_dict(self):
        return {
            'id': self.id,
            'file_id': self.file_id,
            'user_id': self.user_id,
            'ip_address': self.ip_address,
            'download_method': self.download_method,
            'downloaded_at': self.downloaded_at.isoformat() if self.downloaded_at else None
        }


class FileComment(db.Model):
    """Comments on shared files"""
    __tablename__ = 'file_comments'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    file_id = db.Column(db.Integer, db.ForeignKey('shared_files.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    parent_comment_id = db.Column(db.Integer, db.ForeignKey('file_comments.id'))
    
    # Comment Content
    comment = db.Column(db.Text, nullable=False)
    
    # Status
    is_edited = db.Column(db.Boolean, default=False)
    is_deleted = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    file = db.relationship('SharedFile', backref='comments')
    user = db.relationship('User', backref='file_comments')
    parent_comment = db.relationship('FileComment', remote_side=[id], backref='replies')
    
    def to_dict(self):
        return {
            'id': self.id,
            'file_id': self.file_id,
            'user_id': self.user_id,
            'parent_comment_id': self.parent_comment_id,
            'comment': self.comment if not self.is_deleted else '[deleted]',
            'user': {
                'id': self.user.id,
                'name': f"{self.user.first_name} {self.user.last_name}",
                'avatar': self.user.avatar
            } if self.user else None,
            'is_edited': self.is_edited,
            'is_deleted': self.is_deleted,
            'reply_count': len(self.replies) if self.replies else 0,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }
