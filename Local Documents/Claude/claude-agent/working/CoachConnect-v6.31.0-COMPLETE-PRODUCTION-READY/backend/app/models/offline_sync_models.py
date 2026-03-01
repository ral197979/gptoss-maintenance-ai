"""
Offline Sync Models - v6.11.0
Background sync queue, conflict resolution, and offline data caching
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class OfflineSyncQueue(db.Model):
    """Queue of changes made offline waiting to sync"""
    __tablename__ = 'offline_sync_queue'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    device_id = db.Column(db.Integer, db.ForeignKey('mobile_devices.id'), nullable=False)
    
    # Operation Info
    operation_type = db.Column(db.String(50), nullable=False)  # create, update, delete
    entity_type = db.Column(db.String(100), nullable=False)  # booking, message, note, etc.
    entity_id = db.Column(db.String(100))  # ID of the entity (may be temporary)
    
    # Data
    operation_data = db.Column(JSON, nullable=False)
    # Example: {"booking": {"client_id": 123, "date": "2024-01-15", ...}}
    
    # Metadata
    client_timestamp = db.Column(db.DateTime, nullable=False)  # When change was made offline
    sequence_number = db.Column(db.Integer)  # Order of operations
    
    # Status
    status = db.Column(db.String(50), default='pending')  # pending, syncing, completed, failed, conflict
    sync_attempts = db.Column(db.Integer, default=0)
    last_attempt_at = db.Column(db.DateTime)
    error_message = db.Column(db.Text)
    
    # Conflict
    has_conflict = db.Column(db.Boolean, default=False)
    conflict_id = db.Column(db.Integer, db.ForeignKey('sync_conflicts.id'))
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    synced_at = db.Column(db.DateTime)
    
    # Relationships
    user = db.relationship('User', backref='sync_queue')
    device = db.relationship('MobileDevice', backref='sync_queue')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'device_id': self.device_id,
            'operation': {
                'type': self.operation_type,
                'entity_type': self.entity_type,
                'entity_id': self.entity_id,
                'data': self.operation_data
            },
            'metadata': {
                'client_timestamp': self.client_timestamp.isoformat() if self.client_timestamp else None,
                'sequence_number': self.sequence_number
            },
            'status': {
                'current': self.status,
                'attempts': self.sync_attempts,
                'last_attempt': self.last_attempt_at.isoformat() if self.last_attempt_at else None,
                'error': self.error_message
            },
            'has_conflict': self.has_conflict,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'synced_at': self.synced_at.isoformat() if self.synced_at else None
        }


class SyncConflict(db.Model):
    """Conflicts between offline and server changes"""
    __tablename__ = 'sync_conflicts'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Conflict Info
    entity_type = db.Column(db.String(100), nullable=False)
    entity_id = db.Column(db.String(100), nullable=False)
    
    # Versions
    local_version = db.Column(JSON, nullable=False)  # Offline change
    server_version = db.Column(JSON, nullable=False)  # Server state
    local_timestamp = db.Column(db.DateTime, nullable=False)
    server_timestamp = db.Column(db.DateTime, nullable=False)
    
    # Resolution
    resolution_strategy = db.Column(db.String(50))  # local_wins, server_wins, merge, manual
    resolved_version = db.Column(JSON)
    resolved_by = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Status
    status = db.Column(db.String(50), default='unresolved')  # unresolved, auto_resolved, manual_resolved
    
    # Timestamps
    detected_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    resolved_at = db.Column(db.DateTime)
    
    # Relationships
    user = db.relationship('User', foreign_keys=[user_id], backref='sync_conflicts')
    resolver = db.relationship('User', foreign_keys=[resolved_by], backref='resolved_conflicts')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'entity_type': self.entity_type,
            'entity_id': self.entity_id,
            'versions': {
                'local': {
                    'data': self.local_version,
                    'timestamp': self.local_timestamp.isoformat() if self.local_timestamp else None
                },
                'server': {
                    'data': self.server_version,
                    'timestamp': self.server_timestamp.isoformat() if self.server_timestamp else None
                }
            },
            'resolution': {
                'strategy': self.resolution_strategy,
                'version': self.resolved_version,
                'resolved_by': self.resolved_by
            },
            'status': self.status,
            'detected_at': self.detected_at.isoformat() if self.detected_at else None,
            'resolved_at': self.resolved_at.isoformat() if self.resolved_at else None
        }


class OfflineCache(db.Model):
    """Cached data for offline access"""
    __tablename__ = 'offline_cache'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    device_id = db.Column(db.Integer, db.ForeignKey('mobile_devices.id'), nullable=False)
    
    # Cache Info
    cache_key = db.Column(db.String(255), nullable=False, index=True)
    cache_type = db.Column(db.String(50))  # bookings, messages, profile, schedule
    
    # Data
    cached_data = db.Column(JSON, nullable=False)
    data_version = db.Column(db.String(100))  # ETag or version hash
    
    # Metadata
    size_bytes = db.Column(db.Integer)
    is_essential = db.Column(db.Boolean, default=False)  # Critical for offline use
    
    # Status
    is_valid = db.Column(db.Boolean, default=True)
    
    # Timestamps
    cached_at = db.Column(db.DateTime, default=datetime.utcnow)
    expires_at = db.Column(db.DateTime)
    last_accessed_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='offline_caches')
    device = db.relationship('MobileDevice', backref='offline_caches')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('user_id', 'device_id', 'cache_key', name='uq_user_device_cache'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'device_id': self.device_id,
            'cache_key': self.cache_key,
            'cache_type': self.cache_type,
            'data': self.cached_data,
            'version': self.data_version,
            'size_bytes': self.size_bytes,
            'is_essential': self.is_essential,
            'is_valid': self.is_valid,
            'cached_at': self.cached_at.isoformat() if self.cached_at else None,
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'last_accessed': self.last_accessed_at.isoformat() if self.last_accessed_at else None
        }


class SyncLog(db.Model):
    """History of sync operations"""
    __tablename__ = 'sync_logs'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    device_id = db.Column(db.Integer, db.ForeignKey('mobile_devices.id'), nullable=False)
    
    # Sync Session
    sync_session_id = db.Column(db.String(100), nullable=False, index=True)
    sync_type = db.Column(db.String(50))  # full, incremental, background
    
    # Statistics
    items_synced = db.Column(db.Integer, default=0)
    items_failed = db.Column(db.Integer, default=0)
    conflicts_detected = db.Column(db.Integer, default=0)
    data_size_bytes = db.Column(db.Integer)
    
    # Duration
    started_at = db.Column(db.DateTime, nullable=False)
    completed_at = db.Column(db.DateTime)
    duration_ms = db.Column(db.Integer)
    
    # Status
    status = db.Column(db.String(50))  # completed, failed, partial
    error_message = db.Column(db.Text)
    
    # Network Info
    connection_type = db.Column(db.String(50))  # wifi, cellular, ethernet
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    user = db.relationship('User', backref='sync_logs')
    device = db.relationship('MobileDevice', backref='sync_logs')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'device_id': self.device_id,
            'sync_session_id': self.sync_session_id,
            'sync_type': self.sync_type,
            'statistics': {
                'synced': self.items_synced,
                'failed': self.items_failed,
                'conflicts': self.conflicts_detected,
                'size_bytes': self.data_size_bytes
            },
            'duration': {
                'started': self.started_at.isoformat() if self.started_at else None,
                'completed': self.completed_at.isoformat() if self.completed_at else None,
                'duration_ms': self.duration_ms
            },
            'status': self.status,
            'error': self.error_message,
            'connection_type': self.connection_type,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class MobileMedia(db.Model):
    """Media captured on mobile devices"""
    __tablename__ = 'mobile_media'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    device_id = db.Column(db.Integer, db.ForeignKey('mobile_devices.id'), nullable=False)
    
    # Media Info
    media_type = db.Column(db.String(50), nullable=False)  # photo, video, audio
    purpose = db.Column(db.String(100))  # progress_photo, session_recording, profile_pic
    
    # File Info
    local_path = db.Column(db.String(500))  # Path on device
    file_size_bytes = db.Column(db.Integer)
    mime_type = db.Column(db.String(100))
    
    # Upload Status
    upload_status = db.Column(db.String(50), default='pending')  # pending, uploading, completed, failed
    upload_progress = db.Column(db.Float, default=0)  # 0-100
    uploaded_url = db.Column(db.String(500))
    
    # Compression
    is_compressed = db.Column(db.Boolean, default=False)
    original_size_bytes = db.Column(db.Integer)
    compression_ratio = db.Column(db.Float)
    
    # Association
    associated_entity_type = db.Column(db.String(100))  # booking, goal, habit
    associated_entity_id = db.Column(db.Integer)
    
    # Timestamps
    captured_at = db.Column(db.DateTime, nullable=False)
    uploaded_at = db.Column(db.DateTime)
    
    # Relationships
    user = db.relationship('User', backref='mobile_media')
    device = db.relationship('MobileDevice', backref='mobile_media')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'device_id': self.device_id,
            'media_type': self.media_type,
            'purpose': self.purpose,
            'file': {
                'size_bytes': self.file_size_bytes,
                'mime_type': self.mime_type,
                'url': self.uploaded_url
            },
            'upload': {
                'status': self.upload_status,
                'progress': self.upload_progress
            },
            'compression': {
                'is_compressed': self.is_compressed,
                'original_size': self.original_size_bytes,
                'ratio': self.compression_ratio
            },
            'association': {
                'entity_type': self.associated_entity_type,
                'entity_id': self.associated_entity_id
            },
            'captured_at': self.captured_at.isoformat() if self.captured_at else None,
            'uploaded_at': self.uploaded_at.isoformat() if self.uploaded_at else None
        }
