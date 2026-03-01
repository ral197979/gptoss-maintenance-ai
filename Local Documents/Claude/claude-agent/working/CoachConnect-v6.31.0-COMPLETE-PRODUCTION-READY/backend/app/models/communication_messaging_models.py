"""
Messaging & Conversation Models - v6.23.0
In-app messaging, templates, scheduled messages, and read receipts
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class Conversation(db.Model):
    """Message threads between coach and client"""
    __tablename__ = 'conversations'
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Participants
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Type
    conversation_type = db.Column(db.String(50), default='direct')
    # direct, group, support
    
    # Subject
    subject = db.Column(db.String(500))
    
    # Status
    status = db.Column(db.String(50), default='active')
    # active, archived, deleted
    
    # Pinned
    pinned_by_coach = db.Column(db.Boolean, default=False)
    pinned_by_client = db.Column(db.Boolean, default=False)
    
    # Muted
    muted_by_coach = db.Column(db.Boolean, default=False)
    muted_by_client = db.Column(db.Boolean, default=False)
    
    # Last Message
    last_message_at = db.Column(db.DateTime, index=True)
    last_message_preview = db.Column(db.String(200))
    last_message_sender_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Unread Counts
    unread_count_coach = db.Column(db.Integer, default=0)
    unread_count_client = db.Column(db.Integer, default=0)
    
    # Total Messages
    total_messages = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coach_conversations')
    client = db.relationship('User', foreign_keys=[client_id], backref='client_conversations')
    last_sender = db.relationship('User', foreign_keys=[last_message_sender_id])
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('coach_id', 'client_id', name='uq_coach_client_conversation'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'participants': {
                'coach_id': self.coach_id,
                'client_id': self.client_id
            },
            'type': self.conversation_type,
            'subject': self.subject,
            'status': self.status,
            'pinned': {
                'coach': self.pinned_by_coach,
                'client': self.pinned_by_client
            },
            'muted': {
                'coach': self.muted_by_coach,
                'client': self.muted_by_client
            },
            'last_message': {
                'at': self.last_message_at.isoformat() if self.last_message_at else None,
                'preview': self.last_message_preview,
                'sender_id': self.last_message_sender_id
            },
            'unread': {
                'coach': self.unread_count_coach,
                'client': self.unread_count_client
            },
            'total_messages': self.total_messages,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class Message(db.Model):
    """Individual messages within conversations"""
    __tablename__ = 'messages'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    conversation_id = db.Column(db.Integer, db.ForeignKey('conversations.id'), nullable=False, index=True)
    
    # Sender
    sender_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Message Content
    message_type = db.Column(db.String(50), default='text')
    # text, voice, image, video, file, system
    
    text_content = db.Column(db.Text)
    
    # Voice Message
    voice_url = db.Column(db.String(500))
    voice_duration_seconds = db.Column(db.Integer)
    voice_transcript = db.Column(db.Text)  # Auto-generated via Whisper
    
    # Media
    media_urls = db.Column(db.JSON, default=[])
    # [{"type": "image", "url": "...", "thumbnail": "..."}]
    
    # Attachments
    has_attachments = db.Column(db.Boolean, default=False)
    attachment_count = db.Column(db.Integer, default=0)
    
    # Reply To
    reply_to_id = db.Column(db.Integer, db.ForeignKey('messages.id'))
    
    # Forward
    forwarded_from_id = db.Column(db.Integer, db.ForeignKey('messages.id'))
    
    # Reactions
    reactions = db.Column(db.JSON, default={})
    # {"👍": [user_id1, user_id2], "❤️": [user_id3]}
    
    # Edit
    is_edited = db.Column(db.Boolean, default=False)
    edited_at = db.Column(db.DateTime)
    edit_history = db.Column(db.JSON, default=[])
    # [{"text": "original", "edited_at": "..."}]
    
    # Status
    is_deleted = db.Column(db.Boolean, default=False)
    deleted_at = db.Column(db.DateTime)
    deleted_for = db.Column(db.String(50))  # sender, everyone
    
    # Read Status
    is_read = db.Column(db.Boolean, default=False)
    read_at = db.Column(db.DateTime)
    
    # Delivery
    is_delivered = db.Column(db.Boolean, default=False)
    delivered_at = db.Column(db.DateTime)
    
    # Important/Starred
    is_starred_by_sender = db.Column(db.Boolean, default=False)
    is_starred_by_recipient = db.Column(db.Boolean, default=False)
    
    # Template Used
    template_id = db.Column(db.Integer, db.ForeignKey('message_templates.id'))
    
    # Scheduled
    is_scheduled = db.Column(db.Boolean, default=False)
    scheduled_for = db.Column(db.DateTime)
    
    # Metadata
    extra_data = db.Column('metadata', db.JSON, default={})
    # {"sent_from": "mobile_app", "ip_address": "...", etc.}
    
    # Timestamps
    sent_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    conversation = db.relationship('Conversation', backref='messages')
    sender = db.relationship('User', backref='sent_messages')
    reply_to = db.relationship('Message', foreign_keys=[reply_to_id], remote_side=[id], backref='replies')
    forwarded_from = db.relationship('Message', foreign_keys=[forwarded_from_id], remote_side=[id], backref='forwards')
    template = db.relationship('MessageTemplate', backref='messages_sent')
    
    def to_dict(self):
        return {
            'id': self.id,
            'conversation_id': self.conversation_id,
            'sender_id': self.sender_id,
            'type': self.message_type,
            'content': {
                'text': self.text_content,
                'voice_url': self.voice_url,
                'voice_duration': self.voice_duration_seconds,
                'voice_transcript': self.voice_transcript,
                'media': self.media_urls
            },
            'attachments': {
                'has': self.has_attachments,
                'count': self.attachment_count
            },
            'reply_to_id': self.reply_to_id,
            'forwarded_from_id': self.forwarded_from_id,
            'reactions': self.reactions,
            'edit': {
                'is_edited': self.is_edited,
                'edited_at': self.edited_at.isoformat() if self.edited_at else None,
                'history': self.edit_history
            },
            'status': {
                'is_deleted': self.is_deleted,
                'is_read': self.is_read,
                'read_at': self.read_at.isoformat() if self.read_at else None,
                'is_delivered': self.is_delivered,
                'delivered_at': self.delivered_at.isoformat() if self.delivered_at else None
            },
            'starred': {
                'by_sender': self.is_starred_by_sender,
                'by_recipient': self.is_starred_by_recipient
            },
            'template_id': self.template_id,
            'scheduled': {
                'is_scheduled': self.is_scheduled,
                'for': self.scheduled_for.isoformat() if self.scheduled_for else None
            },
            'sent_at': self.sent_at.isoformat() if self.sent_at else None
        }


class MessageAttachment(db.Model):
    """File attachments in messages"""
    __tablename__ = 'message_attachments'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    message_id = db.Column(db.Integer, db.ForeignKey('messages.id'), nullable=False, index=True)
    
    # File Info
    file_name = db.Column(db.String(500), nullable=False)
    file_url = db.Column(db.String(500), nullable=False)
    file_size_bytes = db.Column(db.BigInteger)
    file_type = db.Column(db.String(100))  # MIME type
    
    # File Category
    category = db.Column(db.String(50))
    # document, image, video, audio, spreadsheet, presentation, pdf, other
    
    # Thumbnail
    thumbnail_url = db.Column(db.String(500))
    
    # Preview
    has_preview = db.Column(db.Boolean, default=False)
    preview_url = db.Column(db.String(500))
    
    # Virus Scan
    is_scanned = db.Column(db.Boolean, default=False)
    is_safe = db.Column(db.Boolean, default=True)
    
    # Download
    download_count = db.Column(db.Integer, default=0)
    
    # Expiry
    expires_at = db.Column(db.DateTime)  # null = never
    
    # Timestamps
    uploaded_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    message = db.relationship('Message', backref='attachments')
    
    def to_dict(self):
        return {
            'id': self.id,
            'message_id': self.message_id,
            'file': {
                'name': self.file_name,
                'url': self.file_url,
                'size': self.file_size_bytes,
                'type': self.file_type,
                'category': self.category
            },
            'thumbnail_url': self.thumbnail_url,
            'preview': {
                'has': self.has_preview,
                'url': self.preview_url
            },
            'security': {
                'is_scanned': self.is_scanned,
                'is_safe': self.is_safe
            },
            'download_count': self.download_count,
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'uploaded_at': self.uploaded_at.isoformat() if self.uploaded_at else None
        }


class MessageTemplate(db.Model):
    """Quick response templates"""
    __tablename__ = 'message_templates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Template Info
    name = db.Column(db.String(255), nullable=False)
    content = db.Column(db.Text, nullable=False)
    
    # Category
    category = db.Column(db.String(100))
    # greeting, follow_up, appointment_reminder, payment_reminder, 
    # progress_check, encouragement, cancellation, rescheduling
    
    # Variables
    has_variables = db.Column(db.Boolean, default=False)
    variables = db.Column(db.JSON, default=[])
    # [{"name": "client_name", "default": "Client"}]
    
    # Shortcuts
    shortcut = db.Column(db.String(50))  # e.g., "/greeting"
    
    # Usage
    times_used = db.Column(db.Integer, default=0)
    last_used_at = db.Column(db.DateTime)
    
    # Attachments
    has_default_attachments = db.Column(db.Boolean, default=False)
    default_attachments = db.Column(db.JSON, default=[])
    # [{"file_name": "...", "file_url": "..."}]
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='message_templates')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'name': self.name,
            'content': self.content,
            'category': self.category,
            'variables': {
                'has': self.has_variables,
                'list': self.variables
            },
            'shortcut': self.shortcut,
            'usage': {
                'times_used': self.times_used,
                'last_used': self.last_used_at.isoformat() if self.last_used_at else None
            },
            'attachments': {
                'has': self.has_default_attachments,
                'files': self.default_attachments
            },
            'is_active': self.is_active
        }


class ScheduledMessage(db.Model):
    """Messages scheduled to be sent later"""
    __tablename__ = 'scheduled_messages'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    conversation_id = db.Column(db.Integer, db.ForeignKey('conversations.id'), nullable=False)
    
    # Message Content
    message_type = db.Column(db.String(50), default='text')
    text_content = db.Column(db.Text, nullable=False)
    
    # Attachments
    attachment_ids = db.Column(db.JSON, default=[])
    
    # Schedule
    scheduled_for = db.Column(db.DateTime, nullable=False, index=True)
    timezone = db.Column(db.String(100), default='UTC')
    
    # Status
    status = db.Column(db.String(50), default='scheduled')
    # scheduled, sent, cancelled, failed
    
    # Sent
    sent_at = db.Column(db.DateTime)
    sent_message_id = db.Column(db.Integer, db.ForeignKey('messages.id'))
    
    # Failure
    error_message = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='scheduled_messages')
    conversation = db.relationship('Conversation', backref='scheduled_messages')
    sent_message = db.relationship('Message', backref='scheduled_from')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'conversation_id': self.conversation_id,
            'type': self.message_type,
            'content': self.text_content,
            'attachment_ids': self.attachment_ids,
            'schedule': {
                'for': self.scheduled_for.isoformat() if self.scheduled_for else None,
                'timezone': self.timezone
            },
            'status': self.status,
            'sent': {
                'at': self.sent_at.isoformat() if self.sent_at else None,
                'message_id': self.sent_message_id
            },
            'error': self.error_message
        }


class ReadReceipt(db.Model):
    """Track when messages are read"""
    __tablename__ = 'read_receipts'
    
    id = db.Column(db.Integer, primary_key=True)
    message_id = db.Column(db.Integer, db.ForeignKey('messages.id'), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Read Time
    read_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Device
    device_type = db.Column(db.String(50))
    # mobile, desktop, tablet, web
    
    # Location (optional)
    ip_address = db.Column(db.String(50))
    
    # Relationships
    message = db.relationship('Message', backref='read_receipts')
    user = db.relationship('User', backref='message_reads')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('message_id', 'user_id', name='uq_message_user_read'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'message_id': self.message_id,
            'user_id': self.user_id,
            'read_at': self.read_at.isoformat() if self.read_at else None,
            'device_type': self.device_type
        }
