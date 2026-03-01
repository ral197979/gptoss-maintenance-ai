"""
Form Builder & Submissions - v6.26.0
Custom forms, intake questionnaires, and form submissions
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class FormTemplate(db.Model):
    """Custom form templates"""
    __tablename__ = 'form_templates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Form Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Category
    category = db.Column(db.String(100))
    # intake, assessment, health_questionnaire, waiver, agreement, 
    # registration, feedback, survey, custom
    
    # Purpose
    purpose = db.Column(db.String(255))
    # new_client_intake, health_screening, liability_release, 
    # service_agreement, progress_check, satisfaction_survey
    
    # Fields Configuration
    fields = db.Column(db.JSON, default=[], nullable=False)
    # [
    #   {
    #     "id": "field_1",
    #     "type": "text|email|phone|number|date|dropdown|radio|checkbox|textarea|file|signature",
    #     "label": "Full Name",
    #     "placeholder": "Enter your name",
    #     "required": true,
    #     "validation": {"min": 2, "max": 100},
    #     "options": ["Option 1", "Option 2"],  # For dropdown/radio/checkbox
    #     "default_value": "",
    #     "help_text": "Enter your legal name",
    #     "order": 1
    #   }
    # ]
    
    # Settings
    allow_multiple_submissions = db.Column(db.Boolean, default=False)
    save_progress = db.Column(db.Boolean, default=True)
    send_confirmation_email = db.Column(db.Boolean, default=True)
    
    # Required Documents
    require_signature = db.Column(db.Boolean, default=False)
    signature_fields = db.Column(db.JSON, default=[])
    
    # Notifications
    notify_coach_on_submission = db.Column(db.Boolean, default=True)
    notification_email = db.Column(db.String(255))
    
    # Logic & Branching
    has_conditional_logic = db.Column(db.Boolean, default=False)
    conditional_rules = db.Column(db.JSON, default=[])
    # [{"field": "age", "condition": "<18", "then": "show_field_guardian"}]
    
    # Design
    theme_color = db.Column(db.String(7))  # Hex color
    custom_css = db.Column(db.Text)
    
    # Thank You Page
    thank_you_message = db.Column(db.Text)
    redirect_url = db.Column(db.String(500))
    
    # Stats
    total_submissions = db.Column(db.Integer, default=0)
    average_completion_time_seconds = db.Column(db.Integer)
    completion_rate = db.Column(db.Float)  # Percentage
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_template = db.Column(db.Boolean, default=False)  # Can be cloned by others
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='form_templates')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'category': self.category,
            'purpose': self.purpose,
            'fields': self.fields,
            'settings': {
                'multiple_submissions': self.allow_multiple_submissions,
                'save_progress': self.save_progress,
                'confirmation_email': self.send_confirmation_email
            },
            'signatures': {
                'required': self.require_signature,
                'fields': self.signature_fields
            },
            'notifications': {
                'notify_coach': self.notify_coach_on_submission,
                'email': self.notification_email
            },
            'conditional_logic': {
                'enabled': self.has_conditional_logic,
                'rules': self.conditional_rules
            },
            'design': {
                'theme_color': self.theme_color,
                'custom_css': self.custom_css
            },
            'thank_you': {
                'message': self.thank_you_message,
                'redirect': self.redirect_url
            },
            'stats': {
                'submissions': self.total_submissions,
                'avg_completion_time': self.average_completion_time_seconds,
                'completion_rate': self.completion_rate
            },
            'is_active': self.is_active,
            'is_template': self.is_template
        }


class FormSubmission(db.Model):
    """User submissions of forms"""
    __tablename__ = 'form_submissions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    form_template_id = db.Column(db.Integer, db.ForeignKey('form_templates.id'), nullable=False, index=True)
    
    # Submitter
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), index=True)
    guest_email = db.Column(db.String(255))  # If not logged in
    guest_name = db.Column(db.String(255))
    
    # Submission Data
    responses = db.Column(db.JSON, default={}, nullable=False)
    # {"field_1": "John Doe", "field_2": "john@email.com", "field_3": true}
    
    # Status
    status = db.Column(db.String(50), default='completed')
    # draft, in_progress, completed, reviewed, approved, rejected
    
    is_complete = db.Column(db.Boolean, default=True)
    
    # Progress
    completion_percentage = db.Column(db.Float)
    fields_completed = db.Column(db.Integer, default=0)
    fields_total = db.Column(db.Integer)
    
    # Time Tracking
    started_at = db.Column(db.DateTime)
    completed_at = db.Column(db.DateTime)
    time_taken_seconds = db.Column(db.Integer)
    
    # Review
    reviewed_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    reviewed_at = db.Column(db.DateTime)
    review_notes = db.Column(db.Text)
    
    # Signature
    has_signature = db.Column(db.Boolean, default=False)
    signature_ids = db.Column(db.JSON, default=[])  # Array of signature IDs
    
    # Files
    has_file_uploads = db.Column(db.Boolean, default=False)
    uploaded_files = db.Column(db.JSON, default=[])
    # [{"field_id": "field_5", "file_url": "...", "file_name": "..."}]
    
    # Device
    device_type = db.Column(db.String(50))
    # mobile, tablet, desktop
    
    ip_address = db.Column(db.String(50))
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    form_template = db.relationship('FormTemplate', backref='submissions')
    user = db.relationship('User', foreign_keys=[user_id], backref='form_submissions')
    reviewed_by = db.relationship('User', foreign_keys=[reviewed_by_id], backref='reviewed_submissions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'form_template_id': self.form_template_id,
            'submitter': {
                'user_id': self.user_id,
                'guest_email': self.guest_email,
                'guest_name': self.guest_name
            },
            'responses': self.responses,
            'status': self.status,
            'is_complete': self.is_complete,
            'progress': {
                'percentage': self.completion_percentage,
                'completed': self.fields_completed,
                'total': self.fields_total
            },
            'timing': {
                'started': self.started_at.isoformat() if self.started_at else None,
                'completed': self.completed_at.isoformat() if self.completed_at else None,
                'time_taken': self.time_taken_seconds
            },
            'review': {
                'reviewed_by': self.reviewed_by_id,
                'reviewed_at': self.reviewed_at.isoformat() if self.reviewed_at else None,
                'notes': self.review_notes
            },
            'signature': {
                'has': self.has_signature,
                'ids': self.signature_ids
            },
            'files': {
                'has': self.has_file_uploads,
                'uploads': self.uploaded_files
            },
            'device': {
                'type': self.device_type,
                'ip': self.ip_address
            }
        }


class Signature(db.Model):
    """Digital signatures for documents and forms"""
    __tablename__ = 'signatures'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Signer
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), index=True)
    signer_name = db.Column(db.String(255), nullable=False)
    signer_email = db.Column(db.String(255), nullable=False)
    
    # Related To
    form_submission_id = db.Column(db.Integer, db.ForeignKey('form_submissions.id'))
    document_id = db.Column(db.Integer, db.ForeignKey('documents.id'))
    
    # Signature Data
    signature_type = db.Column(db.String(50), default='drawn')
    # drawn, typed, uploaded
    
    signature_data = db.Column(db.Text, nullable=False)
    # Base64 encoded image or text representation
    
    signature_image_url = db.Column(db.String(500))
    
    # Agreement Text
    agreement_text = db.Column(db.Text)
    # "I agree to the terms and conditions..."
    
    agreed_to = db.Column(db.Boolean, default=True)
    
    # Verification
    ip_address = db.Column(db.String(50))
    device_info = db.Column(db.String(255))
    location = db.Column(db.String(255))  # City, State, Country
    
    # Timestamps
    signed_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    
    # Legal
    is_legally_binding = db.Column(db.Boolean, default=True)
    
    # Relationships
    user = db.relationship('User', backref='signatures')
    form_submission = db.relationship('FormSubmission', backref='signatures')
    document = db.relationship('Document', backref='signatures')
    
    def to_dict(self):
        return {
            'id': self.id,
            'signer': {
                'user_id': self.user_id,
                'name': self.signer_name,
                'email': self.signer_email
            },
            'related': {
                'form_submission_id': self.form_submission_id,
                'document_id': self.document_id
            },
            'signature': {
                'type': self.signature_type,
                'data': self.signature_data,
                'image_url': self.signature_image_url
            },
            'agreement': {
                'text': self.agreement_text,
                'agreed': self.agreed_to
            },
            'verification': {
                'ip': self.ip_address,
                'device': self.device_info,
                'location': self.location
            },
            'signed_at': self.signed_at.isoformat() if self.signed_at else None,
            'legally_binding': self.is_legally_binding
        }


class Document(db.Model):
    """Legal documents, contracts, waivers"""
    __tablename__ = 'documents'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Document Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Type
    document_type = db.Column(db.String(100), nullable=False)
    # contract, waiver, agreement, consent_form, terms_of_service,
    # privacy_policy, nda, service_agreement, liability_release
    
    # Content
    content = db.Column(db.Text, nullable=False)
    # Rich text or HTML content
    
    # Version
    version = db.Column(db.String(50), default='1.0')
    is_current_version = db.Column(db.Boolean, default=True)
    parent_document_id = db.Column(db.Integer, db.ForeignKey('documents.id'))
    
    # Template Variables
    has_variables = db.Column(db.Boolean, default=False)
    variables = db.Column(db.JSON, default=[])
    # [{"key": "client_name", "label": "Client Name", "type": "text"}]
    
    # Signature Requirements
    requires_signature = db.Column(db.Boolean, default=True)
    signature_placement = db.Column(db.String(50), default='bottom')
    # bottom, top, custom
    
    # PDF
    pdf_url = db.Column(db.String(500))
    
    # Legal
    effective_date = db.Column(db.Date)
    expiry_date = db.Column(db.Date)
    
    jurisdiction = db.Column(db.String(255))  # State/Country
    
    # Usage
    is_mandatory = db.Column(db.Boolean, default=False)
    applies_to = db.Column(db.String(50), default='all_clients')
    # all_clients, new_clients, specific_services
    
    # Stats
    total_signed = db.Column(db.Integer, default=0)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_template = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='documents')
    parent_document = db.relationship('Document', remote_side=[id], backref='versions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'title': self.title,
            'description': self.description,
            'type': self.document_type,
            'content': self.content,
            'version': {
                'number': self.version,
                'is_current': self.is_current_version,
                'parent_id': self.parent_document_id
            },
            'variables': {
                'has': self.has_variables,
                'list': self.variables
            },
            'signature': {
                'required': self.requires_signature,
                'placement': self.signature_placement
            },
            'pdf_url': self.pdf_url,
            'legal': {
                'effective_date': self.effective_date.isoformat() if self.effective_date else None,
                'expiry_date': self.expiry_date.isoformat() if self.expiry_date else None,
                'jurisdiction': self.jurisdiction
            },
            'usage': {
                'mandatory': self.is_mandatory,
                'applies_to': self.applies_to
            },
            'stats': {
                'total_signed': self.total_signed
            },
            'is_active': self.is_active,
            'is_template': self.is_template
        }


class DocumentSigning(db.Model):
    """Track document signing by clients"""
    __tablename__ = 'document_signings'
    
    id = db.Column(db.Integer, primary_key=True)
    document_id = db.Column(db.Integer, db.ForeignKey('documents.id'), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Signature
    signature_id = db.Column(db.Integer, db.ForeignKey('signatures.id'), nullable=False)
    
    # Document Version Signed
    document_version = db.Column(db.String(50))
    
    # Personalized Content
    personalized_content = db.Column(db.Text)
    # Document with variables filled in
    
    # Status
    status = db.Column(db.String(50), default='signed')
    # pending, signed, voided, expired
    
    # Timestamps
    sent_at = db.Column(db.DateTime)
    viewed_at = db.Column(db.DateTime)
    signed_at = db.Column(db.DateTime)
    expires_at = db.Column(db.DateTime)
    
    # Reminders
    reminder_count = db.Column(db.Integer, default=0)
    last_reminder_sent = db.Column(db.DateTime)
    
    # Relationships
    document = db.relationship('Document', backref='signings')
    user = db.relationship('User', backref='document_signings')
    signature = db.relationship('Signature', backref='document_signing')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('document_id', 'user_id', name='uq_document_user'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'document_id': self.document_id,
            'user_id': self.user_id,
            'signature_id': self.signature_id,
            'document_version': self.document_version,
            'personalized_content': self.personalized_content,
            'status': self.status,
            'timeline': {
                'sent': self.sent_at.isoformat() if self.sent_at else None,
                'viewed': self.viewed_at.isoformat() if self.viewed_at else None,
                'signed': self.signed_at.isoformat() if self.signed_at else None,
                'expires': self.expires_at.isoformat() if self.expires_at else None
            },
            'reminders': {
                'count': self.reminder_count,
                'last_sent': self.last_reminder_sent.isoformat() if self.last_reminder_sent else None
            }
        }
