"""
Enterprise Compliance & Audit Models - v6.16.0
Audit logs, compliance, data retention, and security
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class AuditLog(db.Model):
    """Comprehensive audit trail"""
    __tablename__ = 'audit_logs'
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False)
    
    # Actor
    actor_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    actor_type = db.Column(db.String(50))  # user, system, api_key, sso
    actor_email = db.Column(db.String(255))
    actor_role = db.Column(db.String(50))
    
    # Action
    action = db.Column(db.String(100), nullable=False, index=True)
    # user.created, user.deleted, booking.created, settings.updated, data.exported
    
    action_category = db.Column(db.String(50))  # authentication, data_access, configuration, admin
    
    # Target
    target_type = db.Column(db.String(50))  # user, booking, organization, settings
    target_id = db.Column(db.Integer)
    target_identifier = db.Column(db.String(255))  # Email, name, etc for display
    
    # Details
    description = db.Column(db.Text)
    changes = db.Column(db.JSON, default={})
    # {"before": {"email": "old@example.com"}, "after": {"email": "new@example.com"}}
    
    extra_data = db.Column('metadata', db.JSON, default={})
    # Additional context
    
    # Request Info
    ip_address = db.Column(db.String(50))
    user_agent = db.Column(db.String(500))
    request_id = db.Column(db.String(100))
    
    # Result
    status = db.Column(db.String(50))  # success, failure, partial
    error_message = db.Column(db.Text)
    
    # Security
    risk_level = db.Column(db.String(50))  # low, medium, high, critical
    flagged_for_review = db.Column(db.Boolean, default=False)
    
    # Timestamp
    occurred_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False, index=True)
    
    # Relationships
    organization = db.relationship('Organization', backref='audit_logs')
    actor = db.relationship('User', backref='audit_actions')
    
    # Indexes
    __table_args__ = (
        db.Index('idx_audit_org_time', 'organization_id', 'occurred_at'),
        db.Index('idx_audit_action', 'action', 'occurred_at'),
        db.Index('idx_audit_actor', 'actor_id', 'occurred_at'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'actor': {
                'id': self.actor_id,
                'type': self.actor_type,
                'email': self.actor_email,
                'role': self.actor_role
            },
            'action': {
                'name': self.action,
                'category': self.action_category,
                'description': self.description
            },
            'target': {
                'type': self.target_type,
                'id': self.target_id,
                'identifier': self.target_identifier
            },
            'changes': self.changes,
            'metadata': self.extra_data,
            'request': {
                'ip': self.ip_address,
                'user_agent': self.user_agent,
                'request_id': self.request_id
            },
            'result': {
                'status': self.status,
                'error': self.error_message
            },
            'security': {
                'risk_level': self.risk_level,
                'flagged': self.flagged_for_review
            },
            'occurred_at': self.occurred_at.isoformat() if self.occurred_at else None
        }


class DataRetentionPolicy(db.Model):
    """Data retention and deletion policies"""
    __tablename__ = 'data_retention_policies'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False)
    
    # Data Type
    data_type = db.Column(db.String(100), nullable=False)
    # bookings, messages, recordings, files, audit_logs, user_data
    
    # Retention
    retention_days = db.Column(db.Integer, nullable=False)
    
    # Action
    retention_action = db.Column(db.String(50), default='delete')  # delete, archive, anonymize
    
    # Archive Location (if archiving)
    archive_location = db.Column(db.String(500))  # S3 bucket, etc
    
    # Conditions
    applies_to = db.Column(db.JSON, default={})
    # {"user_types": ["inactive"], "status": ["completed", "cancelled"]}
    
    # Schedule
    cleanup_frequency = db.Column(db.String(50), default='daily')  # daily, weekly, monthly
    last_cleanup_at = db.Column(db.DateTime)
    next_cleanup_at = db.Column(db.DateTime)
    
    # Stats
    items_processed = db.Column(db.Integer, default=0)
    items_deleted = db.Column(db.Integer, default=0)
    items_archived = db.Column(db.Integer, default=0)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    organization = db.relationship('Organization', backref='retention_policies')
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'data_type': self.data_type,
            'retention': {
                'days': self.retention_days,
                'action': self.retention_action,
                'archive_location': self.archive_location
            },
            'applies_to': self.applies_to,
            'schedule': {
                'frequency': self.cleanup_frequency,
                'last_cleanup': self.last_cleanup_at.isoformat() if self.last_cleanup_at else None,
                'next_cleanup': self.next_cleanup_at.isoformat() if self.next_cleanup_at else None
            },
            'stats': {
                'processed': self.items_processed,
                'deleted': self.items_deleted,
                'archived': self.items_archived
            },
            'is_active': self.is_active
        }


class DataExportRequest(db.Model):
    """Data export requests (GDPR, compliance)"""
    __tablename__ = 'data_export_requests'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False)
    requested_by_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Request Info
    export_type = db.Column(db.String(50), nullable=False)
    # full_organization, user_data, audit_logs, compliance_report
    
    # Scope
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))  # If user-specific
    date_range_start = db.Column(db.Date)
    date_range_end = db.Column(db.Date)
    
    # Filters
    data_types = db.Column(db.JSON, default=[])
    # ["bookings", "messages", "files", "audit_logs"]
    
    include_deleted = db.Column(db.Boolean, default=False)
    
    # Format
    export_format = db.Column(db.String(50), default='json')  # json, csv, pdf
    
    # Processing
    status = db.Column(db.String(50), default='pending')
    # pending, processing, completed, failed, expired
    
    progress_percentage = db.Column(db.Integer, default=0)
    
    # Result
    file_url = db.Column(db.String(500))
    file_size_bytes = db.Column(db.Integer)
    file_expires_at = db.Column(db.DateTime)  # Temporary download link
    
    error_message = db.Column(db.Text)
    
    # Security
    encryption_enabled = db.Column(db.Boolean, default=True)
    password_protected = db.Column(db.Boolean, default=False)
    
    # Timestamps
    requested_at = db.Column(db.DateTime, default=datetime.utcnow)
    started_at = db.Column(db.DateTime)
    completed_at = db.Column(db.DateTime)
    downloaded_at = db.Column(db.DateTime)
    
    # Relationships
    organization = db.relationship('Organization', backref='export_requests')
    requested_by = db.relationship('User', foreign_keys=[requested_by_id], backref='requested_exports')
    user = db.relationship('User', foreign_keys=[user_id], backref='data_exports')
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'requested_by_id': self.requested_by_id,
            'export_type': self.export_type,
            'scope': {
                'user_id': self.user_id,
                'date_range_start': self.date_range_start.isoformat() if self.date_range_start else None,
                'date_range_end': self.date_range_end.isoformat() if self.date_range_end else None,
                'data_types': self.data_types,
                'include_deleted': self.include_deleted
            },
            'format': self.export_format,
            'status': self.status,
            'progress': self.progress_percentage,
            'result': {
                'file_url': self.file_url,
                'file_size_bytes': self.file_size_bytes,
                'expires_at': self.file_expires_at.isoformat() if self.file_expires_at else None
            },
            'security': {
                'encrypted': self.encryption_enabled,
                'password_protected': self.password_protected
            },
            'timestamps': {
                'requested': self.requested_at.isoformat() if self.requested_at else None,
                'started': self.started_at.isoformat() if self.started_at else None,
                'completed': self.completed_at.isoformat() if self.completed_at else None,
                'downloaded': self.downloaded_at.isoformat() if self.downloaded_at else None
            }
        }


class ComplianceReport(db.Model):
    """Compliance reports (SOC 2, HIPAA, GDPR, etc)"""
    __tablename__ = 'compliance_reports'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False)
    
    # Report Info
    report_type = db.Column(db.String(50), nullable=False)
    # soc2, hipaa, gdpr, iso27001, pci_dss
    
    report_name = db.Column(db.String(255))
    
    # Period
    period_start = db.Column(db.Date, nullable=False)
    period_end = db.Column(db.Date, nullable=False)
    
    # Status
    status = db.Column(db.String(50), default='draft')
    # draft, in_review, approved, published
    
    # Results
    compliance_score = db.Column(db.Float)  # 0-100
    
    findings = db.Column(db.JSON, default=[])
    # [{"category": "access_control", "status": "compliant", "evidence": "..."}]
    
    issues = db.Column(db.JSON, default=[])
    # [{"severity": "high", "description": "...", "remediation": "..."}]
    
    recommendations = db.Column(db.JSON, default=[])
    
    # Document
    report_url = db.Column(db.String(500))
    certificate_url = db.Column(db.String(500))
    
    # Review
    reviewed_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    reviewed_at = db.Column(db.DateTime)
    
    # Timestamps
    generated_at = db.Column(db.DateTime, default=datetime.utcnow)
    published_at = db.Column(db.DateTime)
    
    # Relationships
    organization = db.relationship('Organization', backref='compliance_reports')
    reviewed_by = db.relationship('User', backref='reviewed_compliance_reports')
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'report_type': self.report_type,
            'report_name': self.report_name,
            'period': {
                'start': self.period_start.isoformat() if self.period_start else None,
                'end': self.period_end.isoformat() if self.period_end else None
            },
            'status': self.status,
            'results': {
                'compliance_score': self.compliance_score,
                'findings_count': len(self.findings),
                'issues_count': len(self.issues)
            },
            'findings': self.findings,
            'issues': self.issues,
            'recommendations': self.recommendations,
            'documents': {
                'report_url': self.report_url,
                'certificate_url': self.certificate_url
            },
            'review': {
                'reviewed_by_id': self.reviewed_by_id,
                'reviewed_at': self.reviewed_at.isoformat() if self.reviewed_at else None
            },
            'generated_at': self.generated_at.isoformat() if self.generated_at else None,
            'published_at': self.published_at.isoformat() if self.published_at else None
        }


class PrivacyControl(db.Model):
    """Privacy controls and user consent"""
    __tablename__ = 'privacy_controls'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('organizations.id'), nullable=False, unique=True)
    
    # Data Collection
    collect_analytics = db.Column(db.Boolean, default=True)
    collect_usage_data = db.Column(db.Boolean, default=True)
    collect_performance_data = db.Column(db.Boolean, default=True)
    
    # Data Sharing
    share_with_partners = db.Column(db.Boolean, default=False)
    share_for_marketing = db.Column(db.Boolean, default=False)
    
    # Cookie Policy
    essential_cookies = db.Column(db.Boolean, default=True)  # Always on
    analytics_cookies = db.Column(db.Boolean, default=True)
    marketing_cookies = db.Column(db.Boolean, default=False)
    
    # User Rights
    allow_data_export = db.Column(db.Boolean, default=True)
    allow_data_deletion = db.Column(db.Boolean, default=True)
    allow_data_portability = db.Column(db.Boolean, default=True)
    
    # Consent
    consent_required_for_analytics = db.Column(db.Boolean, default=False)
    consent_required_for_marketing = db.Column(db.Boolean, default=True)
    
    # GDPR
    gdpr_compliant = db.Column(db.Boolean, default=True)
    gdpr_representative_email = db.Column(db.String(255))
    
    # CCPA
    ccpa_compliant = db.Column(db.Boolean, default=False)
    do_not_sell_enabled = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    organization = db.relationship('Organization', backref='privacy_controls')
    
    def to_dict(self):
        return {
            'id': self.id,
            'organization_id': self.organization_id,
            'data_collection': {
                'analytics': self.collect_analytics,
                'usage': self.collect_usage_data,
                'performance': self.collect_performance_data
            },
            'data_sharing': {
                'partners': self.share_with_partners,
                'marketing': self.share_for_marketing
            },
            'cookies': {
                'essential': self.essential_cookies,
                'analytics': self.analytics_cookies,
                'marketing': self.marketing_cookies
            },
            'user_rights': {
                'export': self.allow_data_export,
                'deletion': self.allow_data_deletion,
                'portability': self.allow_data_portability
            },
            'consent': {
                'analytics_required': self.consent_required_for_analytics,
                'marketing_required': self.consent_required_for_marketing
            },
            'regulations': {
                'gdpr': {
                    'compliant': self.gdpr_compliant,
                    'representative_email': self.gdpr_representative_email
                },
                'ccpa': {
                    'compliant': self.ccpa_compliant,
                    'do_not_sell_enabled': self.do_not_sell_enabled
                }
            }
        }
