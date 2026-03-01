"""
Report Model - Content Reporting
CoachConnect v6.0.0

Database model for reporting inappropriate listings/content
"""

from app import db
from datetime import datetime


class Report(db.Model):
    """Content Reports"""
    
    __tablename__ = 'reports'
    
    id = db.Column(db.Integer, primary_key=True)
    tenant_id = db.Column(db.Integer, db.ForeignKey("tenants.id"), nullable=False, index=True)
    reporter_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # What is being reported
    report_type = db.Column(db.String(50), nullable=False)  # 'listing', 'user', 'message', 'review'
    listing_id = db.Column(db.Integer, db.ForeignKey('listings.id'), nullable=True)
    reported_user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True)
    message_id = db.Column(db.Integer, nullable=True)
    review_id = db.Column(db.Integer, nullable=True)
    
    # Report details
    reason = db.Column(db.String(100), nullable=False)  # 'spam', 'inappropriate', 'scam', 'offensive', 'other'
    description = db.Column(db.Text, nullable=False)
    evidence_urls = db.Column(db.JSON, default=list)  # Screenshots, links
    
    # Status
    status = db.Column(db.String(50), default='pending')  # 'pending', 'under_review', 'resolved', 'dismissed'
    resolution = db.Column(db.Text)
    resolved_by = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True)
    resolved_at = db.Column(db.DateTime)
    
    # Action taken
    action_taken = db.Column(db.String(100))  # 'content_removed', 'user_warned', 'user_suspended', 'no_action'
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    reporter = db.relationship('User', foreign_keys=[reporter_id], backref=db.backref('reports_made', lazy='dynamic'))
    reported_user = db.relationship('User', foreign_keys=[reported_user_id], backref=db.backref('reports_received', lazy='dynamic'))
    listing = db.relationship('Listing', backref=db.backref('reports', lazy='dynamic'))
    resolver = db.relationship('User', foreign_keys=[resolved_by])
    
    # Indexes
    __table_args__ = (
        db.Index('idx_status', 'status'),
        db.Index('idx_report_type', 'report_type'),
        db.Index('idx_listing', 'listing_id'),
        db.Index('idx_reported_user', 'reported_user_id'),
        {'extend_existing': True},
    )
    
    def __repr__(self):
        return f'<Report id={self.id} type={self.report_type} status={self.status}>'
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'reporter_id': self.reporter_id,
            'report_type': self.report_type,
            'listing_id': self.listing_id,
            'reported_user_id': self.reported_user_id,
            'reason': self.reason,
            'description': self.description,
            'evidence_urls': self.evidence_urls,
            'status': self.status,
            'resolution': self.resolution,
            'resolved_by': self.resolved_by,
            'resolved_at': self.resolved_at.isoformat() if self.resolved_at else None,
            'action_taken': self.action_taken,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }
