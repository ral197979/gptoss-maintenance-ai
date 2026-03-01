"""
Assignment System Models - v6.8.0
Homework tracking and submission management
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class Assignment(db.Model):
    """Assignments/homework between sessions"""
    __tablename__ = 'assignments'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    
    # Assignment Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    instructions = db.Column(db.Text)
    
    # Type & Category
    assignment_type = db.Column(db.String(50), default='general')  # reading, practice, exercise, project
    category = db.Column(db.String(100))  # Category/subject
    
    # Scoring
    points_possible = db.Column(db.Integer)
    grading_rubric = db.Column(JSON)  # Rubric criteria
    
    # Dates
    assigned_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    due_date = db.Column(db.DateTime, index=True)
    
    # Status
    status = db.Column(db.String(50), default='assigned')  # assigned, submitted, graded, late
    is_required = db.Column(db.Boolean, default=True)
    allow_late_submission = db.Column(db.Boolean, default=True)
    
    # Attachments
    attachment_ids = db.Column(JSON, default=[])  # List of SharedFile IDs
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='assignments_given')
    client = db.relationship('User', foreign_keys=[client_id], backref='assignments_received')
    booking = db.relationship('Booking', backref='assignments')
    
    def to_dict(self):
        from app.models.file_sharing_models import SharedFile
        
        # Get attachments
        attachments = []
        if self.attachment_ids:
            for file_id in self.attachment_ids:
                file = SharedFile.query.get(file_id)
                if file:
                    attachments.append(file.to_dict())
        
        # Get submission
        submission = AssignmentSubmission.query.filter_by(assignment_id=self.id).first()
        
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'booking_id': self.booking_id,
            'title': self.title,
            'description': self.description,
            'instructions': self.instructions,
            'assignment_type': self.assignment_type,
            'category': self.category,
            'scoring': {
                'points_possible': self.points_possible,
                'grading_rubric': self.grading_rubric
            },
            'dates': {
                'assigned_at': self.assigned_at.isoformat() if self.assigned_at else None,
                'due_date': self.due_date.isoformat() if self.due_date else None,
                'is_overdue': datetime.utcnow() > self.due_date if self.due_date else False
            },
            'status': self.status,
            'is_required': self.is_required,
            'allow_late_submission': self.allow_late_submission,
            'attachments': attachments,
            'submission': submission.to_dict() if submission else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class AssignmentSubmission(db.Model):
    """Client submissions for assignments"""
    __tablename__ = 'assignment_submissions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    assignment_id = db.Column(db.Integer, db.ForeignKey('assignments.id'), nullable=False, unique=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Submission Content
    submission_text = db.Column(db.Text)
    submission_files = db.Column(JSON, default=[])  # List of SharedFile IDs
    submission_notes = db.Column(db.Text)
    
    # Status
    status = db.Column(db.String(50), default='draft')  # draft, submitted, graded, returned
    is_late = db.Column(db.Boolean, default=False)
    
    # Grading
    points_earned = db.Column(db.Integer)
    grade = db.Column(db.String(10))  # A, B, C or numeric
    feedback = db.Column(db.Text)
    coach_notes = db.Column(db.Text)
    
    # Attempts
    attempt_number = db.Column(db.Integer, default=1)
    resubmission_allowed = db.Column(db.Boolean, default=False)
    
    # Timestamps
    submitted_at = db.Column(db.DateTime, index=True)
    graded_at = db.Column(db.DateTime)
    returned_at = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    assignment = db.relationship('Assignment', backref=db.backref('submission', uselist=False))
    client = db.relationship('User', backref='assignment_submissions')
    
    def to_dict(self):
        from app.models.file_sharing_models import SharedFile
        
        # Get submission files
        files = []
        if self.submission_files:
            for file_id in self.submission_files:
                file = SharedFile.query.get(file_id)
                if file:
                    files.append(file.to_dict())
        
        return {
            'id': self.id,
            'assignment_id': self.assignment_id,
            'client_id': self.client_id,
            'submission': {
                'text': self.submission_text,
                'files': files,
                'notes': self.submission_notes
            },
            'status': self.status,
            'is_late': self.is_late,
            'grading': {
                'points_earned': self.points_earned,
                'grade': self.grade,
                'feedback': self.feedback,
                'coach_notes': self.coach_notes
            },
            'attempt_number': self.attempt_number,
            'resubmission_allowed': self.resubmission_allowed,
            'timestamps': {
                'submitted_at': self.submitted_at.isoformat() if self.submitted_at else None,
                'graded_at': self.graded_at.isoformat() if self.graded_at else None,
                'returned_at': self.returned_at.isoformat() if self.returned_at else None
            }
        }


class AssignmentTemplate(db.Model):
    """Reusable assignment templates"""
    __tablename__ = 'assignment_templates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    creator_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Template Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    category = db.Column(db.String(100))
    
    # Template Content
    title_template = db.Column(db.String(255))
    description_template = db.Column(db.Text)
    instructions_template = db.Column(db.Text)
    
    # Default Settings
    default_points = db.Column(db.Integer)
    default_duration_days = db.Column(db.Integer)  # Days until due
    grading_rubric = db.Column(JSON)
    
    # Visibility
    is_public = db.Column(db.Boolean, default=False)
    use_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    creator = db.relationship('User', backref='assignment_templates')
    
    def to_dict(self):
        return {
            'id': self.id,
            'creator_id': self.creator_id,
            'name': self.name,
            'description': self.description,
            'category': self.category,
            'template': {
                'title': self.title_template,
                'description': self.description_template,
                'instructions': self.instructions_template
            },
            'defaults': {
                'points': self.default_points,
                'duration_days': self.default_duration_days,
                'grading_rubric': self.grading_rubric
            },
            'is_public': self.is_public,
            'use_count': self.use_count,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
