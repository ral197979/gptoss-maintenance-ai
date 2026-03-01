"""
Progress Assessment Models - v6.8.0 Phase 2
Custom evaluation forms, scoring rubrics, and progress tracking
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class AssessmentForm(db.Model):
    """Custom evaluation/assessment forms"""
    __tablename__ = 'assessment_forms'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Form Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    category = db.Column(db.String(100))  # skill, progress, goal, fitness, etc.
    
    # Form Structure (JSON array of questions)
    questions = db.Column(JSON, nullable=False)
    # Example: [
    #   {
    #     "id": 1,
    #     "type": "rating",  # rating, text, multiple_choice, numeric, scale
    #     "question": "Rate technique",
    #     "options": [1,2,3,4,5],
    #     "required": true
    #   }
    # ]
    
    # Scoring
    scoring_type = db.Column(db.String(50), default='points')  # points, percentage, pass_fail
    total_points = db.Column(db.Integer)
    passing_score = db.Column(db.Integer)
    
    # Frequency
    recommended_frequency = db.Column(db.String(50))  # weekly, monthly, milestone, custom
    
    # Visibility
    is_template = db.Column(db.Boolean, default=False)
    is_public = db.Column(db.Boolean, default=False)
    
    # Usage Stats
    use_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='assessment_forms')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'title': self.title,
            'description': self.description,
            'category': self.category,
            'questions': self.questions,
            'scoring': {
                'type': self.scoring_type,
                'total_points': self.total_points,
                'passing_score': self.passing_score
            },
            'recommended_frequency': self.recommended_frequency,
            'is_template': self.is_template,
            'is_public': self.is_public,
            'use_count': self.use_count,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class Assessment(db.Model):
    """Individual assessment/evaluation instances"""
    __tablename__ = 'assessments'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    form_id = db.Column(db.Integer, db.ForeignKey('assessment_forms.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    
    # Assessment Data
    title = db.Column(db.String(255))
    responses = db.Column(JSON, nullable=False)  # Array of answers
    # Example: [
    #   {"question_id": 1, "answer": 4, "note": "Improved"},
    #   {"question_id": 2, "answer": "Good form", "note": ""}
    # ]
    
    # Scoring
    score = db.Column(db.Integer)
    max_score = db.Column(db.Integer)
    percentage = db.Column(db.Float)
    passed = db.Column(db.Boolean)
    
    # Notes
    coach_notes = db.Column(db.Text)
    client_notes = db.Column(db.Text)
    
    # Status
    status = db.Column(db.String(50), default='draft')  # draft, completed, reviewed
    
    # Comparison
    previous_assessment_id = db.Column(db.Integer, db.ForeignKey('assessments.id'))
    improvement_percentage = db.Column(db.Float)
    
    # Timestamps
    assessed_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    completed_at = db.Column(db.DateTime)
    
    # Relationships
    form = db.relationship('AssessmentForm', backref='assessments')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='assessments_given')
    client = db.relationship('User', foreign_keys=[client_id], backref='assessments_received')
    booking = db.relationship('Booking', backref='assessments')
    previous_assessment = db.relationship('Assessment', remote_side=[id], backref='next_assessments')
    
    def to_dict(self):
        return {
            'id': self.id,
            'form_id': self.form_id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'booking_id': self.booking_id,
            'title': self.title,
            'responses': self.responses,
            'scoring': {
                'score': self.score,
                'max_score': self.max_score,
                'percentage': self.percentage,
                'passed': self.passed
            },
            'notes': {
                'coach': self.coach_notes,
                'client': self.client_notes
            },
            'status': self.status,
            'comparison': {
                'previous_assessment_id': self.previous_assessment_id,
                'improvement_percentage': self.improvement_percentage
            },
            'assessed_at': self.assessed_at.isoformat() if self.assessed_at else None,
            'completed_at': self.completed_at.isoformat() if self.completed_at else None
        }


class Goal(db.Model):
    """Client goals tracked over time"""
    __tablename__ = 'goals'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Goal Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    category = db.Column(db.String(100))
    
    # SMART Goals
    is_specific = db.Column(db.Boolean, default=True)
    is_measurable = db.Column(db.Boolean, default=True)
    measurement_unit = db.Column(db.String(50))  # kg, km, hours, etc.
    
    # Targets
    target_value = db.Column(db.Float)
    current_value = db.Column(db.Float)
    starting_value = db.Column(db.Float)
    
    # Dates
    start_date = db.Column(db.DateTime, default=datetime.utcnow)
    target_date = db.Column(db.DateTime)
    achieved_date = db.Column(db.DateTime)
    
    # Status
    status = db.Column(db.String(50), default='active')  # active, achieved, abandoned, revised
    progress_percentage = db.Column(db.Float, default=0)
    
    # Milestones
    milestones = db.Column(JSON, default=[])
    # Example: [
    #   {"title": "Milestone 1", "value": 50, "date": "2026-02-01", "achieved": true},
    #   {"title": "Milestone 2", "value": 75, "date": "2026-03-01", "achieved": false}
    # ]
    
    # Related Assessments
    linked_assessment_form_id = db.Column(db.Integer, db.ForeignKey('assessment_forms.id'))
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='goals_as_coach')
    client = db.relationship('User', foreign_keys=[client_id], backref='goals_as_client')
    linked_form = db.relationship('AssessmentForm', backref='linked_goals')
    
    def to_dict(self):
        # Calculate progress if measurable
        progress = 0
        if self.is_measurable and self.target_value and self.starting_value:
            total_change = self.target_value - self.starting_value
            current_change = (self.current_value or self.starting_value) - self.starting_value
            if total_change != 0:
                progress = (current_change / total_change) * 100
                progress = max(0, min(100, progress))  # Clamp to 0-100
        
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'title': self.title,
            'description': self.description,
            'category': self.category,
            'smart': {
                'is_specific': self.is_specific,
                'is_measurable': self.is_measurable,
                'measurement_unit': self.measurement_unit
            },
            'metrics': {
                'target_value': self.target_value,
                'current_value': self.current_value,
                'starting_value': self.starting_value,
                'progress_percentage': round(progress, 1)
            },
            'dates': {
                'start_date': self.start_date.isoformat() if self.start_date else None,
                'target_date': self.target_date.isoformat() if self.target_date else None,
                'achieved_date': self.achieved_date.isoformat() if self.achieved_date else None
            },
            'status': self.status,
            'milestones': self.milestones,
            'linked_assessment_form_id': self.linked_assessment_form_id,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class ProgressNote(db.Model):
    """Progress notes and observations"""
    __tablename__ = 'progress_notes'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    goal_id = db.Column(db.Integer, db.ForeignKey('goals.id'))
    
    # Note Content
    note = db.Column(db.Text, nullable=False)
    note_type = db.Column(db.String(50), default='observation')  # observation, improvement, setback, achievement
    
    # Tags
    tags = db.Column(JSON, default=[])
    
    # Visibility
    visible_to_client = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='progress_notes_created')
    client = db.relationship('User', foreign_keys=[client_id], backref='progress_notes_received')
    booking = db.relationship('Booking', backref='progress_notes')
    goal = db.relationship('Goal', backref='progress_notes')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'booking_id': self.booking_id,
            'goal_id': self.goal_id,
            'note': self.note,
            'note_type': self.note_type,
            'tags': self.tags,
            'visible_to_client': self.visible_to_client,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
