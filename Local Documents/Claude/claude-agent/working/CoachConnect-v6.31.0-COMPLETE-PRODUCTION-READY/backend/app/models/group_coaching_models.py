"""
Group Coaching Models - v6.12.0
Group sessions, programs, challenges, and participant management
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class GroupSession(db.Model):
    """Group coaching sessions"""
    __tablename__ = 'group_sessions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    community_id = db.Column(db.Integer, db.ForeignKey('communities.id'))
    
    # Session Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    session_type = db.Column(db.String(50))  # workshop, training, Q&A, accountability
    
    # Schedule
    scheduled_at = db.Column(db.DateTime, nullable=False, index=True)
    duration_minutes = db.Column(db.Integer, default=60)
    timezone = db.Column(db.String(50), default='UTC')
    
    # Capacity
    max_participants = db.Column(db.Integer, default=50)
    current_participants = db.Column(db.Integer, default=0)
    waitlist_count = db.Column(db.Integer, default=0)
    
    # Pricing
    price = db.Column(db.Float, default=0)
    currency = db.Column(db.String(3), default='USD')
    
    # Meeting Info
    meeting_url = db.Column(db.String(500))
    meeting_id = db.Column(db.String(255))
    meeting_password = db.Column(db.String(255))
    
    # Recording
    is_recorded = db.Column(db.Boolean, default=False)
    recording_url = db.Column(db.String(500))
    recording_available_until = db.Column(db.DateTime)
    
    # Breakout Rooms
    has_breakout_rooms = db.Column(db.Boolean, default=False)
    breakout_room_config = db.Column(JSON, default={})
    
    # Status
    status = db.Column(db.String(50), default='scheduled')  # scheduled, in_progress, completed, cancelled
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='group_sessions')
    community = db.relationship('Community', backref='group_sessions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'community_id': self.community_id,
            'title': self.title,
            'description': self.description,
            'session_type': self.session_type,
            'schedule': {
                'start': self.scheduled_at.isoformat() if self.scheduled_at else None,
                'duration_minutes': self.duration_minutes,
                'timezone': self.timezone
            },
            'capacity': {
                'max': self.max_participants,
                'current': self.current_participants,
                'waitlist': self.waitlist_count
            },
            'pricing': {
                'price': self.price,
                'currency': self.currency
            },
            'meeting': {
                'url': self.meeting_url,
                'id': self.meeting_id
            },
            'recording': {
                'enabled': self.is_recorded,
                'url': self.recording_url,
                'available_until': self.recording_available_until.isoformat() if self.recording_available_until else None
            },
            'breakout_rooms': {
                'enabled': self.has_breakout_rooms,
                'config': self.breakout_room_config
            },
            'status': self.status,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class GroupSessionParticipant(db.Model):
    """Participants in group sessions"""
    __tablename__ = 'group_session_participants'
    
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey('group_sessions.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Registration
    registration_status = db.Column(db.String(50), default='registered')  # registered, waitlist, cancelled
    
    # Attendance
    attended = db.Column(db.Boolean, default=False)
    joined_at = db.Column(db.DateTime)
    left_at = db.Column(db.DateTime)
    attendance_duration_minutes = db.Column(db.Integer)
    
    # Breakout Room
    breakout_room_id = db.Column(db.String(100))
    
    # Payment
    payment_status = db.Column(db.String(50))  # pending, completed, refunded
    amount_paid = db.Column(db.Float)
    
    # Timestamps
    registered_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    session = db.relationship('GroupSession', backref='participants')
    user = db.relationship('User', backref='group_session_participations')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('session_id', 'user_id', name='uq_session_user'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'session_id': self.session_id,
            'user_id': self.user_id,
            'registration_status': self.registration_status,
            'attendance': {
                'attended': self.attended,
                'joined_at': self.joined_at.isoformat() if self.joined_at else None,
                'left_at': self.left_at.isoformat() if self.left_at else None,
                'duration_minutes': self.attendance_duration_minutes
            },
            'breakout_room_id': self.breakout_room_id,
            'payment': {
                'status': self.payment_status,
                'amount': self.amount_paid
            },
            'registered_at': self.registered_at.isoformat() if self.registered_at else None
        }


class GroupProgram(db.Model):
    """Structured group coaching programs"""
    __tablename__ = 'group_programs'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    community_id = db.Column(db.Integer, db.ForeignKey('communities.id'))
    
    # Program Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    program_type = db.Column(db.String(50))  # challenge, course, transformation
    
    # Duration
    start_date = db.Column(db.Date, nullable=False)
    end_date = db.Column(db.Date, nullable=False)
    duration_weeks = db.Column(db.Integer)
    
    # Structure
    milestone_count = db.Column(db.Integer, default=0)
    session_count = db.Column(db.Integer, default=0)
    
    # Enrollment
    max_participants = db.Column(db.Integer)
    current_participants = db.Column(db.Integer, default=0)
    enrollment_deadline = db.Column(db.Date)
    
    # Pricing
    price = db.Column(db.Float, default=0)
    currency = db.Column(db.String(3), default='USD')
    payment_plan_available = db.Column(db.Boolean, default=False)
    
    # Content
    syllabus = db.Column(JSON, default=[])
    resources = db.Column(JSON, default=[])
    
    # Gamification
    has_leaderboard = db.Column(db.Boolean, default=False)
    has_badges = db.Column(db.Boolean, default=False)
    
    # Status
    status = db.Column(db.String(50), default='draft')  # draft, enrolling, active, completed
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='group_programs')
    community = db.relationship('Community', backref='programs')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'community_id': self.community_id,
            'name': self.name,
            'description': self.description,
            'program_type': self.program_type,
            'schedule': {
                'start_date': self.start_date.isoformat() if self.start_date else None,
                'end_date': self.end_date.isoformat() if self.end_date else None,
                'duration_weeks': self.duration_weeks
            },
            'structure': {
                'milestones': self.milestone_count,
                'sessions': self.session_count
            },
            'enrollment': {
                'max': self.max_participants,
                'current': self.current_participants,
                'deadline': self.enrollment_deadline.isoformat() if self.enrollment_deadline else None
            },
            'pricing': {
                'price': self.price,
                'currency': self.currency,
                'payment_plan': self.payment_plan_available
            },
            'syllabus': self.syllabus,
            'resources': self.resources,
            'gamification': {
                'leaderboard': self.has_leaderboard,
                'badges': self.has_badges
            },
            'status': self.status,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class ProgramEnrollment(db.Model):
    """Program enrollments"""
    __tablename__ = 'program_enrollments'
    
    id = db.Column(db.Integer, primary_key=True)
    program_id = db.Column(db.Integer, db.ForeignKey('group_programs.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Progress
    progress_percentage = db.Column(db.Float, default=0)
    milestones_completed = db.Column(db.Integer, default=0)
    sessions_attended = db.Column(db.Integer, default=0)
    
    # Performance
    points_earned = db.Column(db.Integer, default=0)
    rank = db.Column(db.Integer)
    
    # Payment
    payment_status = db.Column(db.String(50))  # pending, completed, refunded
    amount_paid = db.Column(db.Float)
    
    # Status
    status = db.Column(db.String(50), default='active')  # active, completed, dropped, suspended
    completion_date = db.Column(db.Date)
    
    # Certificate
    certificate_issued = db.Column(db.Boolean, default=False)
    certificate_url = db.Column(db.String(500))
    
    # Timestamps
    enrolled_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    program = db.relationship('GroupProgram', backref='enrollments')
    user = db.relationship('User', backref='program_enrollments')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('program_id', 'user_id', name='uq_program_user'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'program_id': self.program_id,
            'user_id': self.user_id,
            'progress': {
                'percentage': self.progress_percentage,
                'milestones_completed': self.milestones_completed,
                'sessions_attended': self.sessions_attended
            },
            'performance': {
                'points': self.points_earned,
                'rank': self.rank
            },
            'payment': {
                'status': self.payment_status,
                'amount': self.amount_paid
            },
            'status': self.status,
            'completion_date': self.completion_date.isoformat() if self.completion_date else None,
            'certificate': {
                'issued': self.certificate_issued,
                'url': self.certificate_url
            },
            'enrolled_at': self.enrolled_at.isoformat() if self.enrolled_at else None
        }


class ProgramMilestone(db.Model):
    """Milestones within group programs"""
    __tablename__ = 'program_milestones'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    program_id = db.Column(db.Integer, db.ForeignKey('group_programs.id'), nullable=False)
    
    # Milestone Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    milestone_order = db.Column(db.Integer, nullable=False)
    
    # Target
    target_date = db.Column(db.Date)
    points_value = db.Column(db.Integer, default=0)
    
    # Requirements
    requirements = db.Column(JSON, default=[])
    
    # Completion
    completion_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    program = db.relationship('GroupProgram', backref='milestones')
    
    def to_dict(self):
        return {
            'id': self.id,
            'program_id': self.program_id,
            'title': self.title,
            'description': self.description,
            'order': self.milestone_order,
            'target_date': self.target_date.isoformat() if self.target_date else None,
            'points_value': self.points_value,
            'requirements': self.requirements,
            'completion_count': self.completion_count,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
