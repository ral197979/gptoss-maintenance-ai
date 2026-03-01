"""
Onboarding Workflows & Automation - v6.26.0
Automated client onboarding sequences and task management
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class OnboardingProgram(db.Model):
    """Onboarding workflow templates"""
    __tablename__ = 'onboarding_programs'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Program Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Type
    program_type = db.Column(db.String(100))
    # new_client, vip_client, group_program, specific_service
    
    # Duration
    duration_days = db.Column(db.Integer, default=7)
    
    # Steps Configuration
    steps = db.Column(db.JSON, default=[], nullable=False)
    # [
    #   {
    #     "step": 1,
    #     "day": 0,
    #     "type": "form",
    #     "form_id": 123,
    #     "title": "Complete Intake Form",
    #     "required": true
    #   },
    #   {
    #     "step": 2,
    #     "day": 0,
    #     "type": "document",
    #     "document_id": 45,
    #     "title": "Sign Liability Waiver",
    #     "required": true
    #   },
    #   {
    #     "step": 3,
    #     "day": 1,
    #     "type": "email",
    #     "template_id": 67,
    #     "title": "Welcome Email",
    #     "required": false
    #   },
    #   {
    #     "step": 4,
    #     "day": 2,
    #     "type": "task",
    #     "title": "Complete Health Assessment",
    #     "description": "Fill out the health questionnaire",
    #     "required": true
    #   },
    #   {
    #     "step": 5,
    #     "day": 3,
    #     "type": "appointment",
    #     "title": "Schedule First Session",
    #     "required": true
    #   },
    #   {
    #     "step": 6,
    #     "day": 7,
    #     "type": "payment",
    #     "title": "Set Up Auto-Billing",
    #     "required": true
    #   }
    # ]
    
    total_steps = db.Column(db.Integer, default=0)
    required_steps = db.Column(db.Integer, default=0)
    
    # Automation
    auto_start_on_signup = db.Column(db.Boolean, default=True)
    send_reminders = db.Column(db.Boolean, default=True)
    reminder_frequency_hours = db.Column(db.Integer, default=24)
    
    # Welcome Message
    welcome_message = db.Column(db.Text)
    welcome_video_url = db.Column(db.String(500))
    
    # Completion
    completion_message = db.Column(db.Text)
    completion_reward = db.Column(db.String(255))
    # "Free session", "Discount code", etc.
    
    trigger_action_on_completion = db.Column(db.Boolean, default=False)
    completion_actions = db.Column(db.JSON, default=[])
    # [{"action": "schedule_call", "params": {}}]
    
    # Stats
    total_started = db.Column(db.Integer, default=0)
    total_completed = db.Column(db.Integer, default=0)
    completion_rate = db.Column(db.Float)
    average_completion_days = db.Column(db.Float)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_template = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='onboarding_programs')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'type': self.program_type,
            'duration_days': self.duration_days,
            'steps': self.steps,
            'step_counts': {
                'total': self.total_steps,
                'required': self.required_steps
            },
            'automation': {
                'auto_start': self.auto_start_on_signup,
                'send_reminders': self.send_reminders,
                'reminder_frequency': self.reminder_frequency_hours
            },
            'welcome': {
                'message': self.welcome_message,
                'video_url': self.welcome_video_url
            },
            'completion': {
                'message': self.completion_message,
                'reward': self.completion_reward,
                'trigger_actions': self.trigger_action_on_completion,
                'actions': self.completion_actions
            },
            'stats': {
                'started': self.total_started,
                'completed': self.total_completed,
                'completion_rate': self.completion_rate,
                'avg_days': self.average_completion_days
            },
            'is_active': self.is_active,
            'is_template': self.is_template
        }


class OnboardingInstance(db.Model):
    """Individual client onboarding progress"""
    __tablename__ = 'onboarding_instances'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    program_id = db.Column(db.Integer, db.ForeignKey('onboarding_programs.id'), nullable=False, index=True)
    
    # Client
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Progress
    current_step = db.Column(db.Integer, default=1)
    steps_completed = db.Column(db.Integer, default=0)
    steps_total = db.Column(db.Integer)
    completion_percentage = db.Column(db.Float, default=0)
    
    # Status
    status = db.Column(db.String(50), default='in_progress')
    # not_started, in_progress, completed, stalled, cancelled
    
    is_completed = db.Column(db.Boolean, default=False)
    
    # Timing
    started_at = db.Column(db.DateTime, default=datetime.utcnow)
    completed_at = db.Column(db.DateTime)
    days_taken = db.Column(db.Integer)
    
    expected_completion_date = db.Column(db.Date)
    
    # Last Activity
    last_activity_at = db.Column(db.DateTime, default=datetime.utcnow)
    days_since_activity = db.Column(db.Integer, default=0)
    
    # Reminders
    total_reminders_sent = db.Column(db.Integer, default=0)
    last_reminder_sent_at = db.Column(db.DateTime)
    
    # Notes
    client_notes = db.Column(db.Text)
    coach_notes = db.Column(db.Text)
    
    # Relationships
    program = db.relationship('OnboardingProgram', backref='instances')
    client = db.relationship('User', foreign_keys=[client_id], backref='onboarding_instances')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coached_onboardings')
    
    def to_dict(self):
        return {
            'id': self.id,
            'program_id': self.program_id,
            'client_id': self.client_id,
            'coach_id': self.coach_id,
            'progress': {
                'current_step': self.current_step,
                'completed': self.steps_completed,
                'total': self.steps_total,
                'percentage': self.completion_percentage
            },
            'status': self.status,
            'is_completed': self.is_completed,
            'timing': {
                'started': self.started_at.isoformat() if self.started_at else None,
                'completed': self.completed_at.isoformat() if self.completed_at else None,
                'days_taken': self.days_taken,
                'expected_completion': self.expected_completion_date.isoformat() if self.expected_completion_date else None
            },
            'activity': {
                'last_activity': self.last_activity_at.isoformat() if self.last_activity_at else None,
                'days_since': self.days_since_activity
            },
            'reminders': {
                'total_sent': self.total_reminders_sent,
                'last_sent': self.last_reminder_sent_at.isoformat() if self.last_reminder_sent_at else None
            },
            'notes': {
                'client': self.client_notes,
                'coach': self.coach_notes
            }
        }


class OnboardingTask(db.Model):
    """Individual tasks within onboarding"""
    __tablename__ = 'onboarding_tasks'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    instance_id = db.Column(db.Integer, db.ForeignKey('onboarding_instances.id'), nullable=False, index=True)
    
    # Task Info
    task_type = db.Column(db.String(50), nullable=False)
    # form, document, email, task, appointment, payment, video, custom
    
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Order
    step_number = db.Column(db.Integer, nullable=False)
    day_offset = db.Column(db.Integer, default=0)  # Days from start
    
    # Requirements
    is_required = db.Column(db.Boolean, default=True)
    
    # Related Items
    form_id = db.Column(db.Integer, db.ForeignKey('form_templates.id'))
    document_id = db.Column(db.Integer, db.ForeignKey('documents.id'))
    
    # Instructions
    instructions = db.Column(db.Text)
    resources = db.Column(db.JSON, default=[])
    # [{"type": "video", "url": "...", "title": "How to complete this"}]
    
    # Status
    status = db.Column(db.String(50), default='pending')
    # pending, in_progress, completed, skipped, blocked
    
    is_completed = db.Column(db.Boolean, default=False)
    
    # Completion
    completed_at = db.Column(db.DateTime)
    completed_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Blocking
    blocks_next_task = db.Column(db.Boolean, default=False)
    
    # Due Date
    due_date = db.Column(db.Date)
    is_overdue = db.Column(db.Boolean, default=False)
    
    # Reminders
    reminder_sent = db.Column(db.Boolean, default=False)
    reminder_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    available_at = db.Column(db.DateTime)  # When it becomes available
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    instance = db.relationship('OnboardingInstance', backref='tasks')
    form = db.relationship('FormTemplate', backref='onboarding_tasks')
    document = db.relationship('Document', backref='onboarding_tasks')
    completed_by = db.relationship('User', backref='completed_onboarding_tasks')
    
    def to_dict(self):
        return {
            'id': self.id,
            'instance_id': self.instance_id,
            'type': self.task_type,
            'title': self.title,
            'description': self.description,
            'step_number': self.step_number,
            'day_offset': self.day_offset,
            'is_required': self.is_required,
            'related': {
                'form_id': self.form_id,
                'document_id': self.document_id
            },
            'instructions': self.instructions,
            'resources': self.resources,
            'status': self.status,
            'is_completed': self.is_completed,
            'completion': {
                'at': self.completed_at.isoformat() if self.completed_at else None,
                'by': self.completed_by_id
            },
            'blocking': self.blocks_next_task,
            'due_date': self.due_date.isoformat() if self.due_date else None,
            'is_overdue': self.is_overdue,
            'reminders': {
                'sent': self.reminder_sent,
                'count': self.reminder_count
            },
            'available_at': self.available_at.isoformat() if self.available_at else None
        }


class IntakeQuestionnaire(db.Model):
    """Specialized intake questionnaires"""
    __tablename__ = 'intake_questionnaires'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Type
    questionnaire_type = db.Column(db.String(100), nullable=False)
    # health_history, fitness_assessment, goals_assessment,
    # skill_evaluation, career_assessment, business_needs
    
    # Responses
    responses = db.Column(db.JSON, default={}, nullable=False)
    
    # Health-Specific (for fitness/health coaches)
    medical_conditions = db.Column(db.JSON, default=[])
    current_medications = db.Column(db.JSON, default=[])
    injuries = db.Column(db.JSON, default=[])
    emergency_contact = db.Column(db.JSON, default={})
    doctor_clearance_required = db.Column(db.Boolean, default=False)
    doctor_clearance_obtained = db.Column(db.Boolean, default=False)
    
    # Goals (universal)
    primary_goals = db.Column(db.JSON, default=[])
    timeline = db.Column(db.String(255))
    success_metrics = db.Column(db.JSON, default=[])
    
    # Current State
    current_level = db.Column(db.String(100))
    # beginner, intermediate, advanced, expert
    
    previous_experience = db.Column(db.Text)
    
    # Constraints
    limitations = db.Column(db.JSON, default=[])
    availability = db.Column(db.JSON, default={})
    budget_range = db.Column(db.String(100))
    
    # Preferences
    preferences = db.Column(db.JSON, default={})
    # Communication style, session frequency, etc.
    
    # Risk Assessment
    risk_factors = db.Column(db.JSON, default=[])
    risk_level = db.Column(db.String(50))
    # low, medium, high
    
    # Review
    reviewed_by_coach = db.Column(db.Boolean, default=False)
    reviewed_at = db.Column(db.DateTime)
    coach_assessment = db.Column(db.Text)
    
    # Status
    is_complete = db.Column(db.Boolean, default=True)
    
    # Timestamps
    submitted_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coached_questionnaires')
    client = db.relationship('User', foreign_keys=[client_id], backref='client_questionnaires')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'type': self.questionnaire_type,
            'responses': self.responses,
            'health': {
                'medical_conditions': self.medical_conditions,
                'medications': self.current_medications,
                'injuries': self.injuries,
                'emergency_contact': self.emergency_contact,
                'doctor_clearance': {
                    'required': self.doctor_clearance_required,
                    'obtained': self.doctor_clearance_obtained
                }
            },
            'goals': {
                'primary': self.primary_goals,
                'timeline': self.timeline,
                'metrics': self.success_metrics
            },
            'current_state': {
                'level': self.current_level,
                'experience': self.previous_experience
            },
            'constraints': {
                'limitations': self.limitations,
                'availability': self.availability,
                'budget': self.budget_range
            },
            'preferences': self.preferences,
            'risk': {
                'factors': self.risk_factors,
                'level': self.risk_level
            },
            'review': {
                'reviewed': self.reviewed_by_coach,
                'at': self.reviewed_at.isoformat() if self.reviewed_at else None,
                'assessment': self.coach_assessment
            },
            'is_complete': self.is_complete,
            'submitted_at': self.submitted_at.isoformat() if self.submitted_at else None
        }


class OnboardingAnalytics(db.Model):
    """Aggregate onboarding analytics"""
    __tablename__ = 'onboarding_analytics'
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Date
    analytics_date = db.Column(db.Date, nullable=False, index=True)
    
    # New Clients
    new_clients_started = db.Column(db.Integer, default=0)
    new_clients_completed = db.Column(db.Integer, default=0)
    completion_rate = db.Column(db.Float)
    
    # Time Metrics
    average_completion_days = db.Column(db.Float)
    fastest_completion_days = db.Column(db.Integer)
    slowest_completion_days = db.Column(db.Integer)
    
    # Task Completion
    total_tasks_completed = db.Column(db.Integer, default=0)
    average_tasks_per_client = db.Column(db.Float)
    
    # Forms
    forms_submitted = db.Column(db.Integer, default=0)
    forms_completion_rate = db.Column(db.Float)
    
    # Documents
    documents_signed = db.Column(db.Integer, default=0)
    documents_pending = db.Column(db.Integer, default=0)
    
    # Engagement
    active_onboardings = db.Column(db.Integer, default=0)
    stalled_onboardings = db.Column(db.Integer, default=0)
    
    # Reminders
    reminders_sent = db.Column(db.Integer, default=0)
    reminder_response_rate = db.Column(db.Float)
    
    # Drop-off Analysis
    common_drop_off_step = db.Column(db.Integer)
    drop_off_rate = db.Column(db.Float)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='onboarding_analytics')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('coach_id', 'analytics_date', name='uq_coach_date_onboarding'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'date': self.analytics_date.isoformat() if self.analytics_date else None,
            'new_clients': {
                'started': self.new_clients_started,
                'completed': self.new_clients_completed,
                'completion_rate': self.completion_rate
            },
            'time_metrics': {
                'average_days': self.average_completion_days,
                'fastest': self.fastest_completion_days,
                'slowest': self.slowest_completion_days
            },
            'tasks': {
                'completed': self.total_tasks_completed,
                'avg_per_client': self.average_tasks_per_client
            },
            'forms': {
                'submitted': self.forms_submitted,
                'completion_rate': self.forms_completion_rate
            },
            'documents': {
                'signed': self.documents_signed,
                'pending': self.documents_pending
            },
            'engagement': {
                'active': self.active_onboardings,
                'stalled': self.stalled_onboardings
            },
            'reminders': {
                'sent': self.reminders_sent,
                'response_rate': self.reminder_response_rate
            },
            'drop_off': {
                'common_step': self.common_drop_off_step,
                'rate': self.drop_off_rate
            }
        }
