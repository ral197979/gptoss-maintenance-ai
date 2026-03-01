"""
Goals, Metrics & Progress Tracking - v6.25.0
SMART goal setting and comprehensive progress measurement
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class Goal(db.Model):
    """Client goals with SMART methodology"""
    __tablename__ = 'goals'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Goal Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Category
    category = db.Column(db.String(100))
    # career, leadership, fitness, weight_loss, skill_development, 
    # performance, health, financial, personal_growth
    
    # SMART Framework
    specific_description = db.Column(db.Text)
    measurable_metric = db.Column(db.String(255))
    achievable_plan = db.Column(db.Text)
    relevant_why = db.Column(db.Text)
    time_bound_deadline = db.Column(db.Date)
    
    # Target
    target_value = db.Column(db.Float)
    target_unit = db.Column(db.String(50))
    # kg, lbs, %, hours, count, level, score
    
    # Starting Point
    starting_value = db.Column(db.Float)
    starting_date = db.Column(db.Date)
    
    # Current Progress
    current_value = db.Column(db.Float)
    progress_percentage = db.Column(db.Float)  # 0-100
    
    # Timeline
    start_date = db.Column(db.Date, nullable=False)
    target_date = db.Column(db.Date, nullable=False)
    completed_date = db.Column(db.Date)
    
    # Status
    status = db.Column(db.String(50), default='active')
    # active, on_track, at_risk, behind, completed, abandoned
    
    is_completed = db.Column(db.Boolean, default=False)
    
    # Priority
    priority = db.Column(db.String(50), default='medium')
    # low, medium, high, critical
    
    # Visibility
    is_public = db.Column(db.Boolean, default=False)
    visible_to_coach = db.Column(db.Boolean, default=True)
    
    # Reminders
    reminder_frequency = db.Column(db.String(50))
    # daily, weekly, biweekly, monthly
    
    last_reminder_sent = db.Column(db.DateTime)
    
    # Notes
    coach_notes = db.Column(db.Text)
    client_notes = db.Column(db.Text)
    
    # Related Goals
    parent_goal_id = db.Column(db.Integer, db.ForeignKey('goals.id'))
    
    # Stats
    total_milestones = db.Column(db.Integer, default=0)
    completed_milestones = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coached_goals')
    client = db.relationship('User', foreign_keys=[client_id], backref='client_goals')
    parent_goal = db.relationship('Goal', remote_side=[id], backref='sub_goals')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'title': self.title,
            'description': self.description,
            'category': self.category,
            'smart': {
                'specific': self.specific_description,
                'measurable': self.measurable_metric,
                'achievable': self.achievable_plan,
                'relevant': self.relevant_why,
                'time_bound': self.time_bound_deadline.isoformat() if self.time_bound_deadline else None
            },
            'target': {
                'value': self.target_value,
                'unit': self.target_unit
            },
            'starting': {
                'value': self.starting_value,
                'date': self.starting_date.isoformat() if self.starting_date else None
            },
            'progress': {
                'current_value': self.current_value,
                'percentage': self.progress_percentage
            },
            'timeline': {
                'start': self.start_date.isoformat() if self.start_date else None,
                'target': self.target_date.isoformat() if self.target_date else None,
                'completed': self.completed_date.isoformat() if self.completed_date else None
            },
            'status': self.status,
            'is_completed': self.is_completed,
            'priority': self.priority,
            'visibility': {
                'public': self.is_public,
                'coach': self.visible_to_coach
            },
            'reminders': {
                'frequency': self.reminder_frequency,
                'last_sent': self.last_reminder_sent.isoformat() if self.last_reminder_sent else None
            },
            'notes': {
                'coach': self.coach_notes,
                'client': self.client_notes
            },
            'parent_goal_id': self.parent_goal_id,
            'milestones': {
                'total': self.total_milestones,
                'completed': self.completed_milestones
            }
        }


class Milestone(db.Model):
    """Milestones within goals"""
    __tablename__ = 'milestones'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    goal_id = db.Column(db.Integer, db.ForeignKey('goals.id'), nullable=False, index=True)
    
    # Milestone Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Order
    sequence_order = db.Column(db.Integer, nullable=False)
    
    # Target
    target_value = db.Column(db.Float)
    target_date = db.Column(db.Date)
    
    # Achievement
    is_completed = db.Column(db.Boolean, default=False)
    completed_date = db.Column(db.Date)
    actual_value = db.Column(db.Float)
    
    # Celebration
    celebrate_achievement = db.Column(db.Boolean, default=True)
    celebration_sent = db.Column(db.Boolean, default=False)
    
    # Reward
    has_reward = db.Column(db.Boolean, default=False)
    reward_description = db.Column(db.String(500))
    
    # Notes
    notes = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    goal = db.relationship('Goal', backref='milestones')
    
    def to_dict(self):
        return {
            'id': self.id,
            'goal_id': self.goal_id,
            'title': self.title,
            'description': self.description,
            'sequence': self.sequence_order,
            'target': {
                'value': self.target_value,
                'date': self.target_date.isoformat() if self.target_date else None
            },
            'achievement': {
                'completed': self.is_completed,
                'date': self.completed_date.isoformat() if self.completed_date else None,
                'actual_value': self.actual_value
            },
            'celebration': {
                'enabled': self.celebrate_achievement,
                'sent': self.celebration_sent
            },
            'reward': {
                'has': self.has_reward,
                'description': self.reward_description
            },
            'notes': self.notes
        }


class ProgressMetric(db.Model):
    """Individual progress measurements"""
    __tablename__ = 'progress_metrics'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Related Goal
    goal_id = db.Column(db.Integer, db.ForeignKey('goals.id'), index=True)
    
    # Metric Info
    metric_name = db.Column(db.String(255), nullable=False)
    metric_type = db.Column(db.String(50), nullable=False)
    # weight, body_fat, measurement, strength, endurance, skill_level,
    # assessment_score, performance_rating, count, time, distance
    
    # Value
    value = db.Column(db.Float, nullable=False)
    unit = db.Column(db.String(50))
    # kg, lbs, %, cm, inches, reps, seconds, minutes, level, score
    
    # Context
    notes = db.Column(db.Text)
    
    # Measurement Date
    measured_at = db.Column(db.DateTime, nullable=False, index=True)
    
    # Logged By
    logged_by = db.Column(db.String(50))
    # coach, client, system
    
    # Comparison
    change_from_previous = db.Column(db.Float)
    change_percentage = db.Column(db.Float)
    
    # Attachments
    has_photo = db.Column(db.Boolean, default=False)
    photo_url = db.Column(db.String(500))
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coached_metrics')
    client = db.relationship('User', foreign_keys=[client_id], backref='client_metrics')
    goal = db.relationship('Goal', backref='metrics')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'goal_id': self.goal_id,
            'metric': {
                'name': self.metric_name,
                'type': self.metric_type
            },
            'value': {
                'amount': self.value,
                'unit': self.unit
            },
            'notes': self.notes,
            'measured_at': self.measured_at.isoformat() if self.measured_at else None,
            'logged_by': self.logged_by,
            'comparison': {
                'change': self.change_from_previous,
                'change_percentage': self.change_percentage
            },
            'photo': {
                'has': self.has_photo,
                'url': self.photo_url
            }
        }


class BeforeAfter(db.Model):
    """Before/after transformation comparisons"""
    __tablename__ = 'before_after'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Related Goal
    goal_id = db.Column(db.Integer, db.ForeignKey('goals.id'))
    
    # Title
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Time Period
    start_date = db.Column(db.Date, nullable=False)
    end_date = db.Column(db.Date, nullable=False)
    duration_days = db.Column(db.Integer)
    
    # Before Photos
    before_photo_front = db.Column(db.String(500))
    before_photo_side = db.Column(db.String(500))
    before_photo_back = db.Column(db.String(500))
    
    # After Photos
    after_photo_front = db.Column(db.String(500))
    after_photo_side = db.Column(db.String(500))
    after_photo_back = db.Column(db.String(500))
    
    # Before Measurements
    before_measurements = db.Column(db.JSON, default={})
    # {"weight": 185, "body_fat": 28, "waist": 36, "chest": 40}
    
    # After Measurements
    after_measurements = db.Column(db.JSON, default={})
    
    # Changes
    measurement_changes = db.Column(db.JSON, default={})
    # {"weight": -20, "body_fat": -10, "waist": -4, "chest": +2}
    
    # Story
    client_story = db.Column(db.Text)
    coach_testimonial = db.Column(db.Text)
    
    # Results Summary
    key_results = db.Column(db.JSON, default=[])
    # ["Lost 20 lbs", "Reduced body fat 10%", "Gained strength 40%"]
    
    # Visibility
    is_public = db.Column(db.Boolean, default=False)
    is_featured = db.Column(db.Boolean, default=False)
    
    # Consent
    consent_for_marketing = db.Column(db.Boolean, default=False)
    consent_date = db.Column(db.DateTime)
    
    # Social Sharing
    shared_on_social = db.Column(db.Boolean, default=False)
    social_shares_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coached_transformations')
    client = db.relationship('User', foreign_keys=[client_id], backref='client_transformations')
    goal = db.relationship('Goal', backref='transformations')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'goal_id': self.goal_id,
            'title': self.title,
            'description': self.description,
            'timeframe': {
                'start': self.start_date.isoformat() if self.start_date else None,
                'end': self.end_date.isoformat() if self.end_date else None,
                'days': self.duration_days
            },
            'photos': {
                'before': {
                    'front': self.before_photo_front,
                    'side': self.before_photo_side,
                    'back': self.before_photo_back
                },
                'after': {
                    'front': self.after_photo_front,
                    'side': self.after_photo_side,
                    'back': self.after_photo_back
                }
            },
            'measurements': {
                'before': self.before_measurements,
                'after': self.after_measurements,
                'changes': self.measurement_changes
            },
            'story': {
                'client': self.client_story,
                'coach': self.coach_testimonial
            },
            'results': self.key_results,
            'visibility': {
                'public': self.is_public,
                'featured': self.is_featured
            },
            'consent': {
                'marketing': self.consent_for_marketing,
                'date': self.consent_date.isoformat() if self.consent_date else None
            },
            'social': {
                'shared': self.shared_on_social,
                'shares': self.social_shares_count
            }
        }


class ProgressSnapshot(db.Model):
    """Point-in-time progress captures"""
    __tablename__ = 'progress_snapshots'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Snapshot Info
    snapshot_date = db.Column(db.Date, nullable=False, index=True)
    snapshot_type = db.Column(db.String(50), default='regular')
    # regular, weekly, monthly, quarterly, milestone, assessment
    
    # All Metrics at This Point
    metrics_data = db.Column(db.JSON, default={})
    # {
    #   "weight": 175,
    #   "body_fat": 22,
    #   "squat_max": 185,
    #   "leadership_score": 78
    # }
    
    # Goals Progress
    goals_progress = db.Column(db.JSON, default=[])
    # [{"goal_id": 1, "progress": 65, "status": "on_track"}]
    
    # Overall Summary
    overall_progress_score = db.Column(db.Float)  # 0-100
    
    # Notes
    coach_notes = db.Column(db.Text)
    client_notes = db.Column(db.Text)
    
    # Photos
    photos = db.Column(db.JSON, default=[])
    
    # Comparison
    change_since_start = db.Column(db.JSON, default={})
    change_since_last_snapshot = db.Column(db.JSON, default={})
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coached_snapshots')
    client = db.relationship('User', foreign_keys=[client_id], backref='client_snapshots')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'snapshot': {
                'date': self.snapshot_date.isoformat() if self.snapshot_date else None,
                'type': self.snapshot_type
            },
            'metrics': self.metrics_data,
            'goals': self.goals_progress,
            'overall_score': self.overall_progress_score,
            'notes': {
                'coach': self.coach_notes,
                'client': self.client_notes
            },
            'photos': self.photos,
            'comparison': {
                'since_start': self.change_since_start,
                'since_last': self.change_since_last_snapshot
            }
        }
