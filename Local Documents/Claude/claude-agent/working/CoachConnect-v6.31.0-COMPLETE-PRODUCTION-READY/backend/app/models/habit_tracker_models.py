"""
Habit Tracker Models - v6.9.0
Daily habit logging with streaks and analytics
"""

from app import db
from datetime import datetime, date
from sqlalchemy.dialects.postgresql import JSON

class Habit(db.Model):
    """Trackable habits for clients"""
    __tablename__ = 'habits'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Habit Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    category = db.Column(db.String(100))  # health, fitness, mindfulness, productivity
    
    # Icon & Color
    icon = db.Column(db.String(50), default='⭐')
    color = db.Column(db.String(7), default='#3B82F6')
    
    # Frequency
    frequency_type = db.Column(db.String(50), default='daily')  # daily, weekly, custom
    target_days_per_week = db.Column(db.Integer, default=7)
    specific_days = db.Column(JSON, default=[])  # [0,1,2,3,4,5,6] for days of week
    
    # Tracking Type
    tracking_type = db.Column(db.String(50), default='boolean')  # boolean, numeric, duration
    unit = db.Column(db.String(50))  # reps, minutes, km, etc.
    target_value = db.Column(db.Float)  # Target per day if numeric
    
    # Reminders
    reminder_enabled = db.Column(db.Boolean, default=False)
    reminder_time = db.Column(db.String(5))  # HH:MM format
    reminder_days = db.Column(JSON, default=[])  # Days of week
    
    # Streak Data (computed)
    current_streak = db.Column(db.Integer, default=0)
    longest_streak = db.Column(db.Integer, default=0)
    total_completions = db.Column(db.Integer, default=0)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    start_date = db.Column(db.Date, default=date.today)
    end_date = db.Column(db.Date)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    client = db.relationship('User', foreign_keys=[client_id], backref='habits')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coached_habits')
    
    def to_dict(self):
        return {
            'id': self.id,
            'client_id': self.client_id,
            'coach_id': self.coach_id,
            'title': self.title,
            'description': self.description,
            'category': self.category,
            'visual': {
                'icon': self.icon,
                'color': self.color
            },
            'frequency': {
                'type': self.frequency_type,
                'target_days_per_week': self.target_days_per_week,
                'specific_days': self.specific_days
            },
            'tracking': {
                'type': self.tracking_type,
                'unit': self.unit,
                'target_value': self.target_value
            },
            'reminder': {
                'enabled': self.reminder_enabled,
                'time': self.reminder_time,
                'days': self.reminder_days
            },
            'streak': {
                'current': self.current_streak,
                'longest': self.longest_streak,
                'total_completions': self.total_completions
            },
            'is_active': self.is_active,
            'start_date': self.start_date.isoformat() if self.start_date else None,
            'end_date': self.end_date.isoformat() if self.end_date else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class HabitLog(db.Model):
    """Daily habit completion logs"""
    __tablename__ = 'habit_logs'
    
    id = db.Column(db.Integer, primary_key=True)
    habit_id = db.Column(db.Integer, db.ForeignKey('habits.id'), nullable=False)
    
    # Log Data
    log_date = db.Column(db.Date, nullable=False, index=True)
    completed = db.Column(db.Boolean, default=False)
    value = db.Column(db.Float)  # For numeric/duration tracking
    
    # Details
    note = db.Column(db.Text)
    mood = db.Column(db.String(50))  # great, good, okay, difficult
    time_of_day = db.Column(db.String(20))  # morning, afternoon, evening, night
    
    # Context
    location = db.Column(db.String(100))
    with_coach = db.Column(db.Boolean, default=False)
    
    # Timestamps
    logged_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    habit = db.relationship('Habit', backref='logs')
    
    # Unique constraint: one log per habit per day
    __table_args__ = (
        db.UniqueConstraint('habit_id', 'log_date', name='uq_habit_log_date'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'habit_id': self.habit_id,
            'log_date': self.log_date.isoformat() if self.log_date else None,
            'completed': self.completed,
            'value': self.value,
            'note': self.note,
            'mood': self.mood,
            'time_of_day': self.time_of_day,
            'location': self.location,
            'with_coach': self.with_coach,
            'logged_at': self.logged_at.isoformat() if self.logged_at else None
        }


class HabitStreak(db.Model):
    """Streak records and milestones"""
    __tablename__ = 'habit_streaks'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    habit_id = db.Column(db.Integer, db.ForeignKey('habits.id'), nullable=False)
    
    # Streak Data
    streak_count = db.Column(db.Integer, nullable=False)
    start_date = db.Column(db.Date, nullable=False)
    end_date = db.Column(db.Date)
    
    # Status
    is_current = db.Column(db.Boolean, default=False)
    is_record = db.Column(db.Boolean, default=False)  # Longest streak
    
    # Milestones
    milestone_reached = db.Column(db.Integer)  # 7, 30, 100 days, etc.
    celebration_shown = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    habit = db.relationship('Habit', backref='streak_history')
    
    def to_dict(self):
        return {
            'id': self.id,
            'habit_id': self.habit_id,
            'streak_count': self.streak_count,
            'start_date': self.start_date.isoformat() if self.start_date else None,
            'end_date': self.end_date.isoformat() if self.end_date else None,
            'is_current': self.is_current,
            'is_record': self.is_record,
            'milestone_reached': self.milestone_reached,
            'celebration_shown': self.celebration_shown,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class HabitTemplate(db.Model):
    """Pre-made habit templates"""
    __tablename__ = 'habit_templates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    creator_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Template Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    category = db.Column(db.String(100))
    
    # Default Settings
    default_icon = db.Column(db.String(50))
    default_color = db.Column(db.String(7))
    default_frequency = db.Column(db.String(50))
    default_target_days = db.Column(db.Integer)
    tracking_type = db.Column(db.String(50))
    
    # Recommendations
    recommended_time = db.Column(db.String(20))  # morning, afternoon, etc.
    difficulty_level = db.Column(db.String(50))  # easy, moderate, challenging
    
    # Visibility
    is_public = db.Column(db.Boolean, default=True)
    is_featured = db.Column(db.Boolean, default=False)
    
    # Usage
    use_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    creator = db.relationship('User', backref='habit_templates')
    
    def to_dict(self):
        return {
            'id': self.id,
            'creator_id': self.creator_id,
            'title': self.title,
            'description': self.description,
            'category': self.category,
            'defaults': {
                'icon': self.default_icon,
                'color': self.default_color,
                'frequency': self.default_frequency,
                'target_days': self.default_target_days,
                'tracking_type': self.tracking_type
            },
            'recommendations': {
                'time': self.recommended_time,
                'difficulty_level': self.difficulty_level
            },
            'is_public': self.is_public,
            'is_featured': self.is_featured,
            'use_count': self.use_count,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
