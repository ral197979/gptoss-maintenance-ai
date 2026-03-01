"""
Points, XP & Achievement Models - v6.19.0
Gamification points system, experience levels, and achievements
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class UserPoints(db.Model):
    """User points and experience tracking"""
    __tablename__ = 'user_points'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), unique=True, nullable=False, index=True)
    
    # Points
    total_points = db.Column(db.Integer, default=0)
    lifetime_points = db.Column(db.Integer, default=0)  # Never decreases
    
    # Level
    level = db.Column(db.Integer, default=1)
    xp_current = db.Column(db.Integer, default=0)  # XP in current level
    xp_to_next_level = db.Column(db.Integer, default=100)
    
    # Rankings
    global_rank = db.Column(db.Integer)
    category_rank = db.Column(db.Integer)  # Rank in their sport/category
    
    # Streaks
    current_streak = db.Column(db.Integer, default=0)
    longest_streak = db.Column(db.Integer, default=0)
    last_activity_date = db.Column(db.Date)
    
    # Activity
    total_workouts = db.Column(db.Integer, default=0)
    total_lessons_completed = db.Column(db.Integer, default=0)
    total_challenges_completed = db.Column(db.Integer, default=0)
    
    # Badges
    total_badges = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='points_profile')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'points': {
                'total': self.total_points,
                'lifetime': self.lifetime_points
            },
            'level': {
                'current': self.level,
                'xp_current': self.xp_current,
                'xp_to_next': self.xp_to_next_level,
                'progress_percentage': (self.xp_current / self.xp_to_next_level * 100) if self.xp_to_next_level > 0 else 0
            },
            'rankings': {
                'global': self.global_rank,
                'category': self.category_rank
            },
            'streaks': {
                'current': self.current_streak,
                'longest': self.longest_streak,
                'last_activity': self.last_activity_date.isoformat() if self.last_activity_date else None
            },
            'activity': {
                'workouts': self.total_workouts,
                'lessons': self.total_lessons_completed,
                'challenges': self.total_challenges_completed
            },
            'badges': self.total_badges
        }


class PointTransaction(db.Model):
    """Point earning and spending history"""
    __tablename__ = 'point_transactions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Transaction
    transaction_type = db.Column(db.String(50), nullable=False)  # earned, spent, bonus, penalty
    
    # Points
    points_change = db.Column(db.Integer, nullable=False)  # Positive or negative
    points_balance_after = db.Column(db.Integer, nullable=False)
    
    # Reason
    reason = db.Column(db.String(100), nullable=False)
    # completed_workout, completed_lesson, completed_challenge, daily_login, 
    # streak_milestone, redeemed_reward, referral_bonus, etc.
    
    description = db.Column(db.Text)
    
    # Source
    source_type = db.Column(db.String(50))  # workout, lesson, challenge, reward, manual
    source_id = db.Column(db.Integer)
    
    # Multiplier
    multiplier = db.Column(db.Float, default=1.0)  # e.g., 2x points weekend
    base_points = db.Column(db.Integer)
    
    # Metadata
    extra_data = db.Column('metadata', db.JSON, default={})
    
    # Timestamp
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    user = db.relationship('User', backref='point_transactions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'transaction_type': self.transaction_type,
            'points_change': self.points_change,
            'points_balance': self.points_balance_after,
            'reason': self.reason,
            'description': self.description,
            'source': {
                'type': self.source_type,
                'id': self.source_id
            },
            'multiplier': self.multiplier,
            'base_points': self.base_points,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class Achievement(db.Model):
    """Available achievements/badges"""
    __tablename__ = 'achievements'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Achievement Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text, nullable=False)
    
    # Category
    category = db.Column(db.String(100), nullable=False)
    # activity, consistency, social, milestone, special, challenge, course
    
    # Rarity
    rarity = db.Column(db.String(50), default='common')
    # common, uncommon, rare, epic, legendary
    
    # Visual
    icon_url = db.Column(db.String(500))
    badge_color = db.Column(db.String(7))  # Hex color
    
    # Requirements
    requirement_type = db.Column(db.String(50), nullable=False)
    # workout_count, streak_days, points_earned, challenge_wins, course_completions
    
    requirement_value = db.Column(db.Integer, nullable=False)
    # e.g., 100 for "Complete 100 workouts"
    
    requirement_details = db.Column(db.JSON, default={})
    # Additional conditions like specific workout types, time frames, etc.
    
    # Rewards
    points_reward = db.Column(db.Integer, default=0)
    
    # Visibility
    is_secret = db.Column(db.Boolean, default=False)  # Hidden until unlocked
    is_active = db.Column(db.Boolean, default=True)
    
    # Stats
    times_earned = db.Column(db.Integer, default=0)
    rarity_percentage = db.Column(db.Float)  # % of users who earned it
    
    # Order
    display_order = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'description': self.description,
            'category': self.category,
            'rarity': self.rarity,
            'visual': {
                'icon': self.icon_url,
                'color': self.badge_color
            },
            'requirements': {
                'type': self.requirement_type,
                'value': self.requirement_value,
                'details': self.requirement_details
            },
            'rewards': {
                'points': self.points_reward
            },
            'is_secret': self.is_secret,
            'is_active': self.is_active,
            'stats': {
                'times_earned': self.times_earned,
                'rarity': self.rarity_percentage
            }
        }


class UserAchievement(db.Model):
    """User earned achievements"""
    __tablename__ = 'user_achievements'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    achievement_id = db.Column(db.Integer, db.ForeignKey('achievements.id'), nullable=False)
    
    # Progress (for incremental achievements)
    progress_current = db.Column(db.Integer, default=0)
    progress_required = db.Column(db.Integer, nullable=False)
    progress_percentage = db.Column(db.Float, default=0)
    
    # Status
    is_completed = db.Column(db.Boolean, default=False)
    completed_at = db.Column(db.DateTime)
    
    # Notification
    notification_sent = db.Column(db.Boolean, default=False)
    
    # Social
    is_showcased = db.Column(db.Boolean, default=False)  # Display on profile
    shared_socially = db.Column(db.Boolean, default=False)
    
    # Timestamps
    started_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='earned_achievements')
    achievement = db.relationship('Achievement', backref='user_achievements')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('user_id', 'achievement_id', name='uq_user_achievement'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'achievement_id': self.achievement_id,
            'progress': {
                'current': self.progress_current,
                'required': self.progress_required,
                'percentage': self.progress_percentage
            },
            'is_completed': self.is_completed,
            'completed_at': self.completed_at.isoformat() if self.completed_at else None,
            'is_showcased': self.is_showcased,
            'shared_socially': self.shared_socially,
            'started_at': self.started_at.isoformat() if self.started_at else None
        }


class Level(db.Model):
    """Level definitions"""
    __tablename__ = 'levels'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Level Info
    level_number = db.Column(db.Integer, unique=True, nullable=False, index=True)
    level_name = db.Column(db.String(100))  # "Bronze Athlete", "Silver Warrior", etc.
    
    # XP Requirements
    xp_required = db.Column(db.Integer, nullable=False)  # Total XP needed to reach this level
    xp_to_next = db.Column(db.Integer)  # XP needed from this level to next
    
    # Rewards
    unlock_features = db.Column(db.JSON, default=[])
    # ["custom_profile_badge", "priority_support", "discount_20_percent"]
    
    points_bonus = db.Column(db.Integer, default=0)  # One-time bonus on reaching level
    
    # Visual
    badge_icon_url = db.Column(db.String(500))
    badge_color = db.Column(db.String(7))
    
    # Description
    description = db.Column(db.Text)
    
    # Stats
    users_at_level = db.Column(db.Integer, default=0)
    
    def to_dict(self):
        return {
            'id': self.id,
            'level_number': self.level_number,
            'level_name': self.level_name,
            'xp': {
                'required': self.xp_required,
                'to_next': self.xp_to_next
            },
            'rewards': {
                'features': self.unlock_features,
                'points_bonus': self.points_bonus
            },
            'visual': {
                'badge_icon': self.badge_icon_url,
                'badge_color': self.badge_color
            },
            'description': self.description,
            'users_at_level': self.users_at_level
        }


class Streak(db.Model):
    """User activity streaks"""
    __tablename__ = 'streaks'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Streak Type
    streak_type = db.Column(db.String(50), nullable=False)
    # daily_login, workout, lesson, meditation, nutrition_log, etc.
    
    # Current Streak
    current_count = db.Column(db.Integer, default=0)
    
    # Best Streak
    best_count = db.Column(db.Integer, default=0)
    
    # Dates
    started_at = db.Column(db.Date)
    last_activity_at = db.Column(db.Date)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Freeze (streak protection)
    freeze_available = db.Column(db.Integer, default=0)  # Days of freeze protection
    freeze_used = db.Column(db.Integer, default=0)
    
    # Milestones Reached
    milestones_reached = db.Column(db.JSON, default=[])
    # [7, 14, 30, 60, 100, 365]
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='streaks')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('user_id', 'streak_type', name='uq_user_streak'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'streak_type': self.streak_type,
            'current_count': self.current_count,
            'best_count': self.best_count,
            'dates': {
                'started': self.started_at.isoformat() if self.started_at else None,
                'last_activity': self.last_activity_at.isoformat() if self.last_activity_at else None
            },
            'is_active': self.is_active,
            'freeze': {
                'available': self.freeze_available,
                'used': self.freeze_used
            },
            'milestones': self.milestones_reached
        }
