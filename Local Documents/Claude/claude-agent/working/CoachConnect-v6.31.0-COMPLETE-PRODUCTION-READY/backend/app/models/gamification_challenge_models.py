"""
Leaderboard & Challenge Models - v6.19.0
Competitive leaderboards and fitness/sports challenges
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class Leaderboard(db.Model):
    """Leaderboard definitions"""
    __tablename__ = 'leaderboards'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Leaderboard Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Type
    leaderboard_type = db.Column(db.String(50), nullable=False)
    # global_points, category_points, challenge_specific, workout_count, 
    # streak_length, course_completions, team_points
    
    # Category/Sport
    category = db.Column(db.String(100))  # Soccer, Golf, Fitness, etc.
    
    # Time Period
    time_period = db.Column(db.String(50), default='all_time')
    # all_time, yearly, monthly, weekly, daily, custom
    
    period_start = db.Column(db.Date)
    period_end = db.Column(db.Date)
    
    # Filtering
    filters = db.Column(db.JSON, default={})
    # {"age_group": "18-25", "gender": "all", "location": "US"}
    
    # Display
    icon_url = db.Column(db.String(500))
    display_order = db.Column(db.Integer, default=0)
    
    # Settings
    max_entries = db.Column(db.Integer, default=100)  # Top N to display
    update_frequency = db.Column(db.String(50), default='real_time')
    # real_time, hourly, daily
    
    # Rewards
    has_rewards = db.Column(db.Boolean, default=False)
    reward_details = db.Column(db.JSON, default={})
    # {"1st": {"points": 1000, "badge": "gold_medal"}, "2nd": {...}}
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_featured = db.Column(db.Boolean, default=False)
    
    # Stats
    total_participants = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    last_calculated_at = db.Column(db.DateTime)
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'description': self.description,
            'type': self.leaderboard_type,
            'category': self.category,
            'time_period': {
                'period': self.time_period,
                'start': self.period_start.isoformat() if self.period_start else None,
                'end': self.period_end.isoformat() if self.period_end else None
            },
            'filters': self.filters,
            'display': {
                'icon': self.icon_url,
                'order': self.display_order
            },
            'settings': {
                'max_entries': self.max_entries,
                'update_frequency': self.update_frequency
            },
            'rewards': {
                'has_rewards': self.has_rewards,
                'details': self.reward_details
            },
            'is_active': self.is_active,
            'is_featured': self.is_featured,
            'participants': self.total_participants
        }


class LeaderboardEntry(db.Model):
    """User positions on leaderboards"""
    __tablename__ = 'leaderboard_entries'
    
    id = db.Column(db.Integer, primary_key=True)
    leaderboard_id = db.Column(db.Integer, db.ForeignKey('leaderboards.id'), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Ranking
    rank = db.Column(db.Integer, nullable=False, index=True)
    previous_rank = db.Column(db.Integer)
    rank_change = db.Column(db.Integer, default=0)  # Positive = moved up
    
    # Score
    score = db.Column(db.Float, nullable=False)  # Points, count, time, etc.
    previous_score = db.Column(db.Float)
    
    # Metadata
    display_name = db.Column(db.String(255))
    avatar_url = db.Column(db.String(500))
    
    # Additional Stats
    stats = db.Column(db.JSON, default={})
    # Context-specific stats like workout count, streak length, etc.
    
    # Timestamps
    first_appeared_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    leaderboard = db.relationship('Leaderboard', backref='entries')
    user = db.relationship('User', backref='leaderboard_entries')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('leaderboard_id', 'user_id', name='uq_leaderboard_user'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'leaderboard_id': self.leaderboard_id,
            'user_id': self.user_id,
            'rank': {
                'current': self.rank,
                'previous': self.previous_rank,
                'change': self.rank_change
            },
            'score': {
                'current': self.score,
                'previous': self.previous_score
            },
            'display': {
                'name': self.display_name,
                'avatar': self.avatar_url
            },
            'stats': self.stats,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }


class Challenge(db.Model):
    """Challenges and competitions"""
    __tablename__ = 'challenges'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Challenge Info
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text, nullable=False)
    
    # Type
    challenge_type = db.Column(db.String(50), nullable=False)
    # workout_count, distance, time_based, skill_based, transformation, 
    # habit_tracking, team_competition
    
    # Category
    category = db.Column(db.String(100))  # Soccer, Golf, Fitness, Nutrition, etc.
    
    # Difficulty
    difficulty = db.Column(db.String(50))  # beginner, intermediate, advanced, expert
    
    # Duration
    duration_days = db.Column(db.Integer, nullable=False)
    
    # Dates
    start_date = db.Column(db.DateTime, nullable=False)
    end_date = db.Column(db.DateTime, nullable=False)
    registration_deadline = db.Column(db.DateTime)
    
    # Goal
    goal_type = db.Column(db.String(50), nullable=False)
    # complete_X_workouts, run_X_miles, lose_X_pounds, master_X_skills, 
    # maintain_streak, achieve_target
    
    goal_value = db.Column(db.Float, nullable=False)
    goal_unit = db.Column(db.String(50))  # workouts, miles, pounds, skills, days
    
    # Rules
    rules = db.Column(db.JSON, default=[])
    # ["Daily check-in required", "Progress photo weekly", "Video proof for skills"]
    
    verification_required = db.Column(db.Boolean, default=False)
    verification_type = db.Column(db.String(50))  # photo, video, data_sync, coach_approval
    
    # Participation
    participation_type = db.Column(db.String(50), default='individual')
    # individual, team, partner
    
    team_size = db.Column(db.Integer)  # For team challenges
    
    # Entry
    entry_fee = db.Column(db.Float, default=0)
    currency = db.Column(db.String(3), default='USD')
    is_free = db.Column(db.Boolean, default=True)
    
    max_participants = db.Column(db.Integer)  # null = unlimited
    
    # Rewards
    has_prizes = db.Column(db.Boolean, default=False)
    prize_pool = db.Column(db.Float, default=0)
    prize_distribution = db.Column(db.JSON, default={})
    # {"1st": 500, "2nd": 300, "3rd": 200}
    
    points_reward = db.Column(db.Integer, default=0)
    completion_badge_id = db.Column(db.Integer, db.ForeignKey('achievements.id'))
    
    # Media
    banner_image_url = db.Column(db.String(500))
    thumbnail_url = db.Column(db.String(500))
    
    # Status
    status = db.Column(db.String(50), default='upcoming')
    # upcoming, registration_open, in_progress, completed, cancelled
    
    is_featured = db.Column(db.Boolean, default=False)
    is_public = db.Column(db.Boolean, default=True)
    
    # Stats
    total_participants = db.Column(db.Integer, default=0)
    total_completions = db.Column(db.Integer, default=0)
    completion_rate = db.Column(db.Float, default=0)
    
    # Leaderboard
    has_leaderboard = db.Column(db.Boolean, default=True)
    leaderboard_id = db.Column(db.Integer, db.ForeignKey('leaderboards.id'))
    
    # Social
    hashtag = db.Column(db.String(100))
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='created_challenges')
    completion_badge = db.relationship('Achievement', backref='challenges')
    leaderboard = db.relationship('Leaderboard', backref='challenge')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'title': self.title,
            'description': self.description,
            'type': self.challenge_type,
            'category': self.category,
            'difficulty': self.difficulty,
            'duration': {
                'days': self.duration_days,
                'start': self.start_date.isoformat() if self.start_date else None,
                'end': self.end_date.isoformat() if self.end_date else None,
                'registration_deadline': self.registration_deadline.isoformat() if self.registration_deadline else None
            },
            'goal': {
                'type': self.goal_type,
                'value': self.goal_value,
                'unit': self.goal_unit
            },
            'rules': self.rules,
            'verification': {
                'required': self.verification_required,
                'type': self.verification_type
            },
            'participation': {
                'type': self.participation_type,
                'team_size': self.team_size
            },
            'entry': {
                'fee': self.entry_fee,
                'currency': self.currency,
                'is_free': self.is_free,
                'max_participants': self.max_participants
            },
            'rewards': {
                'has_prizes': self.has_prizes,
                'prize_pool': self.prize_pool,
                'distribution': self.prize_distribution,
                'points': self.points_reward,
                'badge_id': self.completion_badge_id
            },
            'media': {
                'banner': self.banner_image_url,
                'thumbnail': self.thumbnail_url
            },
            'status': self.status,
            'is_featured': self.is_featured,
            'is_public': self.is_public,
            'stats': {
                'participants': self.total_participants,
                'completions': self.total_completions,
                'completion_rate': self.completion_rate
            },
            'has_leaderboard': self.has_leaderboard,
            'hashtag': self.hashtag
        }


class ChallengeParticipant(db.Model):
    """User participation in challenges"""
    __tablename__ = 'challenge_participants'
    
    id = db.Column(db.Integer, primary_key=True)
    challenge_id = db.Column(db.Integer, db.ForeignKey('challenges.id'), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Team (if team challenge)
    team_id = db.Column(db.Integer, db.ForeignKey('challenge_teams.id'))
    
    # Registration
    registered_at = db.Column(db.DateTime, default=datetime.utcnow)
    payment_status = db.Column(db.String(50), default='paid')  # paid, pending, waived
    payment_id = db.Column(db.Integer, db.ForeignKey('payments.id'))
    
    # Progress
    progress_current = db.Column(db.Float, default=0)
    progress_target = db.Column(db.Float, nullable=False)
    progress_percentage = db.Column(db.Float, default=0)
    
    # Status
    status = db.Column(db.String(50), default='active')
    # active, completed, dropped_out, disqualified
    
    completed_at = db.Column(db.DateTime)
    completion_time_days = db.Column(db.Integer)
    
    # Ranking
    final_rank = db.Column(db.Integer)
    
    # Verification
    requires_verification = db.Column(db.Boolean, default=False)
    verification_status = db.Column(db.String(50))  # pending, approved, rejected
    verification_proof = db.Column(db.JSON, default=[])
    # [{"type": "photo", "url": "...", "uploaded_at": "..."}]
    
    # Rewards Claimed
    rewards_earned = db.Column(db.JSON, default={})
    # {"points": 500, "badge_id": 123, "prize": 100}
    
    rewards_claimed = db.Column(db.Boolean, default=False)
    
    # Stats
    activity_log = db.Column(db.JSON, default=[])
    # Daily/activity progress entries
    
    # Timestamps
    started_at = db.Column(db.DateTime)
    last_activity_at = db.Column(db.DateTime)
    
    # Relationships
    challenge = db.relationship('Challenge', backref='participants')
    user = db.relationship('User', backref='challenge_participations')
    team = db.relationship('ChallengeTeam', backref='members')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('challenge_id', 'user_id', name='uq_challenge_user'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'challenge_id': self.challenge_id,
            'user_id': self.user_id,
            'team_id': self.team_id,
            'registered_at': self.registered_at.isoformat() if self.registered_at else None,
            'progress': {
                'current': self.progress_current,
                'target': self.progress_target,
                'percentage': self.progress_percentage
            },
            'status': self.status,
            'completed_at': self.completed_at.isoformat() if self.completed_at else None,
            'completion_days': self.completion_time_days,
            'final_rank': self.final_rank,
            'verification': {
                'required': self.requires_verification,
                'status': self.verification_status,
                'proof': self.verification_proof
            },
            'rewards': {
                'earned': self.rewards_earned,
                'claimed': self.rewards_claimed
            },
            'last_activity': self.last_activity_at.isoformat() if self.last_activity_at else None
        }


class ChallengeTeam(db.Model):
    """Teams for team-based challenges"""
    __tablename__ = 'challenge_teams'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    challenge_id = db.Column(db.Integer, db.ForeignKey('challenges.id'), nullable=False)
    
    # Team Info
    team_name = db.Column(db.String(255), nullable=False)
    team_motto = db.Column(db.String(500))
    
    # Captain
    captain_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Visual
    team_color = db.Column(db.String(7))  # Hex color
    team_logo_url = db.Column(db.String(500))
    
    # Size
    max_size = db.Column(db.Integer, nullable=False)
    current_size = db.Column(db.Integer, default=1)
    
    # Progress
    total_progress = db.Column(db.Float, default=0)
    average_progress = db.Column(db.Float, default=0)
    
    # Ranking
    team_rank = db.Column(db.Integer)
    
    # Status
    is_full = db.Column(db.Boolean, default=False)
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    challenge = db.relationship('Challenge', backref='teams')
    captain = db.relationship('User', backref='captained_teams')
    
    def to_dict(self):
        return {
            'id': self.id,
            'challenge_id': self.challenge_id,
            'team_name': self.team_name,
            'team_motto': self.team_motto,
            'captain_id': self.captain_id,
            'visual': {
                'color': self.team_color,
                'logo': self.team_logo_url
            },
            'size': {
                'max': self.max_size,
                'current': self.current_size,
                'is_full': self.is_full
            },
            'progress': {
                'total': self.total_progress,
                'average': self.average_progress
            },
            'team_rank': self.team_rank,
            'is_active': self.is_active
        }


class ChallengeUpdate(db.Model):
    """Progress updates in challenges"""
    __tablename__ = 'challenge_updates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    challenge_id = db.Column(db.Integer, db.ForeignKey('challenges.id'), nullable=False)
    participant_id = db.Column(db.Integer, db.ForeignKey('challenge_participants.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Update Info
    update_type = db.Column(db.String(50), nullable=False)
    # progress_log, photo_submission, milestone_reached, completion
    
    # Progress
    progress_value = db.Column(db.Float)
    progress_note = db.Column(db.Text)
    
    # Media
    photos = db.Column(db.JSON, default=[])
    videos = db.Column(db.JSON, default=[])
    
    # Stats
    stats = db.Column(db.JSON, default={})
    # Workout details, measurements, performance metrics
    
    # Social
    is_public = db.Column(db.Boolean, default=True)
    likes_count = db.Column(db.Integer, default=0)
    comments_count = db.Column(db.Integer, default=0)
    
    # Timestamp
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    challenge = db.relationship('Challenge', backref='updates')
    participant = db.relationship('ChallengeParticipant', backref='updates')
    user = db.relationship('User', backref='challenge_updates')
    
    def to_dict(self):
        return {
            'id': self.id,
            'challenge_id': self.challenge_id,
            'participant_id': self.participant_id,
            'user_id': self.user_id,
            'update_type': self.update_type,
            'progress': {
                'value': self.progress_value,
                'note': self.progress_note
            },
            'media': {
                'photos': self.photos,
                'videos': self.videos
            },
            'stats': self.stats,
            'social': {
                'is_public': self.is_public,
                'likes': self.likes_count,
                'comments': self.comments_count
            },
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
