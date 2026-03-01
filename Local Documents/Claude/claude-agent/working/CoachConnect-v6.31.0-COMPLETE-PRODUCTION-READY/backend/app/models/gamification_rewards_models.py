"""
Rewards & Social Sharing Models - v6.19.0
Reward redemption system and social achievement sharing
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class Reward(db.Model):
    """Available rewards for redemption"""
    __tablename__ = 'rewards'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'))  # null = platform-wide
    
    # Reward Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text, nullable=False)
    
    # Type
    reward_type = db.Column(db.String(50), nullable=False)
    # discount_code, free_session, merchandise, course_access, premium_feature, 
    # custom_badge, profile_customization, physical_item
    
    # Category
    category = db.Column(db.String(100))
    
    # Cost
    points_cost = db.Column(db.Integer, nullable=False)
    
    # Value
    monetary_value = db.Column(db.Float)  # For discounts/sessions
    currency = db.Column(db.String(3), default='USD')
    
    # Inventory
    total_quantity = db.Column(db.Integer)  # null = unlimited
    remaining_quantity = db.Column(db.Integer)
    
    # Redemption Limits
    max_per_user = db.Column(db.Integer)  # null = unlimited
    redemption_cooldown_days = db.Column(db.Integer)  # Days between redemptions
    
    # Availability
    available_from = db.Column(db.DateTime)
    available_until = db.Column(db.DateTime)
    
    # Requirements
    min_level_required = db.Column(db.Integer)
    required_achievements = db.Column(db.JSON, default=[])  # Achievement IDs
    
    # Details
    reward_details = db.Column(db.JSON, default={})
    # {"discount_percentage": 20, "course_id": 123, "item_sku": "TSHIRT-M"}
    
    # Media
    image_url = db.Column(db.String(500))
    thumbnail_url = db.Column(db.String(500))
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_featured = db.Column(db.Boolean, default=False)
    
    # Stats
    times_redeemed = db.Column(db.Integer, default=0)
    
    # Display
    display_order = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='rewards_offered')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'reward_type': self.reward_type,
            'category': self.category,
            'cost': {
                'points': self.points_cost,
                'value': self.monetary_value,
                'currency': self.currency
            },
            'inventory': {
                'total': self.total_quantity,
                'remaining': self.remaining_quantity
            },
            'limits': {
                'max_per_user': self.max_per_user,
                'cooldown_days': self.redemption_cooldown_days
            },
            'availability': {
                'from': self.available_from.isoformat() if self.available_from else None,
                'until': self.available_until.isoformat() if self.available_until else None
            },
            'requirements': {
                'min_level': self.min_level_required,
                'achievements': self.required_achievements
            },
            'details': self.reward_details,
            'media': {
                'image': self.image_url,
                'thumbnail': self.thumbnail_url
            },
            'is_active': self.is_active,
            'is_featured': self.is_featured,
            'times_redeemed': self.times_redeemed
        }


class RewardRedemption(db.Model):
    """User reward redemptions"""
    __tablename__ = 'reward_redemptions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    reward_id = db.Column(db.Integer, db.ForeignKey('rewards.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Redemption Info
    points_spent = db.Column(db.Integer, nullable=False)
    
    # Status
    status = db.Column(db.String(50), default='pending')
    # pending, approved, fulfilled, cancelled, expired
    
    # Fulfillment
    fulfillment_details = db.Column(db.JSON, default={})
    # {"discount_code": "SAVE20", "tracking_number": "1Z999...", "session_id": 456}
    
    fulfilled_at = db.Column(db.DateTime)
    fulfilled_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Expiration
    expires_at = db.Column(db.DateTime)
    
    # Usage (for codes, sessions)
    is_used = db.Column(db.Boolean, default=False)
    used_at = db.Column(db.DateTime)
    
    # Notes
    user_notes = db.Column(db.Text)  # Shipping address, preferences, etc.
    admin_notes = db.Column(db.Text)
    
    # Timestamps
    redeemed_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    reward = db.relationship('Reward', backref='redemptions')
    user = db.relationship('User', foreign_keys=[user_id], backref='reward_redemptions')
    fulfilled_by = db.relationship('User', foreign_keys=[fulfilled_by_id], backref='fulfilled_rewards')
    
    def to_dict(self):
        return {
            'id': self.id,
            'reward_id': self.reward_id,
            'user_id': self.user_id,
            'points_spent': self.points_spent,
            'status': self.status,
            'fulfillment': {
                'details': self.fulfillment_details,
                'fulfilled_at': self.fulfilled_at.isoformat() if self.fulfilled_at else None,
                'fulfilled_by_id': self.fulfilled_by_id
            },
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'usage': {
                'is_used': self.is_used,
                'used_at': self.used_at.isoformat() if self.used_at else None
            },
            'notes': {
                'user': self.user_notes,
                'admin': self.admin_notes
            },
            'redeemed_at': self.redeemed_at.isoformat() if self.redeemed_at else None
        }


class SocialShare(db.Model):
    """Social media shares of achievements"""
    __tablename__ = 'social_shares'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Share Type
    share_type = db.Column(db.String(50), nullable=False)
    # achievement, challenge_completion, level_up, streak_milestone, 
    # leaderboard_rank, course_completion, transformation
    
    # Content
    share_title = db.Column(db.String(500))
    share_text = db.Column(db.Text)
    
    # Related Items
    achievement_id = db.Column(db.Integer, db.ForeignKey('achievements.id'))
    challenge_id = db.Column(db.Integer, db.ForeignKey('challenges.id'))
    certificate_id = db.Column(db.Integer, db.ForeignKey('certificates.id'))
    
    # Media
    image_url = db.Column(db.String(500))  # Generated share image
    
    # Platform
    platform = db.Column(db.String(50), nullable=False)
    # instagram, twitter, facebook, linkedin, tiktok
    
    # External
    external_post_id = db.Column(db.String(255))  # Platform-specific ID
    external_post_url = db.Column(db.String(500))
    
    # Engagement
    likes_count = db.Column(db.Integer, default=0)
    comments_count = db.Column(db.Integer, default=0)
    shares_count = db.Column(db.Integer, default=0)
    
    # Reward
    points_earned = db.Column(db.Integer, default=0)  # Bonus points for sharing
    
    # Timestamps
    shared_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    last_synced_at = db.Column(db.DateTime)
    
    # Relationships
    user = db.relationship('User', backref='social_shares')
    achievement = db.relationship('Achievement', backref='shares')
    challenge = db.relationship('Challenge', backref='social_shares')
    certificate = db.relationship('Certificate', backref='social_shares')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'share_type': self.share_type,
            'content': {
                'title': self.share_title,
                'text': self.share_text,
                'image': self.image_url
            },
            'related': {
                'achievement_id': self.achievement_id,
                'challenge_id': self.challenge_id,
                'certificate_id': self.certificate_id
            },
            'platform': self.platform,
            'external': {
                'post_id': self.external_post_id,
                'url': self.external_post_url
            },
            'engagement': {
                'likes': self.likes_count,
                'comments': self.comments_count,
                'shares': self.shares_count
            },
            'points_earned': self.points_earned,
            'shared_at': self.shared_at.isoformat() if self.shared_at else None
        }


class Notification(db.Model):
    """Gamification notifications"""
    __tablename__ = 'gamification_notifications'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Notification Type
    notification_type = db.Column(db.String(50), nullable=False)
    # achievement_unlocked, level_up, challenge_invite, challenge_started,
    # leaderboard_update, streak_reminder, reward_available, team_update
    
    # Title & Message
    title = db.Column(db.String(500), nullable=False)
    message = db.Column(db.Text, nullable=False)
    
    # Related Items
    achievement_id = db.Column(db.Integer, db.ForeignKey('achievements.id'))
    challenge_id = db.Column(db.Integer, db.ForeignKey('challenges.id'))
    reward_id = db.Column(db.Integer, db.ForeignKey('rewards.id'))
    
    # Action
    action_url = db.Column(db.String(500))  # Deep link to relevant page
    action_text = db.Column(db.String(100))  # "View Achievement", "Join Challenge"
    
    # Media
    icon_url = db.Column(db.String(500))
    image_url = db.Column(db.String(500))
    
    # Priority
    priority = db.Column(db.String(50), default='normal')  # low, normal, high, urgent
    
    # Status
    is_read = db.Column(db.Boolean, default=False, index=True)
    read_at = db.Column(db.DateTime)
    
    # Delivery
    push_sent = db.Column(db.Boolean, default=False)
    email_sent = db.Column(db.Boolean, default=False)
    
    # Expiration
    expires_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    user = db.relationship('User', backref='gamification_notifications')
    achievement = db.relationship('Achievement', backref='notifications')
    challenge = db.relationship('Challenge', backref='notifications')
    reward = db.relationship('Reward', backref='notifications')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'type': self.notification_type,
            'content': {
                'title': self.title,
                'message': self.message
            },
            'related': {
                'achievement_id': self.achievement_id,
                'challenge_id': self.challenge_id,
                'reward_id': self.reward_id
            },
            'action': {
                'url': self.action_url,
                'text': self.action_text
            },
            'media': {
                'icon': self.icon_url,
                'image': self.image_url
            },
            'priority': self.priority,
            'is_read': self.is_read,
            'read_at': self.read_at.isoformat() if self.read_at else None,
            'delivery': {
                'push_sent': self.push_sent,
                'email_sent': self.email_sent
            },
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class CompetitionSeasonLeaderboard(db.Model):
    """Seasonal competition tracking"""
    __tablename__ = 'competition_seasons'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Season Info
    season_name = db.Column(db.String(255), nullable=False)
    season_number = db.Column(db.Integer, nullable=False)
    
    # Dates
    start_date = db.Column(db.Date, nullable=False)
    end_date = db.Column(db.Date, nullable=False)
    
    # Status
    status = db.Column(db.String(50), default='upcoming')
    # upcoming, active, completed
    
    # Prizes
    prize_pool = db.Column(db.Float, default=0)
    currency = db.Column(db.String(3), default='USD')
    
    prize_distribution = db.Column(db.JSON, default={})
    # {"top_1": 5000, "top_10": 1000, "top_100": 100}
    
    # Stats
    total_participants = db.Column(db.Integer, default=0)
    
    # Leaderboard
    leaderboard_id = db.Column(db.Integer, db.ForeignKey('leaderboards.id'))
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    leaderboard = db.relationship('Leaderboard', backref='season')
    
    def to_dict(self):
        return {
            'id': self.id,
            'season_name': self.season_name,
            'season_number': self.season_number,
            'dates': {
                'start': self.start_date.isoformat() if self.start_date else None,
                'end': self.end_date.isoformat() if self.end_date else None
            },
            'status': self.status,
            'prizes': {
                'pool': self.prize_pool,
                'currency': self.currency,
                'distribution': self.prize_distribution
            },
            'participants': self.total_participants,
            'leaderboard_id': self.leaderboard_id
        }


class ReferralProgram(db.Model):
    """Referral tracking for gamification"""
    __tablename__ = 'referral_programs'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    referrer_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    referred_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Referral Code
    referral_code = db.Column(db.String(100), unique=True, nullable=False, index=True)
    
    # Status
    status = db.Column(db.String(50), default='pending')
    # pending, converted, rewarded
    
    # Conversion
    converted_at = db.Column(db.DateTime)  # When referred user became active
    
    # Rewards
    referrer_points_earned = db.Column(db.Integer, default=0)
    referred_points_earned = db.Column(db.Integer, default=0)
    
    referrer_rewards = db.Column(db.JSON, default={})
    # {"discount": 20, "free_month": true}
    
    referred_rewards = db.Column(db.JSON, default={})
    
    rewards_given = db.Column(db.Boolean, default=False)
    rewards_given_at = db.Column(db.DateTime)
    
    # Source
    referral_source = db.Column(db.String(100))  # email, social, direct_link
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    referrer = db.relationship('User', foreign_keys=[referrer_id], backref='referrals_made')
    referred = db.relationship('User', foreign_keys=[referred_id], backref='referral_received')
    
    def to_dict(self):
        return {
            'id': self.id,
            'referrer_id': self.referrer_id,
            'referred_id': self.referred_id,
            'referral_code': self.referral_code,
            'status': self.status,
            'converted_at': self.converted_at.isoformat() if self.converted_at else None,
            'rewards': {
                'referrer_points': self.referrer_points_earned,
                'referred_points': self.referred_points_earned,
                'referrer_rewards': self.referrer_rewards,
                'referred_rewards': self.referred_rewards,
                'given': self.rewards_given
            },
            'source': self.referral_source,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
