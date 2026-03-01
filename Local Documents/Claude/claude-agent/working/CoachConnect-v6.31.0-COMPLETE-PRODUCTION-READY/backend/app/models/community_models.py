"""
Community Forum Models - v6.12.0
Discussion forums, threads, posts, and community interactions
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class Community(db.Model):
    """Community groups within the platform"""
    __tablename__ = 'communities'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Community Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    tagline = db.Column(db.String(255))
    
    # Settings
    community_type = db.Column(db.String(50), default='open')  # open, private, invite_only
    category = db.Column(db.String(100))  # fitness, wellness, business, etc.
    
    # Visuals
    cover_image_url = db.Column(db.String(500))
    icon_url = db.Column(db.String(500))
    
    # Membership
    member_count = db.Column(db.Integer, default=0)
    max_members = db.Column(db.Integer)  # Capacity limit
    
    # Engagement
    post_count = db.Column(db.Integer, default=0)
    discussion_count = db.Column(db.Integer, default=0)
    
    # Moderation
    requires_approval = db.Column(db.Boolean, default=False)
    moderation_enabled = db.Column(db.Boolean, default=True)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='owned_communities')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'tagline': self.tagline,
            'type': self.community_type,
            'category': self.category,
            'images': {
                'cover': self.cover_image_url,
                'icon': self.icon_url
            },
            'membership': {
                'count': self.member_count,
                'max': self.max_members
            },
            'engagement': {
                'posts': self.post_count,
                'discussions': self.discussion_count
            },
            'settings': {
                'requires_approval': self.requires_approval,
                'moderation_enabled': self.moderation_enabled
            },
            'is_active': self.is_active,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class CommunityMember(db.Model):
    """Community membership"""
    __tablename__ = 'community_members'
    
    id = db.Column(db.Integer, primary_key=True)
    community_id = db.Column(db.Integer, db.ForeignKey('communities.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Role
    role = db.Column(db.String(50), default='member')  # admin, moderator, member
    
    # Status
    status = db.Column(db.String(50), default='active')  # pending, active, suspended, banned
    
    # Engagement
    post_count = db.Column(db.Integer, default=0)
    comment_count = db.Column(db.Integer, default=0)
    reaction_count = db.Column(db.Integer, default=0)
    reputation_score = db.Column(db.Integer, default=0)
    
    # Activity
    last_seen_at = db.Column(db.DateTime)
    
    # Timestamps
    joined_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    community = db.relationship('Community', backref='members')
    user = db.relationship('User', backref='community_memberships')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('community_id', 'user_id', name='uq_community_user'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'community_id': self.community_id,
            'user_id': self.user_id,
            'role': self.role,
            'status': self.status,
            'engagement': {
                'posts': self.post_count,
                'comments': self.comment_count,
                'reactions': self.reaction_count,
                'reputation': self.reputation_score
            },
            'last_seen': self.last_seen_at.isoformat() if self.last_seen_at else None,
            'joined_at': self.joined_at.isoformat() if self.joined_at else None
        }


class Discussion(db.Model):
    """Forum discussion threads"""
    __tablename__ = 'discussions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    community_id = db.Column(db.Integer, db.ForeignKey('communities.id'), nullable=False)
    author_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Content
    title = db.Column(db.String(500), nullable=False)
    content = db.Column(db.Text, nullable=False)
    
    # Categorization
    category = db.Column(db.String(100))
    tags = db.Column(JSON, default=[])
    
    # Engagement
    view_count = db.Column(db.Integer, default=0)
    reply_count = db.Column(db.Integer, default=0)
    reaction_count = db.Column(db.Integer, default=0)
    
    # Flags
    is_pinned = db.Column(db.Boolean, default=False)
    is_locked = db.Column(db.Boolean, default=False)
    is_resolved = db.Column(db.Boolean, default=False)
    
    # Moderation
    is_approved = db.Column(db.Boolean, default=True)
    flagged_count = db.Column(db.Integer, default=0)
    
    # Activity
    last_activity_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    community = db.relationship('Community', backref='discussions')
    author = db.relationship('User', backref='authored_discussions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'community_id': self.community_id,
            'author_id': self.author_id,
            'title': self.title,
            'content': self.content,
            'category': self.category,
            'tags': self.tags,
            'engagement': {
                'views': self.view_count,
                'replies': self.reply_count,
                'reactions': self.reaction_count
            },
            'flags': {
                'pinned': self.is_pinned,
                'locked': self.is_locked,
                'resolved': self.is_resolved
            },
            'moderation': {
                'approved': self.is_approved,
                'flagged_count': self.flagged_count
            },
            'last_activity': self.last_activity_at.isoformat() if self.last_activity_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class Post(db.Model):
    """Posts and replies in discussions"""
    __tablename__ = 'community_posts'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    discussion_id = db.Column(db.Integer, db.ForeignKey('discussions.id'), nullable=False)
    author_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    parent_post_id = db.Column(db.Integer, db.ForeignKey('community_posts.id'))  # For threaded replies
    
    # Content
    content = db.Column(db.Text, nullable=False)
    
    # Media
    attachments = db.Column(JSON, default=[])  # URLs to attached files/images
    
    # Engagement
    reaction_count = db.Column(db.Integer, default=0)
    reply_count = db.Column(db.Integer, default=0)
    
    # Moderation
    is_approved = db.Column(db.Boolean, default=True)
    is_edited = db.Column(db.Boolean, default=False)
    edit_count = db.Column(db.Integer, default=0)
    flagged_count = db.Column(db.Integer, default=0)
    
    # Solution
    is_solution = db.Column(db.Boolean, default=False)  # Marked as solution to discussion
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    discussion = db.relationship('Discussion', backref='posts')
    author = db.relationship('User', backref='community_posts')
    parent_post = db.relationship('Post', remote_side=[id], backref='replies')
    
    def to_dict(self):
        return {
            'id': self.id,
            'discussion_id': self.discussion_id,
            'author_id': self.author_id,
            'parent_post_id': self.parent_post_id,
            'content': self.content,
            'attachments': self.attachments,
            'engagement': {
                'reactions': self.reaction_count,
                'replies': self.reply_count
            },
            'moderation': {
                'approved': self.is_approved,
                'edited': self.is_edited,
                'edit_count': self.edit_count,
                'flagged_count': self.flagged_count
            },
            'is_solution': self.is_solution,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }


class Reaction(db.Model):
    """Reactions to discussions and posts"""
    __tablename__ = 'community_reactions'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Target
    target_type = db.Column(db.String(50), nullable=False)  # discussion, post
    target_id = db.Column(db.Integer, nullable=False)
    
    # Reaction
    reaction_type = db.Column(db.String(50), nullable=False)  # like, love, helpful, insightful, celebrate
    
    # Timestamp
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='reactions')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('user_id', 'target_type', 'target_id', name='uq_user_reaction'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'target_type': self.target_type,
            'target_id': self.target_id,
            'reaction_type': self.reaction_type,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
