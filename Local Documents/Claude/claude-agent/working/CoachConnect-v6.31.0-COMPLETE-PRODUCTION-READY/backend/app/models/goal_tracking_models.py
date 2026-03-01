"""
Enhanced Goal Tracking Models - v6.9.0
Visual goal boards, milestone celebrations, and progress visualization
Note: Extends existing Goal model from v6.8.0 progress_assessment_models.py
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class GoalBoard(db.Model):
    """Visual goal boards for organizing client goals"""
    __tablename__ = 'goal_boards'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Board Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    theme = db.Column(db.String(50), default='default')  # default, fitness, business, wellness
    
    # Visual Settings
    layout = db.Column(db.String(50), default='grid')  # grid, kanban, timeline, list
    background_color = db.Column(db.String(7), default='#FFFFFF')
    background_image = db.Column(db.String(500))
    
    # Organization
    goal_ids = db.Column(JSON, default=[])  # Ordered list of goal IDs
    sections = db.Column(JSON, default=[])  # Board sections/columns
    # Example: [
    #   {"id": 1, "title": "In Progress", "goal_ids": [1, 2]},
    #   {"id": 2, "title": "Completed", "goal_ids": [3, 4]}
    # ]
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_shared = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    client = db.relationship('User', foreign_keys=[client_id], backref='goal_boards')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coached_goal_boards')
    
    def to_dict(self):
        return {
            'id': self.id,
            'client_id': self.client_id,
            'coach_id': self.coach_id,
            'title': self.title,
            'description': self.description,
            'theme': self.theme,
            'visual': {
                'layout': self.layout,
                'background_color': self.background_color,
                'background_image': self.background_image
            },
            'organization': {
                'goal_ids': self.goal_ids,
                'sections': self.sections
            },
            'is_active': self.is_active,
            'is_shared': self.is_shared,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class GoalMilestone(db.Model):
    """Milestones with celebrations for goals"""
    __tablename__ = 'goal_milestones'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    goal_id = db.Column(db.Integer, db.ForeignKey('goals.id'), nullable=False)
    
    # Milestone Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    target_value = db.Column(db.Float)
    target_date = db.Column(db.DateTime)
    
    # Celebration
    celebration_message = db.Column(db.Text)
    celebration_icon = db.Column(db.String(50))  # emoji or icon name
    reward_badge_id = db.Column(db.Integer, db.ForeignKey('achievement_badges.id'))
    
    # Status
    is_achieved = db.Column(db.Boolean, default=False)
    achieved_at = db.Column(db.DateTime)
    achieved_value = db.Column(db.Float)
    
    # Order
    order = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    goal = db.relationship('Goal', backref='enhanced_milestones')
    
    def to_dict(self):
        return {
            'id': self.id,
            'goal_id': self.goal_id,
            'title': self.title,
            'description': self.description,
            'target_value': self.target_value,
            'target_date': self.target_date.isoformat() if self.target_date else None,
            'celebration': {
                'message': self.celebration_message,
                'icon': self.celebration_icon,
                'reward_badge_id': self.reward_badge_id
            },
            'status': {
                'is_achieved': self.is_achieved,
                'achieved_at': self.achieved_at.isoformat() if self.achieved_at else None,
                'achieved_value': self.achieved_value
            },
            'order': self.order,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class GoalUpdate(db.Model):
    """Progress updates and check-ins for goals"""
    __tablename__ = 'goal_updates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    goal_id = db.Column(db.Integer, db.ForeignKey('goals.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Update Data
    current_value = db.Column(db.Float)
    note = db.Column(db.Text)
    mood = db.Column(db.String(50))  # motivated, challenged, confident, frustrated
    
    # Media
    photo_url = db.Column(db.String(500))
    
    # Metrics
    improvement = db.Column(db.Float)  # Change from previous
    days_elapsed = db.Column(db.Integer)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    goal = db.relationship('Goal', backref='updates')
    user = db.relationship('User', backref='goal_updates')
    
    def to_dict(self):
        return {
            'id': self.id,
            'goal_id': self.goal_id,
            'user_id': self.user_id,
            'current_value': self.current_value,
            'note': self.note,
            'mood': self.mood,
            'photo_url': self.photo_url,
            'metrics': {
                'improvement': self.improvement,
                'days_elapsed': self.days_elapsed
            },
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class GoalTemplate(db.Model):
    """Reusable goal templates"""
    __tablename__ = 'goal_templates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    creator_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Template Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    category = db.Column(db.String(100))
    
    # Goal Structure
    default_target_value = db.Column(db.Float)
    default_duration_days = db.Column(db.Integer)
    measurement_unit = db.Column(db.String(50))
    
    # Milestones Template
    milestones_template = db.Column(JSON, default=[])
    
    # Visibility
    is_public = db.Column(db.Boolean, default=False)
    is_featured = db.Column(db.Boolean, default=False)
    
    # Usage
    use_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    creator = db.relationship('User', backref='goal_templates')
    
    def to_dict(self):
        return {
            'id': self.id,
            'creator_id': self.creator_id,
            'title': self.title,
            'description': self.description,
            'category': self.category,
            'defaults': {
                'target_value': self.default_target_value,
                'duration_days': self.default_duration_days,
                'measurement_unit': self.measurement_unit
            },
            'milestones_template': self.milestones_template,
            'is_public': self.is_public,
            'is_featured': self.is_featured,
            'use_count': self.use_count,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
