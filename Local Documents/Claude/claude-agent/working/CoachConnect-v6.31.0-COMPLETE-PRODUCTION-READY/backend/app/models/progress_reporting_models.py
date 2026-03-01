"""
Progress Reports, Dashboards & Export - v6.25.0
Automated reporting, visualizations, and sharing
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class ProgressReport(db.Model):
    """Automated progress reports"""
    __tablename__ = 'progress_reports'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Report Info
    report_title = db.Column(db.String(500), nullable=False)
    report_type = db.Column(db.String(50), default='weekly')
    # weekly, biweekly, monthly, quarterly, custom
    
    # Time Period
    start_date = db.Column(db.Date, nullable=False)
    end_date = db.Column(db.Date, nullable=False)
    
    # Content Sections
    sections = db.Column(db.JSON, default=[])
    # [
    #   {"type": "summary", "content": "..."},
    #   {"type": "goals", "data": {...}},
    #   {"type": "metrics", "charts": [...]},
    #   {"type": "highlights", "items": [...]}
    # ]
    
    # Summary
    executive_summary = db.Column(db.Text)
    
    # Goals Progress
    goals_summary = db.Column(db.JSON, default={})
    # {"completed": 2, "on_track": 3, "at_risk": 1, "total": 6}
    
    # Key Metrics
    key_metrics = db.Column(db.JSON, default=[])
    # [{"metric": "Weight", "start": 185, "end": 175, "change": -10}]
    
    # Highlights
    achievements = db.Column(db.JSON, default=[])
    milestones_reached = db.Column(db.JSON, default=[])
    improvements = db.Column(db.JSON, default=[])
    
    # Areas for Focus
    challenges = db.Column(db.JSON, default=[])
    recommendations = db.Column(db.JSON, default=[])
    
    # Coach Commentary
    coach_feedback = db.Column(db.Text)
    coach_rating = db.Column(db.Integer)  # 1-5 stars
    
    # Client Response
    client_feedback = db.Column(db.Text)
    client_satisfaction = db.Column(db.Integer)  # 1-5 stars
    
    # Charts & Visualizations
    charts = db.Column(db.JSON, default=[])
    # [{"type": "line", "metric": "weight", "data": [...]}]
    
    # Status
    status = db.Column(db.String(50), default='draft')
    # draft, sent, viewed, archived
    
    # Delivery
    sent_at = db.Column(db.DateTime)
    viewed_at = db.Column(db.DateTime)
    
    send_via_email = db.Column(db.Boolean, default=True)
    send_via_notification = db.Column(db.Boolean, default=True)
    
    # PDF Export
    pdf_url = db.Column(db.String(500))
    pdf_generated_at = db.Column(db.DateTime)
    
    # Automation
    is_automated = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coached_reports')
    client = db.relationship('User', foreign_keys=[client_id], backref='client_reports')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'report': {
                'title': self.report_title,
                'type': self.report_type
            },
            'period': {
                'start': self.start_date.isoformat() if self.start_date else None,
                'end': self.end_date.isoformat() if self.end_date else None
            },
            'sections': self.sections,
            'summary': self.executive_summary,
            'goals': self.goals_summary,
            'metrics': self.key_metrics,
            'highlights': {
                'achievements': self.achievements,
                'milestones': self.milestones_reached,
                'improvements': self.improvements
            },
            'focus_areas': {
                'challenges': self.challenges,
                'recommendations': self.recommendations
            },
            'feedback': {
                'coach': {
                    'text': self.coach_feedback,
                    'rating': self.coach_rating
                },
                'client': {
                    'text': self.client_feedback,
                    'satisfaction': self.client_satisfaction
                }
            },
            'charts': self.charts,
            'status': self.status,
            'delivery': {
                'sent_at': self.sent_at.isoformat() if self.sent_at else None,
                'viewed_at': self.viewed_at.isoformat() if self.viewed_at else None,
                'email': self.send_via_email,
                'notification': self.send_via_notification
            },
            'pdf': {
                'url': self.pdf_url,
                'generated_at': self.pdf_generated_at.isoformat() if self.pdf_generated_at else None
            },
            'is_automated': self.is_automated
        }


class ProgressDashboard(db.Model):
    """Client progress dashboard configuration"""
    __tablename__ = 'progress_dashboards'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, unique=True)
    
    # Dashboard Title
    dashboard_title = db.Column(db.String(255), default='My Progress')
    
    # Visible Sections
    show_goals = db.Column(db.Boolean, default=True)
    show_metrics = db.Column(db.Boolean, default=True)
    show_timeline = db.Column(db.Boolean, default=True)
    show_achievements = db.Column(db.Boolean, default=True)
    show_reports = db.Column(db.Boolean, default=True)
    show_before_after = db.Column(db.Boolean, default=False)
    
    # Featured Metrics (displayed prominently)
    featured_metrics = db.Column(db.JSON, default=[])
    # ["weight", "body_fat", "squat_max"]
    
    # Chart Preferences
    default_chart_type = db.Column(db.String(50), default='line')
    # line, bar, area, pie
    
    default_time_range = db.Column(db.String(50), default='30_days')
    # 7_days, 30_days, 90_days, 6_months, 1_year, all_time
    
    # Layout
    layout_config = db.Column(db.JSON, default={})
    # {"grid": "2x3", "widgets": [...]}
    
    # Color Theme
    theme = db.Column(db.String(50), default='light')
    # light, dark, auto
    
    primary_color = db.Column(db.String(7))  # Hex color
    
    # Client Portal Access
    allow_client_access = db.Column(db.Boolean, default=True)
    
    # Last Viewed
    last_viewed_at = db.Column(db.DateTime)
    total_views = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coached_dashboards')
    client = db.relationship('User', foreign_keys=[client_id], backref='client_dashboard')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'title': self.dashboard_title,
            'sections': {
                'goals': self.show_goals,
                'metrics': self.show_metrics,
                'timeline': self.show_timeline,
                'achievements': self.show_achievements,
                'reports': self.show_reports,
                'before_after': self.show_before_after
            },
            'featured_metrics': self.featured_metrics,
            'charts': {
                'default_type': self.default_chart_type,
                'default_range': self.default_time_range
            },
            'layout': self.layout_config,
            'theme': {
                'mode': self.theme,
                'primary_color': self.primary_color
            },
            'access': {
                'client_allowed': self.allow_client_access
            },
            'usage': {
                'last_viewed': self.last_viewed_at.isoformat() if self.last_viewed_at else None,
                'total_views': self.total_views
            }
        }


class ProgressExport(db.Model):
    """Progress report exports and shares"""
    __tablename__ = 'progress_exports'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Export Type
    export_type = db.Column(db.String(50), nullable=False)
    # pdf, image, csv, json, social_share
    
    # Content
    export_title = db.Column(db.String(500))
    
    # What's Included
    include_goals = db.Column(db.Boolean, default=True)
    include_metrics = db.Column(db.Boolean, default=True)
    include_charts = db.Column(db.Boolean, default=True)
    include_photos = db.Column(db.Boolean, default=False)
    include_feedback = db.Column(db.Boolean, default=True)
    
    # Time Range
    start_date = db.Column(db.Date)
    end_date = db.Column(db.Date)
    
    # Generated File
    file_url = db.Column(db.String(500))
    file_size_bytes = db.Column(db.BigInteger)
    
    # Branding
    include_coach_branding = db.Column(db.Boolean, default=True)
    include_watermark = db.Column(db.Boolean, default=False)
    
    # Sharing
    is_public = db.Column(db.Boolean, default=False)
    share_url = db.Column(db.String(500))
    share_token = db.Column(db.String(100), unique=True)
    
    # Social Media
    shared_on_platforms = db.Column(db.JSON, default=[])
    # ["instagram", "facebook", "linkedin"]
    
    social_post_ids = db.Column(db.JSON, default={})
    # {"instagram": "12345", "facebook": "67890"}
    
    # Views
    total_views = db.Column(db.Integer, default=0)
    total_downloads = db.Column(db.Integer, default=0)
    
    # Expiry
    expires_at = db.Column(db.DateTime)
    
    # Status
    status = db.Column(db.String(50), default='generating')
    # generating, ready, expired, deleted
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    generated_at = db.Column(db.DateTime)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coached_exports')
    client = db.relationship('User', foreign_keys=[client_id], backref='client_exports')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'type': self.export_type,
            'title': self.export_title,
            'includes': {
                'goals': self.include_goals,
                'metrics': self.include_metrics,
                'charts': self.include_charts,
                'photos': self.include_photos,
                'feedback': self.include_feedback
            },
            'time_range': {
                'start': self.start_date.isoformat() if self.start_date else None,
                'end': self.end_date.isoformat() if self.end_date else None
            },
            'file': {
                'url': self.file_url,
                'size': self.file_size_bytes
            },
            'branding': {
                'coach': self.include_coach_branding,
                'watermark': self.include_watermark
            },
            'sharing': {
                'public': self.is_public,
                'url': self.share_url,
                'token': self.share_token
            },
            'social': {
                'platforms': self.shared_on_platforms,
                'post_ids': self.social_post_ids
            },
            'stats': {
                'views': self.total_views,
                'downloads': self.total_downloads
            },
            'expires_at': self.expires_at.isoformat() if self.expires_at else None,
            'status': self.status,
            'generated_at': self.generated_at.isoformat() if self.generated_at else None
        }


class ProgressAlert(db.Model):
    """Automated alerts for progress changes"""
    __tablename__ = 'progress_alerts'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Alert Type
    alert_type = db.Column(db.String(50), nullable=False)
    # goal_at_risk, goal_completed, milestone_reached, metric_improved,
    # metric_declined, no_progress, engagement_drop
    
    # Severity
    severity = db.Column(db.String(50), default='info')
    # info, warning, critical, celebration
    
    # Message
    title = db.Column(db.String(500), nullable=False)
    message = db.Column(db.Text, nullable=False)
    
    # Related Items
    goal_id = db.Column(db.Integer, db.ForeignKey('goals.id'))
    milestone_id = db.Column(db.Integer, db.ForeignKey('milestones.id'))
    metric_id = db.Column(db.Integer, db.ForeignKey('progress_metrics.id'))
    
    # Action Recommended
    recommended_action = db.Column(db.Text)
    
    # Status
    is_read = db.Column(db.Boolean, default=False)
    read_at = db.Column(db.DateTime)
    
    is_actioned = db.Column(db.Boolean, default=False)
    actioned_at = db.Column(db.DateTime)
    action_notes = db.Column(db.Text)
    
    # Notification Sent
    notification_sent = db.Column(db.Boolean, default=False)
    sent_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coached_alerts')
    client = db.relationship('User', foreign_keys=[client_id], backref='client_alerts')
    goal = db.relationship('Goal', backref='alerts')
    milestone = db.relationship('Milestone', backref='alerts')
    metric = db.relationship('ProgressMetric', backref='alerts')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'alert': {
                'type': self.alert_type,
                'severity': self.severity
            },
            'message': {
                'title': self.title,
                'text': self.message
            },
            'related': {
                'goal_id': self.goal_id,
                'milestone_id': self.milestone_id,
                'metric_id': self.metric_id
            },
            'recommendation': self.recommended_action,
            'status': {
                'read': self.is_read,
                'read_at': self.read_at.isoformat() if self.read_at else None,
                'actioned': self.is_actioned,
                'actioned_at': self.actioned_at.isoformat() if self.actioned_at else None,
                'notes': self.action_notes
            },
            'notification': {
                'sent': self.notification_sent,
                'sent_at': self.sent_at.isoformat() if self.sent_at else None
            },
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class ProgressAnalytics(db.Model):
    """Aggregate progress analytics"""
    __tablename__ = 'progress_analytics'
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Date
    analytics_date = db.Column(db.Date, nullable=False, index=True)
    
    # Goals
    total_goals = db.Column(db.Integer, default=0)
    active_goals = db.Column(db.Integer, default=0)
    completed_goals = db.Column(db.Integer, default=0)
    goals_on_track = db.Column(db.Integer, default=0)
    goals_at_risk = db.Column(db.Integer, default=0)
    
    # Milestones
    milestones_reached_today = db.Column(db.Integer, default=0)
    total_milestones_reached = db.Column(db.Integer, default=0)
    
    # Reports
    reports_generated = db.Column(db.Integer, default=0)
    reports_viewed = db.Column(db.Integer, default=0)
    report_view_rate = db.Column(db.Float)
    
    # Client Engagement
    clients_with_progress = db.Column(db.Integer, default=0)
    total_metrics_logged = db.Column(db.Integer, default=0)
    avg_metrics_per_client = db.Column(db.Float)
    
    # Dashboards
    dashboard_views = db.Column(db.Integer, default=0)
    unique_dashboard_viewers = db.Column(db.Integer, default=0)
    
    # Exports
    total_exports = db.Column(db.Integer, default=0)
    social_shares = db.Column(db.Integer, default=0)
    
    # Client Satisfaction
    avg_client_rating = db.Column(db.Float)  # From progress reports
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='progress_analytics')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('coach_id', 'analytics_date', name='uq_coach_date_progress'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'date': self.analytics_date.isoformat() if self.analytics_date else None,
            'goals': {
                'total': self.total_goals,
                'active': self.active_goals,
                'completed': self.completed_goals,
                'on_track': self.goals_on_track,
                'at_risk': self.goals_at_risk
            },
            'milestones': {
                'reached_today': self.milestones_reached_today,
                'total_reached': self.total_milestones_reached
            },
            'reports': {
                'generated': self.reports_generated,
                'viewed': self.reports_viewed,
                'view_rate': self.report_view_rate
            },
            'engagement': {
                'clients_with_progress': self.clients_with_progress,
                'metrics_logged': self.total_metrics_logged,
                'avg_per_client': self.avg_metrics_per_client
            },
            'dashboards': {
                'views': self.dashboard_views,
                'unique_viewers': self.unique_dashboard_viewers
            },
            'exports': {
                'total': self.total_exports,
                'social_shares': self.social_shares
            },
            'satisfaction': {
                'avg_rating': self.avg_client_rating
            }
        }
