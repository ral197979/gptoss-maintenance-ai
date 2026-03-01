"""
Automated Reports & Cohort Analysis Models - v6.10.0
Scheduled reports and cohort-based retention analysis
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class AutomatedReport(db.Model):
    """Scheduled automated business reports"""
    __tablename__ = 'automated_reports'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Report Config
    name = db.Column(db.String(255), nullable=False)
    report_type = db.Column(db.String(50), nullable=False)  # revenue, clients, performance, custom
    description = db.Column(db.Text)
    
    # Schedule
    frequency = db.Column(db.String(50), default='weekly')  # daily, weekly, monthly
    day_of_week = db.Column(db.Integer)  # 0-6 for weekly
    day_of_month = db.Column(db.Integer)  # 1-31 for monthly
    time_of_day = db.Column(db.String(5))  # HH:MM format
    timezone = db.Column(db.String(50), default='UTC')
    
    # Metrics to Include
    metrics = db.Column(JSON, default=[])
    # Example: ["revenue", "bookings", "new_clients", "retention_rate"]
    
    # Filters
    date_range = db.Column(db.String(50))  # last_7_days, last_30_days, last_month, custom
    comparison_enabled = db.Column(db.Boolean, default=True)  # Compare to previous period
    
    # Delivery
    email_enabled = db.Column(db.Boolean, default=True)
    email_recipients = db.Column(JSON, default=[])  # Email addresses
    pdf_enabled = db.Column(db.Boolean, default=False)
    dashboard_enabled = db.Column(db.Boolean, default=True)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    last_sent_at = db.Column(db.DateTime)
    next_send_at = db.Column(db.DateTime)
    send_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='automated_reports')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'report_type': self.report_type,
            'description': self.description,
            'schedule': {
                'frequency': self.frequency,
                'day_of_week': self.day_of_week,
                'day_of_month': self.day_of_month,
                'time': self.time_of_day,
                'timezone': self.timezone
            },
            'metrics': self.metrics,
            'filters': {
                'date_range': self.date_range,
                'comparison_enabled': self.comparison_enabled
            },
            'delivery': {
                'email_enabled': self.email_enabled,
                'recipients': self.email_recipients,
                'pdf_enabled': self.pdf_enabled,
                'dashboard_enabled': self.dashboard_enabled
            },
            'status': {
                'is_active': self.is_active,
                'last_sent': self.last_sent_at.isoformat() if self.last_sent_at else None,
                'next_send': self.next_send_at.isoformat() if self.next_send_at else None,
                'send_count': self.send_count
            },
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class ReportSnapshot(db.Model):
    """Historical snapshots of generated reports"""
    __tablename__ = 'report_snapshots'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    report_id = db.Column(db.Integer, db.ForeignKey('automated_reports.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Report Period
    period_start = db.Column(db.DateTime, nullable=False)
    period_end = db.Column(db.DateTime, nullable=False)
    
    # Report Data
    report_data = db.Column(JSON, nullable=False)
    # Example: {
    #   "revenue": {"current": 5000, "previous": 4500, "change": 11.1},
    #   "bookings": {"current": 50, "previous": 45, "change": 11.1},
    #   "charts": [...],
    #   "insights": [...]
    # }
    
    # Files
    pdf_url = db.Column(db.String(500))
    csv_url = db.Column(db.String(500))
    
    # Delivery Status
    sent_at = db.Column(db.DateTime)
    viewed_at = db.Column(db.DateTime)
    download_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    generated_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    report = db.relationship('AutomatedReport', backref='snapshots')
    coach = db.relationship('User', backref='report_snapshots')
    
    def to_dict(self):
        return {
            'id': self.id,
            'report_id': self.report_id,
            'coach_id': self.coach_id,
            'period': {
                'start': self.period_start.isoformat() if self.period_start else None,
                'end': self.period_end.isoformat() if self.period_end else None
            },
            'data': self.report_data,
            'files': {
                'pdf': self.pdf_url,
                'csv': self.csv_url
            },
            'delivery': {
                'sent_at': self.sent_at.isoformat() if self.sent_at else None,
                'viewed_at': self.viewed_at.isoformat() if self.viewed_at else None,
                'downloads': self.download_count
            },
            'generated_at': self.generated_at.isoformat() if self.generated_at else None
        }


class Cohort(db.Model):
    """Client cohorts for retention analysis"""
    __tablename__ = 'cohorts'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Cohort Definition
    name = db.Column(db.String(255), nullable=False)
    cohort_type = db.Column(db.String(50), default='acquisition')  # acquisition, behavior, demographic
    
    # Time Period
    period_start = db.Column(db.Date, nullable=False)
    period_end = db.Column(db.Date, nullable=False)
    period_type = db.Column(db.String(20), default='month')  # week, month, quarter
    
    # Criteria
    filter_criteria = db.Column(JSON)
    # Example: {"specialty": "fitness", "acquisition_source": "referral"}
    
    # Cohort Metrics
    total_clients = db.Column(db.Integer, default=0)
    active_clients = db.Column(db.Integer, default=0)
    churned_clients = db.Column(db.Integer, default=0)
    
    # Revenue
    total_revenue = db.Column(db.Float, default=0)
    avg_revenue_per_client = db.Column(db.Float, default=0)
    
    # Retention by Period
    retention_data = db.Column(JSON, default={})
    # Example: {
    #   "period_0": {"clients": 100, "rate": 100},
    #   "period_1": {"clients": 85, "rate": 85},
    #   "period_2": {"clients": 75, "rate": 75}
    # }
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='cohorts')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'cohort_type': self.cohort_type,
            'period': {
                'start': self.period_start.isoformat() if self.period_start else None,
                'end': self.period_end.isoformat() if self.period_end else None,
                'type': self.period_type
            },
            'criteria': self.filter_criteria,
            'metrics': {
                'total_clients': self.total_clients,
                'active_clients': self.active_clients,
                'churned_clients': self.churned_clients,
                'churn_rate': round((self.churned_clients / self.total_clients * 100), 1) if self.total_clients > 0 else 0
            },
            'revenue': {
                'total': self.total_revenue,
                'per_client': self.avg_revenue_per_client
            },
            'retention_data': self.retention_data,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class KPITarget(db.Model):
    """Key Performance Indicator targets and tracking"""
    __tablename__ = 'kpi_targets'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # KPI Info
    kpi_name = db.Column(db.String(100), nullable=False)
    kpi_type = db.Column(db.String(50))  # revenue, clients, bookings, retention
    description = db.Column(db.Text)
    
    # Target Values
    target_value = db.Column(db.Float, nullable=False)
    current_value = db.Column(db.Float, default=0)
    unit = db.Column(db.String(50))  # dollars, percentage, count
    
    # Time Period
    period_type = db.Column(db.String(20), default='monthly')  # weekly, monthly, quarterly, yearly
    start_date = db.Column(db.Date, nullable=False)
    end_date = db.Column(db.Date, nullable=False)
    
    # Progress
    progress_percentage = db.Column(db.Float, default=0)
    is_achieved = db.Column(db.Boolean, default=False)
    achieved_at = db.Column(db.DateTime)
    
    # Alerts
    alert_threshold = db.Column(db.Float, default=0.9)  # Alert at 90% of target
    alert_sent = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='kpi_targets')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'kpi_name': self.kpi_name,
            'kpi_type': self.kpi_type,
            'description': self.description,
            'target': {
                'value': self.target_value,
                'current': self.current_value,
                'unit': self.unit
            },
            'period': {
                'type': self.period_type,
                'start': self.start_date.isoformat() if self.start_date else None,
                'end': self.end_date.isoformat() if self.end_date else None
            },
            'progress': {
                'percentage': self.progress_percentage,
                'is_achieved': self.is_achieved,
                'achieved_at': self.achieved_at.isoformat() if self.achieved_at else None
            },
            'alerts': {
                'threshold': self.alert_threshold,
                'sent': self.alert_sent
            },
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
