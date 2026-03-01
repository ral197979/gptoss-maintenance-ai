"""
Business Intelligence Analytics Models - v6.10.0
Revenue tracking, client lifecycle, performance metrics, and forecasting
"""

from app import db
from datetime import datetime, date
from sqlalchemy.dialects.postgresql import JSON

class RevenueMetric(db.Model):
    """Daily/weekly/monthly revenue metrics"""
    __tablename__ = 'revenue_metrics'
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Time Period
    metric_date = db.Column(db.Date, nullable=False, index=True)
    period_type = db.Column(db.String(20), default='daily')  # daily, weekly, monthly
    
    # Revenue Data
    gross_revenue = db.Column(db.Float, default=0)
    net_revenue = db.Column(db.Float, default=0)
    platform_fees = db.Column(db.Float, default=0)
    payment_processing_fees = db.Column(db.Float, default=0)
    refunds = db.Column(db.Float, default=0)
    
    # Booking Metrics
    total_bookings = db.Column(db.Integer, default=0)
    completed_bookings = db.Column(db.Integer, default=0)
    cancelled_bookings = db.Column(db.Integer, default=0)
    avg_booking_value = db.Column(db.Float, default=0)
    
    # Client Metrics
    new_clients = db.Column(db.Integer, default=0)
    returning_clients = db.Column(db.Integer, default=0)
    active_clients = db.Column(db.Integer, default=0)
    
    # Currency
    currency = db.Column(db.String(3), default='USD')
    
    # Timestamps
    calculated_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='revenue_metrics')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('coach_id', 'metric_date', 'period_type', name='uq_coach_metric_date'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'metric_date': self.metric_date.isoformat() if self.metric_date else None,
            'period_type': self.period_type,
            'revenue': {
                'gross': self.gross_revenue,
                'net': self.net_revenue,
                'platform_fees': self.platform_fees,
                'processing_fees': self.payment_processing_fees,
                'refunds': self.refunds
            },
            'bookings': {
                'total': self.total_bookings,
                'completed': self.completed_bookings,
                'cancelled': self.cancelled_bookings,
                'avg_value': self.avg_booking_value
            },
            'clients': {
                'new': self.new_clients,
                'returning': self.returning_clients,
                'active': self.active_clients
            },
            'currency': self.currency,
            'calculated_at': self.calculated_at.isoformat() if self.calculated_at else None
        }


class ClientLifecycleMetric(db.Model):
    """Track client journey metrics"""
    __tablename__ = 'client_lifecycle_metrics'
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Acquisition
    acquisition_date = db.Column(db.Date, nullable=False)
    acquisition_source = db.Column(db.String(100))  # organic, referral, paid, etc.
    acquisition_cost = db.Column(db.Float)
    
    # Engagement
    first_booking_date = db.Column(db.Date)
    last_booking_date = db.Column(db.Date)
    total_bookings = db.Column(db.Integer, default=0)
    total_sessions_completed = db.Column(db.Integer, default=0)
    
    # Revenue
    total_revenue = db.Column(db.Float, default=0)
    avg_booking_value = db.Column(db.Float, default=0)
    lifetime_value = db.Column(db.Float, default=0)
    
    # Retention
    is_active = db.Column(db.Boolean, default=True)
    churn_date = db.Column(db.Date)
    churn_reason = db.Column(db.String(255))
    days_active = db.Column(db.Integer, default=0)
    
    # Predictions
    churn_risk_score = db.Column(db.Float)  # 0-1 probability
    predicted_ltv = db.Column(db.Float)
    
    # Timestamps
    last_updated = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='client_lifecycle_metrics')
    client = db.relationship('User', foreign_keys=[client_id], backref='lifecycle_metrics')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('coach_id', 'client_id', name='uq_coach_client_lifecycle'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'acquisition': {
                'date': self.acquisition_date.isoformat() if self.acquisition_date else None,
                'source': self.acquisition_source,
                'cost': self.acquisition_cost
            },
            'engagement': {
                'first_booking': self.first_booking_date.isoformat() if self.first_booking_date else None,
                'last_booking': self.last_booking_date.isoformat() if self.last_booking_date else None,
                'total_bookings': self.total_bookings,
                'sessions_completed': self.total_sessions_completed
            },
            'revenue': {
                'total': self.total_revenue,
                'avg_booking_value': self.avg_booking_value,
                'lifetime_value': self.lifetime_value
            },
            'retention': {
                'is_active': self.is_active,
                'churn_date': self.churn_date.isoformat() if self.churn_date else None,
                'churn_reason': self.churn_reason,
                'days_active': self.days_active
            },
            'predictions': {
                'churn_risk': self.churn_risk_score,
                'predicted_ltv': self.predicted_ltv
            },
            'last_updated': self.last_updated.isoformat() if self.last_updated else None
        }


class PerformanceBenchmark(db.Model):
    """Industry and peer performance benchmarks"""
    __tablename__ = 'performance_benchmarks'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Benchmark Info
    benchmark_type = db.Column(db.String(50), nullable=False)  # industry, peer_group, historical
    specialty = db.Column(db.String(100))
    region = db.Column(db.String(100))
    
    # Time Period
    period_start = db.Column(db.Date, nullable=False)
    period_end = db.Column(db.Date, nullable=False)
    
    # Metrics
    avg_hourly_rate = db.Column(db.Float)
    avg_session_duration = db.Column(db.Integer)  # minutes
    avg_monthly_revenue = db.Column(db.Float)
    avg_client_count = db.Column(db.Integer)
    avg_bookings_per_month = db.Column(db.Integer)
    avg_client_retention_rate = db.Column(db.Float)  # percentage
    avg_session_completion_rate = db.Column(db.Float)
    
    # Sample Size
    sample_size = db.Column(db.Integer)
    
    # Percentiles
    percentile_25 = db.Column(JSON)  # 25th percentile for each metric
    percentile_50 = db.Column(JSON)  # median
    percentile_75 = db.Column(JSON)  # 75th percentile
    percentile_90 = db.Column(JSON)  # 90th percentile
    
    # Timestamps
    calculated_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'benchmark_type': self.benchmark_type,
            'specialty': self.specialty,
            'region': self.region,
            'period': {
                'start': self.period_start.isoformat() if self.period_start else None,
                'end': self.period_end.isoformat() if self.period_end else None
            },
            'averages': {
                'hourly_rate': self.avg_hourly_rate,
                'session_duration': self.avg_session_duration,
                'monthly_revenue': self.avg_monthly_revenue,
                'client_count': self.avg_client_count,
                'bookings_per_month': self.avg_bookings_per_month,
                'retention_rate': self.avg_client_retention_rate,
                'completion_rate': self.avg_session_completion_rate
            },
            'sample_size': self.sample_size,
            'percentiles': {
                'p25': self.percentile_25,
                'p50': self.percentile_50,
                'p75': self.percentile_75,
                'p90': self.percentile_90
            },
            'calculated_at': self.calculated_at.isoformat() if self.calculated_at else None
        }


class RevenueForecast(db.Model):
    """Revenue forecasting and predictions"""
    __tablename__ = 'revenue_forecasts'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Forecast Period
    forecast_date = db.Column(db.Date, nullable=False)
    forecast_period = db.Column(db.String(20))  # week, month, quarter
    
    # Predicted Values
    predicted_revenue = db.Column(db.Float)
    predicted_bookings = db.Column(db.Integer)
    predicted_new_clients = db.Column(db.Integer)
    
    # Confidence Intervals
    revenue_lower_bound = db.Column(db.Float)
    revenue_upper_bound = db.Column(db.Float)
    confidence_level = db.Column(db.Float, default=0.95)  # 95% confidence
    
    # Model Info
    model_type = db.Column(db.String(50))  # linear, arima, prophet, ml
    model_accuracy = db.Column(db.Float)  # R-squared or similar
    training_period_days = db.Column(db.Integer)
    
    # Actual Values (filled in after period ends)
    actual_revenue = db.Column(db.Float)
    actual_bookings = db.Column(db.Integer)
    forecast_error = db.Column(db.Float)  # percentage
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='revenue_forecasts')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'forecast_date': self.forecast_date.isoformat() if self.forecast_date else None,
            'forecast_period': self.forecast_period,
            'predictions': {
                'revenue': self.predicted_revenue,
                'bookings': self.predicted_bookings,
                'new_clients': self.predicted_new_clients
            },
            'confidence': {
                'lower_bound': self.revenue_lower_bound,
                'upper_bound': self.revenue_upper_bound,
                'level': self.confidence_level
            },
            'model': {
                'type': self.model_type,
                'accuracy': self.model_accuracy,
                'training_days': self.training_period_days
            },
            'actuals': {
                'revenue': self.actual_revenue,
                'bookings': self.actual_bookings,
                'error': self.forecast_error
            },
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
