"""
A/B Testing & Experimentation Models - v6.10.0
Framework for testing pricing, features, and messaging
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class ABTest(db.Model):
    """A/B test experiments"""
    __tablename__ = 'ab_tests'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Test Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    test_type = db.Column(db.String(50))  # pricing, feature, messaging, ui
    
    # Variants
    control_variant = db.Column(JSON, nullable=False)
    # Example: {"name": "Control", "price": 100, "description": "Standard pricing"}
    test_variants = db.Column(JSON, nullable=False)
    # Example: [
    #   {"name": "Variant A", "price": 80, "description": "20% discount"},
    #   {"name": "Variant B", "price": 120, "description": "Premium pricing"}
    # ]
    
    # Goals
    primary_metric = db.Column(db.String(100))  # conversion_rate, revenue, bookings
    secondary_metrics = db.Column(JSON, default=[])
    success_criteria = db.Column(db.String(255))  # e.g., "10% increase in conversion"
    
    # Status
    status = db.Column(db.String(50), default='draft')  # draft, running, paused, completed
    start_date = db.Column(db.DateTime)
    end_date = db.Column(db.DateTime)
    
    # Settings
    traffic_allocation = db.Column(JSON)  # Percentage for each variant
    min_sample_size = db.Column(db.Integer, default=100)
    confidence_level = db.Column(db.Float, default=0.95)
    
    # Results
    winning_variant = db.Column(db.String(50))
    confidence_score = db.Column(db.Float)
    is_statistically_significant = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='ab_tests')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'test_type': self.test_type,
            'variants': {
                'control': self.control_variant,
                'test': self.test_variants
            },
            'goals': {
                'primary_metric': self.primary_metric,
                'secondary_metrics': self.secondary_metrics,
                'success_criteria': self.success_criteria
            },
            'status': self.status,
            'timeline': {
                'start': self.start_date.isoformat() if self.start_date else None,
                'end': self.end_date.isoformat() if self.end_date else None
            },
            'settings': {
                'traffic_allocation': self.traffic_allocation,
                'min_sample_size': self.min_sample_size,
                'confidence_level': self.confidence_level
            },
            'results': {
                'winner': self.winning_variant,
                'confidence': self.confidence_score,
                'is_significant': self.is_statistically_significant
            },
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class ABTestVariantExposure(db.Model):
    """Track which users saw which variant"""
    __tablename__ = 'ab_test_variant_exposures'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    test_id = db.Column(db.Integer, db.ForeignKey('ab_tests.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Exposure Info
    variant_name = db.Column(db.String(50), nullable=False)
    variant_data = db.Column(JSON)  # The actual variant shown
    
    # Conversion Tracking
    converted = db.Column(db.Boolean, default=False)
    conversion_value = db.Column(db.Float)
    conversion_at = db.Column(db.DateTime)
    
    # Metadata
    user_agent = db.Column(db.String(500))
    ip_address = db.Column(db.String(45))
    
    # Timestamps
    exposed_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    # Relationships
    test = db.relationship('ABTest', backref='exposures')
    user = db.relationship('User', backref='ab_test_exposures')
    
    def to_dict(self):
        return {
            'id': self.id,
            'test_id': self.test_id,
            'user_id': self.user_id,
            'variant_name': self.variant_name,
            'variant_data': self.variant_data,
            'converted': self.converted,
            'conversion_value': self.conversion_value,
            'conversion_at': self.conversion_at.isoformat() if self.conversion_at else None,
            'exposed_at': self.exposed_at.isoformat() if self.exposed_at else None
        }


class ABTestResult(db.Model):
    """Aggregated results per variant"""
    __tablename__ = 'ab_test_results'
    
    id = db.Column(db.Integer, primary_key=True)
    test_id = db.Column(db.Integer, db.ForeignKey('ab_tests.id'), nullable=False)
    
    # Variant Info
    variant_name = db.Column(db.String(50), nullable=False)
    is_control = db.Column(db.Boolean, default=False)
    
    # Sample Metrics
    total_exposures = db.Column(db.Integer, default=0)
    total_conversions = db.Column(db.Integer, default=0)
    conversion_rate = db.Column(db.Float, default=0)
    
    # Revenue Metrics
    total_revenue = db.Column(db.Float, default=0)
    avg_revenue_per_user = db.Column(db.Float, default=0)
    avg_revenue_per_conversion = db.Column(db.Float, default=0)
    
    # Statistical Analysis
    std_error = db.Column(db.Float)
    confidence_interval_lower = db.Column(db.Float)
    confidence_interval_upper = db.Column(db.Float)
    p_value = db.Column(db.Float)
    
    # Comparison to Control
    lift_percentage = db.Column(db.Float)  # % improvement over control
    is_winner = db.Column(db.Boolean, default=False)
    
    # Timestamps
    calculated_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    test = db.relationship('ABTest', backref='results')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('test_id', 'variant_name', name='uq_test_variant_result'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'test_id': self.test_id,
            'variant_name': self.variant_name,
            'is_control': self.is_control,
            'sample': {
                'exposures': self.total_exposures,
                'conversions': self.total_conversions,
                'conversion_rate': self.conversion_rate
            },
            'revenue': {
                'total': self.total_revenue,
                'per_user': self.avg_revenue_per_user,
                'per_conversion': self.avg_revenue_per_conversion
            },
            'statistics': {
                'std_error': self.std_error,
                'confidence_interval': [self.confidence_interval_lower, self.confidence_interval_upper],
                'p_value': self.p_value
            },
            'comparison': {
                'lift_percentage': self.lift_percentage,
                'is_winner': self.is_winner
            },
            'calculated_at': self.calculated_at.isoformat() if self.calculated_at else None
        }
