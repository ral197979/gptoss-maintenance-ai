"""API Usage Tracking Model"""
from app import db
from datetime import datetime

class APIUsage(db.Model):
    __tablename__ = 'api_usage'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    api_key_id = db.Column(db.Integer, db.ForeignKey('api_keys.id'), nullable=False)
    
    endpoint = db.Column(db.String(200), nullable=False)
    method = db.Column(db.String(10))
    status_code = db.Column(db.Integer)
    response_time = db.Column(db.Float)  # milliseconds
    
    ip_address = db.Column(db.String(50))
    user_agent = db.Column(db.String(500))
    
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    
    api_key = db.relationship('APIKey', backref=db.backref('usage_logs', lazy='dynamic'))
    
    def to_dict(self):
        return {
            'endpoint': self.endpoint,
            'method': self.method,
            'status_code': self.status_code,
            'response_time': self.response_time,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None
        }
