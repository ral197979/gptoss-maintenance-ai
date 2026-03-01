"""Notification Campaign Model"""
from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSONB

class NotificationCampaign(db.Model):
    __tablename__ = 'notification_campaigns'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    tenant_id = db.Column(db.Integer, db.ForeignKey('tenants.id'))
    created_by = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    name = db.Column(db.String(200), nullable=False)
    title = db.Column(db.String(200), nullable=False)
    body = db.Column(db.Text, nullable=False)
    
    target_platform = db.Column(db.String(20))  # null = all, 'ios', 'android', 'web'
    target_users = db.Column(JSONB)  # user IDs or segments
    
    status = db.Column(db.String(20), default='draft')  # draft, scheduled, sent, failed
    scheduled_at = db.Column(db.DateTime)
    sent_at = db.Column(db.DateTime)
    
    recipients_count = db.Column(db.Integer, default=0)
    delivered_count = db.Column(db.Integer, default=0)
    failed_count = db.Column(db.Integer, default=0)
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'title': self.title,
            'body': self.body,
            'status': self.status,
            'scheduled_at': self.scheduled_at.isoformat() if self.scheduled_at else None,
            'recipients_count': self.recipients_count,
            'delivered_count': self.delivered_count
        }
