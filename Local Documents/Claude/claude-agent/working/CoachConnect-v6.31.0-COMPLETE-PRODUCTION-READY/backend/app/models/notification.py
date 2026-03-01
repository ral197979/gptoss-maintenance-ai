"""Notification Model - Push Notifications System"""
from app import db
from datetime import datetime

class Notification(db.Model):
    __tablename__ = 'notifications'
    __table_args__ = {'extend_existing': True}
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    title = db.Column(db.String(200), nullable=False)
    body = db.Column(db.Text, nullable=False)
    type = db.Column(db.String(50))  # 'booking', 'message', 'payment', 'system'
    data = db.Column(db.JSON)
    read = db.Column(db.Boolean, default=False)
    sent = db.Column(db.Boolean, default=False)
    sent_at = db.Column(db.DateTime)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    user = db.relationship('User', backref=db.backref('notifications', lazy='dynamic'))
    
    def to_dict(self):
        return {'id': self.id, 'title': self.title, 'body': self.body, 'type': self.type, 'read': self.read, 'created_at': self.created_at.isoformat() if self.created_at else None}

class PushSubscription(db.Model):
    __tablename__ = 'push_subscriptions'
    __table_args__ = {'extend_existing': True}
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    endpoint = db.Column(db.String(500), nullable=False)
    p256dh_key = db.Column(db.String(200))
    auth_key = db.Column(db.String(200))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    user = db.relationship('User', backref=db.backref('push_subscriptions', lazy='dynamic'))
