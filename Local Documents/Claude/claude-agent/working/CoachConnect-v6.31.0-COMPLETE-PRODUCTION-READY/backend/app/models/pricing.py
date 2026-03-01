"""Pricing Models - v6.3.0"""
from app import db
from datetime import datetime

class PricingTier(db.Model):
    __tablename__ = 'pricing_tiers'
    __table_args__ = {'extend_existing': True}
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    min_minutes = db.Column(db.Integer)
    price_per_hour = db.Column(db.Numeric(10, 2))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
