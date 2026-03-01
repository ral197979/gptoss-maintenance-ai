"""
Favorite Model - User Favorites
CoachConnect v6.0.0

Database model for user favorite listings
"""

from app import db
from datetime import datetime


class Favorite(db.Model):
    """User Favorite Listings"""
    
    __tablename__ = 'favorites'
    
    id = db.Column(db.Integer, primary_key=True)
    tenant_id = db.Column(db.Integer, db.ForeignKey('tenants.id'), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    listing_id = db.Column(db.Integer, db.ForeignKey('listings.id'), nullable=False)
    notes = db.Column(db.Text, default='')
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Soft delete
    is_deleted = db.Column(db.Boolean, default=False, nullable=False)
    deleted_at = db.Column(db.DateTime)
    
    # Relationships
    user = db.relationship('User', backref=db.backref('favorites', lazy='dynamic'))
    listing = db.relationship('Listing', backref=db.backref('favorited_by', lazy='dynamic'))
    
    # Indexes
    __table_args__ = (
        db.Index('idx_user_listing', 'user_id', 'listing_id'),
        db.Index('idx_user_deleted', 'user_id', 'is_deleted'),
        {'extend_existing': True},
    )
    
    def __repr__(self):
        return f'<Favorite user_id={self.user_id} listing_id={self.listing_id}>'
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'id': self.id,
            'user_id': self.user_id,
            'listing_id': self.listing_id,
            'notes': self.notes,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
            'is_deleted': self.is_deleted
        }
