"""
Marketplace Review & Verification Models - v6.14.0
Reviews, ratings, verification badges, and trust indicators
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class CoachReview(db.Model):
    """Client reviews for coaches"""
    __tablename__ = 'coach_reviews'
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    
    # Rating
    overall_rating = db.Column(db.Integer, nullable=False)  # 1-5 stars
    communication_rating = db.Column(db.Integer)  # 1-5
    expertise_rating = db.Column(db.Integer)  # 1-5
    results_rating = db.Column(db.Integer)  # 1-5
    value_rating = db.Column(db.Integer)  # 1-5
    
    # Review Content
    title = db.Column(db.String(255))
    review_text = db.Column(db.Text, nullable=False)
    
    # Results
    results_achieved = db.Column(JSON, default=[])  # ["Lost 20 lbs", "Completed marathon"]
    would_recommend = db.Column(db.Boolean)
    
    # Verification
    is_verified = db.Column(db.Boolean, default=False)  # Verified real client
    verified_purchase = db.Column(db.Boolean, default=False)  # Actually paid
    
    # Media
    photos = db.Column(JSON, default=[])  # URLs to before/after photos
    
    # Status
    status = db.Column(db.String(50), default='pending')  # pending, published, hidden, flagged
    is_featured = db.Column(db.Boolean, default=False)
    
    # Engagement
    helpful_count = db.Column(db.Integer, default=0)  # "Was this helpful?" votes
    
    # Coach Response
    coach_response = db.Column(db.Text)
    coach_responded_at = db.Column(db.DateTime)
    
    # Moderation
    flagged_count = db.Column(db.Integer, default=0)
    flag_reason = db.Column(db.String(255))
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    published_at = db.Column(db.DateTime)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='received_reviews')
    client = db.relationship('User', foreign_keys=[client_id], backref='written_reviews')
    booking = db.relationship('Booking', backref='review')
    
    # Unique constraint - one review per booking
    __table_args__ = (
        db.UniqueConstraint('booking_id', name='uq_booking_review'),
        {'extend_existing': True},
    )
    
    def to_dict(self, include_client=True):
        data = {
            'id': self.id,
            'coach_id': self.coach_id,
            'ratings': {
                'overall': self.overall_rating,
                'communication': self.communication_rating,
                'expertise': self.expertise_rating,
                'results': self.results_rating,
                'value': self.value_rating
            },
            'title': self.title,
            'review_text': self.review_text,
            'results_achieved': self.results_achieved,
            'would_recommend': self.would_recommend,
            'is_verified': self.is_verified,
            'verified_purchase': self.verified_purchase,
            'photos': self.photos,
            'is_featured': self.is_featured,
            'helpful_count': self.helpful_count,
            'coach_response': self.coach_response,
            'coach_responded_at': self.coach_responded_at.isoformat() if self.coach_responded_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
        
        if include_client:
            data['client_id'] = self.client_id
            # Would include client name/photo in real implementation
        
        return data


class CoachVerification(db.Model):
    """Coach verification and trust badges"""
    __tablename__ = 'coach_verifications'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, unique=True)
    
    # Identity Verification
    identity_verified = db.Column(db.Boolean, default=False)
    identity_verified_at = db.Column(db.DateTime)
    identity_method = db.Column(db.String(50))  # government_id, video_call, third_party
    
    # Background Check
    background_check_completed = db.Column(db.Boolean, default=False)
    background_check_at = db.Column(db.DateTime)
    background_check_provider = db.Column(db.String(100))
    background_check_status = db.Column(db.String(50))  # clear, pending, failed
    
    # Professional Verification
    certifications_verified = db.Column(db.Boolean, default=False)
    certifications_verified_at = db.Column(db.DateTime)
    verified_certifications = db.Column(JSON, default=[])
    
    # Insurance
    has_liability_insurance = db.Column(db.Boolean, default=False)
    insurance_verified_at = db.Column(db.DateTime)
    insurance_provider = db.Column(db.String(255))
    insurance_expiry = db.Column(db.Date)
    
    # Business Verification
    business_verified = db.Column(db.Boolean, default=False)
    business_name = db.Column(db.String(255))
    business_registration = db.Column(db.String(255))
    tax_id_verified = db.Column(db.Boolean, default=False)
    
    # Platform Activity
    email_verified = db.Column(db.Boolean, default=False)
    phone_verified = db.Column(db.Boolean, default=False)
    payment_verified = db.Column(db.Boolean, default=False)
    
    # Trust Score
    trust_score = db.Column(db.Float, default=0)  # 0-100
    verification_level = db.Column(db.String(50))  # basic, standard, premium, elite
    
    # Documents
    uploaded_documents = db.Column(JSON, default=[])
    # [{"type": "government_id", "status": "approved", "uploaded_at": "..."}]
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='verification')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'identity': {
                'verified': self.identity_verified,
                'verified_at': self.identity_verified_at.isoformat() if self.identity_verified_at else None,
                'method': self.identity_method
            },
            'background_check': {
                'completed': self.background_check_completed,
                'status': self.background_check_status,
                'checked_at': self.background_check_at.isoformat() if self.background_check_at else None
            },
            'certifications': {
                'verified': self.certifications_verified,
                'list': self.verified_certifications
            },
            'insurance': {
                'has_insurance': self.has_liability_insurance,
                'verified_at': self.insurance_verified_at.isoformat() if self.insurance_verified_at else None,
                'expiry': self.insurance_expiry.isoformat() if self.insurance_expiry else None
            },
            'business': {
                'verified': self.business_verified,
                'name': self.business_name
            },
            'platform': {
                'email_verified': self.email_verified,
                'phone_verified': self.phone_verified,
                'payment_verified': self.payment_verified
            },
            'trust_score': self.trust_score,
            'verification_level': self.verification_level
        }


class CoachBadge(db.Model):
    """Achievement badges for coaches"""
    __tablename__ = 'coach_badges'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Badge Info
    name = db.Column(db.String(100), unique=True, nullable=False)
    display_name = db.Column(db.String(100), nullable=False)
    description = db.Column(db.Text)
    badge_type = db.Column(db.String(50))  # achievement, milestone, verification, specialty
    
    # Display
    icon_url = db.Column(db.String(500))
    color = db.Column(db.String(7))  # Hex color
    display_order = db.Column(db.Integer, default=0)
    
    # Criteria
    criteria = db.Column(JSON, default={})
    # Example: {"min_reviews": 50, "min_rating": 4.5, "min_clients": 100}
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_automated = db.Column(db.Boolean, default=True)  # Auto-award vs manual
    
    # Stats
    awarded_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'display_name': self.display_name,
            'description': self.description,
            'badge_type': self.badge_type,
            'icon_url': self.icon_url,
            'color': self.color,
            'criteria': self.criteria,
            'awarded_count': self.awarded_count
        }


class CoachBadgeAward(db.Model):
    """Awarded badges to coaches"""
    __tablename__ = 'coach_badge_awards'
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    badge_id = db.Column(db.Integer, db.ForeignKey('coach_badges.id'), nullable=False)
    
    # Award Details
    awarded_for = db.Column(db.Text)  # Specific reason
    awarded_by = db.Column(db.Integer, db.ForeignKey('users.id'))  # If manual
    
    # Display
    is_visible = db.Column(db.Boolean, default=True)
    display_on_profile = db.Column(db.Boolean, default=True)
    display_order = db.Column(db.Integer, default=0)
    
    # Timestamps
    awarded_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='badges')
    badge = db.relationship('CoachBadge', backref='awards')
    awarded_by_user = db.relationship('User', foreign_keys=[awarded_by], backref='badges_awarded')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('coach_id', 'badge_id', name='uq_coach_badge'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'badge_id': self.badge_id,
            'awarded_for': self.awarded_for,
            'is_visible': self.is_visible,
            'display_on_profile': self.display_on_profile,
            'awarded_at': self.awarded_at.isoformat() if self.awarded_at else None
        }


class ReviewHelpful(db.Model):
    """Track "helpful" votes on reviews"""
    __tablename__ = 'review_helpful_votes'
    
    id = db.Column(db.Integer, primary_key=True)
    review_id = db.Column(db.Integer, db.ForeignKey('coach_reviews.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Vote
    is_helpful = db.Column(db.Boolean, nullable=False)
    
    # Timestamp
    voted_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    review = db.relationship('CoachReview', backref='helpful_votes')
    user = db.relationship('User', backref='review_votes')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('review_id', 'user_id', name='uq_review_user_vote'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'review_id': self.review_id,
            'user_id': self.user_id,
            'is_helpful': self.is_helpful,
            'voted_at': self.voted_at.isoformat() if self.voted_at else None
        }
