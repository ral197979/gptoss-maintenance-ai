"""
Marketplace Review & Discovery Services - v6.14.0
Review management, search, recommendations, and discovery algorithms
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class ReviewService:
    """Service for review management"""
    
    @classmethod
    def create_review(
        cls,
        coach_id: int,
        client_id: int,
        booking_id: int,
        overall_rating: int,
        review_text: str,
        **kwargs
    ) -> 'CoachReview':
        """Create client review"""
        from app.models.marketplace_review_models import CoachReview
        from app.models.marketplace_profile_models import CoachProfile
        from app import db
        
        # Check if already reviewed
        existing = CoachReview.query.filter_by(booking_id=booking_id).first()
        if existing:
            raise ValueError("Booking already reviewed")
        
        review = CoachReview(
            coach_id=coach_id,
            client_id=client_id,
            booking_id=booking_id,
            overall_rating=overall_rating,
            review_text=review_text,
            is_verified=True,  # Verified if linked to booking
            verified_purchase=True,
            status='published',
            published_at=datetime.utcnow(),
            **kwargs
        )
        
        db.session.add(review)
        
        # Update coach profile stats
        cls._update_review_stats(coach_id)
        
        db.session.commit()
        
        logger.info(f"Created review for coach {coach_id} from client {client_id}")
        return review
    
    @classmethod
    def add_coach_response(
        cls,
        review_id: int,
        coach_id: int,
        response_text: str
    ) -> bool:
        """Add coach response to review"""
        from app.models.marketplace_review_models import CoachReview
        from app import db
        
        review = CoachReview.query.get(review_id)
        if not review or review.coach_id != coach_id:
            return False
        
        review.coach_response = response_text
        review.coach_responded_at = datetime.utcnow()
        
        db.session.commit()
        return True
    
    @classmethod
    def mark_helpful(cls, review_id: int, user_id: int, is_helpful: bool = True):
        """Mark review as helpful"""
        from app.models.marketplace_review_models import CoachReview, ReviewHelpful
        from app import db
        
        # Check if already voted
        existing = ReviewHelpful.query.filter_by(
            review_id=review_id,
            user_id=user_id
        ).first()
        
        if existing:
            existing.is_helpful = is_helpful
        else:
            vote = ReviewHelpful(
                review_id=review_id,
                user_id=user_id,
                is_helpful=is_helpful
            )
            db.session.add(vote)
        
        # Update helpful count
        review = CoachReview.query.get(review_id)
        if review:
            review.helpful_count = ReviewHelpful.query.filter_by(
                review_id=review_id,
                is_helpful=True
            ).count()
        
        db.session.commit()
    
    @classmethod
    def _update_review_stats(cls, coach_id: int):
        """Update coach review statistics"""
        from app.models.marketplace_review_models import CoachReview
        from app.models.marketplace_profile_models import CoachProfile
        from app import db
        
        reviews = CoachReview.query.filter_by(
            coach_id=coach_id,
            status='published'
        ).all()
        
        if not reviews:
            return
        
        profile = CoachProfile.query.filter_by(coach_id=coach_id).first()
        if not profile:
            return
        
        profile.total_reviews = len(reviews)
        profile.average_rating = sum(r.overall_rating for r in reviews) / len(reviews)
        
        db.session.commit()
    
    @classmethod
    def get_coach_reviews(
        cls,
        coach_id: int,
        limit: int = 10,
        offset: int = 0,
        sort_by: str = 'recent'
    ) -> List[Dict]:
        """Get reviews for coach"""
        from app.models.marketplace_review_models import CoachReview
        
        query = CoachReview.query.filter_by(
            coach_id=coach_id,
            status='published'
        )
        
        if sort_by == 'recent':
            query = query.order_by(CoachReview.created_at.desc())
        elif sort_by == 'rating_high':
            query = query.order_by(CoachReview.overall_rating.desc())
        elif sort_by == 'rating_low':
            query = query.order_by(CoachReview.overall_rating.asc())
        elif sort_by == 'helpful':
            query = query.order_by(CoachReview.helpful_count.desc())
        
        reviews = query.limit(limit).offset(offset).all()
        return [r.to_dict() for r in reviews]


class DiscoveryService:
    """Service for marketplace search and discovery"""
    
    @classmethod
    def search_coaches(
        cls,
        query: str = None,
        filters: Dict = None,
        page: int = 1,
        per_page: int = 20
    ) -> Tuple[List[Dict], int]:
        """Search coaches with filters"""
        from app.models.marketplace_profile_models import CoachProfile
        from app import db
        
        # Base query
        q = CoachProfile.query.filter_by(
            is_public=True,
            is_accepting_clients=True
        )
        
        # Text search
        if query:
            search_pattern = f"%{query.lower()}%"
            q = q.filter(
                db.or_(
                    CoachProfile.headline.ilike(search_pattern),
                    CoachProfile.bio.ilike(search_pattern),
                    CoachProfile.specializations.contains([query.lower()])
                )
            )
        
        # Filters
        if filters:
            if 'specialty' in filters:
                q = q.filter(CoachProfile.specializations.contains([filters['specialty']]))
            
            if 'location' in filters:
                q = q.filter(
                    db.or_(
                        CoachProfile.city.ilike(f"%{filters['location']}%"),
                        CoachProfile.state.ilike(f"%{filters['location']}%")
                    )
                )
            
            if 'min_rating' in filters:
                q = q.filter(CoachProfile.average_rating >= filters['min_rating'])
            
            if 'max_price' in filters:
                q = q.filter(CoachProfile.starting_price <= filters['max_price'])
            
            if 'offers_online' in filters:
                q = q.filter(CoachProfile.offers_online == filters['offers_online'])
            
            if 'verified_only' in filters and filters['verified_only']:
                q = q.filter(CoachProfile.is_verified == True)
            
            if 'free_consultation' in filters and filters['free_consultation']:
                q = q.filter(CoachProfile.offers_free_consultation == True)
        
        # Sort by marketplace score by default
        q = q.order_by(
            CoachProfile.is_featured.desc(),
            CoachProfile.marketplace_score.desc()
        )
        
        # Pagination
        total = q.count()
        offset = (page - 1) * per_page
        coaches = q.limit(per_page).offset(offset).all()
        
        # Log search
        cls._log_search(query, filters, total)
        
        return [c.to_dict() for c in coaches], total
    
    @classmethod
    def get_recommendations(
        cls,
        user_id: int = None,
        limit: int = 10
    ) -> List[Dict]:
        """Get personalized coach recommendations"""
        from app.models.marketplace_profile_models import CoachProfile
        
        # Simple recommendation: top-rated, available coaches
        # In production, this would use ML/collaborative filtering
        
        coaches = CoachProfile.query.filter_by(
            is_public=True,
            is_accepting_clients=True
        ).order_by(
            CoachProfile.average_rating.desc(),
            CoachProfile.total_reviews.desc()
        ).limit(limit).all()
        
        return [c.to_dict() for c in coaches]
    
    @classmethod
    def get_similar_coaches(cls, coach_id: int, limit: int = 5) -> List[Dict]:
        """Get similar coaches"""
        from app.models.marketplace_profile_models import CoachProfile
        from app import db
        
        # Get coach's specializations
        coach = CoachProfile.query.filter_by(coach_id=coach_id).first()
        if not coach or not coach.specializations:
            return []
        
        # Find coaches with overlapping specializations
        similar = CoachProfile.query.filter(
            CoachProfile.coach_id != coach_id,
            CoachProfile.is_public == True,
            CoachProfile.is_accepting_clients == True
        ).filter(
            CoachProfile.specializations.overlap(coach.specializations)
        ).order_by(
            CoachProfile.marketplace_score.desc()
        ).limit(limit).all()
        
        return [c.to_dict() for c in similar]
    
    @classmethod
    def get_trending_coaches(cls, limit: int = 10) -> List[Dict]:
        """Get trending coaches (based on recent activity)"""
        from app.models.marketplace_profile_models import CoachProfile
        from app.models.marketplace_discovery_models import CoachProfileView
        
        # Coaches with most views in last 7 days
        since = datetime.utcnow() - timedelta(days=7)
        
        trending_ids = db.session.query(
            CoachProfileView.coach_id,
            db.func.count(CoachProfileView.id).label('view_count')
        ).filter(
            CoachProfileView.viewed_at >= since
        ).group_by(
            CoachProfileView.coach_id
        ).order_by(
            db.desc('view_count')
        ).limit(limit).all()
        
        coach_ids = [t[0] for t in trending_ids]
        
        coaches = CoachProfile.query.filter(
            CoachProfile.coach_id.in_(coach_ids),
            CoachProfile.is_public == True
        ).all()
        
        # Sort by original order
        coach_dict = {c.coach_id: c for c in coaches}
        sorted_coaches = [coach_dict[cid] for cid in coach_ids if cid in coach_dict]
        
        return [c.to_dict() for c in sorted_coaches]
    
    @classmethod
    def _log_search(cls, query: str, filters: Dict, results_count: int):
        """Log search for analytics"""
        from app.models.marketplace_discovery_models import MarketplaceSearch
        from app import db
        
        search = MarketplaceSearch(
            search_query=query,
            filters=filters or {},
            results_count=results_count
        )
        
        db.session.add(search)
        db.session.commit()
    
    @classmethod
    def capture_instant_booking_lead(
        cls,
        coach_id: int,
        name: str,
        email: str,
        phone: str = None,
        message: str = None
    ) -> 'InstantBookingLead':
        """Capture lead from instant booking"""
        from app.models.marketplace_discovery_models import InstantBookingLead
        from app import db
        
        lead = InstantBookingLead(
            coach_id=coach_id,
            name=name,
            email=email,
            phone=phone,
            message=message,
            expires_at=datetime.utcnow() + timedelta(days=7)
        )
        
        db.session.add(lead)
        db.session.commit()
        
        logger.info(f"Captured instant booking lead for coach {coach_id}")
        return lead
    
    @classmethod
    def get_marketplace_analytics(cls, days: int = 30) -> Dict:
        """Get overall marketplace analytics"""
        from app.models.marketplace_discovery_models import MarketplaceSearch, InstantBookingLead
        from app.models.marketplace_profile_models import CoachProfile
        from app.models.marketplace_review_models import CoachReview
        
        since = datetime.utcnow() - timedelta(days=days)
        
        # Search stats
        total_searches = MarketplaceSearch.query.filter(
            MarketplaceSearch.searched_at >= since
        ).count()
        
        # Lead stats
        total_leads = InstantBookingLead.query.filter(
            InstantBookingLead.created_at >= since
        ).count()
        
        converted_leads = InstantBookingLead.query.filter(
            InstantBookingLead.created_at >= since,
            InstantBookingLead.converted_to_booking == True
        ).count()
        
        # Review stats
        new_reviews = CoachReview.query.filter(
            CoachReview.created_at >= since,
            CoachReview.status == 'published'
        ).count()
        
        # Active coaches
        active_coaches = CoachProfile.query.filter_by(
            is_public=True,
            is_accepting_clients=True
        ).count()
        
        return {
            'period_days': days,
            'searches': {
                'total': total_searches,
                'per_day': round(total_searches / days, 1)
            },
            'leads': {
                'total': total_leads,
                'converted': converted_leads,
                'conversion_rate': round((converted_leads / total_leads * 100), 1) if total_leads > 0 else 0
            },
            'reviews': {
                'new_reviews': new_reviews
            },
            'coaches': {
                'active': active_coaches
            }
        }
