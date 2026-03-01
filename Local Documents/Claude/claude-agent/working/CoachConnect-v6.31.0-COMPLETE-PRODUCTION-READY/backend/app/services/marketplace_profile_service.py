"""
Marketplace Profile Service - v6.14.0
Coach profile creation, management, and optimization
"""

import logging
from datetime import datetime
from typing import Dict, List, Optional
import re

logger = logging.getLogger(__name__)


class ProfileService:
    """Service for coach profile management"""
    
    @classmethod
    def create_profile(
        cls,
        coach_id: int,
        headline: str,
        bio: str,
        specializations: List[str],
        **kwargs
    ) -> 'CoachProfile':
        """Create public coach profile"""
        from app.models.marketplace_profile_models import CoachProfile
        from app import db
        
        # Generate SEO-friendly slug
        slug = cls._generate_slug(kwargs.get('first_name', ''), kwargs.get('last_name', ''), specializations[0] if specializations else 'coach')
        
        profile = CoachProfile(
            coach_id=coach_id,
            headline=headline,
            bio=bio,
            specializations=specializations,
            slug=slug,
            is_public=False,  # Start as draft
            **kwargs
        )
        
        # Generate SEO metadata
        profile.meta_title = cls._generate_meta_title(headline, specializations)
        profile.meta_description = cls._generate_meta_description(bio)
        profile.keywords = cls._extract_keywords(bio, specializations)
        
        db.session.add(profile)
        db.session.commit()
        
        logger.info(f"Created profile for coach {coach_id}")
        return profile
    
    @classmethod
    def publish_profile(cls, profile_id: int) -> bool:
        """Publish profile to marketplace"""
        from app.models.marketplace_profile_models import CoachProfile
        from app import db
        
        profile = CoachProfile.query.get(profile_id)
        if not profile:
            return False
        
        # Validation
        if not cls._validate_profile(profile):
            raise ValueError("Profile incomplete - missing required fields")
        
        profile.is_public = True
        profile.published_at = datetime.utcnow()
        
        db.session.commit()
        
        logger.info(f"Published profile {profile_id}")
        return True
    
    @classmethod
    def _validate_profile(cls, profile: 'CoachProfile') -> bool:
        """Validate profile completeness"""
        required_fields = [
            profile.headline,
            profile.bio,
            profile.specializations,
            profile.profile_photo_url,
            profile.city,
            profile.country
        ]
        
        return all(required_fields) and len(profile.bio) >= 200
    
    @classmethod
    def add_portfolio_item(
        cls,
        coach_id: int,
        title: str,
        item_type: str,
        **kwargs
    ) -> 'CoachPortfolioItem':
        """Add item to portfolio"""
        from app.models.marketplace_profile_models import CoachPortfolioItem
        from app import db
        
        # Get current max display order
        max_order = db.session.query(
            db.func.max(CoachPortfolioItem.display_order)
        ).filter_by(coach_id=coach_id).scalar() or 0
        
        item = CoachPortfolioItem(
            coach_id=coach_id,
            title=title,
            item_type=item_type,
            display_order=max_order + 1,
            **kwargs
        )
        
        db.session.add(item)
        db.session.commit()
        
        return item
    
    @classmethod
    def set_availability(
        cls,
        coach_id: int,
        date,
        start_time,
        end_time,
        session_type: str,
        price: float
    ) -> 'CoachAvailability':
        """Set availability slot"""
        from app.models.marketplace_profile_models import CoachAvailability
        from app import db
        
        availability = CoachAvailability(
            coach_id=coach_id,
            date=date,
            start_time=start_time,
            end_time=end_time,
            session_type=session_type,
            price=price,
            is_available=True
        )
        
        db.session.add(availability)
        db.session.commit()
        
        return availability
    
    @classmethod
    def track_profile_view(
        cls,
        coach_id: int,
        viewer_id: int = None,
        source_type: str = None,
        **kwargs
    ):
        """Track profile view"""
        from app.models.marketplace_discovery_models import CoachProfileView
        from app.models.marketplace_profile_models import CoachProfile
        from app import db
        
        view = CoachProfileView(
            coach_id=coach_id,
            viewer_id=viewer_id,
            source_type=source_type,
            **kwargs
        )
        
        db.session.add(view)
        
        # Update profile view count
        profile = CoachProfile.query.get_by_coach_id(coach_id)
        if profile:
            profile.profile_views += 1
        
        db.session.commit()
    
    @classmethod
    def update_marketplace_score(cls, coach_id: int):
        """Calculate and update marketplace ranking score"""
        from app.models.marketplace_profile_models import CoachProfile
        from app import db
        
        profile = CoachProfile.query.filter_by(coach_id=coach_id).first()
        if not profile:
            return
        
        score = 0
        
        # Rating component (0-30 points)
        if profile.total_reviews > 0:
            score += (profile.average_rating / 5.0) * 20
            # Bonus for number of reviews
            review_bonus = min(profile.total_reviews / 10, 10)
            score += review_bonus
        
        # Completion component (0-25 points)
        completion = 0
        if profile.bio and len(profile.bio) >= 200: completion += 5
        if profile.intro_video_url: completion += 5
        if profile.certifications: completion += 5
        if profile.profile_photo_url: completion += 5
        if len(profile.specializations or []) >= 3: completion += 5
        score += completion
        
        # Activity component (0-25 points)
        if profile.total_clients_coached:
            score += min(profile.total_clients_coached / 20, 15)
        if profile.is_accepting_clients:
            score += 5
        if profile.offers_free_consultation:
            score += 5
        
        # Response time component (0-10 points)
        if profile.typical_response_time_hours:
            if profile.typical_response_time_hours <= 1:
                score += 10
            elif profile.typical_response_time_hours <= 4:
                score += 7
            elif profile.typical_response_time_hours <= 24:
                score += 5
        
        # Verification component (0-10 points)
        if profile.is_verified:
            score += 10
        
        profile.marketplace_score = score
        db.session.commit()
        
        logger.info(f"Updated marketplace score for coach {coach_id}: {score}")
    
    @classmethod
    def _generate_slug(cls, first_name: str, last_name: str, specialty: str) -> str:
        """Generate SEO-friendly URL slug"""
        base = f"{first_name}-{last_name}-{specialty}".lower()
        base = re.sub(r'[^a-z0-9]+', '-', base)
        base = base.strip('-')
        
        # Ensure uniqueness
        from app.models.marketplace_profile_models import CoachProfile
        slug = base
        counter = 1
        while CoachProfile.query.filter_by(slug=slug).first():
            slug = f"{base}-{counter}"
            counter += 1
        
        return slug
    
    @classmethod
    def _generate_meta_title(cls, headline: str, specializations: List[str]) -> str:
        """Generate SEO meta title"""
        spec = specializations[0] if specializations else "Coach"
        return f"{headline} | {spec.title()} Coach | CoachConnect"[:60]
    
    @classmethod
    def _generate_meta_description(cls, bio: str) -> str:
        """Generate SEO meta description"""
        # Take first 150 chars of bio
        desc = bio[:150].rsplit(' ', 1)[0] if len(bio) > 150 else bio
        return desc + "..."
    
    @classmethod
    def _extract_keywords(cls, bio: str, specializations: List[str]) -> List[str]:
        """Extract SEO keywords"""
        keywords = specializations.copy()
        
        # Common coaching keywords
        common_keywords = [
            'coach', 'coaching', 'training', 'personal', 'fitness',
            'wellness', 'life', 'business', 'health', 'transformation'
        ]
        
        bio_lower = bio.lower()
        for keyword in common_keywords:
            if keyword in bio_lower and keyword not in keywords:
                keywords.append(keyword)
        
        return keywords[:10]  # Limit to 10 keywords
    
    @classmethod
    def get_profile_analytics(cls, coach_id: int, days: int = 30) -> Dict:
        """Get profile performance analytics"""
        from app.models.marketplace_discovery_models import CoachProfileView
        from app.models.marketplace_profile_models import CoachProfile
        from datetime import timedelta
        
        profile = CoachProfile.query.filter_by(coach_id=coach_id).first()
        if not profile:
            return {}
        
        since = datetime.utcnow() - timedelta(days=days)
        
        views = CoachProfileView.query.filter_by(coach_id=coach_id).filter(
            CoachProfileView.viewed_at >= since
        ).all()
        
        total_views = len(views)
        unique_viewers = len(set(v.viewer_id for v in views if v.viewer_id))
        avg_time = sum(v.time_on_page_seconds or 0 for v in views) / len(views) if views else 0
        book_clicks = sum(1 for v in views if v.clicked_book_button)
        conversions = sum(1 for v in views if v.resulted_in_booking)
        
        return {
            'period_days': days,
            'profile': {
                'views': total_views,
                'unique_viewers': unique_viewers,
                'avg_time_seconds': round(avg_time),
                'book_clicks': book_clicks,
                'conversions': conversions,
                'conversion_rate': round((conversions / total_views * 100), 2) if total_views > 0 else 0
            },
            'overall': {
                'total_views': profile.profile_views,
                'total_reviews': profile.total_reviews,
                'average_rating': profile.average_rating,
                'marketplace_score': profile.marketplace_score
            }
        }
