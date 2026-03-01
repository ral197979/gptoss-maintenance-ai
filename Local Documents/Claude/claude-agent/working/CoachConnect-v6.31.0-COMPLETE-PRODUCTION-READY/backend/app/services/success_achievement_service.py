"""
Success & Achievement Services - v6.9.0
Business logic for success stories, certificates, and achievement badges
"""

import logging
import uuid
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class SuccessStoryService:
    """Service for managing client success stories and transformations"""
    
    @classmethod
    def create_success_story(
        cls,
        client_id: int,
        coach_id: int,
        title: str,
        story_text: str,
        duration_days: int = None,
        start_date: date = None,
        metrics_before: Dict = None,
        metrics_after: Dict = None,
        testimonial_text: str = None,
        show_full_name: bool = False
    ) -> 'SuccessStory':
        """Create a success story"""
        from app.models.success_achievement_models import SuccessStory
        from app.models.marketplace_models import User
        from app import db
        
        client = User.query.get(client_id)
        
        # Generate client name display
        client_name_display = client.full_name if show_full_name else client.first_name
        
        story = SuccessStory(
            client_id=client_id,
            coach_id=coach_id,
            title=title,
            story_text=story_text,
            duration_days=duration_days,
            start_date=start_date,
            end_date=date.today() if start_date and duration_days else None,
            metrics_before=metrics_before or {},
            metrics_after=metrics_after or {},
            testimonial_text=testimonial_text,
            client_name_display=client_name_display,
            show_full_name=show_full_name
        )
        
        db.session.add(story)
        db.session.commit()
        
        logger.info(f"Created success story for client {client_id}")
        return story
    
    @classmethod
    def publish_story(cls, story_id: int, share_to_profile: bool = True, share_to_marketplace: bool = False) -> bool:
        """Publish a success story"""
        from app.models.success_achievement_models import SuccessStory
        from app import db
        
        story = SuccessStory.query.get(story_id)
        if not story:
            return False
        
        story.is_published = True
        story.published_at = datetime.utcnow()
        story.share_to_profile = share_to_profile
        story.share_to_marketplace = share_to_marketplace
        
        db.session.commit()
        return True


class CertificateService:
    """Service for generating and managing certificates"""
    
    @classmethod
    def create_certificate(
        cls,
        client_id: int,
        coach_id: int,
        title: str,
        program_name: str,
        program_duration: str = None,
        completion_date: date = None,
        certificate_type: str = 'completion',
        template_id: str = 'default',
        color_scheme: str = 'blue'
    ) -> 'Certificate':
        """
        Create a certificate
        
        Args:
            client_id: Recipient
            coach_id: Issuing coach
            title: Certificate title
            program_name: Program/course name
            program_duration: Duration display
            completion_date: Completion date
            certificate_type: Type (completion, achievement, mastery)
            template_id: Template to use
            color_scheme: Color scheme
            
        Returns:
            Certificate instance
        """
        from app.models.success_achievement_models import Certificate
        from app.models.marketplace_models import User
        from app import db
        
        coach = User.query.get(coach_id)
        
        # Generate unique certificate number
        cert_number = f"CC-{date.today().year}-{str(uuid.uuid4())[:8].upper()}"
        
        # Generate verification URL
        verification_url = f"https://coachconnect.com/verify/{cert_number}"
        
        certificate = Certificate(
            client_id=client_id,
            coach_id=coach_id,
            title=title,
            certificate_type=certificate_type,
            program_name=program_name,
            program_duration=program_duration,
            completion_date=completion_date or date.today(),
            template_id=template_id,
            color_scheme=color_scheme,
            coach_title=f"{coach.full_name}, Professional Coach",
            certificate_number=cert_number,
            verification_url=verification_url
        )
        
        db.session.add(certificate)
        db.session.commit()
        
        logger.info(f"Created certificate {cert_number} for client {client_id}")
        return certificate
    
    @classmethod
    def issue_certificate(cls, certificate_id: int) -> bool:
        """Issue a certificate (generate PDF and mark as issued)"""
        from app.models.success_achievement_models import Certificate
        from app import db
        
        certificate = Certificate.query.get(certificate_id)
        if not certificate:
            return False
        
        # In production: Generate PDF using template engine
        pdf_url = f"/storage/certificates/{certificate.certificate_number}.pdf"
        image_url = f"/storage/certificates/{certificate.certificate_number}.png"
        
        certificate.pdf_url = pdf_url
        certificate.image_url = image_url
        certificate.is_issued = True
        certificate.issued_at = datetime.utcnow()
        
        db.session.commit()
        
        logger.info(f"Issued certificate {certificate.certificate_number}")
        return True


class AchievementService:
    """Service for managing achievement badges"""
    
    @classmethod
    def check_and_award_badges(cls, client_id: int, trigger_type: str, trigger_value: int):
        """
        Check if any badges should be awarded based on achievement
        
        Args:
            client_id: Client to check
            trigger_type: Type of trigger (streak_days, goals_completed, sessions_attended)
            trigger_value: Current value of trigger
        """
        from app.models.success_achievement_models import AchievementBadge, ClientBadge
        from app import db
        
        # Find eligible badges
        eligible_badges = AchievementBadge.query.filter_by(
            criteria_type=trigger_type,
            is_active=True
        ).filter(
            AchievementBadge.criteria_value <= trigger_value
        ).all()
        
        for badge in eligible_badges:
            # Check if already earned
            existing = ClientBadge.query.filter_by(
                client_id=client_id,
                badge_id=badge.id
            ).first()
            
            if not existing:
                client_badge = ClientBadge(
                    client_id=client_id,
                    badge_id=badge.id,
                    unlocked_value=trigger_value,
                    unlock_context=f"{trigger_type}={trigger_value}"
                )
                
                db.session.add(client_badge)
                logger.info(f"Awarded badge '{badge.name}' to client {client_id}")
        
        db.session.commit()
    
    @classmethod
    def get_client_badges(cls, client_id: int) -> Dict:
        """Get all badges for a client"""
        from app.models.success_achievement_models import ClientBadge, AchievementBadge
        
        earned = ClientBadge.query.filter_by(
            client_id=client_id
        ).order_by(ClientBadge.earned_at.desc()).all()
        
        # Get total available badges
        total_badges = AchievementBadge.query.filter_by(is_active=True).count()
        
        # Calculate points
        total_points = sum(badge.badge.points_value for badge in earned if badge.badge)
        
        return {
            'earned_badges': [badge.to_dict() for badge in earned],
            'total_earned': len(earned),
            'total_available': total_badges,
            'completion_percentage': round(len(earned) / total_badges * 100, 1) if total_badges > 0 else 0,
            'total_points': total_points
        }
    
    @classmethod
    def create_achievement_badge(
        cls,
        name: str,
        description: str,
        category: str,
        criteria_type: str,
        criteria_value: int,
        icon: str = '🏆',
        color: str = '#FFD700',
        rarity: str = 'common',
        points_value: int = 10,
        is_secret: bool = False
    ) -> 'AchievementBadge':
        """Create a new achievement badge (admin function)"""
        from app.models.success_achievement_models import AchievementBadge
        from app import db
        
        badge = AchievementBadge(
            name=name,
            description=description,
            category=category,
            criteria_type=criteria_type,
            criteria_value=criteria_value,
            icon=icon,
            color=color,
            rarity=rarity,
            points_value=points_value,
            is_secret=is_secret
        )
        
        db.session.add(badge)
        db.session.commit()
        
        return badge
    
    @classmethod
    def initialize_default_badges(cls):
        """Initialize default achievement badges (run once on setup)"""
        default_badges = [
            # Streak badges
            {'name': 'Week Warrior', 'description': '7-day streak', 'category': 'streak', 'criteria_type': 'streak_days', 'criteria_value': 7, 'icon': '🔥', 'rarity': 'common', 'points_value': 10},
            {'name': 'Month Master', 'description': '30-day streak', 'category': 'streak', 'criteria_type': 'streak_days', 'criteria_value': 30, 'icon': '💪', 'rarity': 'rare', 'points_value': 50},
            {'name': 'Century Achiever', 'description': '100-day streak', 'category': 'streak', 'criteria_type': 'streak_days', 'criteria_value': 100, 'icon': '👑', 'rarity': 'epic', 'points_value': 200},
            
            # Goal badges
            {'name': 'First Goal', 'description': 'Complete your first goal', 'category': 'milestone', 'criteria_type': 'goals_completed', 'criteria_value': 1, 'icon': '🎯', 'rarity': 'common', 'points_value': 10},
            {'name': 'Goal Getter', 'description': 'Complete 5 goals', 'category': 'milestone', 'criteria_type': 'goals_completed', 'criteria_value': 5, 'icon': '🌟', 'rarity': 'rare', 'points_value': 50},
            {'name': 'Dream Achiever', 'description': 'Complete 10 goals', 'category': 'milestone', 'criteria_type': 'goals_completed', 'criteria_value': 10, 'icon': '💫', 'rarity': 'epic', 'points_value': 100},
            
            # Session badges
            {'name': 'Getting Started', 'description': 'Attend 5 sessions', 'category': 'completion', 'criteria_type': 'sessions_attended', 'criteria_value': 5, 'icon': '📚', 'rarity': 'common', 'points_value': 10},
            {'name': 'Committed Learner', 'description': 'Attend 25 sessions', 'category': 'completion', 'criteria_type': 'sessions_attended', 'criteria_value': 25, 'icon': '🎓', 'rarity': 'rare', 'points_value': 50},
            {'name': 'Dedicated Student', 'description': 'Attend 100 sessions', 'category': 'completion', 'criteria_type': 'sessions_attended', 'criteria_value': 100, 'icon': '🏅', 'rarity': 'legendary', 'points_value': 300},
        ]
        
        for badge_data in default_badges:
            # Check if already exists
            existing = AchievementBadge.query.filter_by(name=badge_data['name']).first()
            if not existing:
                cls.create_achievement_badge(**badge_data)
        
        logger.info("Initialized default achievement badges")
