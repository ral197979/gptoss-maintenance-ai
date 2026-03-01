"""
Custom Template Service - v6.8.0 Phase 2
Business logic for session templates, exercise libraries, and material collections
"""

import logging
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class CustomTemplateService:
    """Service for managing session templates and exercise libraries"""
    
    @classmethod
    def create_session_template(
        cls,
        creator_id: int,
        title: str,
        sections: List[Dict],
        category: str = None,
        description: str = None,
        duration_minutes: int = 60,
        difficulty_level: str = None,
        is_public: bool = False,
        required_materials: List[str] = None,
        learning_objectives: List[str] = None,
        tags: List[str] = None
    ) -> 'SessionTemplate':
        """
        Create a session template
        
        Args:
            creator_id: Coach creating template
            title: Template title
            sections: Array of session sections
            category: Category (fitness, music, etc.)
            description: Description
            duration_minutes: Session duration
            difficulty_level: Difficulty (beginner, intermediate, advanced)
            is_public: Share publicly
            required_materials: Equipment needed
            learning_objectives: Learning goals
            tags: Search tags
            
        Returns:
            SessionTemplate instance
        """
        from app.models.custom_template_models import SessionTemplate
        from app import db
        
        template = SessionTemplate(
            creator_id=creator_id,
            title=title,
            description=description,
            category=category,
            sections=sections,
            duration_minutes=duration_minutes,
            difficulty_level=difficulty_level,
            required_materials=required_materials or [],
            learning_objectives=learning_objectives or [],
            tags=tags or [],
            is_public=is_public
        )
        
        db.session.add(template)
        db.session.commit()
        
        logger.info(f"Created session template '{title}' for creator {creator_id}")
        return template
    
    @classmethod
    def create_from_booking(
        cls,
        booking_id: int,
        creator_id: int,
        title: str,
        description: str = None
    ) -> 'SessionTemplate':
        """Create template from completed session"""
        from app.models.marketplace_models import Booking
        from app.models.custom_template_models import SessionTemplate
        from app import db
        
        booking = Booking.query.get(booking_id)
        if not booking or booking.coach_id != creator_id:
            raise ValueError("Booking not found or access denied")
        
        # Extract session data
        # In real implementation, would pull from session notes, whiteboard, etc.
        sections = [
            {
                "title": "Introduction",
                "duration_minutes": 10,
                "activities": ["Review goals", "Warm-up"],
                "notes": "Start with client check-in"
            },
            {
                "title": "Main Activity",
                "duration_minutes": 40,
                "activities": ["Core exercises", "Practice"],
                "notes": "Focus on technique"
            },
            {
                "title": "Wrap-up",
                "duration_minutes": 10,
                "activities": ["Cool down", "Assign homework"],
                "notes": "Review key takeaways"
            }
        ]
        
        template = cls.create_session_template(
            creator_id=creator_id,
            title=title,
            description=description,
            sections=sections,
            duration_minutes=booking.duration_minutes,
            category=booking.specialty
        )
        
        return template
    
    @classmethod
    def use_template(
        cls,
        template_id: int,
        booking_id: int,
        coach_id: int,
        customizations: Dict = None
    ) -> 'SessionFromTemplate':
        """
        Use a template for a session
        
        Args:
            template_id: Template to use
            booking_id: Booking using template
            coach_id: Coach using template
            customizations: Modifications made
            
        Returns:
            SessionFromTemplate instance
        """
        from app.models.custom_template_models import SessionTemplate, SessionFromTemplate
        from app import db
        
        template = SessionTemplate.query.get(template_id)
        if not template:
            raise ValueError("Template not found")
        
        usage = SessionFromTemplate(
            template_id=template_id,
            booking_id=booking_id,
            coach_id=coach_id,
            customizations=customizations or {}
        )
        
        db.session.add(usage)
        
        # Increment usage count
        template.use_count += 1
        
        db.session.commit()
        
        logger.info(f"Template {template_id} used for booking {booking_id}")
        return usage
    
    @classmethod
    def rate_template(
        cls,
        usage_id: int,
        rating: int,
        feedback: str = None
    ):
        """Rate a template after use"""
        from app.models.custom_template_models import SessionFromTemplate, SessionTemplate
        from app import db
        
        usage = SessionFromTemplate.query.get(usage_id)
        if not usage:
            return
        
        usage.rating = rating
        usage.feedback = feedback
        
        # Update template average rating
        template = usage.template
        if template:
            # Recalculate average
            all_ratings = SessionFromTemplate.query.filter_by(
                template_id=template.id
            ).filter(SessionFromTemplate.rating.isnot(None)).all()
            
            if all_ratings:
                avg = sum(u.rating for u in all_ratings) / len(all_ratings)
                template.rating_avg = avg
                template.rating_count = len(all_ratings)
        
        db.session.commit()
    
    @classmethod
    def create_exercise(
        cls,
        creator_id: int,
        title: str,
        description: str,
        instructions: str = None,
        category: str = None,
        duration_minutes: int = None,
        intensity_level: str = None,
        equipment_needed: List[str] = None,
        steps: List[str] = None,
        tags: List[str] = None,
        is_public: bool = False
    ) -> 'ExerciseLibrary':
        """
        Create an exercise/drill/activity
        
        Args:
            creator_id: Creator user ID
            title: Exercise title
            description: Description
            instructions: Detailed instructions
            category: Category
            duration_minutes: Duration
            intensity_level: Intensity (low, moderate, high)
            equipment_needed: Required equipment
            steps: Step-by-step guide
            tags: Search tags
            is_public: Share publicly
            
        Returns:
            ExerciseLibrary instance
        """
        from app.models.custom_template_models import ExerciseLibrary
        from app import db
        
        exercise = ExerciseLibrary(
            creator_id=creator_id,
            title=title,
            description=description,
            category=category,
            instructions=instructions,
            steps=steps or [],
            duration_minutes=duration_minutes,
            intensity_level=intensity_level,
            equipment_needed=equipment_needed or [],
            tags=tags or [],
            is_public=is_public
        )
        
        db.session.add(exercise)
        db.session.commit()
        
        logger.info(f"Created exercise '{title}' for creator {creator_id}")
        return exercise
    
    @classmethod
    def add_exercise_variation(
        cls,
        exercise_id: int,
        variation_title: str,
        variation_description: str,
        modifications: List[str]
    ):
        """Add a variation to an exercise"""
        from app.models.custom_template_models import ExerciseLibrary
        from app import db
        
        exercise = ExerciseLibrary.query.get(exercise_id)
        if not exercise:
            return
        
        variations = exercise.variations or []
        variations.append({
            'title': variation_title,
            'description': variation_description,
            'modifications': modifications
        })
        
        exercise.variations = variations
        db.session.commit()
    
    @classmethod
    def create_collection(
        cls,
        creator_id: int,
        title: str,
        description: str = None,
        category: str = None,
        session_template_ids: List[int] = None,
        exercise_ids: List[int] = None,
        file_ids: List[int] = None,
        is_public: bool = False
    ) -> 'TemplateCollection':
        """
        Create a collection of templates and materials
        
        Args:
            creator_id: Creator user ID
            title: Collection title
            description: Description
            category: Category
            session_template_ids: Session template IDs
            exercise_ids: Exercise IDs
            file_ids: SharedFile IDs
            is_public: Share publicly
            
        Returns:
            TemplateCollection instance
        """
        from app.models.custom_template_models import TemplateCollection
        from app import db
        
        collection = TemplateCollection(
            creator_id=creator_id,
            title=title,
            description=description,
            category=category,
            session_template_ids=session_template_ids or [],
            exercise_ids=exercise_ids or [],
            file_ids=file_ids or [],
            is_public=is_public
        )
        
        db.session.add(collection)
        db.session.commit()
        
        logger.info(f"Created collection '{title}' for creator {creator_id}")
        return collection
    
    @classmethod
    def search_templates(
        cls,
        category: str = None,
        difficulty_level: str = None,
        tags: List[str] = None,
        is_public: bool = True,
        creator_id: int = None
    ) -> List['SessionTemplate']:
        """Search session templates"""
        from app.models.custom_template_models import SessionTemplate
        
        query = SessionTemplate.query
        
        if is_public is not None:
            query = query.filter_by(is_public=is_public)
        
        if creator_id:
            query = query.filter_by(creator_id=creator_id)
        
        if category:
            query = query.filter_by(category=category)
        
        if difficulty_level:
            query = query.filter_by(difficulty_level=difficulty_level)
        
        if tags:
            # Filter by tags (PostgreSQL JSON contains)
            for tag in tags:
                query = query.filter(SessionTemplate.tags.contains([tag]))
        
        return query.order_by(
            SessionTemplate.use_count.desc()
        ).all()
    
    @classmethod
    def search_exercises(
        cls,
        category: str = None,
        intensity_level: str = None,
        tags: List[str] = None,
        is_public: bool = True,
        creator_id: int = None
    ) -> List['ExerciseLibrary']:
        """Search exercises"""
        from app.models.custom_template_models import ExerciseLibrary
        
        query = ExerciseLibrary.query
        
        if is_public is not None:
            query = query.filter_by(is_public=is_public)
        
        if creator_id:
            query = query.filter_by(creator_id=creator_id)
        
        if category:
            query = query.filter_by(category=category)
        
        if intensity_level:
            query = query.filter_by(intensity_level=intensity_level)
        
        if tags:
            for tag in tags:
                query = query.filter(ExerciseLibrary.tags.contains([tag]))
        
        return query.order_by(
            ExerciseLibrary.use_count.desc()
        ).all()
    
    @classmethod
    def toggle_favorite(cls, exercise_id: int, user_id: int) -> bool:
        """Toggle exercise as favorite"""
        from app.models.custom_template_models import ExerciseLibrary
        from app import db
        
        exercise = ExerciseLibrary.query.get(exercise_id)
        if not exercise or exercise.creator_id != user_id:
            return False
        
        exercise.is_favorite = not exercise.is_favorite
        db.session.commit()
        
        return exercise.is_favorite
