"""
Goal Tracking Service - v6.9.0
Business logic for visual goal boards, milestones, and celebrations
"""

import logging
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class GoalTrackingService:
    """Service for managing goal boards, milestones, and progress tracking"""
    
    @classmethod
    def create_goal_board(
        cls,
        client_id: int,
        coach_id: int,
        title: str,
        description: str = None,
        theme: str = 'default',
        layout: str = 'grid',
        background_color: str = '#FFFFFF'
    ) -> 'GoalBoard':
        """
        Create a visual goal board
        
        Args:
            client_id: Client owning the board
            coach_id: Coach managing the board
            title: Board title
            description: Board description
            theme: Visual theme
            layout: Layout style (grid, kanban, timeline, list)
            background_color: Hex color code
            
        Returns:
            GoalBoard instance
        """
        from app.models.goal_tracking_models import GoalBoard
        from app import db
        
        board = GoalBoard(
            client_id=client_id,
            coach_id=coach_id,
            title=title,
            description=description,
            theme=theme,
            layout=layout,
            background_color=background_color
        )
        
        db.session.add(board)
        db.session.commit()
        
        logger.info(f"Created goal board '{title}' for client {client_id}")
        return board
    
    @classmethod
    def add_goal_to_board(
        cls,
        board_id: int,
        goal_id: int,
        section_id: int = None
    ) -> bool:
        """Add a goal to a board"""
        from app.models.goal_tracking_models import GoalBoard
        from app import db
        
        board = GoalBoard.query.get(board_id)
        if not board:
            return False
        
        # Add to goal_ids list
        goal_ids = board.goal_ids or []
        if goal_id not in goal_ids:
            goal_ids.append(goal_id)
            board.goal_ids = goal_ids
        
        # Add to section if specified
        if section_id and board.sections:
            for section in board.sections:
                if section.get('id') == section_id:
                    section_goal_ids = section.get('goal_ids', [])
                    if goal_id not in section_goal_ids:
                        section_goal_ids.append(goal_id)
                        section['goal_ids'] = section_goal_ids
        
        db.session.commit()
        return True
    
    @classmethod
    def create_milestone(
        cls,
        goal_id: int,
        title: str,
        target_value: float = None,
        target_date: datetime = None,
        celebration_message: str = None,
        celebration_icon: str = '🎉',
        order: int = 0
    ) -> 'GoalMilestone':
        """
        Create a goal milestone with celebration
        
        Args:
            goal_id: Associated goal
            title: Milestone title
            target_value: Target value to reach
            target_date: Target date
            celebration_message: Message shown on achievement
            celebration_icon: Emoji or icon
            order: Display order
            
        Returns:
            GoalMilestone instance
        """
        from app.models.goal_tracking_models import GoalMilestone
        from app import db
        
        milestone = GoalMilestone(
            goal_id=goal_id,
            title=title,
            target_value=target_value,
            target_date=target_date,
            celebration_message=celebration_message or f"🎉 Congratulations! You reached: {title}",
            celebration_icon=celebration_icon,
            order=order
        )
        
        db.session.add(milestone)
        db.session.commit()
        
        logger.info(f"Created milestone '{title}' for goal {goal_id}")
        return milestone
    
    @classmethod
    def check_milestone_achievement(
        cls,
        milestone_id: int,
        current_value: float
    ) -> bool:
        """
        Check if milestone is achieved and trigger celebration
        
        Returns:
            True if newly achieved
        """
        from app.models.goal_tracking_models import GoalMilestone
        from app import db
        
        milestone = GoalMilestone.query.get(milestone_id)
        if not milestone or milestone.is_achieved:
            return False
        
        # Check if target reached
        if milestone.target_value and current_value >= milestone.target_value:
            milestone.is_achieved = True
            milestone.achieved_at = datetime.utcnow()
            milestone.achieved_value = current_value
            
            # Award badge if configured
            if milestone.reward_badge_id:
                cls._award_milestone_badge(
                    milestone.goal.client_id,
                    milestone.reward_badge_id
                )
            
            db.session.commit()
            logger.info(f"Milestone {milestone_id} achieved!")
            return True
        
        return False
    
    @classmethod
    def add_goal_update(
        cls,
        goal_id: int,
        user_id: int,
        current_value: float,
        note: str = None,
        mood: str = None,
        photo_url: str = None
    ) -> 'GoalUpdate':
        """
        Add a progress update to a goal
        
        Args:
            goal_id: Goal being updated
            user_id: User making update
            current_value: New progress value
            note: Progress note
            mood: Emotional state
            photo_url: Progress photo
            
        Returns:
            GoalUpdate instance
        """
        from app.models.goal_tracking_models import GoalUpdate
        from app.models.progress_assessment_models import Goal
        from app import db
        
        goal = Goal.query.get(goal_id)
        if not goal:
            raise ValueError("Goal not found")
        
        # Calculate improvement from previous
        previous_value = goal.current_value or goal.starting_value
        improvement = current_value - previous_value if previous_value else None
        
        # Calculate days elapsed
        last_update = GoalUpdate.query.filter_by(
            goal_id=goal_id
        ).order_by(GoalUpdate.created_at.desc()).first()
        
        days_elapsed = None
        if last_update:
            days_elapsed = (datetime.utcnow() - last_update.created_at).days
        
        update = GoalUpdate(
            goal_id=goal_id,
            user_id=user_id,
            current_value=current_value,
            note=note,
            mood=mood,
            photo_url=photo_url,
            improvement=improvement,
            days_elapsed=days_elapsed
        )
        
        db.session.add(update)
        
        # Update goal current value
        goal.current_value = current_value
        
        # Check all milestones
        for milestone in goal.enhanced_milestones:
            if not milestone.is_achieved:
                cls.check_milestone_achievement(milestone.id, current_value)
        
        db.session.commit()
        
        logger.info(f"Added update to goal {goal_id}: {current_value}")
        return update
    
    @classmethod
    def create_from_template(
        cls,
        template_id: int,
        client_id: int,
        coach_id: int,
        title: str = None,
        target_date_offset_days: int = None
    ) -> 'Goal':
        """Create goal from template"""
        from app.models.goal_tracking_models import GoalTemplate
        from app.models.progress_assessment_models import Goal
        from app import db
        
        template = GoalTemplate.query.get(template_id)
        if not template:
            raise ValueError("Template not found")
        
        # Calculate target date
        target_date = None
        if template.default_duration_days:
            offset = target_date_offset_days or template.default_duration_days
            target_date = datetime.utcnow() + timedelta(days=offset)
        
        # Create goal
        goal = Goal(
            coach_id=coach_id,
            client_id=client_id,
            title=title or template.title,
            description=template.description,
            category=template.category,
            target_value=template.default_target_value,
            target_date=target_date,
            measurement_unit=template.measurement_unit,
            is_measurable=template.default_target_value is not None
        )
        
        db.session.add(goal)
        db.session.flush()  # Get goal ID
        
        # Create milestones from template
        if template.milestones_template:
            for i, milestone_data in enumerate(template.milestones_template):
                cls.create_milestone(
                    goal_id=goal.id,
                    title=milestone_data.get('title'),
                    target_value=milestone_data.get('target_value'),
                    celebration_message=milestone_data.get('celebration_message'),
                    celebration_icon=milestone_data.get('icon', '🎉'),
                    order=i
                )
        
        # Increment usage count
        template.use_count += 1
        
        db.session.commit()
        
        logger.info(f"Created goal from template {template_id}")
        return goal
    
    @classmethod
    def get_goal_progress_timeline(
        cls,
        goal_id: int
    ) -> List[Dict]:
        """Get complete progress timeline for goal"""
        from app.models.goal_tracking_models import GoalUpdate
        
        updates = GoalUpdate.query.filter_by(
            goal_id=goal_id
        ).order_by(GoalUpdate.created_at).all()
        
        timeline = []
        for update in updates:
            timeline.append({
                'date': update.created_at.date().isoformat(),
                'value': update.current_value,
                'improvement': update.improvement,
                'mood': update.mood,
                'note': update.note,
                'photo_url': update.photo_url
            })
        
        return timeline
    
    @classmethod
    def get_board_statistics(cls, board_id: int) -> Dict:
        """Get statistics for a goal board"""
        from app.models.goal_tracking_models import GoalBoard
        from app.models.progress_assessment_models import Goal
        
        board = GoalBoard.query.get(board_id)
        if not board:
            return None
        
        goal_ids = board.goal_ids or []
        goals = Goal.query.filter(Goal.id.in_(goal_ids)).all() if goal_ids else []
        
        total_goals = len(goals)
        active_goals = sum(1 for g in goals if g.status == 'active')
        achieved_goals = sum(1 for g in goals if g.status == 'achieved')
        
        # Calculate average progress
        avg_progress = 0
        if goals:
            total_progress = sum(g.progress_percentage for g in goals if g.progress_percentage)
            avg_progress = total_progress / len(goals) if goals else 0
        
        return {
            'total_goals': total_goals,
            'active_goals': active_goals,
            'achieved_goals': achieved_goals,
            'average_progress': round(avg_progress, 1),
            'achievement_rate': round(achieved_goals / total_goals * 100, 1) if total_goals > 0 else 0
        }
    
    @classmethod
    def _award_milestone_badge(cls, client_id: int, badge_id: int):
        """Award badge for milestone achievement"""
        from app.models.success_achievement_models import ClientBadge
        from app import db
        
        # Check if already earned
        existing = ClientBadge.query.filter_by(
            client_id=client_id,
            badge_id=badge_id
        ).first()
        
        if existing:
            return
        
        badge = ClientBadge(
            client_id=client_id,
            badge_id=badge_id,
            unlock_context='milestone_achievement'
        )
        
        db.session.add(badge)
        logger.info(f"Awarded badge {badge_id} to client {client_id}")
