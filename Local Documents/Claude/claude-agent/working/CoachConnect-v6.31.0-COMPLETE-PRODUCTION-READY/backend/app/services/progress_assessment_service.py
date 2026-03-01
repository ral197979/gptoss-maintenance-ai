"""
Progress Assessment Service - v6.8.0 Phase 2
Business logic for custom evaluations, scoring, and goal tracking
"""

import logging
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class ProgressAssessmentService:
    """Service for managing assessments, goals, and progress tracking"""
    
    @classmethod
    def create_assessment_form(
        cls,
        coach_id: int,
        title: str,
        questions: List[Dict],
        category: str = None,
        description: str = None,
        scoring_type: str = 'points',
        total_points: int = None
    ) -> 'AssessmentForm':
        """
        Create a custom assessment form
        
        Args:
            coach_id: Coach creating form
            title: Form title
            questions: Array of question objects
            category: Category (skill, progress, etc.)
            description: Form description
            scoring_type: Scoring method
            total_points: Maximum points
            
        Returns:
            AssessmentForm instance
        """
        from app.models.progress_assessment_models import AssessmentForm
        from app import db
        
        # Calculate total points if not provided
        if not total_points and scoring_type == 'points':
            total_points = 0
            for q in questions:
                if q.get('type') in ['rating', 'numeric']:
                    total_points += q.get('max_value', 5)
        
        form = AssessmentForm(
            coach_id=coach_id,
            title=title,
            description=description,
            category=category,
            questions=questions,
            scoring_type=scoring_type,
            total_points=total_points
        )
        
        db.session.add(form)
        db.session.commit()
        
        logger.info(f"Created assessment form '{title}' for coach {coach_id}")
        return form
    
    @classmethod
    def conduct_assessment(
        cls,
        form_id: int,
        coach_id: int,
        client_id: int,
        responses: List[Dict],
        booking_id: int = None,
        coach_notes: str = None
    ) -> 'Assessment':
        """
        Conduct an assessment
        
        Args:
            form_id: Assessment form ID
            coach_id: Coach conducting
            client_id: Client being assessed
            responses: Array of answers
            booking_id: Associated booking
            coach_notes: Coach's notes
            
        Returns:
            Assessment instance
        """
        from app.models.progress_assessment_models import AssessmentForm, Assessment
        from app import db
        
        form = AssessmentForm.query.get(form_id)
        if not form:
            raise ValueError("Assessment form not found")
        
        # Calculate score
        score, max_score = cls._calculate_score(form, responses)
        percentage = (score / max_score * 100) if max_score > 0 else 0
        passed = percentage >= (form.passing_score or 70)
        
        # Find previous assessment for comparison
        previous = Assessment.query.filter_by(
            form_id=form_id,
            client_id=client_id
        ).order_by(Assessment.assessed_at.desc()).first()
        
        # Calculate improvement
        improvement = None
        if previous and previous.percentage is not None:
            improvement = percentage - previous.percentage
        
        assessment = Assessment(
            form_id=form_id,
            coach_id=coach_id,
            client_id=client_id,
            booking_id=booking_id,
            title=form.title,
            responses=responses,
            score=score,
            max_score=max_score,
            percentage=percentage,
            passed=passed,
            coach_notes=coach_notes,
            previous_assessment_id=previous.id if previous else None,
            improvement_percentage=improvement,
            status='completed',
            completed_at=datetime.utcnow()
        )
        
        db.session.add(assessment)
        
        # Update form usage
        form.use_count += 1
        
        db.session.commit()
        
        logger.info(f"Completed assessment for client {client_id}, score: {score}/{max_score}")
        return assessment
    
    @classmethod
    def _calculate_score(cls, form: 'AssessmentForm', responses: List[Dict]) -> tuple:
        """Calculate assessment score"""
        score = 0
        max_score = 0
        
        # Create response lookup
        response_map = {r['question_id']: r for r in responses}
        
        for question in form.questions:
            q_id = question.get('id')
            q_type = question.get('type')
            
            if q_id not in response_map:
                continue
            
            answer = response_map[q_id].get('answer')
            
            if q_type == 'rating':
                # Rating scale (e.g., 1-5)
                max_val = question.get('max_value', 5)
                max_score += max_val
                if isinstance(answer, (int, float)):
                    score += min(answer, max_val)
            
            elif q_type == 'numeric':
                # Numeric answer
                max_val = question.get('max_value', 100)
                max_score += max_val
                if isinstance(answer, (int, float)):
                    score += min(answer, max_val)
            
            elif q_type == 'multiple_choice':
                # Correct answer scoring
                correct = question.get('correct_answer')
                points = question.get('points', 1)
                max_score += points
                if answer == correct:
                    score += points
        
        return int(score), int(max_score)
    
    @classmethod
    def get_client_progress(
        cls,
        client_id: int,
        coach_id: int = None,
        form_id: int = None,
        limit: int = 10
    ) -> List[Dict]:
        """Get client's assessment history"""
        from app.models.progress_assessment_models import Assessment
        
        query = Assessment.query.filter_by(client_id=client_id)
        
        if coach_id:
            query = query.filter_by(coach_id=coach_id)
        
        if form_id:
            query = query.filter_by(form_id=form_id)
        
        assessments = query.order_by(
            Assessment.assessed_at.desc()
        ).limit(limit).all()
        
        # Format progress data
        progress = []
        for assessment in reversed(assessments):  # Chronological order
            progress.append({
                'date': assessment.assessed_at.isoformat(),
                'score': assessment.score,
                'max_score': assessment.max_score,
                'percentage': assessment.percentage,
                'improvement': assessment.improvement_percentage
            })
        
        return progress
    
    @classmethod
    def create_goal(
        cls,
        coach_id: int,
        client_id: int,
        title: str,
        description: str = None,
        target_value: float = None,
        starting_value: float = None,
        target_date: datetime = None,
        category: str = None,
        measurement_unit: str = None,
        milestones: List[Dict] = None
    ) -> 'Goal':
        """
        Create a client goal
        
        Args:
            coach_id: Coach creating goal
            client_id: Client the goal is for
            title: Goal title
            description: Goal description
            target_value: Target metric value
            starting_value: Starting metric value
            target_date: Goal completion date
            category: Goal category
            measurement_unit: Unit of measurement
            milestones: Array of milestone objects
            
        Returns:
            Goal instance
        """
        from app.models.progress_assessment_models import Goal
        from app import db
        
        goal = Goal(
            coach_id=coach_id,
            client_id=client_id,
            title=title,
            description=description,
            category=category,
            target_value=target_value,
            current_value=starting_value,
            starting_value=starting_value,
            target_date=target_date,
            measurement_unit=measurement_unit,
            milestones=milestones or [],
            is_measurable=target_value is not None
        )
        
        db.session.add(goal)
        db.session.commit()
        
        logger.info(f"Created goal '{title}' for client {client_id}")
        return goal
    
    @classmethod
    def update_goal_progress(
        cls,
        goal_id: int,
        current_value: float
    ) -> 'Goal':
        """Update goal progress"""
        from app.models.progress_assessment_models import Goal
        from app import db
        
        goal = Goal.query.get(goal_id)
        if not goal:
            raise ValueError("Goal not found")
        
        goal.current_value = current_value
        
        # Calculate progress percentage
        if goal.target_value and goal.starting_value:
            total_change = goal.target_value - goal.starting_value
            current_change = current_value - goal.starting_value
            if total_change != 0:
                progress = (current_change / total_change) * 100
                goal.progress_percentage = max(0, min(100, progress))
        
        # Check if goal achieved
        if goal.target_value and current_value >= goal.target_value:
            if not goal.achieved_date:
                goal.achieved_date = datetime.utcnow()
                goal.status = 'achieved'
        
        db.session.commit()
        
        return goal
    
    @classmethod
    def add_progress_note(
        cls,
        coach_id: int,
        client_id: int,
        note: str,
        note_type: str = 'observation',
        booking_id: int = None,
        goal_id: int = None,
        tags: List[str] = None,
        visible_to_client: bool = True
    ) -> 'ProgressNote':
        """Add a progress note"""
        from app.models.progress_assessment_models import ProgressNote
        from app import db
        
        progress_note = ProgressNote(
            coach_id=coach_id,
            client_id=client_id,
            booking_id=booking_id,
            goal_id=goal_id,
            note=note,
            note_type=note_type,
            tags=tags or [],
            visible_to_client=visible_to_client
        )
        
        db.session.add(progress_note)
        db.session.commit()
        
        return progress_note
    
    @classmethod
    def get_progress_summary(
        cls,
        client_id: int,
        coach_id: int
    ) -> Dict:
        """Get comprehensive progress summary"""
        from app.models.progress_assessment_models import Assessment, Goal, ProgressNote
        
        # Recent assessments
        recent_assessments = Assessment.query.filter_by(
            client_id=client_id,
            coach_id=coach_id
        ).order_by(Assessment.assessed_at.desc()).limit(5).all()
        
        # Active goals
        active_goals = Goal.query.filter_by(
            client_id=client_id,
            coach_id=coach_id,
            status='active'
        ).all()
        
        # Recent notes
        recent_notes = ProgressNote.query.filter_by(
            client_id=client_id,
            coach_id=coach_id,
            visible_to_client=True
        ).order_by(ProgressNote.created_at.desc()).limit(10).all()
        
        # Calculate averages
        avg_score = 0
        if recent_assessments:
            total_pct = sum(a.percentage for a in recent_assessments if a.percentage)
            avg_score = total_pct / len(recent_assessments) if recent_assessments else 0
        
        # Goal progress
        total_progress = 0
        if active_goals:
            total_progress = sum(g.progress_percentage for g in active_goals)
            total_progress = total_progress / len(active_goals) if active_goals else 0
        
        return {
            'recent_assessments': [a.to_dict() for a in recent_assessments],
            'average_score': round(avg_score, 1),
            'active_goals': [g.to_dict() for g in active_goals],
            'goal_progress_avg': round(total_progress, 1),
            'recent_notes': [n.to_dict() for n in recent_notes],
            'total_assessments': Assessment.query.filter_by(
                client_id=client_id,
                coach_id=coach_id
            ).count()
        }
