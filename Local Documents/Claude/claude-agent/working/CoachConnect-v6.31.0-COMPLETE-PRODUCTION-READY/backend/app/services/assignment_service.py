"""
Assignment Service - v6.8.0
Business logic for assignment creation, submission, and grading
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class AssignmentService:
    """Service for managing assignments and submissions"""
    
    @classmethod
    def create_assignment(
        cls,
        coach_id: int,
        client_id: int,
        title: str,
        description: str = None,
        instructions: str = None,
        due_date: datetime = None,
        points_possible: int = None,
        booking_id: int = None,
        assignment_type: str = 'general',
        attachment_ids: List[int] = None
    ) -> 'Assignment':
        """
        Create a new assignment
        
        Args:
            coach_id: Coach creating the assignment
            client_id: Client receiving the assignment
            title: Assignment title
            description: Assignment description
            instructions: Detailed instructions
            due_date: Due date
            points_possible: Points for grading
            booking_id: Associated booking
            assignment_type: Type of assignment
            attachment_ids: List of file IDs to attach
            
        Returns:
            Assignment instance
        """
        from app.models.assignment_models import Assignment
        from app import db
        
        assignment = Assignment(
            coach_id=coach_id,
            client_id=client_id,
            booking_id=booking_id,
            title=title,
            description=description,
            instructions=instructions,
            due_date=due_date,
            points_possible=points_possible,
            assignment_type=assignment_type,
            attachment_ids=attachment_ids or []
        )
        
        db.session.add(assignment)
        db.session.commit()
        
        # Send notification to client
        # cls._notify_assignment_created(assignment)
        
        logger.info(f"Assignment {assignment.id} created for client {client_id}")
        return assignment
    
    @classmethod
    def submit_assignment(
        cls,
        assignment_id: int,
        client_id: int,
        submission_text: str = None,
        submission_files: List[int] = None,
        submission_notes: str = None
    ) -> 'AssignmentSubmission':
        """
        Submit an assignment
        
        Args:
            assignment_id: Assignment ID
            client_id: Client submitting
            submission_text: Text submission
            submission_files: List of file IDs
            submission_notes: Optional notes
            
        Returns:
            AssignmentSubmission instance
        """
        from app.models.assignment_models import Assignment, AssignmentSubmission
        from app import db
        
        assignment = Assignment.query.get(assignment_id)
        if not assignment:
            raise ValueError("Assignment not found")
        
        if assignment.client_id != client_id:
            raise ValueError("Not authorized to submit this assignment")
        
        # Check if already submitted
        existing = AssignmentSubmission.query.filter_by(assignment_id=assignment_id).first()
        
        if existing:
            # Update existing submission
            submission = existing
            submission.submission_text = submission_text
            submission.submission_files = submission_files or []
            submission.submission_notes = submission_notes
            submission.submitted_at = datetime.utcnow()
            submission.status = 'submitted'
            submission.attempt_number += 1
        else:
            # Create new submission
            submission = AssignmentSubmission(
                assignment_id=assignment_id,
                client_id=client_id,
                submission_text=submission_text,
                submission_files=submission_files or [],
                submission_notes=submission_notes,
                submitted_at=datetime.utcnow(),
                status='submitted'
            )
            db.session.add(submission)
        
        # Check if late
        if assignment.due_date and datetime.utcnow() > assignment.due_date:
            submission.is_late = True
        
        # Update assignment status
        assignment.status = 'submitted'
        
        db.session.commit()
        
        # Notify coach
        # cls._notify_submission_received(submission)
        
        logger.info(f"Assignment {assignment_id} submitted by client {client_id}")
        return submission
    
    @classmethod
    def grade_assignment(
        cls,
        assignment_id: int,
        coach_id: int,
        points_earned: int = None,
        grade: str = None,
        feedback: str = None,
        coach_notes: str = None
    ) -> 'AssignmentSubmission':
        """
        Grade a submitted assignment
        
        Args:
            assignment_id: Assignment ID
            coach_id: Coach grading
            points_earned: Points awarded
            grade: Letter or numeric grade
            feedback: Feedback for client
            coach_notes: Private notes
            
        Returns:
            Updated AssignmentSubmission
        """
        from app.models.assignment_models import Assignment, AssignmentSubmission
        from app import db
        
        assignment = Assignment.query.get(assignment_id)
        if not assignment or assignment.coach_id != coach_id:
            raise ValueError("Assignment not found or access denied")
        
        submission = AssignmentSubmission.query.filter_by(assignment_id=assignment_id).first()
        if not submission:
            raise ValueError("No submission found")
        
        # Update grading
        submission.points_earned = points_earned
        submission.grade = grade
        submission.feedback = feedback
        submission.coach_notes = coach_notes
        submission.graded_at = datetime.utcnow()
        submission.status = 'graded'
        
        # Update assignment status
        assignment.status = 'graded'
        
        db.session.commit()
        
        # Notify client
        # cls._notify_assignment_graded(submission)
        
        logger.info(f"Assignment {assignment_id} graded")
        return submission
    
    @classmethod
    def get_client_assignments(
        cls,
        client_id: int,
        status: str = None,
        include_completed: bool = True
    ) -> List['Assignment']:
        """Get all assignments for a client"""
        from app.models.assignment_models import Assignment
        
        query = Assignment.query.filter_by(client_id=client_id)
        
        if status:
            query = query.filter_by(status=status)
        
        if not include_completed:
            query = query.filter(Assignment.status != 'graded')
        
        return query.order_by(Assignment.due_date.asc()).all()
    
    @classmethod
    def get_coach_assignments(
        cls,
        coach_id: int,
        client_id: int = None,
        status: str = None
    ) -> List['Assignment']:
        """Get all assignments created by a coach"""
        from app.models.assignment_models import Assignment
        
        query = Assignment.query.filter_by(coach_id=coach_id)
        
        if client_id:
            query = query.filter_by(client_id=client_id)
        
        if status:
            query = query.filter_by(status=status)
        
        return query.order_by(Assignment.due_date.desc()).all()
    
    @classmethod
    def get_overdue_assignments(cls, client_id: int) -> List['Assignment']:
        """Get overdue assignments for a client"""
        from app.models.assignment_models import Assignment
        
        return Assignment.query.filter(
            Assignment.client_id == client_id,
            Assignment.due_date < datetime.utcnow(),
            Assignment.status.in_(['assigned', 'submitted'])
        ).all()
    
    @classmethod
    def get_completion_stats(cls, client_id: int, coach_id: int) -> Dict:
        """Get assignment completion statistics"""
        from app.models.assignment_models import Assignment
        
        # Get all assignments
        all_assignments = Assignment.query.filter_by(
            client_id=client_id,
            coach_id=coach_id
        ).all()
        
        if not all_assignments:
            return {
                'total': 0,
                'completed': 0,
                'pending': 0,
                'overdue': 0,
                'completion_rate': 0,
                'avg_score': 0
            }
        
        total = len(all_assignments)
        completed = len([a for a in all_assignments if a.status == 'graded'])
        pending = len([a for a in all_assignments if a.status in ['assigned', 'submitted']])
        overdue = len([a for a in all_assignments 
                      if a.due_date and datetime.utcnow() > a.due_date 
                      and a.status != 'graded'])
        
        # Calculate average score
        from app.models.assignment_models import AssignmentSubmission
        
        graded_submissions = AssignmentSubmission.query.join(Assignment).filter(
            Assignment.client_id == client_id,
            Assignment.coach_id == coach_id,
            AssignmentSubmission.points_earned.isnot(None),
            Assignment.points_possible.isnot(None)
        ).all()
        
        if graded_submissions:
            scores = []
            for sub in graded_submissions:
                if sub.assignment.points_possible > 0:
                    percentage = (sub.points_earned / sub.assignment.points_possible) * 100
                    scores.append(percentage)
            avg_score = sum(scores) / len(scores) if scores else 0
        else:
            avg_score = 0
        
        return {
            'total': total,
            'completed': completed,
            'pending': pending,
            'overdue': overdue,
            'completion_rate': (completed / total * 100) if total > 0 else 0,
            'avg_score': round(avg_score, 1)
        }
    
    @classmethod
    def create_from_template(
        cls,
        template_id: int,
        coach_id: int,
        client_id: int,
        booking_id: int = None
    ) -> 'Assignment':
        """Create assignment from template"""
        from app.models.assignment_models import AssignmentTemplate
        from app import db
        
        template = AssignmentTemplate.query.get(template_id)
        if not template:
            raise ValueError("Template not found")
        
        # Calculate due date
        due_date = None
        if template.default_duration_days:
            due_date = datetime.utcnow() + timedelta(days=template.default_duration_days)
        
        # Create assignment
        assignment = cls.create_assignment(
            coach_id=coach_id,
            client_id=client_id,
            booking_id=booking_id,
            title=template.title_template,
            description=template.description_template,
            instructions=template.instructions_template,
            due_date=due_date,
            points_possible=template.default_points
        )
        
        # Update template use count
        template.use_count += 1
        db.session.commit()
        
        return assignment
