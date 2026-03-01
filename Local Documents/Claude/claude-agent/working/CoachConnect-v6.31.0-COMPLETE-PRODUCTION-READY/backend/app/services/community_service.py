"""
Community Management Service - v6.12.0
Community creation, member management, forums, and discussions
"""

import logging
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class CommunityService:
    """Service for community management"""
    
    @classmethod
    def create_community(
        cls,
        coach_id: int,
        name: str,
        description: str,
        community_type: str = 'open',
        category: str = None,
        max_members: int = None
    ) -> 'Community':
        """Create a new community"""
        from app.models.community_models import Community
        from app import db
        
        community = Community(
            coach_id=coach_id,
            name=name,
            description=description,
            community_type=community_type,
            category=category,
            max_members=max_members
        )
        
        db.session.add(community)
        db.session.commit()
        
        # Auto-add coach as admin member
        cls.add_member(
            community_id=community.id,
            user_id=coach_id,
            role='admin'
        )
        
        logger.info(f"Created community {community.id}: {name}")
        return community
    
    @classmethod
    def add_member(
        cls,
        community_id: int,
        user_id: int,
        role: str = 'member'
    ) -> 'CommunityMember':
        """Add member to community"""
        from app.models.community_models import Community, CommunityMember
        from app import db
        
        # Check if already a member
        existing = CommunityMember.query.filter_by(
            community_id=community_id,
            user_id=user_id
        ).first()
        
        if existing:
            return existing
        
        # Check capacity
        community = Community.query.get(community_id)
        if community.max_members and community.member_count >= community.max_members:
            raise ValueError("Community is at capacity")
        
        member = CommunityMember(
            community_id=community_id,
            user_id=user_id,
            role=role,
            status='active' if community.community_type == 'open' else 'pending'
        )
        
        db.session.add(member)
        
        # Update member count
        if member.status == 'active':
            community.member_count += 1
        
        db.session.commit()
        
        logger.info(f"Added user {user_id} to community {community_id}")
        return member
    
    @classmethod
    def create_discussion(
        cls,
        community_id: int,
        author_id: int,
        title: str,
        content: str,
        category: str = None,
        tags: List[str] = None
    ) -> 'Discussion':
        """Create discussion thread"""
        from app.models.community_models import Discussion, Community
        from app import db
        
        discussion = Discussion(
            community_id=community_id,
            author_id=author_id,
            title=title,
            content=content,
            category=category,
            tags=tags or []
        )
        
        db.session.add(discussion)
        
        # Update community discussion count
        community = Community.query.get(community_id)
        community.discussion_count += 1
        
        db.session.commit()
        
        logger.info(f"Created discussion {discussion.id} in community {community_id}")
        return discussion
    
    @classmethod
    def add_post(
        cls,
        discussion_id: int,
        author_id: int,
        content: str,
        parent_post_id: int = None
    ) -> 'Post':
        """Add post to discussion"""
        from app.models.community_models import Post, Discussion
        from app import db
        
        post = Post(
            discussion_id=discussion_id,
            author_id=author_id,
            content=content,
            parent_post_id=parent_post_id
        )
        
        db.session.add(post)
        
        # Update discussion reply count
        discussion = Discussion.query.get(discussion_id)
        discussion.reply_count += 1
        discussion.last_activity_at = datetime.utcnow()
        
        # Update parent post reply count
        if parent_post_id:
            parent = Post.query.get(parent_post_id)
            parent.reply_count += 1
        
        db.session.commit()
        
        logger.info(f"Added post to discussion {discussion_id}")
        return post
    
    @classmethod
    def add_reaction(
        cls,
        user_id: int,
        target_type: str,
        target_id: int,
        reaction_type: str
    ) -> 'Reaction':
        """Add reaction to discussion or post"""
        from app.models.community_models import Reaction, Discussion, Post
        from app import db
        
        # Check if already reacted
        existing = Reaction.query.filter_by(
            user_id=user_id,
            target_type=target_type,
            target_id=target_id
        ).first()
        
        if existing:
            # Update reaction type
            existing.reaction_type = reaction_type
            db.session.commit()
            return existing
        
        reaction = Reaction(
            user_id=user_id,
            target_type=target_type,
            target_id=target_id,
            reaction_type=reaction_type
        )
        
        db.session.add(reaction)
        
        # Update reaction count
        if target_type == 'discussion':
            target = Discussion.query.get(target_id)
        elif target_type == 'post':
            target = Post.query.get(target_id)
        else:
            target = None
        
        if target:
            target.reaction_count += 1
        
        db.session.commit()
        
        return reaction
    
    @classmethod
    def get_community_feed(
        cls,
        community_id: int,
        limit: int = 20,
        offset: int = 0
    ) -> List[Dict]:
        """Get community activity feed"""
        from app.models.community_models import Discussion
        
        discussions = Discussion.query.filter_by(
            community_id=community_id,
            is_approved=True
        ).order_by(
            Discussion.is_pinned.desc(),
            Discussion.last_activity_at.desc()
        ).limit(limit).offset(offset).all()
        
        return [d.to_dict() for d in discussions]
    
    @classmethod
    def get_member_statistics(cls, community_id: int, user_id: int) -> Dict:
        """Get member engagement statistics"""
        from app.models.community_models import CommunityMember, Discussion, Post, Reaction
        
        member = CommunityMember.query.filter_by(
            community_id=community_id,
            user_id=user_id
        ).first()
        
        if not member:
            return {}
        
        discussions_created = Discussion.query.filter_by(
            community_id=community_id,
            author_id=user_id
        ).count()
        
        posts_created = Post.query.join(Discussion).filter(
            Discussion.community_id == community_id,
            Post.author_id == user_id
        ).count()
        
        reactions_given = Reaction.query.filter_by(
            user_id=user_id
        ).count()
        
        return {
            'role': member.role,
            'reputation_score': member.reputation_score,
            'discussions_created': discussions_created,
            'posts_created': posts_created,
            'reactions_given': reactions_given,
            'joined_at': member.joined_at.isoformat() if member.joined_at else None
        }


class GroupCoachingService:
    """Service for group coaching sessions and programs"""
    
    @classmethod
    def create_group_session(
        cls,
        coach_id: int,
        title: str,
        scheduled_at: datetime,
        duration_minutes: int = 60,
        max_participants: int = 50,
        community_id: int = None,
        **kwargs
    ) -> 'GroupSession':
        """Create group coaching session"""
        from app.models.group_coaching_models import GroupSession
        from app import db
        
        session = GroupSession(
            coach_id=coach_id,
            community_id=community_id,
            title=title,
            scheduled_at=scheduled_at,
            duration_minutes=duration_minutes,
            max_participants=max_participants,
            **kwargs
        )
        
        db.session.add(session)
        db.session.commit()
        
        logger.info(f"Created group session {session.id}: {title}")
        return session
    
    @classmethod
    def register_participant(
        cls,
        session_id: int,
        user_id: int,
        amount_paid: float = None
    ) -> 'GroupSessionParticipant':
        """Register participant for group session"""
        from app.models.group_coaching_models import GroupSession, GroupSessionParticipant
        from app import db
        
        session = GroupSession.query.get(session_id)
        
        # Check if already registered
        existing = GroupSessionParticipant.query.filter_by(
            session_id=session_id,
            user_id=user_id
        ).first()
        
        if existing:
            return existing
        
        # Check capacity
        if session.current_participants >= session.max_participants:
            # Add to waitlist
            status = 'waitlist'
            session.waitlist_count += 1
        else:
            status = 'registered'
            session.current_participants += 1
        
        participant = GroupSessionParticipant(
            session_id=session_id,
            user_id=user_id,
            registration_status=status,
            amount_paid=amount_paid,
            payment_status='completed' if amount_paid else 'pending'
        )
        
        db.session.add(participant)
        db.session.commit()
        
        logger.info(f"Registered user {user_id} for session {session_id}")
        return participant
    
    @classmethod
    def create_group_program(
        cls,
        coach_id: int,
        name: str,
        start_date,
        end_date,
        **kwargs
    ) -> 'GroupProgram':
        """Create group coaching program"""
        from app.models.group_coaching_models import GroupProgram
        from app import db
        
        # Calculate duration in weeks
        duration_days = (end_date - start_date).days
        duration_weeks = duration_days // 7
        
        program = GroupProgram(
            coach_id=coach_id,
            name=name,
            start_date=start_date,
            end_date=end_date,
            duration_weeks=duration_weeks,
            **kwargs
        )
        
        db.session.add(program)
        db.session.commit()
        
        logger.info(f"Created group program {program.id}: {name}")
        return program
    
    @classmethod
    def enroll_in_program(
        cls,
        program_id: int,
        user_id: int,
        amount_paid: float = None
    ) -> 'ProgramEnrollment':
        """Enroll user in group program"""
        from app.models.group_coaching_models import GroupProgram, ProgramEnrollment
        from app import db
        
        # Check if already enrolled
        existing = ProgramEnrollment.query.filter_by(
            program_id=program_id,
            user_id=user_id
        ).first()
        
        if existing:
            return existing
        
        enrollment = ProgramEnrollment(
            program_id=program_id,
            user_id=user_id,
            amount_paid=amount_paid,
            payment_status='completed' if amount_paid else 'pending'
        )
        
        db.session.add(enrollment)
        
        # Update program participant count
        program = GroupProgram.query.get(program_id)
        program.current_participants += 1
        
        db.session.commit()
        
        logger.info(f"Enrolled user {user_id} in program {program_id}")
        return enrollment
    
    @classmethod
    def update_program_progress(
        cls,
        enrollment_id: int,
        milestones_completed: int = None,
        sessions_attended: int = None,
        points_earned: int = None
    ):
        """Update participant progress in program"""
        from app.models.group_coaching_models import ProgramEnrollment, ProgramMilestone
        from app import db
        
        enrollment = ProgramEnrollment.query.get(enrollment_id)
        if not enrollment:
            return
        
        if milestones_completed is not None:
            enrollment.milestones_completed = milestones_completed
        
        if sessions_attended is not None:
            enrollment.sessions_attended = sessions_attended
        
        if points_earned is not None:
            enrollment.points_earned += points_earned
        
        # Calculate progress percentage
        total_milestones = ProgramMilestone.query.filter_by(
            program_id=enrollment.program_id
        ).count()
        
        if total_milestones > 0:
            enrollment.progress_percentage = (enrollment.milestones_completed / total_milestones * 100)
        
        db.session.commit()
