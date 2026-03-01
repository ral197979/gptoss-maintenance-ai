"""
Community Engagement Service - v6.12.0
Leaderboards, events, shared resources, and member connections
"""

import logging
from datetime import datetime, date
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class LeaderboardService:
    """Service for leaderboard management"""
    
    @classmethod
    def create_leaderboard(
        cls,
        scope_type: str,
        scope_id: int,
        name: str,
        leaderboard_type: str = 'points',
        timeframe: str = 'all_time'
    ) -> 'Leaderboard':
        """Create a leaderboard"""
        from app.models.community_engagement_models import Leaderboard
        from app import db
        
        leaderboard = Leaderboard(
            scope_type=scope_type,
            scope_id=scope_id,
            name=name,
            leaderboard_type=leaderboard_type,
            timeframe=timeframe
        )
        
        db.session.add(leaderboard)
        db.session.commit()
        
        logger.info(f"Created leaderboard {leaderboard.id}: {name}")
        return leaderboard
    
    @classmethod
    def update_leaderboard_entry(
        cls,
        leaderboard_id: int,
        user_id: int,
        score: float,
        score_details: Dict = None
    ) -> 'LeaderboardEntry':
        """Update or create leaderboard entry"""
        from app.models.community_engagement_models import LeaderboardEntry
        from app import db
        
        entry = LeaderboardEntry.query.filter_by(
            leaderboard_id=leaderboard_id,
            user_id=user_id
        ).first()
        
        if entry:
            entry.previous_rank = entry.rank
            entry.score = score
            if score_details:
                entry.score_details = score_details
        else:
            entry = LeaderboardEntry(
                leaderboard_id=leaderboard_id,
                user_id=user_id,
                score=score,
                score_details=score_details or {}
            )
            db.session.add(entry)
        
        db.session.commit()
        
        # Recalculate rankings
        cls._recalculate_rankings(leaderboard_id)
        
        return entry
    
    @classmethod
    def _recalculate_rankings(cls, leaderboard_id: int):
        """Recalculate all rankings for a leaderboard"""
        from app.models.community_engagement_models import LeaderboardEntry
        from app import db
        
        entries = LeaderboardEntry.query.filter_by(
            leaderboard_id=leaderboard_id
        ).order_by(LeaderboardEntry.score.desc()).all()
        
        for idx, entry in enumerate(entries, start=1):
            entry.rank = idx
        
        db.session.commit()
    
    @classmethod
    def get_leaderboard_rankings(
        cls,
        leaderboard_id: int,
        limit: int = 10
    ) -> List[Dict]:
        """Get top rankings"""
        from app.models.community_engagement_models import LeaderboardEntry
        
        entries = LeaderboardEntry.query.filter_by(
            leaderboard_id=leaderboard_id
        ).order_by(LeaderboardEntry.rank).limit(limit).all()
        
        return [e.to_dict() for e in entries]
    
    @classmethod
    def get_user_rank(cls, leaderboard_id: int, user_id: int) -> Optional[Dict]:
        """Get specific user's rank"""
        from app.models.community_engagement_models import LeaderboardEntry
        
        entry = LeaderboardEntry.query.filter_by(
            leaderboard_id=leaderboard_id,
            user_id=user_id
        ).first()
        
        return entry.to_dict() if entry else None


class EventService:
    """Service for community event management"""
    
    @classmethod
    def create_event(
        cls,
        community_id: int,
        organizer_id: int,
        title: str,
        start_time: datetime,
        end_time: datetime,
        **kwargs
    ) -> 'CommunityEvent':
        """Create community event"""
        from app.models.community_engagement_models import CommunityEvent
        from app import db
        
        event = CommunityEvent(
            community_id=community_id,
            organizer_id=organizer_id,
            title=title,
            start_time=start_time,
            end_time=end_time,
            **kwargs
        )
        
        db.session.add(event)
        db.session.commit()
        
        logger.info(f"Created event {event.id}: {title}")
        return event
    
    @classmethod
    def create_rsvp(
        cls,
        event_id: int,
        user_id: int,
        response: str = 'yes',
        notes: str = None
    ) -> 'EventRSVP':
        """Create or update RSVP"""
        from app.models.community_engagement_models import EventRSVP, CommunityEvent
        from app import db
        
        # Check for existing RSVP
        rsvp = EventRSVP.query.filter_by(
            event_id=event_id,
            user_id=user_id
        ).first()
        
        if rsvp:
            old_response = rsvp.response
            rsvp.response = response
            rsvp.notes = notes
        else:
            old_response = None
            rsvp = EventRSVP(
                event_id=event_id,
                user_id=user_id,
                response=response,
                notes=notes
            )
            db.session.add(rsvp)
        
        # Update event attendee count
        event = CommunityEvent.query.get(event_id)
        if old_response != 'yes' and response == 'yes':
            event.current_attendees += 1
        elif old_response == 'yes' and response != 'yes':
            event.current_attendees -= 1
        
        db.session.commit()
        
        return rsvp
    
    @classmethod
    def check_in_attendee(cls, event_id: int, user_id: int) -> bool:
        """Check in attendee to event"""
        from app.models.community_engagement_models import EventRSVP
        from app import db
        
        rsvp = EventRSVP.query.filter_by(
            event_id=event_id,
            user_id=user_id
        ).first()
        
        if not rsvp:
            return False
        
        rsvp.attended = True
        rsvp.check_in_time = datetime.utcnow()
        db.session.commit()
        
        return True
    
    @classmethod
    def get_upcoming_events(
        cls,
        community_id: int,
        limit: int = 10
    ) -> List[Dict]:
        """Get upcoming events"""
        from app.models.community_engagement_models import CommunityEvent
        
        events = CommunityEvent.query.filter_by(
            community_id=community_id,
            status='scheduled'
        ).filter(
            CommunityEvent.start_time > datetime.utcnow()
        ).order_by(
            CommunityEvent.start_time
        ).limit(limit).all()
        
        return [e.to_dict() for e in events]


class ResourceService:
    """Service for shared resource management"""
    
    @classmethod
    def upload_resource(
        cls,
        community_id: int,
        uploaded_by: int,
        title: str,
        file_url: str,
        resource_type: str,
        **kwargs
    ) -> 'SharedResource':
        """Upload shared resource"""
        from app.models.community_engagement_models import SharedResource
        from app import db
        
        resource = SharedResource(
            community_id=community_id,
            uploaded_by=uploaded_by,
            title=title,
            file_url=file_url,
            resource_type=resource_type,
            **kwargs
        )
        
        db.session.add(resource)
        db.session.commit()
        
        logger.info(f"Uploaded resource {resource.id}: {title}")
        return resource
    
    @classmethod
    def track_resource_view(cls, resource_id: int):
        """Track resource view"""
        from app.models.community_engagement_models import SharedResource
        from app import db
        
        resource = SharedResource.query.get(resource_id)
        if resource:
            resource.view_count += 1
            db.session.commit()
    
    @classmethod
    def track_resource_download(cls, resource_id: int):
        """Track resource download"""
        from app.models.community_engagement_models import SharedResource
        from app import db
        
        resource = SharedResource.query.get(resource_id)
        if resource:
            resource.download_count += 1
            db.session.commit()
    
    @classmethod
    def get_resources_by_category(
        cls,
        community_id: int,
        category: str = None,
        limit: int = 20
    ) -> List[Dict]:
        """Get resources by category"""
        from app.models.community_engagement_models import SharedResource
        
        query = SharedResource.query.filter_by(
            community_id=community_id,
            is_approved=True
        )
        
        if category:
            query = query.filter_by(category=category)
        
        resources = query.order_by(
            SharedResource.created_at.desc()
        ).limit(limit).all()
        
        return [r.to_dict() for r in resources]
    
    @classmethod
    def create_resource_version(
        cls,
        resource_id: int,
        uploaded_by: int,
        file_url: str,
        version: str
    ) -> 'SharedResource':
        """Create new version of resource"""
        from app.models.community_engagement_models import SharedResource
        from app import db
        
        original = SharedResource.query.get(resource_id)
        if not original:
            return None
        
        new_version = SharedResource(
            community_id=original.community_id,
            uploaded_by=uploaded_by,
            title=original.title,
            description=original.description,
            resource_type=original.resource_type,
            file_url=file_url,
            category=original.category,
            tags=original.tags,
            version=version,
            previous_version_id=resource_id
        )
        
        db.session.add(new_version)
        db.session.commit()
        
        logger.info(f"Created version {version} of resource {resource_id}")
        return new_version


class ConnectionService:
    """Service for member connections"""
    
    @classmethod
    def create_connection(
        cls,
        user_id: int,
        connected_user_id: int,
        connection_type: str = 'follow'
    ) -> 'MemberConnection':
        """Create connection between members"""
        from app.models.community_engagement_models import MemberConnection
        from app import db
        
        # Check for existing connection
        existing = MemberConnection.query.filter_by(
            user_id=user_id,
            connected_user_id=connected_user_id
        ).first()
        
        if existing:
            return existing
        
        connection = MemberConnection(
            user_id=user_id,
            connected_user_id=connected_user_id,
            connection_type=connection_type,
            status='active' if connection_type == 'follow' else 'pending'
        )
        
        db.session.add(connection)
        db.session.commit()
        
        logger.info(f"Created connection from {user_id} to {connected_user_id}")
        return connection
    
    @classmethod
    def get_user_connections(
        cls,
        user_id: int,
        connection_type: str = None
    ) -> List[Dict]:
        """Get user's connections"""
        from app.models.community_engagement_models import MemberConnection
        
        query = MemberConnection.query.filter_by(
            user_id=user_id,
            status='active'
        )
        
        if connection_type:
            query = query.filter_by(connection_type=connection_type)
        
        connections = query.all()
        return [c.to_dict() for c in connections]
    
    @classmethod
    def get_followers(cls, user_id: int) -> List[Dict]:
        """Get user's followers"""
        from app.models.community_engagement_models import MemberConnection
        
        followers = MemberConnection.query.filter_by(
            connected_user_id=user_id,
            connection_type='follow',
            status='active'
        ).all()
        
        return [f.to_dict() for f in followers]
