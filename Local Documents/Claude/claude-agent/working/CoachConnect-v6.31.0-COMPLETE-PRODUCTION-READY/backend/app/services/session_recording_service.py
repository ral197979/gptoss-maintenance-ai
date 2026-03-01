"""
Session Recording Service - v6.8.0 Phase 2
Business logic for video recording, storage, and playback
"""

import logging
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class SessionRecordingService:
    """Service for managing session recordings"""
    
    @classmethod
    def create_recording(
        cls,
        booking_id: int,
        coach_id: int,
        client_id: int,
        title: str = None,
        description: str = None,
        consent_given: bool = False,
        consent_by: int = None
    ) -> 'SessionRecording':
        """
        Create a new session recording
        
        Args:
            booking_id: Associated booking
            coach_id: Coach in session
            client_id: Client in session
            title: Recording title
            description: Description
            consent_given: Recording consent
            consent_by: User ID who consented
            
        Returns:
            SessionRecording instance
        """
        from app.models.session_recording_models import SessionRecording
        from app import db
        
        # Generate unique token
        share_token = str(uuid.uuid4())
        
        # Set auto-expiration (90 days default)
        expires_at = datetime.utcnow() + timedelta(days=90)
        
        recording = SessionRecording(
            booking_id=booking_id,
            coach_id=coach_id,
            client_id=client_id,
            title=title or f"Session Recording - {datetime.utcnow().strftime('%Y-%m-%d')}",
            description=description,
            share_token=share_token,
            expires_at=expires_at,
            consent_given=consent_given,
            consent_by=consent_by,
            consent_at=datetime.utcnow() if consent_given else None,
            processing_status='pending'
        )
        
        db.session.add(recording)
        db.session.commit()
        
        logger.info(f"Created recording for booking {booking_id}")
        return recording
    
    @classmethod
    def upload_video(
        cls,
        recording_id: int,
        video_data: bytes,
        duration_seconds: int,
        resolution: str = None,
        codec: str = None
    ) -> 'SessionRecording':
        """
        Upload video file for recording
        
        Args:
            recording_id: Recording ID
            video_data: Video file bytes
            duration_seconds: Video duration
            resolution: Video resolution (e.g., "1920x1080")
            codec: Video codec
            
        Returns:
            Updated SessionRecording
        """
        from app.models.session_recording_models import SessionRecording
        from app import db
        
        recording = SessionRecording.query.get(recording_id)
        if not recording:
            raise ValueError("Recording not found")
        
        # Generate file paths
        filename = f"recording_{uuid.uuid4().hex}.mp4"
        video_path = f"/storage/recordings/{recording.booking_id}/{filename}"
        thumbnail_path = f"/storage/recordings/{recording.booking_id}/thumb_{filename}.jpg"
        
        # In production, upload to S3/cloud storage
        # video_url = cls._upload_to_cloud(video_data, video_path)
        
        recording.video_path = video_path
        recording.thumbnail_path = thumbnail_path
        recording.duration_seconds = duration_seconds
        recording.file_size = len(video_data)
        recording.resolution = resolution
        recording.codec = codec
        recording.uploaded_at = datetime.utcnow()
        recording.processing_status = 'processing'
        
        db.session.commit()
        
        # Queue for processing (transcription, thumbnail generation)
        # cls._queue_video_processing(recording_id)
        
        logger.info(f"Uploaded video for recording {recording_id}")
        return recording
    
    @classmethod
    def mark_processing_complete(
        cls,
        recording_id: int,
        success: bool = True,
        error: str = None
    ):
        """Mark recording processing as complete"""
        from app.models.session_recording_models import SessionRecording
        from app import db
        
        recording = SessionRecording.query.get(recording_id)
        if not recording:
            return
        
        if success:
            recording.processing_status = 'completed'
            recording.processed_at = datetime.utcnow()
            recording.processing_progress = 100
        else:
            recording.processing_status = 'failed'
            recording.processing_error = error
        
        db.session.commit()
    
    @classmethod
    def add_bookmark(
        cls,
        recording_id: int,
        user_id: int,
        timestamp_seconds: int,
        title: str,
        description: str = None,
        bookmark_type: str = 'chapter',
        tags: List[str] = None
    ) -> 'RecordingBookmark':
        """
        Add a bookmark/chapter to recording
        
        Args:
            recording_id: Recording ID
            user_id: User adding bookmark
            timestamp_seconds: Time in video
            title: Bookmark title
            description: Description
            bookmark_type: Type (chapter, note, highlight, question)
            tags: Optional tags
            
        Returns:
            RecordingBookmark instance
        """
        from app.models.session_recording_models import RecordingBookmark
        from app import db
        
        bookmark = RecordingBookmark(
            recording_id=recording_id,
            user_id=user_id,
            timestamp_seconds=timestamp_seconds,
            title=title,
            description=description,
            bookmark_type=bookmark_type,
            tags=tags or []
        )
        
        db.session.add(bookmark)
        db.session.commit()
        
        logger.info(f"Added bookmark to recording {recording_id} at {timestamp_seconds}s")
        return bookmark
    
    @classmethod
    def track_view(
        cls,
        recording_id: int,
        user_id: int = None,
        watch_duration_seconds: int = None,
        last_position_seconds: int = None,
        completed: bool = False,
        device_type: str = None,
        ip_address: str = None,
        user_agent: str = None
    ) -> 'RecordingView':
        """
        Track recording view for analytics
        
        Args:
            recording_id: Recording ID
            user_id: Viewer ID
            watch_duration_seconds: How long watched
            last_position_seconds: Last playback position
            completed: Watched to end
            device_type: Device type
            ip_address: IP address
            user_agent: User agent
            
        Returns:
            RecordingView instance
        """
        from app.models.session_recording_models import SessionRecording, RecordingView
        from app import db
        
        # Increment view count
        recording = SessionRecording.query.get(recording_id)
        if recording:
            recording.view_count += 1
        
        view = RecordingView(
            recording_id=recording_id,
            user_id=user_id,
            watch_duration_seconds=watch_duration_seconds,
            last_position_seconds=last_position_seconds,
            completed=completed,
            device_type=device_type,
            ip_address=ip_address,
            user_agent=user_agent,
            ended_at=datetime.utcnow() if watch_duration_seconds else None
        )
        
        db.session.add(view)
        db.session.commit()
        
        return view
    
    @classmethod
    def generate_transcript(
        cls,
        recording_id: int,
        full_transcript: str,
        transcript_segments: List[Dict],
        language: str = 'en',
        confidence_score: float = None,
        keywords: List[str] = None
    ) -> 'RecordingTranscript':
        """
        Generate transcript for recording
        
        Args:
            recording_id: Recording ID
            full_transcript: Complete transcript text
            transcript_segments: Timestamped segments
            language: Transcript language
            confidence_score: Transcription confidence
            keywords: Extracted keywords
            
        Returns:
            RecordingTranscript instance
        """
        from app.models.session_recording_models import RecordingTranscript
        from app import db
        
        # Check if transcript exists
        transcript = RecordingTranscript.query.filter_by(
            recording_id=recording_id
        ).first()
        
        if transcript:
            # Update existing
            transcript.full_transcript = full_transcript
            transcript.transcript_segments = transcript_segments
            transcript.language = language
            transcript.confidence_score = confidence_score
            transcript.keywords = keywords or []
            transcript.status = 'completed'
        else:
            # Create new
            transcript = RecordingTranscript(
                recording_id=recording_id,
                full_transcript=full_transcript,
                transcript_segments=transcript_segments,
                language=language,
                confidence_score=confidence_score,
                keywords=keywords or [],
                status='completed'
            )
            db.session.add(transcript)
        
        db.session.commit()
        
        logger.info(f"Generated transcript for recording {recording_id}")
        return transcript
    
    @classmethod
    def share_recording(
        cls,
        recording_id: int,
        shared_with_ids: List[int],
        expires_hours: int = None
    ) -> bool:
        """Share recording with users"""
        from app.models.session_recording_models import SessionRecording
        from app import db
        
        recording = SessionRecording.query.get(recording_id)
        if not recording:
            return False
        
        # Update shared list
        current_shared = set(recording.shared_with or [])
        current_shared.update(shared_with_ids)
        recording.shared_with = list(current_shared)
        
        # Set expiration if provided
        if expires_hours:
            recording.share_expires_at = datetime.utcnow() + timedelta(hours=expires_hours)
        
        db.session.commit()
        
        return True
    
    @classmethod
    def check_access(cls, recording_id: int, user_id: int) -> bool:
        """Check if user has access to recording"""
        from app.models.session_recording_models import SessionRecording
        
        recording = SessionRecording.query.get(recording_id)
        if not recording:
            return False
        
        # Coach and client always have access
        if user_id in [recording.coach_id, recording.client_id]:
            return True
        
        # Check shared list
        if user_id in (recording.shared_with or []):
            # Check expiration
            if recording.share_expires_at:
                if datetime.utcnow() > recording.share_expires_at:
                    return False
            return True
        
        return False
    
    @classmethod
    def get_playback_info(cls, recording_id: int) -> Dict:
        """Get playback information with bookmarks"""
        from app.models.session_recording_models import SessionRecording
        
        recording = SessionRecording.query.get(recording_id)
        if not recording:
            return None
        
        # Get bookmarks sorted by timestamp
        bookmarks = sorted(
            recording.bookmarks,
            key=lambda b: b.timestamp_seconds
        ) if recording.bookmarks else []
        
        return {
            'recording': recording.to_dict(include_path=True),
            'bookmarks': [b.to_dict() for b in bookmarks],
            'transcript': recording.transcript.to_dict() if recording.transcript else None,
            'chapters': [b.to_dict() for b in bookmarks if b.bookmark_type == 'chapter']
        }
    
    @classmethod
    def delete_recording(cls, recording_id: int, user_id: int) -> bool:
        """Delete a recording (soft delete)"""
        from app.models.session_recording_models import SessionRecording
        from app import db
        
        recording = SessionRecording.query.get(recording_id)
        if not recording or recording.coach_id != user_id:
            return False
        
        # Set expiration to now (will be cleaned up)
        recording.expires_at = datetime.utcnow()
        
        db.session.commit()
        
        return True
