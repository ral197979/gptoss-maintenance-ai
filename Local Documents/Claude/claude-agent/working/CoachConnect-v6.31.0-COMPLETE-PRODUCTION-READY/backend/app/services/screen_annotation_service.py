"""
Screen Annotation Service - v6.8.0 Phase 2
Business logic for screen annotation and screenshot capture
"""

import logging
import uuid
from datetime import datetime
from typing import Dict, List, Optional
from io import BytesIO

logger = logging.getLogger(__name__)


class ScreenAnnotationService:
    """Service for managing screen annotations and captures"""
    
    # Annotation tool types
    TOOL_TYPES = {
        'pen': 'Freehand drawing',
        'highlighter': 'Semi-transparent highlighter',
        'arrow': 'Directional arrow',
        'rectangle': 'Rectangle shape',
        'circle': 'Circle/ellipse shape',
        'text': 'Text annotation',
        'spotlight': 'Spotlight/pointer'
    }
    
    @classmethod
    def create_annotation(
        cls,
        booking_id: int,
        user_id: int,
        annotation_type: str,
        annotation_data: Dict,
        session_id: str = None,
        screen_id: str = None,
        timestamp_ms: int = None,
        is_temporary: bool = True
    ) -> 'ScreenAnnotation':
        """
        Create a screen annotation
        
        Args:
            booking_id: Associated booking
            user_id: User creating annotation
            annotation_type: Type of annotation (pen, highlighter, etc.)
            annotation_data: Drawing data (points, etc.)
            session_id: Video session ID
            screen_id: Screen identifier
            timestamp_ms: Time in session
            is_temporary: Auto-fade annotation
            
        Returns:
            ScreenAnnotation instance
        """
        from app.models.screen_annotation_models import ScreenAnnotation
        from app import db
        
        if annotation_type not in cls.TOOL_TYPES:
            raise ValueError(f"Invalid annotation type: {annotation_type}")
        
        annotation = ScreenAnnotation(
            booking_id=booking_id,
            user_id=user_id,
            session_id=session_id,
            screen_id=screen_id,
            annotation_type=annotation_type,
            annotation_data=annotation_data,
            x=annotation_data.get('x', 0),
            y=annotation_data.get('y', 0),
            width=annotation_data.get('width', 0),
            height=annotation_data.get('height', 0),
            color=annotation_data.get('color', '#FF0000'),
            line_width=annotation_data.get('line_width', 3),
            opacity=annotation_data.get('opacity', 0.8),
            timestamp_ms=timestamp_ms or 0,
            duration_ms=annotation_data.get('duration_ms', 5000),
            is_temporary=is_temporary
        )
        
        db.session.add(annotation)
        db.session.commit()
        
        logger.info(f"Created {annotation_type} annotation for booking {booking_id}")
        return annotation
    
    @classmethod
    def get_session_annotations(
        cls,
        booking_id: int,
        session_id: str = None,
        include_cleared: bool = False
    ) -> List['ScreenAnnotation']:
        """Get all annotations for a session"""
        from app.models.screen_annotation_models import ScreenAnnotation
        
        query = ScreenAnnotation.query.filter_by(booking_id=booking_id)
        
        if session_id:
            query = query.filter_by(session_id=session_id)
        
        if not include_cleared:
            query = query.filter_by(is_visible=True)
        
        return query.order_by(ScreenAnnotation.timestamp_ms).all()
    
    @classmethod
    def clear_annotations(
        cls,
        booking_id: int,
        user_id: int,
        session_id: str = None
    ) -> int:
        """Clear annotations from session"""
        from app.models.screen_annotation_models import ScreenAnnotation
        from app import db
        
        query = ScreenAnnotation.query.filter_by(
            booking_id=booking_id,
            is_visible=True
        )
        
        if session_id:
            query = query.filter_by(session_id=session_id)
        
        annotations = query.all()
        count = len(annotations)
        
        for annotation in annotations:
            annotation.is_visible = False
            annotation.cleared_at = datetime.utcnow()
        
        db.session.commit()
        
        logger.info(f"Cleared {count} annotations for booking {booking_id}")
        return count
    
    @classmethod
    def capture_screenshot(
        cls,
        booking_id: int,
        user_id: int,
        title: str = None,
        description: str = None,
        image_data: bytes = None,
        width: int = None,
        height: int = None,
        session_timestamp_ms: int = None,
        include_annotations: bool = True
    ) -> 'ScreenCapture':
        """
        Capture screenshot of annotated screen
        
        Args:
            booking_id: Associated booking
            user_id: User capturing
            title: Screenshot title
            description: Description
            image_data: Image bytes
            width: Image width
            height: Image height
            session_timestamp_ms: Time in session
            include_annotations: Whether to include drawn annotations
            
        Returns:
            ScreenCapture instance
        """
        from app.models.screen_annotation_models import ScreenCapture
        from app import db
        
        # Generate unique filename
        filename = f"screen_capture_{uuid.uuid4().hex}.png"
        
        # In production, upload to S3/cloud storage
        image_path = f"/storage/screenshots/{booking_id}/{filename}"
        thumbnail_path = f"/storage/screenshots/{booking_id}/thumb_{filename}"
        
        # Calculate file size
        file_size = len(image_data) if image_data else 0
        
        # Count annotations if included
        annotation_count = 0
        if include_annotations:
            from app.models.screen_annotation_models import ScreenAnnotation
            annotation_count = ScreenAnnotation.query.filter_by(
                booking_id=booking_id,
                is_visible=True
            ).count()
        
        capture = ScreenCapture(
            booking_id=booking_id,
            user_id=user_id,
            title=title or f"Screenshot at {datetime.utcnow().strftime('%H:%M:%S')}",
            description=description,
            image_path=image_path,
            thumbnail_path=thumbnail_path,
            width=width,
            height=height,
            file_size=file_size,
            has_annotations=include_annotations and annotation_count > 0,
            annotation_count=annotation_count if include_annotations else 0,
            session_timestamp_ms=session_timestamp_ms
        )
        
        db.session.add(capture)
        db.session.commit()
        
        # Queue image processing (thumbnail generation, etc.)
        # cls._queue_image_processing(capture.id)
        
        logger.info(f"Captured screenshot for booking {booking_id}")
        return capture
    
    @classmethod
    def share_capture(
        cls,
        capture_id: int,
        user_id: int,
        shared_with_ids: List[int]
    ) -> bool:
        """Share screenshot with users"""
        from app.models.screen_annotation_models import ScreenCapture
        from app import db
        
        capture = ScreenCapture.query.get(capture_id)
        if not capture or capture.user_id != user_id:
            return False
        
        # Update shared list
        current_shared = set(capture.shared_with or [])
        current_shared.update(shared_with_ids)
        capture.shared_with = list(current_shared)
        capture.is_shared = True
        
        db.session.commit()
        
        return True
    
    @classmethod
    def save_annotation_preset(
        cls,
        user_id: int,
        name: str,
        tool_type: str,
        color: str,
        line_width: int,
        opacity: float,
        is_default: bool = False,
        settings: Dict = None
    ) -> 'AnnotationPreset':
        """Save annotation tool preset"""
        from app.models.screen_annotation_models import AnnotationPreset
        from app import db
        
        # If setting as default, unset other defaults
        if is_default:
            AnnotationPreset.query.filter_by(
                user_id=user_id,
                is_default=True
            ).update({'is_default': False})
        
        preset = AnnotationPreset(
            user_id=user_id,
            name=name,
            tool_type=tool_type,
            color=color,
            line_width=line_width,
            opacity=opacity,
            is_default=is_default,
            settings=settings or {}
        )
        
        db.session.add(preset)
        db.session.commit()
        
        return preset
    
    @classmethod
    def get_user_presets(cls, user_id: int) -> List['AnnotationPreset']:
        """Get user's annotation presets"""
        from app.models.screen_annotation_models import AnnotationPreset
        
        return AnnotationPreset.query.filter_by(
            user_id=user_id
        ).order_by(
            AnnotationPreset.is_default.desc(),
            AnnotationPreset.use_count.desc()
        ).all()
    
    @classmethod
    def get_annotation_history(
        cls,
        booking_id: int,
        start_time_ms: int = None,
        end_time_ms: int = None
    ) -> List[Dict]:
        """
        Get annotation history for replay
        
        Returns list of annotations ordered by timestamp
        """
        from app.models.screen_annotation_models import ScreenAnnotation
        
        query = ScreenAnnotation.query.filter_by(booking_id=booking_id)
        
        if start_time_ms is not None:
            query = query.filter(ScreenAnnotation.timestamp_ms >= start_time_ms)
        
        if end_time_ms is not None:
            query = query.filter(ScreenAnnotation.timestamp_ms <= end_time_ms)
        
        annotations = query.order_by(ScreenAnnotation.timestamp_ms).all()
        
        # Format for replay
        history = []
        for annotation in annotations:
            history.append({
                'timestamp_ms': annotation.timestamp_ms,
                'duration_ms': annotation.duration_ms,
                'type': annotation.annotation_type,
                'data': annotation.annotation_data,
                'style': {
                    'color': annotation.color,
                    'line_width': annotation.line_width,
                    'opacity': annotation.opacity
                },
                'action': 'show' if annotation.is_visible else 'hide'
            })
        
        return history
