"""
Whiteboard Service - v6.8.0
Business logic for collaborative whiteboard functionality
"""

import logging
import uuid
import base64
from io import BytesIO
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class WhiteboardService:
    """Service for managing whiteboard operations"""
    
    # Canvas templates
    TEMPLATES = {
        'blank': {
            'background': '#FFFFFF',
            'objects': []
        },
        'lined': {
            'background': '#FFFFFF',
            'objects': [
                {'type': 'line', 'x1': 0, 'y1': i*40, 'x2': 1920, 'y2': i*40, 
                 'color': '#E0E0E0', 'width': 1}
                for i in range(1, 27)
            ]
        },
        'grid': {
            'background': '#FFFFFF',
            'objects': [
                # Horizontal lines
                *[{'type': 'line', 'x1': 0, 'y1': i*40, 'x2': 1920, 'y2': i*40,
                   'color': '#E0E0E0', 'width': 1} for i in range(0, 28)],
                # Vertical lines
                *[{'type': 'line', 'x1': i*40, 'y1': 0, 'x2': i*40, 'y2': 1080,
                   'color': '#E0E0E0', 'width': 1} for i in range(0, 49)]
            ]
        },
        'chart': {
            'background': '#FFFFFF',
            'objects': [
                # Y-axis
                {'type': 'line', 'x1': 100, 'y1': 50, 'x2': 100, 'y2': 950,
                 'color': '#333333', 'width': 2},
                # X-axis
                {'type': 'line', 'x1': 100, 'y1': 950, 'x2': 1800, 'y2': 950,
                 'color': '#333333', 'width': 2},
                # Grid lines
                *[{'type': 'line', 'x1': 100, 'y1': 50+i*90, 'x2': 1800, 'y2': 50+i*90,
                   'color': '#E0E0E0', 'width': 1} for i in range(1, 10)]
            ]
        }
    }
    
    @classmethod
    def create_whiteboard(
        cls,
        coach_id: int,
        client_id: int = None,
        booking_id: int = None,
        title: str = 'Untitled Board',
        template_type: str = 'blank'
    ) -> 'Whiteboard':
        """
        Create a new whiteboard
        
        Args:
            coach_id: Coach creating the board
            client_id: Optional client participant
            booking_id: Optional associated booking
            title: Board title
            template_type: Template to use
            
        Returns:
            Whiteboard instance
        """
        from app.models.whiteboard_models import Whiteboard
        from app import db
        
        # Get template data
        template = cls.TEMPLATES.get(template_type, cls.TEMPLATES['blank'])
        
        # Generate share token
        share_token = str(uuid.uuid4())
        
        whiteboard = Whiteboard(
            coach_id=coach_id,
            client_id=client_id,
            booking_id=booking_id,
            title=title,
            template_type=template_type,
            canvas_data={'objects': template['objects']},
            background_color=template['background'],
            share_token=share_token
        )
        
        db.session.add(whiteboard)
        db.session.commit()
        
        logger.info(f"Created whiteboard {whiteboard.id} for coach {coach_id}")
        return whiteboard
    
    @classmethod
    def add_stroke(
        cls,
        whiteboard_id: int,
        user_id: int,
        stroke_type: str,
        stroke_data: Dict
    ) -> 'WhiteboardStroke':
        """
        Add a drawing stroke to the whiteboard
        
        Args:
            whiteboard_id: Whiteboard ID
            user_id: User making the stroke
            stroke_type: Type of stroke (pen, line, shape, text, etc.)
            stroke_data: Stroke details
            
        Returns:
            WhiteboardStroke instance
        """
        from app.models.whiteboard_models import Whiteboard, WhiteboardStroke
        from app import db
        
        whiteboard = Whiteboard.query.get(whiteboard_id)
        if not whiteboard:
            raise ValueError(f"Whiteboard {whiteboard_id} not found")
        
        if whiteboard.is_locked:
            raise ValueError("Whiteboard is locked")
        
        # Get next sequence number
        last_stroke = WhiteboardStroke.query.filter_by(
            whiteboard_id=whiteboard_id
        ).order_by(WhiteboardStroke.sequence_number.desc()).first()
        
        sequence_number = (last_stroke.sequence_number + 1) if last_stroke else 1
        
        # Create stroke
        stroke = WhiteboardStroke(
            whiteboard_id=whiteboard_id,
            user_id=user_id,
            stroke_type=stroke_type,
            stroke_data=stroke_data,
            x=stroke_data.get('x', 0),
            y=stroke_data.get('y', 0),
            width=stroke_data.get('width', 0),
            height=stroke_data.get('height', 0),
            color=stroke_data.get('color', '#000000'),
            line_width=stroke_data.get('line_width', 2),
            opacity=stroke_data.get('opacity', 1.0),
            sequence_number=sequence_number
        )
        
        db.session.add(stroke)
        
        # Update whiteboard
        whiteboard.total_strokes += 1
        whiteboard.last_edited_at = datetime.utcnow()
        
        # Add stroke to canvas_data
        if not whiteboard.canvas_data:
            whiteboard.canvas_data = {'objects': []}
        
        canvas_objects = whiteboard.canvas_data.get('objects', [])
        canvas_objects.append({
            'id': stroke.id,
            'type': stroke_type,
            **stroke_data
        })
        whiteboard.canvas_data = {'objects': canvas_objects}
        
        db.session.commit()
        
        return stroke
    
    @classmethod
    def update_active_users(cls, whiteboard_id: int, user_id: int, is_active: bool):
        """Update list of active users on whiteboard"""
        from app.models.whiteboard_models import Whiteboard
        from app import db
        
        whiteboard = Whiteboard.query.get(whiteboard_id)
        if not whiteboard:
            return
        
        active_users = whiteboard.active_users or []
        
        if is_active and user_id not in active_users:
            active_users.append(user_id)
        elif not is_active and user_id in active_users:
            active_users.remove(user_id)
        
        whiteboard.active_users = active_users
        db.session.commit()
    
    @classmethod
    def export_to_image(cls, whiteboard_id: int, format: str = 'png') -> bytes:
        """
        Export whiteboard to image
        
        Args:
            whiteboard_id: Whiteboard ID
            format: Image format (png, jpg)
            
        Returns:
            Image bytes
        """
        from app.models.whiteboard_models import Whiteboard
        
        whiteboard = Whiteboard.query.get(whiteboard_id)
        if not whiteboard:
            raise ValueError(f"Whiteboard {whiteboard_id} not found")
        
        # In production, would use headless browser or canvas library
        # For now, return placeholder
        
        try:
            from PIL import Image, ImageDraw, ImageFont
            
            # Create image
            img = Image.new('RGB', 
                          (whiteboard.canvas_width, whiteboard.canvas_height),
                          color=whiteboard.background_color)
            
            draw = ImageDraw.Draw(img)
            
            # Draw canvas objects
            canvas_objects = whiteboard.canvas_data.get('objects', [])
            
            for obj in canvas_objects:
                obj_type = obj.get('type')
                
                if obj_type == 'line':
                    draw.line(
                        [(obj.get('x1', 0), obj.get('y1', 0)),
                         (obj.get('x2', 0), obj.get('y2', 0))],
                        fill=obj.get('color', '#000000'),
                        width=obj.get('line_width', 2)
                    )
                
                elif obj_type == 'rectangle':
                    draw.rectangle(
                        [(obj.get('x', 0), obj.get('y', 0)),
                         (obj.get('x', 0) + obj.get('width', 0),
                          obj.get('y', 0) + obj.get('height', 0))],
                        outline=obj.get('color', '#000000'),
                        width=obj.get('line_width', 2)
                    )
                
                elif obj_type == 'circle':
                    draw.ellipse(
                        [(obj.get('x', 0), obj.get('y', 0)),
                         (obj.get('x', 0) + obj.get('width', 0),
                          obj.get('y', 0) + obj.get('height', 0))],
                        outline=obj.get('color', '#000000'),
                        width=obj.get('line_width', 2)
                    )
                
                elif obj_type == 'text':
                    try:
                        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 20)
                    except:
                        font = ImageFont.load_default()
                    
                    draw.text(
                        (obj.get('x', 0), obj.get('y', 0)),
                        obj.get('text', ''),
                        fill=obj.get('color', '#000000'),
                        font=font
                    )
            
            # Save to bytes
            output = BytesIO()
            img.save(output, format=format.upper())
            return output.getvalue()
            
        except Exception as e:
            logger.error(f"Error exporting whiteboard: {e}")
            # Return empty image as fallback
            img = Image.new('RGB', (800, 600), color='white')
            output = BytesIO()
            img.save(output, format='PNG')
            return output.getvalue()
    
    @classmethod
    def clear_whiteboard(cls, whiteboard_id: int):
        """Clear all content from whiteboard"""
        from app.models.whiteboard_models import Whiteboard, WhiteboardStroke
        from app import db
        
        whiteboard = Whiteboard.query.get(whiteboard_id)
        if not whiteboard:
            raise ValueError(f"Whiteboard {whiteboard_id} not found")
        
        # Delete all strokes
        WhiteboardStroke.query.filter_by(whiteboard_id=whiteboard_id).delete()
        
        # Clear canvas data
        template = cls.TEMPLATES.get(whiteboard.template_type, cls.TEMPLATES['blank'])
        whiteboard.canvas_data = {'objects': template['objects']}
        whiteboard.total_strokes = 0
        
        db.session.commit()
    
    @classmethod
    def duplicate_whiteboard(cls, whiteboard_id: int, new_coach_id: int) -> 'Whiteboard':
        """Create a copy of an existing whiteboard"""
        from app.models.whiteboard_models import Whiteboard
        from app import db
        
        original = Whiteboard.query.get(whiteboard_id)
        if not original:
            raise ValueError(f"Whiteboard {whiteboard_id} not found")
        
        # Create new whiteboard
        duplicate = Whiteboard(
            coach_id=new_coach_id,
            title=f"Copy of {original.title}",
            description=original.description,
            template_type=original.template_type,
            canvas_data=original.canvas_data.copy() if original.canvas_data else {},
            canvas_width=original.canvas_width,
            canvas_height=original.canvas_height,
            background_color=original.background_color,
            share_token=str(uuid.uuid4())
        )
        
        db.session.add(duplicate)
        db.session.commit()
        
        return duplicate
    
    @classmethod
    def create_template(
        cls,
        creator_id: int,
        name: str,
        whiteboard_id: int = None,
        template_data: Dict = None,
        is_public: bool = False
    ) -> 'WhiteboardTemplate':
        """Create a reusable template from whiteboard or custom data"""
        from app.models.whiteboard_models import WhiteboardTemplate, Whiteboard
        from app import db
        
        if whiteboard_id:
            # Create from existing whiteboard
            whiteboard = Whiteboard.query.get(whiteboard_id)
            if not whiteboard:
                raise ValueError(f"Whiteboard {whiteboard_id} not found")
            
            template_data = whiteboard.canvas_data
            canvas_width = whiteboard.canvas_width
            canvas_height = whiteboard.canvas_height
            background_color = whiteboard.background_color
        else:
            # Create from provided data
            canvas_width = 1920
            canvas_height = 1080
            background_color = '#FFFFFF'
        
        template = WhiteboardTemplate(
            creator_id=creator_id,
            name=name,
            template_data=template_data,
            canvas_width=canvas_width,
            canvas_height=canvas_height,
            background_color=background_color,
            is_public=is_public
        )
        
        db.session.add(template)
        db.session.commit()
        
        return template
