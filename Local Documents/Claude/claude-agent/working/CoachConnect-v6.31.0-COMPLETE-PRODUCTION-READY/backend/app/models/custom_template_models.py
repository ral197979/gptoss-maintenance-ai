"""
Custom Templates Models - v6.8.0 Phase 2
Reusable session plans, exercise libraries, and coaching materials
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class SessionTemplate(db.Model):
    """Reusable session plan templates"""
    __tablename__ = 'session_templates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    creator_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Template Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    category = db.Column(db.String(100))  # fitness, music, business, etc.
    specialty = db.Column(db.String(100))  # Sub-category
    
    # Template Structure
    duration_minutes = db.Column(db.Integer, default=60)
    sections = db.Column(JSON)  # Array of session sections
    # Example: [
    #   {
    #     "title": "Warm-up",
    #     "duration_minutes": 10,
    #     "activities": ["Activity 1", "Activity 2"],
    #     "notes": "Focus on breathing"
    #   }
    # ]
    
    # Materials & Resources
    required_materials = db.Column(JSON, default=[])  # List of equipment/materials
    resource_files = db.Column(JSON, default=[])  # SharedFile IDs
    
    # Goals & Outcomes
    learning_objectives = db.Column(JSON, default=[])
    expected_outcomes = db.Column(JSON, default=[])
    
    # Difficulty
    difficulty_level = db.Column(db.String(50))  # beginner, intermediate, advanced
    prerequisites = db.Column(JSON, default=[])
    
    # Tags for Discovery
    tags = db.Column(JSON, default=[])
    
    # Visibility
    is_public = db.Column(db.Boolean, default=False)
    is_featured = db.Column(db.Boolean, default=False)
    
    # Usage Stats
    use_count = db.Column(db.Integer, default=0)
    rating_avg = db.Column(db.Float)
    rating_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    creator = db.relationship('User', backref='session_templates')
    
    def to_dict(self):
        return {
            'id': self.id,
            'creator_id': self.creator_id,
            'title': self.title,
            'description': self.description,
            'category': self.category,
            'specialty': self.specialty,
            'structure': {
                'duration_minutes': self.duration_minutes,
                'sections': self.sections
            },
            'materials': {
                'required_materials': self.required_materials,
                'resource_files': self.resource_files
            },
            'goals': {
                'learning_objectives': self.learning_objectives,
                'expected_outcomes': self.expected_outcomes
            },
            'difficulty_level': self.difficulty_level,
            'prerequisites': self.prerequisites,
            'tags': self.tags,
            'visibility': {
                'is_public': self.is_public,
                'is_featured': self.is_featured
            },
            'stats': {
                'use_count': self.use_count,
                'rating_avg': self.rating_avg,
                'rating_count': self.rating_count
            },
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class ExerciseLibrary(db.Model):
    """Library of exercises, drills, and activities"""
    __tablename__ = 'exercise_library'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    creator_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Exercise Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    category = db.Column(db.String(100))
    
    # Instructions
    instructions = db.Column(db.Text)
    steps = db.Column(JSON, default=[])  # Step-by-step instructions
    
    # Parameters
    duration_minutes = db.Column(db.Integer)
    repetitions = db.Column(db.Integer)
    sets = db.Column(db.Integer)
    intensity_level = db.Column(db.String(50))  # low, moderate, high
    
    # Equipment
    equipment_needed = db.Column(JSON, default=[])
    
    # Media
    video_url = db.Column(db.String(500))
    image_urls = db.Column(JSON, default=[])
    diagram_file_id = db.Column(db.Integer)  # SharedFile ID
    
    # Variations
    variations = db.Column(JSON, default=[])
    # Example: [
    #   {"title": "Beginner version", "description": "...", "modifications": [...]},
    #   {"title": "Advanced version", "description": "...", "modifications": [...]}
    # ]
    
    # Safety
    safety_notes = db.Column(db.Text)
    contraindications = db.Column(JSON, default=[])
    
    # Tags
    tags = db.Column(JSON, default=[])
    body_parts = db.Column(JSON, default=[])  # For fitness
    skills_targeted = db.Column(JSON, default=[])  # For music, sports, etc.
    
    # Visibility
    is_public = db.Column(db.Boolean, default=False)
    is_favorite = db.Column(db.Boolean, default=False)
    
    # Usage
    use_count = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    creator = db.relationship('User', backref='exercises')
    
    def to_dict(self):
        return {
            'id': self.id,
            'creator_id': self.creator_id,
            'title': self.title,
            'description': self.description,
            'category': self.category,
            'instructions': {
                'description': self.instructions,
                'steps': self.steps
            },
            'parameters': {
                'duration_minutes': self.duration_minutes,
                'repetitions': self.repetitions,
                'sets': self.sets,
                'intensity_level': self.intensity_level
            },
            'equipment_needed': self.equipment_needed,
            'media': {
                'video_url': self.video_url,
                'image_urls': self.image_urls,
                'diagram_file_id': self.diagram_file_id
            },
            'variations': self.variations,
            'safety': {
                'notes': self.safety_notes,
                'contraindications': self.contraindications
            },
            'tags': self.tags,
            'body_parts': self.body_parts,
            'skills_targeted': self.skills_targeted,
            'is_public': self.is_public,
            'is_favorite': self.is_favorite,
            'use_count': self.use_count,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class TemplateCollection(db.Model):
    """Collections of templates and exercises"""
    __tablename__ = 'template_collections'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    creator_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Collection Info
    title = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    category = db.Column(db.String(100))
    
    # Items
    session_template_ids = db.Column(JSON, default=[])
    exercise_ids = db.Column(JSON, default=[])
    file_ids = db.Column(JSON, default=[])  # SharedFile IDs
    
    # Organization
    order = db.Column(db.Integer, default=0)  # Sort order
    
    # Visibility
    is_public = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    creator = db.relationship('User', backref='template_collections')
    
    def to_dict(self):
        return {
            'id': self.id,
            'creator_id': self.creator_id,
            'title': self.title,
            'description': self.description,
            'category': self.category,
            'items': {
                'session_templates': self.session_template_ids or [],
                'exercises': self.exercise_ids or [],
                'files': self.file_ids or []
            },
            'order': self.order,
            'is_public': self.is_public,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class SessionFromTemplate(db.Model):
    """Track sessions created from templates"""
    __tablename__ = 'sessions_from_templates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    template_id = db.Column(db.Integer, db.ForeignKey('session_templates.id'), nullable=False)
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'), nullable=False)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Customizations Made
    customizations = db.Column(JSON, default={})
    notes = db.Column(db.Text)
    
    # Rating
    rating = db.Column(db.Integer)  # 1-5 how well template worked
    feedback = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    template = db.relationship('SessionTemplate', backref='usage_instances')
    booking = db.relationship('Booking', backref='template_usage')
    coach = db.relationship('User', backref='template_usages')
    
    def to_dict(self):
        return {
            'id': self.id,
            'template_id': self.template_id,
            'booking_id': self.booking_id,
            'coach_id': self.coach_id,
            'customizations': self.customizations,
            'notes': self.notes,
            'rating': self.rating,
            'feedback': self.feedback,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
