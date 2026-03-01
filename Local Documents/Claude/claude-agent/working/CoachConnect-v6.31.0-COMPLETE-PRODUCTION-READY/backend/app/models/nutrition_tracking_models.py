"""
Food Logging & Tracking Models - v6.20.0
Client food logging and coach monitoring for accountability
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class FoodLog(db.Model):
    """Client food logging for accountability"""
    __tablename__ = 'food_logs'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Date & Time
    log_date = db.Column(db.Date, nullable=False, index=True)
    log_time = db.Column(db.String(50))  # "12:30 PM"
    
    # Meal Type
    meal_type = db.Column(db.String(50))
    # breakfast, lunch, dinner, snack, pre_workout, post_workout
    
    # Food Item
    food_name = db.Column(db.String(500), nullable=False)
    food_description = db.Column(db.Text)
    
    # Portion
    serving_size = db.Column(db.String(100))
    quantity = db.Column(db.Float, default=1.0)
    
    # Nutrition (optional - for tracking compliance)
    calories = db.Column(db.Integer)
    protein = db.Column(db.Integer)
    carbs = db.Column(db.Integer)
    fats = db.Column(db.Integer)
    
    # Photo Evidence
    photo_url = db.Column(db.String(500))
    
    # Source
    meal_plan_meal_id = db.Column(db.Integer, db.ForeignKey('meals.id'))  # If from meal plan
    recipe_id = db.Column(db.Integer, db.ForeignKey('recipes.id'))  # If from recipe
    
    # Logging Method
    log_method = db.Column(db.String(50), default='manual')
    # manual, photo, barcode, meal_plan
    
    # Notes
    notes = db.Column(db.Text)
    
    # Coach Feedback
    coach_feedback = db.Column(db.Text)
    coach_reviewed = db.Column(db.Boolean, default=False)
    reviewed_at = db.Column(db.DateTime)
    
    # Compliance (if part of meal plan)
    is_compliant = db.Column(db.Boolean)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', foreign_keys=[user_id], backref='food_logs')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='client_food_logs')
    recipe = db.relationship('Recipe', backref='food_logs')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'coach_id': self.coach_id,
            'date': self.log_date.isoformat() if self.log_date else None,
            'time': self.log_time,
            'meal_type': self.meal_type,
            'food': {
                'name': self.food_name,
                'description': self.food_description,
                'serving_size': self.serving_size,
                'quantity': self.quantity
            },
            'nutrition': {
                'calories': self.calories,
                'protein': self.protein,
                'carbs': self.carbs,
                'fats': self.fats
            } if self.calories else None,
            'photo_url': self.photo_url,
            'log_method': self.log_method,
            'notes': self.notes,
            'coach': {
                'feedback': self.coach_feedback,
                'reviewed': self.coach_reviewed,
                'reviewed_at': self.reviewed_at.isoformat() if self.reviewed_at else None
            },
            'is_compliant': self.is_compliant,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class DailyNutritionSummary(db.Model):
    """Daily nutrition summary for tracking"""
    __tablename__ = 'daily_nutrition_summaries'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Date
    summary_date = db.Column(db.Date, nullable=False)
    
    # Targets (from meal plan)
    target_calories = db.Column(db.Integer)
    target_protein = db.Column(db.Integer)
    target_carbs = db.Column(db.Integer)
    target_fats = db.Column(db.Integer)
    
    # Actual
    actual_calories = db.Column(db.Integer, default=0)
    actual_protein = db.Column(db.Integer, default=0)
    actual_carbs = db.Column(db.Integer, default=0)
    actual_fats = db.Column(db.Integer, default=0)
    
    # Variance
    calories_variance = db.Column(db.Integer)  # Over/under
    protein_variance = db.Column(db.Integer)
    carbs_variance = db.Column(db.Integer)
    fats_variance = db.Column(db.Integer)
    
    # Compliance
    is_compliant = db.Column(db.Boolean, default=False)
    compliance_score = db.Column(db.Float)  # 0-100
    
    # Meal Counts
    meals_logged = db.Column(db.Integer, default=0)
    meals_planned = db.Column(db.Integer)
    
    # Water Intake
    water_intake_oz = db.Column(db.Integer)
    water_target_oz = db.Column(db.Integer)
    
    # Notes
    notes = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='nutrition_summaries')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('user_id', 'summary_date', name='uq_user_date'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'date': self.summary_date.isoformat() if self.summary_date else None,
            'targets': {
                'calories': self.target_calories,
                'protein': self.target_protein,
                'carbs': self.target_carbs,
                'fats': self.target_fats
            },
            'actual': {
                'calories': self.actual_calories,
                'protein': self.actual_protein,
                'carbs': self.actual_carbs,
                'fats': self.actual_fats
            },
            'variance': {
                'calories': self.calories_variance,
                'protein': self.protein_variance,
                'carbs': self.carbs_variance,
                'fats': self.fats_variance
            },
            'compliance': {
                'is_compliant': self.is_compliant,
                'score': self.compliance_score
            },
            'meals': {
                'logged': self.meals_logged,
                'planned': self.meals_planned
            },
            'water': {
                'intake': self.water_intake_oz,
                'target': self.water_target_oz
            },
            'notes': self.notes
        }


class ProgressPhoto(db.Model):
    """Body transformation progress photos"""
    __tablename__ = 'progress_photos'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Photo Date
    photo_date = db.Column(db.Date, nullable=False)
    
    # Photos
    front_photo_url = db.Column(db.String(500))
    side_photo_url = db.Column(db.String(500))
    back_photo_url = db.Column(db.String(500))
    
    # Measurements
    weight_lbs = db.Column(db.Float)
    body_fat_percentage = db.Column(db.Float)
    
    # Body Measurements (inches)
    neck = db.Column(db.Float)
    chest = db.Column(db.Float)
    waist = db.Column(db.Float)
    hips = db.Column(db.Float)
    bicep_left = db.Column(db.Float)
    bicep_right = db.Column(db.Float)
    thigh_left = db.Column(db.Float)
    thigh_right = db.Column(db.Float)
    calf_left = db.Column(db.Float)
    calf_right = db.Column(db.Float)
    
    # Custom Measurements
    custom_measurements = db.Column(db.JSON, default={})
    # {"forearm": 12.5, "glutes": 38}
    
    # Notes
    client_notes = db.Column(db.Text)
    coach_notes = db.Column(db.Text)
    
    # Milestone
    is_milestone = db.Column(db.Boolean, default=False)  # Before/after, goal achieved
    milestone_type = db.Column(db.String(50))  # before, after, midpoint, goal_achieved
    
    # Visibility
    is_public = db.Column(db.Boolean, default=False)  # Share in community
    
    # Coach Review
    coach_reviewed = db.Column(db.Boolean, default=False)
    reviewed_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', foreign_keys=[user_id], backref='progress_photos')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='client_progress_photos')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'coach_id': self.coach_id,
            'photo_date': self.photo_date.isoformat() if self.photo_date else None,
            'photos': {
                'front': self.front_photo_url,
                'side': self.side_photo_url,
                'back': self.back_photo_url
            },
            'stats': {
                'weight': self.weight_lbs,
                'body_fat': self.body_fat_percentage
            },
            'measurements': {
                'neck': self.neck,
                'chest': self.chest,
                'waist': self.waist,
                'hips': self.hips,
                'bicep_left': self.bicep_left,
                'bicep_right': self.bicep_right,
                'thigh_left': self.thigh_left,
                'thigh_right': self.thigh_right,
                'calf_left': self.calf_left,
                'calf_right': self.calf_right,
                'custom': self.custom_measurements
            },
            'notes': {
                'client': self.client_notes,
                'coach': self.coach_notes
            },
            'milestone': {
                'is_milestone': self.is_milestone,
                'type': self.milestone_type
            },
            'is_public': self.is_public,
            'coach_reviewed': self.coach_reviewed,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class RestaurantRecommendation(db.Model):
    """Coach-created healthy restaurant options"""
    __tablename__ = 'restaurant_recommendations'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Restaurant Info
    restaurant_name = db.Column(db.String(255), nullable=False)
    chain = db.Column(db.String(255))  # "Chipotle", "Subway", etc.
    cuisine_type = db.Column(db.String(100))
    
    # Location
    address = db.Column(db.String(500))
    city = db.Column(db.String(100))
    state = db.Column(db.String(100))
    zip_code = db.Column(db.String(20))
    
    # Recommended Orders
    recommendations = db.Column(db.JSON, default=[], nullable=False)
    # [
    #   {
    #     "order_name": "Protein Bowl",
    #     "items": ["Brown rice", "Double chicken", "Veggies", "Salsa"],
    #     "calories": 650,
    #     "protein": 60,
    #     "carbs": 65,
    #     "fats": 18,
    #     "notes": "Skip the sour cream and cheese",
    #     "price_range": "$10-12"
    #   }
    # ]
    
    # What to Avoid
    items_to_avoid = db.Column(db.JSON, default=[])
    # ["Fried items", "Creamy dressings", "Soda"]
    
    # Tips
    ordering_tips = db.Column(db.Text)
    
    # Diet Tags
    diet_friendly = db.Column(db.JSON, default=[])
    # ["keto", "paleo", "vegan", "gluten_free"]
    
    # Price Range
    price_range = db.Column(db.String(50))  # "$", "$$", "$$$"
    
    # Rating
    coach_rating = db.Column(db.Integer)  # 1-5 stars
    
    # Visibility
    is_public = db.Column(db.Boolean, default=False)
    
    # Stats
    times_recommended = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='restaurant_recommendations')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'restaurant': {
                'name': self.restaurant_name,
                'chain': self.chain,
                'cuisine': self.cuisine_type
            },
            'location': {
                'address': self.address,
                'city': self.city,
                'state': self.state,
                'zip': self.zip_code
            },
            'recommendations': self.recommendations,
            'avoid': self.items_to_avoid,
            'tips': self.ordering_tips,
            'diet_friendly': self.diet_friendly,
            'price_range': self.price_range,
            'rating': self.coach_rating,
            'is_public': self.is_public,
            'times_recommended': self.times_recommended
        }


class MealPrepPlan(db.Model):
    """Coach-created batch cooking plans"""
    __tablename__ = 'meal_prep_plans'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Plan Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Serves
    total_meals = db.Column(db.Integer, nullable=False)  # e.g., 10 meals
    days_covered = db.Column(db.Integer)  # e.g., 5 days (2 meals/day)
    
    # Time
    total_prep_time_minutes = db.Column(db.Integer)
    total_cook_time_minutes = db.Column(db.Integer)
    
    # Recipes Included
    recipe_ids = db.Column(db.JSON, default=[], nullable=False)
    # [recipe_id_1, recipe_id_2, recipe_id_3]
    
    # Instructions
    prep_steps = db.Column(db.JSON, default=[], nullable=False)
    # [
    #   {"step": 1, "instruction": "Preheat oven to 400F", "time": "5 min"},
    #   {"step": 2, "instruction": "Chop all vegetables", "time": "20 min"}
    # ]
    
    # Equipment
    equipment_needed = db.Column(db.JSON, default=[])
    # ["Multiple baking sheets", "Food containers", "Slow cooker"]
    
    # Containers
    containers_needed = db.Column(db.JSON, default={})
    # {"meal_containers": 10, "snack_containers": 5}
    
    # Shopping List
    consolidated_ingredients = db.Column(db.JSON, default=[])
    # Auto-generated from all recipes
    
    # Storage
    storage_instructions = db.Column(db.Text)
    refrigerate_items = db.Column(db.JSON, default=[])
    freeze_items = db.Column(db.JSON, default=[])
    
    # Reheating
    reheating_instructions = db.Column(db.JSON, default={})
    
    # Diet Tags
    diet_tags = db.Column(db.JSON, default=[])
    
    # Difficulty
    difficulty = db.Column(db.String(50), default='medium')
    
    # Status
    is_template = db.Column(db.Boolean, default=True)
    is_public = db.Column(db.Boolean, default=False)
    
    # Stats
    times_used = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='meal_prep_plans')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'meals': {
                'total': self.total_meals,
                'days_covered': self.days_covered
            },
            'time': {
                'prep': self.total_prep_time_minutes,
                'cook': self.total_cook_time_minutes,
                'total': (self.total_prep_time_minutes or 0) + (self.total_cook_time_minutes or 0)
            },
            'recipes': self.recipe_ids,
            'prep_steps': self.prep_steps,
            'equipment': self.equipment_needed,
            'containers': self.containers_needed,
            'shopping_list': self.consolidated_ingredients,
            'storage': {
                'instructions': self.storage_instructions,
                'refrigerate': self.refrigerate_items,
                'freeze': self.freeze_items
            },
            'reheating': self.reheating_instructions,
            'diet_tags': self.diet_tags,
            'difficulty': self.difficulty,
            'is_template': self.is_template,
            'is_public': self.is_public,
            'times_used': self.times_used
        }
