"""
Meal Plan & Recipe Models - v6.20.0
Coach-created meal plans and recipe database for client nutrition
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class MealPlan(db.Model):
    """Coach-created meal plans for clients"""
    __tablename__ = 'meal_plans'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'))  # null = template
    
    # Plan Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Goal
    goal = db.Column(db.String(50))
    # weight_loss, muscle_gain, maintenance, performance, cutting, bulking
    
    # Duration
    duration_days = db.Column(db.Integer, default=7)  # Usually 7 for weekly plans
    
    # Macros (daily targets)
    calories_target = db.Column(db.Integer, nullable=False)
    protein_grams = db.Column(db.Integer, nullable=False)
    carbs_grams = db.Column(db.Integer, nullable=False)
    fats_grams = db.Column(db.Integer, nullable=False)
    fiber_grams = db.Column(db.Integer)
    
    # Diet Type
    diet_type = db.Column(db.String(50))
    # standard, keto, paleo, vegan, vegetarian, mediterranean, high_protein
    
    # Restrictions
    food_restrictions = db.Column(db.JSON, default=[])
    # ["dairy_free", "gluten_free", "nut_free", "shellfish_free"]
    
    allergens = db.Column(db.JSON, default=[])
    # ["peanuts", "tree_nuts", "dairy", "eggs", "soy", "wheat", "fish", "shellfish"]
    
    # Preferences
    preferred_foods = db.Column(db.JSON, default=[])
    disliked_foods = db.Column(db.JSON, default=[])
    
    # Meals per day
    meals_per_day = db.Column(db.Integer, default=3)
    include_snacks = db.Column(db.Boolean, default=True)
    
    # Template
    is_template = db.Column(db.Boolean, default=False)  # Reusable template
    template_category = db.Column(db.String(100))  # For organizing templates
    
    # Status
    status = db.Column(db.String(50), default='draft')
    # draft, active, completed, archived
    
    is_active = db.Column(db.Boolean, default=True)
    
    # Assignment
    assigned_at = db.Column(db.DateTime)
    start_date = db.Column(db.Date)
    end_date = db.Column(db.Date)
    
    # Compliance
    compliance_rate = db.Column(db.Float, default=0)  # Percentage
    
    # Notes
    coach_notes = db.Column(db.Text)
    client_feedback = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='created_meal_plans')
    client = db.relationship('User', foreign_keys=[client_id], backref='assigned_meal_plans')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'name': self.name,
            'description': self.description,
            'goal': self.goal,
            'duration_days': self.duration_days,
            'macros': {
                'calories': self.calories_target,
                'protein': self.protein_grams,
                'carbs': self.carbs_grams,
                'fats': self.fats_grams,
                'fiber': self.fiber_grams
            },
            'diet_type': self.diet_type,
            'restrictions': {
                'food_restrictions': self.food_restrictions,
                'allergens': self.allergens
            },
            'preferences': {
                'preferred': self.preferred_foods,
                'disliked': self.disliked_foods
            },
            'meals': {
                'per_day': self.meals_per_day,
                'include_snacks': self.include_snacks
            },
            'template': {
                'is_template': self.is_template,
                'category': self.template_category
            },
            'status': self.status,
            'is_active': self.is_active,
            'assignment': {
                'assigned_at': self.assigned_at.isoformat() if self.assigned_at else None,
                'start_date': self.start_date.isoformat() if self.start_date else None,
                'end_date': self.end_date.isoformat() if self.end_date else None
            },
            'compliance_rate': self.compliance_rate,
            'notes': {
                'coach': self.coach_notes,
                'client': self.client_feedback
            }
        }


class Recipe(db.Model):
    """Recipe database for meal plans"""
    __tablename__ = 'recipes'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'))  # null = platform recipe
    
    # Recipe Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Category
    meal_type = db.Column(db.String(50))
    # breakfast, lunch, dinner, snack, pre_workout, post_workout, dessert
    
    cuisine_type = db.Column(db.String(100))
    # american, italian, mexican, asian, mediterranean, etc.
    
    # Nutrition (per serving)
    serving_size = db.Column(db.String(100))
    servings = db.Column(db.Integer, default=1)
    
    calories = db.Column(db.Integer, nullable=False)
    protein = db.Column(db.Integer, nullable=False)
    carbs = db.Column(db.Integer, nullable=False)
    fats = db.Column(db.Integer, nullable=False)
    fiber = db.Column(db.Integer)
    sugar = db.Column(db.Integer)
    sodium = db.Column(db.Integer)
    
    # Micronutrients (optional)
    vitamin_c = db.Column(db.Integer)
    iron = db.Column(db.Integer)
    calcium = db.Column(db.Integer)
    
    # Ingredients
    ingredients = db.Column(db.JSON, default=[], nullable=False)
    # [{"item": "Chicken breast", "amount": "6 oz", "calories": 180}]
    
    # Instructions
    instructions = db.Column(db.JSON, default=[], nullable=False)
    # [{"step": 1, "instruction": "Preheat oven to 375F"}]
    
    # Timing
    prep_time_minutes = db.Column(db.Integer)
    cook_time_minutes = db.Column(db.Integer)
    total_time_minutes = db.Column(db.Integer)
    
    # Difficulty
    difficulty = db.Column(db.String(50), default='easy')
    # easy, medium, hard
    
    # Diet Tags
    diet_tags = db.Column(db.JSON, default=[])
    # ["keto", "paleo", "vegan", "gluten_free", "dairy_free", "high_protein"]
    
    # Allergens
    contains_allergens = db.Column(db.JSON, default=[])
    
    # Media
    image_url = db.Column(db.String(500))
    video_url = db.Column(db.String(500))
    
    # Equipment
    equipment_needed = db.Column(db.JSON, default=[])
    # ["Oven", "Blender", "Grill"]
    
    # Meal Prep
    is_meal_prep_friendly = db.Column(db.Boolean, default=False)
    storage_instructions = db.Column(db.Text)
    shelf_life_days = db.Column(db.Integer)
    
    # Substitutions
    substitutions = db.Column(db.JSON, default={})
    # {"chicken": ["turkey", "tofu"], "rice": ["quinoa", "cauliflower rice"]}
    
    # Source
    source_url = db.Column(db.String(500))
    source_attribution = db.Column(db.String(255))
    
    # Status
    is_public = db.Column(db.Boolean, default=False)  # Available to all coaches
    is_verified = db.Column(db.Boolean, default=False)  # Nutritionist verified
    
    # Stats
    times_used = db.Column(db.Integer, default=0)
    average_rating = db.Column(db.Float)
    total_ratings = db.Column(db.Integer, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='created_recipes')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'category': {
                'meal_type': self.meal_type,
                'cuisine': self.cuisine_type
            },
            'serving': {
                'size': self.serving_size,
                'servings': self.servings
            },
            'nutrition': {
                'calories': self.calories,
                'protein': self.protein,
                'carbs': self.carbs,
                'fats': self.fats,
                'fiber': self.fiber,
                'sugar': self.sugar,
                'sodium': self.sodium
            },
            'ingredients': self.ingredients,
            'instructions': self.instructions,
            'timing': {
                'prep': self.prep_time_minutes,
                'cook': self.cook_time_minutes,
                'total': self.total_time_minutes
            },
            'difficulty': self.difficulty,
            'diet_tags': self.diet_tags,
            'allergens': self.contains_allergens,
            'media': {
                'image': self.image_url,
                'video': self.video_url
            },
            'equipment': self.equipment_needed,
            'meal_prep': {
                'friendly': self.is_meal_prep_friendly,
                'storage': self.storage_instructions,
                'shelf_life': self.shelf_life_days
            },
            'substitutions': self.substitutions,
            'is_public': self.is_public,
            'is_verified': self.is_verified,
            'stats': {
                'times_used': self.times_used,
                'rating': self.average_rating,
                'total_ratings': self.total_ratings
            }
        }


class MealPlanDay(db.Model):
    """Daily meals in a meal plan"""
    __tablename__ = 'meal_plan_days'
    
    id = db.Column(db.Integer, primary_key=True)
    meal_plan_id = db.Column(db.Integer, db.ForeignKey('meal_plans.id'), nullable=False)
    
    # Day
    day_number = db.Column(db.Integer, nullable=False)  # 1-7 for weekly plans
    day_name = db.Column(db.String(50))  # Monday, Tuesday, etc.
    
    # Daily Totals
    total_calories = db.Column(db.Integer)
    total_protein = db.Column(db.Integer)
    total_carbs = db.Column(db.Integer)
    total_fats = db.Column(db.Integer)
    
    # Notes
    day_notes = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    meal_plan = db.relationship('MealPlan', backref='days')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('meal_plan_id', 'day_number', name='uq_plan_day'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'meal_plan_id': self.meal_plan_id,
            'day_number': self.day_number,
            'day_name': self.day_name,
            'totals': {
                'calories': self.total_calories,
                'protein': self.total_protein,
                'carbs': self.total_carbs,
                'fats': self.total_fats
            },
            'notes': self.day_notes
        }


class Meal(db.Model):
    """Individual meals within a day"""
    __tablename__ = 'meals'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    meal_plan_day_id = db.Column(db.Integer, db.ForeignKey('meal_plan_days.id'), nullable=False)
    recipe_id = db.Column(db.Integer, db.ForeignKey('recipes.id'))
    
    # Meal Info
    meal_type = db.Column(db.String(50), nullable=False)
    # breakfast, morning_snack, lunch, afternoon_snack, dinner, evening_snack, pre_workout, post_workout
    
    meal_time = db.Column(db.String(50))  # "7:00 AM", "12:00 PM"
    
    # Custom meal (if not using recipe)
    custom_meal_name = db.Column(db.String(255))
    custom_meal_description = db.Column(db.Text)
    
    # Nutrition
    calories = db.Column(db.Integer)
    protein = db.Column(db.Integer)
    carbs = db.Column(db.Integer)
    fats = db.Column(db.Integer)
    
    # Serving adjustment
    servings = db.Column(db.Float, default=1.0)  # Multiply recipe nutrition
    
    # Order
    order_index = db.Column(db.Integer, default=0)
    
    # Notes
    notes = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    meal_plan_day = db.relationship('MealPlanDay', backref='meals')
    recipe = db.relationship('Recipe', backref='meal_uses')
    
    def to_dict(self):
        return {
            'id': self.id,
            'meal_plan_day_id': self.meal_plan_day_id,
            'recipe_id': self.recipe_id,
            'meal_type': self.meal_type,
            'meal_time': self.meal_time,
            'custom': {
                'name': self.custom_meal_name,
                'description': self.custom_meal_description
            } if self.custom_meal_name else None,
            'nutrition': {
                'calories': self.calories,
                'protein': self.protein,
                'carbs': self.carbs,
                'fats': self.fats
            },
            'servings': self.servings,
            'order_index': self.order_index,
            'notes': self.notes
        }


class GroceryList(db.Model):
    """Auto-generated grocery lists from meal plans"""
    __tablename__ = 'grocery_lists'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    meal_plan_id = db.Column(db.Integer, db.ForeignKey('meal_plans.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # List Info
    name = db.Column(db.String(255))
    
    # Date Range
    start_date = db.Column(db.Date, nullable=False)
    end_date = db.Column(db.Date, nullable=False)
    
    # Items
    items = db.Column(db.JSON, default=[], nullable=False)
    # [
    #   {
    #     "category": "Protein", 
    #     "item": "Chicken breast", 
    #     "quantity": "2 lbs", 
    #     "estimated_cost": 12.00,
    #     "checked": false
    #   }
    # ]
    
    # Organization
    organized_by_store_section = db.Column(db.Boolean, default=True)
    
    # Cost
    estimated_total_cost = db.Column(db.Float)
    currency = db.Column(db.String(3), default='USD')
    
    # Status
    is_completed = db.Column(db.Boolean, default=False)
    completed_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    meal_plan = db.relationship('MealPlan', backref='grocery_lists')
    user = db.relationship('User', backref='grocery_lists')
    
    def to_dict(self):
        return {
            'id': self.id,
            'meal_plan_id': self.meal_plan_id,
            'user_id': self.user_id,
            'name': self.name,
            'date_range': {
                'start': self.start_date.isoformat() if self.start_date else None,
                'end': self.end_date.isoformat() if self.end_date else None
            },
            'items': self.items,
            'organized_by_section': self.organized_by_store_section,
            'cost': {
                'estimated': self.estimated_total_cost,
                'currency': self.currency
            },
            'is_completed': self.is_completed,
            'completed_at': self.completed_at.isoformat() if self.completed_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
