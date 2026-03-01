"""
Group Classes, Resources & Waitlist Models - v6.22.0
Recurring group sessions, resource booking, and waitlist management
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class GroupClass(db.Model):
    """Recurring group classes and workshops"""
    __tablename__ = 'group_classes'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Class Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Category
    category = db.Column(db.String(100))
    # yoga, pilates, bootcamp, mastermind, workshop, clinic, lesson
    
    # Schedule
    is_recurring = db.Column(db.Boolean, default=True)
    recurrence_pattern = db.Column(db.String(50))
    # weekly, biweekly, monthly
    
    # Days of week (for recurring classes)
    monday = db.Column(db.Boolean, default=False)
    tuesday = db.Column(db.Boolean, default=False)
    wednesday = db.Column(db.Boolean, default=False)
    thursday = db.Column(db.Boolean, default=False)
    friday = db.Column(db.Boolean, default=False)
    saturday = db.Column(db.Boolean, default=False)
    sunday = db.Column(db.Boolean, default=False)
    
    # Time
    start_time = db.Column(db.String(10), nullable=False)  # "18:00"
    duration_minutes = db.Column(db.Integer, nullable=False)
    timezone = db.Column(db.String(100), default='UTC')
    
    # Date Range
    start_date = db.Column(db.Date, nullable=False)
    end_date = db.Column(db.Date)  # null = ongoing
    
    # Capacity
    max_participants = db.Column(db.Integer, nullable=False)
    min_participants = db.Column(db.Integer)  # Minimum to run class
    
    # Waitlist
    enable_waitlist = db.Column(db.Boolean, default=True)
    waitlist_limit = db.Column(db.Integer)  # null = unlimited
    
    # Pricing
    price_per_class = db.Column(db.Float, nullable=False)
    drop_in_price = db.Column(db.Float)  # Higher price for non-members
    package_options = db.Column(db.JSON, default=[])
    # [{"sessions": 10, "price": 150, "name": "10-Pack"}]
    
    currency = db.Column(db.String(3), default='USD')
    is_free = db.Column(db.Boolean, default=False)
    
    # Registration
    registration_opens_before_minutes = db.Column(db.Integer, default=10080)  # 7 days
    registration_closes_before_minutes = db.Column(db.Integer, default=60)  # 1 hour
    
    allow_late_registration = db.Column(db.Boolean, default=False)
    
    # Cancellation Policy
    cancellation_allowed_hours = db.Column(db.Integer, default=24)
    cancellation_fee_percentage = db.Column(db.Integer, default=0)
    
    # Location
    location_type = db.Column(db.String(50), default='in_person')
    # in_person, virtual, hybrid
    
    meeting_link = db.Column(db.String(500))
    physical_location = db.Column(db.String(500))
    
    # Resource
    resource_id = db.Column(db.Integer, db.ForeignKey('resources.id'))
    
    # Level
    level = db.Column(db.String(50))
    # beginner, intermediate, advanced, all_levels
    
    # Requirements
    prerequisites = db.Column(db.JSON, default=[])
    equipment_needed = db.Column(db.JSON, default=[])
    
    # Media
    thumbnail_url = db.Column(db.String(500))
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Stats
    total_sessions_held = db.Column(db.Integer, default=0)
    total_participants_served = db.Column(db.Integer, default=0)
    average_attendance = db.Column(db.Float)
    total_revenue = db.Column(db.Float, default=0)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='group_classes')
    resource = db.relationship('Resource', backref='group_classes')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'category': self.category,
            'schedule': {
                'is_recurring': self.is_recurring,
                'pattern': self.recurrence_pattern,
                'days': {
                    'monday': self.monday,
                    'tuesday': self.tuesday,
                    'wednesday': self.wednesday,
                    'thursday': self.thursday,
                    'friday': self.friday,
                    'saturday': self.saturday,
                    'sunday': self.sunday
                },
                'time': self.start_time,
                'duration': self.duration_minutes,
                'timezone': self.timezone
            },
            'date_range': {
                'start': self.start_date.isoformat() if self.start_date else None,
                'end': self.end_date.isoformat() if self.end_date else None
            },
            'capacity': {
                'max': self.max_participants,
                'min': self.min_participants
            },
            'waitlist': {
                'enabled': self.enable_waitlist,
                'limit': self.waitlist_limit
            },
            'pricing': {
                'per_class': self.price_per_class,
                'drop_in': self.drop_in_price,
                'packages': self.package_options,
                'currency': self.currency,
                'is_free': self.is_free
            },
            'registration': {
                'opens_before_minutes': self.registration_opens_before_minutes,
                'closes_before_minutes': self.registration_closes_before_minutes,
                'allow_late': self.allow_late_registration
            },
            'cancellation': {
                'allowed_hours': self.cancellation_allowed_hours,
                'fee_percentage': self.cancellation_fee_percentage
            },
            'location': {
                'type': self.location_type,
                'meeting_link': self.meeting_link,
                'physical': self.physical_location,
                'resource_id': self.resource_id
            },
            'level': self.level,
            'prerequisites': self.prerequisites,
            'equipment': self.equipment_needed,
            'is_active': self.is_active,
            'stats': {
                'sessions_held': self.total_sessions_held,
                'participants_served': self.total_participants_served,
                'avg_attendance': self.average_attendance,
                'revenue': self.total_revenue
            }
        }


class ClassOccurrence(db.Model):
    """Individual instances of recurring group classes"""
    __tablename__ = 'class_occurrences'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    group_class_id = db.Column(db.Integer, db.ForeignKey('group_classes.id'), nullable=False, index=True)
    
    # Schedule
    occurrence_date = db.Column(db.Date, nullable=False, index=True)
    start_datetime = db.Column(db.DateTime, nullable=False)
    end_datetime = db.Column(db.DateTime, nullable=False)
    
    # Capacity
    max_participants = db.Column(db.Integer, nullable=False)
    current_participants = db.Column(db.Integer, default=0)
    is_full = db.Column(db.Boolean, default=False)
    
    # Status
    status = db.Column(db.String(50), default='scheduled')
    # scheduled, in_progress, completed, cancelled
    
    # Cancellation
    is_cancelled = db.Column(db.Boolean, default=False)
    cancelled_at = db.Column(db.DateTime)
    cancellation_reason = db.Column(db.Text)
    
    # Substitute Teacher
    substitute_coach_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Attendance
    attendance_taken = db.Column(db.Boolean, default=False)
    attendance_count = db.Column(db.Integer, default=0)
    no_shows = db.Column(db.Integer, default=0)
    
    # Notes
    coach_notes = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    group_class = db.relationship('GroupClass', backref='occurrences')
    substitute_coach = db.relationship('User', backref='substitute_classes')
    
    def to_dict(self):
        return {
            'id': self.id,
            'group_class_id': self.group_class_id,
            'date': self.occurrence_date.isoformat() if self.occurrence_date else None,
            'schedule': {
                'start': self.start_datetime.isoformat() if self.start_datetime else None,
                'end': self.end_datetime.isoformat() if self.end_datetime else None
            },
            'capacity': {
                'max': self.max_participants,
                'current': self.current_participants,
                'is_full': self.is_full
            },
            'status': self.status,
            'cancellation': {
                'is_cancelled': self.is_cancelled,
                'at': self.cancelled_at.isoformat() if self.cancelled_at else None,
                'reason': self.cancellation_reason
            },
            'substitute_coach_id': self.substitute_coach_id,
            'attendance': {
                'taken': self.attendance_taken,
                'count': self.attendance_count,
                'no_shows': self.no_shows
            },
            'notes': self.coach_notes
        }


class ClassRegistration(db.Model):
    """User registration for group class occurrences"""
    __tablename__ = 'class_registrations'
    
    id = db.Column(db.Integer, primary_key=True)
    class_occurrence_id = db.Column(db.Integer, db.ForeignKey('class_occurrences.id'), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Payment
    payment_id = db.Column(db.Integer, db.ForeignKey('payments.id'))
    amount_paid = db.Column(db.Float)
    currency = db.Column(db.String(3), default='USD')
    
    # Registration Type
    registration_type = db.Column(db.String(50), default='single')
    # single, package, membership, comp
    
    # Status
    status = db.Column(db.String(50), default='confirmed')
    # confirmed, cancelled, attended, no_show, waitlist
    
    # Check-in
    checked_in = db.Column(db.Boolean, default=False)
    checked_in_at = db.Column(db.DateTime)
    
    # Cancellation
    cancelled_at = db.Column(db.DateTime)
    cancellation_fee = db.Column(db.Float)
    
    # Waitlist
    was_on_waitlist = db.Column(db.Boolean, default=False)
    waitlist_position = db.Column(db.Integer)
    confirmed_from_waitlist_at = db.Column(db.DateTime)
    
    # Timestamps
    registered_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    occurrence = db.relationship('ClassOccurrence', backref='registrations')
    user = db.relationship('User', backref='class_registrations')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('class_occurrence_id', 'user_id', name='uq_occurrence_user'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'class_occurrence_id': self.class_occurrence_id,
            'user_id': self.user_id,
            'payment': {
                'amount': self.amount_paid,
                'currency': self.currency
            },
            'registration_type': self.registration_type,
            'status': self.status,
            'check_in': {
                'checked_in': self.checked_in,
                'at': self.checked_in_at.isoformat() if self.checked_in_at else None
            },
            'cancellation': {
                'at': self.cancelled_at.isoformat() if self.cancelled_at else None,
                'fee': self.cancellation_fee
            },
            'waitlist': {
                'was_on': self.was_on_waitlist,
                'position': self.waitlist_position,
                'confirmed_at': self.confirmed_from_waitlist_at.isoformat() if self.confirmed_from_waitlist_at else None
            },
            'registered_at': self.registered_at.isoformat() if self.registered_at else None
        }


class Resource(db.Model):
    """Bookable resources (studios, courts, rooms, equipment)"""
    __tablename__ = 'resources'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Resource Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Type
    resource_type = db.Column(db.String(50), nullable=False)
    # studio, court, room, equipment, facility
    
    # Specific Type
    specific_type = db.Column(db.String(100))
    # tennis_court, yoga_studio, conference_room, piano, gym_space, etc.
    
    # Location
    location = db.Column(db.String(500))
    building = db.Column(db.String(255))
    room_number = db.Column(db.String(50))
    
    # Capacity
    capacity = db.Column(db.Integer)  # Max people/usage
    
    # Features
    features = db.Column(db.JSON, default=[])
    # ["WiFi", "Projector", "Whiteboard", "Sound System", "Mirrors", "Air Conditioning"]
    
    # Availability
    is_active = db.Column(db.Boolean, default=True)
    requires_approval = db.Column(db.Boolean, default=False)
    
    # Booking Rules
    min_booking_duration = db.Column(db.Integer, default=30)  # Minutes
    max_booking_duration = db.Column(db.Integer, default=180)  # Minutes
    booking_increment = db.Column(db.Integer, default=30)  # Minutes (15, 30, 60)
    
    advance_booking_days = db.Column(db.Integer, default=30)  # How far in advance
    min_notice_hours = db.Column(db.Integer, default=2)  # Minimum notice
    
    # Pricing
    hourly_rate = db.Column(db.Float)
    currency = db.Column(db.String(3), default='USD')
    is_free = db.Column(db.Boolean, default=False)
    
    # Setup/Cleanup
    setup_time_minutes = db.Column(db.Integer, default=0)
    cleanup_time_minutes = db.Column(db.Integer, default=0)
    
    # Media
    image_url = db.Column(db.String(500))
    
    # Stats
    total_bookings = db.Column(db.Integer, default=0)
    utilization_rate = db.Column(db.Float)  # Percentage
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='resources')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'type': {
                'general': self.resource_type,
                'specific': self.specific_type
            },
            'location': {
                'address': self.location,
                'building': self.building,
                'room': self.room_number
            },
            'capacity': self.capacity,
            'features': self.features,
            'is_active': self.is_active,
            'requires_approval': self.requires_approval,
            'booking_rules': {
                'min_duration': self.min_booking_duration,
                'max_duration': self.max_booking_duration,
                'increment': self.booking_increment,
                'advance_days': self.advance_booking_days,
                'min_notice_hours': self.min_notice_hours
            },
            'pricing': {
                'hourly_rate': self.hourly_rate,
                'currency': self.currency,
                'is_free': self.is_free
            },
            'buffer_times': {
                'setup': self.setup_time_minutes,
                'cleanup': self.cleanup_time_minutes
            },
            'stats': {
                'total_bookings': self.total_bookings,
                'utilization': self.utilization_rate
            }
        }


class ResourceBooking(db.Model):
    """Resource reservations"""
    __tablename__ = 'resource_bookings'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    resource_id = db.Column(db.Integer, db.ForeignKey('resources.id'), nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Linked To
    appointment_id = db.Column(db.Integer, db.ForeignKey('appointments.id'))
    class_occurrence_id = db.Column(db.Integer, db.ForeignKey('class_occurrences.id'))
    
    # Schedule
    start_datetime = db.Column(db.DateTime, nullable=False, index=True)
    end_datetime = db.Column(db.DateTime, nullable=False)
    duration_minutes = db.Column(db.Integer, nullable=False)
    
    # Purpose
    purpose = db.Column(db.String(255))
    notes = db.Column(db.Text)
    
    # Status
    status = db.Column(db.String(50), default='confirmed')
    # pending, confirmed, in_use, completed, cancelled
    
    # Payment
    cost = db.Column(db.Float)
    currency = db.Column(db.String(3), default='USD')
    payment_status = db.Column(db.String(50), default='unpaid')
    
    # Check-in
    checked_in = db.Column(db.Boolean, default=False)
    checked_in_at = db.Column(db.DateTime)
    checked_out_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    resource = db.relationship('Resource', backref='bookings')
    user = db.relationship('User', backref='resource_bookings')
    appointment = db.relationship('Appointment', backref='resource_booking')
    class_occurrence = db.relationship('ClassOccurrence', backref='resource_booking')
    
    def to_dict(self):
        return {
            'id': self.id,
            'resource_id': self.resource_id,
            'user_id': self.user_id,
            'linked': {
                'appointment_id': self.appointment_id,
                'class_occurrence_id': self.class_occurrence_id
            },
            'schedule': {
                'start': self.start_datetime.isoformat() if self.start_datetime else None,
                'end': self.end_datetime.isoformat() if self.end_datetime else None,
                'duration': self.duration_minutes
            },
            'purpose': self.purpose,
            'notes': self.notes,
            'status': self.status,
            'payment': {
                'cost': self.cost,
                'currency': self.currency,
                'status': self.payment_status
            },
            'check_in': {
                'checked_in': self.checked_in,
                'in_at': self.checked_in_at.isoformat() if self.checked_in_at else None,
                'out_at': self.checked_out_at.isoformat() if self.checked_out_at else None
            }
        }


class Waitlist(db.Model):
    """Waitlist for fully booked sessions"""
    __tablename__ = 'waitlists'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Waitlist For
    appointment_slot_datetime = db.Column(db.DateTime)  # For specific time slot
    class_occurrence_id = db.Column(db.Integer, db.ForeignKey('class_occurrences.id'))  # For group class
    
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Position
    position = db.Column(db.Integer, nullable=False)
    
    # Status
    status = db.Column(db.String(50), default='waiting')
    # waiting, notified, confirmed, expired, cancelled
    
    # Notification
    notified_at = db.Column(db.DateTime)
    notification_expires_at = db.Column(db.DateTime)
    
    # Confirmed
    confirmed_at = db.Column(db.DateTime)
    confirmed_appointment_id = db.Column(db.Integer, db.ForeignKey('appointments.id'))
    
    # Auto-Book
    auto_book_if_available = db.Column(db.Boolean, default=False)
    
    # Preferences
    preferred_times = db.Column(db.JSON, default=[])
    # [{"day": "Monday", "time": "14:00"}, {"day": "Wednesday", "time": "10:00"}]
    
    # Timestamps
    added_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    expires_at = db.Column(db.DateTime)
    
    # Relationships
    user = db.relationship('User', foreign_keys=[user_id], backref='waitlist_entries')
    class_occurrence = db.relationship('ClassOccurrence', backref='waitlist')
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coach_waitlists')
    confirmed_appointment = db.relationship('Appointment', backref='from_waitlist')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'for': {
                'appointment_slot': self.appointment_slot_datetime.isoformat() if self.appointment_slot_datetime else None,
                'class_occurrence_id': self.class_occurrence_id,
                'coach_id': self.coach_id
            },
            'position': self.position,
            'status': self.status,
            'notification': {
                'notified_at': self.notified_at.isoformat() if self.notified_at else None,
                'expires_at': self.notification_expires_at.isoformat() if self.notification_expires_at else None
            },
            'confirmed': {
                'at': self.confirmed_at.isoformat() if self.confirmed_at else None,
                'appointment_id': self.confirmed_appointment_id
            },
            'auto_book': self.auto_book_if_available,
            'preferred_times': self.preferred_times,
            'added_at': self.added_at.isoformat() if self.added_at else None,
            'expires_at': self.expires_at.isoformat() if self.expires_at else None
        }
