"""
Scheduling & Availability Models - v6.22.0
Smart scheduling, availability management, and appointment booking
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class CoachAvailability(db.Model):
    """Coach weekly availability schedule"""
    __tablename__ = 'coach_availability'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, unique=True)
    
    # Timezone
    timezone = db.Column(db.String(100), default='UTC')
    
    # Weekly Schedule
    monday_available = db.Column(db.Boolean, default=True)
    monday_slots = db.Column(db.JSON, default=[])
    # [{"start": "09:00", "end": "12:00"}, {"start": "14:00", "end": "18:00"}]
    
    tuesday_available = db.Column(db.Boolean, default=True)
    tuesday_slots = db.Column(db.JSON, default=[])
    
    wednesday_available = db.Column(db.Boolean, default=True)
    wednesday_slots = db.Column(db.JSON, default=[])
    
    thursday_available = db.Column(db.Boolean, default=True)
    thursday_slots = db.Column(db.JSON, default=[])
    
    friday_available = db.Column(db.Boolean, default=True)
    friday_slots = db.Column(db.JSON, default=[])
    
    saturday_available = db.Column(db.Boolean, default=False)
    saturday_slots = db.Column(db.JSON, default=[])
    
    sunday_available = db.Column(db.Boolean, default=False)
    sunday_slots = db.Column(db.JSON, default=[])
    
    # Buffer Times (minutes)
    buffer_before = db.Column(db.Integer, default=0)  # Prep time
    buffer_after = db.Column(db.Integer, default=15)  # Notes, transition
    travel_buffer = db.Column(db.Integer, default=30)  # Between locations
    
    # Session Defaults
    default_session_duration = db.Column(db.Integer, default=60)  # Minutes
    min_booking_notice = db.Column(db.Integer, default=24)  # Hours in advance
    max_booking_advance = db.Column(db.Integer, default=90)  # Days in advance
    
    # Booking Windows
    allow_same_day = db.Column(db.Boolean, default=False)
    allow_back_to_back = db.Column(db.Boolean, default=True)
    max_sessions_per_day = db.Column(db.Integer)  # null = unlimited
    
    # Smart Scheduling Preferences
    prefer_morning = db.Column(db.Boolean, default=False)
    prefer_afternoon = db.Column(db.Boolean, default=False)
    prefer_evening = db.Column(db.Boolean, default=False)
    group_similar_sessions = db.Column(db.Boolean, default=True)
    
    # Automated Features
    auto_confirm = db.Column(db.Boolean, default=True)
    require_approval = db.Column(db.Boolean, default=False)
    send_confirmations = db.Column(db.Boolean, default=True)
    send_reminders = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='availability')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'timezone': self.timezone,
            'weekly_schedule': {
                'monday': {'available': self.monday_available, 'slots': self.monday_slots},
                'tuesday': {'available': self.tuesday_available, 'slots': self.tuesday_slots},
                'wednesday': {'available': self.wednesday_available, 'slots': self.wednesday_slots},
                'thursday': {'available': self.thursday_available, 'slots': self.thursday_slots},
                'friday': {'available': self.friday_available, 'slots': self.friday_slots},
                'saturday': {'available': self.saturday_available, 'slots': self.saturday_slots},
                'sunday': {'available': self.sunday_available, 'slots': self.sunday_slots}
            },
            'buffer_times': {
                'before': self.buffer_before,
                'after': self.buffer_after,
                'travel': self.travel_buffer
            },
            'defaults': {
                'session_duration': self.default_session_duration,
                'min_notice_hours': self.min_booking_notice,
                'max_advance_days': self.max_booking_advance
            },
            'rules': {
                'same_day': self.allow_same_day,
                'back_to_back': self.allow_back_to_back,
                'max_per_day': self.max_sessions_per_day
            },
            'preferences': {
                'morning': self.prefer_morning,
                'afternoon': self.prefer_afternoon,
                'evening': self.prefer_evening,
                'group_similar': self.group_similar_sessions
            },
            'automation': {
                'auto_confirm': self.auto_confirm,
                'require_approval': self.require_approval,
                'send_confirmations': self.send_confirmations,
                'send_reminders': self.send_reminders
            }
        }


class BlackoutDate(db.Model):
    """Dates when coach is unavailable"""
    __tablename__ = 'blackout_dates'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Date Range
    start_date = db.Column(db.Date, nullable=False)
    end_date = db.Column(db.Date, nullable=False)
    
    # Time (optional - can be all day or specific times)
    is_all_day = db.Column(db.Boolean, default=True)
    start_time = db.Column(db.String(10))  # "09:00"
    end_time = db.Column(db.String(10))  # "17:00"
    
    # Reason
    reason = db.Column(db.String(255))
    # vacation, conference, personal, travel, maintenance, etc.
    
    notes = db.Column(db.Text)
    
    # Recurring
    is_recurring = db.Column(db.Boolean, default=False)
    recurrence_pattern = db.Column(db.String(50))  # weekly, monthly, yearly
    recurrence_end_date = db.Column(db.Date)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='blackout_dates')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'date_range': {
                'start': self.start_date.isoformat() if self.start_date else None,
                'end': self.end_date.isoformat() if self.end_date else None
            },
            'time': {
                'all_day': self.is_all_day,
                'start': self.start_time,
                'end': self.end_time
            },
            'reason': self.reason,
            'notes': self.notes,
            'recurring': {
                'is_recurring': self.is_recurring,
                'pattern': self.recurrence_pattern,
                'end_date': self.recurrence_end_date.isoformat() if self.recurrence_end_date else None
            }
        }


class Appointment(db.Model):
    """Individual coaching appointments"""
    __tablename__ = 'appointments'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Appointment Info
    title = db.Column(db.String(255))
    description = db.Column(db.Text)
    
    # Type
    appointment_type = db.Column(db.String(100))
    # coaching_session, consultation, follow_up, lesson, training_session, etc.
    
    # Schedule
    start_datetime = db.Column(db.DateTime, nullable=False, index=True)
    end_datetime = db.Column(db.DateTime, nullable=False)
    duration_minutes = db.Column(db.Integer, nullable=False)
    
    # Timezone
    coach_timezone = db.Column(db.String(100))
    client_timezone = db.Column(db.String(100))
    
    # Location
    location_type = db.Column(db.String(50), default='video')
    # video, in_person, phone, client_location
    
    meeting_link = db.Column(db.String(500))  # Zoom, Google Meet, etc.
    meeting_password = db.Column(db.String(100))
    
    physical_location = db.Column(db.String(500))  # For in-person
    
    # Resource
    resource_id = db.Column(db.Integer, db.ForeignKey('resources.id'))  # Court, studio, room
    
    # Status
    status = db.Column(db.String(50), default='confirmed')
    # pending, confirmed, completed, cancelled, no_show, rescheduled
    
    # Payment
    payment_required = db.Column(db.Boolean, default=False)
    payment_status = db.Column(db.String(50))  # pending, paid, refunded
    payment_id = db.Column(db.Integer, db.ForeignKey('payments.id'))
    amount = db.Column(db.Float)
    currency = db.Column(db.String(3), default='USD')
    
    # Booking
    booked_by = db.Column(db.String(50), default='client')  # client, coach, admin
    booking_source = db.Column(db.String(50))  # website, mobile_app, admin_panel, api
    
    # Confirmation
    confirmed_by_coach = db.Column(db.Boolean, default=False)
    confirmed_by_client = db.Column(db.Boolean, default=False)
    
    # Cancellation
    cancelled_by = db.Column(db.String(50))  # coach, client, admin
    cancelled_at = db.Column(db.DateTime)
    cancellation_reason = db.Column(db.Text)
    cancellation_fee = db.Column(db.Float)
    
    # Rescheduling
    rescheduled_from_id = db.Column(db.Integer, db.ForeignKey('appointments.id'))
    rescheduled_to_id = db.Column(db.Integer, db.ForeignKey('appointments.id'))
    reschedule_count = db.Column(db.Integer, default=0)
    
    # Notes
    coach_notes = db.Column(db.Text)
    client_notes = db.Column(db.Text)
    internal_notes = db.Column(db.Text)
    
    # Reminders
    reminder_sent_24h = db.Column(db.Boolean, default=False)
    reminder_sent_1h = db.Column(db.Boolean, default=False)
    
    # Check-in
    client_checked_in = db.Column(db.Boolean, default=False)
    checked_in_at = db.Column(db.DateTime)
    
    # Follow-up
    follow_up_scheduled = db.Column(db.Boolean, default=False)
    follow_up_notes = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='coaching_appointments')
    client = db.relationship('User', foreign_keys=[client_id], backref='client_appointments')
    resource = db.relationship('Resource', backref='appointments')
    rescheduled_from = db.relationship('Appointment', foreign_keys=[rescheduled_from_id], remote_side=[id], backref='future_reschedules')
    rescheduled_to = db.relationship('Appointment', foreign_keys=[rescheduled_to_id], remote_side=[id], backref='past_reschedules')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'client_id': self.client_id,
            'title': self.title,
            'description': self.description,
            'type': self.appointment_type,
            'schedule': {
                'start': self.start_datetime.isoformat() if self.start_datetime else None,
                'end': self.end_datetime.isoformat() if self.end_datetime else None,
                'duration': self.duration_minutes,
                'coach_timezone': self.coach_timezone,
                'client_timezone': self.client_timezone
            },
            'location': {
                'type': self.location_type,
                'meeting_link': self.meeting_link,
                'meeting_password': self.meeting_password,
                'physical_location': self.physical_location,
                'resource_id': self.resource_id
            },
            'status': self.status,
            'payment': {
                'required': self.payment_required,
                'status': self.payment_status,
                'amount': self.amount,
                'currency': self.currency
            },
            'booking': {
                'booked_by': self.booked_by,
                'source': self.booking_source
            },
            'confirmation': {
                'coach': self.confirmed_by_coach,
                'client': self.confirmed_by_client
            },
            'cancellation': {
                'cancelled_by': self.cancelled_by,
                'cancelled_at': self.cancelled_at.isoformat() if self.cancelled_at else None,
                'reason': self.cancellation_reason,
                'fee': self.cancellation_fee
            },
            'rescheduling': {
                'from_id': self.rescheduled_from_id,
                'to_id': self.rescheduled_to_id,
                'count': self.reschedule_count
            },
            'notes': {
                'coach': self.coach_notes,
                'client': self.client_notes,
                'internal': self.internal_notes
            },
            'check_in': {
                'checked_in': self.client_checked_in,
                'at': self.checked_in_at.isoformat() if self.checked_in_at else None
            },
            'created_at': self.created_at.isoformat() if self.created_at else None
        }


class AppointmentReminder(db.Model):
    """Automated appointment reminders"""
    __tablename__ = 'appointment_reminders'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    appointment_id = db.Column(db.Integer, db.ForeignKey('appointments.id'), nullable=False)
    
    # Reminder Type
    reminder_type = db.Column(db.String(50), nullable=False)
    # 1_week_before, 24_hours, 1_hour, 10_minutes, day_of
    
    # Delivery
    send_email = db.Column(db.Boolean, default=True)
    send_sms = db.Column(db.Boolean, default=False)
    send_push = db.Column(db.Boolean, default=True)
    
    # Status
    status = db.Column(db.String(50), default='scheduled')
    # scheduled, sent, failed, cancelled
    
    # Timing
    scheduled_for = db.Column(db.DateTime, nullable=False)
    sent_at = db.Column(db.DateTime)
    
    # Tracking
    email_opened = db.Column(db.Boolean, default=False)
    email_clicked = db.Column(db.Boolean, default=False)
    
    # Error
    error_message = db.Column(db.Text)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    appointment = db.relationship('Appointment', backref='reminders')
    
    def to_dict(self):
        return {
            'id': self.id,
            'appointment_id': self.appointment_id,
            'reminder_type': self.reminder_type,
            'delivery': {
                'email': self.send_email,
                'sms': self.send_sms,
                'push': self.send_push
            },
            'status': self.status,
            'scheduled_for': self.scheduled_for.isoformat() if self.scheduled_for else None,
            'sent_at': self.sent_at.isoformat() if self.sent_at else None,
            'tracking': {
                'opened': self.email_opened,
                'clicked': self.email_clicked
            }
        }
