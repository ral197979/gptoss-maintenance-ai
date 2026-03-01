"""
Specific Integration Models - v6.13.0
Category-specific models for calendar, payment, CRM, communication, wearables
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class CalendarSyncEvent(db.Model):
    """Synced calendar events"""
    __tablename__ = 'calendar_sync_events'
    
    id = db.Column(db.Integer, primary_key=True)
    integration_id = db.Column(db.Integer, db.ForeignKey('user_integrations.id'), nullable=False)
    
    # CoachConnect Reference
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    
    # External Calendar
    external_event_id = db.Column(db.String(255), nullable=False)
    external_calendar_id = db.Column(db.String(255))
    
    # Event Details
    title = db.Column(db.String(500))
    description = db.Column(db.Text)
    start_time = db.Column(db.DateTime, nullable=False)
    end_time = db.Column(db.DateTime, nullable=False)
    timezone = db.Column(db.String(50))
    location = db.Column(db.String(500))
    
    # Sync Direction
    sync_direction = db.Column(db.String(50))  # coachconnect_to_calendar, calendar_to_coachconnect
    
    # Status
    sync_status = db.Column(db.String(50), default='synced')  # synced, pending, error, deleted
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_synced_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    integration = db.relationship('UserIntegration', backref='calendar_events')
    booking = db.relationship('Booking', backref='calendar_sync')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('integration_id', 'external_event_id', name='uq_integration_event'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'integration_id': self.integration_id,
            'booking_id': self.booking_id,
            'external_event_id': self.external_event_id,
            'external_calendar_id': self.external_calendar_id,
            'event': {
                'title': self.title,
                'description': self.description,
                'start': self.start_time.isoformat() if self.start_time else None,
                'end': self.end_time.isoformat() if self.end_time else None,
                'timezone': self.timezone,
                'location': self.location
            },
            'sync_direction': self.sync_direction,
            'sync_status': self.sync_status,
            'last_synced': self.last_synced_at.isoformat() if self.last_synced_at else None
        }


class PaymentGatewayTransaction(db.Model):
    """Payment gateway transaction records"""
    __tablename__ = 'payment_gateway_transactions'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    integration_id = db.Column(db.Integer, db.ForeignKey('user_integrations.id'), nullable=False)
    
    # CoachConnect Reference
    booking_id = db.Column(db.Integer, db.ForeignKey('coaching_bookings.id'))
    
    # Gateway Info
    gateway_name = db.Column(db.String(100), nullable=False)  # stripe, paypal, square, etc.
    external_transaction_id = db.Column(db.String(255), nullable=False)
    
    # Transaction Details
    amount = db.Column(db.Float, nullable=False)
    currency = db.Column(db.String(3), default='USD')
    transaction_type = db.Column(db.String(50))  # payment, refund, payout
    
    # Status
    status = db.Column(db.String(50))  # pending, completed, failed, refunded
    
    # Fees
    gateway_fee = db.Column(db.Float, default=0)
    net_amount = db.Column(db.Float)
    
    # Customer Info
    customer_email = db.Column(db.String(255))
    customer_name = db.Column(db.String(255))
    
    # Metadata
    extra_data = db.Column('metadata', JSON, default={})
    
    # Timestamps
    transaction_date = db.Column(db.DateTime, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    integration = db.relationship('UserIntegration', backref='payment_transactions')
    booking = db.relationship('Booking', backref='gateway_transactions')
    
    def to_dict(self):
        return {
            'id': self.id,
            'integration_id': self.integration_id,
            'booking_id': self.booking_id,
            'gateway': {
                'name': self.gateway_name,
                'transaction_id': self.external_transaction_id
            },
            'transaction': {
                'amount': self.amount,
                'currency': self.currency,
                'type': self.transaction_type,
                'status': self.status
            },
            'fees': {
                'gateway_fee': self.gateway_fee,
                'net_amount': self.net_amount
            },
            'customer': {
                'email': self.customer_email,
                'name': self.customer_name
            },
            'metadata': self.extra_data,
            'transaction_date': self.transaction_date.isoformat() if self.transaction_date else None
        }


class CRMContact(db.Model):
    """Synced CRM contacts"""
    __tablename__ = 'crm_contacts'
    
    id = db.Column(db.Integer, primary_key=True)
    integration_id = db.Column(db.Integer, db.ForeignKey('user_integrations.id'), nullable=False)
    
    # CoachConnect Reference
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # CRM Info
    external_contact_id = db.Column(db.String(255), nullable=False)
    crm_name = db.Column(db.String(100))  # salesforce, hubspot, pipedrive
    
    # Contact Details
    email = db.Column(db.String(255))
    first_name = db.Column(db.String(255))
    last_name = db.Column(db.String(255))
    phone = db.Column(db.String(50))
    company = db.Column(db.String(255))
    job_title = db.Column(db.String(255))
    
    # CRM Specific
    contact_owner = db.Column(db.String(255))
    lifecycle_stage = db.Column(db.String(100))  # lead, prospect, client, former_client
    
    # Custom Fields
    custom_fields = db.Column(JSON, default={})
    
    # Sync
    sync_direction = db.Column(db.String(50))  # coachconnect_to_crm, crm_to_coachconnect, bidirectional
    last_synced_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    integration = db.relationship('UserIntegration', backref='crm_contacts')
    user = db.relationship('User', backref='crm_syncs')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('integration_id', 'external_contact_id', name='uq_integration_crm_contact'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'integration_id': self.integration_id,
            'user_id': self.user_id,
            'crm': {
                'name': self.crm_name,
                'contact_id': self.external_contact_id,
                'owner': self.contact_owner
            },
            'contact': {
                'email': self.email,
                'first_name': self.first_name,
                'last_name': self.last_name,
                'phone': self.phone,
                'company': self.company,
                'job_title': self.job_title
            },
            'lifecycle_stage': self.lifecycle_stage,
            'custom_fields': self.custom_fields,
            'sync': {
                'direction': self.sync_direction,
                'last_synced': self.last_synced_at.isoformat() if self.last_synced_at else None
            }
        }


class CommunicationMessage(db.Model):
    """Communication platform messages"""
    __tablename__ = 'communication_messages'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    integration_id = db.Column(db.Integer, db.ForeignKey('user_integrations.id'), nullable=False)
    
    # Platform Info
    platform = db.Column(db.String(50), nullable=False)  # slack, discord, teams, whatsapp
    channel_id = db.Column(db.String(255))
    channel_name = db.Column(db.String(255))
    
    # Message
    message_id = db.Column(db.String(255), nullable=False)
    message_text = db.Column(db.Text)
    message_type = db.Column(db.String(50))  # notification, reminder, alert, announcement
    
    # Sender/Recipient
    sender_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    recipient_type = db.Column(db.String(50))  # user, channel, group
    recipient_ids = db.Column(JSON, default=[])
    
    # Status
    delivery_status = db.Column(db.String(50))  # sent, delivered, read, failed
    
    # Metadata
    extra_data = db.Column('metadata', JSON, default={})
    
    # Timestamps
    sent_at = db.Column(db.DateTime, default=datetime.utcnow)
    delivered_at = db.Column(db.DateTime)
    read_at = db.Column(db.DateTime)
    
    # Relationships
    integration = db.relationship('UserIntegration', backref='communication_messages')
    sender = db.relationship('User', backref='sent_comm_messages')
    
    def to_dict(self):
        return {
            'id': self.id,
            'integration_id': self.integration_id,
            'platform': self.platform,
            'channel': {
                'id': self.channel_id,
                'name': self.channel_name
            },
            'message': {
                'id': self.message_id,
                'text': self.message_text,
                'type': self.message_type
            },
            'sender_id': self.sender_id,
            'recipient': {
                'type': self.recipient_type,
                'ids': self.recipient_ids
            },
            'delivery_status': self.delivery_status,
            'timestamps': {
                'sent': self.sent_at.isoformat() if self.sent_at else None,
                'delivered': self.delivered_at.isoformat() if self.delivered_at else None,
                'read': self.read_at.isoformat() if self.read_at else None
            }
        }


class WearableActivitySync(db.Model):
    """Fitness wearable activity data"""
    __tablename__ = 'wearable_activity_sync'
    
    id = db.Column(db.Integer, primary_key=True)
    integration_id = db.Column(db.Integer, db.ForeignKey('user_integrations.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Wearable Info
    wearable_type = db.Column(db.String(50), nullable=False)  # fitbit, apple_health, garmin, whoop, oura
    external_activity_id = db.Column(db.String(255))
    
    # Activity Data
    activity_date = db.Column(db.Date, nullable=False)
    activity_type = db.Column(db.String(100))  # steps, workout, sleep, heart_rate, calories
    
    # Metrics
    steps = db.Column(db.Integer)
    distance_meters = db.Column(db.Float)
    calories_burned = db.Column(db.Integer)
    active_minutes = db.Column(db.Integer)
    
    # Heart Rate
    resting_heart_rate = db.Column(db.Integer)
    avg_heart_rate = db.Column(db.Integer)
    max_heart_rate = db.Column(db.Integer)
    
    # Sleep
    sleep_minutes = db.Column(db.Integer)
    deep_sleep_minutes = db.Column(db.Integer)
    rem_sleep_minutes = db.Column(db.Integer)
    light_sleep_minutes = db.Column(db.Integer)
    
    # Recovery
    recovery_score = db.Column(db.Float)  # 0-100
    hrv_score = db.Column(db.Float)  # Heart Rate Variability
    
    # Raw Data
    raw_data = db.Column(JSON, default={})
    
    # Timestamps
    synced_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    integration = db.relationship('UserIntegration', backref='wearable_activities')
    user = db.relationship('User', backref='wearable_data')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('integration_id', 'activity_date', 'activity_type', name='uq_wearable_activity'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'integration_id': self.integration_id,
            'user_id': self.user_id,
            'wearable_type': self.wearable_type,
            'activity_date': self.activity_date.isoformat() if self.activity_date else None,
            'activity_type': self.activity_type,
            'metrics': {
                'steps': self.steps,
                'distance_meters': self.distance_meters,
                'calories': self.calories_burned,
                'active_minutes': self.active_minutes
            },
            'heart_rate': {
                'resting': self.resting_heart_rate,
                'average': self.avg_heart_rate,
                'max': self.max_heart_rate
            },
            'sleep': {
                'total_minutes': self.sleep_minutes,
                'deep_minutes': self.deep_sleep_minutes,
                'rem_minutes': self.rem_sleep_minutes,
                'light_minutes': self.light_sleep_minutes
            },
            'recovery': {
                'score': self.recovery_score,
                'hrv': self.hrv_score
            },
            'synced_at': self.synced_at.isoformat() if self.synced_at else None
        }


class AutomationWorkflow(db.Model):
    """Automation workflows and triggers"""
    __tablename__ = 'automation_workflows'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Workflow Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Trigger
    trigger_type = db.Column(db.String(50), nullable=False)  # booking_created, payment_received, goal_completed
    trigger_conditions = db.Column(JSON, default={})
    
    # Actions
    actions = db.Column(JSON, nullable=False)
    # Example: [
    #   {"type": "send_slack_message", "channel": "#bookings", "message": "New booking!"},
    #   {"type": "create_crm_deal", "pipeline": "coaching", "stage": "new"}
    # ]
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Execution Stats
    total_executions = db.Column(db.Integer, default=0)
    successful_executions = db.Column(db.Integer, default=0)
    failed_executions = db.Column(db.Integer, default=0)
    last_executed_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='automation_workflows')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'name': self.name,
            'description': self.description,
            'trigger': {
                'type': self.trigger_type,
                'conditions': self.trigger_conditions
            },
            'actions': self.actions,
            'is_active': self.is_active,
            'statistics': {
                'total_executions': self.total_executions,
                'successful': self.successful_executions,
                'failed': self.failed_executions,
                'success_rate': round((self.successful_executions / self.total_executions * 100), 1) if self.total_executions > 0 else 0
            },
            'last_executed': self.last_executed_at.isoformat() if self.last_executed_at else None,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
