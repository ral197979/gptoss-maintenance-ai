"""
Notification Preferences Model - Enhanced v6.6.0
Granular per-user notification settings with channel-specific controls
"""
from app import db
from datetime import datetime, time
from sqlalchemy.dialects.postgresql import JSON

class NotificationPreferences(db.Model):
    """Granular notification preferences per user"""
    __tablename__ = 'notification_preferences'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, unique=True)
    
    # Channel Toggles
    email_enabled = db.Column(db.Boolean, default=True)
    push_enabled = db.Column(db.Boolean, default=True)
    sms_enabled = db.Column(db.Boolean, default=False)
    
    # Category Preferences (each has email/push/sms flags)
    bookings = db.Column(JSON, default={
        'email': True, 'push': True, 'sms': False,
        'new_booking': True, 'booking_confirmed': True,
        'booking_cancelled': True, 'booking_reminder': True
    })
    
    messages = db.Column(JSON, default={
        'email': True, 'push': True, 'sms': False,
        'new_message': True, 'message_reply': True
    })
    
    reviews = db.Column(JSON, default={
        'email': True, 'push': True, 'sms': False,
        'new_review': True, 'review_reply': True,
        'helpful_vote': False
    })
    
    payments = db.Column(JSON, default={
        'email': True, 'push': True, 'sms': True,
        'payment_received': True, 'payment_failed': True,
        'payout_processed': True, 'refund_issued': True
    })
    
    account = db.Column(JSON, default={
        'email': True, 'push': True, 'sms': False,
        'profile_update': False, 'security_alert': True,
        'verification': True
    })
    
    marketing = db.Column(JSON, default={
        'email': False, 'push': False, 'sms': False,
        'promotions': False, 'newsletters': False,
        'product_updates': False
    })
    
    # Quiet Hours
    quiet_hours_enabled = db.Column(db.Boolean, default=False)
    quiet_hours_start = db.Column(db.Time, default=time(22, 0))  # 10 PM
    quiet_hours_end = db.Column(db.Time, default=time(8, 0))     # 8 AM
    quiet_hours_timezone = db.Column(db.String(50), default='UTC')
    
    # Frequency Controls
    digest_enabled = db.Column(db.Boolean, default=False)
    digest_frequency = db.Column(db.String(20), default='daily')  # 'daily', 'weekly'
    digest_time = db.Column(db.Time, default=time(9, 0))  # 9 AM
    
    # Metadata
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref=db.backref('notification_preferences_detail', uselist=False))
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'channels': {
                'email': self.email_enabled,
                'push': self.push_enabled,
                'sms': self.sms_enabled
            },
            'categories': {
                'bookings': self.bookings,
                'messages': self.messages,
                'reviews': self.reviews,
                'payments': self.payments,
                'account': self.account,
                'marketing': self.marketing
            },
            'quiet_hours': {
                'enabled': self.quiet_hours_enabled,
                'start': self.quiet_hours_start.strftime('%H:%M') if self.quiet_hours_start else None,
                'end': self.quiet_hours_end.strftime('%H:%M') if self.quiet_hours_end else None,
                'timezone': self.quiet_hours_timezone
            },
            'digest': {
                'enabled': self.digest_enabled,
                'frequency': self.digest_frequency,
                'time': self.digest_time.strftime('%H:%M') if self.digest_time else None
            },
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }
    
    def should_send_notification(self, category, event_type, channel):
        """
        Determine if a notification should be sent based on preferences
        
        Args:
            category: 'bookings', 'messages', 'reviews', 'payments', 'account', 'marketing'
            event_type: specific event like 'new_booking', 'payment_received'
            channel: 'email', 'push', 'sms'
        
        Returns:
            bool: Whether to send the notification
        """
        # Check if channel is enabled globally
        if channel == 'email' and not self.email_enabled:
            return False
        if channel == 'push' and not self.push_enabled:
            return False
        if channel == 'sms' and not self.sms_enabled:
            return False
        
        # Get category preferences
        category_prefs = getattr(self, category, {})
        if not category_prefs:
            return False
        
        # Check if channel is enabled for this category
        if not category_prefs.get(channel, False):
            return False
        
        # Check if specific event type is enabled
        if event_type and not category_prefs.get(event_type, False):
            return False
        
        return True
    
    def is_quiet_hours(self, current_time=None):
        """Check if current time is within quiet hours"""
        if not self.quiet_hours_enabled:
            return False
        
        if current_time is None:
            from pytz import timezone
            tz = timezone(self.quiet_hours_timezone)
            current_time = datetime.now(tz).time()
        
        start = self.quiet_hours_start
        end = self.quiet_hours_end
        
        # Handle overnight quiet hours (e.g., 10 PM to 8 AM)
        if start > end:
            return current_time >= start or current_time <= end
        else:
            return start <= current_time <= end
    
    @classmethod
    def get_or_create(cls, user_id):
        """Get existing preferences or create default"""
        prefs = cls.query.filter_by(user_id=user_id).first()
        if not prefs:
            prefs = cls(user_id=user_id)
            db.session.add(prefs)
            db.session.commit()
        return prefs
