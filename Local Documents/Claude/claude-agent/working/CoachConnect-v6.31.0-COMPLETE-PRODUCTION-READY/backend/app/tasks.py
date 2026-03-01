"""
Celery Background Tasks
Version: 3.0.0

Background job processing for marketplace operations
"""

from celery import Celery
from celery.schedules import crontab
import os
import logging

logger = logging.getLogger(__name__)

# Initialize Celery
celery = Celery(
    'marketplace',
    broker=os.getenv('CELERY_BROKER_URL', 'redis://localhost:6379/0'),
    backend=os.getenv('CELERY_RESULT_BACKEND', 'redis://localhost:6379/0')
)

# Celery configuration
celery.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    task_track_started=True,
    task_time_limit=30 * 60,  # 30 minutes
    worker_prefetch_multiplier=1,
    worker_max_tasks_per_child=1000,
)

# Periodic tasks schedule
celery.conf.beat_schedule = {
    'send-pending-notifications': {
        'task': 'app.tasks.send_pending_notifications',
        'schedule': 60.0,  # Every minute
    },
    'cleanup-expired-tokens': {
        'task': 'app.tasks.cleanup_expired_tokens',
        'schedule': crontab(hour=2, minute=0),  # Daily at 2 AM
    },
    'generate-daily-reports': {
        'task': 'app.tasks.generate_daily_reports',
        'schedule': crontab(hour=1, minute=0),  # Daily at 1 AM
    },
    'process-pending-payouts': {
        'task': 'app.tasks.process_pending_payouts',
        'schedule': crontab(hour=3, minute=0),  # Daily at 3 AM
    },
    'cleanup-old-files': {
        'task': 'app.tasks.cleanup_old_files',
        'schedule': crontab(day_of_week=0, hour=4, minute=0),  # Weekly on Sunday at 4 AM
    },
}


# Task definitions

@celery.task(name='app.tasks.send_email')
def send_email(to_email, subject, body, html=False):
    """Send email asynchronously"""
    try:
        from app.services.email_service import EmailService
        email_service = EmailService()
        
        if email_service.enabled:
            email_service.send_email(to_email, subject, body, html=html)
            logger.info(f"Email sent to {to_email}: {subject}")
            return {'success': True}
        else:
            logger.warning("Email service not configured")
            return {'success': False, 'error': 'Email service not configured'}
    except Exception as e:
        logger.error(f"Failed to send email: {e}")
        return {'success': False, 'error': str(e)}


@celery.task(name='app.tasks.send_sms')
def send_sms(phone_number, message):
    """Send SMS asynchronously"""
    try:
        from app.services.sms_service import SMSService
        sms_service = SMSService()
        
        if sms_service.enabled:
            result = sms_service.send_sms(phone_number, message)
            logger.info(f"SMS sent to {phone_number}")
            return result
        else:
            logger.warning("SMS service not configured")
            return {'success': False, 'error': 'SMS service not configured'}
    except Exception as e:
        logger.error(f"Failed to send SMS: {e}")
        return {'success': False, 'error': str(e)}


@celery.task(name='app.tasks.process_image')
def process_image(file_id):
    """Process uploaded image (resize, generate thumbnails)"""
    try:
        from app.services.storage_service import StorageService
        from app.models.marketplace_models import db, File
        
        storage_service = StorageService()
        file = File.query.get(file_id)
        
        if file and file.file_type.startswith('image/'):
            # Process image
            processed = storage_service.process_image(file.file_path)
            if processed:
                logger.info(f"Image processed: {file_id}")
                return {'success': True}
        
        return {'success': False, 'error': 'Invalid file or not an image'}
    except Exception as e:
        logger.error(f"Failed to process image: {e}")
        return {'success': False, 'error': str(e)}


@celery.task(name='app.tasks.send_pending_notifications')
def send_pending_notifications():
    """Send pending in-app notifications"""
    try:
        from app.services.notification_service import NotificationService
        from app.models.marketplace_models import Notification
        
        notification_service = NotificationService()
        
        # Get pending notifications
        pending = Notification.query.filter_by(sent=False).limit(100).all()
        
        for notification in pending:
            # Send notification
            notification_service.send_notification(
                user_id=notification.user_id,
                title=notification.title,
                message=notification.message,
                notification_type=notification.type
            )
            notification.sent = True
        
        logger.info(f"Sent {len(pending)} pending notifications")
        return {'success': True, 'count': len(pending)}
    except Exception as e:
        logger.error(f"Failed to send pending notifications: {e}")
        return {'success': False, 'error': str(e)}


@celery.task(name='app.tasks.cleanup_expired_tokens')
def cleanup_expired_tokens():
    """Clean up expired email verification and password reset tokens"""
    try:
        from app.models.marketplace_models import db, User
        from datetime import datetime
        
        # Reset expired tokens
        expired_users = User.query.filter(
            User.email_verification_expires < datetime.utcnow()
        ).all()
        
        for user in expired_users:
            user.email_verification_token = None
            user.email_verification_expires = None
        
        expired_reset = User.query.filter(
            User.password_reset_expires < datetime.utcnow()
        ).all()
        
        for user in expired_reset:
            user.password_reset_token = None
            user.password_reset_expires = None
        
        db.session.commit()
        
        count = len(expired_users) + len(expired_reset)
        logger.info(f"Cleaned up {count} expired tokens")
        return {'success': True, 'count': count}
    except Exception as e:
        logger.error(f"Failed to cleanup expired tokens: {e}")
        return {'success': False, 'error': str(e)}


@celery.task(name='app.tasks.generate_daily_reports')
def generate_daily_reports():
    """Generate daily analytics reports"""
    try:
        from app.services.analytics_service import AnalyticsService
        
        analytics_service = AnalyticsService()
        report = analytics_service.generate_daily_report()
        
        logger.info("Daily report generated")
        return {'success': True, 'report': report}
    except Exception as e:
        logger.error(f"Failed to generate daily report: {e}")
        return {'success': False, 'error': str(e)}


@celery.task(name='app.tasks.process_pending_payouts')
def process_pending_payouts():
    """Process pending provider payouts"""
    try:
        from app.services.payment_service import PaymentService
        from app.models.marketplace_models import Transaction, TransactionStatus
        
        payment_service = PaymentService()
        
        # Get completed transactions awaiting payout
        transactions = Transaction.query.filter_by(
            status=TransactionStatus.COMPLETED,
            payout_processed=False
        ).all()
        
        count = 0
        for transaction in transactions:
            result = payment_service.process_payout(transaction)
            if result:
                transaction.payout_processed = True
                count += 1
        
        logger.info(f"Processed {count} payouts")
        return {'success': True, 'count': count}
    except Exception as e:
        logger.error(f"Failed to process payouts: {e}")
        return {'success': False, 'error': str(e)}


@celery.task(name='app.tasks.cleanup_old_files')
def cleanup_old_files():
    """Clean up old/unused files from storage"""
    try:
        from app.services.storage_service import StorageService
        from app.models.marketplace_models import File
        from datetime import datetime, timedelta
        
        storage_service = StorageService()
        
        # Delete files older than 90 days marked for deletion
        old_date = datetime.utcnow() - timedelta(days=90)
        old_files = File.query.filter(
            File.created_at < old_date,
            File.deleted == True
        ).all()
        
        count = 0
        for file in old_files:
            storage_service.delete_file(file.file_path)
            count += 1
        
        logger.info(f"Cleaned up {count} old files")
        return {'success': True, 'count': count}
    except Exception as e:
        logger.error(f"Failed to cleanup old files: {e}")
        return {'success': False, 'error': str(e)}


@celery.task(name='app.tasks.index_listing')
def index_listing(listing_id):
    """Index listing in Elasticsearch for advanced search"""
    try:
        from app.services.search_service import SearchService
        from app.models.marketplace_models import Listing
        
        search_service = SearchService()
        listing = Listing.query.get(listing_id)
        
        if listing and search_service.enabled:
            search_service.index_listing(listing)
            logger.info(f"Indexed listing {listing_id}")
            return {'success': True}
        
        return {'success': False, 'error': 'Listing not found or search disabled'}
    except Exception as e:
        logger.error(f"Failed to index listing: {e}")
        return {'success': False, 'error': str(e)}


@celery.task(name='app.tasks.generate_invoice')
def generate_invoice(transaction_id):
    """Generate PDF invoice for transaction"""
    try:
        from app.models.marketplace_models import Transaction
        from app.services.pdf_service import PDFService
        
        pdf_service = PDFService()
        transaction = Transaction.query.get(transaction_id)
        
        if transaction:
            pdf_path = pdf_service.generate_invoice(transaction)
            logger.info(f"Generated invoice for transaction {transaction_id}")
            return {'success': True, 'path': pdf_path}
        
        return {'success': False, 'error': 'Transaction not found'}
    except Exception as e:
        logger.error(f"Failed to generate invoice: {e}")
        return {'success': False, 'error': str(e)}


if __name__ == '__main__':
    celery.start()
