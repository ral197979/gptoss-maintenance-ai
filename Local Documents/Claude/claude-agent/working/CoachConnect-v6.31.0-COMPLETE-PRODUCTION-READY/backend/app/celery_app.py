"""
Celery Configuration for Background Jobs
Handles async tasks: email, push notifications, video processing, etc.
"""
import os
from celery import Celery
from celery.schedules import crontab


# Create Celery instance
celery = Celery('coachconnect')

# Configuration
celery.conf.update(
    # Broker (Redis)
    broker_url=os.getenv('REDIS_URL', 'redis://localhost:6379/0'),
    result_backend=os.getenv('REDIS_URL', 'redis://localhost:6379/0'),
    
    # Serialization
    task_serializer='json',
    result_serializer='json',
    accept_content=['json'],
    timezone='UTC',
    enable_utc=True,
    
    # Task routing
    task_routes={
        'app.tasks.email.*': {'queue': 'email'},
        'app.tasks.push.*': {'queue': 'push'},
        'app.tasks.video.*': {'queue': 'video'},
        'app.tasks.reports.*': {'queue': 'reports'},
    },
    
    # Performance
    worker_prefetch_multiplier=4,
    worker_max_tasks_per_child=1000,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    
    # Retry policy
    task_default_retry_delay=60,  # 1 minute
    task_max_retries=3,
    
    # Result expiration
    result_expires=3600,  # 1 hour
    
    # Beat schedule (periodic tasks)
    beat_schedule={
        'send-session-reminders': {
            'task': 'app.tasks.send_session_reminders',
            'schedule': crontab(minute='*/15'),  # Every 15 minutes
        },
        'process-pending-payments': {
            'task': 'app.tasks.process_pending_payments',
            'schedule': crontab(minute='*/5'),  # Every 5 minutes
        },
        'cleanup-expired-sessions': {
            'task': 'app.tasks.cleanup_expired_sessions',
            'schedule': crontab(hour=2, minute=0),  # Daily at 2 AM
        },
        'generate-daily-reports': {
            'task': 'app.tasks.generate_daily_reports',
            'schedule': crontab(hour=1, minute=0),  # Daily at 1 AM
        },
    }
)

# Auto-discover tasks
celery.autodiscover_tasks(['app.tasks'])
