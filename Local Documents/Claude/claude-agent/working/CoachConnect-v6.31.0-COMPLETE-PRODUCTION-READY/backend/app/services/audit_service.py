"""
Audit Logging Service
Version: 2.0.0

Comprehensive audit logging for security, compliance, and debugging.
"""

import logging
from datetime import datetime
from typing import Optional, Dict, List
from enum import Enum

logger = logging.getLogger(__name__)


class AuditAction(Enum):
    """Audit action types"""
    # Authentication
    LOGIN = "login"
    LOGOUT = "logout"
    REGISTER = "register"
    PASSWORD_CHANGE = "password_change"
    PASSWORD_RESET = "password_reset"
    EMAIL_VERIFIED = "email_verified"
    TWO_FACTOR_ENABLED = "two_factor_enabled"
    TWO_FACTOR_DISABLED = "two_factor_disabled"
    
    # User actions
    PROFILE_UPDATE = "profile_update"
    AVATAR_UPLOAD = "avatar_upload"
    ACCOUNT_DELETED = "account_deleted"
    
    # Listings
    LISTING_CREATED = "listing_created"
    LISTING_UPDATED = "listing_updated"
    LISTING_DELETED = "listing_deleted"
    LISTING_ACTIVATED = "listing_activated"
    LISTING_DEACTIVATED = "listing_deactivated"
    
    # Transactions
    BOOKING_CREATED = "booking_created"
    BOOKING_CONFIRMED = "booking_confirmed"
    BOOKING_COMPLETED = "booking_completed"
    BOOKING_CANCELLED = "booking_cancelled"
    PAYMENT_PROCESSED = "payment_processed"
    REFUND_PROCESSED = "refund_processed"
    
    # Reviews
    REVIEW_SUBMITTED = "review_submitted"
    REVIEW_UPDATED = "review_updated"
    REVIEW_DELETED = "review_deleted"
    
    # Admin actions
    USER_SUSPENDED = "user_suspended"
    USER_ACTIVATED = "user_activated"
    LISTING_MODERATED = "listing_moderated"
    
    # Security
    FAILED_LOGIN = "failed_login"
    SUSPICIOUS_ACTIVITY = "suspicious_activity"
    API_KEY_CREATED = "api_key_created"
    API_KEY_REVOKED = "api_key_revoked"


class AuditLevel(Enum):
    """Audit log levels"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class AuditService:
    """Audit logging service"""
    
    def __init__(self):
        # In-memory storage (should use database or logging service in production)
        self._audit_logs = []
    
    def log(
        self,
        action: AuditAction,
        user_id: Optional[int] = None,
        resource_type: Optional[str] = None,
        resource_id: Optional[int] = None,
        details: Optional[Dict] = None,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
        level: AuditLevel = AuditLevel.INFO
    ) -> bool:
        """
        Log an audit event
        
        Args:
            action: Action being logged
            user_id: User performing action
            resource_type: Type of resource affected
            resource_id: ID of resource affected
            details: Additional details dict
            ip_address: Request IP address
            user_agent: Request user agent
            level: Log level
            
        Returns:
            bool: True if logged successfully
        """
        try:
            log_entry = {
                'id': len(self._audit_logs) + 1,
                'timestamp': datetime.utcnow().isoformat(),
                'action': action.value,
                'level': level.value,
                'user_id': user_id,
                'resource_type': resource_type,
                'resource_id': resource_id,
                'details': details or {},
                'ip_address': ip_address,
                'user_agent': user_agent
            }
            
            self._audit_logs.append(log_entry)
            
            # Also log to Python logger
            log_message = f"Audit: {action.value}"
            if user_id:
                log_message += f" by user {user_id}"
            if resource_type and resource_id:
                log_message += f" on {resource_type} {resource_id}"
            
            if level == AuditLevel.INFO:
                logger.info(log_message)
            elif level == AuditLevel.WARNING:
                logger.warning(log_message)
            elif level == AuditLevel.ERROR:
                logger.error(log_message)
            elif level == AuditLevel.CRITICAL:
                logger.critical(log_message)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to create audit log: {e}")
            return False
    
    def get_user_audit_trail(
        self,
        user_id: int,
        limit: int = 100,
        action_filter: Optional[List[AuditAction]] = None
    ) -> List[Dict]:
        """Get audit trail for a specific user"""
        logs = [log for log in self._audit_logs if log['user_id'] == user_id]
        
        if action_filter:
            action_values = [a.value for a in action_filter]
            logs = [log for log in logs if log['action'] in action_values]
        
        # Sort by timestamp (newest first)
        logs.sort(key=lambda x: x['timestamp'], reverse=True)
        
        return logs[:limit]
    
    def get_resource_audit_trail(
        self,
        resource_type: str,
        resource_id: int,
        limit: int = 100
    ) -> List[Dict]:
        """Get audit trail for a specific resource"""
        logs = [
            log for log in self._audit_logs
            if log['resource_type'] == resource_type and log['resource_id'] == resource_id
        ]
        
        logs.sort(key=lambda x: x['timestamp'], reverse=True)
        return logs[:limit]
    
    def get_security_events(
        self,
        hours: int = 24,
        level_filter: Optional[List[AuditLevel]] = None
    ) -> List[Dict]:
        """Get recent security-related events"""
        cutoff = datetime.utcnow().timestamp() - (hours * 3600)
        
        # Security-related actions
        security_actions = [
            AuditAction.FAILED_LOGIN.value,
            AuditAction.SUSPICIOUS_ACTIVITY.value,
            AuditAction.PASSWORD_RESET.value,
            AuditAction.TWO_FACTOR_ENABLED.value,
            AuditAction.TWO_FACTOR_DISABLED.value,
            AuditAction.API_KEY_CREATED.value,
            AuditAction.API_KEY_REVOKED.value
        ]
        
        logs = [
            log for log in self._audit_logs
            if log['action'] in security_actions
            and datetime.fromisoformat(log['timestamp']).timestamp() >= cutoff
        ]
        
        if level_filter:
            level_values = [l.value for l in level_filter]
            logs = [log for log in logs if log['level'] in level_values]
        
        logs.sort(key=lambda x: x['timestamp'], reverse=True)
        return logs
    
    def get_failed_login_attempts(
        self,
        user_id: Optional[int] = None,
        ip_address: Optional[str] = None,
        hours: int = 24
    ) -> int:
        """Count failed login attempts"""
        cutoff = datetime.utcnow().timestamp() - (hours * 3600)
        
        logs = [
            log for log in self._audit_logs
            if log['action'] == AuditAction.FAILED_LOGIN.value
            and datetime.fromisoformat(log['timestamp']).timestamp() >= cutoff
        ]
        
        if user_id:
            logs = [log for log in logs if log['user_id'] == user_id]
        
        if ip_address:
            logs = [log for log in logs if log['ip_address'] == ip_address]
        
        return len(logs)
    
    def export_audit_logs(
        self,
        start_date: datetime,
        end_date: datetime,
        format: str = 'json'
    ) -> List[Dict]:
        """
        Export audit logs for compliance
        
        In production, this would:
        - Export to CSV/JSON file
        - Sign/encrypt the export
        - Store in secure location
        - Generate compliance report
        """
        logs = [
            log for log in self._audit_logs
            if start_date <= datetime.fromisoformat(log['timestamp']) <= end_date
        ]
        
        logs.sort(key=lambda x: x['timestamp'])
        return logs


# Singleton instance
audit_service = AuditService()
