"""
Comprehensive Audit Log System - v6.6.0
Enterprise-grade audit logging for compliance (SOC 2, GDPR)
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON, INET
import logging
import json

logger = logging.getLogger(__name__)


class AuditLog(db.Model):
    """
    Comprehensive audit logging for all system actions
    Supports SOC 2, GDPR, and other compliance requirements
    """
    __tablename__ = 'audit_logs'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    tenant_id = db.Column(db.Integer, db.ForeignKey('tenants.id'), index=True)
    
    # Action Details
    action = db.Column(db.String(100), nullable=False, index=True)  # 'user.login', 'booking.created'
    action_type = db.Column(db.String(50), nullable=False, index=True)  # 'CREATE', 'READ', 'UPDATE', 'DELETE', 'LOGIN', 'LOGOUT'
    category = db.Column(db.String(50), nullable=False, index=True)  # 'authentication', 'data', 'api', 'security'
    
    # Actor (who performed the action)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), index=True)
    actor_email = db.Column(db.String(255))
    actor_role = db.Column(db.String(50))
    
    # Target (what was affected)
    resource_type = db.Column(db.String(50))  # 'booking', 'user', 'payment'
    resource_id = db.Column(db.String(100))
    resource_name = db.Column(db.String(255))
    
    # Request Context
    ip_address = db.Column(INET)
    user_agent = db.Column(db.Text)
    request_method = db.Column(db.String(10))
    request_path = db.Column(db.String(500))
    request_params = db.Column(JSON)
    
    # Change Tracking
    changes = db.Column(JSON)  # Before/after values
    old_values = db.Column(JSON)
    new_values = db.Column(JSON)
    
    # Response
    status_code = db.Column(db.Integer)
    success = db.Column(db.Boolean, default=True)
    error_message = db.Column(db.Text)
    
    # Severity & Risk
    severity = db.Column(db.String(20), default='info')  # 'info', 'warning', 'error', 'critical'
    risk_level = db.Column(db.String(20), default='low')  # 'low', 'medium', 'high', 'critical'
    
    # Compliance Tags
    compliance_tags = db.Column(JSON)  # ['soc2', 'gdpr', 'hipaa']
    sensitive_data = db.Column(db.Boolean, default=False)  # PII/sensitive data involved
    
    # Metadata
    extra_data = db.Column('metadata', JSON)
    session_id = db.Column(db.String(100))
    api_key_id = db.Column(db.Integer, db.ForeignKey('api_keys.id'))
    
    # Timestamps
    timestamp = db.Column(db.DateTime, default=datetime.utcnow, nullable=False, index=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref=db.backref('audit_logs', lazy='dynamic'))
    
    def to_dict(self, include_sensitive=False):
        """Convert to dictionary (optionally redact sensitive info)"""
        data = {
            'id': self.id,
            'action': self.action,
            'action_type': self.action_type,
            'category': self.category,
            'actor': {
                'user_id': self.user_id,
                'email': self.actor_email if include_sensitive else self._redact_email(self.actor_email),
                'role': self.actor_role
            },
            'resource': {
                'type': self.resource_type,
                'id': self.resource_id,
                'name': self.resource_name
            },
            'context': {
                'ip_address': str(self.ip_address) if include_sensitive and self.ip_address else 'REDACTED',
                'request_method': self.request_method,
                'request_path': self.request_path
            },
            'status': {
                'code': self.status_code,
                'success': self.success,
                'error': self.error_message if not include_sensitive else None
            },
            'severity': self.severity,
            'risk_level': self.risk_level,
            'compliance_tags': self.compliance_tags,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None
        }
        
        # Include changes if not sensitive
        if not self.sensitive_data or include_sensitive:
            data['changes'] = self.changes
        
        return data
    
    @staticmethod
    def _redact_email(email):
        """Redact email for privacy"""
        if not email or '@' not in email:
            return email
        local, domain = email.split('@', 1)
        if len(local) > 2:
            return f"{local[0]}***{local[-1]}@{domain}"
        return f"***@{domain}"
    
    @classmethod
    def log_action(
        cls,
        action,
        action_type,
        category,
        user_id=None,
        actor_email=None,
        resource_type=None,
        resource_id=None,
        ip_address=None,
        request_data=None,
        changes=None,
        success=True,
        error_message=None,
        **kwargs
    ):
        """
        Create an audit log entry
        
        Args:
            action: Action description (e.g., 'user.login', 'booking.created')
            action_type: Type of action ('CREATE', 'READ', 'UPDATE', 'DELETE', etc.)
            category: Category ('authentication', 'data', 'api', 'security')
            user_id: ID of user performing action
            actor_email: Email of actor
            resource_type: Type of resource affected
            resource_id: ID of resource affected
            ip_address: IP address of request
            request_data: Dict with request details
            changes: Dict with old/new values
            success: Whether action succeeded
            error_message: Error message if failed
            **kwargs: Additional metadata
        """
        try:
            log_entry = cls(
                action=action,
                action_type=action_type.upper(),
                category=category,
                user_id=user_id,
                actor_email=actor_email,
                resource_type=resource_type,
                resource_id=str(resource_id) if resource_id else None,
                ip_address=ip_address,
                success=success,
                error_message=error_message
            )
            
            # Set request details
            if request_data:
                log_entry.request_method = request_data.get('method')
                log_entry.request_path = request_data.get('path')
                log_entry.request_params = request_data.get('params')
                log_entry.user_agent = request_data.get('user_agent')
                log_entry.session_id = request_data.get('session_id')
            
            # Set changes
            if changes:
                log_entry.changes = changes
                log_entry.old_values = changes.get('old')
                log_entry.new_values = changes.get('new')
            
            # Set severity based on action type and success
            if not success:
                log_entry.severity = 'error'
            elif action_type in ['DELETE', 'SECURITY']:
                log_entry.severity = 'warning'
            else:
                log_entry.severity = 'info'
            
            # Set risk level
            if category == 'security' or action_type == 'DELETE':
                log_entry.risk_level = 'high'
            elif category in ['authentication', 'api']:
                log_entry.risk_level = 'medium'
            else:
                log_entry.risk_level = 'low'
            
            # Set compliance tags
            compliance_tags = []
            if category in ['authentication', 'data', 'security']:
                compliance_tags.append('soc2')
            if resource_type in ['user', 'profile'] or cls._contains_pii(changes):
                compliance_tags.append('gdpr')
                log_entry.sensitive_data = True
            log_entry.compliance_tags = compliance_tags
            
            # Add extra metadata
            log_entry.metadata = kwargs
            
            db.session.add(log_entry)
            db.session.commit()
            
            logger.info(f"Audit log created: {action} by user {user_id}")
            return log_entry
            
        except Exception as e:
            logger.error(f"Failed to create audit log: {e}")
            db.session.rollback()
            return None
    
    @staticmethod
    def _contains_pii(changes):
        """Check if changes contain PII"""
        if not changes:
            return False
        
        pii_fields = {'email', 'phone', 'address', 'ssn', 'name', 'dob', 'passport'}
        change_str = json.dumps(changes).lower()
        
        return any(field in change_str for field in pii_fields)


# Decorator for automatic audit logging
def audit_action(action, category, resource_type=None):
    """
    Decorator to automatically audit route actions
    
    Usage:
        @audit_action('user.update', 'data', 'user')
        def update_user(user_id):
            ...
    """
    def decorator(f):
        from functools import wraps
        from flask import request
        from flask_jwt_extended import get_jwt_identity
        
        @wraps(f)
        def wrapper(*args, **kwargs):
            user_id = None
            try:
                user_id = get_jwt_identity()
            except:
                pass
            
            # Determine action type from HTTP method
            action_type_map = {
                'POST': 'CREATE',
                'GET': 'READ',
                'PUT': 'UPDATE',
                'PATCH': 'UPDATE',
                'DELETE': 'DELETE'
            }
            action_type = action_type_map.get(request.method, 'ACTION')
            
            # Extract resource ID from kwargs or args
            resource_id = kwargs.get('id') or kwargs.get(f'{resource_type}_id') if resource_type else None
            
            # Execute the function
            try:
                result = f(*args, **kwargs)
                
                # Log successful action
                AuditLog.log_action(
                    action=action,
                    action_type=action_type,
                    category=category,
                    user_id=user_id,
                    resource_type=resource_type,
                    resource_id=resource_id,
                    ip_address=request.remote_addr,
                    request_data={
                        'method': request.method,
                        'path': request.path,
                        'params': request.args.to_dict(),
                        'user_agent': request.headers.get('User-Agent')
                    },
                    success=True
                )
                
                return result
                
            except Exception as e:
                # Log failed action
                AuditLog.log_action(
                    action=action,
                    action_type=action_type,
                    category=category,
                    user_id=user_id,
                    resource_type=resource_type,
                    resource_id=resource_id,
                    ip_address=request.remote_addr,
                    request_data={
                        'method': request.method,
                        'path': request.path,
                        'user_agent': request.headers.get('User-Agent')
                    },
                    success=False,
                    error_message=str(e)
                )
                raise
        
        return wrapper
    return decorator
