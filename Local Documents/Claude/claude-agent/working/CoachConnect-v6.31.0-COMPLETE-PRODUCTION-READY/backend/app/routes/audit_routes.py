"""
Audit Logs & Compliance Reports Routes - v6.6.0
Query audit logs and generate exportable compliance reports
"""

from flask import Blueprint, request, jsonify, current_app, send_file
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import datetime, timedelta
from sqlalchemy import and_, or_
import io
import csv

from app.models.marketplace_models import db, User
from app.models.audit_log_enhanced import AuditLog

audit_bp = Blueprint('audit', __name__, url_prefix='/api/v1/audit')


@audit_bp.route('/logs', methods=['GET'])
@jwt_required()
def get_audit_logs():
    """Query audit logs with filters"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        # Only admins can view audit logs
        if not user or user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403
        
        # Pagination
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 50, type=int)
        
        # Filters
        action = request.args.get('action')
        action_type = request.args.get('action_type')
        category = request.args.get('category')
        user_id = request.args.get('user_id', type=int)
        resource_type = request.args.get('resource_type')
        severity = request.args.get('severity')
        
        # Date range
        start_date = request.args.get('start_date')
        end_date = request.args.get('end_date')
        
        # Build query
        query = AuditLog.query.filter_by(tenant_id=user.tenant_id)
        
        if action:
            query = query.filter(AuditLog.action.ilike(f'%{action}%'))
        if action_type:
            query = query.filter_by(action_type=action_type.upper())
        if category:
            query = query.filter_by(category=category)
        if user_id:
            query = query.filter_by(user_id=user_id)
        if resource_type:
            query = query.filter_by(resource_type=resource_type)
        if severity:
            query = query.filter_by(severity=severity)
        
        # Date filtering
        if start_date:
            try:
                start_dt = datetime.fromisoformat(start_date)
                query = query.filter(AuditLog.timestamp >= start_dt)
            except ValueError:
                pass
        
        if end_date:
            try:
                end_dt = datetime.fromisoformat(end_date)
                query = query.filter(AuditLog.timestamp <= end_dt)
            except ValueError:
                pass
        
        # Order by timestamp (newest first)
        query = query.order_by(AuditLog.timestamp.desc())
        
        # Paginate
        paginated = query.paginate(page=page, per_page=per_page, error_out=False)
        
        logs = [log.to_dict() for log in paginated.items]
        
        return jsonify({
            'success': True,
            'data': logs,
            'pagination': {
                'page': page,
                'per_page': per_page,
                'total': paginated.total,
                'pages': paginated.pages
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching audit logs: {str(e)}")
        return jsonify({'error': 'Failed to fetch audit logs'}), 500


@audit_bp.route('/stats', methods=['GET'])
@jwt_required()
def get_audit_stats():
    """Get audit log statistics"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403
        
        # Time range (default: last 30 days)
        days = request.args.get('days', 30, type=int)
        start_date = datetime.utcnow() - timedelta(days=days)
        
        # Query logs in range
        logs = AuditLog.query.filter(
            AuditLog.tenant_id == user.tenant_id,
            AuditLog.timestamp >= start_date
        ).all()
        
        # Calculate statistics
        stats = {
            'total_actions': len(logs),
            'by_category': {},
            'by_action_type': {},
            'by_severity': {},
            'failed_actions': 0,
            'high_risk_actions': 0,
            'security_events': 0
        }
        
        for log in logs:
            # Category breakdown
            stats['by_category'][log.category] = stats['by_category'].get(log.category, 0) + 1
            
            # Action type breakdown
            stats['by_action_type'][log.action_type] = stats['by_action_type'].get(log.action_type, 0) + 1
            
            # Severity breakdown
            stats['by_severity'][log.severity] = stats['by_severity'].get(log.severity, 0) + 1
            
            # Failed actions
            if not log.success:
                stats['failed_actions'] += 1
            
            # High risk
            if log.risk_level in ['high', 'critical']:
                stats['high_risk_actions'] += 1
            
            # Security events
            if log.category == 'security':
                stats['security_events'] += 1
        
        return jsonify({
            'success': True,
            'data': {
                'period': {
                    'days': days,
                    'start': start_date.isoformat(),
                    'end': datetime.utcnow().isoformat()
                },
                'statistics': stats
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching audit stats: {str(e)}")
        return jsonify({'error': 'Failed to fetch statistics'}), 500


@audit_bp.route('/compliance/soc2', methods=['GET'])
@jwt_required()
def generate_soc2_report():
    """Generate SOC 2 compliance report"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403
        
        # Get report period
        start_date_str = request.args.get('start_date')
        end_date_str = request.args.get('end_date')
        
        if not start_date_str or not end_date_str:
            # Default to last quarter
            end_date = datetime.utcnow()
            start_date = end_date - timedelta(days=90)
        else:
            start_date = datetime.fromisoformat(start_date_str)
            end_date = datetime.fromisoformat(end_date_str)
        
        # Query SOC 2 relevant logs
        logs = AuditLog.query.filter(
            AuditLog.tenant_id == user.tenant_id,
            AuditLog.timestamp >= start_date,
            AuditLog.timestamp <= end_date,
            AuditLog.compliance_tags.contains(['soc2'])
        ).all()
        
        # SOC 2 Trust Service Criteria
        report = {
            'report_type': 'SOC 2 Type II',
            'period': {
                'start': start_date.isoformat(),
                'end': end_date.isoformat()
            },
            'organization': {
                'tenant_id': user.tenant_id,
                'name': user.tenant.name if user.tenant else 'CoachConnect'
            },
            'trust_service_criteria': {
                'security': _analyze_security_logs(logs),
                'availability': _analyze_availability_logs(logs),
                'processing_integrity': _analyze_processing_logs(logs),
                'confidentiality': _analyze_confidentiality_logs(logs),
                'privacy': _analyze_privacy_logs(logs)
            },
            'total_events': len(logs),
            'generated_at': datetime.utcnow().isoformat(),
            'generated_by': user.email
        }
        
        return jsonify({
            'success': True,
            'data': report
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error generating SOC 2 report: {str(e)}")
        return jsonify({'error': 'Failed to generate SOC 2 report'}), 500


@audit_bp.route('/compliance/gdpr', methods=['GET'])
@jwt_required()
def generate_gdpr_report():
    """Generate GDPR compliance report"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403
        
        # Get report period
        days = request.args.get('days', 30, type=int)
        start_date = datetime.utcnow() - timedelta(days=days)
        
        # Query GDPR relevant logs
        logs = AuditLog.query.filter(
            AuditLog.tenant_id == user.tenant_id,
            AuditLog.timestamp >= start_date,
            or_(
                AuditLog.compliance_tags.contains(['gdpr']),
                AuditLog.sensitive_data == True
            )
        ).all()
        
        # GDPR Report
        report = {
            'report_type': 'GDPR Compliance',
            'period': {
                'start': start_date.isoformat(),
                'end': datetime.utcnow().isoformat(),
                'days': days
            },
            'data_processing': {
                'total_processing_events': len(logs),
                'data_access_events': len([l for l in logs if l.action_type == 'READ']),
                'data_modification_events': len([l for l in logs if l.action_type in ['UPDATE', 'CREATE']]),
                'data_deletion_events': len([l for l in logs if l.action_type == 'DELETE']),
                'consent_events': len([l for l in logs if 'consent' in l.action.lower()])
            },
            'data_subject_rights': {
                'access_requests': _count_action(logs, 'data.access_request'),
                'rectification_requests': _count_action(logs, 'data.rectification'),
                'erasure_requests': _count_action(logs, 'data.erasure'),
                'portability_requests': _count_action(logs, 'data.portability')
            },
            'security_measures': {
                'encryption_events': _count_action(logs, 'encryption'),
                'authentication_events': len([l for l in logs if l.category == 'authentication']),
                'failed_access_attempts': len([l for l in logs if not l.success and l.category == 'authentication'])
            },
            'generated_at': datetime.utcnow().isoformat()
        }
        
        return jsonify({
            'success': True,
            'data': report
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error generating GDPR report: {str(e)}")
        return jsonify({'error': 'Failed to generate GDPR report'}), 500


@audit_bp.route('/export', methods=['GET'])
@jwt_required()
def export_audit_logs():
    """Export audit logs as CSV"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403
        
        # Get filters (same as get_audit_logs)
        start_date = request.args.get('start_date')
        end_date = request.args.get('end_date')
        
        query = AuditLog.query.filter_by(tenant_id=user.tenant_id)
        
        if start_date:
            query = query.filter(AuditLog.timestamp >= datetime.fromisoformat(start_date))
        if end_date:
            query = query.filter(AuditLog.timestamp <= datetime.fromisoformat(end_date))
        
        logs = query.order_by(AuditLog.timestamp.desc()).all()
        
        # Generate CSV
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Headers
        writer.writerow([
            'Timestamp', 'Action', 'Action Type', 'Category', 'User Email',
            'Resource Type', 'Resource ID', 'IP Address', 'Success', 'Severity', 'Risk Level'
        ])
        
        # Data rows
        for log in logs:
            writer.writerow([
                log.timestamp.isoformat() if log.timestamp else '',
                log.action,
                log.action_type,
                log.category,
                log.actor_email,
                log.resource_type or '',
                log.resource_id or '',
                str(log.ip_address) if log.ip_address else '',
                log.success,
                log.severity,
                log.risk_level
            ])
        
        csv_data = output.getvalue()
        
        return jsonify({
            'success': True,
            'data': {
                'format': 'csv',
                'content': csv_data,
                'filename': f'audit_logs_{datetime.utcnow().strftime("%Y%m%d")}.csv',
                'record_count': len(logs)
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error exporting audit logs: {str(e)}")
        return jsonify({'error': 'Failed to export logs'}), 500


# Helper functions for SOC 2 analysis
def _analyze_security_logs(logs):
    security_logs = [l for l in logs if l.category == 'security']
    return {
        'total_security_events': len(security_logs),
        'failed_auth_attempts': len([l for l in security_logs if 'auth' in l.action and not l.success]),
        'access_violations': len([l for l in security_logs if l.severity in ['error', 'critical']]),
        'security_incidents': len([l for l in security_logs if l.risk_level == 'critical'])
    }

def _analyze_availability_logs(logs):
    return {
        'total_requests': len(logs),
        'failed_requests': len([l for l in logs if not l.success]),
        'success_rate': round((len([l for l in logs if l.success]) / len(logs) * 100), 2) if logs else 100
    }

def _analyze_processing_logs(logs):
    processing_logs = [l for l in logs if l.action_type in ['CREATE', 'UPDATE', 'DELETE']]
    return {
        'total_processing_events': len(processing_logs),
        'data_modifications': len(processing_logs),
        'integrity_violations': len([l for l in processing_logs if not l.success])
    }

def _analyze_confidentiality_logs(logs):
    sensitive_logs = [l for l in logs if l.sensitive_data]
    return {
        'sensitive_data_accesses': len(sensitive_logs),
        'unauthorized_access_attempts': len([l for l in sensitive_logs if not l.success]),
        'encryption_events': len([l for l in logs if 'encrypt' in l.action.lower()])
    }

def _analyze_privacy_logs(logs):
    return {
        'pii_access_events': len([l for l in logs if l.sensitive_data]),
        'consent_events': len([l for l in logs if 'consent' in l.action.lower()]),
        'data_deletion_events': len([l for l in logs if l.action_type == 'DELETE' and l.sensitive_data])
    }

def _count_action(logs, action_substring):
    return len([l for l in logs if action_substring in l.action.lower()])
