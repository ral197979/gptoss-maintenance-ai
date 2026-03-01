"""
Report Routes - Content Reporting
CoachConnect v6.0.0

Handles reporting of inappropriate content
"""

from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
from app import db
from app.models.marketplace_models import User
from app.models.marketplace_models import Listing
from app.models.report import Report
from datetime import datetime

reports_bp = Blueprint('reports', __name__, url_prefix='/api/reports')


@reports_bp.route('', methods=['POST'])
@jwt_required()
def create_report():
    """Create a new report"""
    try:
        user_id = get_jwt_identity()
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['report_type', 'reason', 'description']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'{field} is required'}), 400
        
        report_type = data['report_type']
        
        # Validate report type
        valid_types = ['listing', 'user', 'message', 'review']
        if report_type not in valid_types:
            return jsonify({'error': f'Invalid report_type. Must be one of: {", ".join(valid_types)}'}), 400
        
        # Validate reason
        valid_reasons = ['spam', 'inappropriate', 'scam', 'offensive', 'fake', 'misleading', 'other']
        if data['reason'] not in valid_reasons:
            return jsonify({'error': f'Invalid reason. Must be one of: {", ".join(valid_reasons)}'}), 400
        
        # Check if reporting an existing entity
        if report_type == 'listing':
            if 'listing_id' not in data:
                return jsonify({'error': 'listing_id is required for listing reports'}), 400
            
            listing = Listing.query.get(data['listing_id'])
            if not listing:
                return jsonify({'error': 'Listing not found'}), 404
        
        elif report_type == 'user':
            if 'reported_user_id' not in data:
                return jsonify({'error': 'reported_user_id is required for user reports'}), 400
            
            user = User.query.get(data['reported_user_id'])
            if not user:
                return jsonify({'error': 'User not found'}), 404
        
        # Create report
        report = Report(
            reporter_id=user_id,
            report_type=report_type,
            listing_id=data.get('listing_id'),
            reported_user_id=data.get('reported_user_id'),
            message_id=data.get('message_id'),
            review_id=data.get('review_id'),
            reason=data['reason'],
            description=data['description'],
            evidence_urls=data.get('evidence_urls', []),
            status='pending'
        )
        
        db.session.add(report)
        db.session.commit()
        
        # Send notification to admins (implement notification service)
        # notify_admins_of_new_report(report)
        
        return jsonify({
            'message': 'Report submitted successfully. Our team will review it shortly.',
            'report': report.to_dict()
        }), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@reports_bp.route('', methods=['GET'])
@jwt_required()
def get_reports():
    """Get reports (user's own reports or all if admin)"""
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 20, type=int)
        status = request.args.get('status')
        
        # Build query
        if user.role == 'admin':
            # Admins can see all reports
            query = Report.query
        else:
            # Regular users can only see their own reports
            query = Report.query.filter_by(reporter_id=user_id)
        
        if status:
            query = query.filter_by(status=status)
        
        reports_paginated = query.order_by(Report.created_at.desc()).paginate(
            page=page,
            per_page=per_page,
            error_out=False
        )
        
        reports_data = [report.to_dict() for report in reports_paginated.items]
        
        return jsonify({
            'reports': reports_data,
            'total': reports_paginated.total,
            'pages': reports_paginated.pages,
            'current_page': page
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@reports_bp.route('/<int:report_id>', methods=['GET'])
@jwt_required()
def get_report(report_id):
    """Get a specific report"""
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        report = Report.query.get(report_id)
        if not report:
            return jsonify({'error': 'Report not found'}), 404
        
        # Check permissions
        if user.role != 'admin' and report.reporter_id != user_id:
            return jsonify({'error': 'Unauthorized'}), 403
        
        return jsonify(report.to_dict()), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@reports_bp.route('/<int:report_id>/resolve', methods=['POST'])
@jwt_required()
def resolve_report(report_id):
    """Resolve a report (admin only)"""
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        if user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403
        
        report = Report.query.get(report_id)
        if not report:
            return jsonify({'error': 'Report not found'}), 404
        
        data = request.get_json()
        
        # Update report
        report.status = 'resolved'
        report.resolution = data.get('resolution', '')
        report.action_taken = data.get('action_taken', 'no_action')
        report.resolved_by = user_id
        report.resolved_at = datetime.utcnow()
        
        # Take action based on action_taken
        if report.action_taken == 'content_removed' and report.listing_id:
            listing = Listing.query.get(report.listing_id)
            if listing:
                listing.is_deleted = True
                listing.deleted_at = datetime.utcnow()
        
        elif report.action_taken == 'user_suspended' and report.reported_user_id:
            reported_user = User.query.get(report.reported_user_id)
            if reported_user:
                reported_user.is_suspended = True
                reported_user.suspended_at = datetime.utcnow()
        
        db.session.commit()
        
        # Notify reporter of resolution
        # notify_reporter_of_resolution(report)
        
        return jsonify({
            'message': 'Report resolved successfully',
            'report': report.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@reports_bp.route('/<int:report_id>/dismiss', methods=['POST'])
@jwt_required()
def dismiss_report(report_id):
    """Dismiss a report (admin only)"""
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        if user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403
        
        report = Report.query.get(report_id)
        if not report:
            return jsonify({'error': 'Report not found'}), 404
        
        data = request.get_json()
        
        report.status = 'dismissed'
        report.resolution = data.get('resolution', 'Report reviewed and dismissed')
        report.resolved_by = user_id
        report.resolved_at = datetime.utcnow()
        
        db.session.commit()
        
        return jsonify({
            'message': 'Report dismissed',
            'report': report.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@reports_bp.route('/stats', methods=['GET'])
@jwt_required()
def get_reports_stats():
    """Get report statistics (admin only)"""
    try:
        user_id = get_jwt_identity()
        user = User.query.get(user_id)
        
        if user.role != 'admin':
            return jsonify({'error': 'Admin access required'}), 403
        
        total_reports = Report.query.count()
        pending_reports = Report.query.filter_by(status='pending').count()
        under_review = Report.query.filter_by(status='under_review').count()
        resolved_reports = Report.query.filter_by(status='resolved').count()
        dismissed_reports = Report.query.filter_by(status='dismissed').count()
        
        # Get reports by type
        reports_by_type = {}
        for report_type in ['listing', 'user', 'message', 'review']:
            count = Report.query.filter_by(report_type=report_type).count()
            reports_by_type[report_type] = count
        
        # Get reports by reason
        reports_by_reason = {}
        for reason in ['spam', 'inappropriate', 'scam', 'offensive', 'fake', 'misleading', 'other']:
            count = Report.query.filter_by(reason=reason).count()
            reports_by_reason[reason] = count
        
        return jsonify({
            'total_reports': total_reports,
            'pending': pending_reports,
            'under_review': under_review,
            'resolved': resolved_reports,
            'dismissed': dismissed_reports,
            'by_type': reports_by_type,
            'by_reason': reports_by_reason
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
