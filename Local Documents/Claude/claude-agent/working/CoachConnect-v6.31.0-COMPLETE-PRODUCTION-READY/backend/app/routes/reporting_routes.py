"""
Reporting & Forecasting API Routes - v6.10.0
Endpoints for automated reports, cohort analysis, forecasting, and KPI tracking
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import date, datetime, timedelta

from app.models.marketplace_models import db, User
from app.models.reporting_cohort_models import AutomatedReport, Cohort, KPITarget
from app.services.advanced_analytics_service import ForecastingService, CohortAnalysisService

reporting_bp = Blueprint('reporting', __name__, url_prefix='/api/v1/reporting')


# Automated Reports

@reporting_bp.route('/reports/create', methods=['POST'])
@jwt_required()
def create_automated_report():
    """Create automated report schedule"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        report = AutomatedReport(
            coach_id=current_user_id,
            name=data.get('name'),
            report_type=data.get('report_type'),
            description=data.get('description'),
            frequency=data.get('frequency', 'weekly'),
            metrics=data.get('metrics', []),
            email_enabled=data.get('email_enabled', True),
            email_recipients=data.get('email_recipients', [])
        )
        
        db.session.add(report)
        db.session.commit()
        
        return jsonify({'success': True, 'data': report.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error creating report: {str(e)}")
        return jsonify({'error': 'Failed to create report'}), 500


@reporting_bp.route('/reports/my-reports', methods=['GET'])
@jwt_required()
def get_my_reports():
    """Get user's automated reports"""
    try:
        current_user_id = get_jwt_identity()
        
        reports = AutomatedReport.query.filter_by(
            coach_id=current_user_id
        ).order_by(AutomatedReport.created_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [r.to_dict() for r in reports]
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting reports: {str(e)}")
        return jsonify({'error': 'Failed to get reports'}), 500


@reporting_bp.route('/reports/<int:report_id>', methods=['PUT'])
@jwt_required()
def update_report(report_id):
    """Update automated report"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        report = AutomatedReport.query.get(report_id)
        if not report or report.coach_id != current_user_id:
            return jsonify({'error': 'Report not found'}), 404
        
        # Update fields
        if 'name' in data:
            report.name = data['name']
        if 'frequency' in data:
            report.frequency = data['frequency']
        if 'metrics' in data:
            report.metrics = data['metrics']
        if 'email_enabled' in data:
            report.email_enabled = data['email_enabled']
        if 'is_active' in data:
            report.is_active = data['is_active']
        
        db.session.commit()
        
        return jsonify({'success': True, 'data': report.to_dict()}), 200
    except Exception as e:
        current_app.logger.error(f"Error updating report: {str(e)}")
        return jsonify({'error': 'Failed to update report'}), 500


# Forecasting

@reporting_bp.route('/forecast/revenue', methods=['POST'])
@jwt_required()
def generate_revenue_forecast():
    """Generate revenue forecast"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json() or {}
        
        forecast_date = date.today() + timedelta(days=30)
        if data.get('forecast_date'):
            forecast_date = date.fromisoformat(data['forecast_date'])
        
        forecast = ForecastingService.generate_forecast(
            coach_id=current_user_id,
            forecast_date=forecast_date,
            forecast_period=data.get('period', 'month')
        )
        
        if not forecast:
            return jsonify({'error': 'Insufficient historical data'}), 400
        
        return jsonify({'success': True, 'data': forecast.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error generating forecast: {str(e)}")
        return jsonify({'error': 'Failed to generate forecast'}), 500


@reporting_bp.route('/forecast/list', methods=['GET'])
@jwt_required()
def list_forecasts():
    """List revenue forecasts"""
    try:
        current_user_id = get_jwt_identity()
        
        from app.models.business_intelligence_models import RevenueForecast
        
        forecasts = RevenueForecast.query.filter_by(
            coach_id=current_user_id
        ).order_by(RevenueForecast.forecast_date.desc()).limit(12).all()
        
        return jsonify({
            'success': True,
            'data': [f.to_dict() for f in forecasts]
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error listing forecasts: {str(e)}")
        return jsonify({'error': 'Failed to list forecasts'}), 500


# Cohort Analysis

@reporting_bp.route('/cohorts/create', methods=['POST'])
@jwt_required()
def create_cohort():
    """Create client cohort"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        period_start = date.fromisoformat(data.get('period_start'))
        period_end = date.fromisoformat(data.get('period_end'))
        
        cohort = CohortAnalysisService.create_cohort(
            coach_id=current_user_id,
            name=data.get('name'),
            period_start=period_start,
            period_end=period_end,
            cohort_type=data.get('cohort_type', 'acquisition')
        )
        
        return jsonify({'success': True, 'data': cohort.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error creating cohort: {str(e)}")
        return jsonify({'error': 'Failed to create cohort'}), 500


@reporting_bp.route('/cohorts/my-cohorts', methods=['GET'])
@jwt_required()
def get_my_cohorts():
    """Get user's cohorts"""
    try:
        current_user_id = get_jwt_identity()
        
        cohorts = Cohort.query.filter_by(
            coach_id=current_user_id
        ).order_by(Cohort.period_start.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [c.to_dict() for c in cohorts]
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting cohorts: {str(e)}")
        return jsonify({'error': 'Failed to get cohorts'}), 500


@reporting_bp.route('/cohorts/<int:cohort_id>', methods=['GET'])
@jwt_required()
def get_cohort(cohort_id):
    """Get cohort with retention data"""
    try:
        current_user_id = get_jwt_identity()
        
        cohort = Cohort.query.get(cohort_id)
        if not cohort or cohort.coach_id != current_user_id:
            return jsonify({'error': 'Cohort not found'}), 404
        
        return jsonify({'success': True, 'data': cohort.to_dict()}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting cohort: {str(e)}")
        return jsonify({'error': 'Failed to get cohort'}), 500


# KPI Tracking

@reporting_bp.route('/kpi/create', methods=['POST'])
@jwt_required()
def create_kpi_target():
    """Create KPI target"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        start_date = date.fromisoformat(data.get('start_date'))
        end_date = date.fromisoformat(data.get('end_date'))
        
        kpi = KPITarget(
            coach_id=current_user_id,
            kpi_name=data.get('kpi_name'),
            kpi_type=data.get('kpi_type'),
            description=data.get('description'),
            target_value=data.get('target_value'),
            unit=data.get('unit'),
            period_type=data.get('period_type', 'monthly'),
            start_date=start_date,
            end_date=end_date
        )
        
        db.session.add(kpi)
        db.session.commit()
        
        return jsonify({'success': True, 'data': kpi.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error creating KPI: {str(e)}")
        return jsonify({'error': 'Failed to create KPI'}), 500


@reporting_bp.route('/kpi/my-kpis', methods=['GET'])
@jwt_required()
def get_my_kpis():
    """Get user's KPI targets"""
    try:
        current_user_id = get_jwt_identity()
        
        kpis = KPITarget.query.filter_by(
            coach_id=current_user_id
        ).order_by(KPITarget.created_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [k.to_dict() for k in kpis]
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting KPIs: {str(e)}")
        return jsonify({'error': 'Failed to get KPIs'}), 500


@reporting_bp.route('/kpi/<int:kpi_id>/update-progress', methods=['POST'])
@jwt_required()
def update_kpi_progress(kpi_id):
    """Update KPI progress"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        kpi = KPITarget.query.get(kpi_id)
        if not kpi or kpi.coach_id != current_user_id:
            return jsonify({'error': 'KPI not found'}), 404
        
        kpi.current_value = data.get('current_value')
        kpi.progress_percentage = (kpi.current_value / kpi.target_value * 100) if kpi.target_value > 0 else 0
        
        if kpi.progress_percentage >= 100 and not kpi.is_achieved:
            kpi.is_achieved = True
            kpi.achieved_at = datetime.utcnow()
        
        db.session.commit()
        
        return jsonify({'success': True, 'data': kpi.to_dict()}), 200
    except Exception as e:
        current_app.logger.error(f"Error updating KPI: {str(e)}")
        return jsonify({'error': 'Failed to update KPI'}), 500
