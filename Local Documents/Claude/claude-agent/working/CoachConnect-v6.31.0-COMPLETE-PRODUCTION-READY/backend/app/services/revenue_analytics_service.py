"""
Revenue Analytics Service - v6.10.0
Business logic for revenue tracking, metrics, and financial dashboards
"""

import logging
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional
from collections import defaultdict

logger = logging.getLogger(__name__)


class RevenueAnalyticsService:
    """Service for revenue analytics and financial metrics"""
    
    @classmethod
    def calculate_daily_metrics(
        cls,
        coach_id: int,
        metric_date: date
    ) -> 'RevenueMetric':
        """
        Calculate revenue metrics for a specific day
        
        Args:
            coach_id: Coach ID
            metric_date: Date to calculate metrics for
            
        Returns:
            RevenueMetric instance
        """
        from app.models.business_intelligence_models import RevenueMetric
        from app.models.marketplace_models import Booking, Payment
        from app import db
        
        # Get all bookings for the day
        bookings = Booking.query.filter_by(coach_id=coach_id).filter(
            db.func.date(Booking.created_at) == metric_date
        ).all()
        
        # Calculate metrics
        gross_revenue = sum(b.price for b in bookings if b.payment_status == 'completed')
        platform_fees = gross_revenue * 0.15  # 15% platform fee
        payment_processing_fees = gross_revenue * 0.029  # 2.9% processing
        refunds = sum(b.price for b in bookings if b.payment_status == 'refunded')
        net_revenue = gross_revenue - platform_fees - payment_processing_fees - refunds
        
        total_bookings = len(bookings)
        completed = sum(1 for b in bookings if b.status == 'completed')
        cancelled = sum(1 for b in bookings if b.status == 'cancelled')
        avg_booking_value = gross_revenue / total_bookings if total_bookings > 0 else 0
        
        # Client metrics
        client_ids = set(b.client_id for b in bookings)
        # Check if first booking
        new_clients = 0
        returning_clients = 0
        for client_id in client_ids:
            first_booking = Booking.query.filter_by(
                coach_id=coach_id,
                client_id=client_id
            ).order_by(Booking.created_at).first()
            
            if first_booking and first_booking.created_at.date() == metric_date:
                new_clients += 1
            else:
                returning_clients += 1
        
        # Check for existing metric
        metric = RevenueMetric.query.filter_by(
            coach_id=coach_id,
            metric_date=metric_date,
            period_type='daily'
        ).first()
        
        if metric:
            # Update existing
            metric.gross_revenue = gross_revenue
            metric.net_revenue = net_revenue
            metric.platform_fees = platform_fees
            metric.payment_processing_fees = payment_processing_fees
            metric.refunds = refunds
            metric.total_bookings = total_bookings
            metric.completed_bookings = completed
            metric.cancelled_bookings = cancelled
            metric.avg_booking_value = avg_booking_value
            metric.new_clients = new_clients
            metric.returning_clients = returning_clients
            metric.active_clients = len(client_ids)
            metric.calculated_at = datetime.utcnow()
        else:
            # Create new
            metric = RevenueMetric(
                coach_id=coach_id,
                metric_date=metric_date,
                period_type='daily',
                gross_revenue=gross_revenue,
                net_revenue=net_revenue,
                platform_fees=platform_fees,
                payment_processing_fees=payment_processing_fees,
                refunds=refunds,
                total_bookings=total_bookings,
                completed_bookings=completed,
                cancelled_bookings=cancelled,
                avg_booking_value=avg_booking_value,
                new_clients=new_clients,
                returning_clients=returning_clients,
                active_clients=len(client_ids)
            )
            db.session.add(metric)
        
        db.session.commit()
        
        logger.info(f"Calculated daily metrics for coach {coach_id} on {metric_date}")
        return metric
    
    @classmethod
    def get_revenue_dashboard(
        cls,
        coach_id: int,
        start_date: date,
        end_date: date
    ) -> Dict:
        """
        Get comprehensive revenue dashboard data
        
        Args:
            coach_id: Coach ID
            start_date: Start of period
            end_date: End of period
            
        Returns:
            Dict with dashboard metrics and charts
        """
        from app.models.business_intelligence_models import RevenueMetric
        
        metrics = RevenueMetric.query.filter_by(
            coach_id=coach_id,
            period_type='daily'
        ).filter(
            RevenueMetric.metric_date >= start_date,
            RevenueMetric.metric_date <= end_date
        ).order_by(RevenueMetric.metric_date).all()
        
        if not metrics:
            return cls._empty_dashboard()
        
        # Calculate totals
        total_gross = sum(m.gross_revenue for m in metrics)
        total_net = sum(m.net_revenue for m in metrics)
        total_bookings = sum(m.total_bookings for m in metrics)
        total_completed = sum(m.completed_bookings for m in metrics)
        
        # Calculate averages
        avg_daily_revenue = total_gross / len(metrics) if metrics else 0
        completion_rate = (total_completed / total_bookings * 100) if total_bookings > 0 else 0
        
        # Revenue trend
        revenue_trend = [
            {
                'date': m.metric_date.isoformat(),
                'gross': m.gross_revenue,
                'net': m.net_revenue
            }
            for m in metrics
        ]
        
        # Booking trend
        booking_trend = [
            {
                'date': m.metric_date.isoformat(),
                'total': m.total_bookings,
                'completed': m.completed_bookings,
                'cancelled': m.cancelled_bookings
            }
            for m in metrics
        ]
        
        # Client acquisition
        client_acquisition = [
            {
                'date': m.metric_date.isoformat(),
                'new': m.new_clients,
                'returning': m.returning_clients
            }
            for m in metrics
        ]
        
        # Calculate previous period for comparison
        period_days = (end_date - start_date).days + 1
        prev_start = start_date - timedelta(days=period_days)
        prev_end = start_date - timedelta(days=1)
        
        prev_metrics = RevenueMetric.query.filter_by(
            coach_id=coach_id,
            period_type='daily'
        ).filter(
            RevenueMetric.metric_date >= prev_start,
            RevenueMetric.metric_date <= prev_end
        ).all()
        
        prev_revenue = sum(m.gross_revenue for m in prev_metrics) if prev_metrics else 0
        revenue_change = ((total_gross - prev_revenue) / prev_revenue * 100) if prev_revenue > 0 else 0
        
        return {
            'summary': {
                'gross_revenue': round(total_gross, 2),
                'net_revenue': round(total_net, 2),
                'total_bookings': total_bookings,
                'completion_rate': round(completion_rate, 1),
                'avg_daily_revenue': round(avg_daily_revenue, 2),
                'revenue_change': round(revenue_change, 1)
            },
            'charts': {
                'revenue_trend': revenue_trend,
                'booking_trend': booking_trend,
                'client_acquisition': client_acquisition
            },
            'period': {
                'start': start_date.isoformat(),
                'end': end_date.isoformat(),
                'days': period_days
            }
        }
    
    @classmethod
    def _empty_dashboard(cls) -> Dict:
        """Return empty dashboard structure"""
        return {
            'summary': {
                'gross_revenue': 0,
                'net_revenue': 0,
                'total_bookings': 0,
                'completion_rate': 0,
                'avg_daily_revenue': 0,
                'revenue_change': 0
            },
            'charts': {
                'revenue_trend': [],
                'booking_trend': [],
                'client_acquisition': []
            }
        }
    
    @classmethod
    def get_revenue_by_specialty(cls, coach_id: int, start_date: date, end_date: date) -> List[Dict]:
        """Get revenue breakdown by coaching specialty"""
        from app.models.marketplace_models import Booking
        from app import db
        
        bookings = Booking.query.filter_by(coach_id=coach_id).filter(
            db.func.date(Booking.created_at) >= start_date,
            db.func.date(Booking.created_at) <= end_date,
            Booking.payment_status == 'completed'
        ).all()
        
        by_specialty = defaultdict(lambda: {'bookings': 0, 'revenue': 0})
        for booking in bookings:
            specialty = booking.specialty or 'General'
            by_specialty[specialty]['bookings'] += 1
            by_specialty[specialty]['revenue'] += booking.price
        
        return [
            {
                'specialty': specialty,
                'bookings': data['bookings'],
                'revenue': round(data['revenue'], 2),
                'avg_value': round(data['revenue'] / data['bookings'], 2) if data['bookings'] > 0 else 0
            }
            for specialty, data in by_specialty.items()
        ]
    
    @classmethod
    def get_top_clients_by_revenue(cls, coach_id: int, start_date: date, end_date: date, limit: int = 10) -> List[Dict]:
        """Get top paying clients"""
        from app.models.marketplace_models import Booking, User
        from app import db
        
        # Query with aggregation
        results = db.session.query(
            Booking.client_id,
            db.func.sum(Booking.price).label('total_revenue'),
            db.func.count(Booking.id).label('booking_count')
        ).filter(
            Booking.coach_id == coach_id,
            db.func.date(Booking.created_at) >= start_date,
            db.func.date(Booking.created_at) <= end_date,
            Booking.payment_status == 'completed'
        ).group_by(Booking.client_id).order_by(
            db.desc('total_revenue')
        ).limit(limit).all()
        
        top_clients = []
        for client_id, revenue, bookings in results:
            client = User.query.get(client_id)
            if client:
                top_clients.append({
                    'client_id': client_id,
                    'client_name': client.full_name,
                    'total_revenue': round(revenue, 2),
                    'bookings': bookings,
                    'avg_booking_value': round(revenue / bookings, 2) if bookings > 0 else 0
                })
        
        return top_clients
