"""
Client Lifecycle Analytics Service - v6.10.0
Business logic for client acquisition, retention, LTV, and churn prediction
"""

import logging
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class ClientLifecycleService:
    """Service for client lifecycle analytics"""
    
    @classmethod
    def update_client_lifecycle(
        cls,
        coach_id: int,
        client_id: int
    ) -> 'ClientLifecycleMetric':
        """
        Update or create client lifecycle metrics
        
        Args:
            coach_id: Coach ID
            client_id: Client ID
            
        Returns:
            ClientLifecycleMetric instance
        """
        from app.models.business_intelligence_models import ClientLifecycleMetric
        from app.models.marketplace_models import Booking
        from app import db
        
        # Get all bookings for this client
        bookings = Booking.query.filter_by(
            coach_id=coach_id,
            client_id=client_id
        ).order_by(Booking.created_at).all()
        
        if not bookings:
            return None
        
        # Get or create lifecycle metric
        metric = ClientLifecycleMetric.query.filter_by(
            coach_id=coach_id,
            client_id=client_id
        ).first()
        
        if not metric:
            metric = ClientLifecycleMetric(
                coach_id=coach_id,
                client_id=client_id,
                acquisition_date=bookings[0].created_at.date()
            )
            db.session.add(metric)
        
        # Update engagement metrics
        metric.first_booking_date = bookings[0].created_at.date()
        metric.last_booking_date = bookings[-1].created_at.date()
        metric.total_bookings = len(bookings)
        metric.total_sessions_completed = sum(1 for b in bookings if b.status == 'completed')
        
        # Calculate revenue
        completed_bookings = [b for b in bookings if b.payment_status == 'completed']
        metric.total_revenue = sum(b.price for b in completed_bookings)
        metric.avg_booking_value = metric.total_revenue / len(completed_bookings) if completed_bookings else 0
        metric.lifetime_value = metric.total_revenue
        
        # Calculate days active
        if metric.first_booking_date:
            last_date = metric.churn_date or date.today()
            metric.days_active = (last_date - metric.first_booking_date).days
        
        # Predict churn risk
        metric.churn_risk_score = cls._calculate_churn_risk(bookings)
        
        # Predict LTV
        metric.predicted_ltv = cls._predict_ltv(metric, bookings)
        
        # Check if churned (no booking in 90 days)
        if metric.last_booking_date:
            days_since_last = (date.today() - metric.last_booking_date).days
            if days_since_last > 90 and metric.is_active:
                metric.is_active = False
                metric.churn_date = metric.last_booking_date + timedelta(days=90)
                metric.churn_reason = 'inactivity_90_days'
        
        db.session.commit()
        
        logger.info(f"Updated lifecycle metrics for client {client_id}")
        return metric
    
    @classmethod
    def _calculate_churn_risk(cls, bookings: List['Booking']) -> float:
        """
        Calculate churn risk score (0-1)
        
        Simple heuristic model based on:
        - Days since last booking
        - Booking frequency
        - Cancellation rate
        """
        if not bookings:
            return 1.0
        
        last_booking = bookings[-1]
        days_since_last = (datetime.utcnow() - last_booking.created_at).days
        
        # Calculate average days between bookings
        if len(bookings) > 1:
            booking_dates = [b.created_at for b in bookings]
            intervals = [(booking_dates[i+1] - booking_dates[i]).days 
                        for i in range(len(booking_dates)-1)]
            avg_interval = sum(intervals) / len(intervals)
        else:
            avg_interval = 30  # Assume monthly
        
        # Risk increases if past expected booking time
        if days_since_last > avg_interval * 2:
            recency_risk = min(1.0, days_since_last / (avg_interval * 3))
        else:
            recency_risk = 0.2
        
        # Cancellation rate risk
        cancelled = sum(1 for b in bookings if b.status == 'cancelled')
        cancellation_rate = cancelled / len(bookings)
        cancellation_risk = cancellation_rate
        
        # Combined risk (weighted average)
        churn_risk = (recency_risk * 0.7) + (cancellation_risk * 0.3)
        
        return round(churn_risk, 2)
    
    @classmethod
    def _predict_ltv(cls, metric: 'ClientLifecycleMetric', bookings: List['Booking']) -> float:
        """
        Predict future lifetime value
        
        Simple prediction based on:
        - Current LTV
        - Booking frequency
        - Average booking value
        - Time as client
        """
        if metric.days_active == 0 or not bookings:
            return metric.lifetime_value
        
        # Calculate monthly booking rate
        months_active = max(1, metric.days_active / 30)
        bookings_per_month = len(bookings) / months_active
        
        # Assume client stays 12 more months (if low churn risk)
        if metric.churn_risk_score < 0.5:
            expected_months = 12
        elif metric.churn_risk_score < 0.7:
            expected_months = 6
        else:
            expected_months = 3
        
        # Predict future bookings
        predicted_future_bookings = bookings_per_month * expected_months
        predicted_future_revenue = predicted_future_bookings * metric.avg_booking_value
        
        predicted_ltv = metric.lifetime_value + predicted_future_revenue
        
        return round(predicted_ltv, 2)
    
    @classmethod
    def get_acquisition_funnel(
        cls,
        coach_id: int,
        start_date: date,
        end_date: date
    ) -> Dict:
        """
        Get client acquisition funnel metrics
        
        Returns:
            Dict with funnel stage metrics
        """
        from app.models.marketplace_models import User, Booking
        from app import db
        
        # Prospects (viewed profile)
        # This would require tracking profile views
        total_prospects = 100  # Placeholder
        
        # Leads (initiated contact)
        # Would track message opens
        total_leads = 50  # Placeholder
        
        # First bookings
        first_bookings = Booking.query.filter_by(coach_id=coach_id).filter(
            db.func.date(Booking.created_at) >= start_date,
            db.func.date(Booking.created_at) <= end_date
        ).all()
        
        first_time_clients = set()
        for booking in first_bookings:
            # Check if first booking ever
            earlier = Booking.query.filter_by(
                coach_id=coach_id,
                client_id=booking.client_id
            ).filter(
                Booking.created_at < booking.created_at
            ).first()
            
            if not earlier:
                first_time_clients.add(booking.client_id)
        
        # Repeat bookings
        repeat_clients = 0
        for client_id in first_time_clients:
            subsequent = Booking.query.filter_by(
                coach_id=coach_id,
                client_id=client_id
            ).filter(
                db.func.date(Booking.created_at) > start_date
            ).count()
            if subsequent > 1:
                repeat_clients += 1
        
        return {
            'prospects': total_prospects,
            'leads': total_leads,
            'first_bookings': len(first_time_clients),
            'repeat_clients': repeat_clients,
            'conversion_rates': {
                'prospect_to_lead': round((total_leads / total_prospects * 100), 1) if total_prospects > 0 else 0,
                'lead_to_booking': round((len(first_time_clients) / total_leads * 100), 1) if total_leads > 0 else 0,
                'first_to_repeat': round((repeat_clients / len(first_time_clients) * 100), 1) if first_time_clients else 0
            }
        }
    
    @classmethod
    def get_retention_metrics(
        cls,
        coach_id: int
    ) -> Dict:
        """Get overall retention metrics"""
        from app.models.business_intelligence_models import ClientLifecycleMetric
        
        all_clients = ClientLifecycleMetric.query.filter_by(
            coach_id=coach_id
        ).all()
        
        if not all_clients:
            return {
                'total_clients': 0,
                'active_clients': 0,
                'churned_clients': 0,
                'retention_rate': 0,
                'avg_lifetime_days': 0,
                'avg_ltv': 0
            }
        
        active = [c for c in all_clients if c.is_active]
        churned = [c for c in all_clients if not c.is_active]
        
        retention_rate = (len(active) / len(all_clients) * 100) if all_clients else 0
        avg_lifetime = sum(c.days_active for c in all_clients) / len(all_clients)
        avg_ltv = sum(c.lifetime_value for c in all_clients) / len(all_clients)
        
        return {
            'total_clients': len(all_clients),
            'active_clients': len(active),
            'churned_clients': len(churned),
            'retention_rate': round(retention_rate, 1),
            'avg_lifetime_days': round(avg_lifetime, 0),
            'avg_ltv': round(avg_ltv, 2)
        }
    
    @classmethod
    def get_high_risk_clients(
        cls,
        coach_id: int,
        risk_threshold: float = 0.7
    ) -> List[Dict]:
        """Get clients at high risk of churning"""
        from app.models.business_intelligence_models import ClientLifecycleMetric
        from app.models.marketplace_models import User
        
        high_risk = ClientLifecycleMetric.query.filter_by(
            coach_id=coach_id,
            is_active=True
        ).filter(
            ClientLifecycleMetric.churn_risk_score >= risk_threshold
        ).order_by(
            ClientLifecycleMetric.churn_risk_score.desc()
        ).all()
        
        results = []
        for metric in high_risk:
            client = User.query.get(metric.client_id)
            if client:
                days_since_last = (date.today() - metric.last_booking_date).days if metric.last_booking_date else 999
                results.append({
                    'client_id': metric.client_id,
                    'client_name': client.full_name,
                    'churn_risk': metric.churn_risk_score,
                    'days_since_last_booking': days_since_last,
                    'total_revenue': metric.total_revenue,
                    'predicted_ltv': metric.predicted_ltv,
                    'last_booking_date': metric.last_booking_date.isoformat() if metric.last_booking_date else None
                })
        
        return results
