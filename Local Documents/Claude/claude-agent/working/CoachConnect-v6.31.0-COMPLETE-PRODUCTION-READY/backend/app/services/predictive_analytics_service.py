"""
Predictive Analytics Service - v6.7.0
Forecast booking trends, detect churn risk, predict revenue
"""

import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


class PredictiveAnalyticsEngine:
    """
    Predictive analytics for business intelligence
    - Booking volume forecasting
    - Revenue predictions
    - Churn risk detection
    - No-show probability
    """
    
    def __init__(self):
        self.forecast_cache = {}
    
    def forecast_bookings(
        self,
        coach_id: int,
        days_ahead: int = 30,
        db_session = None
    ) -> Dict:
        """
        Forecast booking volume for next N days
        
        Args:
            coach_id: Coach ID
            days_ahead: Days to forecast
            db_session: Database session
            
        Returns:
            Forecast with confidence intervals
        """
        from app.models.marketplace_models import Booking
        
        # Get historical data (last 90 days)
        cutoff = datetime.utcnow() - timedelta(days=90)
        historical_bookings = Booking.query.filter(
            Booking.coach_id == coach_id,
            Booking.created_at >= cutoff
        ).all()
        
        if len(historical_bookings) < 10:
            return {
                'error': 'Insufficient historical data',
                'min_required': 10,
                'available': len(historical_bookings)
            }
        
        # Group by day
        daily_counts = defaultdict(int)
        for booking in historical_bookings:
            date_key = booking.created_at.date()
            daily_counts[date_key] += 1
        
        # Calculate statistics
        counts = list(daily_counts.values())
        avg_daily = np.mean(counts)
        std_daily = np.std(counts)
        
        # Detect trend
        dates = sorted(daily_counts.keys())
        x = np.arange(len(dates))
        y = [daily_counts[d] for d in dates]
        
        # Simple linear regression for trend
        if len(x) > 1:
            slope = np.polyfit(x, y, 1)[0]
        else:
            slope = 0
        
        # Detect weekly pattern
        day_of_week_avg = self._calculate_weekly_pattern(historical_bookings)
        
        # Generate forecast
        forecasts = []
        today = datetime.utcnow().date()
        
        for day in range(days_ahead):
            forecast_date = today + timedelta(days=day)
            day_of_week = forecast_date.weekday()
            
            # Base forecast (trend + seasonal)
            base_forecast = avg_daily + (slope * (len(dates) + day))
            
            # Adjust for day of week
            dow_multiplier = day_of_week_avg.get(day_of_week, 1.0) / avg_daily if avg_daily > 0 else 1.0
            forecast_value = base_forecast * dow_multiplier
            
            # Confidence intervals (95%)
            lower_bound = max(0, forecast_value - (1.96 * std_daily))
            upper_bound = forecast_value + (1.96 * std_daily)
            
            forecasts.append({
                'date': forecast_date.isoformat(),
                'day_of_week': forecast_date.strftime('%A'),
                'forecast': round(forecast_value, 1),
                'lower_bound': round(lower_bound, 1),
                'upper_bound': round(upper_bound, 1)
            })
        
        # Calculate total forecast
        total_forecast = sum(f['forecast'] for f in forecasts)
        
        return {
            'coach_id': coach_id,
            'period': {
                'start': today.isoformat(),
                'end': (today + timedelta(days=days_ahead)).isoformat(),
                'days': days_ahead
            },
            'historical_stats': {
                'avg_daily_bookings': round(avg_daily, 2),
                'std_daily_bookings': round(std_daily, 2),
                'trend': 'increasing' if slope > 0.05 else 'decreasing' if slope < -0.05 else 'stable',
                'trend_slope': round(slope, 3),
                'data_points': len(historical_bookings)
            },
            'forecast': {
                'total_bookings': round(total_forecast, 0),
                'daily_forecasts': forecasts,
                'confidence_level': 0.95
            },
            'weekly_pattern': day_of_week_avg
        }
    
    def predict_revenue(
        self,
        coach_id: int,
        days_ahead: int = 30,
        db_session = None
    ) -> Dict:
        """
        Predict revenue for next N days
        
        Combines booking forecast with pricing data
        """
        from app.models.marketplace_models import User, Booking
        
        coach = User.query.get(coach_id)
        if not coach:
            return {'error': 'Coach not found'}
        
        hourly_rate = float(coach.hourly_rate) if coach.hourly_rate else 100.0
        
        # Get booking forecast
        booking_forecast = self.forecast_bookings(coach_id, days_ahead, db_session)
        
        if 'error' in booking_forecast:
            return booking_forecast
        
        # Get historical session duration
        recent_bookings = Booking.query.filter(
            Booking.coach_id == coach_id,
            Booking.status == 'completed'
        ).limit(50).all()
        
        avg_duration = np.mean([b.duration for b in recent_bookings]) if recent_bookings else 60
        avg_duration_hours = avg_duration / 60
        
        # Calculate revenue forecast
        total_bookings = booking_forecast['forecast']['total_bookings']
        total_hours = total_bookings * avg_duration_hours
        total_revenue = total_hours * hourly_rate
        
        # Revenue by day
        daily_revenue = []
        for day_forecast in booking_forecast['forecast']['daily_forecasts']:
            day_bookings = day_forecast['forecast']
            day_hours = day_bookings * avg_duration_hours
            day_revenue = day_hours * hourly_rate
            
            daily_revenue.append({
                'date': day_forecast['date'],
                'bookings': day_forecast['forecast'],
                'hours': round(day_hours, 1),
                'revenue': round(day_revenue, 2),
                'lower_bound': round((day_forecast['lower_bound'] * avg_duration_hours * hourly_rate), 2),
                'upper_bound': round((day_forecast['upper_bound'] * avg_duration_hours * hourly_rate), 2)
            })
        
        # Calculate growth compared to last period
        past_revenue = self._calculate_past_revenue(coach_id, days_ahead, db_session)
        growth_rate = ((total_revenue - past_revenue) / past_revenue * 100) if past_revenue > 0 else 0
        
        return {
            'coach_id': coach_id,
            'period': booking_forecast['period'],
            'forecast': {
                'total_revenue': round(total_revenue, 2),
                'total_bookings': int(total_bookings),
                'total_hours': round(total_hours, 1),
                'avg_revenue_per_booking': round(total_revenue / total_bookings, 2) if total_bookings > 0 else 0,
                'daily_breakdown': daily_revenue
            },
            'assumptions': {
                'hourly_rate': hourly_rate,
                'avg_session_duration_minutes': round(avg_duration, 0)
            },
            'comparison': {
                'previous_period_revenue': round(past_revenue, 2),
                'growth_rate_percent': round(growth_rate, 2),
                'growth_trend': 'up' if growth_rate > 5 else 'down' if growth_rate < -5 else 'stable'
            }
        }
    
    def detect_churn_risk(
        self,
        client_id: int,
        coach_id: int = None,
        db_session = None
    ) -> Dict:
        """
        Detect client churn risk (likelihood of not rebooking)
        
        Returns risk score (0-100) with reasons
        """
        from app.models.marketplace_models import Booking, Review, User
        
        client = User.query.get(client_id)
        if not client:
            return {'error': 'Client not found'}
        
        # Get booking history
        query = Booking.query.filter_by(client_id=client_id)
        if coach_id:
            query = query.filter_by(coach_id=coach_id)
        
        bookings = query.order_by(Booking.created_at.desc()).all()
        
        if len(bookings) < 2:
            return {
                'client_id': client_id,
                'risk_score': 50,  # Neutral for new clients
                'risk_level': 'unknown',
                'reason': 'Insufficient booking history'
            }
        
        # Risk factors
        risk_factors = []
        risk_score = 0
        
        # 1. Time since last booking
        last_booking = bookings[0]
        days_since_last = (datetime.utcnow() - last_booking.created_at).days
        
        if days_since_last > 60:
            risk_score += 40
            risk_factors.append(f"Last booking was {days_since_last} days ago")
        elif days_since_last > 30:
            risk_score += 20
            risk_factors.append(f"{days_since_last} days since last booking")
        
        # 2. Decreasing booking frequency
        if len(bookings) >= 3:
            intervals = []
            for i in range(1, min(4, len(bookings))):
                delta = (bookings[i-1].created_at - bookings[i].created_at).days
                intervals.append(delta)
            
            if len(intervals) >= 2:
                recent_interval = np.mean(intervals[:2])
                earlier_interval = np.mean(intervals[2:]) if len(intervals) > 2 else recent_interval
                
                if recent_interval > earlier_interval * 1.5:
                    risk_score += 25
                    risk_factors.append("Booking frequency decreasing")
        
        # 3. Cancelled bookings
        cancelled = [b for b in bookings if b.status == 'cancelled']
        if cancelled:
            cancel_rate = len(cancelled) / len(bookings)
            if cancel_rate > 0.3:
                risk_score += 20
                risk_factors.append(f"{int(cancel_rate * 100)}% cancellation rate")
        
        # 4. Low ratings given
        reviews = Review.query.filter_by(user_id=client_id).all()
        if reviews:
            avg_rating = np.mean([r.rating for r in reviews])
            if avg_rating < 3.5:
                risk_score += 15
                risk_factors.append(f"Average rating given: {avg_rating:.1f}/5.0")
        
        # 5. No upcoming bookings
        upcoming = Booking.query.filter(
            Booking.client_id == client_id,
            Booking.status == 'confirmed',
            Booking.start_time > datetime.utcnow()
        ).count()
        
        if upcoming == 0:
            risk_score += 15
            risk_factors.append("No upcoming sessions scheduled")
        
        # Determine risk level
        if risk_score >= 75:
            risk_level = 'critical'
        elif risk_score >= 50:
            risk_level = 'high'
        elif risk_score >= 25:
            risk_level = 'medium'
        else:
            risk_level = 'low'
        
        # Recommendations
        recommendations = self._get_churn_recommendations(risk_level, risk_factors)
        
        return {
            'client_id': client_id,
            'coach_id': coach_id,
            'risk_score': min(risk_score, 100),
            'risk_level': risk_level,
            'risk_factors': risk_factors,
            'recommendations': recommendations,
            'client_metrics': {
                'total_bookings': len(bookings),
                'days_since_last_booking': days_since_last,
                'cancellation_rate': len(cancelled) / len(bookings) if bookings else 0,
                'upcoming_bookings': upcoming
            }
        }
    
    def predict_no_show(
        self,
        booking_id: int,
        db_session = None
    ) -> Dict:
        """
        Predict probability of client no-show for upcoming booking
        
        Returns probability (0-1) with confidence
        """
        from app.models.marketplace_models import Booking
        
        booking = Booking.query.get(booking_id)
        if not booking:
            return {'error': 'Booking not found'}
        
        if booking.status != 'confirmed':
            return {'error': 'Booking not confirmed'}
        
        # Get client's history
        past_bookings = Booking.query.filter(
            Booking.client_id == booking.client_id,
            Booking.id != booking_id,
            Booking.status.in_(['completed', 'no_show', 'cancelled'])
        ).all()
        
        if len(past_bookings) < 3:
            return {
                'booking_id': booking_id,
                'no_show_probability': 0.10,  # Default 10% for new clients
                'confidence': 'low',
                'reason': 'Limited history'
            }
        
        # Calculate factors
        no_show_rate = len([b for b in past_bookings if b.status == 'no_show']) / len(past_bookings)
        cancel_rate = len([b for b in past_bookings if b.status == 'cancelled']) / len(past_bookings)
        
        # Time factors
        hours_until = (booking.start_time - datetime.utcnow()).total_seconds() / 3600
        
        # Base probability from history
        base_prob = no_show_rate
        
        # Adjustments
        # Recent cancellations increase risk
        if cancel_rate > 0.2:
            base_prob += 0.1
        
        # Booking very far in future increases risk
        if hours_until > 7 * 24:  # More than week away
            base_prob += 0.05
        elif hours_until < 24:  # Less than day away
            base_prob -= 0.05  # More committed
        
        # First booking with coach increases risk
        coach_bookings = [b for b in past_bookings if b.coach_id == booking.coach_id]
        if len(coach_bookings) == 0:
            base_prob += 0.05
        
        probability = min(max(base_prob, 0.0), 1.0)
        
        # Confidence based on data
        confidence = 'high' if len(past_bookings) >= 10 else 'medium' if len(past_bookings) >= 5 else 'low'
        
        return {
            'booking_id': booking_id,
            'no_show_probability': round(probability, 3),
            'risk_level': 'high' if probability > 0.3 else 'medium' if probability > 0.15 else 'low',
            'confidence': confidence,
            'factors': {
                'historical_no_show_rate': round(no_show_rate, 3),
                'cancellation_rate': round(cancel_rate, 3),
                'hours_until_session': round(hours_until, 1),
                'first_time_with_coach': len(coach_bookings) == 0
            },
            'recommendations': [
                'Send reminder 24 hours before session',
                'Consider confirmation call if high risk'
            ] if probability > 0.3 else []
        }
    
    # Helper methods
    
    def _calculate_weekly_pattern(self, bookings: List) -> Dict:
        """Calculate average bookings by day of week"""
        day_counts = defaultdict(list)
        
        for booking in bookings:
            day_of_week = booking.created_at.weekday()
            day_counts[day_of_week].append(1)
        
        day_averages = {}
        for day in range(7):
            day_averages[day] = np.mean(day_counts[day]) if day in day_counts else 0
        
        return day_averages
    
    def _calculate_past_revenue(self, coach_id: int, days: int, db_session) -> float:
        """Calculate revenue for past N days"""
        from app.models.marketplace_models import Booking
        
        cutoff = datetime.utcnow() - timedelta(days=days)
        past_bookings = Booking.query.filter(
            Booking.coach_id == coach_id,
            Booking.status == 'completed',
            Booking.created_at >= cutoff
        ).all()
        
        return sum(float(b.total_price) for b in past_bookings if b.total_price)
    
    def _get_churn_recommendations(self, risk_level: str, factors: List[str]) -> List[str]:
        """Generate recommendations to prevent churn"""
        recommendations = []
        
        if risk_level in ['critical', 'high']:
            recommendations.append("Reach out personally to check in")
            recommendations.append("Offer special promotion or package deal")
            recommendations.append("Request feedback on sessions")
        
        if "No upcoming sessions" in str(factors):
            recommendations.append("Send booking reminder with available times")
        
        if "frequency decreasing" in str(factors).lower():
            recommendations.append("Suggest regular recurring schedule")
        
        if "rating" in str(factors).lower():
            recommendations.append("Address any concerns about session quality")
        
        if not recommendations:
            recommendations.append("Maintain regular communication")
            recommendations.append("Continue delivering quality service")
        
        return recommendations
