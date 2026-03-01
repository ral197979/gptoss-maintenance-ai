"""
Dynamic Pricing Optimization - AI Engine - v6.7.0
AI-suggested pricing based on demand, competition, seasonality
"""

import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


class DynamicPricingEngine:
    """
    AI-powered dynamic pricing optimization
    Analyzes market conditions and suggests optimal pricing
    """
    
    # Pricing factors and weights
    DEMAND_WEIGHT = 0.35
    COMPETITION_WEIGHT = 0.25
    QUALITY_WEIGHT = 0.20
    SEASONALITY_WEIGHT = 0.15
    TIME_WEIGHT = 0.05
    
    def __init__(self):
        self.market_cache = {}
        self.demand_forecasts = {}
    
    def suggest_price(
        self,
        coach_id: int,
        specialty: str,
        current_price: float,
        db_session
    ) -> Dict:
        """
        Suggest optimal price for a coach
        
        Args:
            coach_id: Coach ID
            specialty: Primary specialty
            current_price: Current hourly rate
            db_session: Database session
            
        Returns:
            Dict with suggested price and analysis
        """
        try:
            # Gather market data
            market_data = self._get_market_data(specialty, db_session)
            
            # Analyze demand
            demand_score = self._calculate_demand_score(coach_id, specialty, db_session)
            
            # Analyze competition
            competition_analysis = self._analyze_competition(
                coach_id, specialty, current_price, db_session
            )
            
            # Calculate quality premium
            quality_premium = self._calculate_quality_premium(coach_id, db_session)
            
            # Apply seasonality adjustment
            seasonality_factor = self._get_seasonality_factor(specialty)
            
            # Time-based adjustment (peak hours)
            time_factor = self._get_time_factor()
            
            # Calculate suggested price
            suggested_price = self._compute_optimal_price(
                base_price=market_data['median_price'],
                demand_score=demand_score,
                competition_position=competition_analysis['percentile'],
                quality_premium=quality_premium,
                seasonality=seasonality_factor,
                time_factor=time_factor
            )
            
            # Calculate price change
            price_change = ((suggested_price - current_price) / current_price * 100) if current_price > 0 else 0
            
            # Generate recommendation
            recommendation = self._generate_recommendation(
                current_price,
                suggested_price,
                price_change,
                demand_score,
                competition_analysis,
                quality_premium
            )
            
            return {
                'current_price': round(current_price, 2),
                'suggested_price': round(suggested_price, 2),
                'price_change_percent': round(price_change, 2),
                'confidence': self._calculate_confidence_score(market_data),
                'recommendation': recommendation,
                'analysis': {
                    'market': {
                        'min_price': market_data['min_price'],
                        'median_price': market_data['median_price'],
                        'max_price': market_data['max_price'],
                        'your_percentile': competition_analysis['percentile']
                    },
                    'demand': {
                        'score': round(demand_score, 2),
                        'trend': self._get_demand_trend(coach_id, db_session),
                        'forecast': self._forecast_demand(coach_id, specialty, db_session)
                    },
                    'competition': competition_analysis,
                    'quality_adjustment': {
                        'premium_percent': round(quality_premium * 100, 2),
                        'justification': self._explain_quality_premium(coach_id, db_session)
                    },
                    'seasonality': {
                        'factor': round(seasonality_factor, 3),
                        'current_season': self._get_current_season(specialty)
                    }
                },
                'pricing_tiers': self._suggest_pricing_tiers(suggested_price),
                'revenue_projection': self._project_revenue(coach_id, suggested_price, db_session)
            }
            
        except Exception as e:
            logger.error(f"Error suggesting price: {e}")
            return {
                'error': str(e),
                'current_price': current_price,
                'suggested_price': current_price
            }
    
    def _get_market_data(self, specialty: str, db_session) -> Dict:
        """Get market pricing data for specialty"""
        from app.models.marketplace_models import User
        
        # Check cache
        cache_key = f"market_{specialty}"
        if cache_key in self.market_cache:
            cached_data, cached_time = self.market_cache[cache_key]
            if datetime.utcnow() - cached_time < timedelta(hours=1):
                return cached_data
        
        # Query coaches in specialty
        coaches = User.query.filter(
            User.role == 'coach',
            User.is_active == True,
            User.specialties.contains([specialty]),
            User.hourly_rate.isnot(None)
        ).all()
        
        prices = [float(c.hourly_rate) for c in coaches if c.hourly_rate]
        
        if not prices:
            return {
                'min_price': 50,
                'median_price': 100,
                'max_price': 200,
                'avg_price': 125,
                'sample_size': 0
            }
        
        market_data = {
            'min_price': min(prices),
            'median_price': np.median(prices),
            'max_price': max(prices),
            'avg_price': np.mean(prices),
            'percentiles': {
                '25': np.percentile(prices, 25),
                '50': np.percentile(prices, 50),
                '75': np.percentile(prices, 75),
                '90': np.percentile(prices, 90)
            },
            'sample_size': len(prices)
        }
        
        # Cache result
        self.market_cache[cache_key] = (market_data, datetime.utcnow())
        
        return market_data
    
    def _calculate_demand_score(self, coach_id: int, specialty: str, db_session) -> float:
        """
        Calculate demand score (0-100) based on booking patterns
        Higher score = higher demand = can charge more
        """
        from app.models.marketplace_models import Booking
        
        # Get recent bookings (last 30 days)
        cutoff = datetime.utcnow() - timedelta(days=30)
        recent_bookings = Booking.query.filter(
            Booking.coach_id == coach_id,
            Booking.created_at >= cutoff
        ).all()
        
        # Calculate metrics
        booking_count = len(recent_bookings)
        
        # Booking velocity (bookings per week)
        weeks = 4
        velocity = booking_count / weeks
        
        # Booking rate (if we have availability data)
        # This is simplified - real implementation would check calendar
        booking_rate = min(velocity / 10, 1.0)  # Normalize to 0-1
        
        # Repeat customer rate
        unique_clients = len(set(b.client_id for b in recent_bookings))
        repeat_rate = 1 - (unique_clients / booking_count) if booking_count > 0 else 0
        
        # Demand score
        # High bookings, high booking rate, high repeat rate = high demand
        demand_score = (
            (min(velocity / 5, 1.0) * 40) +  # Up to 40 points for velocity
            (booking_rate * 30) +             # Up to 30 points for booking rate
            (repeat_rate * 30)                # Up to 30 points for repeat customers
        )
        
        return demand_score
    
    def _analyze_competition(
        self,
        coach_id: int,
        specialty: str,
        current_price: float,
        db_session
    ) -> Dict:
        """Analyze competitive position"""
        from app.models.marketplace_models import User, Review
        from sqlalchemy import func
        
        # Get all coaches in specialty
        competitors = User.query.filter(
            User.role == 'coach',
            User.is_active == True,
            User.specialties.contains([specialty]),
            User.id != coach_id
        ).all()
        
        if not competitors:
            return {
                'competitor_count': 0,
                'percentile': 50,
                'cheaper_count': 0,
                'similar_count': 0,
                'pricier_count': 0
            }
        
        # Price comparison
        prices = [float(c.hourly_rate) for c in competitors if c.hourly_rate]
        
        cheaper = len([p for p in prices if p < current_price])
        similar = len([p for p in prices if abs(p - current_price) / current_price < 0.1])
        pricier = len([p for p in prices if p > current_price])
        
        # Calculate percentile
        if prices:
            percentile = (cheaper / len(prices)) * 100
        else:
            percentile = 50
        
        # Quality-adjusted comparison
        # Get competitor quality scores
        competitor_scores = []
        for comp in competitors:
            reviews = Review.query.filter_by(coach_id=comp.id).all()
            avg_rating = np.mean([r.rating for r in reviews]) if reviews else 0
            competitor_scores.append({
                'coach_id': comp.id,
                'price': float(comp.hourly_rate) if comp.hourly_rate else 0,
                'rating': avg_rating,
                'value': avg_rating / (float(comp.hourly_rate) / 100) if comp.hourly_rate else 0
            })
        
        return {
            'competitor_count': len(competitors),
            'percentile': round(percentile, 2),
            'cheaper_count': cheaper,
            'similar_count': similar,
            'pricier_count': pricier,
            'avg_competitor_price': np.mean(prices) if prices else 0,
            'top_competitor_value': max(competitor_scores, key=lambda x: x['value']) if competitor_scores else None
        }
    
    def _calculate_quality_premium(self, coach_id: int, db_session) -> float:
        """
        Calculate quality-based pricing premium (multiplier 0.5-1.5)
        Higher quality = higher multiplier = can charge more
        """
        from app.models.marketplace_models import Review, Booking, User
        
        coach = User.query.get(coach_id)
        if not coach:
            return 1.0
        
        # Get performance metrics
        reviews = Review.query.filter_by(coach_id=coach_id).all()
        bookings = Booking.query.filter_by(coach_id=coach_id).all()
        
        # Rating premium
        avg_rating = np.mean([r.rating for r in reviews]) if reviews else 3.0
        rating_premium = (avg_rating - 3.0) / 2.0  # -1.0 to +1.0
        
        # Experience premium
        experience = coach.experience_years or 0
        experience_premium = min(experience / 20, 0.25)  # Up to +25% for 20+ years
        
        # Volume premium (social proof)
        booking_count = len(bookings)
        volume_premium = min(np.log1p(booking_count) / 10, 0.25)  # Up to +25%
        
        # Certification premium
        cert_count = len(coach.certifications or [])
        cert_premium = min(cert_count * 0.05, 0.2)  # Up to +20%
        
        # Combine premiums
        total_premium = rating_premium * 0.4 + experience_premium + volume_premium + cert_premium
        
        # Convert to multiplier (0.5 to 1.5)
        multiplier = 1.0 + total_premium
        return max(min(multiplier, 1.5), 0.5)
    
    def _get_seasonality_factor(self, specialty: str) -> float:
        """
        Get seasonality adjustment factor
        Returns multiplier (0.8 - 1.2)
        """
        current_month = datetime.utcnow().month
        
        # Seasonality patterns by specialty
        seasonality_patterns = {
            'fitness': {
                1: 1.2,  # January (New Year resolutions)
                2: 1.1,
                6: 1.1,  # Summer prep
                9: 1.0,  # Fall
                12: 0.9  # Holidays
            },
            'tax_preparation': {
                1: 1.2,
                2: 1.3,
                3: 1.4,  # Peak tax season
                4: 1.5,
                5: 0.8,
                12: 1.0
            },
            'music': {
                9: 1.2,  # Back to school
                10: 1.1,
                11: 1.0,
                12: 0.9,  # Holidays
                6: 0.9,
                7: 0.8   # Summer vacation
            }
        }
        
        # Default pattern (minimal seasonality)
        default_pattern = {month: 1.0 for month in range(1, 13)}
        
        pattern = seasonality_patterns.get(specialty.lower(), default_pattern)
        return pattern.get(current_month, 1.0)
    
    def _get_time_factor(self) -> float:
        """
        Get time-based pricing factor (peak vs off-peak hours)
        Returns multiplier (0.95 - 1.1)
        """
        current_hour = datetime.utcnow().hour
        
        # Peak hours (evenings and weekends) - higher multiplier
        if 18 <= current_hour <= 21:  # Evening peak
            return 1.1
        elif 12 <= current_hour <= 14:  # Lunch time
            return 1.05
        elif current_hour < 8 or current_hour > 22:  # Very early/late
            return 0.95
        else:
            return 1.0
    
    def _compute_optimal_price(
        self,
        base_price: float,
        demand_score: float,
        competition_position: float,
        quality_premium: float,
        seasonality: float,
        time_factor: float
    ) -> float:
        """Compute optimal price using weighted factors"""
        
        # Demand adjustment (-20% to +20%)
        demand_adjustment = ((demand_score - 50) / 50) * 0.2
        
        # Competition adjustment (-15% to +15%)
        # If in top 25% by price, can afford to be pricier
        comp_adjustment = ((competition_position - 50) / 50) * 0.15
        
        # Apply all factors
        optimal_price = (
            base_price *
            (1 + demand_adjustment * self.DEMAND_WEIGHT) *
            (1 + comp_adjustment * self.COMPETITION_WEIGHT) *
            (quality_premium ** self.QUALITY_WEIGHT) *
            (seasonality ** self.SEASONALITY_WEIGHT) *
            (time_factor ** self.TIME_WEIGHT)
        )
        
        # Round to nearest $5
        return round(optimal_price / 5) * 5
    
    def _calculate_confidence_score(self, market_data: Dict) -> float:
        """Calculate confidence in price suggestion"""
        sample_size = market_data.get('sample_size', 0)
        
        # More data = higher confidence
        if sample_size >= 50:
            return 0.95
        elif sample_size >= 20:
            return 0.85
        elif sample_size >= 10:
            return 0.75
        elif sample_size >= 5:
            return 0.65
        else:
            return 0.50
    
    def _generate_recommendation(
        self,
        current: float,
        suggested: float,
        change_pct: float,
        demand: float,
        competition: Dict,
        quality: float
    ) -> str:
        """Generate human-readable recommendation"""
        if abs(change_pct) < 5:
            return f"Your pricing is optimal. Stay at ${current:.0f}/hour."
        
        if change_pct > 15:
            return (f"Strong demand and quality justify a {change_pct:.0f}% increase "
                   f"to ${suggested:.0f}/hour. Your current price is significantly below market value.")
        
        if change_pct > 5:
            return (f"Consider raising your price by {change_pct:.0f}% to ${suggested:.0f}/hour. "
                   f"You're priced below {competition['percentile']:.0f}% of competitors.")
        
        if change_pct < -15:
            return (f"Your price is {abs(change_pct):.0f}% above optimal. "
                   f"Consider lowering to ${suggested:.0f}/hour to increase bookings.")
        
        if change_pct < -5:
            return (f"A small price decrease to ${suggested:.0f}/hour could increase your booking volume.")
        
        return f"Adjust to ${suggested:.0f}/hour for optimal positioning."
    
    def _get_demand_trend(self, coach_id: int, db_session) -> str:
        """Get demand trend (increasing, stable, decreasing)"""
        from app.models.marketplace_models import Booking
        
        # Compare last 2 weeks vs previous 2 weeks
        now = datetime.utcnow()
        last_2_weeks = Booking.query.filter(
            Booking.coach_id == coach_id,
            Booking.created_at >= now - timedelta(days=14)
        ).count()
        
        prev_2_weeks = Booking.query.filter(
            Booking.coach_id == coach_id,
            Booking.created_at >= now - timedelta(days=28),
            Booking.created_at < now - timedelta(days=14)
        ).count()
        
        if last_2_weeks > prev_2_weeks * 1.2:
            return 'increasing'
        elif last_2_weeks < prev_2_weeks * 0.8:
            return 'decreasing'
        else:
            return 'stable'
    
    def _forecast_demand(self, coach_id: int, specialty: str, db_session) -> str:
        """Forecast next month's demand"""
        # Simplified forecast
        seasonality = self._get_seasonality_factor(specialty)
        
        if seasonality > 1.1:
            return 'high'
        elif seasonality < 0.9:
            return 'low'
        else:
            return 'moderate'
    
    def _explain_quality_premium(self, coach_id: int, db_session) -> List[str]:
        """Explain why quality premium was applied"""
        from app.models.marketplace_models import User, Review, Booking
        
        coach = User.query.get(coach_id)
        if not coach:
            return []
        
        reasons = []
        
        # Rating
        reviews = Review.query.filter_by(coach_id=coach_id).all()
        if reviews:
            avg_rating = np.mean([r.rating for r in reviews])
            if avg_rating >= 4.5:
                reasons.append(f"Excellent {avg_rating:.1f}/5.0 rating")
        
        # Experience
        if coach.experience_years and coach.experience_years >= 5:
            reasons.append(f"{coach.experience_years} years of experience")
        
        # Volume
        booking_count = Booking.query.filter_by(coach_id=coach_id).count()
        if booking_count >= 100:
            reasons.append(f"{booking_count}+ successful sessions")
        
        # Certifications
        cert_count = len(coach.certifications or [])
        if cert_count > 0:
            reasons.append(f"{cert_count} professional certification(s)")
        
        return reasons
    
    def _get_current_season(self, specialty: str) -> str:
        """Get current season description for specialty"""
        month = datetime.utcnow().month
        
        if specialty.lower() == 'fitness':
            if month in [1, 2]:
                return 'peak_season'
            elif month in [6, 7]:
                return 'summer_prep'
            else:
                return 'regular_season'
        
        return 'regular_season'
    
    def _suggest_pricing_tiers(self, base_price: float) -> Dict:
        """Suggest pricing tiers for different session lengths"""
        return {
            '30_min': round(base_price * 0.6, 2),
            '60_min': round(base_price, 2),
            '90_min': round(base_price * 1.4, 2),
            '120_min': round(base_price * 1.75, 2),
            'package_5': round(base_price * 5 * 0.9, 2),  # 10% discount
            'package_10': round(base_price * 10 * 0.85, 2),  # 15% discount
        }
    
    def _project_revenue(self, coach_id: int, new_price: float, db_session) -> Dict:
        """Project revenue impact of price change"""
        from app.models.marketplace_models import Booking
        
        # Get historical booking volume
        last_month = Booking.query.filter(
            Booking.coach_id == coach_id,
            Booking.created_at >= datetime.utcnow() - timedelta(days=30)
        ).count()
        
        # Estimate price elasticity (simplified)
        # Assume -0.5 elasticity (10% price increase = 5% volume decrease)
        elasticity = -0.5
        
        # Current vs projected
        current_bookings = last_month
        projected_bookings = current_bookings  # Simplified - real model would adjust
        
        return {
            'current_monthly_bookings': current_bookings,
            'projected_monthly_bookings': projected_bookings,
            'projected_monthly_revenue': round(projected_bookings * new_price, 2)
        }
