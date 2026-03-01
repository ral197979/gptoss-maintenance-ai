"""
Smart Coach Matching - ML Recommendation Engine - v6.7.0
Uses collaborative filtering and content-based filtering for personalized coach recommendations
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Tuple
from collections import defaultdict

logger = logging.getLogger(__name__)


class CoachRecommendationEngine:
    """
    ML-powered coach recommendation system
    Uses hybrid approach: collaborative filtering + content-based filtering
    """
    
    def __init__(self):
        self.user_profiles = {}
        self.coach_profiles = {}
        self.interaction_matrix = None
        self.scaler = StandardScaler()
        
    def build_user_profile(self, user_id: int, db_session) -> Dict:
        """
        Build user preference profile from historical data
        
        Args:
            user_id: User ID
            db_session: Database session
            
        Returns:
            Dict with user preferences and history
        """
        from app.models.marketplace_models import Booking, Review, User
        
        user = User.query.get(user_id)
        if not user:
            return {}
        
        # Get booking history
        bookings = Booking.query.filter_by(client_id=user_id).all()
        
        # Get review history
        reviews = Review.query.filter_by(user_id=user_id).all()
        
        # Extract preferences
        profile = {
            'user_id': user_id,
            'booking_count': len(bookings),
            'avg_rating_given': np.mean([r.rating for r in reviews]) if reviews else 0,
            'preferred_specialties': self._extract_specialties(bookings),
            'preferred_price_range': self._extract_price_range(bookings),
            'preferred_session_duration': self._extract_duration_preference(bookings),
            'booking_frequency': self._calculate_booking_frequency(bookings),
            'time_preferences': self._extract_time_preferences(bookings),
            'communication_style': user.preferred_language or 'en',
            'location': {'lat': user.latitude, 'lng': user.longitude} if user.latitude else None,
            'feature_vector': None  # Will be computed
        }
        
        # Build feature vector for ML
        profile['feature_vector'] = self._build_user_feature_vector(profile, bookings, reviews)
        
        self.user_profiles[user_id] = profile
        return profile
    
    def build_coach_profile(self, coach_id: int, db_session) -> Dict:
        """
        Build coach profile for recommendation matching
        
        Args:
            coach_id: Coach ID
            db_session: Database session
            
        Returns:
            Dict with coach features and metrics
        """
        from app.models.marketplace_models import User, Booking, Review
        
        coach = User.query.filter_by(id=coach_id, role='coach').first()
        if not coach:
            return {}
        
        # Get performance metrics
        bookings = Booking.query.filter_by(coach_id=coach_id).all()
        reviews = Review.query.filter_by(coach_id=coach_id).all()
        
        profile = {
            'coach_id': coach_id,
            'specialties': coach.specialties or [],
            'hourly_rate': float(coach.hourly_rate) if coach.hourly_rate else 0,
            'avg_rating': np.mean([r.rating for r in reviews]) if reviews else 0,
            'total_bookings': len(bookings),
            'completion_rate': self._calculate_completion_rate(bookings),
            'response_time': self._calculate_avg_response_time(coach_id),
            'availability_score': self._calculate_availability_score(coach_id),
            'experience_years': coach.experience_years or 0,
            'languages': coach.languages or ['en'],
            'location': {'lat': coach.latitude, 'lng': coach.longitude} if coach.latitude else None,
            'certifications_count': len(coach.certifications or []),
            'feature_vector': None  # Will be computed
        }
        
        # Build feature vector for ML
        profile['feature_vector'] = self._build_coach_feature_vector(profile, bookings, reviews)
        
        self.coach_profiles[coach_id] = profile
        return profile
    
    def get_recommendations(
        self,
        user_id: int,
        specialty: str = None,
        limit: int = 10,
        db_session = None
    ) -> List[Dict]:
        """
        Get personalized coach recommendations for a user
        
        Args:
            user_id: User requesting recommendations
            specialty: Optional filter by specialty
            limit: Number of recommendations to return
            db_session: Database session
            
        Returns:
            List of recommended coaches with scores
        """
        from app.models.marketplace_models import User
        
        # Build/update user profile
        user_profile = self.build_user_profile(user_id, db_session)
        
        # Get all active coaches (with optional specialty filter)
        coach_query = User.query.filter_by(role='coach', is_active=True)
        if specialty:
            coach_query = coach_query.filter(User.specialties.contains([specialty]))
        coaches = coach_query.all()
        
        # Build coach profiles
        coach_scores = []
        for coach in coaches:
            coach_profile = self.build_coach_profile(coach.id, db_session)
            
            # Calculate recommendation score
            score = self._calculate_match_score(user_profile, coach_profile)
            
            coach_scores.append({
                'coach_id': coach.id,
                'coach': coach,
                'profile': coach_profile,
                'match_score': score,
                'reasons': self._explain_recommendation(user_profile, coach_profile, score)
            })
        
        # Sort by score and return top N
        coach_scores.sort(key=lambda x: x['match_score'], reverse=True)
        return coach_scores[:limit]
    
    def _calculate_match_score(self, user_profile: Dict, coach_profile: Dict) -> float:
        """
        Calculate match score between user and coach
        Uses hybrid approach combining multiple signals
        
        Returns:
            Score between 0-100
        """
        scores = []
        weights = []
        
        # 1. Specialty match (weight: 30%)
        specialty_score = self._specialty_match_score(user_profile, coach_profile)
        scores.append(specialty_score)
        weights.append(0.30)
        
        # 2. Price compatibility (weight: 20%)
        price_score = self._price_match_score(user_profile, coach_profile)
        scores.append(price_score)
        weights.append(0.20)
        
        # 3. Quality indicators (weight: 25%)
        quality_score = self._quality_score(coach_profile)
        scores.append(quality_score)
        weights.append(0.25)
        
        # 4. Collaborative filtering (weight: 15%)
        collab_score = self._collaborative_filtering_score(user_profile, coach_profile)
        scores.append(collab_score)
        weights.append(0.15)
        
        # 5. Location proximity (weight: 10%)
        location_score = self._location_proximity_score(user_profile, coach_profile)
        scores.append(location_score)
        weights.append(0.10)
        
        # Weighted average
        final_score = np.average(scores, weights=weights)
        return float(final_score)
    
    def _specialty_match_score(self, user_profile: Dict, coach_profile: Dict) -> float:
        """Score based on specialty alignment"""
        user_specialties = user_profile.get('preferred_specialties', [])
        coach_specialties = coach_profile.get('specialties', [])
        
        if not user_specialties or not coach_specialties:
            return 50.0  # Neutral score
        
        # Calculate Jaccard similarity
        user_set = set(user_specialties)
        coach_set = set(coach_specialties)
        
        intersection = len(user_set & coach_set)
        union = len(user_set | coach_set)
        
        if union == 0:
            return 50.0
        
        jaccard = intersection / union
        return jaccard * 100
    
    def _price_match_score(self, user_profile: Dict, coach_profile: Dict) -> float:
        """Score based on price alignment with user's historical spending"""
        user_price_range = user_profile.get('preferred_price_range', {})
        coach_rate = coach_profile.get('hourly_rate', 0)
        
        if not user_price_range or coach_rate == 0:
            return 50.0
        
        min_price = user_price_range.get('min', 0)
        max_price = user_price_range.get('max', 999999)
        avg_price = user_price_range.get('avg', 0)
        
        # Perfect match if within range
        if min_price <= coach_rate <= max_price:
            # Bonus for being close to average
            if avg_price > 0:
                distance_from_avg = abs(coach_rate - avg_price) / avg_price
                return 100 - (distance_from_avg * 20)  # Up to 20 point penalty
            return 100
        
        # Penalty for being outside range
        if coach_rate < min_price:
            distance = (min_price - coach_rate) / min_price if min_price > 0 else 0
            return max(50 - (distance * 50), 0)
        else:  # coach_rate > max_price
            distance = (coach_rate - max_price) / max_price if max_price > 0 else 1
            return max(50 - (distance * 50), 0)
    
    def _quality_score(self, coach_profile: Dict) -> float:
        """Score based on coach quality indicators"""
        rating = coach_profile.get('avg_rating', 0)
        completion_rate = coach_profile.get('completion_rate', 0)
        total_bookings = coach_profile.get('total_bookings', 0)
        certifications = coach_profile.get('certifications_count', 0)
        
        # Normalize metrics
        rating_score = (rating / 5.0) * 100 if rating > 0 else 0
        completion_score = completion_rate * 100
        
        # Booking volume (logarithmic scale)
        booking_score = min(np.log1p(total_bookings) / np.log1p(100) * 100, 100)
        
        # Certification bonus
        cert_score = min(certifications * 10, 50)  # Up to 50 points
        
        # Weighted average
        quality = (rating_score * 0.4 + completion_score * 0.3 + 
                  booking_score * 0.2 + cert_score * 0.1)
        
        return quality
    
    def _collaborative_filtering_score(self, user_profile: Dict, coach_profile: Dict) -> float:
        """Score based on similar users' preferences"""
        # Simplified collaborative filtering
        # In production, this would use a proper matrix factorization approach
        
        user_id = user_profile.get('user_id')
        coach_id = coach_profile.get('coach_id')
        
        if not user_id or not coach_id:
            return 50.0
        
        # Find similar users (users who booked similar coaches)
        # This is a placeholder - real implementation would use user-item matrix
        similar_user_score = 50.0
        
        return similar_user_score
    
    def _location_proximity_score(self, user_profile: Dict, coach_profile: Dict) -> float:
        """Score based on geographic proximity"""
        user_loc = user_profile.get('location')
        coach_loc = coach_profile.get('location')
        
        if not user_loc or not coach_loc:
            return 50.0  # Neutral if location unknown
        
        # Calculate distance using Haversine formula
        from app.services.location_service import LocationService
        
        distance_km = LocationService.calculate_distance(
            user_loc['lat'], user_loc['lng'],
            coach_loc['lat'], coach_loc['lng']
        )
        
        # Score based on distance (closer is better)
        # Perfect score for < 10km, declining to 0 at 500km
        if distance_km < 10:
            return 100
        elif distance_km > 500:
            return 0
        else:
            return 100 - ((distance_km - 10) / 490 * 100)
    
    def _explain_recommendation(self, user_profile: Dict, coach_profile: Dict, score: float) -> List[str]:
        """Generate human-readable explanation for recommendation"""
        reasons = []
        
        # Specialty match
        user_specs = set(user_profile.get('preferred_specialties', []))
        coach_specs = set(coach_profile.get('specialties', []))
        common_specs = user_specs & coach_specs
        if common_specs:
            reasons.append(f"Specializes in {', '.join(list(common_specs)[:2])}")
        
        # High rating
        rating = coach_profile.get('avg_rating', 0)
        if rating >= 4.5:
            reasons.append(f"Highly rated ({rating:.1f}/5.0)")
        
        # Experience
        experience = coach_profile.get('experience_years', 0)
        if experience >= 5:
            reasons.append(f"{experience} years of experience")
        
        # Price match
        coach_rate = coach_profile.get('hourly_rate', 0)
        user_price = user_profile.get('preferred_price_range', {})
        if user_price and 'avg' in user_price:
            if abs(coach_rate - user_price['avg']) / user_price['avg'] < 0.2:
                reasons.append("Within your typical price range")
        
        # High completion rate
        completion = coach_profile.get('completion_rate', 0)
        if completion >= 0.9:
            reasons.append(f"{int(completion * 100)}% session completion rate")
        
        # Many successful bookings
        bookings = coach_profile.get('total_bookings', 0)
        if bookings >= 50:
            reasons.append(f"{bookings}+ successful sessions")
        
        return reasons[:4]  # Return top 4 reasons
    
    # Helper methods for profile building
    
    def _extract_specialties(self, bookings) -> List[str]:
        """Extract user's preferred specialties from booking history"""
        specialty_counts = defaultdict(int)
        for booking in bookings:
            if booking.coach and booking.coach.specialties:
                for spec in booking.coach.specialties:
                    specialty_counts[spec] += 1
        
        # Return top 3 specialties
        sorted_specs = sorted(specialty_counts.items(), key=lambda x: x[1], reverse=True)
        return [spec for spec, _ in sorted_specs[:3]]
    
    def _extract_price_range(self, bookings) -> Dict:
        """Extract user's typical price range from history"""
        if not bookings:
            return {}
        
        prices = [float(b.total_price) for b in bookings if b.total_price]
        if not prices:
            return {}
        
        return {
            'min': min(prices),
            'max': max(prices),
            'avg': np.mean(prices),
            'median': np.median(prices)
        }
    
    def _extract_duration_preference(self, bookings) -> int:
        """Extract user's preferred session duration"""
        if not bookings:
            return 60  # Default 60 minutes
        
        durations = [b.duration for b in bookings if b.duration]
        if not durations:
            return 60
        
        return int(np.median(durations))
    
    def _calculate_booking_frequency(self, bookings) -> str:
        """Calculate how often user books sessions"""
        if len(bookings) < 2:
            return 'new'
        
        # Calculate average days between bookings
        sorted_bookings = sorted(bookings, key=lambda b: b.created_at)
        intervals = []
        for i in range(1, len(sorted_bookings)):
            delta = sorted_bookings[i].created_at - sorted_bookings[i-1].created_at
            intervals.append(delta.days)
        
        avg_interval = np.mean(intervals)
        
        if avg_interval < 7:
            return 'high'  # More than weekly
        elif avg_interval < 14:
            return 'medium'  # Weekly
        else:
            return 'low'  # Less than weekly
    
    def _extract_time_preferences(self, bookings) -> Dict:
        """Extract preferred booking times"""
        if not bookings:
            return {}
        
        hours = [b.start_time.hour for b in bookings if b.start_time]
        days = [b.start_time.weekday() for b in bookings if b.start_time]
        
        return {
            'preferred_hour': int(np.median(hours)) if hours else 14,
            'preferred_day': int(np.median(days)) if days else 2,  # Wednesday
        }
    
    def _calculate_completion_rate(self, bookings) -> float:
        """Calculate percentage of completed bookings"""
        if not bookings:
            return 0.0
        
        completed = len([b for b in bookings if b.status == 'completed'])
        return completed / len(bookings)
    
    def _calculate_avg_response_time(self, coach_id: int) -> float:
        """Calculate average response time for coach (in hours)"""
        # Placeholder - would calculate from messaging data
        return 2.0  # 2 hours average
    
    def _calculate_availability_score(self, coach_id: int) -> float:
        """Calculate coach availability score (0-1)"""
        # Placeholder - would calculate from availability calendar
        return 0.8
    
    def _build_user_feature_vector(self, profile: Dict, bookings, reviews) -> np.ndarray:
        """Build feature vector for ML model"""
        features = [
            profile['booking_count'],
            profile['avg_rating_given'],
            len(profile['preferred_specialties']),
            profile['preferred_price_range'].get('avg', 0),
            profile['preferred_session_duration'],
            {'new': 0, 'low': 1, 'medium': 2, 'high': 3}.get(profile['booking_frequency'], 0)
        ]
        return np.array(features)
    
    def _build_coach_feature_vector(self, profile: Dict, bookings, reviews) -> np.ndarray:
        """Build feature vector for ML model"""
        features = [
            profile['hourly_rate'],
            profile['avg_rating'],
            profile['total_bookings'],
            profile['completion_rate'],
            profile['response_time'],
            profile['availability_score'],
            profile['experience_years'],
            profile['certifications_count']
        ]
        return np.array(features)
