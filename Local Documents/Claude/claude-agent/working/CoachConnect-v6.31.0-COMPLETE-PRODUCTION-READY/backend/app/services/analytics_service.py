"""
Analytics Service
Version: 2.0.0

Comprehensive analytics and reporting for marketplace metrics.
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from sqlalchemy import func, and_

logger = logging.getLogger(__name__)


class AnalyticsService:
    """Analytics and metrics service"""
    
    def __init__(self):
        pass
    
    def get_dashboard_metrics(self, days: int = 30) -> Dict:
        """Get overview dashboard metrics"""
        from app.models.marketplace_models import User, Listing, Transaction, Review, db
        
        start_date = datetime.utcnow() - timedelta(days=days)
        
        # Total users
        total_users = User.query.count()
        new_users = User.query.filter(User.created_at >= start_date).count()
        
        # Total listings
        total_listings = Listing.query.count()
        active_listings = Listing.query.filter_by(status='active').count()
        
        # Transactions
        total_transactions = Transaction.query.count()
        recent_transactions = Transaction.query.filter(
            Transaction.created_at >= start_date
        ).count()
        
        # Revenue
        revenue_query = db.session.query(
            func.sum(Transaction.amount)
        ).filter(
            Transaction.status == 'completed',
            Transaction.created_at >= start_date
        ).scalar()
        total_revenue = float(revenue_query or 0)
        
        # Reviews
        total_reviews = Review.query.count()
        avg_rating = db.session.query(func.avg(Review.rating)).scalar() or 0
        
        return {
            'users': {
                'total': total_users,
                'new': new_users,
                'growth_rate': (new_users / max(total_users - new_users, 1)) * 100
            },
            'listings': {
                'total': total_listings,
                'active': active_listings,
                'inactive': total_listings - active_listings
            },
            'transactions': {
                'total': total_transactions,
                'recent': recent_transactions,
                'growth_rate': (recent_transactions / max(total_transactions - recent_transactions, 1)) * 100
            },
            'revenue': {
                'total': round(total_revenue, 2),
                'period_days': days
            },
            'reviews': {
                'total': total_reviews,
                'average_rating': round(float(avg_rating), 2)
            }
        }
    
    def get_revenue_over_time(self, days: int = 30, interval: str = 'day') -> List[Dict]:
        """Get revenue trend over time"""
        from app.models.marketplace_models import Transaction, db
        
        start_date = datetime.utcnow() - timedelta(days=days)
        
        # Group by date
        if interval == 'day':
            date_trunc = func.date(Transaction.created_at)
        elif interval == 'week':
            date_trunc = func.date_trunc('week', Transaction.created_at)
        else:  # month
            date_trunc = func.date_trunc('month', Transaction.created_at)
        
        results = db.session.query(
            date_trunc.label('date'),
            func.count(Transaction.id).label('count'),
            func.sum(Transaction.amount).label('revenue')
        ).filter(
            Transaction.status == 'completed',
            Transaction.created_at >= start_date
        ).group_by('date').order_by('date').all()
        
        return [
            {
                'date': r.date.isoformat() if hasattr(r.date, 'isoformat') else str(r.date),
                'count': r.count,
                'revenue': float(r.revenue or 0)
            }
            for r in results
        ]
    
    def get_top_providers(self, limit: int = 10) -> List[Dict]:
        """Get top performing providers"""
        from app.models.marketplace_models import User, Transaction, Review, db
        
        results = db.session.query(
            User.id,
            User.display_name,
            User.email,
            func.count(Transaction.id).label('total_bookings'),
            func.sum(Transaction.amount).label('total_revenue'),
            func.avg(Review.rating).label('avg_rating')
        ).join(
            Transaction, Transaction.provider_id == User.id
        ).outerjoin(
            Review, Review.provider_id == User.id
        ).filter(
            User.is_provider == True,
            Transaction.status == 'completed'
        ).group_by(User.id).order_by(
            func.sum(Transaction.amount).desc()
        ).limit(limit).all()
        
        return [
            {
                'id': r.id,
                'name': r.display_name,
                'email': r.email,
                'bookings': r.total_bookings,
                'revenue': float(r.total_revenue or 0),
                'rating': float(r.avg_rating or 0)
            }
            for r in results
        ]
    
    def get_category_performance(self) -> List[Dict]:
        """Get performance metrics by category"""
        from app.models.marketplace_models import Category, Listing, Transaction, db
        
        results = db.session.query(
            Category.id,
            Category.name,
            func.count(Listing.id).label('listings_count'),
            func.count(Transaction.id).label('bookings_count'),
            func.sum(Transaction.amount).label('revenue')
        ).outerjoin(
            Listing, Listing.category_id == Category.id
        ).outerjoin(
            Transaction, Transaction.listing_id == Listing.id
        ).group_by(Category.id).all()
        
        return [
            {
                'id': r.id,
                'name': r.name,
                'listings': r.listings_count,
                'bookings': r.bookings_count,
                'revenue': float(r.revenue or 0)
            }
            for r in results
        ]
    
    def get_user_activity(self, user_id: int) -> Dict:
        """Get detailed user activity metrics"""
        from app.models.marketplace_models import User, Transaction, Review, Message, db
        
        user = User.query.get(user_id)
        if not user:
            return {}
        
        # Transactions
        if user.is_provider:
            transactions = Transaction.query.filter_by(provider_id=user_id).all()
        else:
            transactions = Transaction.query.filter_by(customer_id=user_id).all()
        
        # Reviews
        reviews_given = Review.query.filter_by(reviewer_id=user_id).count()
        reviews_received = Review.query.filter_by(provider_id=user_id).count() if user.is_provider else 0
        
        # Messages
        messages_sent = Message.query.filter_by(sender_id=user_id).count()
        
        # Calculate revenue or spending
        total_amount = sum(t.amount for t in transactions if t.status == 'completed')
        
        return {
            'user_id': user_id,
            'role': 'provider' if user.is_provider else 'customer',
            'transactions': {
                'total': len(transactions),
                'completed': sum(1 for t in transactions if t.status == 'completed'),
                'cancelled': sum(1 for t in transactions if t.status == 'cancelled')
            },
            'financial': {
                'total_amount': round(total_amount, 2),
                'label': 'revenue' if user.is_provider else 'spending'
            },
            'engagement': {
                'reviews_given': reviews_given,
                'reviews_received': reviews_received,
                'messages_sent': messages_sent
            },
            'member_since': user.created_at.isoformat()
        }
    
    def get_search_analytics(self, days: int = 30) -> Dict:
        """Get search term analytics (placeholder - needs search logging)"""
        # This would analyze search terms, popular searches, conversion rates, etc.
        # Requires search logging implementation
        return {
            'top_searches': [],
            'search_to_booking_rate': 0,
            'avg_results_per_search': 0
        }


# Singleton instance
analytics_service = AnalyticsService()
