"""
Deep Link Service - v6.6.0
Handle notification deep links and universal links for mobile/web navigation
"""

import os
import logging
from typing import Dict, Optional
from urllib.parse import urlencode

logger = logging.getLogger(__name__)


class DeepLinkService:
    """
    Generate and parse deep links for notifications
    Supports both custom URL schemes and universal links
    """
    
    # Base URLs
    WEB_BASE_URL = os.getenv('WEB_BASE_URL', 'https://app.coachconnect.com')
    IOS_SCHEME = 'coachconnect://'
    ANDROID_SCHEME = 'coachconnect://'
    
    # Route mappings
    ROUTES = {
        # Bookings
        'booking_details': {'web': '/bookings/{id}', 'mobile': 'bookings/details'},
        'booking_list': {'web': '/bookings', 'mobile': 'bookings/list'},
        'booking_create': {'web': '/coaches/{coach_id}/book', 'mobile': 'bookings/create'},
        
        # Messages
        'conversation': {'web': '/messages/{id}', 'mobile': 'messages/conversation'},
        'message_list': {'web': '/messages', 'mobile': 'messages/list'},
        
        # Reviews
        'review_details': {'web': '/reviews/{id}', 'mobile': 'reviews/details'},
        'write_review': {'web': '/bookings/{booking_id}/review', 'mobile': 'reviews/write'},
        
        # Payments
        'payment_details': {'web': '/payments/{id}', 'mobile': 'payments/details'},
        'payment_history': {'web': '/payments', 'mobile': 'payments/history'},
        'payout_details': {'web': '/payouts/{id}', 'mobile': 'payouts/details'},
        
        # Profile
        'profile': {'web': '/profile', 'mobile': 'profile/view'},
        'profile_edit': {'web': '/profile/edit', 'mobile': 'profile/edit'},
        'coach_profile': {'web': '/coaches/{id}', 'mobile': 'coaches/profile'},
        
        # Account
        'notifications': {'web': '/notifications', 'mobile': 'notifications/list'},
        'settings': {'web': '/settings', 'mobile': 'settings/main'},
        'security': {'web': '/settings/security', 'mobile': 'settings/security'},
    }
    
    @classmethod
    def generate_deep_link(
        cls,
        route: str,
        params: Optional[Dict] = None,
        platform: str = 'web'
    ) -> str:
        """
        Generate a deep link for the specified route
        
        Args:
            route: Route identifier (e.g., 'booking_details')
            params: URL parameters (e.g., {'id': '123', 'coach_id': '456'})
            platform: 'web', 'ios', or 'android'
        
        Returns:
            Complete deep link URL
        """
        if route not in cls.ROUTES:
            logger.warning(f"Unknown route: {route}")
            return cls._get_fallback_url(platform)
        
        route_config = cls.ROUTES[route]
        params = params or {}
        
        if platform == 'web':
            return cls._generate_web_link(route_config['web'], params)
        elif platform == 'ios':
            return cls._generate_mobile_link(cls.IOS_SCHEME, route_config['mobile'], params)
        elif platform == 'android':
            return cls._generate_mobile_link(cls.ANDROID_SCHEME, route_config['mobile'], params)
        else:
            logger.warning(f"Unknown platform: {platform}")
            return cls._get_fallback_url('web')
    
    @classmethod
    def _generate_web_link(cls, path_template: str, params: Dict) -> str:
        """Generate web URL with parameters"""
        # Replace path parameters
        path = path_template.format(**params)
        
        # Remove used parameters
        query_params = {k: v for k, v in params.items() 
                       if '{' + k + '}' not in path_template}
        
        # Build full URL
        url = f"{cls.WEB_BASE_URL}{path}"
        if query_params:
            url += f"?{urlencode(query_params)}"
        
        return url
    
    @classmethod
    def _generate_mobile_link(cls, scheme: str, path: str, params: Dict) -> str:
        """Generate mobile deep link URL"""
        # Mobile deep links use query parameters for all data
        if params:
            return f"{scheme}{path}?{urlencode(params)}"
        return f"{scheme}{path}"
    
    @classmethod
    def _get_fallback_url(cls, platform: str) -> str:
        """Get fallback URL when route is unknown"""
        if platform in ['ios', 'android']:
            scheme = cls.IOS_SCHEME if platform == 'ios' else cls.ANDROID_SCHEME
            return f"{scheme}home"
        return cls.WEB_BASE_URL
    
    @classmethod
    def generate_notification_deep_link(
        cls,
        notification_type: str,
        entity_id: Optional[str] = None,
        platform: str = 'web',
        **extra_params
    ) -> str:
        """
        Generate deep link based on notification type
        
        Args:
            notification_type: Type of notification (e.g., 'new_booking', 'new_message')
            entity_id: ID of the related entity
            platform: Target platform
            **extra_params: Additional parameters
        
        Returns:
            Deep link URL
        """
        # Map notification types to routes
        type_route_map = {
            # Bookings
            'new_booking': 'booking_details',
            'booking_confirmed': 'booking_details',
            'booking_cancelled': 'booking_details',
            'booking_reminder': 'booking_details',
            
            # Messages
            'new_message': 'conversation',
            'message_reply': 'conversation',
            
            # Reviews
            'new_review': 'review_details',
            'review_reply': 'review_details',
            'helpful_vote': 'review_details',
            
            # Payments
            'payment_received': 'payment_details',
            'payment_failed': 'payment_details',
            'payout_processed': 'payout_details',
            'refund_issued': 'payment_details',
            
            # Account
            'profile_update': 'profile',
            'security_alert': 'security',
            'verification': 'settings',
        }
        
        route = type_route_map.get(notification_type)
        
        if not route:
            logger.warning(f"No route mapping for notification type: {notification_type}")
            return cls._get_fallback_url(platform)
        
        # Build parameters
        params = {}
        if entity_id:
            params['id'] = entity_id
        params.update(extra_params)
        
        return cls.generate_deep_link(route, params, platform)
    
    @classmethod
    def generate_universal_link(cls, path: str, params: Optional[Dict] = None) -> str:
        """
        Generate universal link (works on both web and mobile)
        
        Universal links use the web URL format but are configured
        to open the mobile app when available
        
        Args:
            path: URL path
            params: Query parameters
        
        Returns:
            Universal link URL
        """
        url = f"{cls.WEB_BASE_URL}{path}"
        if params:
            url += f"?{urlencode(params)}"
        return url
    
    @classmethod
    def parse_deep_link(cls, url: str) -> Dict:
        """
        Parse a deep link URL and extract route and parameters
        
        Args:
            url: Deep link URL to parse
        
        Returns:
            Dict with 'route', 'params', and 'platform'
        """
        from urllib.parse import urlparse, parse_qs
        
        parsed = urlparse(url)
        
        # Determine platform
        if parsed.scheme == 'coachconnect':
            platform = 'mobile'
            route = parsed.netloc or parsed.path.lstrip('/')
            params = {k: v[0] if len(v) == 1 else v 
                     for k, v in parse_qs(parsed.query).items()}
        elif parsed.scheme in ['http', 'https']:
            platform = 'web'
            route = parsed.path.lstrip('/')
            params = {k: v[0] if len(v) == 1 else v 
                     for k, v in parse_qs(parsed.query).items()}
        else:
            platform = 'unknown'
            route = ''
            params = {}
        
        return {
            'platform': platform,
            'route': route,
            'params': params,
            'original_url': url
        }


# Helper function for easy import
def create_notification_link(notification_type: str, entity_id: str = None, platform: str = 'web'):
    """Convenience function to generate notification deep links"""
    return DeepLinkService.generate_notification_deep_link(
        notification_type=notification_type,
        entity_id=entity_id,
        platform=platform
    )
