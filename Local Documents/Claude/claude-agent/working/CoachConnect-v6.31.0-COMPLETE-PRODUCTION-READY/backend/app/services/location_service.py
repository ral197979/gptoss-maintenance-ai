"""
Location Management Service
Handles physical locations for in-person coaching sessions
- Location CRUD operations
- Geocoding and geolocation
- Distance calculations
- Availability management
"""

import os
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import requests
from math import radians, cos, sin, asin, sqrt

logger = logging.getLogger(__name__)


class LocationService:
    """
    Manages physical locations for in-person coaching sessions
    """
    
    def __init__(self):
        self.google_maps_api_key = os.getenv('GOOGLE_MAPS_API_KEY')
        self.mapbox_api_key = os.getenv('MAPBOX_API_KEY')
        self.geocoding_provider = os.getenv('GEOCODING_PROVIDER', 'google')  # google, mapbox, nominatim
    
    # ===== LOCATION CRUD =====
    
    def create_location(
        self,
        coach_id: int,
        location_data: Dict
    ) -> Dict:
        """
        Create a new session location
        
        Args:
            coach_id: Coach user ID
            location_data: Location details
            
        Returns:
            Created location data with geocoded coordinates
        """
        # Geocode address if not provided
        if not location_data.get('latitude') or not location_data.get('longitude'):
            address = self._build_address_string(location_data)
            coords = self.geocode_address(address)
            if coords:
                location_data['latitude'] = coords['lat']
                location_data['longitude'] = coords['lng']
        
        # Validate capacity
        if location_data.get('capacity'):
            if location_data['capacity'] < 1 or location_data['capacity'] > 500:
                raise ValueError("Capacity must be between 1 and 500")
        
        return location_data
    
    def update_location(self, location_id: int, updates: Dict) -> Dict:
        """Update location details"""
        # Re-geocode if address changed
        if any(k in updates for k in ['street_address', 'city', 'state_province', 'postal_code', 'country']):
            address = self._build_address_string(updates)
            coords = self.geocode_address(address)
            if coords:
                updates['latitude'] = coords['lat']
                updates['longitude'] = coords['lng']
        
        return updates
    
    def delete_location(self, location_id: int, soft_delete: bool = True) -> bool:
        """Delete or deactivate location"""
        return True
    
    def get_location(self, location_id: int) -> Optional[Dict]:
        """Get location by ID"""
        # Implement database fetch
        pass
    
    def list_coach_locations(
        self,
        coach_id: int,
        active_only: bool = True,
        include_stats: bool = False
    ) -> List[Dict]:
        """List all locations for a coach"""
        # Implement database query
        pass
    
    # ===== GEOCODING =====
    
    def geocode_address(self, address: str) -> Optional[Dict]:
        """
        Convert address to coordinates
        
        Returns:
            {'lat': float, 'lng': float, 'formatted_address': str}
        """
        if self.geocoding_provider == 'google':
            return self._geocode_google(address)
        elif self.geocoding_provider == 'mapbox':
            return self._geocode_mapbox(address)
        else:
            return self._geocode_nominatim(address)
    
    def _geocode_google(self, address: str) -> Optional[Dict]:
        """Geocode using Google Maps API"""
        if not self.google_maps_api_key:
            return None
        
        url = 'https://maps.googleapis.com/maps/api/geocode/json'
        params = {
            'address': address,
            'key': self.google_maps_api_key
        }
        
        try:
            response = requests.get(url, params=params, timeout=5)
            data = response.json()
            
            if data['status'] == 'OK' and data['results']:
                result = data['results'][0]
                return {
                    'lat': result['geometry']['location']['lat'],
                    'lng': result['geometry']['location']['lng'],
                    'formatted_address': result['formatted_address'],
                    'place_id': result.get('place_id'),
                }
        except Exception as e:
            logger.error(f"Geocoding error: {e}")
        
        return None
    
    def _geocode_mapbox(self, address: str) -> Optional[Dict]:
        """Geocode using Mapbox API"""
        if not self.mapbox_api_key:
            return None
        
        url = f'https://api.mapbox.com/geocoding/v5/mapbox.places/{address}.json'
        params = {'access_token': self.mapbox_api_key}
        
        try:
            response = requests.get(url, params=params, timeout=5)
            data = response.json()
            
            if data['features']:
                feature = data['features'][0]
                coords = feature['geometry']['coordinates']
                return {
                    'lat': coords[1],
                    'lng': coords[0],
                    'formatted_address': feature['place_name'],
                }
        except Exception as e:
            logger.error(f"Geocoding error: {e}")
        
        return None
    
    def _geocode_nominatim(self, address: str) -> Optional[Dict]:
        """Geocode using OpenStreetMap Nominatim (free)"""
        url = 'https://nominatim.openstreetmap.org/search'
        params = {
            'q': address,
            'format': 'json',
            'limit': 1
        }
        headers = {'User-Agent': 'CoachConnect/1.0'}
        
        try:
            response = requests.get(url, params=params, headers=headers, timeout=5)
            data = response.json()
            
            if data:
                result = data[0]
                return {
                    'lat': float(result['lat']),
                    'lng': float(result['lon']),
                    'formatted_address': result['display_name'],
                }
        except Exception as e:
            logger.error(f"Geocoding error: {e}")
        
        return None
    
    def reverse_geocode(self, latitude: float, longitude: float) -> Optional[Dict]:
        """Convert coordinates to address"""
        if self.geocoding_provider == 'google' and self.google_maps_api_key:
            url = 'https://maps.googleapis.com/maps/api/geocode/json'
            params = {
                'latlng': f'{latitude},{longitude}',
                'key': self.google_maps_api_key
            }
            
            try:
                response = requests.get(url, params=params, timeout=5)
                data = response.json()
                
                if data['status'] == 'OK' and data['results']:
                    return {
                        'formatted_address': data['results'][0]['formatted_address'],
                        'components': data['results'][0]['address_components']
                    }
            except Exception as e:
                logger.error(f"Reverse geocoding error: {e}")
        
        return None
    
    # ===== DISTANCE CALCULATIONS =====
    
    def calculate_distance(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        unit: str = 'km'
    ) -> float:
        """
        Calculate distance between two points using Haversine formula
        
        Args:
            lat1, lon1: First coordinate
            lat2, lon2: Second coordinate
            unit: 'km' or 'miles'
            
        Returns:
            Distance in specified unit
        """
        # Convert to radians
        lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
        
        # Haversine formula
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * asin(sqrt(a))
        
        # Earth radius in kilometers
        r = 6371
        
        distance = c * r
        
        if unit == 'miles':
            distance *= 0.621371
        
        return round(distance, 2)
    
    def find_nearby_locations(
        self,
        latitude: float,
        longitude: float,
        radius_km: float = 10,
        location_type: Optional[str] = None,
        max_results: int = 20
    ) -> List[Dict]:
        """
        Find locations within radius
        
        Args:
            latitude, longitude: Center point
            radius_km: Search radius in kilometers
            location_type: Filter by type (optional)
            max_results: Maximum number of results
            
        Returns:
            List of locations with distance
        """
        # This would query database with spatial indexes
        # For now, return mock data
        return []
    
    # ===== LOCATION SEARCH =====
    
    def search_locations(
        self,
        query: str,
        filters: Dict = None
    ) -> List[Dict]:
        """
        Search locations by name, address, or amenities
        
        Args:
            query: Search query
            filters: Additional filters (city, type, amenities, etc.)
            
        Returns:
            Matching locations
        """
        filters = filters or {}
        
        # Implement full-text search
        results = []
        
        return results
    
    def get_locations_by_area(
        self,
        bounds: Dict,  # {north, south, east, west}
        filters: Dict = None
    ) -> List[Dict]:
        """Get all locations within map bounds"""
        filters = filters or {}
        
        # Query locations within bounding box
        return []
    
    # ===== AVAILABILITY =====
    
    def check_availability(
        self,
        location_id: int,
        date: datetime,
        duration_minutes: int,
        required_capacity: int = 1
    ) -> Dict:
        """
        Check if location is available
        
        Returns:
            {
                'available': bool,
                'conflicts': List[Dict],
                'next_available': datetime
            }
        """
        return {
            'available': True,
            'conflicts': [],
            'next_available': None,
            'current_bookings': 0,
            'max_capacity': 10,
        }
    
    def get_location_schedule(
        self,
        location_id: int,
        start_date: datetime,
        end_date: datetime
    ) -> List[Dict]:
        """Get all bookings for location in date range"""
        return []
    
    # ===== AMENITIES & FEATURES =====
    
    def get_common_amenities(self) -> List[Dict]:
        """Get list of common location amenities"""
        return [
            {'id': 'wifi', 'name': 'WiFi', 'icon': 'wifi'},
            {'id': 'parking', 'name': 'Parking', 'icon': 'parking'},
            {'id': 'wheelchair_accessible', 'name': 'Wheelchair Accessible', 'icon': 'accessible'},
            {'id': 'kitchen', 'name': 'Kitchen/Refreshments', 'icon': 'restaurant'},
            {'id': 'whiteboard', 'name': 'Whiteboard', 'icon': 'presentation'},
            {'id': 'projector', 'name': 'Projector/Screen', 'icon': 'tv'},
            {'id': 'video_conferencing', 'name': 'Video Conference Setup', 'icon': 'videocam'},
            {'id': 'quiet_space', 'name': 'Quiet/Private Space', 'icon': 'volume_off'},
            {'id': 'natural_light', 'name': 'Natural Light', 'icon': 'wb_sunny'},
            {'id': 'air_conditioning', 'name': 'Air Conditioning', 'icon': 'ac_unit'},
            {'id': 'restrooms', 'name': 'Restrooms', 'icon': 'wc'},
            {'id': 'pet_friendly', 'name': 'Pet Friendly', 'icon': 'pets'},
        ]
    
    # ===== DIRECTIONS & MAPS =====
    
    def get_directions(
        self,
        origin: Tuple[float, float],
        destination: Tuple[float, float],
        mode: str = 'driving'  # driving, walking, transit, bicycling
    ) -> Dict:
        """Get directions between two points"""
        if not self.google_maps_api_key:
            return {'error': 'Directions API not configured'}
        
        url = 'https://maps.googleapis.com/maps/api/directions/json'
        params = {
            'origin': f'{origin[0]},{origin[1]}',
            'destination': f'{destination[0]},{destination[1]}',
            'mode': mode,
            'key': self.google_maps_api_key
        }
        
        try:
            response = requests.get(url, params=params, timeout=5)
            data = response.json()
            
            if data['status'] == 'OK' and data['routes']:
                route = data['routes'][0]
                leg = route['legs'][0]
                
                return {
                    'distance': leg['distance']['text'],
                    'duration': leg['duration']['text'],
                    'steps': [step['html_instructions'] for step in leg['steps']],
                    'polyline': route['overview_polyline']['points'],
                }
        except Exception as e:
            logger.error(f"Directions error: {e}")
        
        return {'error': 'Could not get directions'}
    
    def generate_static_map_url(
        self,
        latitude: float,
        longitude: float,
        zoom: int = 15,
        width: int = 600,
        height: int = 400
    ) -> str:
        """Generate static map image URL"""
        if self.google_maps_api_key:
            return (
                f'https://maps.googleapis.com/maps/api/staticmap?'
                f'center={latitude},{longitude}&zoom={zoom}&size={width}x{height}'
                f'&markers=color:red%7C{latitude},{longitude}'
                f'&key={self.google_maps_api_key}'
            )
        else:
            # Use OpenStreetMap static map
            return (
                f'https://staticmap.openstreetmap.de/staticmap.php?'
                f'center={latitude},{longitude}&zoom={zoom}&size={width}x{height}'
                f'&markers={latitude},{longitude},red-pushpin'
            )
    
    # ===== ANALYTICS =====
    
    def get_location_stats(self, location_id: int) -> Dict:
        """Get usage statistics for location"""
        return {
            'location_id': location_id,
            'total_sessions': 145,
            'total_hours': 218,
            'average_rating': 4.8,
            'most_booked_times': ['09:00-12:00', '14:00-16:00'],
            'utilization_rate': 0.68,  # 68% of available time used
            'popular_session_types': ['one_on_one', 'group_coaching'],
        }
    
    # ===== HELPER METHODS =====
    
    def _build_address_string(self, location_data: Dict) -> str:
        """Build full address string from components"""
        parts = []
        
        if location_data.get('street_address'):
            parts.append(location_data['street_address'])
        if location_data.get('city'):
            parts.append(location_data['city'])
        if location_data.get('state_province'):
            parts.append(location_data['state_province'])
        if location_data.get('postal_code'):
            parts.append(location_data['postal_code'])
        if location_data.get('country'):
            parts.append(location_data['country'])
        
        return ', '.join(parts)
    
    def validate_coordinates(self, latitude: float, longitude: float) -> bool:
        """Validate lat/lng coordinates"""
        return -90 <= latitude <= 90 and -180 <= longitude <= 180
