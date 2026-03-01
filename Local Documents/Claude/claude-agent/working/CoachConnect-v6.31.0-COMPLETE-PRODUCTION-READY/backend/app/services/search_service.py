"""
Search Service
Version: 3.0.0

Advanced search functionality using Elasticsearch
"""

import os
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class SearchService:
    """Elasticsearch-powered advanced search service"""
    
    def __init__(self):
        self.es_url = os.getenv('ELASTICSEARCH_URL', '')
        self.index_name = 'marketplace_listings'
        self.enabled = bool(self.es_url)
        self.es = None
        
        if self.enabled:
            try:
                from elasticsearch import Elasticsearch
                self.es = Elasticsearch([self.es_url])
                # Create index if it doesn't exist
                if not self.es.indices.exists(index=self.index_name):
                    self._create_index()
                logger.info("Elasticsearch search service initialized")
            except ImportError:
                logger.error("Elasticsearch not installed. Install with: pip install elasticsearch")
                self.enabled = False
            except Exception as e:
                logger.error(f"Failed to connect to Elasticsearch: {e}")
                self.enabled = False
        else:
            logger.warning("Elasticsearch not configured. Advanced search disabled.")
    
    def _create_index(self):
        """Create Elasticsearch index with mapping"""
        mapping = {
            "mappings": {
                "properties": {
                    "listing_id": {"type": "integer"},
                    "title": {"type": "text", "analyzer": "english"},
                    "description": {"type": "text", "analyzer": "english"},
                    "category": {"type": "keyword"},
                    "price": {"type": "float"},
                    "location": {"type": "geo_point"},
                    "provider_id": {"type": "integer"},
                    "provider_name": {"type": "text"},
                    "rating": {"type": "float"},
                    "tags": {"type": "keyword"},
                    "status": {"type": "keyword"},
                    "created_at": {"type": "date"},
                    "updated_at": {"type": "date"}
                }
            }
        }
        
        self.es.indices.create(index=self.index_name, body=mapping)
        logger.info(f"Created Elasticsearch index: {self.index_name}")
    
    def index_listing(self, listing) -> bool:
        """
        Index a listing in Elasticsearch
        
        Args:
            listing: Listing model instance
        
        Returns:
            bool: Success status
        """
        if not self.enabled:
            return False
        
        try:
            doc = {
                "listing_id": listing.id,
                "title": listing.title,
                "description": listing.description,
                "category": listing.category,
                "price": float(listing.price),
                "location": {
                    "lat": listing.latitude,
                    "lon": listing.longitude
                } if listing.latitude and listing.longitude else None,
                "provider_id": listing.provider_id,
                "provider_name": listing.provider.display_name if listing.provider else None,
                "rating": float(listing.rating) if listing.rating else 0,
                "tags": listing.tags if hasattr(listing, 'tags') else [],
                "status": listing.status.value if hasattr(listing.status, 'value') else str(listing.status),
                "created_at": listing.created_at.isoformat() if listing.created_at else None,
                "updated_at": listing.updated_at.isoformat() if listing.updated_at else None
            }
            
            self.es.index(index=self.index_name, id=listing.id, document=doc)
            logger.info(f"Indexed listing {listing.id}")
            return True
        
        except Exception as e:
            logger.error(f"Failed to index listing {listing.id}: {e}")
            return False
    
    def delete_listing(self, listing_id: int) -> bool:
        """Remove listing from index"""
        if not self.enabled:
            return False
        
        try:
            self.es.delete(index=self.index_name, id=listing_id)
            logger.info(f"Deleted listing {listing_id} from index")
            return True
        except Exception as e:
            logger.error(f"Failed to delete listing from index: {e}")
            return False
    
    def search(
        self,
        query: str,
        filters: Optional[Dict] = None,
        sort_by: str = '_score',
        page: int = 1,
        page_size: int = 20
    ) -> Dict[str, Any]:
        """
        Advanced search with filters
        
        Args:
            query: Search query string
            filters: Optional filters (category, price_range, location, etc.)
            sort_by: Sort field
            page: Page number
            page_size: Results per page
        
        Returns:
            Dict with search results and metadata
        """
        if not self.enabled:
            return self._fallback_search(query, filters, page, page_size)
        
        try:
            # Build search query
            search_query = {
                "query": {
                    "bool": {
                        "must": [],
                        "filter": []
                    }
                },
                "from": (page - 1) * page_size,
                "size": page_size,
                "sort": [
                    {sort_by: "desc"} if sort_by != '_score' else {"_score": "desc"}
                ]
            }
            
            # Add text search
            if query:
                search_query["query"]["bool"]["must"].append({
                    "multi_match": {
                        "query": query,
                        "fields": ["title^3", "description", "tags^2"],
                        "fuzziness": "AUTO"
                    }
                })
            else:
                search_query["query"]["bool"]["must"].append({"match_all": {}})
            
            # Apply filters
            if filters:
                if 'category' in filters:
                    search_query["query"]["bool"]["filter"].append({
                        "term": {"category": filters['category']}
                    })
                
                if 'price_min' in filters or 'price_max' in filters:
                    price_range = {}
                    if 'price_min' in filters:
                        price_range['gte'] = filters['price_min']
                    if 'price_max' in filters:
                        price_range['lte'] = filters['price_max']
                    search_query["query"]["bool"]["filter"].append({
                        "range": {"price": price_range}
                    })
                
                if 'location' in filters and 'distance' in filters:
                    search_query["query"]["bool"]["filter"].append({
                        "geo_distance": {
                            "distance": filters['distance'],
                            "location": filters['location']
                        }
                    })
                
                if 'min_rating' in filters:
                    search_query["query"]["bool"]["filter"].append({
                        "range": {"rating": {"gte": filters['min_rating']}}
                    })
            
            # Execute search
            result = self.es.search(index=self.index_name, body=search_query)
            
            # Format results
            hits = result['hits']['hits']
            listings = [
                {
                    'id': hit['_source']['listing_id'],
                    'score': hit['_score'],
                    **hit['_source']
                }
                for hit in hits
            ]
            
            return {
                'results': listings,
                'total': result['hits']['total']['value'],
                'page': page,
                'page_size': page_size,
                'query': query,
                'filters': filters
            }
        
        except Exception as e:
            logger.error(f"Search error: {e}")
            return self._fallback_search(query, filters, page, page_size)
    
    def _fallback_search(
        self,
        query: str,
        filters: Optional[Dict],
        page: int,
        page_size: int
    ) -> Dict[str, Any]:
        """Fallback to database search when Elasticsearch is unavailable"""
        from app.models.marketplace_models import Listing, ListingStatus
        
        # Simple database query
        db_query = Listing.query.filter_by(status=ListingStatus.ACTIVE)
        
        if query:
            db_query = db_query.filter(
                (Listing.title.ilike(f'%{query}%')) | 
                (Listing.description.ilike(f'%{query}%'))
            )
        
        if filters:
            if 'category' in filters:
                db_query = db_query.filter_by(category=filters['category'])
            if 'price_min' in filters:
                db_query = db_query.filter(Listing.price >= filters['price_min'])
            if 'price_max' in filters:
                db_query = db_query.filter(Listing.price <= filters['price_max'])
        
        # Paginate
        total = db_query.count()
        listings = db_query.offset((page - 1) * page_size).limit(page_size).all()
        
        return {
            'results': [
                {
                    'id': l.id,
                    'listing_id': l.id,
                    'title': l.title,
                    'description': l.description,
                    'price': float(l.price),
                    'category': l.category
                }
                for l in listings
            ],
            'total': total,
            'page': page,
            'page_size': page_size,
            'query': query,
            'filters': filters,
            'fallback': True
        }
    
    def suggest(self, query: str, limit: int = 5) -> List[str]:
        """Get search suggestions/autocomplete"""
        if not self.enabled:
            return []
        
        try:
            result = self.es.search(
                index=self.index_name,
                body={
                    "suggest": {
                        "listing-suggest": {
                            "prefix": query,
                            "completion": {
                                "field": "title.suggest",
                                "size": limit
                            }
                        }
                    }
                }
            )
            
            suggestions = []
            for option in result['suggest']['listing-suggest'][0]['options']:
                suggestions.append(option['text'])
            
            return suggestions
        
        except Exception as e:
            logger.error(f"Suggestion error: {e}")
            return []
