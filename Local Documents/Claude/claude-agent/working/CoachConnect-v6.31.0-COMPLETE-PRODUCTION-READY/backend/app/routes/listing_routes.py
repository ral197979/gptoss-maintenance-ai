"""
Listing Routes
Version: 1.0.0

Handles all listing operations (services, products, rentals, etc.)
Terminology adapts based on marketplace configuration.
"""

from flask import Blueprint, request, jsonify, g
from flask_jwt_extended import jwt_required, get_jwt_identity
from sqlalchemy import or_, and_
from datetime import datetime

from app.models.marketplace_models import db, Listing, ListingStatus, User, UserRole, Category
from app.config.marketplace_config import marketplace_config
from app.middleware.tenant_middleware import require_tenant

bp = Blueprint('listings', __name__)


def get_current_user():
    """Helper to get current user"""
    user_id = get_jwt_identity()
    return User.query.filter_by(id=user_id, tenant_id=g.tenant_id).first()


@bp.route('', methods=['GET'])
@require_tenant
def get_listings():
    """
    Get all active listings with filtering and pagination
    
    Query params:
    - category_id: Filter by category
    - provider_id: Filter by provider
    - min_price, max_price: Price range
    - q: Search query
    - location: Location filter
    - page: Page number (default: 1)
    - per_page: Items per page (default: 20)
    - sort: Sort by (price_asc, price_desc, rating, newest, popular)
    """
    try:
        # Build query - TENANT SCOPED
        query = Listing.query.filter_by(
            tenant_id=g.tenant_id,
            status=ListingStatus.ACTIVE,
            is_available=True
        )
        
        # Filters
        if request.args.get('category_id'):
            query = query.filter_by(category_id=int(request.args.get('category_id')))
        
        if request.args.get('provider_id'):
            query = query.filter_by(provider_id=int(request.args.get('provider_id')))
        
        if request.args.get('min_price'):
            query = query.filter(Listing.price >= float(request.args.get('min_price')))
        
        if request.args.get('max_price'):
            query = query.filter(Listing.price <= float(request.args.get('max_price')))
        
        # Search
        if request.args.get('q'):
            search = f"%{request.args.get('q')}%"
            query = query.filter(
                or_(
                    Listing.title.ilike(search),
                    Listing.description.ilike(search),
                    Listing.tags.contains([request.args.get('q')])
                )
            )
        
        # Sorting
        sort_by = request.args.get('sort', 'newest')
        if sort_by == 'price_asc':
            query = query.order_by(Listing.price.asc())
        elif sort_by == 'price_desc':
            query = query.order_by(Listing.price.desc())
        elif sort_by == 'rating':
            query = query.order_by(Listing.average_rating.desc())
        elif sort_by == 'popular':
            query = query.order_by(Listing.bookings_count.desc())
        else:  # newest
            query = query.order_by(Listing.created_at.desc())
        
        # Pagination
        page = int(request.args.get('page', 1))
        per_page = min(int(request.args.get('per_page', 20)), 100)
        
        paginated = query.paginate(page=page, per_page=per_page, error_out=False)
        
        return jsonify({
            'listings': [listing.to_dict(include_provider=True) for listing in paginated.items],
            'total': paginated.total,
            'page': page,
            'per_page': per_page,
            'pages': paginated.pages
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to fetch listings', 'message': str(e)}), 500


@bp.route('/<int:listing_id>', methods=['GET'])
def get_listing(listing_id):
    """Get single listing by ID"""
    try:
        listing = Listing.query.get(listing_id)
        
        if not listing:
            return jsonify({'error': 'Listing not found'}), 404
        
        # Increment view count
        listing.views_count += 1
        db.session.commit()
        
        return jsonify(listing.to_dict(include_provider=True)), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to fetch listing', 'message': str(e)}), 500


@bp.route('', methods=['POST'])
@jwt_required()
def create_listing():
    """
    Create a new listing (provider only)
    
    Body:
    {
        "title": "Service Title",
        "description": "Full description",
        "short_description": "Brief summary",
        "category_id": 1,
        "price": 50.00,
        "price_type": "hourly",
        "tags": ["tag1", "tag2"],
        "instant_booking_enabled": true
    }
    """
    try:
        user = get_current_user()
        
        # Check if user is provider
        if not user.is_provider:
            return jsonify({'error': 'Only providers can create listings'}), 403
        
        data = request.get_json()
        
        # Validate required fields
        required = ['title', 'description', 'price']
        if not all(field in data for field in required):
            return jsonify({'error': 'Missing required fields'}), 400
        
        # Create slug
        import re
        slug = re.sub(r'[^a-z0-9]+', '-', data['title'].lower()).strip('-')
        slug = f"{slug}-{datetime.utcnow().timestamp()}"
        
        # Create listing
        listing = Listing(
            provider_id=user.id,
            title=data['title'],
            slug=slug,
            description=data['description'],
            short_description=data.get('short_description'),
            category_id=data.get('category_id'),
            price=float(data['price']),
            price_type=data.get('price_type', marketplace_config.pricing_model.value),
            currency=data.get('currency', marketplace_config.currency),
            tags=data.get('tags', []),
            instant_booking_enabled=data.get('instant_booking_enabled', False),
            status=ListingStatus.DRAFT if data.get('draft') else ListingStatus.ACTIVE,
            service_location=data.get('service_location'),
            images=data.get('images', []),
            primary_image=data.get('primary_image'),
            min_booking_duration=data.get('min_booking_duration'),
            max_booking_duration=data.get('max_booking_duration'),
            metadata=data.get('metadata')
        )
        
        if listing.status == ListingStatus.ACTIVE:
            listing.published_at = datetime.utcnow()
        
        db.session.add(listing)
        db.session.commit()
        
        return jsonify({
            'message': 'Listing created successfully',
            'listing': listing.to_dict()
        }), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to create listing', 'message': str(e)}), 500


@bp.route('/<int:listing_id>', methods=['PUT', 'PATCH'])
@jwt_required()
def update_listing(listing_id):
    """Update listing (provider only, own listings)"""
    try:
        user = get_current_user()
        listing = Listing.query.get(listing_id)
        
        if not listing:
            return jsonify({'error': 'Listing not found'}), 404
        
        # Check ownership
        if listing.provider_id != user.id and user.role != UserRole.ADMIN:
            return jsonify({'error': 'Not authorized to update this listing'}), 403
        
        data = request.get_json()
        
        # Update fields
        updateable_fields = [
            'title', 'description', 'short_description', 'category_id',
            'price', 'price_type', 'tags', 'instant_booking_enabled',
            'service_location', 'images', 'primary_image',
            'min_booking_duration', 'max_booking_duration', 'metadata'
        ]
        
        for field in updateable_fields:
            if field in data:
                setattr(listing, field, data[field])
        
        listing.updated_at = datetime.utcnow()
        db.session.commit()
        
        return jsonify({
            'message': 'Listing updated successfully',
            'listing': listing.to_dict()
        }), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to update listing', 'message': str(e)}), 500


@bp.route('/<int:listing_id>', methods=['DELETE'])
@jwt_required()
def delete_listing(listing_id):
    """Delete listing (soft delete)"""
    try:
        user = get_current_user()
        listing = Listing.query.get(listing_id)
        
        if not listing:
            return jsonify({'error': 'Listing not found'}), 404
        
        # Check ownership
        if listing.provider_id != user.id and user.role != UserRole.ADMIN:
            return jsonify({'error': 'Not authorized to delete this listing'}), 403
        
        # Soft delete
        listing.status = ListingStatus.DELETED
        listing.is_available = False
        db.session.commit()
        
        return jsonify({'message': 'Listing deleted successfully'}), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to delete listing', 'message': str(e)}), 500


@bp.route('/<int:listing_id>/publish', methods=['POST'])
@jwt_required()
def publish_listing(listing_id):
    """Publish a draft listing"""
    try:
        user = get_current_user()
        listing = Listing.query.get(listing_id)
        
        if not listing:
            return jsonify({'error': 'Listing not found'}), 404
        
        if listing.provider_id != user.id:
            return jsonify({'error': 'Not authorized'}), 403
        
        listing.status = ListingStatus.ACTIVE
        listing.published_at = datetime.utcnow()
        db.session.commit()
        
        return jsonify({'message': 'Listing published successfully'}), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to publish listing', 'message': str(e)}), 500


@bp.route('/my-listings', methods=['GET'])
@jwt_required()
def get_my_listings():
    """Get current user's listings (provider only)"""
    try:
        user = get_current_user()
        
        if not user.is_provider:
            return jsonify({'error': 'Only providers have listings'}), 403
        
        listings = Listing.query.filter_by(provider_id=user.id).order_by(Listing.created_at.desc()).all()
        
        return jsonify({
            'listings': [listing.to_dict() for listing in listings]
        }), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to fetch listings', 'message': str(e)}), 500


@bp.route('/categories', methods=['GET'])
def get_categories():
    """Get all active categories"""
    try:
        categories = Category.query.filter_by(is_active=True, parent_id=None).order_by(Category.sort_order).all()
        
        result = []
        for category in categories:
            cat_dict = category.to_dict()
            cat_dict['subcategories'] = [sub.to_dict() for sub in category.subcategories if sub.is_active]
            result.append(cat_dict)
        
        return jsonify({'categories': result}), 200
        
    except Exception as e:
        return jsonify({'error': 'Failed to fetch categories', 'message': str(e)}), 500
