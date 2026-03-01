"""
Favorites Routes - User Favorites Management
CoachConnect v6.0.0

Handles user favorite listings (save/unsave/list)
"""

from flask import Blueprint, request, jsonify
from flask_jwt_extended import jwt_required, get_jwt_identity
from app import db
from app.models.marketplace_models import User
from app.models.marketplace_models import Listing
from app.models.favorite import Favorite
from datetime import datetime

favorites_bp = Blueprint('favorites', __name__, url_prefix='/api/favorites')


@favorites_bp.route('', methods=['GET'])
@jwt_required()
def get_favorites():
    """Get all favorites for current user"""
    try:
        user_id = get_jwt_identity()
        page = request.args.get('page', 1, type=int)
        per_page = request.args.get('per_page', 20, type=int)
        
        # Query favorites with listing details
        favorites_query = Favorite.query.filter_by(
            user_id=user_id,
            is_deleted=False
        ).order_by(Favorite.created_at.desc())
        
        favorites_paginated = favorites_query.paginate(
            page=page,
            per_page=per_page,
            error_out=False
        )
        
        favorites_data = []
        for favorite in favorites_paginated.items:
            listing = Listing.query.get(favorite.listing_id)
            if listing and not listing.is_deleted:
                favorites_data.append({
                    'id': favorite.id,
                    'listing_id': favorite.listing_id,
                    'listing': listing.to_dict(),
                    'created_at': favorite.created_at.isoformat(),
                    'notes': favorite.notes
                })
        
        return jsonify({
            'favorites': favorites_data,
            'total': favorites_paginated.total,
            'pages': favorites_paginated.pages,
            'current_page': page
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@favorites_bp.route('/<int:listing_id>', methods=['POST'])
@jwt_required()
def add_favorite(listing_id):
    """Add a listing to favorites"""
    try:
        user_id = get_jwt_identity()
        
        # Check if listing exists
        listing = Listing.query.get(listing_id)
        if not listing:
            return jsonify({'error': 'Listing not found'}), 404
        
        # Check if already favorited
        existing = Favorite.query.filter_by(
            user_id=user_id,
            listing_id=listing_id,
            is_deleted=False
        ).first()
        
        if existing:
            return jsonify({'message': 'Already in favorites', 'favorite_id': existing.id}), 200
        
        # Check if was previously deleted (restore it)
        deleted_favorite = Favorite.query.filter_by(
            user_id=user_id,
            listing_id=listing_id,
            is_deleted=True
        ).first()
        
        if deleted_favorite:
            deleted_favorite.is_deleted = False
            deleted_favorite.created_at = datetime.utcnow()
            db.session.commit()
            return jsonify({
                'message': 'Added to favorites',
                'favorite_id': deleted_favorite.id
            }), 201
        
        # Create new favorite
        data = request.get_json() or {}
        favorite = Favorite(
            user_id=user_id,
            listing_id=listing_id,
            notes=data.get('notes', '')
        )
        
        db.session.add(favorite)
        db.session.commit()
        
        return jsonify({
            'message': 'Added to favorites',
            'favorite_id': favorite.id
        }), 201
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@favorites_bp.route('/<int:listing_id>', methods=['DELETE'])
@jwt_required()
def remove_favorite(listing_id):
    """Remove a listing from favorites"""
    try:
        user_id = get_jwt_identity()
        
        favorite = Favorite.query.filter_by(
            user_id=user_id,
            listing_id=listing_id,
            is_deleted=False
        ).first()
        
        if not favorite:
            return jsonify({'error': 'Favorite not found'}), 404
        
        # Soft delete
        favorite.is_deleted = True
        favorite.deleted_at = datetime.utcnow()
        db.session.commit()
        
        return jsonify({'message': 'Removed from favorites'}), 200
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@favorites_bp.route('/check/<int:listing_id>', methods=['GET'])
@jwt_required()
def check_favorite(listing_id):
    """Check if a listing is favorited by current user"""
    try:
        user_id = get_jwt_identity()
        
        favorite = Favorite.query.filter_by(
            user_id=user_id,
            listing_id=listing_id,
            is_deleted=False
        ).first()
        
        return jsonify({
            'is_favorited': favorite is not None,
            'favorite_id': favorite.id if favorite else None
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@favorites_bp.route('/stats', methods=['GET'])
@jwt_required()
def get_favorites_stats():
    """Get favorites statistics for current user"""
    try:
        user_id = get_jwt_identity()
        
        total_favorites = Favorite.query.filter_by(
            user_id=user_id,
            is_deleted=False
        ).count()
        
        # Get favorites by category
        favorites = Favorite.query.filter_by(
            user_id=user_id,
            is_deleted=False
        ).all()
        
        categories = {}
        for favorite in favorites:
            listing = Listing.query.get(favorite.listing_id)
            if listing and not listing.is_deleted:
                category = listing.category
                categories[category] = categories.get(category, 0) + 1
        
        return jsonify({
            'total_favorites': total_favorites,
            'categories': categories
        }), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
