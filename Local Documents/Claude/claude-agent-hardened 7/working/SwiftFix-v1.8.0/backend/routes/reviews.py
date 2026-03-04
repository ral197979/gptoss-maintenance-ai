"""
SwiftFix Reviews & Ratings System v25.9.1
==========================================
Added: review photo upload (up to 5 photos per review, 5 MB each, images only).
All existing routes unchanged — new routes appended.
"""
from flask import Blueprint, request, jsonify, current_app
from functools import wraps
from datetime import datetime
from sqlalchemy import desc, func
from backend.models import db
from backend.models.service_request import ServiceRequest
from backend.models.provider import Provider
from backend.models.user import User
from backend.middleware.auth import require_auth
from flask import g as _g

reviews_bp = Blueprint('reviews', __name__)


def _current_user_for_route():
    uid = getattr(_g, 'user_id', None)
    if not uid:
        return None
    return User.query.get(uid)


# ─── Models ───────────────────────────────────────────────────────────────────

from backend.models import BaseModel, TimestampMixin
from sqlalchemy.orm import validates


class Review(BaseModel, TimestampMixin):
    """Service reviews and ratings"""
    __tablename__ = 'reviews'

    user_id              = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    provider_id          = db.Column(db.Integer, db.ForeignKey('providers.id'), nullable=False, index=True)
    service_request_id   = db.Column(db.Integer, db.ForeignKey('service_requests.id'), nullable=False, unique=True, index=True)
    rating               = db.Column(db.Integer, nullable=False)
    title                = db.Column(db.String(200), nullable=True)
    comment              = db.Column(db.Text, nullable=True)
    quality_rating       = db.Column(db.Integer, nullable=True)
    timeliness_rating    = db.Column(db.Integer, nullable=True)
    communication_rating = db.Column(db.Integer, nullable=True)
    value_rating         = db.Column(db.Integer, nullable=True)
    provider_response    = db.Column(db.Text, nullable=True)
    provider_responded_at = db.Column(db.DateTime, nullable=True)
    is_verified          = db.Column(db.Boolean, default=True, nullable=False)
    is_hidden            = db.Column(db.Boolean, default=False, nullable=False)
    helpful_count        = db.Column(db.Integer, default=0, nullable=False)

    user             = db.relationship('User', backref='reviews')
    provider         = db.relationship('Provider', backref='reviews')
    service_request  = db.relationship('ServiceRequest', backref='booking_review', uselist=False)
    photos           = db.relationship('ReviewPhoto', backref='review',
                                       cascade='all, delete-orphan',
                                       order_by='ReviewPhoto.sort_order')

    __table_args__ = (
        db.CheckConstraint('rating >= 1 AND rating <= 5', name='valid_rating'),
        db.CheckConstraint('quality_rating IS NULL OR (quality_rating >= 1 AND quality_rating <= 5)', name='valid_quality_rating'),
        db.CheckConstraint('timeliness_rating IS NULL OR (timeliness_rating >= 1 AND timeliness_rating <= 5)', name='valid_timeliness_rating'),
        db.CheckConstraint('communication_rating IS NULL OR (communication_rating >= 1 AND communication_rating <= 5)', name='valid_communication_rating'),
        db.CheckConstraint('value_rating IS NULL OR (value_rating >= 1 AND value_rating <= 5)', name='valid_value_rating'),
        db.Index('idx_provider_rating', 'provider_id', 'rating'),
        db.Index('idx_created_at', 'created_at'),
    )

    @validates('rating', 'quality_rating', 'timeliness_rating', 'communication_rating', 'value_rating')
    def validate_rating(self, key, value):
        if value is not None and (value < 1 or value > 5):
            raise ValueError(f'{key} must be between 1 and 5')
        return value

    def to_dict(self, include_user=True):
        data = {
            'id': self.id,
            'provider_id': self.provider_id,
            'service_request_id': self.service_request_id,
            'rating': self.rating,
            'title': self.title,
            'comment': self.comment,
            'quality_rating': self.quality_rating,
            'timeliness_rating': self.timeliness_rating,
            'communication_rating': self.communication_rating,
            'value_rating': self.value_rating,
            'provider_response': self.provider_response,
            'provider_responded_at': self.provider_responded_at.isoformat() if self.provider_responded_at else None,
            'is_verified': self.is_verified,
            'helpful_count': self.helpful_count,
            'created_at': self.created_at.isoformat(),
            'updated_at': self.updated_at.isoformat(),
            # Photos — list of dicts with url, caption, dimensions
            'photos': [p.to_dict() for p in (self.photos or [])],
            'photo_count': len(self.photos or []),
        }
        if include_user:
            user = User.query.get(self.user_id)
            if user:
                data['user'] = {
                    'id': user.id,
                    'name': user.full_name,
                    'email': user.email[:3] + '***@' + user.email.split('@')[1],
                }
        return data


class ReviewPhoto(db.Model):
    """Photo attached to a review — up to 5 per review."""
    __tablename__ = 'review_photos'

    id                = db.Column(db.Integer, primary_key=True)
    review_id         = db.Column(db.Integer, db.ForeignKey('reviews.id', ondelete='CASCADE'), nullable=False, index=True)
    user_id           = db.Column(db.Integer, db.ForeignKey('users.id', ondelete='CASCADE'), nullable=False)
    filename          = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255), nullable=True)
    file_path         = db.Column(db.String(500), nullable=False)
    url               = db.Column(db.String(500), nullable=True)
    file_size         = db.Column(db.Integer, nullable=True)
    mime_type         = db.Column(db.String(100), nullable=True)
    width             = db.Column(db.Integer, nullable=True)
    height            = db.Column(db.Integer, nullable=True)
    caption           = db.Column(db.String(300), nullable=True)
    sort_order        = db.Column(db.Integer, default=0, nullable=False)
    created_at        = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)

    def to_dict(self):
        return {
            'id': self.id,
            'review_id': self.review_id,
            'url': self.url or f"/uploads/reviews/{self.filename}",
            'original_filename': self.original_filename,
            'file_size': self.file_size,
            'mime_type': self.mime_type,
            'width': self.width,
            'height': self.height,
            'caption': self.caption,
            'sort_order': self.sort_order,
            'created_at': self.created_at.isoformat(),
        }


# ─── Constants ────────────────────────────────────────────────────────────────

MAX_PHOTOS_PER_REVIEW = 5
MAX_PHOTO_SIZE_BYTES  = 5 * 1024 * 1024   # 5 MB
ALLOWED_PHOTO_EXTS    = {'jpg', 'jpeg', 'png', 'webp', 'gif'}


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _build_photo_url(filename: str) -> str:
    """Build the public URL for a review photo."""
    base = current_app.config.get('FRONTEND_URL', '') or ''
    return f"{base}/uploads/reviews/{filename}"


def _try_get_image_dimensions(file_path: str):
    """Try to read image dimensions. Returns (w, h) or (None, None)."""
    try:
        from PIL import Image
        with Image.open(file_path) as img:
            return img.size   # (width, height)
    except Exception:
        pass
    return None, None


# ─── Existing routes (unchanged) ──────────────────────────────────────────────

@reviews_bp.route('/submit', methods=['POST'])
@require_auth
def submit_review():
    """Submit a review for a completed service"""
    try:
        data = request.get_json() or {}
        if not data or not isinstance(data, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400

        required_fields = ['service_request_id', 'rating']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'{field} is required'}), 400

        # Validate rating is a number between 1 and 5
        try:
            rating_val = int(data['rating'])
        except (TypeError, ValueError):
            return jsonify({'error': 'rating must be an integer between 1 and 5'}), 400
        if rating_val < 1 or rating_val > 5:
            return jsonify({'error': 'rating must be between 1 and 5'}), 400
        data['rating'] = rating_val

        # Validate optional sub-ratings
        for sub in ('quality_rating', 'timeliness_rating', 'communication_rating', 'value_rating'):
            if sub in data and data[sub] is not None:
                try:
                    sv = int(data[sub])
                except (TypeError, ValueError):
                    return jsonify({'error': f'{sub} must be an integer between 1 and 5'}), 400
                if sv < 1 or sv > 5:
                    return jsonify({'error': f'{sub} must be between 1 and 5'}), 400
                data[sub] = sv

        # Validate optional text fields
        for txt in ('title', 'comment'):
            if txt in data and data[txt] is not None:
                if not isinstance(data[txt], str) or len(data[txt]) > 2000:
                    return jsonify({'error': f'{txt} must be a string of 2000 characters or fewer'}), 400

        service_req = ServiceRequest.query.get(data['service_request_id'])
        if not service_req:
            return jsonify({'error': 'Service request not found'}), 404
        if service_req.user_id != _current_user_for_route().id:
            return jsonify({'error': 'Not authorized to review this service'}), 403
        if service_req.status != 'completed':
            return jsonify({'error': 'Can only review completed services'}), 400

        existing_review = Review.query.filter_by(service_request_id=service_req.id).first()
        if existing_review:
            return jsonify({'error': 'Already reviewed this service'}), 409

        review = Review(
            user_id=_current_user_for_route().id,
            provider_id=service_req.provider_id,
            service_request_id=service_req.id,
            rating=data['rating'],
            title=data.get('title'),
            comment=data.get('comment'),
            quality_rating=data.get('quality_rating'),
            timeliness_rating=data.get('timeliness_rating'),
            communication_rating=data.get('communication_rating'),
            value_rating=data.get('value_rating'),
            is_verified=True,
        )
        db.session.add(review)

        provider = Provider.query.get(service_req.provider_id)
        if provider:
            all_reviews = Review.query.filter_by(provider_id=provider.id).all()
            total_rating = sum(r.rating for r in all_reviews) + review.rating
            review_count = len(all_reviews) + 1
            provider.rating = total_rating / review_count
            provider.total_reviews = review_count

        db.session.commit()
        return jsonify({'message': 'Review submitted successfully', 'review': review.to_dict()}), 201

    except ValueError:
        return jsonify({'error': 'Invalid review data'}), 400
    except Exception as e:
        db.session.rollback()
        current_app.logger.error("submit_review error: %s", e, exc_info=True)
        return jsonify({'error': 'Failed to submit review'}), 500


@reviews_bp.route('/provider/<int:provider_id>', methods=['GET'])
def get_provider_reviews(provider_id):
    """Get all reviews for a provider"""
    try:
        try:
            page    = int(request.args.get('page', 1))
            per_page = int(request.args.get('per_page', 20))
        except (TypeError, ValueError):
            return jsonify({'error': 'page and per_page must be integers'}), 400
        sort    = request.args.get('sort', 'recent')

        query = Review.query.filter_by(provider_id=provider_id, is_hidden=False)
        if sort == 'recent':
            query = query.order_by(desc(Review.created_at))
        elif sort == 'rating_high':
            query = query.order_by(desc(Review.rating), desc(Review.created_at))
        elif sort == 'rating_low':
            query = query.order_by(Review.rating, desc(Review.created_at))
        elif sort == 'helpful':
            query = query.order_by(desc(Review.helpful_count), desc(Review.created_at))
        elif sort == 'has_photos':
            # Show reviews with photos first
            from sqlalchemy import exists
            query = query.order_by(
                desc(exists().where(ReviewPhoto.review_id == Review.id)),
                desc(Review.created_at),
            )

        pagination = query.paginate(page=page, per_page=per_page, error_out=False)

        rating_dist = db.session.query(
            Review.rating, func.count(Review.id).label('count')
        ).filter_by(provider_id=provider_id, is_hidden=False).group_by(Review.rating).all()
        distribution = {str(i): 0 for i in range(1, 6)}
        for r, c in rating_dist:
            distribution[str(r)] = c

        avg_ratings = db.session.query(
            func.avg(Review.quality_rating).label('quality'),
            func.avg(Review.timeliness_rating).label('timeliness'),
            func.avg(Review.communication_rating).label('communication'),
            func.avg(Review.value_rating).label('value'),
        ).filter_by(provider_id=provider_id, is_hidden=False).first()

        # Count reviews that have at least one photo
        photo_review_count = db.session.query(func.count(func.distinct(ReviewPhoto.review_id)))\
            .join(Review, ReviewPhoto.review_id == Review.id)\
            .filter(Review.provider_id == provider_id, Review.is_hidden == False).scalar() or 0

        return jsonify({
            'reviews': [r.to_dict() for r in pagination.items],
            'total': pagination.total,
            'pages': pagination.pages,
            'current_page': page,
            'photo_review_count': photo_review_count,
            'rating_distribution': distribution,
            'average_ratings': {
                'quality':       float(avg_ratings.quality)       if avg_ratings.quality       else None,
                'timeliness':    float(avg_ratings.timeliness)    if avg_ratings.timeliness    else None,
                'communication': float(avg_ratings.communication) if avg_ratings.communication else None,
                'value':         float(avg_ratings.value)         if avg_ratings.value         else None,
            },
        }), 200
    except Exception as e:
        current_app.logger.error("get_provider_reviews error: %s", e, exc_info=True)
        return jsonify({'error': 'Failed to fetch reviews'}), 500


@reviews_bp.route('/<int:review_id>', methods=['GET'])
def get_review(review_id):
    review = Review.query.get(review_id)
    if not review or review.is_hidden:
        return jsonify({'error': 'Review not found'}), 404
    return jsonify({'review': review.to_dict()}), 200


@reviews_bp.route('/<int:review_id>/helpful', methods=['POST'])
@require_auth
def mark_helpful(review_id):
    try:
        review = Review.query.get(review_id)
        if not review:
            return jsonify({'error': 'Review not found'}), 404
        review.helpful_count += 1
        db.session.commit()
        return jsonify({'message': 'Marked as helpful', 'helpful_count': review.helpful_count}), 200
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to mark as helpful'}), 500


@reviews_bp.route('/<int:review_id>/update', methods=['PUT'])
@require_auth
def update_review(review_id):
    try:
        review = Review.query.get(review_id)
        if not review:
            return jsonify({'error': 'Review not found'}), 404
        if review.user_id != _current_user_for_route().id:
            return jsonify({'error': 'Not authorized'}), 403

        data = request.get_json() or {}
        for field in ('rating', 'title', 'comment', 'quality_rating',
                      'timeliness_rating', 'communication_rating', 'value_rating'):
            if field in data:
                setattr(review, field, data[field])

        db.session.commit()

        provider = Provider.query.get(review.provider_id)
        if provider:
            all_reviews = Review.query.filter_by(provider_id=provider.id).all()
            if all_reviews:
                provider.rating = sum(r.rating for r in all_reviews) / len(all_reviews)
        db.session.commit()

        return jsonify({'message': 'Review updated', 'review': review.to_dict()}), 200
    except ValueError:
        return jsonify({'error': 'Invalid review data'}), 400
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to update review'}), 500


@reviews_bp.route('/my-reviews', methods=['GET'])
@require_auth
def get_my_reviews():
    reviews = Review.query.filter_by(user_id=_current_user_for_route().id)\
        .order_by(desc(Review.created_at)).all()
    return jsonify({'reviews': [r.to_dict() for r in reviews]}), 200


@reviews_bp.route('/pending', methods=['GET'])
@require_auth
def get_pending_reviews():
    try:
        completed = ServiceRequest.query.filter_by(
            user_id=_current_user_for_route().id, status='completed').all()
        reviewed_ids = {r.service_request_id for r in
                        Review.query.filter_by(user_id=_current_user_for_route().id).all()}
        pending = [r for r in completed if r.id not in reviewed_ids]
        return jsonify({'pending_reviews': [r.to_dict() for r in pending]}), 200
    except Exception:
        return jsonify({'error': 'Failed to fetch pending reviews'}), 500


@reviews_bp.route('/<int:review_id>/respond', methods=['POST'])
@require_auth
def respond_to_review(review_id):
    try:
        provider = Provider.query.filter_by(user_id=_g.user_id).first()
        if not provider:
            return jsonify({'error': 'Provider authentication required'}), 401

        review = Review.query.get(review_id)
        if not review:
            return jsonify({'error': 'Review not found'}), 404
        if review.provider_id != provider.id:
            return jsonify({'error': 'Not authorized'}), 403

        data = request.get_json() or {}
        if not data or not isinstance(data, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        response_text = data.get('response')
        if not response_text or not isinstance(response_text, str):
            return jsonify({'error': 'Response text is required'}), 400
        if len(response_text) > 2000:
            return jsonify({'error': 'Response must be 2000 characters or fewer'}), 400

        review.provider_response = response_text
        review.provider_responded_at = datetime.utcnow()
        db.session.commit()
        return jsonify({'message': 'Response added', 'review': review.to_dict()}), 200
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to add response'}), 500


# ─── NEW: Photo upload routes ─────────────────────────────────────────────────

@reviews_bp.route('/<int:review_id>/photos', methods=['POST'])
@require_auth
def upload_review_photos(review_id):
    """
    Upload 1–5 photos to an existing review.

    Request: multipart/form-data
      - photos: one or more image files (jpg, jpeg, png, webp, gif)
      - captions[]: optional caption per photo (same index order as files)

    Returns: updated review dict with photos list.

    Rules:
      - Only the review author can add photos.
      - Max 5 photos total per review (existing + new).
      - Max 5 MB per file.
      - Images only (validated by magic bytes via file_upload util).
    """
    try:
        review = Review.query.get(review_id)
        if not review:
            return jsonify({'error': 'Review not found'}), 404
        if review.user_id != _current_user_for_route().id:
            return jsonify({'error': 'Not authorized — only the reviewer can add photos'}), 403

        existing_count = ReviewPhoto.query.filter_by(review_id=review_id).count()
        if existing_count >= MAX_PHOTOS_PER_REVIEW:
            return jsonify({
                'error': f'Maximum {MAX_PHOTOS_PER_REVIEW} photos per review already reached'
            }), 400

        files = request.files.getlist('photos')
        if not files or all(f.filename == '' for f in files):
            return jsonify({'error': 'No photo files provided'}), 400

        captions = request.form.getlist('captions[]')
        allowed_new = MAX_PHOTOS_PER_REVIEW - existing_count
        files = files[:allowed_new]   # silently cap

        from backend.utils.file_upload import save_uploaded_file, allowed_file

        uploaded = []
        errors = []

        for idx, file in enumerate(files):
            if not file or not file.filename:
                continue

            # Extension check — images only
            ext = file.filename.rsplit('.', 1)[-1].lower() if '.' in file.filename else ''
            if ext not in ALLOWED_PHOTO_EXTS:
                errors.append(f"{file.filename}: not an allowed image type ({', '.join(ALLOWED_PHOTO_EXTS)})")
                continue

            # Size check
            file.seek(0, 2)
            size = file.tell()
            file.seek(0)
            if size > MAX_PHOTO_SIZE_BYTES:
                errors.append(f"{file.filename}: exceeds 5 MB limit ({size / 1024 / 1024:.1f} MB)")
                continue

            try:
                file_path, file_info = save_uploaded_file(file, category='reviews')
            except ValueError as ve:
                errors.append(f"{file.filename}: {ve}")
                continue

            # Try to read dimensions (optional — Pillow not required)
            width, height = _try_get_image_dimensions(file_path)

            caption = captions[idx] if idx < len(captions) else None
            photo_url = _build_photo_url(file_info['unique_filename'])

            photo = ReviewPhoto(
                review_id=review_id,
                user_id=_current_user_for_route().id,
                filename=file_info['unique_filename'],
                original_filename=file_info['filename'],
                file_path=file_path,
                url=photo_url,
                file_size=file_info['size'],
                mime_type=file_info['mime_type'],
                width=width,
                height=height,
                caption=caption,
                sort_order=existing_count + len(uploaded),
            )
            db.session.add(photo)
            uploaded.append(photo)

        if not uploaded and errors:
            return jsonify({'error': 'No photos uploaded', 'details': errors}), 400

        db.session.commit()
        db.session.refresh(review)

        return jsonify({
            'message': f'{len(uploaded)} photo(s) uploaded successfully',
            'uploaded_count': len(uploaded),
            'errors': errors,
            'review': review.to_dict(),
        }), 201

    except Exception as e:
        db.session.rollback()
        current_app.logger.error("upload_review_photos error: %s", e, exc_info=True)
        return jsonify({'error': 'Photo upload failed'}), 500


@reviews_bp.route('/<int:review_id>/photos/<int:photo_id>', methods=['DELETE'])
@require_auth
def delete_review_photo(review_id, photo_id):
    """
    Delete a specific photo from a review.
    Only the review author can delete their photos.
    """
    try:
        photo = ReviewPhoto.query.filter_by(id=photo_id, review_id=review_id).first()
        if not photo:
            return jsonify({'error': 'Photo not found'}), 404

        review = Review.query.get(review_id)
        if not review or review.user_id != _current_user_for_route().id:
            return jsonify({'error': 'Not authorized'}), 403

        # Delete physical file
        from backend.utils.file_upload import delete_file
        delete_file(photo.file_path)

        db.session.delete(photo)

        # Re-number sort_order for remaining photos
        remaining = ReviewPhoto.query.filter_by(review_id=review_id)\
            .order_by(ReviewPhoto.sort_order).all()
        for i, p in enumerate(remaining):
            p.sort_order = i

        db.session.commit()
        db.session.refresh(review)

        return jsonify({
            'message': 'Photo deleted',
            'review': review.to_dict(),
        }), 200

    except Exception as e:
        db.session.rollback()
        current_app.logger.error("delete_review_photo error: %s", e, exc_info=True)
        return jsonify({'error': 'Failed to delete photo'}), 500


@reviews_bp.route('/<int:review_id>/photos/<int:photo_id>/caption', methods=['PATCH'])
@require_auth
def update_photo_caption(review_id, photo_id):
    """Update the caption on a review photo."""
    try:
        photo = ReviewPhoto.query.filter_by(id=photo_id, review_id=review_id).first()
        if not photo:
            return jsonify({'error': 'Photo not found'}), 404

        review = Review.query.get(review_id)
        if not review or review.user_id != _current_user_for_route().id:
            return jsonify({'error': 'Not authorized'}), 403

        data = request.get_json() or {}
        caption = data.get('caption', '')
        if len(caption) > 300:
            return jsonify({'error': 'Caption max 300 characters'}), 400

        photo.caption = caption
        db.session.commit()
        return jsonify({'message': 'Caption updated', 'photo': photo.to_dict()}), 200

    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to update caption'}), 500


@reviews_bp.route('/<int:review_id>/photos/reorder', methods=['PUT'])
@require_auth
def reorder_review_photos(review_id):
    """
    Reorder photos on a review.
    Body: { "photo_ids": [id1, id2, id3] }  — array in desired display order.
    """
    try:
        review = Review.query.get(review_id)
        if not review or review.user_id != _current_user_for_route().id:
            return jsonify({'error': 'Not authorized'}), 403

        data = request.get_json() or {}
        photo_ids = data.get('photo_ids', [])
        if not photo_ids:
            return jsonify({'error': 'photo_ids array required'}), 400

        for order, pid in enumerate(photo_ids):
            photo = ReviewPhoto.query.filter_by(id=pid, review_id=review_id).first()
            if photo:
                photo.sort_order = order

        db.session.commit()
        db.session.refresh(review)
        return jsonify({'message': 'Photos reordered', 'review': review.to_dict()}), 200

    except Exception as e:
        db.session.rollback()
        return jsonify({'error': 'Failed to reorder photos'}), 500
