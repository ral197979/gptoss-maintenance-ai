"""
Offline Sync API Routes - v6.11.0
Endpoints for background sync, conflict resolution, and offline caching
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import datetime, date

from app.models.marketplace_models import db, User
from app.services.offline_sync_service import OfflineSyncService

offline_sync_bp = Blueprint('offline_sync', __name__, url_prefix='/api/v1/offline')


# Sync Queue Management

@offline_sync_bp.route('/sync/queue', methods=['POST'])
@jwt_required()
def queue_sync_operation():
    """Add operation to sync queue"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        # Parse client timestamp
        client_timestamp = datetime.fromisoformat(data.get('client_timestamp').replace('Z', '+00:00'))
        
        queue_item = OfflineSyncService.queue_operation(
            user_id=current_user_id,
            device_id=data.get('device_id'),
            operation_type=data.get('operation_type'),
            entity_type=data.get('entity_type'),
            entity_id=data.get('entity_id'),
            operation_data=data.get('operation_data'),
            client_timestamp=client_timestamp,
            sequence_number=data.get('sequence_number')
        )
        
        return jsonify({'success': True, 'data': queue_item.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error queuing operation: {str(e)}")
        return jsonify({'error': 'Failed to queue operation'}), 500


@offline_sync_bp.route('/sync/process', methods=['POST'])
@jwt_required()
def process_sync():
    """Process sync queue"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json() or {}
        
        result = OfflineSyncService.process_sync_queue(
            user_id=current_user_id,
            device_id=data.get('device_id'),
            sync_session_id=data.get('sync_session_id')
        )
        
        return jsonify({
            'success': True,
            'data': {
                'synced': result['synced'],
                'failed': result['failed'],
                'conflicts': result['conflicts']
            }
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error processing sync: {str(e)}")
        return jsonify({'error': 'Failed to process sync'}), 500


@offline_sync_bp.route('/sync/status', methods=['GET'])
@jwt_required()
def get_sync_status():
    """Get sync queue status"""
    try:
        current_user_id = get_jwt_identity()
        device_id = request.args.get('device_id', type=int)
        
        from app.models.offline_sync_models import OfflineSyncQueue
        
        pending = OfflineSyncQueue.query.filter_by(
            user_id=current_user_id,
            device_id=device_id,
            status='pending'
        ).count()
        
        failed = OfflineSyncQueue.query.filter_by(
            user_id=current_user_id,
            device_id=device_id,
            status='failed'
        ).count()
        
        conflicts = OfflineSyncQueue.query.filter_by(
            user_id=current_user_id,
            device_id=device_id,
            status='conflict'
        ).count()
        
        return jsonify({
            'success': True,
            'data': {
                'pending': pending,
                'failed': failed,
                'conflicts': conflicts
            }
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting sync status: {str(e)}")
        return jsonify({'error': 'Failed to get sync status'}), 500


# Conflict Resolution

@offline_sync_bp.route('/conflicts', methods=['GET'])
@jwt_required()
def get_conflicts():
    """Get unresolved conflicts"""
    try:
        current_user_id = get_jwt_identity()
        
        from app.models.offline_sync_models import SyncConflict
        
        conflicts = SyncConflict.query.filter_by(
            user_id=current_user_id,
            status='unresolved'
        ).order_by(SyncConflict.detected_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [c.to_dict() for c in conflicts]
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting conflicts: {str(e)}")
        return jsonify({'error': 'Failed to get conflicts'}), 500


@offline_sync_bp.route('/conflicts/<int:conflict_id>/resolve', methods=['POST'])
@jwt_required()
def resolve_conflict(conflict_id):
    """Resolve a sync conflict"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        # Verify conflict belongs to user
        from app.models.offline_sync_models import SyncConflict
        conflict = SyncConflict.query.get(conflict_id)
        if not conflict or conflict.user_id != current_user_id:
            return jsonify({'error': 'Conflict not found'}), 404
        
        success = OfflineSyncService.resolve_conflict(
            conflict_id=conflict_id,
            resolution_strategy=data.get('strategy'),
            resolved_version=data.get('resolved_version')
        )
        
        if success:
            return jsonify({'success': True}), 200
        return jsonify({'error': 'Failed to resolve conflict'}), 400
    except Exception as e:
        current_app.logger.error(f"Error resolving conflict: {str(e)}")
        return jsonify({'error': 'Failed to resolve conflict'}), 500


# Offline Cache

@offline_sync_bp.route('/cache', methods=['POST'])
@jwt_required()
def cache_data():
    """Cache data for offline access"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        cache = OfflineSyncService.cache_data(
            user_id=current_user_id,
            device_id=data.get('device_id'),
            cache_key=data.get('cache_key'),
            cache_type=data.get('cache_type'),
            data=data.get('data'),
            is_essential=data.get('is_essential', False),
            ttl_hours=data.get('ttl_hours', 24)
        )
        
        return jsonify({'success': True, 'data': cache.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error caching data: {str(e)}")
        return jsonify({'error': 'Failed to cache data'}), 500


@offline_sync_bp.route('/cache/<cache_key>', methods=['GET'])
@jwt_required()
def get_cached_data(cache_key):
    """Get cached data"""
    try:
        current_user_id = get_jwt_identity()
        device_id = request.args.get('device_id', type=int)
        
        from app.models.offline_sync_models import OfflineCache
        
        cache = OfflineCache.query.filter_by(
            user_id=current_user_id,
            device_id=device_id,
            cache_key=cache_key,
            is_valid=True
        ).first()
        
        if not cache:
            return jsonify({'error': 'Cache not found'}), 404
        
        # Update last accessed
        cache.last_accessed_at = datetime.utcnow()
        db.session.commit()
        
        return jsonify({'success': True, 'data': cache.to_dict()}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting cached data: {str(e)}")
        return jsonify({'error': 'Failed to get cached data'}), 500


@offline_sync_bp.route('/cache/<cache_key>', methods=['DELETE'])
@jwt_required()
def invalidate_cache(cache_key):
    """Invalidate cached data"""
    try:
        current_user_id = get_jwt_identity()
        device_id = request.args.get('device_id', type=int)
        
        from app.models.offline_sync_models import OfflineCache
        
        cache = OfflineCache.query.filter_by(
            user_id=current_user_id,
            device_id=device_id,
            cache_key=cache_key
        ).first()
        
        if cache:
            cache.is_valid = False
            db.session.commit()
        
        return jsonify({'success': True}), 200
    except Exception as e:
        current_app.logger.error(f"Error invalidating cache: {str(e)}")
        return jsonify({'error': 'Failed to invalidate cache'}), 500


# Sync Logs

@offline_sync_bp.route('/sync/logs', methods=['GET'])
@jwt_required()
def get_sync_logs():
    """Get sync history"""
    try:
        current_user_id = get_jwt_identity()
        device_id = request.args.get('device_id', type=int)
        limit = request.args.get('limit', 10, type=int)
        
        from app.models.offline_sync_models import SyncLog
        
        logs = SyncLog.query.filter_by(
            user_id=current_user_id,
            device_id=device_id
        ).order_by(SyncLog.created_at.desc()).limit(limit).all()
        
        return jsonify({
            'success': True,
            'data': [log.to_dict() for log in logs]
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error getting sync logs: {str(e)}")
        return jsonify({'error': 'Failed to get sync logs'}), 500


# Media Upload

@offline_sync_bp.route('/media/upload', methods=['POST'])
@jwt_required()
def upload_mobile_media():
    """Upload media captured on mobile"""
    try:
        current_user_id = get_jwt_identity()
        
        # Handle file upload
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        # Get metadata
        media_type = request.form.get('media_type')
        purpose = request.form.get('purpose')
        device_id = request.form.get('device_id', type=int)
        
        # Save file (simplified - in production use cloud storage)
        filename = f"{current_user_id}_{datetime.utcnow().timestamp()}_{file.filename}"
        upload_url = f"/uploads/{filename}"
        
        # Create media record
        from app.models.offline_sync_models import MobileMedia
        
        media = MobileMedia(
            user_id=current_user_id,
            device_id=device_id,
            media_type=media_type,
            purpose=purpose,
            file_size_bytes=file.content_length,
            mime_type=file.content_type,
            upload_status='completed',
            upload_progress=100,
            uploaded_url=upload_url,
            captured_at=datetime.utcnow()
        )
        
        db.session.add(media)
        db.session.commit()
        
        return jsonify({'success': True, 'data': media.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error uploading media: {str(e)}")
        return jsonify({'error': 'Failed to upload media'}), 500
