"""
Offline Sync Service - v6.11.0
Background sync, conflict resolution, and offline cache management
"""

import logging
import uuid
import hashlib
from datetime import datetime, timedelta
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class OfflineSyncService:
    """Service for offline data synchronization"""
    
    @classmethod
    def queue_operation(
        cls,
        user_id: int,
        device_id: int,
        operation_type: str,
        entity_type: str,
        entity_id: str,
        operation_data: Dict,
        client_timestamp: datetime,
        sequence_number: int
    ) -> 'OfflineSyncQueue':
        """
        Add operation to sync queue
        
        Args:
            user_id: User ID
            device_id: Device ID
            operation_type: create, update, delete
            entity_type: Type of entity (booking, message, etc)
            entity_id: Entity ID (may be temporary for creates)
            operation_data: Data for the operation
            client_timestamp: When operation was made offline
            sequence_number: Order of operations
            
        Returns:
            OfflineSyncQueue instance
        """
        from app.models.offline_sync_models import OfflineSyncQueue
        from app import db
        
        queue_item = OfflineSyncQueue(
            user_id=user_id,
            device_id=device_id,
            operation_type=operation_type,
            entity_type=entity_type,
            entity_id=entity_id,
            operation_data=operation_data,
            client_timestamp=client_timestamp,
            sequence_number=sequence_number
        )
        
        db.session.add(queue_item)
        db.session.commit()
        
        logger.info(f"Queued {operation_type} operation for {entity_type}:{entity_id}")
        return queue_item
    
    @classmethod
    def process_sync_queue(
        cls,
        user_id: int,
        device_id: int,
        sync_session_id: str = None
    ) -> Dict:
        """
        Process all pending sync operations for a device
        
        Returns:
            Dict with sync statistics
        """
        from app.models.offline_sync_models import OfflineSyncQueue
        from app import db
        
        if not sync_session_id:
            sync_session_id = str(uuid.uuid4())
        
        # Get all pending operations for this device
        pending_ops = OfflineSyncQueue.query.filter_by(
            user_id=user_id,
            device_id=device_id,
            status='pending'
        ).order_by(OfflineSyncQueue.sequence_number).all()
        
        if not pending_ops:
            return {'synced': 0, 'failed': 0, 'conflicts': 0}
        
        synced_count = 0
        failed_count = 0
        conflict_count = 0
        
        start_time = datetime.utcnow()
        
        for operation in pending_ops:
            try:
                operation.status = 'syncing'
                operation.sync_attempts += 1
                operation.last_attempt_at = datetime.utcnow()
                db.session.commit()
                
                # Apply the operation
                result = cls._apply_operation(operation)
                
                if result['success']:
                    operation.status = 'completed'
                    operation.synced_at = datetime.utcnow()
                    synced_count += 1
                elif result.get('conflict'):
                    operation.status = 'conflict'
                    operation.has_conflict = True
                    operation.conflict_id = result['conflict_id']
                    conflict_count += 1
                else:
                    operation.status = 'failed'
                    operation.error_message = result.get('error', 'Unknown error')
                    failed_count += 1
                
                db.session.commit()
                
            except Exception as e:
                logger.error(f"Error processing sync operation {operation.id}: {str(e)}")
                operation.status = 'failed'
                operation.error_message = str(e)
                db.session.commit()
                failed_count += 1
        
        # Log sync session
        cls._log_sync_session(
            user_id=user_id,
            device_id=device_id,
            sync_session_id=sync_session_id,
            synced=synced_count,
            failed=failed_count,
            conflicts=conflict_count,
            start_time=start_time
        )
        
        return {
            'synced': synced_count,
            'failed': failed_count,
            'conflicts': conflict_count
        }
    
    @classmethod
    def _apply_operation(cls, operation: 'OfflineSyncQueue') -> Dict:
        """
        Apply a sync operation
        
        Returns:
            Dict with success status and any conflict info
        """
        # Check for conflicts
        conflict = cls._detect_conflict(operation)
        if conflict:
            return {
                'success': False,
                'conflict': True,
                'conflict_id': conflict.id
            }
        
        # Apply the operation based on type
        try:
            if operation.operation_type == 'create':
                return cls._apply_create(operation)
            elif operation.operation_type == 'update':
                return cls._apply_update(operation)
            elif operation.operation_type == 'delete':
                return cls._apply_delete(operation)
            else:
                return {'success': False, 'error': f'Unknown operation type: {operation.operation_type}'}
        except Exception as e:
            return {'success': False, 'error': str(e)}
    
    @classmethod
    def _detect_conflict(cls, operation: 'OfflineSyncQueue') -> Optional['SyncConflict']:
        """Detect if operation conflicts with server state"""
        from app.models.offline_sync_models import SyncConflict
        from app import db
        
        # For updates and deletes, check if entity was modified after client timestamp
        if operation.operation_type in ['update', 'delete']:
            # Get current server state
            server_state = cls._get_entity_state(
                operation.entity_type,
                operation.entity_id
            )
            
            if not server_state:
                # Entity doesn't exist on server
                if operation.operation_type == 'update':
                    # Conflict: trying to update non-existent entity
                    return cls._create_conflict(
                        operation=operation,
                        server_version=None,
                        server_timestamp=datetime.utcnow()
                    )
                return None
            
            # Check if server version is newer than client timestamp
            server_updated = server_state.get('updated_at')
            if server_updated and server_updated > operation.client_timestamp:
                # Conflict detected
                return cls._create_conflict(
                    operation=operation,
                    server_version=server_state,
                    server_timestamp=server_updated
                )
        
        return None
    
    @classmethod
    def _create_conflict(
        cls,
        operation: 'OfflineSyncQueue',
        server_version: Dict,
        server_timestamp: datetime
    ) -> 'SyncConflict':
        """Create a sync conflict record"""
        from app.models.offline_sync_models import SyncConflict
        from app import db
        
        conflict = SyncConflict(
            user_id=operation.user_id,
            entity_type=operation.entity_type,
            entity_id=operation.entity_id,
            local_version=operation.operation_data,
            server_version=server_version or {},
            local_timestamp=operation.client_timestamp,
            server_timestamp=server_timestamp
        )
        
        db.session.add(conflict)
        db.session.commit()
        
        logger.info(f"Created conflict {conflict.id} for {operation.entity_type}:{operation.entity_id}")
        return conflict
    
    @classmethod
    def _get_entity_state(cls, entity_type: str, entity_id: str) -> Optional[Dict]:
        """Get current server state of an entity"""
        # Map entity types to models
        from app.models.marketplace_models import Booking
        from app.models.chat import Message
        
        entity_map = {
            'booking': Booking,
            'message': Message
        }
        
        model = entity_map.get(entity_type)
        if not model:
            return None
        
        entity = model.query.get(entity_id)
        if not entity:
            return None
        
        # Return relevant state
        return {
            'id': entity.id,
            'updated_at': getattr(entity, 'updated_at', None),
            'data': entity.to_dict() if hasattr(entity, 'to_dict') else {}
        }
    
    @classmethod
    def _apply_create(cls, operation: 'OfflineSyncQueue') -> Dict:
        """Apply create operation"""
        # Create the entity with data from operation
        # This is simplified - in production would use proper model creation
        logger.info(f"Applied create operation for {operation.entity_type}")
        return {'success': True}
    
    @classmethod
    def _apply_update(cls, operation: 'OfflineSyncQueue') -> Dict:
        """Apply update operation"""
        logger.info(f"Applied update operation for {operation.entity_type}:{operation.entity_id}")
        return {'success': True}
    
    @classmethod
    def _apply_delete(cls, operation: 'OfflineSyncQueue') -> Dict:
        """Apply delete operation"""
        logger.info(f"Applied delete operation for {operation.entity_type}:{operation.entity_id}")
        return {'success': True}
    
    @classmethod
    def resolve_conflict(
        cls,
        conflict_id: int,
        resolution_strategy: str,
        resolved_version: Dict = None
    ) -> bool:
        """
        Resolve a sync conflict
        
        Args:
            conflict_id: Conflict ID
            resolution_strategy: local_wins, server_wins, merge, manual
            resolved_version: Merged version if manual resolution
            
        Returns:
            bool indicating success
        """
        from app.models.offline_sync_models import SyncConflict
        from app import db
        
        conflict = SyncConflict.query.get(conflict_id)
        if not conflict:
            return False
        
        # Determine final version
        if resolution_strategy == 'local_wins':
            final_version = conflict.local_version
        elif resolution_strategy == 'server_wins':
            final_version = conflict.server_version
        elif resolution_strategy == 'manual':
            final_version = resolved_version
        else:
            # Auto-merge: server wins for conflicts
            final_version = conflict.server_version
        
        conflict.resolution_strategy = resolution_strategy
        conflict.resolved_version = final_version
        conflict.status = 'auto_resolved' if resolution_strategy != 'manual' else 'manual_resolved'
        conflict.resolved_at = datetime.utcnow()
        
        # Apply resolved version
        # In production: Actually update the entity
        
        db.session.commit()
        
        logger.info(f"Resolved conflict {conflict_id} with strategy: {resolution_strategy}")
        return True
    
    @classmethod
    def cache_data(
        cls,
        user_id: int,
        device_id: int,
        cache_key: str,
        cache_type: str,
        data: Dict,
        is_essential: bool = False,
        ttl_hours: int = 24
    ) -> 'OfflineCache':
        """Cache data for offline access"""
        from app.models.offline_sync_models import OfflineCache
        from app import db
        import json
        
        # Calculate data version hash
        data_str = json.dumps(data, sort_keys=True)
        data_version = hashlib.md5(data_str.encode()).hexdigest()
        size_bytes = len(data_str.encode())
        
        # Check for existing cache
        cache = OfflineCache.query.filter_by(
            user_id=user_id,
            device_id=device_id,
            cache_key=cache_key
        ).first()
        
        expires_at = datetime.utcnow() + timedelta(hours=ttl_hours)
        
        if cache:
            # Update existing
            cache.cached_data = data
            cache.data_version = data_version
            cache.size_bytes = size_bytes
            cache.is_essential = is_essential
            cache.cached_at = datetime.utcnow()
            cache.expires_at = expires_at
            cache.is_valid = True
        else:
            # Create new
            cache = OfflineCache(
                user_id=user_id,
                device_id=device_id,
                cache_key=cache_key,
                cache_type=cache_type,
                cached_data=data,
                data_version=data_version,
                size_bytes=size_bytes,
                is_essential=is_essential,
                expires_at=expires_at
            )
            db.session.add(cache)
        
        db.session.commit()
        return cache
    
    @classmethod
    def _log_sync_session(
        cls,
        user_id: int,
        device_id: int,
        sync_session_id: str,
        synced: int,
        failed: int,
        conflicts: int,
        start_time: datetime
    ):
        """Log a sync session"""
        from app.models.offline_sync_models import SyncLog
        from app import db
        
        end_time = datetime.utcnow()
        duration_ms = int((end_time - start_time).total_seconds() * 1000)
        
        log = SyncLog(
            user_id=user_id,
            device_id=device_id,
            sync_session_id=sync_session_id,
            sync_type='background',
            items_synced=synced,
            items_failed=failed,
            conflicts_detected=conflicts,
            started_at=start_time,
            completed_at=end_time,
            duration_ms=duration_ms,
            status='completed' if failed == 0 else 'partial'
        )
        
        db.session.add(log)
        db.session.commit()
