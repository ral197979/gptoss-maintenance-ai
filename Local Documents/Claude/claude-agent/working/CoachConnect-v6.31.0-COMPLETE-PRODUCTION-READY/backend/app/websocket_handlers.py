"""
WebSocket Event Handlers
Version: 3.0.0

Real-time communication handlers for Socket.IO
"""

from flask_socketio import SocketIO, emit, join_room, leave_room, disconnect
from flask_jwt_extended import decode_token
from functools import wraps
import logging

logger = logging.getLogger(__name__)

# Module-level socketio instance
socketio = SocketIO(cors_allowed_origins="*")

# Dictionary to track online users
online_users = {}


def authenticated_only(f):
    """Decorator to require authentication for WebSocket events"""
    @wraps(f)
    def wrapped(*args, **kwargs):
        from flask import request
        token = request.args.get('token')
        if not token:
            disconnect()
            return False
        
        try:
            decoded = decode_token(token)
            request.user_id = decoded['sub']
            return f(*args, **kwargs)
        except Exception as e:
            logger.error(f"WebSocket auth error: {e}")
            disconnect()
            return False
    
    return wrapped


def init_socketio(socketio: SocketIO, app):
    """Initialize WebSocket event handlers"""
    
    @socketio.on('connect')
    def handle_connect():
        from flask import request
        logger.info(f"Client connected: {request.sid}")
    
    @socketio.on('disconnect')
    def handle_disconnect():
        from flask import request
        # Remove user from online users
        user_id = online_users.pop(request.sid, None)
        if user_id:
            emit('user_offline', {'user_id': user_id}, broadcast=True)
        logger.info(f"Client disconnected: {request.sid}")
    
    @socketio.on('authenticate')
    @authenticated_only
    def handle_authenticate(data):
        from flask import request
        user_id = request.user_id
        online_users[request.sid] = user_id
        emit('authenticated', {'status': 'success', 'user_id': user_id})
        emit('user_online', {'user_id': user_id}, broadcast=True)
        logger.info(f"User authenticated: {user_id}")
    
    @socketio.on('join_conversation')
    @authenticated_only
    def handle_join_conversation(data):
        from flask import request
        conversation_id = data.get('conversation_id')
        if conversation_id:
            join_room(f"conversation_{conversation_id}")
            emit('joined_conversation', {'conversation_id': conversation_id})
            logger.info(f"User {request.user_id} joined conversation {conversation_id}")
    
    @socketio.on('leave_conversation')
    @authenticated_only
    def handle_leave_conversation(data):
        from flask import request
        conversation_id = data.get('conversation_id')
        if conversation_id:
            leave_room(f"conversation_{conversation_id}")
            emit('left_conversation', {'conversation_id': conversation_id})
            logger.info(f"User {request.user_id} left conversation {conversation_id}")
    
    @socketio.on('send_message')
    @authenticated_only
    def handle_send_message(data):
        from flask import request
        conversation_id = data.get('conversation_id')
        message = data.get('message')
        
        if conversation_id and message:
            # Broadcast to conversation room
            emit('new_message', {
                'conversation_id': conversation_id,
                'message': message,
                'sender_id': request.user_id,
                'timestamp': data.get('timestamp')
            }, room=f"conversation_{conversation_id}")
            
            logger.info(f"Message sent in conversation {conversation_id}")
    
    @socketio.on('typing')
    @authenticated_only
    def handle_typing(data):
        from flask import request
        conversation_id = data.get('conversation_id')
        is_typing = data.get('is_typing', False)
        
        if conversation_id:
            emit('user_typing', {
                'user_id': request.user_id,
                'is_typing': is_typing
            }, room=f"conversation_{conversation_id}", include_self=False)
    
    @socketio.on('transaction_update')
    @authenticated_only
    def handle_transaction_update(data):
        """Notify users about transaction updates"""
        from flask import request
        transaction_id = data.get('transaction_id')
        status = data.get('status')
        
        if transaction_id and status:
            # Emit to specific users involved in transaction
            emit('transaction_update', {
                'transaction_id': transaction_id,
                'status': status,
                'updated_by': request.user_id
            }, broadcast=True)
    
    @socketio.on('request_online_users')
    @authenticated_only
    def handle_request_online_users():
        """Send list of online users to requester"""
        emit('online_users', {'users': list(online_users.values())})
    
    @socketio.on('notification')
    @authenticated_only
    def handle_notification(data):
        """Broadcast notification to specific user"""
        target_user_id = data.get('target_user_id')
        message = data.get('message')
        
        if target_user_id and message:
            # Find target user's session
            for sid, uid in online_users.items():
                if uid == target_user_id:
                    emit('notification', {
                        'message': message,
                        'type': data.get('type', 'info'),
                        'data': data.get('data', {})
                    }, room=sid)
                    break
    
    logger.info("WebSocket handlers initialized")
    return socketio
