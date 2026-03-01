"""
Message Routes for CoachConnect v4.7.0
Real-time messaging between coaches and clients
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from datetime import datetime
from sqlalchemy import or_, and_

from app.models.marketplace_models import db, User
from app.models.coach_models import Message, Conversation
from app.websocket_handlers import socketio

message_bp = Blueprint('messages', __name__, url_prefix='/api/v1/messages')


# ===== CONVERSATIONS =====

@message_bp.route('/conversations', methods=['GET'])
@jwt_required()
def get_conversations():
    """Get user's conversations"""
    try:
        current_user_id = get_jwt_identity()
        
        conversations = Conversation.query.filter(
            or_(
                Conversation.user_id == current_user_id,
                Conversation.coach_id == current_user_id
            )
        ).order_by(Conversation.updated_at.desc()).all()
        
        return jsonify({
            'success': True,
            'data': [conv.to_dict() for conv in conversations]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching conversations: {str(e)}")
        return jsonify({'error': 'Failed to fetch conversations'}), 500


@message_bp.route('/conversations/<conversation_id>', methods=['GET'])
@jwt_required()
def get_conversation(conversation_id):
    """Get single conversation with messages"""
    try:
        current_user_id = get_jwt_identity()
        
        conversation = Conversation.query.get(conversation_id)
        if not conversation:
            return jsonify({'error': 'Conversation not found'}), 404
            
        # Check permission
        if conversation.user_id != current_user_id and conversation.coach_id != current_user_id:
            return jsonify({'error': 'Access denied'}), 403
            
        # Mark messages as read
        Message.query.filter(
            and_(
                Message.conversation_id == conversation_id,
                Message.recipient_id == current_user_id,
                Message.is_read == False
            )
        ).update({'is_read': True, 'read_at': datetime.utcnow()})
        
        db.session.commit()
        
        # Get messages
        messages = Message.query.filter_by(
            conversation_id=conversation_id
        ).order_by(Message.created_at.asc()).all()
        
        return jsonify({
            'success': True,
            'data': {
                'conversation': conversation.to_dict(),
                'messages': [msg.to_dict() for msg in messages]
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching conversation: {str(e)}")
        return jsonify({'error': 'Failed to fetch conversation'}), 500


@message_bp.route('/conversations', methods=['POST'])
@jwt_required()
def create_conversation():
    """Create new conversation"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        recipient_id = data.get('recipient_id')
        if not recipient_id:
            return jsonify({'error': 'Recipient ID required'}), 400
            
        # Check if conversation exists
        existing = Conversation.query.filter(
            or_(
                and_(
                    Conversation.user_id == current_user_id,
                    Conversation.coach_id == recipient_id
                ),
                and_(
                    Conversation.user_id == recipient_id,
                    Conversation.coach_id == current_user_id
                )
            )
        ).first()
        
        if existing:
            return jsonify({
                'success': True,
                'data': existing.to_dict(),
                'message': 'Conversation already exists'
            }), 200
            
        # Create new conversation
        conversation = Conversation(
            user_id=current_user_id,
            coach_id=recipient_id
        )
        
        db.session.add(conversation)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'data': conversation.to_dict(),
            'message': 'Conversation created successfully'
        }), 201
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error creating conversation: {str(e)}")
        return jsonify({'error': 'Failed to create conversation'}), 500


# ===== MESSAGES =====

@message_bp.route('/send', methods=['POST'])
@jwt_required()
def send_message():
    """Send a message"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        conversation_id = data.get('conversation_id')
        content = data.get('content')
        message_type = data.get('type', 'text')  # text, image, file, booking
        
        if not conversation_id or not content:
            return jsonify({'error': 'Conversation ID and content required'}), 400
            
        # Verify conversation access
        conversation = Conversation.query.get(conversation_id)
        if not conversation:
            return jsonify({'error': 'Conversation not found'}), 404
            
        if conversation.user_id != current_user_id and conversation.coach_id != current_user_id:
            return jsonify({'error': 'Access denied'}), 403
            
        # Determine recipient
        recipient_id = conversation.coach_id if conversation.user_id == current_user_id else conversation.user_id
        
        # Create message
        message = Message(
            conversation_id=conversation_id,
            sender_id=current_user_id,
            recipient_id=recipient_id,
            content=content,
            message_type=message_type
        )
        
        # Update conversation
        conversation.last_message = content
        conversation.last_message_at = datetime.utcnow()
        conversation.updated_at = datetime.utcnow()
        
        db.session.add(message)
        db.session.commit()
        
        # Emit real-time event via WebSocket
        try:
            socketio.emit('new_message', {
                'conversation_id': conversation_id,
                'message': message.to_dict()
            }, room=f'user_{recipient_id}')
        except Exception as e:
            # WebSocket is optional - log but don't fail the request
            current_app.logger.warning(f"Failed to send WebSocket notification: {str(e)}")
        
        return jsonify({
            'success': True,
            'data': message.to_dict(),
            'message': 'Message sent successfully'
        }), 201
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error sending message: {str(e)}")
        return jsonify({'error': 'Failed to send message'}), 500


@message_bp.route('/<message_id>', methods=['GET'])
@jwt_required()
def get_message(message_id):
    """Get single message"""
    try:
        current_user_id = get_jwt_identity()
        
        message = Message.query.get(message_id)
        if not message:
            return jsonify({'error': 'Message not found'}), 404
            
        # Check permission
        if message.sender_id != current_user_id and message.recipient_id != current_user_id:
            return jsonify({'error': 'Access denied'}), 403
            
        return jsonify({
            'success': True,
            'data': message.to_dict()
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching message: {str(e)}")
        return jsonify({'error': 'Failed to fetch message'}), 500


@message_bp.route('/<message_id>/read', methods=['POST'])
@jwt_required()
def mark_as_read(message_id):
    """Mark message as read"""
    try:
        current_user_id = get_jwt_identity()
        
        message = Message.query.get(message_id)
        if not message:
            return jsonify({'error': 'Message not found'}), 404
            
        if message.recipient_id != current_user_id:
            return jsonify({'error': 'Access denied'}), 403
            
        message.is_read = True
        message.read_at = datetime.utcnow()
        
        db.session.commit()
        
        # Emit read receipt
        try:
            socketio.emit('message_read', {
                'message_id': message_id
            }, room=f'user_{message.sender_id}')
        except Exception as e:
            # WebSocket is optional - log but don't fail the request
            current_app.logger.warning(f"Failed to send read receipt WebSocket: {str(e)}")
        
        return jsonify({
            'success': True,
            'message': 'Message marked as read'
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error marking message as read: {str(e)}")
        return jsonify({'error': 'Failed to mark message as read'}), 500


@message_bp.route('/unread', methods=['GET'])
@jwt_required()
def get_unread_count():
    """Get unread message count"""
    try:
        current_user_id = get_jwt_identity()
        
        count = Message.query.filter_by(
            recipient_id=current_user_id,
            is_read=False
        ).count()
        
        return jsonify({
            'success': True,
            'data': {
                'unread_count': count
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error fetching unread count: {str(e)}")
        return jsonify({'error': 'Failed to fetch unread count'}), 500


@message_bp.route('/<message_id>', methods=['DELETE'])
@jwt_required()
def delete_message(message_id):
    """Delete message (soft delete)"""
    try:
        current_user_id = get_jwt_identity()
        
        message = Message.query.get(message_id)
        if not message:
            return jsonify({'error': 'Message not found'}), 404
            
        if message.sender_id != current_user_id:
            return jsonify({'error': 'Only sender can delete message'}), 403
            
        message.is_deleted = True
        message.deleted_at = datetime.utcnow()
        
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Message deleted successfully'
        }), 200
        
    except Exception as e:
        db.session.rollback()
        current_app.logger.error(f"Error deleting message: {str(e)}")
        return jsonify({'error': 'Failed to delete message'}), 500


# ===== SEARCH & FILTER =====

@message_bp.route('/search', methods=['GET'])
@jwt_required()
def search_messages():
    """Search messages"""
    try:
        current_user_id = get_jwt_identity()
        query_text = request.args.get('q', '')
        conversation_id = request.args.get('conversation_id')
        
        query = Message.query.filter(
            or_(
                Message.sender_id == current_user_id,
                Message.recipient_id == current_user_id
            )
        )
        
        if conversation_id:
            query = query.filter_by(conversation_id=conversation_id)
            
        if query_text:
            query = query.filter(Message.content.ilike(f'%{query_text}%'))
        
        messages = query.order_by(Message.created_at.desc()).limit(50).all()
        
        return jsonify({
            'success': True,
            'data': [msg.to_dict() for msg in messages]
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error searching messages: {str(e)}")
        return jsonify({'error': 'Failed to search messages'}), 500
