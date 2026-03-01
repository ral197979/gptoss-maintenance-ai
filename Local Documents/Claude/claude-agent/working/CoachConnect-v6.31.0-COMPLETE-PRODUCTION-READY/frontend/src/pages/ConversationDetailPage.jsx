/**
 * ConversationDetailPage Component - CoachConnect v5.0.3
 * Individual conversation view with real-time messaging
 */

import React, { useState, useEffect, useCallback, useRef } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { 
  ArrowLeft, 
  Send, 
  Circle, 
  Loader,
  AlertCircle,
  Paperclip,
  Smile,
  MoreVertical,
  Phone,
  Video,
  Info
} from 'lucide-react';
import { messageAPI } from '../services/api';
import { useWebSocket } from '../contexts/WebSocketContext';
import { useAuth } from '../contexts/AuthContext';

const ConversationDetailPage = () => {
  const { conversationId } = useParams();
  const navigate = useNavigate();
  const { user } = useAuth();
  const { socket, connected, onlineUsers, joinConversation, leaveConversation, sendTyping } = useWebSocket();
  
  const [messages, setMessages] = useState([]);
  const [conversation, setConversation] = useState(null);
  const [loading, setLoading] = useState(true);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState(null);
  const [newMessage, setNewMessage] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const [otherUserTyping, setOtherUserTyping] = useState(false);
  
  const messagesEndRef = useRef(null);
  const inputRef = useRef(null);
  const typingTimeoutRef = useRef(null);

  // Scroll to bottom
  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  // Load messages
  const loadMessages = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const response = await messageAPI.getMessages(conversationId);
      setMessages(response.data.messages || []);
      setConversation(response.data.conversation || null);
      
      // Mark as read
      await messageAPI.markAsRead(conversationId);
    } catch (err) {
      console.error('Error loading messages:', err);
      setError(err.response?.data?.message || 'Failed to load messages');
    } finally {
      setLoading(false);
    }
  }, [conversationId]);

  useEffect(() => {
    loadMessages();
    
    // Join conversation room
    if (joinConversation) {
      joinConversation(conversationId);
    }
    
    return () => {
      if (leaveConversation) {
        leaveConversation(conversationId);
      }
    };
  }, [conversationId, loadMessages, joinConversation, leaveConversation]);

  // Scroll to bottom when messages change
  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  // Real-time message listener
  useEffect(() => {
    if (!socket) return;

    const handleNewMessage = (data) => {
      if (data.conversation_id === conversationId) {
        setMessages(prev => [...prev, data]);
        setOtherUserTyping(false);
        scrollToBottom();
        
        // Mark as read
        messageAPI.markAsRead(conversationId).catch(console.error);
      }
    };

    const handleTyping = (data) => {
      if (data.conversation_id === conversationId && data.user_id !== user?.id) {
        setOtherUserTyping(data.is_typing);
        
        // Clear typing indicator after 3 seconds
        if (data.is_typing) {
          setTimeout(() => setOtherUserTyping(false), 3000);
        }
      }
    };

    socket.on('new_message', handleNewMessage);
    socket.on('user_typing', handleTyping);

    return () => {
      socket.off('new_message', handleNewMessage);
      socket.off('user_typing', handleTyping);
    };
  }, [socket, conversationId, user]);

  // Handle typing indicator
  const handleTyping = useCallback((typing) => {
    if (typing !== isTyping) {
      setIsTyping(typing);
      if (sendTyping) {
        sendTyping(conversationId, typing);
      }
    }
    
    // Clear typing indicator after 2 seconds of inactivity
    if (typingTimeoutRef.current) {
      clearTimeout(typingTimeoutRef.current);
    }
    
    if (typing) {
      typingTimeoutRef.current = setTimeout(() => {
        setIsTyping(false);
        if (sendTyping) {
          sendTyping(conversationId, false);
        }
      }, 2000);
    }
  }, [isTyping, conversationId, sendTyping]);

  // Handle input change
  const handleInputChange = (e) => {
    setNewMessage(e.target.value);
    handleTyping(e.target.value.length > 0);
  };

  // Send message
  const handleSendMessage = async (e) => {
    e.preventDefault();
    
    if (!newMessage.trim() || sending) return;
    
    try {
      setSending(true);
      const messageText = newMessage.trim();
      setNewMessage('');
      handleTyping(false);
      
      const response = await messageAPI.sendMessage({
        conversation_id: conversationId,
        content: messageText,
      });
      
      // Optimistically add message (socket will broadcast it too)
      setMessages(prev => [...prev, response.data]);
      scrollToBottom();
      
      // Focus input
      inputRef.current?.focus();
    } catch (err) {
      console.error('Error sending message:', err);
      // Restore message on error
      setNewMessage(messageText);
      alert('Failed to send message. Please try again.');
    } finally {
      setSending(false);
    }
  };

  // Check if other user is online
  const isOtherUserOnline = () => {
    return conversation && onlineUsers.includes(conversation.other_user_id);
  };

  // Format message time
  const formatMessageTime = (dateString) => {
    const date = new Date(dateString);
    const now = new Date();
    
    // If today, show time
    if (date.toDateString() === now.toDateString()) {
      return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    }
    
    // If yesterday
    const yesterday = new Date(now);
    yesterday.setDate(yesterday.getDate() - 1);
    if (date.toDateString() === yesterday.toDateString()) {
      return 'Yesterday ' + date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    }
    
    // Otherwise show date
    return date.toLocaleDateString() + ' ' + date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  };

  // Group messages by date
  const groupMessagesByDate = (messages) => {
    const groups = [];
    let currentDate = null;
    
    messages.forEach((message) => {
      const messageDate = new Date(message.created_at).toDateString();
      
      if (messageDate !== currentDate) {
        currentDate = messageDate;
        groups.push({
          type: 'date',
          date: new Date(message.created_at),
        });
      }
      
      groups.push({
        type: 'message',
        data: message,
      });
    });
    
    return groups;
  };

  // Format date divider
  const formatDateDivider = (date) => {
    const now = new Date();
    if (date.toDateString() === now.toDateString()) {
      return 'Today';
    }
    
    const yesterday = new Date(now);
    yesterday.setDate(yesterday.getDate() - 1);
    if (date.toDateString() === yesterday.toDateString()) {
      return 'Yesterday';
    }
    
    return date.toLocaleDateString([], { weekday: 'long', month: 'long', day: 'numeric' });
  };

  // Loading state
  if (loading) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center">
        <div className="text-center">
          <Loader className="w-8 h-8 animate-spin text-indigo-600 mx-auto mb-3" />
          <p className="text-gray-600">Loading conversation...</p>
        </div>
      </div>
    );
  }

  // Error state
  if (error || !conversation) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center p-4">
        <div className="bg-white rounded-lg shadow-md p-8 max-w-md text-center">
          <AlertCircle className="w-12 h-12 text-red-500 mx-auto mb-4" />
          <h2 className="text-xl font-bold text-gray-900 mb-2">Oops!</h2>
          <p className="text-gray-600 mb-6">{error || 'Conversation not found'}</p>
          <button
            onClick={() => navigate('/messages')}
            className="bg-indigo-600 text-white px-6 py-2 rounded-lg hover:bg-indigo-700 transition-colors"
          >
            Back to Messages
          </button>
        </div>
      </div>
    );
  }

  const groupedMessages = groupMessagesByDate(messages);

  return (
    <div className="min-h-screen bg-gray-50 flex flex-col">
      {/* Header */}
      <div className="bg-white border-b border-gray-200 sticky top-0 z-20">
        <div className="container-custom py-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3 flex-1 min-w-0">
              <button
                onClick={() => navigate('/messages')}
                className="p-2 hover:bg-gray-100 rounded-full transition-colors flex-shrink-0"
              >
                <ArrowLeft className="w-5 h-5" />
              </button>
              
              <div className="relative flex-shrink-0">
                <img loading=\"lazy\"
                  src={conversation.other_user_avatar || '/default-avatar.png'}
                  alt={conversation.other_user_name}
                  className="w-10 h-10 rounded-full object-cover"
                />
                {isOtherUserOnline() && (
                  <Circle className="absolute bottom-0 right-0 w-3 h-3 bg-green-500 rounded-full fill-current text-green-500 border-2 border-white" />
                )}
              </div>
              
              <div className="flex-1 min-w-0">
                <h2 className="font-semibold text-gray-900 truncate">
                  {conversation.other_user_name}
                </h2>
                <p className="text-xs text-gray-500">
                  {isOtherUserOnline() ? 'Online' : 'Offline'}
                  {!connected && ' • Connecting...'}
                </p>
              </div>
            </div>
            
            <div className="flex items-center gap-1 flex-shrink-0">
              <button className="p-2 hover:bg-gray-100 rounded-full transition-colors">
                <Phone className="w-5 h-5 text-gray-600" />
              </button>
              <button className="p-2 hover:bg-gray-100 rounded-full transition-colors">
                <Video className="w-5 h-5 text-gray-600" />
              </button>
              <button className="p-2 hover:bg-gray-100 rounded-full transition-colors">
                <Info className="w-5 h-5 text-gray-600" />
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Messages Area */}
      <div className="flex-1 overflow-y-auto pb-4">
        <div className="container-custom pt-4">
          {groupedMessages.length === 0 ? (
            <div className="text-center py-16">
              <div className="bg-white rounded-full w-20 h-20 flex items-center justify-center mx-auto mb-4 shadow-md">
                <Send className="w-10 h-10 text-indigo-600" />
              </div>
              <h3 className="text-lg font-semibold text-gray-900 mb-2">
                Start the conversation
              </h3>
              <p className="text-gray-600 text-sm">
                Send a message to begin chatting with {conversation.other_user_name}
              </p>
            </div>
          ) : (
            groupedMessages.map((item, index) => {
              if (item.type === 'date') {
                return (
                  <div key={`date-${index}`} className="flex justify-center my-4">
                    <span className="bg-gray-200 text-gray-600 text-xs px-3 py-1 rounded-full">
                      {formatDateDivider(item.date)}
                    </span>
                  </div>
                );
              }
              
              const message = item.data;
              const isOwnMessage = message.sender_id === user?.id;
              
              return (
                <div
                  key={message.id}
                  className={`flex mb-4 ${isOwnMessage ? 'justify-end' : 'justify-start'}`}
                >
                  <div className={`max-w-[75%] ${isOwnMessage ? 'order-2' : 'order-1'}`}>
                    <div
                      className={`rounded-2xl px-4 py-2 ${
                        isOwnMessage
                          ? 'bg-indigo-600 text-white'
                          : 'bg-white text-gray-900 shadow-sm'
                      }`}
                    >
                      <p className="break-words">{message.content}</p>
                    </div>
                    <p
                      className={`text-xs text-gray-500 mt-1 px-1 ${
                        isOwnMessage ? 'text-right' : 'text-left'
                      }`}
                    >
                      {formatMessageTime(message.created_at)}
                    </p>
                  </div>
                </div>
              );
            })
          )}
          
          {/* Typing Indicator */}
          {otherUserTyping && (
            <div className="flex justify-start mb-4">
              <div className="bg-white rounded-2xl px-4 py-2 shadow-sm">
                <div className="flex gap-1">
                  <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
                  <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
                  <div className="w-2 h-2 bg-gray-400 rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
                </div>
              </div>
            </div>
          )}
          
          <div ref={messagesEndRef} />
        </div>
      </div>

      {/* Input Area */}
      <div className="bg-white border-t border-gray-200 sticky bottom-0 z-20">
        <div className="container-custom py-3">
          <form onSubmit={handleSendMessage} className="flex items-end gap-2">
            <div className="flex-1 relative">
              <textarea
                ref={inputRef}
                value={newMessage}
                onChange={handleInputChange}
                onKeyPress={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleSendMessage(e);
                  }
                }}
                placeholder="Type a message..."
                rows={1}
                className="w-full px-4 py-2 pr-20 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent resize-none max-h-32"
                style={{ minHeight: '42px' }}
              />
              <div className="absolute right-2 bottom-2 flex gap-1">
                <button
                  type="button"
                  className="p-1.5 hover:bg-gray-100 rounded-full transition-colors"
                  title="Add emoji"
                >
                  <Smile className="w-5 h-5 text-gray-500" />
                </button>
                <button
                  type="button"
                  className="p-1.5 hover:bg-gray-100 rounded-full transition-colors"
                  title="Attach file"
                >
                  <Paperclip className="w-5 h-5 text-gray-500" />
                </button>
              </div>
            </div>
            
            <button
              type="submit"
              disabled={!newMessage.trim() || sending}
              className={`p-3 rounded-lg transition-colors flex-shrink-0 ${
                newMessage.trim() && !sending
                  ? 'bg-indigo-600 hover:bg-indigo-700 text-white'
                  : 'bg-gray-200 text-gray-400 cursor-not-allowed'
              }`}
            >
              {sending ? (
                <Loader className="w-5 h-5 animate-spin" />
              ) : (
                <Send className="w-5 h-5" />
              )}
            </button>
          </form>
        </div>
      </div>
    </div>
  );
};

export default ConversationDetailPage;