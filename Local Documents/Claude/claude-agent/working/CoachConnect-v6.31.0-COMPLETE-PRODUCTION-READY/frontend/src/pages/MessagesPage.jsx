/**
 * MessagesPage Component - CoachConnect v5.0.3
 * Full messaging interface with conversations list and real-time updates
 */

import React, { useState, useEffect, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { 
  MessageCircle, 
  Search, 
  Circle, 
  Send, 
  Check, 
  CheckCheck,
  Loader,
  AlertCircle,
  ChevronRight,
  Filter
} from 'lucide-react';
import { messageAPI } from '../services/api';
import { useWebSocket } from '../contexts/WebSocketContext';
import { useAuth } from '../contexts/AuthContext';

const MessagesPage = () => {
  const navigate = useNavigate();
  const { user } = useAuth();
  const { socket, connected, onlineUsers } = useWebSocket();
  
  const [conversations, setConversations] = useState([]);
  const [filteredConversations, setFilteredConversations] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [filterStatus, setFilterStatus] = useState('all'); // all, unread, archived

  // Load conversations
  const loadConversations = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const response = await messageAPI.getConversations();
      setConversations(response.data.conversations || []);
      setFilteredConversations(response.data.conversations || []);
    } catch (err) {
      console.error('Error loading conversations:', err);
      setError(err.response?.data?.message || 'Failed to load conversations');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadConversations();
  }, [loadConversations]);

  // Real-time message listener
  useEffect(() => {
    if (!socket) return;

    const handleNewMessage = (data) => {
      // Update the conversation with new message
      setConversations(prev => {
        const updated = prev.map(conv => {
          if (conv.id === data.conversation_id) {
            return {
              ...conv,
              last_message: data.message,
              last_message_time: data.created_at,
              unread_count: conv.unread_count + 1,
              last_message_sender_id: data.sender_id
            };
          }
          return conv;
        });
        
        // Sort by most recent
        return updated.sort((a, b) => 
          new Date(b.last_message_time) - new Date(a.last_message_time)
        );
      });
    };

    socket.on('new_message', handleNewMessage);

    return () => {
      socket.off('new_message', handleNewMessage);
    };
  }, [socket]);

  // Filter conversations based on search and status
  useEffect(() => {
    let filtered = [...conversations];

    // Apply search filter
    if (searchQuery.trim()) {
      const query = searchQuery.toLowerCase();
      filtered = filtered.filter(conv => 
        conv.other_user_name?.toLowerCase().includes(query) ||
        conv.last_message?.toLowerCase().includes(query)
      );
    }

    // Apply status filter
    if (filterStatus === 'unread') {
      filtered = filtered.filter(conv => conv.unread_count > 0);
    } else if (filterStatus === 'archived') {
      filtered = filtered.filter(conv => conv.archived);
    }

    setFilteredConversations(filtered);
  }, [searchQuery, filterStatus, conversations]);

  // Check if user is online
  const isUserOnline = (userId) => {
    return onlineUsers.includes(userId);
  };

  // Format time
  const formatTime = (dateString) => {
    const date = new Date(dateString);
    const now = new Date();
    const diff = now - date;
    
    const minutes = Math.floor(diff / 60000);
    const hours = Math.floor(diff / 3600000);
    const days = Math.floor(diff / 86400000);
    
    if (minutes < 1) return 'Just now';
    if (minutes < 60) return `${minutes}m ago`;
    if (hours < 24) return `${hours}h ago`;
    if (days < 7) return `${days}d ago`;
    
    return date.toLocaleDateString();
  };

  // Navigate to conversation
  const openConversation = (conversationId) => {
    navigate(`/messages/${conversationId}`);
  };

  // Message status icon
  const MessageStatusIcon = ({ status, isSender }) => {
    if (!isSender) return null;
    
    if (status === 'sent') {
      return <Check className="w-3 h-3 text-gray-400" />;
    } else if (status === 'delivered' || status === 'read') {
      return <CheckCheck className="w-3 h-3 text-blue-500" />;
    }
    return null;
  };

  // Loading state
  if (loading) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center">
        <div className="text-center">
          <Loader className="w-8 h-8 animate-spin text-indigo-600 mx-auto mb-3" />
          <p className="text-gray-600">Loading conversations...</p>
        </div>
      </div>
    );
  }

  // Error state
  if (error) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center p-4">
        <div className="bg-white rounded-lg shadow-md p-8 max-w-md text-center">
          <AlertCircle className="w-12 h-12 text-red-500 mx-auto mb-4" />
          <h2 className="text-xl font-bold text-gray-900 mb-2">Oops!</h2>
          <p className="text-gray-600 mb-6">{error}</p>
          <button
            onClick={loadConversations}
            className="bg-indigo-600 text-white px-6 py-2 rounded-lg hover:bg-indigo-700 transition-colors"
          >
            Try Again
          </button>
        </div>
      </div>
    );
  }

  // Empty state
  if (conversations.length === 0) {
    return (
      <div className="min-h-screen bg-gray-50">
        <div className="bg-white border-b border-gray-200 sticky top-0 z-10">
          <div className="container-custom py-4">
            <h1 className="text-2xl font-bold text-gray-900">Messages</h1>
          </div>
        </div>
        
        <div className="container-custom py-16 text-center">
          <MessageCircle className="w-16 h-16 text-gray-300 mx-auto mb-4" />
          <h2 className="text-xl font-semibold text-gray-900 mb-2">No messages yet</h2>
          <p className="text-gray-600 mb-6">
            Start chatting by browsing coaches and booking a session
          </p>
          <button
            onClick={() => navigate('/listings')}
            className="bg-indigo-600 text-white px-6 py-2 rounded-lg hover:bg-indigo-700 transition-colors inline-flex items-center gap-2"
          >
            <Search className="w-4 h-4" />
            Browse Coaches
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-50 pb-20">
      {/* Header */}
      <div className="bg-white border-b border-gray-200 sticky top-0 z-20">
        <div className="container-custom py-4">
          <div className="flex items-center justify-between mb-4">
            <h1 className="text-2xl font-bold text-gray-900">Messages</h1>
            {connected && (
              <div className="flex items-center gap-2 text-green-600 text-sm">
                <Circle className="w-2 h-2 fill-current" />
                <span>Online</span>
              </div>
            )}
          </div>
          
          {/* Search Bar */}
          <div className="relative">
            <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 text-gray-400 w-5 h-5" />
            <input
              type="text"
              placeholder="Search conversations..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="w-full pl-10 pr-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
            />
          </div>
          
          {/* Filters */}
          <div className="flex items-center gap-2 mt-3 overflow-x-auto">
            <button
              onClick={() => setFilterStatus('all')}
              className={`px-4 py-1.5 rounded-full text-sm font-medium whitespace-nowrap transition-colors ${
                filterStatus === 'all'
                  ? 'bg-indigo-100 text-indigo-700'
                  : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
              }`}
            >
              All ({conversations.length})
            </button>
            <button
              onClick={() => setFilterStatus('unread')}
              className={`px-4 py-1.5 rounded-full text-sm font-medium whitespace-nowrap transition-colors ${
                filterStatus === 'unread'
                  ? 'bg-indigo-100 text-indigo-700'
                  : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
              }`}
            >
              Unread ({conversations.filter(c => c.unread_count > 0).length})
            </button>
          </div>
        </div>
      </div>

      {/* Conversations List */}
      <div className="container-custom">
        {filteredConversations.length === 0 ? (
          <div className="text-center py-16">
            <Filter className="w-12 h-12 text-gray-300 mx-auto mb-3" />
            <p className="text-gray-600">No conversations match your search</p>
          </div>
        ) : (
          <div className="divide-y divide-gray-200">
            {filteredConversations.map((conversation) => {
              const isOnline = isUserOnline(conversation.other_user_id);
              const isSender = conversation.last_message_sender_id === user?.id;
              const hasUnread = conversation.unread_count > 0;
              
              return (
                <div
                  key={conversation.id}
                  onClick={() => openConversation(conversation.id)}
                  className={`bg-white p-4 hover:bg-gray-50 cursor-pointer transition-colors ${
                    hasUnread ? 'bg-indigo-50' : ''
                  }`}
                >
                  <div className="flex items-start gap-3">
                    {/* Avatar */}
                    <div className="relative flex-shrink-0">
                      <img loading=\"lazy\"
                        src={conversation.other_user_avatar || '/default-avatar.png'}
                        alt={conversation.other_user_name}
                        className="w-12 h-12 rounded-full object-cover"
                      />
                      {isOnline && (
                        <Circle className="absolute bottom-0 right-0 w-3 h-3 bg-green-500 rounded-full fill-current text-green-500 border-2 border-white" />
                      )}
                    </div>
                    
                    {/* Content */}
                    <div className="flex-1 min-w-0">
                      <div className="flex items-center justify-between mb-1">
                        <h3 className={`font-semibold truncate ${
                          hasUnread ? 'text-gray-900' : 'text-gray-700'
                        }`}>
                          {conversation.other_user_name}
                        </h3>
                        <span className="text-xs text-gray-500 ml-2 flex-shrink-0">
                          {formatTime(conversation.last_message_time)}
                        </span>
                      </div>
                      
                      <div className="flex items-center justify-between">
                        <p className={`text-sm truncate flex items-center gap-1 ${
                          hasUnread ? 'text-gray-900 font-medium' : 'text-gray-600'
                        }`}>
                          <MessageStatusIcon 
                            status={conversation.last_message_status} 
                            isSender={isSender}
                          />
                          {isSender && <span className="text-gray-500">You:</span>}
                          {conversation.last_message || 'No messages yet'}
                        </p>
                        
                        <div className="flex items-center gap-2 ml-2 flex-shrink-0">
                          {hasUnread && (
                            <span className="bg-indigo-600 text-white text-xs font-bold px-2 py-0.5 rounded-full min-w-[20px] text-center">
                              {conversation.unread_count}
                            </span>
                          )}
                          <ChevronRight className="w-4 h-4 text-gray-400" />
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Floating Action Button for New Message */}
      <button
        onClick={() => navigate('/listings')}
        className="fixed bottom-24 right-4 bg-indigo-600 text-white p-4 rounded-full shadow-lg hover:bg-indigo-700 transition-colors z-10"
        title="Start new conversation"
      >
        <Send className="w-6 h-6" />
      </button>
    </div>
  );
};

export default MessagesPage;
