/**
 * NotificationsPage Component - CoachConnect v5.0.5
 * Complete notification center with real-time updates and management
 */

import React, { useState, useEffect, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { 
  Bell,
  BellOff,
  Check,
  CheckCheck,
  Trash2,
  Filter,
  Loader,
  AlertCircle,
  MessageCircle,
  CreditCard,
  Calendar,
  Star,
  UserPlus,
  FileText,
  Settings,
  RefreshCw,
  X
} from 'lucide-react';
import { notificationAPI } from '../services/api';
import { useWebSocket } from '../contexts/WebSocketContext';

const NotificationsPage = () => {
  const navigate = useNavigate();
  const { socket } = useWebSocket();
  
  const [notifications, setNotifications] = useState([]);
  const [filteredNotifications, setFilteredNotifications] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [filter, setFilter] = useState('all'); // all, unread, read
  const [unreadCount, setUnreadCount] = useState(0);

  // Load notifications
  const loadNotifications = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const response = await notificationAPI.getNotifications();
      const notifs = response.data.notifications || [];
      setNotifications(notifs);
      setFilteredNotifications(notifs);
      
      // Count unread
      const unread = notifs.filter(n => !n.read_at).length;
      setUnreadCount(unread);
    } catch (err) {
      setError(err.response?.data?.message || 'Failed to load notifications');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadNotifications();
  }, [loadNotifications]);

  // Real-time notification listener
  useEffect(() => {
    if (!socket) return;

    const handleNewNotification = (data) => {
      setNotifications(prev => [data, ...prev]);
      setUnreadCount(prev => prev + 1);
    };

    socket.on('notification', handleNewNotification);

    return () => {
      socket.off('notification', handleNewNotification);
    };
  }, [socket]);

  // Filter notifications
  useEffect(() => {
    let filtered = [...notifications];

    if (filter === 'unread') {
      filtered = filtered.filter(n => !n.read_at);
    } else if (filter === 'read') {
      filtered = filtered.filter(n => n.read_at);
    }

    setFilteredNotifications(filtered);
  }, [filter, notifications]);

  // Mark as read
  const markAsRead = async (id) => {
    try {
      await notificationAPI.markAsRead(id);
      setNotifications(prev => 
        prev.map(n => n.id === id ? { ...n, read_at: new Date().toISOString() } : n)
      );
      setUnreadCount(prev => Math.max(0, prev - 1));
    } catch (err) {
      // Silently handle mark-as-read failure
    }
  };

  // Mark all as read
  const markAllAsRead = async () => {
    try {
      await notificationAPI.markAllAsRead();
      setNotifications(prev => 
        prev.map(n => ({ ...n, read_at: new Date().toISOString() }))
      );
      setUnreadCount(0);
    } catch (err) {
      alert('Failed to mark all as read');
    }
  };

  // Delete notification
  const deleteNotification = async (id) => {
    try {
      await notificationAPI.deleteNotification(id);
      setNotifications(prev => prev.filter(n => n.id !== id));
      // Update unread count if deleted notification was unread
      const notification = notifications.find(n => n.id === id);
      if (notification && !notification.read_at) {
        setUnreadCount(prev => Math.max(0, prev - 1));
      }
    } catch (err) {
      alert('Failed to delete notification');
    }
  };

  // Handle notification click
  const handleNotificationClick = async (notification) => {
    // Mark as read
    if (!notification.read_at) {
      await markAsRead(notification.id);
    }

    // Navigate based on notification type
    if (notification.action_url) {
      navigate(notification.action_url);
    } else {
      // Default navigation based on type
      switch (notification.type) {
        case 'message':
          navigate('/messages');
          break;
        case 'transaction':
          if (notification.transaction_id) {
            navigate(`/transactions/${notification.transaction_id}`);
          } else {
            navigate('/transactions');
          }
          break;
        case 'booking':
        case 'session':
          navigate('/transactions');
          break;
        case 'review':
          navigate('/profile');
          break;
        default:
          // No navigation
          break;
      }
    }
  };

  // Get notification icon
  const getNotificationIcon = (type) => {
    const icons = {
      message: MessageCircle,
      transaction: CreditCard,
      booking: Calendar,
      session: Calendar,
      review: Star,
      system: Bell,
      user: UserPlus,
      listing: FileText,
    };
    return icons[type] || Bell;
  };

  // Get notification color
  const getNotificationColor = (type) => {
    const colors = {
      message: 'bg-blue-100 text-blue-600',
      transaction: 'bg-green-100 text-green-600',
      booking: 'bg-purple-100 text-purple-600',
      session: 'bg-purple-100 text-purple-600',
      review: 'bg-yellow-100 text-yellow-600',
      system: 'bg-gray-100 text-gray-600',
      user: 'bg-indigo-100 text-indigo-600',
      listing: 'bg-orange-100 text-orange-600',
    };
    return colors[type] || 'bg-gray-100 text-gray-600';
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

  // Loading state
  if (loading) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center">
        <div className="text-center">
          <Loader className="w-8 h-8 animate-spin text-indigo-600 mx-auto mb-3" />
          <p className="text-gray-600">Loading notifications...</p>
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
            onClick={loadNotifications}
            className="bg-indigo-600 text-white px-6 py-2 rounded-lg hover:bg-indigo-700 transition-colors"
          >
            Try Again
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
            <div className="flex items-center gap-3">
              <h1 className="text-2xl font-bold text-gray-900">Notifications</h1>
              {unreadCount > 0 && (
                <span className="bg-red-500 text-white text-xs font-bold px-2 py-1 rounded-full">
                  {unreadCount}
                </span>
              )}
            </div>
            
            <div className="flex items-center gap-2">
              <button
                onClick={loadNotifications}
                className="p-2 hover:bg-gray-100 rounded-full transition-colors"
                title="Refresh"
              >
                <RefreshCw className="w-5 h-5 text-gray-600" />
              </button>
              
              {unreadCount > 0 && (
                <button
                  onClick={markAllAsRead}
                  className="p-2 hover:bg-gray-100 rounded-full transition-colors"
                  title="Mark all as read"
                >
                  <CheckCheck className="w-5 h-5 text-gray-600" />
                </button>
              )}
            </div>
          </div>
          
          {/* Filters */}
          <div className="flex items-center gap-2">
            <Filter className="w-4 h-4 text-gray-500" />
            {['all', 'unread', 'read'].map((filterType) => (
              <button
                key={filterType}
                onClick={() => setFilter(filterType)}
                className={`px-4 py-1.5 rounded-full text-sm font-medium transition-colors ${
                  filter === filterType
                    ? 'bg-indigo-100 text-indigo-700'
                    : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
                }`}
              >
                {filterType.charAt(0).toUpperCase() + filterType.slice(1)}
                {filterType === 'all' && ` (${notifications.length})`}
                {filterType === 'unread' && ` (${unreadCount})`}
                {filterType === 'read' && ` (${notifications.length - unreadCount})`}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Notifications List */}
      <div className="container-custom py-4">
        {filteredNotifications.length === 0 ? (
          <div className="text-center py-16">
            {filter === 'unread' ? (
              <>
                <CheckCheck className="w-16 h-16 text-gray-300 mx-auto mb-4" />
                <h2 className="text-xl font-semibold text-gray-900 mb-2">All caught up!</h2>
                <p className="text-gray-600">No unread notifications</p>
              </>
            ) : notifications.length === 0 ? (
              <>
                <BellOff className="w-16 h-16 text-gray-300 mx-auto mb-4" />
                <h2 className="text-xl font-semibold text-gray-900 mb-2">No notifications yet</h2>
                <p className="text-gray-600">When you get notifications, they'll appear here</p>
              </>
            ) : (
              <>
                <Filter className="w-16 h-16 text-gray-300 mx-auto mb-4" />
                <h2 className="text-xl font-semibold text-gray-900 mb-2">No {filter} notifications</h2>
                <p className="text-gray-600">Try changing your filter</p>
              </>
            )}
          </div>
        ) : (
          <div className="space-y-2">
            {filteredNotifications.map((notification) => {
              const Icon = getNotificationIcon(notification.type);
              const iconColor = getNotificationColor(notification.type);
              const isUnread = !notification.read_at;
              
              return (
                <div
                  key={notification.id}
                  className={`bg-white rounded-lg shadow-sm border transition-all ${
                    isUnread 
                      ? 'border-indigo-200 bg-indigo-50' 
                      : 'border-gray-200'
                  }`}
                >
                  <div className="flex items-start gap-3 p-4">
                    {/* Icon */}
                    <div className={`p-2 rounded-full ${iconColor} flex-shrink-0`}>
                      <Icon className="w-5 h-5" />
                    </div>
                    
                    {/* Content */}
                    <div 
                      className="flex-1 min-w-0 cursor-pointer"
                      onClick={() => handleNotificationClick(notification)}
                    >
                      <div className="flex items-start justify-between mb-1">
                        <h3 className={`font-semibold text-gray-900 ${isUnread ? 'font-bold' : ''}`}>
                          {notification.title}
                        </h3>
                        {isUnread && (
                          <div className="w-2 h-2 bg-indigo-600 rounded-full flex-shrink-0 ml-2 mt-1.5" />
                        )}
                      </div>
                      
                      <p className="text-sm text-gray-600 mb-2">
                        {notification.message}
                      </p>
                      
                      <p className="text-xs text-gray-500">
                        {formatTime(notification.created_at)}
                      </p>
                    </div>
                    
                    {/* Actions */}
                    <div className="flex items-center gap-1 flex-shrink-0">
                      {isUnread && (
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            markAsRead(notification.id);
                          }}
                          className="p-1.5 hover:bg-gray-100 rounded-full transition-colors"
                          title="Mark as read"
                        >
                          <Check className="w-4 h-4 text-gray-600" />
                        </button>
                      )}
                      
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          if (window.confirm('Delete this notification?')) {
                            deleteNotification(notification.id);
                          }
                        }}
                        className="p-1.5 hover:bg-red-100 rounded-full transition-colors"
                        title="Delete"
                      >
                        <Trash2 className="w-4 h-4 text-red-600" />
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};

export default NotificationsPage;
