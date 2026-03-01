/**
 * WebSocket Context
 * Version: 4.0.0 - Production
 * 
 * Real-time communication via Socket.IO
 */

import React, { createContext, useContext, useEffect, useState } from 'react';
import io from 'socket.io-client';
import { useAuth } from './AuthContext';
import { toast } from 'react-toastify';

const WebSocketContext = createContext(null);

export const useWebSocket = () => {
  const context = useContext(WebSocketContext);
  if (!context) {
    throw new Error('useWebSocket must be used within WebSocketProvider');
  }
  return context;
};

export const WebSocketProvider = ({ children }) => {
  const [socket, setSocket] = useState(null);
  const [connected, setConnected] = useState(false);
  const [onlineUsers, setOnlineUsers] = useState([]);
  const { user, isAuthenticated } = useAuth();

  useEffect(() => {
    if (isAuthenticated && user) {
      const socketURL = process.env.REACT_APP_WS_URL || 'http://localhost:5000';
      const token = localStorage.getItem('access_token');
      
      const newSocket = io(socketURL, {
        auth: { token },
        reconnection: true,
        reconnectionAttempts: 5,
        reconnectionDelay: 1000,
      });

      newSocket.on('connect', () => {
        setConnected(true);
      });

      newSocket.on('disconnect', () => {
        setConnected(false);
      });

      newSocket.on('error', (error) => {
        // Error handling - could add to error tracking service
        if (process.env.NODE_ENV === 'development') {
          console.error('WebSocket error:', error);
        }
      });

      // Listen for new messages
      newSocket.on('new_message', (data) => {
        toast.info(`New message from ${data.sender_name}`);
      });

      // Listen for notification events
      newSocket.on('notification', (data) => {
        toast.info(data.message);
      });

      // Listen for transaction updates
      newSocket.on('transaction_update', (data) => {
        toast.info(`Transaction #${data.transaction_id} updated: ${data.status}`);
      });

      // Listen for online users
      newSocket.on('online_users', (users) => {
        setOnlineUsers(users);
      });

      // Listen for typing indicators
      newSocket.on('user_typing', (data) => {
        // Handle typing indicator
      });

      setSocket(newSocket);

      return () => {
        newSocket.disconnect();
        setSocket(null);
        setConnected(false);
      };
    }
  }, [isAuthenticated, user]);

  const emit = (event, data) => {
    if (socket && connected) {
      socket.emit(event, data);
    }
  };

  const sendMessage = (conversationId, message) => {
    emit('send_message', { conversation_id: conversationId, message });
  };

  const joinConversation = (conversationId) => {
    emit('join_conversation', { conversation_id: conversationId });
  };

  const leaveConversation = (conversationId) => {
    emit('leave_conversation', { conversation_id: conversationId });
  };

  const sendTyping = (conversationId, isTyping) => {
    emit('typing', { conversation_id: conversationId, is_typing: isTyping });
  };

  const value = {
    socket,
    connected,
    onlineUsers,
    emit,
    sendMessage,
    joinConversation,
    leaveConversation,
    sendTyping,
  };

  return (
    <WebSocketContext.Provider value={value}>
      {children}
    </WebSocketContext.Provider>
  );
};

export default WebSocketContext;
