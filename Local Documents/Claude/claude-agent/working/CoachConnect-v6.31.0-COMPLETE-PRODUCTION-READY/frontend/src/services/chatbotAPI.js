/**
 * Chatbot API Service
 * CoachConnect v6.0.0
 * 
 * API calls for AI chatbot
 */

import api from './api';

const chatbotAPI = {
  /**
   * Start a new chat session
   */
  startSession: async (language = 'en', context = {}) => {
    const response = await api.post('/api/chatbot/session/start', {
      language,
      context
    });
    return response.data;
  },

  /**
   * Send a message
   */
  sendMessage: async (sessionId, message, context = 'support') => {
    const response = await api.post(`/api/chatbot/session/${sessionId}/message`, {
      message,
      context
    });
    return response.data;
  },

  /**
   * Get chat history
   */
  getHistory: async (sessionId) => {
    const response = await api.get(`/api/chatbot/session/${sessionId}/history`);
    return response.data;
  },

  /**
   * Close session
   */
  closeSession: async (sessionId, rating = null, feedback = null) => {
    const response = await api.post(`/api/chatbot/session/${sessionId}/close`, {
      rating,
      feedback
    });
    return response.data;
  },

  /**
   * Get user's chat sessions
   */
  getUserSessions: async () => {
    const response = await api.get('/api/chatbot/sessions');
    return response.data;
  },

  // Admin endpoints
  admin: {
    getSessions: async (page = 1, perPage = 20) => {
      const response = await api.get('/api/chatbot/admin/sessions', {
        params: { page, per_page: perPage }
      });
      return response.data;
    },

    getStats: async () => {
      const response = await api.get('/api/chatbot/admin/stats');
      return response.data;
    }
  }
};

export default chatbotAPI;
