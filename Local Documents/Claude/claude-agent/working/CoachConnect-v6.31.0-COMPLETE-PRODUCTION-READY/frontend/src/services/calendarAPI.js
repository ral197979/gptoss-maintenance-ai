/**
 * Calendar API Service
 * CoachConnect v6.0.0
 * 
 * Handles all calendar integration API calls
 */

import api from './api';

const calendarAPI = {
  /**
   * Google Calendar OAuth
   */
  connectGoogle: async () => {
    const response = await api.get('/api/calendar/google/connect');
    return response.data;
  },

  completeGoogleAuth: async (code) => {
    const response = await api.post('/api/calendar/google/callback', { code });
    return response.data;
  },

  /**
   * Outlook Calendar OAuth
   */
  connectOutlook: async () => {
    const response = await api.get('/api/calendar/outlook/connect');
    return response.data;
  },

  completeOutlookAuth: async (code) => {
    const response = await api.post('/api/calendar/outlook/callback', { code });
    return response.data;
  },

  /**
   * Calendar Connections
   */
  listConnections: async () => {
    const response = await api.get('/api/calendar/connections');
    return response.data;
  },

  getConnection: async (connectionId) => {
    const response = await api.get(`/api/calendar/connections/${connectionId}`);
    return response.data;
  },

  updateConnection: async (connectionId, settings) => {
    const response = await api.put(`/api/calendar/connections/${connectionId}`, settings);
    return response.data;
  },

  disconnectCalendar: async (connectionId) => {
    const response = await api.delete(`/api/calendar/connections/${connectionId}`);
    return response.data;
  },

  /**
   * Calendar Events
   */
  createEvent: async (eventData) => {
    const response = await api.post('/api/calendar/create-event', eventData);
    return response.data;
  },

  getBookingEvents: async (bookingId) => {
    const response = await api.get(`/api/calendar/events/${bookingId}`);
    return response.data;
  },

  getSyncStatus: async () => {
    const response = await api.get('/api/calendar/sync-status');
    return response.data;
  },

  /**
   * Helper: Handle OAuth redirect
   */
  handleOAuthCallback: (provider) => {
    // Extract code from URL
    const params = new URLSearchParams(window.location.search);
    const code = params.get('code');
    const error = params.get('error');

    if (error) {
      throw new Error(`OAuth failed: ${error}`);
    }

    return code;
  },

  /**
   * Helper: Open OAuth popup
   */
  openOAuthPopup: (url, provider) => {
    const width = 600;
    const height = 700;
    const left = window.screen.width / 2 - width / 2;
    const top = window.screen.height / 2 - height / 2;

    const popup = window.open(
      url,
      `${provider}_oauth`,
      `width=${width},height=${height},left=${left},top=${top}`
    );

    return new Promise((resolve, reject) => {
      const checkPopup = setInterval(() => {
        if (!popup || popup.closed) {
          clearInterval(checkPopup);
          reject(new Error('OAuth popup closed'));
        }

        try {
          if (popup.location.href.includes('/calendar/callback')) {
            const params = new URLSearchParams(popup.location.search);
            const code = params.get('code');
            const error = params.get('error');

            clearInterval(checkPopup);
            popup.close();

            if (error) {
              reject(new Error(`OAuth failed: ${error}`));
            } else {
              resolve(code);
            }
          }
        } catch (e) {
          // Cross-origin error (expected while on OAuth provider's page)
        }
      }, 500);
    });
  }
};

export default calendarAPI;
