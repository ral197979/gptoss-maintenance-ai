/**
 * Transcription API Service
 * CoachConnect v6.0.0
 */

import api from './api';

export const transcriptionAPI = {
  getSessionTranscriptions: async (sessionId) => {
    const response = await api.get(`/api/transcriptions/session/${sessionId}`);
    return response.data;
  },

  getTranscription: async (transcriptionId) => {
    const response = await api.get(`/api/transcriptions/${transcriptionId}`);
    return response.data;
  },

  searchTranscriptions: async (query) => {
    const response = await api.get('/api/transcriptions/search', { params: { q: query } });
    return response.data;
  },

  exportTranscription: async (transcriptionId, format = 'txt') => {
    const response = await api.get(`/api/transcriptions/${transcriptionId}/export`, {
      params: { format },
      responseType: 'blob'
    });
    return response.data;
  }
};

/**
 * Zoom API Service
 * CoachConnect v6.0.0
 */

export const zoomAPI = {
  createMeeting: async (sessionId, topic, startTime, duration = 60) => {
    const response = await api.post('/api/zoom/create-meeting', {
      session_id: sessionId,
      topic,
      start_time: startTime,
      duration
    });
    return response.data;
  },

  getSessionMeetings: async (sessionId) => {
    const response = await api.get(`/api/zoom/meetings/${sessionId}`);
    return response.data;
  },

  deleteMeeting: async (meetingId) => {
    const response = await api.delete(`/api/zoom/meetings/${meetingId}`);
    return response.data;
  }
};

export default { transcriptionAPI, zoomAPI };
