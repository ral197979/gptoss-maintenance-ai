/**
 * Video API Service
 * CoachConnect v6.0.0
 * 
 * Handles all video recording API calls
 */

import api from './api';

const videoAPI = {
  /**
   * Upload video recording
   */
  uploadVideo: async (file, sessionId, title, description, recordingType = 'session', onProgress) => {
    const formData = new FormData();
    formData.append('video', file);
    formData.append('session_id', sessionId);
    formData.append('title', title);
    formData.append('description', description);
    formData.append('recording_type', recordingType);

    const response = await api.post('/api/video/upload', formData, {
      headers: {
        'Content-Type': 'multipart/form-data'
      },
      onUploadProgress: (progressEvent) => {
        if (onProgress) {
          const progress = Math.round((progressEvent.loaded * 100) / progressEvent.total);
          onProgress(progress);
        }
      }
    });

    return response.data;
  },

  /**
   * Get session recordings
   */
  getSessionRecordings: async (sessionId) => {
    const response = await api.get(`/api/video/recordings/${sessionId}`);
    return response.data;
  },

  /**
   * Get user's recordings
   */
  getMyRecordings: async (page = 1, perPage = 20) => {
    const response = await api.get('/api/video/recordings', {
      params: { page, per_page: perPage }
    });
    return response.data;
  },

  /**
   * Get video details
   */
  getVideo: async (videoId) => {
    const response = await api.get(`/api/video/${videoId}`);
    return response.data;
  },

  /**
   * Delete video
   */
  deleteVideo: async (videoId) => {
    const response = await api.delete(`/api/video/${videoId}`);
    return response.data;
  },

  /**
   * Get video stream URL
   */
  getStreamUrl: (videoId) => {
    return `${api.defaults.baseURL}/api/video/stream/${videoId}`;
  },

  /**
   * Get thumbnail URL
   */
  getThumbnailUrl: (filename) => {
    return `${api.defaults.baseURL}/api/video/thumbnails/${filename}`;
  },

  /**
   * Track video view
   */
  trackView: async (videoId, durationWatched, lastPosition) => {
    const response = await api.post(`/api/video/${videoId}/track-view`, {
      duration_watched: durationWatched,
      last_position: lastPosition
    });
    return response.data;
  },

  /**
   * Get video statistics
   */
  getVideoStats: async (videoId) => {
    const response = await api.get(`/api/video/${videoId}/stats`);
    return response.data;
  }
};

export default videoAPI;
