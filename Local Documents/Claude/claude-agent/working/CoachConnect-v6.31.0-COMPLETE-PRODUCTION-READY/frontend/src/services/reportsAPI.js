/**
 * Reports API Service
 * CoachConnect v6.0.0
 * 
 * Handles all reporting-related API calls
 */

import api from './api';

const reportsAPI = {
  /**
   * Create a new report
   */
  createReport: async (reportData) => {
    const response = await api.post('/api/reports', reportData);
    return response.data;
  },

  /**
   * Report a listing
   */
  reportListing: async (listingId, reason, description, evidenceUrls = []) => {
    const reportData = {
      report_type: 'listing',
      listing_id: listingId,
      reason,
      description,
      evidence_urls: evidenceUrls
    };
    return await reportsAPI.createReport(reportData);
  },

  /**
   * Report a user
   */
  reportUser: async (userId, reason, description, evidenceUrls = []) => {
    const reportData = {
      report_type: 'user',
      reported_user_id: userId,
      reason,
      description,
      evidence_urls: evidenceUrls
    };
    return await reportsAPI.createReport(reportData);
  },

  /**
   * Get user's reports
   */
  getMyReports: async (page = 1, perPage = 20, status = null) => {
    const params = { page, per_page: perPage };
    if (status) params.status = status;
    
    const response = await api.get('/api/reports', { params });
    return response.data;
  },

  /**
   * Get a specific report
   */
  getReport: async (reportId) => {
    const response = await api.get(`/api/reports/${reportId}`);
    return response.data;
  },

  /**
   * Resolve a report (admin only)
   */
  resolveReport: async (reportId, resolution, actionTaken) => {
    const response = await api.post(`/api/reports/${reportId}/resolve`, {
      resolution,
      action_taken: actionTaken
    });
    return response.data;
  },

  /**
   * Dismiss a report (admin only)
   */
  dismissReport: async (reportId, resolution) => {
    const response = await api.post(`/api/reports/${reportId}/dismiss`, {
      resolution
    });
    return response.data;
  },

  /**
   * Get report statistics (admin only)
   */
  getReportsStats: async () => {
    const response = await api.get('/api/reports/stats');
    return response.data;
  }
};

export default reportsAPI;
