/**
 * Favorites API Service
 * CoachConnect v6.0.0
 * 
 * Handles all favorites-related API calls
 */

import api from './api';

const favoritesAPI = {
  /**
   * Get all favorites for current user
   */
  getFavorites: async (page = 1, perPage = 20) => {
    const response = await api.get('/api/favorites', {
      params: { page, per_page: perPage }
    });
    return response.data;
  },

  /**
   * Add a listing to favorites
   */
  addFavorite: async (listingId, notes = '') => {
    const response = await api.post(`/api/favorites/${listingId}`, { notes });
    return response.data;
  },

  /**
   * Remove a listing from favorites
   */
  removeFavorite: async (listingId) => {
    const response = await api.delete(`/api/favorites/${listingId}`);
    return response.data;
  },

  /**
   * Check if a listing is favorited
   */
  checkFavorite: async (listingId) => {
    const response = await api.get(`/api/favorites/check/${listingId}`);
    return response.data;
  },

  /**
   * Get favorites statistics
   */
  getFavoritesStats: async () => {
    const response = await api.get('/api/favorites/stats');
    return response.data;
  },

  /**
   * Toggle favorite status
   */
  toggleFavorite: async (listingId, isFavorited) => {
    if (isFavorited) {
      return await favoritesAPI.removeFavorite(listingId);
    } else {
      return await favoritesAPI.addFavorite(listingId);
    }
  }
};

export default favoritesAPI;
