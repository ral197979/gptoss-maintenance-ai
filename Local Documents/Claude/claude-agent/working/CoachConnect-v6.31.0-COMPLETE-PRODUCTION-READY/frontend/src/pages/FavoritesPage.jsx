/**
 * FavoritesPage Component
 * CoachConnect v6.0.0
 * 
 * Displays user's favorite listings
 */

import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Heart, MapPin, Star, Trash2, Search } from 'lucide-react';
import favoritesAPI from '../services/favoritesAPI';
import { useAuth } from '../contexts/AuthContext';

const FavoritesPage = () => {
  const navigate = useNavigate();
  const { user } = useAuth();
  
  const [favorites, setFavorites] = useState([]);
  const [loading, setLoading] = useState(true);
  const [stats, setStats] = useState(null);
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [searchQuery, setSearchQuery] = useState('');

  useEffect(() => {
    if (!user) {
      navigate('/login');
      return;
    }
    loadFavorites();
    loadStats();
  }, [user, page]);

  const loadFavorites = async () => {
    setLoading(true);
    try {
      const data = await favoritesAPI.getFavorites(page, 20);
      setFavorites(data.favorites);
      setTotalPages(data.pages);
    } catch (err) {
      console.error('Error loading favorites:', err);
    } finally {
      setLoading(false);
    }
  };

  const loadStats = async () => {
    try {
      const data = await favoritesAPI.getFavoritesStats();
      setStats(data);
    } catch (err) {
      console.error('Error loading stats:', err);
    }
  };

  const handleRemoveFavorite = async (listingId) => {
    if (!confirm('Remove this listing from favorites?')) return;
    
    try {
      await favoritesAPI.removeFavorite(listingId);
      setFavorites(favorites.filter(f => f.listing_id !== listingId));
      if (stats) {
        setStats({ ...stats, total_favorites: stats.total_favorites - 1 });
      }
    } catch (err) {
      console.error('Error removing favorite:', err);
      alert('Failed to remove favorite');
    }
  };

  const filteredFavorites = favorites.filter(favorite =>
    favorite.listing.title.toLowerCase().includes(searchQuery.toLowerCase()) ||
    favorite.listing.category.toLowerCase().includes(searchQuery.toLowerCase())
  );

  if (loading && page === 1) {
    return (
      <div className="container-custom py-8">
        <div className="animate-pulse space-y-4">
          {[1, 2, 3, 4, 5].map(i => (
            <div key={i} className="h-32 bg-gray-200 rounded-lg"></div>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="bg-gray-50 min-h-screen">
      {/* Header */}
      <div className="bg-white border-b">
        <div className="container-custom py-6">
          <div className="flex items-center gap-3 mb-4">
            <Heart className="w-8 h-8 text-red-500 fill-current" />
            <h1 className="text-3xl font-bold text-gray-900">My Favorites</h1>
          </div>
          
          {stats && (
            <div className="flex gap-4 text-sm text-gray-600">
              <span>{stats.total_favorites} favorite listings</span>
              <span>•</span>
              <span>{Object.keys(stats.categories).length} categories</span>
            </div>
          )}
        </div>
      </div>

      {/* Search Bar */}
      <div className="bg-white border-b">
        <div className="container-custom py-4">
          <div className="relative">
            <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 w-5 h-5 text-gray-400" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search favorites..."
              className="w-full pl-10 pr-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent"
            />
          </div>
        </div>
      </div>

      {/* Content */}
      <div className="container-custom py-6">
        {filteredFavorites.length === 0 ? (
          <div className="text-center py-16">
            <Heart className="w-16 h-16 mx-auto mb-4 text-gray-300" />
            <h2 className="text-xl font-semibold text-gray-900 mb-2">
              {searchQuery ? 'No matching favorites' : 'No favorites yet'}
            </h2>
            <p className="text-gray-600 mb-6">
              {searchQuery 
                ? 'Try adjusting your search query'
                : 'Start browsing and save listings you love!'
              }
            </p>
            {!searchQuery && (
              <button 
                onClick={() => navigate('/listings')}
                className="btn-primary"
              >
                Browse Listings
              </button>
            )}
          </div>
        ) : (
          <div className="space-y-4">
            {filteredFavorites.map(favorite => (
              <FavoriteCard
                key={favorite.id}
                favorite={favorite}
                onRemove={handleRemoveFavorite}
                onClick={() => navigate(`/listings/${favorite.listing_id}`)}
              />
            ))}

            {/* Pagination */}
            {totalPages > 1 && (
              <div className="flex justify-center gap-2 pt-6">
                <button
                  onClick={() => setPage(p => Math.max(1, p - 1))}
                  disabled={page === 1}
                  className="px-4 py-2 border rounded-lg disabled:opacity-50 disabled:cursor-not-allowed hover:bg-gray-50"
                >
                  Previous
                </button>
                <span className="px-4 py-2">
                  Page {page} of {totalPages}
                </span>
                <button
                  onClick={() => setPage(p => Math.min(totalPages, p + 1))}
                  disabled={page === totalPages}
                  className="px-4 py-2 border rounded-lg disabled:opacity-50 disabled:cursor-not-allowed hover:bg-gray-50"
                >
                  Next
                </button>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

// Favorite Card Component
const FavoriteCard = ({ favorite, onRemove, onClick }) => {
  const listing = favorite.listing;
  
  return (
    <div className="bg-white rounded-lg shadow-sm border hover:shadow-md transition-shadow overflow-hidden">
      <div className="flex gap-4 p-4">
        {/* Image */}
        <div 
          onClick={onClick}
          className="w-32 h-32 rounded-lg overflow-hidden cursor-pointer flex-shrink-0"
        >
          <img loading="lazy"
            src={listing.images?.[0] || listing.image_url || '/default-listing.png'}
            alt={listing.title}
            className="w-full h-full object-cover hover:scale-105 transition-transform"
          />
        </div>

        {/* Content */}
        <div className="flex-1 min-w-0">
          <div 
            onClick={onClick}
            className="cursor-pointer"
          >
            <h3 className="text-lg font-semibold text-gray-900 mb-1 hover:text-blue-600 truncate">
              {listing.title}
            </h3>
            
            <div className="flex items-center gap-2 text-sm text-gray-600 mb-2">
              <span className="px-2 py-1 bg-blue-100 text-blue-800 rounded">
                {listing.category}
              </span>
              {listing.location && (
                <span className="flex items-center gap-1">
                  <MapPin className="w-4 h-4" />
                  {listing.location}
                </span>
              )}
            </div>

            <div className="flex items-center gap-3 mb-2">
              {listing.average_rating > 0 && (
                <div className="flex items-center gap-1">
                  <Star className="w-4 h-4 text-yellow-400 fill-current" />
                  <span className="text-sm font-medium">{listing.average_rating.toFixed(1)}</span>
                  <span className="text-sm text-gray-500">({listing.total_reviews})</span>
                </div>
              )}
              <span className="text-lg font-bold text-gray-900">
                ${listing.price}/hr
              </span>
            </div>

            {listing.description && (
              <p className="text-sm text-gray-600 line-clamp-2">
                {listing.description}
              </p>
            )}
          </div>

          {favorite.notes && (
            <div className="mt-2 text-sm text-gray-500 italic">
              Note: {favorite.notes}
            </div>
          )}

          <div className="flex items-center justify-between mt-3 text-xs text-gray-400">
            <span>Added {new Date(favorite.created_at).toLocaleDateString()}</span>
          </div>
        </div>

        {/* Remove Button */}
        <button
          onClick={(e) => {
            e.stopPropagation();
            onRemove(listing.id);
          }}
          className="p-2 hover:bg-red-50 rounded-lg transition-colors self-start"
          title="Remove from favorites"
        >
          <Trash2 className="w-5 h-5 text-red-500" />
        </button>
      </div>
    </div>
  );
};

export default FavoritesPage;
