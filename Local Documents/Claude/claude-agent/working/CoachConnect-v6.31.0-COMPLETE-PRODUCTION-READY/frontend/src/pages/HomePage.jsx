import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { listingAPI } from '../services/api';

const HomePage = () => {
  const [listings, setListings] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    listingAPI.getListings({ limit: 6 })
      .then(res => {
        setListings(res.data.listings || []);
        setLoading(false);
      })
      .catch(() => {
        setError('Unable to load listings.');
        setLoading(false);
      });
  }, []);

  return (
    <div className="max-w-6xl mx-auto px-4 py-8">
      <div className="mb-8">
        <h1 className="text-2xl font-semibold text-gray-900 mb-2">Browse Coaches</h1>
        <p className="text-gray-600">Find and book coaching sessions from verified professionals.</p>
      </div>

      <div className="flex items-center justify-between mb-6">
        <h2 className="text-lg font-medium text-gray-800">Featured Listings</h2>
        <Link to="/listings" className="text-sm font-medium text-blue-600 hover:text-blue-700">
          View all
        </Link>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 text-red-700 text-sm rounded px-4 py-3 mb-6">
          {error}
        </div>
      )}

      {loading ? (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {[1, 2, 3].map(i => (
            <div key={i} className="bg-white border border-gray-200 rounded-lg p-4 animate-pulse">
              <div className="bg-gray-200 h-40 rounded mb-3" />
              <div className="bg-gray-200 h-4 rounded w-3/4 mb-2" />
              <div className="bg-gray-200 h-3 rounded w-1/2" />
            </div>
          ))}
        </div>
      ) : listings.length === 0 ? (
        <div className="text-center py-12 text-gray-500">
          No listings available yet.
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {listings.map(listing => (
            <Link
              key={listing.id}
              to={`/listings/${listing.id}`}
              className="bg-white border border-gray-200 rounded-lg overflow-hidden hover:border-gray-300 transition-colors"
            >
              <img
                loading="lazy"
                src={listing.image_url || '/placeholder.jpg'}
                alt={listing.title}
                className="w-full h-40 object-cover"
              />
              <div className="p-4">
                <h3 className="text-sm font-semibold text-gray-900 mb-1">{listing.title}</h3>
                <p className="text-xs text-gray-500 mb-2 line-clamp-2">
                  {listing.description?.substring(0, 100)}
                </p>
                <p className="text-sm font-medium text-gray-900">${listing.price}</p>
              </div>
            </Link>
          ))}
        </div>
      )}
    </div>
  );
};

export default HomePage;
