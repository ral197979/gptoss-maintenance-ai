import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { listingAPI } from '../services/api';

const HomePage = () => {
  const [listings, setListings] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    listingAPI.getListings({ limit: 6 })
      .then(res => {
        setListings(res.data.listings || []);
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, []);

  return (
    <div className="container-custom py-8">
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-gray-900 mb-2">CoachConnect</h1>
        <p className="text-gray-600 mb-4">Find coaches across 50+ specialties. Book sessions, track progress, and grow.</p>
        <Link to="/listings" className="btn-primary inline-block">Browse Listings</Link>
      </div>

      <div>
        <h2 className="text-xl font-semibold text-gray-900 mb-4">Featured Listings</h2>
        {loading ? (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {[1, 2, 3].map(i => (
              <div key={i} className="skeleton h-48 rounded"></div>
            ))}
          </div>
        ) : listings.length === 0 ? (
          <p className="text-gray-500">No listings available yet.</p>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {listings.map(listing => (
              <Link
                key={listing.id}
                to={`/listings/${listing.id}`}
                className="block border border-gray-200 rounded-lg p-4 hover:border-gray-300 transition-colors bg-white"
              >
                {listing.image_url && (
                  <img
                    loading="lazy"
                    src={listing.image_url}
                    alt={listing.title}
                    className="w-full h-40 object-cover rounded mb-3"
                  />
                )}
                <h3 className="font-semibold text-gray-900 mb-1">{listing.title}</h3>
                <p className="text-sm text-gray-600 mb-2">
                  {listing.description?.substring(0, 100)}
                  {listing.description?.length > 100 ? '...' : ''}
                </p>
                <p className="text-sm font-medium text-gray-900">${listing.price}</p>
              </Link>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};

export default HomePage;
