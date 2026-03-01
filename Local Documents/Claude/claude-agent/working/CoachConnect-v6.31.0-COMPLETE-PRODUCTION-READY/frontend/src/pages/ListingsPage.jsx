import React, { useEffect, useState, useCallback, useRef } from 'react';
import { listingAPI } from '../services/api';
import { Link } from 'react-router-dom';

const ListingsPage = () => {
  const [listings, setListings] = useState([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const abortControllerRef = useRef(null);

  // Debounce search input (500ms delay)
  useEffect(() => {
    const timer = setTimeout(() => {
      setDebouncedSearch(search);
    }, 500);

    return () => clearTimeout(timer);
  }, [search]);

  // Load listings when debounced search changes
  useEffect(() => {
    loadListings();
    
    // Cleanup function to cancel ongoing requests
    return () => {
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
      }
    };
  }, [debouncedSearch]);

  const loadListings = useCallback(() => {
    // Cancel any ongoing request
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }

    // Create new abort controller for this request
    abortControllerRef.current = new AbortController();

    setLoading(true);
    listingAPI.getListings({ q: debouncedSearch })
      .then(res => {
        setListings(res.data.listings || []);
        setLoading(false);
      })
      .catch(err => {
        // Don't set error state if request was cancelled
        if (err.name !== 'CanceledError' && err.name !== 'AbortError') {
          console.error('Error loading listings:', err);
          setLoading(false);
        }
      });
  }, [debouncedSearch]);

  return (
    <div className="container-custom py-8"><h1 className="page-title">Browse Listings</h1><div className="mb-8"><input type="text" placeholder="Search listings..." value={search} onChange={(e) => setSearch(e.target.value)} className="input max-w-md" />{search !== debouncedSearch && <span className="ml-2 text-sm text-gray-500">Searching...</span>}</div>{loading ? <div className="grid grid-cols-1 md:grid-cols-3 gap-6">{[1,2,3,4,5,6].map(i => <div key={i} className="skeleton h-64"></div>)}</div> : <div className="grid grid-cols-1 md:grid-cols-3 gap-6">{listings.map(listing => <div key={listing.id} className="card hover:shadow-lg transition-shadow"><Link to={`/listings/${listing.id}`}><img loading=\"lazy\" src={listing.image_url || '/placeholder.jpg'} alt={listing.title} className="w-full h-48 object-cover rounded-lg mb-4" /><h3 className="text-xl font-semibold mb-2">{listing.title}</h3><p className="text-gray-600 mb-2">{listing.description?.substring(0, 100)}...</p><p className="text-primary-600 font-bold">${listing.price}</p></Link></div>)}</div>}</div>
  );
};

export default ListingsPage;
