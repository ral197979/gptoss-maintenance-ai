import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { listingAPI } from '../services/api';

const HomePage = () => {
  const [listings, setListings] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    listingAPI.getListings({ limit: 6 }).then(res => {
      setListings(res.data.listings || []);
      setLoading(false);
    }).catch(err => setLoading(false));
  }, []);

  return (
    <div>
      <section className="bg-primary-600 text-white py-20"><div className="container-custom text-center"><h1 className="text-5xl font-bold mb-4">Welcome to the Marketplace</h1><p className="text-xl mb-8">Find amazing services, products, and more</p><Link to="/listings" className="btn bg-white text-primary-600 hover:bg-gray-100 px-8 py-3">Browse Listings</Link></div></section>
      <section className="py-16"><div className="container-custom"><h2 className="section-title">Featured Listings</h2>{loading ? <div className="grid grid-cols-1 md:grid-cols-3 gap-6">{[1,2,3].map(i => <div key={i} className="skeleton h-64"></div>)}</div> : <div className="grid grid-cols-1 md:grid-cols-3 gap-6">{listings.map(listing => <div key={listing.id} className="card hover:shadow-lg transition-shadow"><Link to={`/listings/${listing.id}`}><img loading=\"lazy\" src={listing.image_url || '/placeholder.jpg'} alt={listing.title} className="w-full h-48 object-cover rounded-lg mb-4" /><h3 className="text-xl font-semibold mb-2">{listing.title}</h3><p className="text-gray-600 mb-2">{listing.description?.substring(0, 100)}...</p><p className="text-primary-600 font-bold">${listing.price}</p></Link></div>)}</div>}</div></section>
    </div>
  );
};

export default HomePage;
