import React, { useEffect, useState } from 'react';
import { useAuth } from '../contexts/AuthContext';
import { analyticsAPI, listingAPI, transactionAPI } from '../services/api';
import { Link } from 'react-router-dom';

const DashboardPage = () => {
  const { user } = useAuth();
  const [stats, setStats] = useState(null);
  const [listings, setListings] = useState([]);
  const [transactions, setTransactions] = useState([]);

  useEffect(() => {
    analyticsAPI.getDashboard().then(res => setStats(res.data)).catch(e => console.error(e));
    if (user?.role === 'provider') {
      listingAPI.getMyListings({ limit: 5 }).then(res => setListings(res.data.listings || [])).catch(e => console.error(e));
    }
    transactionAPI.getTransactions({ limit: 5 }).then(res => setTransactions(res.data.transactions || [])).catch(e => console.error(e));
  }, [user]);

  return (
    <div className="container-custom py-8"><h1 className="page-title">Dashboard</h1><div className="grid grid-cols-1 md:grid-cols-3 gap-6 mb-8"><div className="card"><h3 className="text-lg font-semibold mb-2">Total Transactions</h3><p className="text-3xl font-bold text-primary-600">{stats?.total_transactions || 0}</p></div><div className="card"><h3 className="text-lg font-semibold mb-2">Total Revenue</h3><p className="text-3xl font-bold text-secondary-600">${stats?.total_revenue || 0}</p></div><div className="card"><h3 className="text-lg font-semibold mb-2">Active Listings</h3><p className="text-3xl font-bold text-primary-600">{stats?.active_listings || 0}</p></div></div>{user?.role === 'provider' && <div className="card mb-8"><div className="flex justify-between items-center mb-4"><h2 className="section-title">My Listings</h2><Link to="/listings/create" className="btn-primary">Create Listing</Link></div><div className="space-y-4">{listings.map(l => <div key={l.id} className="flex justify-between items-center p-4 border rounded"><div><h3 className="font-semibold">{l.title}</h3><p className="text-gray-600">${l.price}</p></div><Link to={`/listings/${l.id}/edit`} className="btn-secondary">Edit</Link></div>)}</div></div>}<div className="card"><h2 className="section-title">Recent Transactions</h2><div className="space-y-4">{transactions.map(t => <div key={t.id} className="flex justify-between items-center p-4 border rounded"><div><h3 className="font-semibold">Transaction #{t.id}</h3><p className="text-gray-600">{t.listing_title}</p></div><span className="badge badge-primary">{t.status}</span></div>)}</div></div></div>
  );
};

export default DashboardPage;
