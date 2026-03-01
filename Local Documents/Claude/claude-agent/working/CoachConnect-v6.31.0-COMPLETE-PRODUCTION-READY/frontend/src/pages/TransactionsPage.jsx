/**
 * TransactionsPage Component - CoachConnect v5.0.4
 * Complete transaction history with filtering and status management
 */

import React, { useState, useEffect, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import { 
  CreditCard, 
  Search, 
  Filter, 
  Download,
  Calendar,
  DollarSign,
  CheckCircle,
  Clock,
  XCircle,
  AlertCircle,
  Loader,
  ChevronRight,
  TrendingUp,
  TrendingDown,
  RefreshCw
} from 'lucide-react';
import { transactionAPI } from '../services/api';
import { useAuth } from '../contexts/AuthContext';
import { useCurrency } from '../contexts/CurrencyContext';

const TransactionsPage = () => {
  const navigate = useNavigate();
  const { user } = useAuth();
  const { formatPrice } = useCurrency();
  
  const [transactions, setTransactions] = useState([]);
  const [filteredTransactions, setFilteredTransactions] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState('all'); // all, pending, completed, cancelled, disputed
  const [typeFilter, setTypeFilter] = useState('all'); // all, sent, received
  const [stats, setStats] = useState({
    total_spent: 0,
    total_received: 0,
    pending_count: 0,
    completed_count: 0,
  });

  // Load transactions
  const loadTransactions = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const response = await transactionAPI.getTransactions();
      const txns = response.data.transactions || [];
      setTransactions(txns);
      setFilteredTransactions(txns);
      
      // Calculate stats
      const calculatedStats = txns.reduce((acc, txn) => {
        const isSent = txn.buyer_id === user?.id;
        
        if (txn.status === 'completed') {
          if (isSent) {
            acc.total_spent += txn.amount;
          } else {
            acc.total_received += txn.amount;
          }
          acc.completed_count++;
        }
        
        if (txn.status === 'pending') {
          acc.pending_count++;
        }
        
        return acc;
      }, { total_spent: 0, total_received: 0, pending_count: 0, completed_count: 0 });
      
      setStats(calculatedStats);
    } catch (err) {
      console.error('Error loading transactions:', err);
      setError(err.response?.data?.message || 'Failed to load transactions');
    } finally {
      setLoading(false);
    }
  }, [user]);

  useEffect(() => {
    loadTransactions();
  }, [loadTransactions]);

  // Filter transactions
  useEffect(() => {
    let filtered = [...transactions];

    // Apply search filter
    if (searchQuery.trim()) {
      const query = searchQuery.toLowerCase();
      filtered = filtered.filter(txn => 
        txn.listing_title?.toLowerCase().includes(query) ||
        txn.other_party_name?.toLowerCase().includes(query) ||
        txn.transaction_id?.toLowerCase().includes(query)
      );
    }

    // Apply status filter
    if (statusFilter !== 'all') {
      filtered = filtered.filter(txn => txn.status === statusFilter);
    }

    // Apply type filter
    if (typeFilter === 'sent') {
      filtered = filtered.filter(txn => txn.buyer_id === user?.id);
    } else if (typeFilter === 'received') {
      filtered = filtered.filter(txn => txn.seller_id === user?.id);
    }

    setFilteredTransactions(filtered);
  }, [searchQuery, statusFilter, typeFilter, transactions, user]);

  // Get status badge
  const getStatusBadge = (status) => {
    const badges = {
      pending: { 
        icon: Clock, 
        color: 'bg-yellow-100 text-yellow-800', 
        label: 'Pending' 
      },
      confirmed: { 
        icon: CheckCircle, 
        color: 'bg-blue-100 text-blue-800', 
        label: 'Confirmed' 
      },
      completed: { 
        icon: CheckCircle, 
        color: 'bg-green-100 text-green-800', 
        label: 'Completed' 
      },
      cancelled: { 
        icon: XCircle, 
        color: 'bg-gray-100 text-gray-800', 
        label: 'Cancelled' 
      },
      disputed: { 
        icon: AlertCircle, 
        color: 'bg-red-100 text-red-800', 
        label: 'Disputed' 
      },
      refunded: { 
        icon: RefreshCw, 
        color: 'bg-purple-100 text-purple-800', 
        label: 'Refunded' 
      },
    };
    return badges[status] || { icon: AlertCircle, color: 'bg-gray-100 text-gray-800', label: status };
  };

  // Format date
  const formatDate = (dateString) => {
    const date = new Date(dateString);
    const now = new Date();
    const diff = now - date;
    
    const days = Math.floor(diff / 86400000);
    
    if (days < 1) return 'Today';
    if (days < 2) return 'Yesterday';
    if (days < 7) return `${days} days ago`;
    
    return date.toLocaleDateString([], { month: 'short', day: 'numeric', year: 'numeric' });
  };

  // Navigate to transaction detail
  const viewTransaction = (id) => {
    navigate(`/transactions/${id}`);
  };

  // Loading state
  if (loading) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center">
        <div className="text-center">
          <Loader className="w-8 h-8 animate-spin text-indigo-600 mx-auto mb-3" />
          <p className="text-gray-600">Loading transactions...</p>
        </div>
      </div>
    );
  }

  // Error state
  if (error) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center p-4">
        <div className="bg-white rounded-lg shadow-md p-8 max-w-md text-center">
          <AlertCircle className="w-12 h-12 text-red-500 mx-auto mb-4" />
          <h2 className="text-xl font-bold text-gray-900 mb-2">Oops!</h2>
          <p className="text-gray-600 mb-6">{error}</p>
          <button
            onClick={loadTransactions}
            className="bg-indigo-600 text-white px-6 py-2 rounded-lg hover:bg-indigo-700 transition-colors"
          >
            Try Again
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-50 pb-20">
      {/* Header */}
      <div className="bg-white border-b border-gray-200 sticky top-0 z-20">
        <div className="container-custom py-4">
          <div className="flex items-center justify-between mb-4">
            <h1 className="text-2xl font-bold text-gray-900">Transactions</h1>
            <button
              onClick={loadTransactions}
              className="p-2 hover:bg-gray-100 rounded-full transition-colors"
              title="Refresh"
            >
              <RefreshCw className="w-5 h-5 text-gray-600" />
            </button>
          </div>
          
          {/* Stats Cards */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 mb-4">
            <div className="bg-gradient-to-br from-green-50 to-green-100 p-4 rounded-lg border border-green-200">
              <div className="flex items-center gap-2 mb-1">
                <TrendingDown className="w-4 h-4 text-green-700" />
                <span className="text-xs text-green-700 font-medium">Spent</span>
              </div>
              <p className="text-lg font-bold text-green-900">
                {formatPrice(stats.total_spent)}
              </p>
            </div>
            
            <div className="bg-gradient-to-br from-blue-50 to-blue-100 p-4 rounded-lg border border-blue-200">
              <div className="flex items-center gap-2 mb-1">
                <TrendingUp className="w-4 h-4 text-blue-700" />
                <span className="text-xs text-blue-700 font-medium">Received</span>
              </div>
              <p className="text-lg font-bold text-blue-900">
                {formatPrice(stats.total_received)}
              </p>
            </div>
            
            <div className="bg-gradient-to-br from-yellow-50 to-yellow-100 p-4 rounded-lg border border-yellow-200">
              <div className="flex items-center gap-2 mb-1">
                <Clock className="w-4 h-4 text-yellow-700" />
                <span className="text-xs text-yellow-700 font-medium">Pending</span>
              </div>
              <p className="text-lg font-bold text-yellow-900">
                {stats.pending_count}
              </p>
            </div>
            
            <div className="bg-gradient-to-br from-indigo-50 to-indigo-100 p-4 rounded-lg border border-indigo-200">
              <div className="flex items-center gap-2 mb-1">
                <CheckCircle className="w-4 h-4 text-indigo-700" />
                <span className="text-xs text-indigo-700 font-medium">Completed</span>
              </div>
              <p className="text-lg font-bold text-indigo-900">
                {stats.completed_count}
              </p>
            </div>
          </div>
          
          {/* Search Bar */}
          <div className="relative mb-3">
            <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 text-gray-400 w-5 h-5" />
            <input
              type="text"
              placeholder="Search by listing, user, or transaction ID..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="w-full pl-10 pr-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
            />
          </div>
          
          {/* Filters */}
          <div className="flex gap-2 overflow-x-auto pb-2">
            <div className="flex items-center gap-2">
              <Filter className="w-4 h-4 text-gray-500" />
              <span className="text-sm text-gray-600">Filters:</span>
            </div>
            
            {/* Status Filters */}
            {['all', 'pending', 'completed', 'cancelled', 'disputed'].map((status) => (
              <button
                key={status}
                onClick={() => setStatusFilter(status)}
                className={`px-3 py-1 rounded-full text-xs font-medium whitespace-nowrap transition-colors ${
                  statusFilter === status
                    ? 'bg-indigo-100 text-indigo-700'
                    : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
                }`}
              >
                {status.charAt(0).toUpperCase() + status.slice(1)}
              </button>
            ))}
            
            {/* Type Filters */}
            <div className="border-l border-gray-300 pl-2 ml-2 flex gap-2">
              {['all', 'sent', 'received'].map((type) => (
                <button
                  key={type}
                  onClick={() => setTypeFilter(type)}
                  className={`px-3 py-1 rounded-full text-xs font-medium whitespace-nowrap transition-colors ${
                    typeFilter === type
                      ? 'bg-indigo-100 text-indigo-700'
                      : 'bg-gray-100 text-gray-600 hover:bg-gray-200'
                  }`}
                >
                  {type === 'sent' && '↑ '}
                  {type === 'received' && '↓ '}
                  {type.charAt(0).toUpperCase() + type.slice(1)}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Transactions List */}
      <div className="container-custom py-4">
        {filteredTransactions.length === 0 ? (
          <div className="text-center py-16">
            <CreditCard className="w-16 h-16 text-gray-300 mx-auto mb-4" />
            <h2 className="text-xl font-semibold text-gray-900 mb-2">
              {transactions.length === 0 ? 'No transactions yet' : 'No matching transactions'}
            </h2>
            <p className="text-gray-600 mb-6">
              {transactions.length === 0 
                ? 'Your transaction history will appear here' 
                : 'Try adjusting your filters or search query'}
            </p>
            {transactions.length === 0 && (
              <button
                onClick={() => navigate('/listings')}
                className="bg-indigo-600 text-white px-6 py-2 rounded-lg hover:bg-indigo-700 transition-colors"
              >
                Browse Coaches
              </button>
            )}
          </div>
        ) : (
          <div className="space-y-3">
            {filteredTransactions.map((transaction) => {
              const isSent = transaction.buyer_id === user?.id;
              const statusBadge = getStatusBadge(transaction.status);
              const StatusIcon = statusBadge.icon;
              
              return (
                <div
                  key={transaction.id}
                  onClick={() => viewTransaction(transaction.id)}
                  className="bg-white rounded-lg shadow-sm hover:shadow-md transition-shadow cursor-pointer border border-gray-200 p-4"
                >
                  <div className="flex items-start justify-between mb-3">
                    <div className="flex items-start gap-3 flex-1 min-w-0">
                      <div className={`p-2 rounded-full ${isSent ? 'bg-red-50' : 'bg-green-50'}`}>
                        {isSent ? (
                          <TrendingDown className="w-5 h-5 text-red-600" />
                        ) : (
                          <TrendingUp className="w-5 h-5 text-green-600" />
                        )}
                      </div>
                      
                      <div className="flex-1 min-w-0">
                        <h3 className="font-semibold text-gray-900 truncate mb-1">
                          {transaction.listing_title || 'Coaching Session'}
                        </h3>
                        <p className="text-sm text-gray-600">
                          {isSent ? 'To: ' : 'From: '}
                          <span className="font-medium">{transaction.other_party_name}</span>
                        </p>
                        <p className="text-xs text-gray-500 mt-1">
                          {formatDate(transaction.created_at)}
                        </p>
                      </div>
                    </div>
                    
                    <ChevronRight className="w-5 h-5 text-gray-400 flex-shrink-0 ml-2" />
                  </div>
                  
                  <div className="flex items-center justify-between pt-3 border-t border-gray-100">
                    <div className={`inline-flex items-center gap-1 px-2 py-1 rounded-full text-xs font-medium ${statusBadge.color}`}>
                      <StatusIcon className="w-3 h-3" />
                      {statusBadge.label}
                    </div>
                    
                    <p className={`text-lg font-bold ${isSent ? 'text-red-600' : 'text-green-600'}`}>
                      {isSent ? '-' : '+'}{formatPrice(transaction.amount)}
                    </p>
                  </div>
                  
                  {transaction.transaction_id && (
                    <p className="text-xs text-gray-500 mt-2 font-mono">
                      ID: {transaction.transaction_id}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Export Button */}
      {filteredTransactions.length > 0 && (
        <button
          className="fixed bottom-24 right-4 bg-white text-indigo-600 p-4 rounded-full shadow-lg hover:shadow-xl transition-shadow border-2 border-indigo-600 z-10"
          title="Export transactions"
        >
          <Download className="w-6 h-6" />
        </button>
      )}
    </div>
  );
};

export default TransactionsPage;
