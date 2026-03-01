/**
 * TransactionDetailPage Component - CoachConnect v5.0.4
 * Detailed transaction view with status management and actions
 */

import React, { useState, useEffect, useCallback } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { 
  ArrowLeft,
  CheckCircle,
  Clock,
  XCircle,
  AlertCircle,
  Loader,
  DollarSign,
  Calendar,
  User,
  MapPin,
  MessageCircle,
  Star,
  Download,
  RefreshCw,
  CreditCard,
  Shield,
  Info,
  FileText,
  TrendingUp,
  TrendingDown
} from 'lucide-react';
import { transactionAPI, messageAPI } from '../services/api';
import { useAuth } from '../contexts/AuthContext';
import { useCurrency } from '../contexts/CurrencyContext';

const TransactionDetailPage = () => {
  const { id } = useParams();
  const navigate = useNavigate();
  const { user } = useAuth();
  const { formatPrice } = useCurrency();
  
  const [transaction, setTransaction] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [actionLoading, setActionLoading] = useState(false);
  const [showCancelModal, setShowCancelModal] = useState(false);
  const [showCompleteModal, setShowCompleteModal] = useState(false);
  const [showRatingModal, setShowRatingModal] = useState(false);
  const [cancelReason, setCancelReason] = useState('');
  const [rating, setRating] = useState(5);
  const [review, setReview] = useState('');

  // Load transaction
  const loadTransaction = useCallback(async () => {
    try {
      setLoading(true);
      setError(null);
      const response = await transactionAPI.getTransaction(id);
      setTransaction(response.data);
    } catch (err) {
      console.error('Error loading transaction:', err);
      setError(err.response?.data?.message || 'Failed to load transaction');
    } finally {
      setLoading(false);
    }
  }, [id]);

  useEffect(() => {
    loadTransaction();
  }, [loadTransaction]);

  // Get status configuration
  const getStatusConfig = (status) => {
    const configs = {
      pending: {
        icon: Clock,
        color: 'bg-yellow-100 text-yellow-800 border-yellow-200',
        bgColor: 'bg-yellow-50',
        label: 'Pending',
        description: 'Awaiting confirmation',
      },
      confirmed: {
        icon: CheckCircle,
        color: 'bg-blue-100 text-blue-800 border-blue-200',
        bgColor: 'bg-blue-50',
        label: 'Confirmed',
        description: 'Payment confirmed, session scheduled',
      },
      completed: {
        icon: CheckCircle,
        color: 'bg-green-100 text-green-800 border-green-200',
        bgColor: 'bg-green-50',
        label: 'Completed',
        description: 'Session completed successfully',
      },
      cancelled: {
        icon: XCircle,
        color: 'bg-gray-100 text-gray-800 border-gray-200',
        bgColor: 'bg-gray-50',
        label: 'Cancelled',
        description: 'Transaction was cancelled',
      },
      disputed: {
        icon: AlertCircle,
        color: 'bg-red-100 text-red-800 border-red-200',
        bgColor: 'bg-red-50',
        label: 'Disputed',
        description: 'Transaction is under review',
      },
      refunded: {
        icon: RefreshCw,
        color: 'bg-purple-100 text-purple-800 border-purple-200',
        bgColor: 'bg-purple-50',
        label: 'Refunded',
        description: 'Payment has been refunded',
      },
    };
    return configs[status] || configs.pending;
  };

  // Handle cancel transaction
  const handleCancel = async () => {
    if (!cancelReason.trim()) {
      alert('Please provide a reason for cancellation');
      return;
    }
    
    try {
      setActionLoading(true);
      await transactionAPI.cancelTransaction(id, cancelReason);
      setShowCancelModal(false);
      setCancelReason('');
      await loadTransaction();
      alert('Transaction cancelled successfully');
    } catch (err) {
      console.error('Error cancelling transaction:', err);
      alert(err.response?.data?.message || 'Failed to cancel transaction');
    } finally {
      setActionLoading(false);
    }
  };

  // Handle complete transaction
  const handleComplete = async () => {
    try {
      setActionLoading(true);
      await transactionAPI.completeTransaction(id);
      setShowCompleteModal(false);
      await loadTransaction();
      setShowRatingModal(true);
    } catch (err) {
      console.error('Error completing transaction:', err);
      alert(err.response?.data?.message || 'Failed to complete transaction');
    } finally {
      setActionLoading(false);
    }
  };

  // Handle rate transaction
  const handleRate = async () => {
    try {
      setActionLoading(true);
      await transactionAPI.rateTransaction(id, rating, review);
      setShowRatingModal(false);
      setRating(5);
      setReview('');
      await loadTransaction();
      alert('Thank you for your feedback!');
    } catch (err) {
      console.error('Error rating transaction:', err);
      alert(err.response?.data?.message || 'Failed to submit rating');
    } finally {
      setActionLoading(false);
    }
  };

  // Contact other party
  const handleContact = async () => {
    try {
      // Navigate to messages with the other party
      navigate(`/messages`);
    } catch (err) {
      console.error('Error opening messages:', err);
    }
  };

  // Format date/time
  const formatDateTime = (dateString) => {
    const date = new Date(dateString);
    return date.toLocaleString([], { 
      month: 'long', 
      day: 'numeric', 
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit'
    });
  };

  // Loading state
  if (loading) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center">
        <div className="text-center">
          <Loader className="w-8 h-8 animate-spin text-indigo-600 mx-auto mb-3" />
          <p className="text-gray-600">Loading transaction...</p>
        </div>
      </div>
    );
  }

  // Error state
  if (error || !transaction) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center p-4">
        <div className="bg-white rounded-lg shadow-md p-8 max-w-md text-center">
          <AlertCircle className="w-12 h-12 text-red-500 mx-auto mb-4" />
          <h2 className="text-xl font-bold text-gray-900 mb-2">Oops!</h2>
          <p className="text-gray-600 mb-6">{error || 'Transaction not found'}</p>
          <button
            onClick={() => navigate('/transactions')}
            className="bg-indigo-600 text-white px-6 py-2 rounded-lg hover:bg-indigo-700 transition-colors"
          >
            Back to Transactions
          </button>
        </div>
      </div>
    );
  }

  const statusConfig = getStatusConfig(transaction.status);
  const StatusIcon = statusConfig.icon;
  const isBuyer = transaction.buyer_id === user?.id;
  const canCancel = ['pending', 'confirmed'].includes(transaction.status) && !transaction.cancelled_at;
  const canComplete = transaction.status === 'confirmed' && isBuyer;
  const canRate = transaction.status === 'completed' && !transaction.rating && isBuyer;

  return (
    <div className="min-h-screen bg-gray-50 pb-20">
      {/* Header */}
      <div className="bg-white border-b border-gray-200 sticky top-0 z-20">
        <div className="container-custom py-4">
          <div className="flex items-center gap-3">
            <button
              onClick={() => navigate('/transactions')}
              className="p-2 hover:bg-gray-100 rounded-full transition-colors"
            >
              <ArrowLeft className="w-5 h-5" />
            </button>
            <div className="flex-1">
              <h1 className="text-xl font-bold text-gray-900">Transaction Details</h1>
              <p className="text-sm text-gray-500">ID: {transaction.transaction_id || id}</p>
            </div>
          </div>
        </div>
      </div>

      <div className="container-custom py-4 space-y-4">
        {/* Status Card */}
        <div className={`${statusConfig.bgColor} border-2 ${statusConfig.color} rounded-lg p-6`}>
          <div className="flex items-start gap-4">
            <div className={`p-3 rounded-full ${statusConfig.color}`}>
              <StatusIcon className="w-6 h-6" />
            </div>
            <div className="flex-1">
              <h2 className="text-lg font-bold mb-1">{statusConfig.label}</h2>
              <p className="text-sm opacity-90">{statusConfig.description}</p>
              {transaction.cancelled_at && (
                <p className="text-sm mt-2 opacity-75">
                  Cancelled on {formatDateTime(transaction.cancelled_at)}
                </p>
              )}
            </div>
          </div>
        </div>

        {/* Amount Card */}
        <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-3">
              <div className={`p-3 rounded-full ${isBuyer ? 'bg-red-50' : 'bg-green-50'}`}>
                {isBuyer ? (
                  <TrendingDown className="w-6 h-6 text-red-600" />
                ) : (
                  <TrendingUp className="w-6 h-6 text-green-600" />
                )}
              </div>
              <div>
                <p className="text-sm text-gray-600">{isBuyer ? 'You Paid' : 'You Received'}</p>
                <p className={`text-3xl font-bold ${isBuyer ? 'text-red-600' : 'text-green-600'}`}>
                  {formatPrice(transaction.amount)}
                </p>
              </div>
            </div>
          </div>

          <div className="pt-4 border-t border-gray-200 space-y-2 text-sm">
            <div className="flex justify-between">
              <span className="text-gray-600">Service Amount</span>
              <span className="font-medium">{formatPrice(transaction.subtotal || transaction.amount)}</span>
            </div>
            {transaction.platform_fee && (
              <div className="flex justify-between">
                <span className="text-gray-600">Platform Fee</span>
                <span className="font-medium">{formatPrice(transaction.platform_fee)}</span>
              </div>
            )}
            {transaction.tax && (
              <div className="flex justify-between">
                <span className="text-gray-600">Tax</span>
                <span className="font-medium">{formatPrice(transaction.tax)}</span>
              </div>
            )}
          </div>
        </div>

        {/* Listing Info */}
        <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
          <h3 className="font-semibold text-gray-900 mb-4 flex items-center gap-2">
            <FileText className="w-5 h-5 text-indigo-600" />
            Session Details
          </h3>
          
          <div className="space-y-3">
            <div className="flex items-start gap-3">
              <Info className="w-5 h-5 text-gray-400 mt-0.5" />
              <div>
                <p className="text-sm text-gray-600">Title</p>
                <p className="font-medium">{transaction.listing_title || 'Coaching Session'}</p>
              </div>
            </div>
            
            {transaction.session_date && (
              <div className="flex items-start gap-3">
                <Calendar className="w-5 h-5 text-gray-400 mt-0.5" />
                <div>
                  <p className="text-sm text-gray-600">Scheduled Date</p>
                  <p className="font-medium">{formatDateTime(transaction.session_date)}</p>
                </div>
              </div>
            )}
            
            {transaction.session_duration && (
              <div className="flex items-start gap-3">
                <Clock className="w-5 h-5 text-gray-400 mt-0.5" />
                <div>
                  <p className="text-sm text-gray-600">Duration</p>
                  <p className="font-medium">{transaction.session_duration} minutes</p>
                </div>
              </div>
            )}
            
            {transaction.session_location && (
              <div className="flex items-start gap-3">
                <MapPin className="w-5 h-5 text-gray-400 mt-0.5" />
                <div>
                  <p className="text-sm text-gray-600">Location</p>
                  <p className="font-medium">{transaction.session_location}</p>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Parties Involved */}
        <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
          <h3 className="font-semibold text-gray-900 mb-4 flex items-center gap-2">
            <User className="w-5 h-5 text-indigo-600" />
            Parties
          </h3>
          
          <div className="space-y-4">
            <div>
              <p className="text-sm text-gray-600 mb-2">
                {isBuyer ? 'Coach (Seller)' : 'Client (Buyer)'}
              </p>
              <div className="flex items-center gap-3">
                <img loading=\"lazy\"
                  src={transaction.other_party_avatar || '/default-avatar.png'}
                  alt={transaction.other_party_name}
                  className="w-10 h-10 rounded-full object-cover"
                />
                <div className="flex-1">
                  <p className="font-medium">{transaction.other_party_name}</p>
                  {transaction.other_party_email && (
                    <p className="text-sm text-gray-600">{transaction.other_party_email}</p>
                  )}
                </div>
              </div>
            </div>
            
            <button
              onClick={handleContact}
              className="w-full bg-indigo-50 text-indigo-700 px-4 py-2 rounded-lg hover:bg-indigo-100 transition-colors flex items-center justify-center gap-2"
            >
              <MessageCircle className="w-4 h-4" />
              Send Message
            </button>
          </div>
        </div>

        {/* Payment Info */}
        <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
          <h3 className="font-semibold text-gray-900 mb-4 flex items-center gap-2">
            <CreditCard className="w-5 h-5 text-indigo-600" />
            Payment Information
          </h3>
          
          <div className="space-y-2 text-sm">
            <div className="flex justify-between">
              <span className="text-gray-600">Payment Method</span>
              <span className="font-medium">{transaction.payment_method || 'Credit Card'}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-gray-600">Transaction Date</span>
              <span className="font-medium">{formatDateTime(transaction.created_at)}</span>
            </div>
            {transaction.completed_at && (
              <div className="flex justify-between">
                <span className="text-gray-600">Completed Date</span>
                <span className="font-medium">{formatDateTime(transaction.completed_at)}</span>
              </div>
            )}
            <div className="flex justify-between">
              <span className="text-gray-600">Payment Gateway</span>
              <span className="font-medium">{transaction.gateway || 'Stripe'}</span>
            </div>
          </div>
        </div>

        {/* Rating (if exists) */}
        {transaction.rating && (
          <div className="bg-white rounded-lg shadow-sm border border-gray-200 p-6">
            <h3 className="font-semibold text-gray-900 mb-4 flex items-center gap-2">
              <Star className="w-5 h-5 text-yellow-500 fill-current" />
              Your Rating
            </h3>
            
            <div className="flex items-center gap-1 mb-2">
              {[1, 2, 3, 4, 5].map((star) => (
                <Star
                  key={star}
                  className={`w-6 h-6 ${
                    star <= transaction.rating
                      ? 'text-yellow-500 fill-current'
                      : 'text-gray-300'
                  }`}
                />
              ))}
            </div>
            
            {transaction.review && (
              <p className="text-gray-700 mt-3">{transaction.review}</p>
            )}
          </div>
        )}

        {/* Action Buttons */}
        <div className="space-y-3">
          {canComplete && (
            <button
              onClick={() => setShowCompleteModal(true)}
              className="w-full bg-green-600 text-white px-6 py-3 rounded-lg hover:bg-green-700 transition-colors font-medium flex items-center justify-center gap-2"
            >
              <CheckCircle className="w-5 h-5" />
              Mark as Completed
            </button>
          )}
          
          {canRate && (
            <button
              onClick={() => setShowRatingModal(true)}
              className="w-full bg-yellow-600 text-white px-6 py-3 rounded-lg hover:bg-yellow-700 transition-colors font-medium flex items-center justify-center gap-2"
            >
              <Star className="w-5 h-5" />
              Rate This Session
            </button>
          )}
          
          {canCancel && (
            <button
              onClick={() => setShowCancelModal(true)}
              className="w-full bg-red-600 text-white px-6 py-3 rounded-lg hover:bg-red-700 transition-colors font-medium flex items-center justify-center gap-2"
            >
              <XCircle className="w-5 h-5" />
              Cancel Transaction
            </button>
          )}
        </div>
      </div>

      {/* Cancel Modal */}
      {showCancelModal && (
        <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center p-4 z-50">
          <div className="bg-white rounded-lg max-w-md w-full p-6">
            <h3 className="text-xl font-bold mb-4">Cancel Transaction</h3>
            <p className="text-gray-600 mb-4">
              Please provide a reason for cancellation. This action cannot be undone.
            </p>
            <textarea
              value={cancelReason}
              onChange={(e) => setCancelReason(e.target.value)}
              placeholder="Reason for cancellation..."
              rows={4}
              className="w-full border border-gray-300 rounded-lg p-3 focus:ring-2 focus:ring-red-500 focus:border-transparent mb-4"
            />
            <div className="flex gap-3">
              <button
                onClick={() => {
                  setShowCancelModal(false);
                  setCancelReason('');
                }}
                className="flex-1 bg-gray-200 text-gray-800 px-4 py-2 rounded-lg hover:bg-gray-300 transition-colors"
                disabled={actionLoading}
              >
                Close
              </button>
              <button
                onClick={handleCancel}
                className="flex-1 bg-red-600 text-white px-4 py-2 rounded-lg hover:bg-red-700 transition-colors disabled:bg-red-400"
                disabled={actionLoading}
              >
                {actionLoading ? 'Cancelling...' : 'Confirm Cancel'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Complete Modal */}
      {showCompleteModal && (
        <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center p-4 z-50">
          <div className="bg-white rounded-lg max-w-md w-full p-6">
            <h3 className="text-xl font-bold mb-4">Complete Transaction</h3>
            <p className="text-gray-600 mb-6">
              Confirm that the coaching session has been completed successfully.
            </p>
            <div className="flex gap-3">
              <button
                onClick={() => setShowCompleteModal(false)}
                className="flex-1 bg-gray-200 text-gray-800 px-4 py-2 rounded-lg hover:bg-gray-300 transition-colors"
                disabled={actionLoading}
              >
                Cancel
              </button>
              <button
                onClick={handleComplete}
                className="flex-1 bg-green-600 text-white px-4 py-2 rounded-lg hover:bg-green-700 transition-colors disabled:bg-green-400"
                disabled={actionLoading}
              >
                {actionLoading ? 'Processing...' : 'Confirm'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Rating Modal */}
      {showRatingModal && (
        <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center p-4 z-50">
          <div className="bg-white rounded-lg max-w-md w-full p-6">
            <h3 className="text-xl font-bold mb-4">Rate Your Experience</h3>
            
            <div className="mb-4">
              <p className="text-gray-600 mb-2">How would you rate this session?</p>
              <div className="flex gap-2 justify-center my-4">
                {[1, 2, 3, 4, 5].map((star) => (
                  <button
                    key={star}
                    onClick={() => setRating(star)}
                    className="transition-transform hover:scale-110"
                  >
                    <Star
                      className={`w-10 h-10 ${
                        star <= rating
                          ? 'text-yellow-500 fill-current'
                          : 'text-gray-300'
                      }`}
                    />
                  </button>
                ))}
              </div>
            </div>
            
            <div className="mb-4">
              <p className="text-gray-600 mb-2">Share your experience (optional)</p>
              <textarea
                value={review}
                onChange={(e) => setReview(e.target.value)}
                placeholder="Tell others about your experience..."
                rows={4}
                className="w-full border border-gray-300 rounded-lg p-3 focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
              />
            </div>
            
            <div className="flex gap-3">
              <button
                onClick={() => {
                  setShowRatingModal(false);
                  setRating(5);
                  setReview('');
                }}
                className="flex-1 bg-gray-200 text-gray-800 px-4 py-2 rounded-lg hover:bg-gray-300 transition-colors"
                disabled={actionLoading}
              >
                Skip
              </button>
              <button
                onClick={handleRate}
                className="flex-1 bg-indigo-600 text-white px-4 py-2 rounded-lg hover:bg-indigo-700 transition-colors disabled:bg-indigo-400"
                disabled={actionLoading}
              >
                {actionLoading ? 'Submitting...' : 'Submit Rating'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default TransactionDetailPage;
