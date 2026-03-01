/**
 * AdminReviewModerationPage - CoachConnect v5.6.0
 * Admin page for moderating user reviews before publishing
 */

import React, { useState, useEffect } from 'react';
import { IoCheckmarkCircle, IoCloseCircle, IoWarning, IoEyeOutline, IoTrashOutline, IoRefreshOutline } from 'react-icons/io5';
import { FaStar } from 'react-icons/fa';
import api from '../../services/api';

const AdminReviewModerationPage = () => {
  const [reviews, setReviews] = useState([]);
  const [filter, setFilter] = useState('pending'); // pending, approved, rejected, all
  const [isLoading, setIsLoading] = useState(true);
  const [selectedReview, setSelectedReview] = useState(null);

  useEffect(() => {
    loadReviews();
  }, [filter]);

  const loadReviews = async () => {
    setIsLoading(true);
    try {
      const response = await api.get('/admin/reviews', {
        params: { status: filter === 'all' ? null : filter }
      });
      setReviews(response.data.reviews || []);
    } catch (error) {
      console.error('Error loading reviews:', error);
    } finally {
      setIsLoading(false);
    }
  };

  const handleApprove = async (reviewId) => {
    try {
      await api.post(`/admin/reviews/${reviewId}/approve`);
      setReviews(reviews.map(r => 
        r.id === reviewId ? { ...r, status: 'approved', moderated_at: new Date().toISOString() } : r
      ));
      if (selectedReview?.id === reviewId) {
        setSelectedReview(null);
      }
    } catch (error) {
      console.error('Error approving review:', error);
      alert('Failed to approve review');
    }
  };

  const handleReject = async (reviewId, reason) => {
    const rejectionReason = reason || prompt('Reason for rejection (optional):');
    
    try {
      await api.post(`/admin/reviews/${reviewId}/reject`, {
        reason: rejectionReason
      });
      setReviews(reviews.map(r => 
        r.id === reviewId 
          ? { ...r, status: 'rejected', rejection_reason: rejectionReason, moderated_at: new Date().toISOString() } 
          : r
      ));
      if (selectedReview?.id === reviewId) {
        setSelectedReview(null);
      }
    } catch (error) {
      console.error('Error rejecting review:', error);
      alert('Failed to reject review');
    }
  };

  const handleDelete = async (reviewId) => {
    if (!window.confirm('Are you sure you want to permanently delete this review?')) {
      return;
    }

    try {
      await api.delete(`/admin/reviews/${reviewId}`);
      setReviews(reviews.filter(r => r.id !== reviewId));
      if (selectedReview?.id === reviewId) {
        setSelectedReview(null);
      }
    } catch (error) {
      console.error('Error deleting review:', error);
      alert('Failed to delete review');
    }
  };

  const renderStars = (rating) => {
    return (
      <div className="flex gap-1">
        {[1, 2, 3, 4, 5].map((star) => (
          <FaStar
            key={star}
            className={`w-4 h-4 ${
              star <= rating ? 'text-yellow-400' : 'text-gray-300 dark:text-gray-600'
            }`}
          />
        ))}
      </div>
    );
  };

  const getStatusBadge = (status) => {
    const badges = {
      pending: 'bg-yellow-100 text-yellow-800 dark:bg-yellow-900/20 dark:text-yellow-300',
      approved: 'bg-green-100 text-green-800 dark:bg-green-900/20 dark:text-green-300',
      rejected: 'bg-red-100 text-red-800 dark:bg-red-900/20 dark:text-red-300'
    };

    return (
      <span className={`inline-block px-2 py-1 text-xs font-medium rounded-full ${badges[status] || badges.pending}`}>
        {status.charAt(0).toUpperCase() + status.slice(1)}
      </span>
    );
  };

  const pendingCount = reviews.filter(r => r.status === 'pending').length;
  const approvedCount = reviews.filter(r => r.status === 'approved').length;
  const rejectedCount = reviews.filter(r => r.status === 'rejected').length;

  return (
    <div className="min-h-screen bg-gray-50 dark:bg-gray-900 py-8">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Header */}
        <div className="mb-8">
          <h1 className="text-3xl font-bold text-gray-900 dark:text-white mb-2">
            Review Moderation
          </h1>
          <p className="text-gray-600 dark:text-gray-400">
            Approve or reject reviews before they appear publicly
          </p>
        </div>

        {/* Stats */}
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-6">
          <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
            <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Pending</p>
            <p className="text-2xl font-bold text-yellow-600">{pendingCount}</p>
          </div>
          <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
            <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Approved</p>
            <p className="text-2xl font-bold text-green-600">{approvedCount}</p>
          </div>
          <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
            <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Rejected</p>
            <p className="text-2xl font-bold text-red-600">{rejectedCount}</p>
          </div>
          <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
            <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Total</p>
            <p className="text-2xl font-bold text-gray-900 dark:text-white">{reviews.length}</p>
          </div>
        </div>

        {/* Filters */}
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow mb-6 p-4">
          <div className="flex items-center gap-4">
            <span className="text-sm font-medium text-gray-700 dark:text-gray-300">Filter:</span>
            <div className="flex gap-2">
              {['pending', 'approved', 'rejected', 'all'].map((f) => (
                <button
                  key={f}
                  onClick={() => setFilter(f)}
                  className={`px-4 py-2 rounded-lg text-sm font-medium transition-colors ${
                    filter === f
                      ? 'bg-indigo-600 text-white'
                      : 'bg-gray-100 dark:bg-gray-700 text-gray-700 dark:text-gray-300 hover:bg-gray-200 dark:hover:bg-gray-600'
                  }`}
                >
                  {f.charAt(0).toUpperCase() + f.slice(1)}
                </button>
              ))}
            </div>
            <button
              onClick={loadReviews}
              className="ml-auto p-2 text-gray-400 hover:text-gray-600 dark:hover:text-gray-200"
              title="Refresh"
            >
              <IoRefreshOutline className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Reviews List */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* List */}
          <div className="lg:col-span-2 space-y-4">
            {isLoading ? (
              <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-8 text-center">
                <IoRefreshOutline className="w-8 h-8 animate-spin text-gray-400 mx-auto mb-2" />
                <p className="text-gray-600 dark:text-gray-400">Loading reviews...</p>
              </div>
            ) : reviews.length === 0 ? (
              <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-8 text-center">
                <IoCheckmarkCircle className="w-12 h-12 text-gray-400 mx-auto mb-2" />
                <p className="text-gray-600 dark:text-gray-400">No reviews to moderate</p>
              </div>
            ) : (
              reviews.map((review) => (
                <div
                  key={review.id}
                  className={`bg-white dark:bg-gray-800 rounded-lg shadow p-6 cursor-pointer transition-colors ${
                    selectedReview?.id === review.id ? 'ring-2 ring-indigo-500' : 'hover:shadow-lg'
                  }`}
                  onClick={() => setSelectedReview(review)}
                >
                  <div className="flex items-start justify-between mb-3">
                    <div className="flex-1">
                      <div className="flex items-center gap-2 mb-1">
                        <p className="font-semibold text-gray-900 dark:text-white">
                          {review.reviewer_name || 'Anonymous'}
                        </p>
                        {getStatusBadge(review.status)}
                      </div>
                      <div className="flex items-center gap-2">
                        {renderStars(review.rating)}
                        <span className="text-sm text-gray-500 dark:text-gray-400">
                          for {review.coach_name}
                        </span>
                      </div>
                    </div>
                  </div>

                  <p className="text-gray-700 dark:text-gray-300 mb-3 line-clamp-2">
                    {review.comment}
                  </p>

                  <div className="flex items-center justify-between text-sm text-gray-500 dark:text-gray-400">
                    <span>{new Date(review.created_at).toLocaleDateString()}</span>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        setSelectedReview(review);
                      }}
                      className="text-indigo-600 hover:text-indigo-700 dark:text-indigo-400 flex items-center gap-1"
                    >
                      <IoEyeOutline className="w-4 h-4" />
                      View
                    </button>
                  </div>
                </div>
              ))
            )}
          </div>

          {/* Detail Panel */}
          <div className="lg:col-span-1">
            {selectedReview ? (
              <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6 sticky top-4">
                <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-4">
                  Review Details
                </h3>

                <div className="space-y-4">
                  <div>
                    <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Status</p>
                    {getStatusBadge(selectedReview.status)}
                  </div>

                  <div>
                    <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Rating</p>
                    {renderStars(selectedReview.rating)}
                  </div>

                  <div>
                    <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Reviewer</p>
                    <p className="text-gray-900 dark:text-white">{selectedReview.reviewer_name || 'Anonymous'}</p>
                  </div>

                  <div>
                    <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Coach</p>
                    <p className="text-gray-900 dark:text-white">{selectedReview.coach_name}</p>
                  </div>

                  <div>
                    <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Comment</p>
                    <p className="text-gray-900 dark:text-white">{selectedReview.comment}</p>
                  </div>

                  <div>
                    <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Submitted</p>
                    <p className="text-gray-900 dark:text-white">
                      {new Date(selectedReview.created_at).toLocaleString()}
                    </p>
                  </div>

                  {selectedReview.moderated_at && (
                    <div>
                      <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Moderated</p>
                      <p className="text-gray-900 dark:text-white">
                        {new Date(selectedReview.moderated_at).toLocaleString()}
                      </p>
                    </div>
                  )}

                  {selectedReview.rejection_reason && (
                    <div>
                      <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">Rejection Reason</p>
                      <p className="text-red-600 dark:text-red-400">{selectedReview.rejection_reason}</p>
                    </div>
                  )}
                </div>

                {/* Actions */}
                <div className="mt-6 pt-6 border-t border-gray-200 dark:border-gray-700 space-y-2">
                  {selectedReview.status === 'pending' && (
                    <>
                      <button
                        onClick={() => handleApprove(selectedReview.id)}
                        className="w-full flex items-center justify-center gap-2 bg-green-600 hover:bg-green-700 text-white px-4 py-2 rounded-lg transition-colors"
                      >
                        <IoCheckmarkCircle className="w-5 h-5" />
                        Approve Review
                      </button>
                      <button
                        onClick={() => handleReject(selectedReview.id)}
                        className="w-full flex items-center justify-center gap-2 bg-red-600 hover:bg-red-700 text-white px-4 py-2 rounded-lg transition-colors"
                      >
                        <IoCloseCircle className="w-5 h-5" />
                        Reject Review
                      </button>
                    </>
                  )}

                  <button
                    onClick={() => handleDelete(selectedReview.id)}
                    className="w-full flex items-center justify-center gap-2 bg-gray-600 hover:bg-gray-700 text-white px-4 py-2 rounded-lg transition-colors"
                  >
                    <IoTrashOutline className="w-5 h-5" />
                    Delete Permanently
                  </button>
                </div>
              </div>
            ) : (
              <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6 text-center sticky top-4">
                <IoWarning className="w-12 h-12 text-gray-400 mx-auto mb-2" />
                <p className="text-gray-600 dark:text-gray-400">
                  Select a review to view details and take action
                </p>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

export default AdminReviewModerationPage;
