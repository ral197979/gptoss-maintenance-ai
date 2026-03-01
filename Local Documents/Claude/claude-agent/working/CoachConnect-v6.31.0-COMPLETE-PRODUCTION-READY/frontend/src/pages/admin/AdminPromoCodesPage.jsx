/**
 * AdminPromoCodesPage - CoachConnect v5.7.0
 * Create, manage, and track promo codes
 */

import React, { useState, useEffect } from 'react';
import { IoAddOutline, IoRefreshOutline, IoTrashOutline, IoStatsChartOutline, IoCheckmarkCircle, IoCloseCircle } from 'react-icons/io5';
import { promoCodeEngine } from '../../utils/promoCodeEngine';

const AdminPromoCodesPage = () => {
  const [promoCodes, setPromoCodes] = useState([]);
  const [loading, setLoading] = useState(true);
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [selectedCode, setSelectedCode] = useState(null);
  const [analytics, setAnalytics] = useState(null);

  // Form state
  const [formData, setFormData] = useState({
    code: '',
    discount_type: 'percentage',
    discount_value: 10,
    min_purchase: 0,
    max_discount: null,
    max_uses: null,
    max_uses_per_user: 1,
    expires_at: '',
    is_active: true
  });

  useEffect(() => {
    loadPromoCodes();
  }, []);

  const loadPromoCodes = async () => {
    setLoading(true);
    try {
      const codes = await promoCodeEngine.listPromoCodes();
      setPromoCodes(codes);
    } catch (error) {
      console.error('Error loading promo codes:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleGenerateCode = () => {
    const code = promoCodeEngine.generateRandomCode(8);
    setFormData({ ...formData, code });
  };

  const handleCreateCode = async (e) => {
    e.preventDefault();

    // Validate
    if (!formData.code || !promoCodeEngine.isValidCodeFormat(formData.code)) {
      alert('Invalid code format. Use 4-20 alphanumeric characters.');
      return;
    }

    if (formData.discount_value <= 0) {
      alert('Discount value must be greater than 0');
      return;
    }

    const result = await promoCodeEngine.createPromoCode(formData);

    if (result.success) {
      alert('Promo code created successfully!');
      setShowCreateModal(false);
      setFormData({
        code: '',
        discount_type: 'percentage',
        discount_value: 10,
        min_purchase: 0,
        max_discount: null,
        max_uses: null,
        max_uses_per_user: 1,
        expires_at: '',
        is_active: true
      });
      loadPromoCodes();
    } else {
      alert(`Failed to create promo code: ${result.error}`);
    }
  };

  const handleDeactivate = async (codeId) => {
    if (!confirm('Are you sure you want to deactivate this promo code?')) {
      return;
    }

    const result = await promoCodeEngine.deactivatePromoCode(codeId);

    if (result.success) {
      loadPromoCodes();
    } else {
      alert(`Failed to deactivate: ${result.error}`);
    }
  };

  const handleViewAnalytics = async (code) => {
    setSelectedCode(code);
    const analyticsData = await promoCodeEngine.getCodeAnalytics(code.id);
    setAnalytics(analyticsData);
  };

  const getStatusBadge = (code) => {
    if (!code.is_active) {
      return <span className="px-2 py-1 text-xs rounded-full bg-red-100 text-red-800 dark:bg-red-900/20 dark:text-red-300">Inactive</span>;
    }
    if (promoCodeEngine.isExpired(code.expires_at)) {
      return <span className="px-2 py-1 text-xs rounded-full bg-gray-100 text-gray-800 dark:bg-gray-700 dark:text-gray-300">Expired</span>;
    }
    if (code.max_uses && code.total_uses >= code.max_uses) {
      return <span className="px-2 py-1 text-xs rounded-full bg-yellow-100 text-yellow-800 dark:bg-yellow-900/20 dark:text-yellow-300">Limit Reached</span>;
    }
    return <span className="px-2 py-1 text-xs rounded-full bg-green-100 text-green-800 dark:bg-green-900/20 dark:text-green-300">Active</span>;
  };

  return (
    <div className="min-h-screen bg-gray-50 dark:bg-gray-900 py-8">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Header */}
        <div className="flex items-center justify-between mb-8">
          <div>
            <h1 className="text-3xl font-bold text-gray-900 dark:text-white mb-2">Promo Codes</h1>
            <p className="text-gray-600 dark:text-gray-400">Create and manage promotional discount codes</p>
          </div>
          <div className="flex gap-3">
            <button
              onClick={loadPromoCodes}
              className="flex items-center gap-2 px-4 py-2 bg-gray-200 dark:bg-gray-700 text-gray-700 dark:text-gray-200 rounded-lg hover:bg-gray-300 dark:hover:bg-gray-600"
            >
              <IoRefreshOutline className="w-5 h-5" />
              Refresh
            </button>
            <button
              onClick={() => setShowCreateModal(true)}
              className="flex items-center gap-2 px-4 py-2 bg-indigo-600 text-white rounded-lg hover:bg-indigo-700"
            >
              <IoAddOutline className="w-5 h-5" />
              Create Code
            </button>
          </div>
        </div>

        {/* Promo Codes Table */}
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow overflow-hidden">
          {loading ? (
            <div className="p-12 text-center">
              <IoRefreshOutline className="w-8 h-8 animate-spin text-gray-400 mx-auto mb-2" />
              <p className="text-gray-600 dark:text-gray-400">Loading promo codes...</p>
            </div>
          ) : promoCodes.length === 0 ? (
            <div className="p-12 text-center">
              <p className="text-gray-600 dark:text-gray-400">No promo codes yet. Create your first one!</p>
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead className="bg-gray-50 dark:bg-gray-900">
                  <tr>
                    <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 dark:text-gray-400 uppercase tracking-wider">Code</th>
                    <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 dark:text-gray-400 uppercase tracking-wider">Discount</th>
                    <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 dark:text-gray-400 uppercase tracking-wider">Usage</th>
                    <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 dark:text-gray-400 uppercase tracking-wider">Expires</th>
                    <th className="px-6 py-3 text-left text-xs font-medium text-gray-500 dark:text-gray-400 uppercase tracking-wider">Status</th>
                    <th className="px-6 py-3 text-right text-xs font-medium text-gray-500 dark:text-gray-400 uppercase tracking-wider">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-200 dark:divide-gray-700">
                  {promoCodes.map((code) => (
                    <tr key={code.id} className="hover:bg-gray-50 dark:hover:bg-gray-700/50">
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="font-mono font-bold text-gray-900 dark:text-white">{code.code}</span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-gray-900 dark:text-white">
                          {promoCodeEngine.formatDiscount(code.discount_type, code.discount_value)}
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-gray-600 dark:text-gray-400">
                          {code.total_uses || 0} {code.max_uses ? `/ ${code.max_uses}` : ''}
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        <span className="text-gray-600 dark:text-gray-400">
                          {code.expires_at ? new Date(code.expires_at).toLocaleDateString() : 'Never'}
                        </span>
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap">
                        {getStatusBadge(code)}
                      </td>
                      <td className="px-6 py-4 whitespace-nowrap text-right text-sm font-medium">
                        <div className="flex items-center justify-end gap-2">
                          <button
                            onClick={() => handleViewAnalytics(code)}
                            className="text-indigo-600 hover:text-indigo-900 dark:text-indigo-400"
                          >
                            <IoStatsChartOutline className="w-5 h-5" />
                          </button>
                          {code.is_active && (
                            <button
                              onClick={() => handleDeactivate(code.id)}
                              className="text-red-600 hover:text-red-900 dark:text-red-400"
                            >
                              <IoCloseCircle className="w-5 h-5" />
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Create Modal */}
        {showCreateModal && (
          <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50 p-4">
            <div className="bg-white dark:bg-gray-800 rounded-lg shadow-xl max-w-2xl w-full max-h-[90vh] overflow-y-auto">
              <div className="p-6">
                <h2 className="text-2xl font-bold text-gray-900 dark:text-white mb-6">Create Promo Code</h2>
                
                <form onSubmit={handleCreateCode} className="space-y-4">
                  {/* Code */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                      Code
                    </label>
                    <div className="flex gap-2">
                      <input
                        type="text"
                        value={formData.code}
                        onChange={(e) => setFormData({ ...formData, code: e.target.value.toUpperCase() })}
                        className="flex-1 px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-indigo-500 dark:bg-gray-700 dark:text-white font-mono"
                        placeholder="SUMMER2024"
                        required
                      />
                      <button
                        type="button"
                        onClick={handleGenerateCode}
                        className="px-4 py-2 bg-gray-200 dark:bg-gray-700 text-gray-700 dark:text-gray-200 rounded-lg hover:bg-gray-300 dark:hover:bg-gray-600"
                      >
                        Generate
                      </button>
                    </div>
                  </div>

                  {/* Discount Type */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                      Discount Type
                    </label>
                    <select
                      value={formData.discount_type}
                      onChange={(e) => setFormData({ ...formData, discount_type: e.target.value })}
                      className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-indigo-500 dark:bg-gray-700 dark:text-white"
                    >
                      <option value="percentage">Percentage Off</option>
                      <option value="fixed">Fixed Amount Off</option>
                      <option value="free_shipping">Free Shipping</option>
                    </select>
                  </div>

                  {/* Discount Value */}
                  {formData.discount_type !== 'free_shipping' && (
                    <div>
                      <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                        Discount Value {formData.discount_type === 'percentage' ? '(%)' : '($)'}
                      </label>
                      <input
                        type="number"
                        value={formData.discount_value}
                        onChange={(e) => setFormData({ ...formData, discount_value: parseFloat(e.target.value) })}
                        className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-indigo-500 dark:bg-gray-700 dark:text-white"
                        min="0"
                        step={formData.discount_type === 'percentage' ? '1' : '0.01'}
                        required
                      />
                    </div>
                  )}

                  {/* Min Purchase */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                      Minimum Purchase ($) - Optional
                    </label>
                    <input
                      type="number"
                      value={formData.min_purchase}
                      onChange={(e) => setFormData({ ...formData, min_purchase: parseFloat(e.target.value) || 0 })}
                      className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-indigo-500 dark:bg-gray-700 dark:text-white"
                      min="0"
                      step="0.01"
                    />
                  </div>

                  {/* Max Discount */}
                  {formData.discount_type === 'percentage' && (
                    <div>
                      <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                        Maximum Discount ($) - Optional
                      </label>
                      <input
                        type="number"
                        value={formData.max_discount || ''}
                        onChange={(e) => setFormData({ ...formData, max_discount: parseFloat(e.target.value) || null })}
                        className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-indigo-500 dark:bg-gray-700 dark:text-white"
                        min="0"
                        step="0.01"
                        placeholder="No limit"
                      />
                    </div>
                  )}

                  {/* Max Uses */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                      Maximum Total Uses - Optional
                    </label>
                    <input
                      type="number"
                      value={formData.max_uses || ''}
                      onChange={(e) => setFormData({ ...formData, max_uses: parseInt(e.target.value) || null })}
                      className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-indigo-500 dark:bg-gray-700 dark:text-white"
                      min="1"
                      placeholder="Unlimited"
                    />
                  </div>

                  {/* Max Uses Per User */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                      Maximum Uses Per User
                    </label>
                    <input
                      type="number"
                      value={formData.max_uses_per_user}
                      onChange={(e) => setFormData({ ...formData, max_uses_per_user: parseInt(e.target.value) || 1 })}
                      className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-indigo-500 dark:bg-gray-700 dark:text-white"
                      min="1"
                      required
                    />
                  </div>

                  {/* Expires At */}
                  <div>
                    <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                      Expiration Date - Optional
                    </label>
                    <input
                      type="datetime-local"
                      value={formData.expires_at}
                      onChange={(e) => setFormData({ ...formData, expires_at: e.target.value })}
                      className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-indigo-500 dark:bg-gray-700 dark:text-white"
                    />
                  </div>

                  {/* Buttons */}
                  <div className="flex gap-3 pt-4">
                    <button
                      type="submit"
                      className="flex-1 bg-indigo-600 hover:bg-indigo-700 text-white px-6 py-3 rounded-lg font-semibold"
                    >
                      Create Promo Code
                    </button>
                    <button
                      type="button"
                      onClick={() => setShowCreateModal(false)}
                      className="flex-1 bg-gray-200 dark:bg-gray-700 text-gray-700 dark:text-gray-200 px-6 py-3 rounded-lg font-semibold hover:bg-gray-300 dark:hover:bg-gray-600"
                    >
                      Cancel
                    </button>
                  </div>
                </form>
              </div>
            </div>
          </div>
        )}

        {/* Analytics Modal */}
        {selectedCode && analytics && (
          <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50 p-4">
            <div className="bg-white dark:bg-gray-800 rounded-lg shadow-xl max-w-2xl w-full">
              <div className="p-6">
                <div className="flex items-center justify-between mb-6">
                  <h2 className="text-2xl font-bold text-gray-900 dark:text-white">
                    Analytics: {selectedCode.code}
                  </h2>
                  <button
                    onClick={() => { setSelectedCode(null); setAnalytics(null); }}
                    className="text-gray-400 hover:text-gray-600 dark:hover:text-gray-200"
                  >
                    <IoCloseCircle className="w-6 h-6" />
                  </button>
                </div>

                <div className="grid grid-cols-2 gap-4 mb-6">
                  <div className="bg-blue-50 dark:bg-blue-900/20 rounded-lg p-4">
                    <p className="text-sm text-blue-600 dark:text-blue-400 mb-1">Total Uses</p>
                    <p className="text-3xl font-bold text-blue-900 dark:text-blue-100">{analytics.total_uses}</p>
                  </div>
                  <div className="bg-green-50 dark:bg-green-900/20 rounded-lg p-4">
                    <p className="text-sm text-green-600 dark:text-green-400 mb-1">Total Revenue</p>
                    <p className="text-3xl font-bold text-green-900 dark:text-green-100">
                      {promoCodeEngine.formatCurrency(analytics.total_revenue)}
                    </p>
                  </div>
                  <div className="bg-red-50 dark:bg-red-900/20 rounded-lg p-4">
                    <p className="text-sm text-red-600 dark:text-red-400 mb-1">Total Discount</p>
                    <p className="text-3xl font-bold text-red-900 dark:text-red-100">
                      {promoCodeEngine.formatCurrency(analytics.total_discount)}
                    </p>
                  </div>
                  <div className="bg-purple-50 dark:bg-purple-900/20 rounded-lg p-4">
                    <p className="text-sm text-purple-600 dark:text-purple-400 mb-1">Unique Users</p>
                    <p className="text-3xl font-bold text-purple-900 dark:text-purple-100">{analytics.unique_users}</p>
                  </div>
                </div>

                <button
                  onClick={() => { setSelectedCode(null); setAnalytics(null); }}
                  className="w-full bg-gray-200 dark:bg-gray-700 text-gray-700 dark:text-gray-200 px-6 py-3 rounded-lg font-semibold hover:bg-gray-300 dark:hover:bg-gray-600"
                >
                  Close
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default AdminPromoCodesPage;
