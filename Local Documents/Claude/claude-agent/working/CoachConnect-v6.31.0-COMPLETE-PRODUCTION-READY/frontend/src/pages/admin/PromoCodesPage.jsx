/**
 * PromoCodesPage - Admin Promo Code Management
 * CoachConnect v6.0.0
 */

import React, { useEffect, useState } from 'react';
import { Ticket, Plus, Edit2, Trash2, TrendingUp, DollarSign, Users, Tag } from 'lucide-react';
import promoAPI from '../../services/promoAPI';
import { useAuth } from '../../contexts/AuthContext';
import { useNavigate } from 'react-router-dom';

const PromoCodesPage = () => {
  const { user } = useAuth();
  const navigate = useNavigate();
  
  const [codes, setCodes] = useState([]);
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [showCreateModal, setShowCreateModal] = useState(false);
  const [page, setPage] = useState(1);
  const [totalPages, setTotalPages] = useState(1);
  const [activeOnly, setActiveOnly] = useState(false);

  useEffect(() => {
    if (!user || user.role !== 'admin') {
      navigate('/');
      return;
    }
    loadPromoCodes();
    loadStats();
  }, [page, activeOnly]);

  const loadPromoCodes = async () => {
    setLoading(true);
    try {
      const data = await promoAPI.listPromoCodes(page, 20, activeOnly);
      setCodes(data.codes);
      setTotalPages(data.pages);
    } catch (err) {
      console.error('Error loading promo codes:', err);
    } finally {
      setLoading(false);
    }
  };

  const loadStats = async () => {
    try {
      const data = await promoAPI.getPromoStats();
      setStats(data);
    } catch (err) {
      console.error('Error loading stats:', err);
    }
  };

  const handleDeleteCode = async (codeId) => {
    if (!confirm('Delete this promo code?')) return;
    
    try {
      await promoAPI.deletePromoCode(codeId);
      loadPromoCodes();
      loadStats();
    } catch (err) {
      console.error('Error deleting code:', err);
      alert('Failed to delete promo code');
    }
  };

  if (loading && page === 1) {
    return (
      <div className="container-custom py-8">
        <div className="animate-pulse space-y-4">
          {[1, 2, 3].map(i => (
            <div key={i} className="h-32 bg-gray-200 rounded-lg"></div>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="bg-gray-50 dark:bg-gray-900 min-h-screen">
      {/* Header */}
      <div className="bg-white dark:bg-gray-800 border-b dark:border-gray-700">
        <div className="container-custom py-6">
          <div className="flex items-center justify-between mb-6">
            <div className="flex items-center gap-3">
              <Ticket className="w-8 h-8 text-blue-500" />
              <h1 className="text-3xl font-bold text-gray-900 dark:text-white">Promo Codes</h1>
            </div>
            <button
              onClick={() => setShowCreateModal(true)}
              className="btn-primary flex items-center gap-2"
            >
              <Plus className="w-5 h-5" />
              Create Promo Code
            </button>
          </div>

          {/* Stats */}
          {stats && (
            <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
              <StatCard
                icon={<Tag className="w-6 h-6" />}
                label="Total Codes"
                value={stats.total_codes}
                color="blue"
              />
              <StatCard
                icon={<Users className="w-6 h-6" />}
                label="Active Codes"
                value={stats.active_codes}
                color="green"
              />
              <StatCard
                icon={<TrendingUp className="w-6 h-6" />}
                label="Total Redemptions"
                value={stats.total_redemptions}
                color="purple"
              />
              <StatCard
                icon={<DollarSign className="w-6 h-6" />}
                label="Discount Given"
                value={`$${stats.total_discount_given.toFixed(2)}`}
                color="orange"
              />
            </div>
          )}
        </div>
      </div>

      {/* Filters */}
      <div className="bg-white dark:bg-gray-800 border-b dark:border-gray-700">
        <div className="container-custom py-4">
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={activeOnly}
              onChange={(e) => setActiveOnly(e.target.checked)}
              className="w-4 h-4 text-blue-600 rounded focus:ring-blue-500"
            />
            <span className="text-sm text-gray-700 dark:text-gray-300">Show active codes only</span>
          </label>
        </div>
      </div>

      {/* Codes List */}
      <div className="container-custom py-6">
        {codes.length === 0 ? (
          <div className="text-center py-16 bg-white dark:bg-gray-800 rounded-lg">
            <Ticket className="w-16 h-16 mx-auto mb-4 text-gray-300" />
            <h2 className="text-xl font-semibold text-gray-900 dark:text-white mb-2">
              No promo codes yet
            </h2>
            <p className="text-gray-600 dark:text-gray-400 mb-6">
              Create your first promo code to start offering discounts
            </p>
            <button
              onClick={() => setShowCreateModal(true)}
              className="btn-primary"
            >
              Create Promo Code
            </button>
          </div>
        ) : (
          <div className="space-y-4">
            {codes.map(code => (
              <PromoCodeCard
                key={code.id}
                code={code}
                onDelete={handleDeleteCode}
              />
            ))}

            {/* Pagination */}
            {totalPages > 1 && (
              <div className="flex justify-center gap-2 pt-6">
                <button
                  onClick={() => setPage(p => Math.max(1, p - 1))}
                  disabled={page === 1}
                  className="px-4 py-2 border rounded-lg disabled:opacity-50 hover:bg-gray-50 dark:hover:bg-gray-700"
                >
                  Previous
                </button>
                <span className="px-4 py-2 text-gray-700 dark:text-gray-300">
                  Page {page} of {totalPages}
                </span>
                <button
                  onClick={() => setPage(p => Math.min(totalPages, p + 1))}
                  disabled={page === totalPages}
                  className="px-4 py-2 border rounded-lg disabled:opacity-50 hover:bg-gray-50 dark:hover:bg-gray-700"
                >
                  Next
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Create Modal */}
      {showCreateModal && (
        <CreatePromoCodeModal
          onClose={() => setShowCreateModal(false)}
          onSuccess={() => {
            setShowCreateModal(false);
            loadPromoCodes();
            loadStats();
          }}
        />
      )}
    </div>
  );
};

// Stat Card Component
const StatCard = ({ icon, label, value, color }) => {
  const colors = {
    blue: 'bg-blue-100 dark:bg-blue-900/20 text-blue-600 dark:text-blue-400',
    green: 'bg-green-100 dark:bg-green-900/20 text-green-600 dark:text-green-400',
    purple: 'bg-purple-100 dark:bg-purple-900/20 text-purple-600 dark:text-purple-400',
    orange: 'bg-orange-100 dark:bg-orange-900/20 text-orange-600 dark:text-orange-400'
  };

  return (
    <div className="bg-white dark:bg-gray-800 rounded-lg p-4 border dark:border-gray-700">
      <div className="flex items-center gap-3">
        <div className={`p-3 rounded-lg ${colors[color]}`}>
          {icon}
        </div>
        <div>
          <p className="text-sm text-gray-600 dark:text-gray-400">{label}</p>
          <p className="text-2xl font-bold text-gray-900 dark:text-white">{value}</p>
        </div>
      </div>
    </div>
  );
};

// Promo Code Card Component
const PromoCodeCard = ({ code, onDelete }) => {
  const isExpired = code.valid_until && new Date(code.valid_until) < new Date();
  const isFullyUsed = code.max_uses && code.current_uses >= code.max_uses;
  
  return (
    <div className="bg-white dark:bg-gray-800 rounded-lg border dark:border-gray-700 p-6">
      <div className="flex items-start justify-between">
        <div className="flex-1">
          <div className="flex items-center gap-3 mb-2">
            <h3 className="text-2xl font-bold text-gray-900 dark:text-white font-mono">
              {code.code}
            </h3>
            {!code.is_active && (
              <span className="px-2 py-1 bg-gray-100 dark:bg-gray-700 text-gray-600 dark:text-gray-400 text-xs rounded">
                Inactive
              </span>
            )}
            {isExpired && (
              <span className="px-2 py-1 bg-red-100 dark:bg-red-900/20 text-red-600 dark:text-red-400 text-xs rounded">
                Expired
              </span>
            )}
            {isFullyUsed && (
              <span className="px-2 py-1 bg-orange-100 dark:bg-orange-900/20 text-orange-600 dark:text-orange-400 text-xs rounded">
                Fully Used
              </span>
            )}
          </div>

          {code.description && (
            <p className="text-gray-600 dark:text-gray-400 mb-3">{code.description}</p>
          )}

          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-3">
            <div>
              <p className="text-xs text-gray-500 dark:text-gray-400">Discount</p>
              <p className="font-semibold text-gray-900 dark:text-white">
                {code.discount_type === 'percentage' 
                  ? `${code.discount_value}%` 
                  : `$${code.discount_value}`
                }
              </p>
            </div>
            <div>
              <p className="text-xs text-gray-500 dark:text-gray-400">Uses</p>
              <p className="font-semibold text-gray-900 dark:text-white">
                {code.current_uses} / {code.max_uses || '∞'}
              </p>
            </div>
            <div>
              <p className="text-xs text-gray-500 dark:text-gray-400">Redemptions</p>
              <p className="font-semibold text-gray-900 dark:text-white">
                {code.redemption_count || 0}
              </p>
            </div>
            <div>
              <p className="text-xs text-gray-500 dark:text-gray-400">Valid Until</p>
              <p className="font-semibold text-gray-900 dark:text-white">
                {code.valid_until 
                  ? new Date(code.valid_until).toLocaleDateString()
                  : 'No expiration'
                }
              </p>
            </div>
          </div>

          {code.min_purchase_amount > 0 && (
            <p className="text-xs text-gray-500 dark:text-gray-400">
              Min. purchase: ${code.min_purchase_amount}
            </p>
          )}
        </div>

        <div className="flex gap-2">
          <button
            onClick={() => onDelete(code.id)}
            className="p-2 hover:bg-red-50 dark:hover:bg-red-900/20 rounded-lg transition-colors"
            title="Delete promo code"
          >
            <Trash2 className="w-5 h-5 text-red-500" />
          </button>
        </div>
      </div>
    </div>
  );
};

// Create Promo Code Modal
const CreatePromoCodeModal = ({ onClose, onSuccess }) => {
  const [formData, setFormData] = useState({
    code: '',
    description: '',
    discount_type: 'percentage',
    discount_value: '',
    max_discount_amount: '',
    min_purchase_amount: '',
    max_uses: '',
    max_uses_per_user: '1',
    valid_until: '',
    is_active: true
  });
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setSubmitting(true);

    try {
      const data = { ...formData };
      // Convert empty strings to null
      Object.keys(data).forEach(key => {
        if (data[key] === '') data[key] = null;
      });
      
      await promoAPI.createPromoCode(data);
      onSuccess();
    } catch (err) {
      console.error('Error creating promo code:', err);
      alert('Failed to create promo code: ' + (err.response?.data?.error || err.message));
    } finally {
      setSubmitting(false);
    }
  };

  const generateRandomCode = () => {
    setFormData({ ...formData, code: promoAPI.generateCode() });
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black bg-opacity-50">
      <div className="bg-white dark:bg-gray-800 rounded-lg shadow-xl max-w-2xl w-full max-h-[90vh] overflow-y-auto">
        <div className="p-6">
          <h2 className="text-2xl font-bold text-gray-900 dark:text-white mb-6">
            Create Promo Code
          </h2>

          <form onSubmit={handleSubmit} className="space-y-4">
            {/* Code */}
            <div>
              <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                Code *
              </label>
              <div className="flex gap-2">
                <input
                  type="text"
                  value={formData.code}
                  onChange={(e) => setFormData({ ...formData, code: e.target.value.toUpperCase() })}
                  className="flex-1 px-4 py-2 border rounded-lg dark:bg-gray-700 dark:border-gray-600 dark:text-white font-mono"
                  required
                  placeholder="SUMMER2026"
                />
                <button
                  type="button"
                  onClick={generateRandomCode}
                  className="px-4 py-2 border rounded-lg hover:bg-gray-50 dark:hover:bg-gray-700"
                >
                  Generate
                </button>
              </div>
            </div>

            {/* Description */}
            <div>
              <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                Description
              </label>
              <input
                type="text"
                value={formData.description}
                onChange={(e) => setFormData({ ...formData, description: e.target.value })}
                className="w-full px-4 py-2 border rounded-lg dark:bg-gray-700 dark:border-gray-600 dark:text-white"
                placeholder="Summer sale discount"
              />
            </div>

            {/* Discount Type and Value */}
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                  Discount Type *
                </label>
                <select
                  value={formData.discount_type}
                  onChange={(e) => setFormData({ ...formData, discount_type: e.target.value })}
                  className="w-full px-4 py-2 border rounded-lg dark:bg-gray-700 dark:border-gray-600 dark:text-white"
                >
                  <option value="percentage">Percentage (%)</option>
                  <option value="fixed_amount">Fixed Amount ($)</option>
                </select>
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                  Discount Value *
                </label>
                <input
                  type="number"
                  step="0.01"
                  value={formData.discount_value}
                  onChange={(e) => setFormData({ ...formData, discount_value: e.target.value })}
                  className="w-full px-4 py-2 border rounded-lg dark:bg-gray-700 dark:border-gray-600 dark:text-white"
                  required
                  placeholder={formData.discount_type === 'percentage' ? '10' : '5.00'}
                />
              </div>
            </div>

            {/* Limits */}
            <div className="grid grid-cols-2 gap-4">
              <div>
                <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                  Max Uses (Total)
                </label>
                <input
                  type="number"
                  value={formData.max_uses}
                  onChange={(e) => setFormData({ ...formData, max_uses: e.target.value })}
                  className="w-full px-4 py-2 border rounded-lg dark:bg-gray-700 dark:border-gray-600 dark:text-white"
                  placeholder="Unlimited"
                />
              </div>
              <div>
                <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                  Max Uses Per User
                </label>
                <input
                  type="number"
                  value={formData.max_uses_per_user}
                  onChange={(e) => setFormData({ ...formData, max_uses_per_user: e.target.value })}
                  className="w-full px-4 py-2 border rounded-lg dark:bg-gray-700 dark:border-gray-600 dark:text-white"
                />
              </div>
            </div>

            {/* Valid Until */}
            <div>
              <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
                Valid Until
              </label>
              <input
                type="datetime-local"
                value={formData.valid_until}
                onChange={(e) => setFormData({ ...formData, valid_until: e.target.value })}
                className="w-full px-4 py-2 border rounded-lg dark:bg-gray-700 dark:border-gray-600 dark:text-white"
              />
            </div>

            {/* Active */}
            <div className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={formData.is_active}
                onChange={(e) => setFormData({ ...formData, is_active: e.target.checked })}
                className="w-4 h-4 text-blue-600 rounded focus:ring-blue-500"
              />
              <label className="text-sm text-gray-700 dark:text-gray-300">
                Active (code can be used immediately)
              </label>
            </div>

            {/* Actions */}
            <div className="flex gap-3 pt-4">
              <button
                type="button"
                onClick={onClose}
                className="flex-1 px-4 py-2 border rounded-lg hover:bg-gray-50 dark:hover:bg-gray-700"
                disabled={submitting}
              >
                Cancel
              </button>
              <button
                type="submit"
                className="flex-1 px-4 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600 disabled:opacity-50"
                disabled={submitting}
              >
                {submitting ? 'Creating...' : 'Create Promo Code'}
              </button>
            </div>
          </form>
        </div>
      </div>
    </div>
  );
};

export default PromoCodesPage;
