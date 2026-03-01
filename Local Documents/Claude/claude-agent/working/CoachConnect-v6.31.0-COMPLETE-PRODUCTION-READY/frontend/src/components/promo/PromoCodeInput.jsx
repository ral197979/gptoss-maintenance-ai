/**
 * PromoCodeInput Component
 * CoachConnect v6.0.0
 * 
 * Input component for applying promo codes during checkout
 */

import React, { useState } from 'react';
import { Tag, Check, X, Loader } from 'lucide-react';
import promoAPI from '../../services/promoAPI';

const PromoCodeInput = ({ amount, onApply, onRemove, appliedCode = null }) => {
  const [code, setCode] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [discount, setDiscount] = useState(null);

  const handleValidate = async () => {
    if (!code.trim()) {
      setError('Please enter a promo code');
      return;
    }

    setLoading(true);
    setError('');

    try {
      const result = await promoAPI.validatePromoCode(code, amount);
      
      if (result.valid) {
        setDiscount(result);
        onApply && onApply({
          code: code,
          discountAmount: result.discount_amount,
          finalAmount: result.final_amount,
          promoData: result.promo_code
        });
      } else {
        setError(result.message);
        setDiscount(null);
      }
    } catch (err) {
      setError('Failed to validate promo code');
      setDiscount(null);
    } finally {
      setLoading(false);
    }
  };

  const handleRemove = () => {
    setCode('');
    setError('');
    setDiscount(null);
    onRemove && onRemove();
  };

  if (appliedCode) {
    return (
      <div className="bg-green-50 dark:bg-green-900/20 border border-green-200 dark:border-green-800 rounded-lg p-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 bg-green-100 dark:bg-green-900/40 rounded-full flex items-center justify-center">
              <Check className="w-5 h-5 text-green-600 dark:text-green-400" />
            </div>
            <div>
              <p className="font-semibold text-green-900 dark:text-green-100">
                Promo Code Applied!
              </p>
              <p className="text-sm text-green-700 dark:text-green-300">
                Code: <span className="font-mono font-bold">{appliedCode.code}</span>
              </p>
            </div>
          </div>
          <div className="text-right">
            <p className="text-sm text-green-700 dark:text-green-300">Discount</p>
            <p className="text-xl font-bold text-green-600 dark:text-green-400">
              -${appliedCode.discountAmount.toFixed(2)}
            </p>
            <button
              onClick={handleRemove}
              className="text-xs text-green-600 dark:text-green-400 hover:underline mt-1"
            >
              Remove
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-3">
      {/* Input */}
      <div>
        <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
          Have a promo code?
        </label>
        <div className="flex gap-2">
          <div className="flex-1 relative">
            <Tag className="absolute left-3 top-1/2 transform -translate-y-1/2 w-5 h-5 text-gray-400" />
            <input
              type="text"
              value={code}
              onChange={(e) => {
                setCode(e.target.value.toUpperCase());
                setError('');
              }}
              onKeyPress={(e) => e.key === 'Enter' && handleValidate()}
              placeholder="Enter code"
              className="w-full pl-10 pr-4 py-2 border border-gray-300 dark:border-gray-600 rounded-lg bg-white dark:bg-gray-700 text-gray-900 dark:text-white focus:ring-2 focus:ring-blue-500 focus:border-transparent font-mono uppercase"
              disabled={loading}
            />
          </div>
          <button
            onClick={handleValidate}
            disabled={loading || !code.trim()}
            className="px-6 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600 disabled:opacity-50 disabled:cursor-not-allowed font-medium flex items-center gap-2"
          >
            {loading ? (
              <>
                <Loader className="w-4 h-4 animate-spin" />
                Checking...
              </>
            ) : (
              'Apply'
            )}
          </button>
        </div>
      </div>

      {/* Error */}
      {error && (
        <div className="flex items-center gap-2 text-red-600 dark:text-red-400 text-sm">
          <X className="w-4 h-4" />
          <span>{error}</span>
        </div>
      )}

      {/* Success Preview (before applying) */}
      {discount && !error && (
        <div className="bg-blue-50 dark:bg-blue-900/20 border border-blue-200 dark:border-blue-800 rounded-lg p-3">
          <p className="text-sm text-blue-900 dark:text-blue-100 mb-2">
            <span className="font-semibold">Great!</span> This code will save you:
          </p>
          <div className="flex items-center justify-between">
            <span className="text-blue-700 dark:text-blue-300">Discount:</span>
            <span className="text-xl font-bold text-blue-600 dark:text-blue-400">
              -${discount.discount_amount.toFixed(2)}
            </span>
          </div>
          <div className="flex items-center justify-between mt-1">
            <span className="text-blue-700 dark:text-blue-300">New Total:</span>
            <span className="text-lg font-semibold text-blue-600 dark:text-blue-400">
              ${discount.final_amount.toFixed(2)}
            </span>
          </div>
        </div>
      )}
    </div>
  );
};

export default PromoCodeInput;
