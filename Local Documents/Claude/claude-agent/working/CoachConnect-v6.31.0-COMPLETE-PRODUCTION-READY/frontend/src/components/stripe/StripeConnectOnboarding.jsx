/**
 * StripeConnectOnboarding Component - CoachConnect v5.6.0
 * Onboarding UI, status check, dashboard link
 */

import React, { useState, useEffect } from 'react';
import { IoCashOutline, IoCheckmarkCircle, IoWarning, IoOpenOutline, IoRefreshOutline } from 'react-icons/io5';
import { stripeConnect } from '../../utils/stripeConnect';
import { useAuth } from '../../contexts/AuthContext';

const StripeConnectOnboarding = () => {
  const { user } = useAuth();
  const [isLoading, setIsLoading] = useState(true);
  const [account, setAccount] = useState(null);
  const [balance, setBalance] = useState(null);
  const [payouts, setPayouts] = useState([]);
  const [error, setError] = useState(null);

  useEffect(() => {
    loadStripeAccount();
  }, []);

  const loadStripeAccount = async () => {
    setIsLoading(true);
    setError(null);

    try {
      await stripeConnect.init();

      if (user.stripe_account_id) {
        // Load existing account
        const accountData = await stripeConnect.getAccountStatus(user.stripe_account_id);
        setAccount(accountData);

        if (stripeConnect.isAccountComplete(accountData)) {
          // Load balance and payouts for complete accounts
          const balanceData = await stripeConnect.getBalance(user.stripe_account_id);
          setBalance(balanceData);

          const payoutHistory = await stripeConnect.getPayoutHistory(user.stripe_account_id, 10);
          setPayouts(payoutHistory);
        }
      }
    } catch (err) {
      setError('Failed to load payout information');
    } finally {
      setIsLoading(false);
    }
  };

  const handleStartOnboarding = async () => {
    setIsLoading(true);
    setError(null);

    try {
      let accountId = user.stripe_account_id;

      // Create account if doesn't exist
      if (!accountId) {
        const newAccount = await stripeConnect.createConnectAccount({
          email: user.email,
          country: user.country || 'US'
        });
        accountId = newAccount.id;
      }

      // Get onboarding link
      const onboardingUrl = await stripeConnect.getOnboardingLink(accountId);
      
      // Redirect to Stripe onboarding
      window.location.href = onboardingUrl;
    } catch (err) {
      setError('Failed to start onboarding. Please try again.');
      setIsLoading(false);
    }
  };

  const handleOpenDashboard = async () => {
    try {
      const dashboardUrl = await stripeConnect.getDashboardLink(user.stripe_account_id);
      window.open(dashboardUrl, '_blank');
    } catch (err) {
      alert('Failed to open Stripe Dashboard');
    }
  };

  const handleRefresh = () => {
    loadStripeAccount();
  };

  if (isLoading) {
    return (
      <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
        <div className="flex items-center justify-center">
          <IoRefreshOutline className="w-6 h-6 animate-spin text-gray-400" />
          <span className="ml-2 text-gray-600 dark:text-gray-400">Loading payout info...</span>
        </div>
      </div>
    );
  }

  // No Stripe account yet
  if (!account) {
    return (
      <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
        <div className="flex items-start gap-4">
          <div className="flex-shrink-0">
            <IoCashOutline className="w-8 h-8 text-indigo-600" />
          </div>
          <div className="flex-1">
            <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-2">
              Enable Direct Payouts
            </h3>
            <p className="text-gray-600 dark:text-gray-400 mb-4">
              Connect your bank account to receive payments directly from clients. 
              Powered by Stripe Connect.
            </p>
            {error && (
              <div className="mb-4 p-3 bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800 rounded-lg">
                <p className="text-sm text-red-800 dark:text-red-200">{error}</p>
              </div>
            )}
            <button
              onClick={handleStartOnboarding}
              className="bg-indigo-600 hover:bg-indigo-700 text-white px-6 py-2 rounded-lg transition-colors"
            >
              Set Up Payouts
            </button>
          </div>
        </div>
      </div>
    );
  }

  // Account exists but incomplete
  if (!stripeConnect.isAccountComplete(account)) {
    const requirements = stripeConnect.getRequirements(account);
    const hasRequirements = requirements.currently_due.length > 0 || requirements.past_due.length > 0;

    return (
      <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
        <div className="flex items-start gap-4">
          <div className="flex-shrink-0">
            <IoWarning className="w-8 h-8 text-yellow-600" />
          </div>
          <div className="flex-1">
            <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-2">
              Complete Your Setup
            </h3>
            <p className="text-gray-600 dark:text-gray-400 mb-4">
              Your payout account needs additional information before it can receive payments.
            </p>

            {hasRequirements && (
              <div className="mb-4 p-4 bg-yellow-50 dark:bg-yellow-900/20 border border-yellow-200 dark:border-yellow-800 rounded-lg">
                <p className="text-sm font-medium text-yellow-800 dark:text-yellow-200 mb-2">
                  Information needed:
                </p>
                <ul className="text-sm text-yellow-700 dark:text-yellow-300 list-disc list-inside space-y-1">
                  {requirements.past_due.length > 0 && (
                    <li>Past due requirements (urgent)</li>
                  )}
                  {requirements.currently_due.length > 0 && (
                    <li>{requirements.currently_due.length} items required now</li>
                  )}
                  {requirements.eventually_due.length > 0 && (
                    <li>{requirements.eventually_due.length} items needed later</li>
                  )}
                </ul>
              </div>
            )}

            <button
              onClick={handleStartOnboarding}
              className="bg-indigo-600 hover:bg-indigo-700 text-white px-6 py-2 rounded-lg transition-colors"
            >
              Continue Setup
            </button>
          </div>
        </div>
      </div>
    );
  }

  // Account is complete and active
  return (
    <div className="bg-white dark:bg-gray-800 rounded-lg shadow">
      {/* Header */}
      <div className="p-6 border-b border-gray-200 dark:border-gray-700">
        <div className="flex items-start justify-between">
          <div className="flex items-start gap-4">
            <div className="flex-shrink-0">
              <IoCheckmarkCircle className="w-8 h-8 text-green-600" />
            </div>
            <div>
              <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-1">
                Payouts Enabled
              </h3>
              <p className="text-sm text-gray-600 dark:text-gray-400">
                Your account is ready to receive payments
              </p>
            </div>
          </div>
          <div className="flex gap-2">
            <button
              onClick={handleRefresh}
              className="p-2 text-gray-400 hover:text-gray-600 dark:hover:text-gray-200"
              title="Refresh"
            >
              <IoRefreshOutline className="w-5 h-5" />
            </button>
            <button
              onClick={handleOpenDashboard}
              className="flex items-center gap-2 text-sm text-indigo-600 hover:text-indigo-700 dark:text-indigo-400"
            >
              <IoOpenOutline className="w-4 h-4" />
              Stripe Dashboard
            </button>
          </div>
        </div>
      </div>

      {/* Balance */}
      {balance && (
        <div className="p-6 border-b border-gray-200 dark:border-gray-700">
          <h4 className="text-sm font-medium text-gray-900 dark:text-white mb-4">
            Available Balance
          </h4>
          <div className="grid grid-cols-2 gap-4">
            <div>
              <p className="text-sm text-gray-600 dark:text-gray-400">Available</p>
              <p className="text-2xl font-bold text-gray-900 dark:text-white">
                {balance.available && balance.available[0] 
                  ? stripeConnect.formatAmount(balance.available[0].amount, balance.available[0].currency)
                  : '$0.00'}
              </p>
            </div>
            <div>
              <p className="text-sm text-gray-600 dark:text-gray-400">Pending</p>
              <p className="text-2xl font-bold text-gray-900 dark:text-white">
                {balance.pending && balance.pending[0]
                  ? stripeConnect.formatAmount(balance.pending[0].amount, balance.pending[0].currency)
                  : '$0.00'}
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Recent Payouts */}
      {payouts.length > 0 && (
        <div className="p-6">
          <h4 className="text-sm font-medium text-gray-900 dark:text-white mb-4">
            Recent Payouts
          </h4>
          <div className="space-y-3">
            {payouts.slice(0, 5).map((payout) => (
              <div
                key={payout.id}
                className="flex items-center justify-between py-2 border-b border-gray-100 dark:border-gray-700 last:border-0"
              >
                <div>
                  <p className="text-sm font-medium text-gray-900 dark:text-white">
                    {stripeConnect.formatAmount(payout.amount, payout.currency)}
                  </p>
                  <p className="text-xs text-gray-500 dark:text-gray-400">
                    {new Date(payout.created * 1000).toLocaleDateString()}
                  </p>
                </div>
                <span
                  className={`text-xs px-2 py-1 rounded-full ${
                    payout.status === 'paid'
                      ? 'bg-green-100 text-green-800 dark:bg-green-900/20 dark:text-green-300'
                      : payout.status === 'pending'
                      ? 'bg-yellow-100 text-yellow-800 dark:bg-yellow-900/20 dark:text-yellow-300'
                      : 'bg-gray-100 text-gray-800 dark:bg-gray-700 dark:text-gray-300'
                  }`}
                >
                  {payout.status}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Info */}
      <div className="p-6 bg-blue-50 dark:bg-blue-900/20 rounded-b-lg">
        <p className="text-sm text-blue-800 dark:text-blue-200">
          <strong>Note:</strong> Payouts are typically processed within 2-7 business days
          depending on your bank. View detailed transaction history in your Stripe Dashboard.
        </p>
      </div>
    </div>
  );
};

export default StripeConnectOnboarding;
