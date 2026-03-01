/**
 * PayoutsDashboard - Coach Stripe Connect Dashboard
 * CoachConnect v6.0.0
 */

import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { DollarSign, TrendingUp, Clock, ExternalLink, CreditCard, AlertCircle } from 'lucide-react';
import stripeConnectAPI from '../../services/stripeConnectAPI';
import { useAuth } from '../../contexts/AuthContext';

const PayoutsDashboard = () => {
  const { user } = useAuth();
  const navigate = useNavigate();
  
  const [account, setAccount] = useState(null);
  const [stats, setStats] = useState(null);
  const [payouts, setPayouts] = useState([]);
  const [loading, setLoading] = useState(true);
  const [onboarding, setOnboarding] = useState(false);

  useEffect(() => {
    if (!user || user.role !== 'coach') {
      navigate('/');
      return;
    }
    loadData();
  }, [user]);

  const loadData = async () => {
    setLoading(true);
    try {
      const accountData = await stripeConnectAPI.getAccount();
      setAccount(accountData.account);
      
      if (accountData.account && accountData.account.is_fully_onboarded) {
        const [statsData, payoutsData] = await Promise.all([
          stripeConnectAPI.getEarningsStats(),
          stripeConnectAPI.listPayouts(20)
        ]);
        setStats(statsData);
        setPayouts(payoutsData.payouts);
      }
    } catch (err) {
      console.error('Error loading data:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleStartOnboarding = async () => {
    setOnboarding(true);
    try {
      await stripeConnectAPI.startOnboarding();
      const { url } = await stripeConnectAPI.getOnboardingLink();
      window.location.href = url;
    } catch (err) {
      console.error('Error starting onboarding:', err);
      alert('Failed to start onboarding');
      setOnboarding(false);
    }
  };

  const handleOpenDashboard = async () => {
    try {
      const { url } = await stripeConnectAPI.getDashboardLink();
      window.open(url, '_blank');
    } catch (err) {
      console.error('Error opening dashboard:', err);
      alert('Failed to open Stripe dashboard');
    }
  };

  if (loading) {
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

  // Not connected yet
  if (!account) {
    return (
      <div className="container-custom py-12">
        <div className="max-w-2xl mx-auto text-center">
          <div className="w-20 h-20 bg-blue-100 dark:bg-blue-900/20 rounded-full flex items-center justify-center mx-auto mb-6">
            <CreditCard className="w-10 h-10 text-blue-600 dark:text-blue-400" />
          </div>
          <h1 className="text-3xl font-bold text-gray-900 dark:text-white mb-4">
            Set Up Payouts
          </h1>
          <p className="text-lg text-gray-600 dark:text-gray-400 mb-8">
            Connect your Stripe account to receive payments from coaching sessions
          </p>
          <button
            onClick={handleStartOnboarding}
            disabled={onboarding}
            className="btn-primary px-8 py-3 text-lg disabled:opacity-50"
          >
            {onboarding ? 'Setting up...' : 'Connect Stripe Account'}
          </button>
          
          <div className="mt-12 grid grid-cols-1 md:grid-cols-3 gap-6 text-left">
            <div className="p-6 bg-white dark:bg-gray-800 rounded-lg border dark:border-gray-700">
              <div className="text-blue-500 mb-3">1</div>
              <h3 className="font-semibold mb-2">Quick Setup</h3>
              <p className="text-sm text-gray-600 dark:text-gray-400">
                Connect in minutes with Stripe Express
              </p>
            </div>
            <div className="p-6 bg-white dark:bg-gray-800 rounded-lg border dark:border-gray-700">
              <div className="text-blue-500 mb-3">2</div>
              <h3 className="font-semibold mb-2">Automatic Payouts</h3>
              <p className="text-sm text-gray-600 dark:text-gray-400">
                Receive payouts directly to your bank
              </p>
            </div>
            <div className="p-6 bg-white dark:bg-gray-800 rounded-lg border dark:border-gray-700">
              <div className="text-blue-500 mb-3">3</div>
              <h3 className="font-semibold mb-2">Track Earnings</h3>
              <p className="text-sm text-gray-600 dark:text-gray-400">
                View detailed earnings analytics
              </p>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // Onboarding incomplete
  if (!account.is_fully_onboarded) {
    return (
      <div className="container-custom py-12">
        <div className="max-w-2xl mx-auto">
          <div className="bg-yellow-50 dark:bg-yellow-900/20 border border-yellow-200 dark:border-yellow-800 rounded-lg p-6">
            <div className="flex items-center gap-3 mb-4">
              <AlertCircle className="w-6 h-6 text-yellow-600 dark:text-yellow-400" />
              <h2 className="text-xl font-bold text-yellow-900 dark:text-yellow-100">
                Complete Your Onboarding
              </h2>
            </div>
            <p className="text-yellow-800 dark:text-yellow-300 mb-6">
              You're almost there! Complete your Stripe setup to start receiving payments.
            </p>
            <button
              onClick={async () => {
                const { url } = await stripeConnectAPI.getOnboardingLink();
                window.location.href = url;
              }}
              className="btn-primary"
            >
              Continue Onboarding
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="bg-gray-50 dark:bg-gray-900 min-h-screen">
      {/* Header */}
      <div className="bg-white dark:bg-gray-800 border-b dark:border-gray-700">
        <div className="container-custom py-6">
          <div className="flex items-center justify-between">
            <div>
              <h1 className="text-3xl font-bold text-gray-900 dark:text-white mb-2">
                Earnings & Payouts
              </h1>
              <p className="text-gray-600 dark:text-gray-400">
                Manage your coaching income
              </p>
            </div>
            <button
              onClick={handleOpenDashboard}
              className="flex items-center gap-2 px-4 py-2 border rounded-lg hover:bg-gray-50 dark:hover:bg-gray-700"
            >
              <ExternalLink className="w-4 h-4" />
              Stripe Dashboard
            </button>
          </div>
        </div>
      </div>

      <div className="container-custom py-8 space-y-6">
        {/* Stats Cards */}
        {stats && (
          <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
            <StatCard
              icon={<DollarSign className="w-6 h-6" />}
              label="Available Balance"
              value={`$${stats.available_balance.toFixed(2)}`}
              color="green"
            />
            <StatCard
              icon={<Clock className="w-6 h-6" />}
              label="Pending"
              value={`$${stats.pending_balance.toFixed(2)}`}
              color="yellow"
            />
            <StatCard
              icon={<TrendingUp className="w-6 h-6" />}
              label="Total Paid Out"
              value={`$${stats.total_paid_out.toFixed(2)}`}
              color="blue"
            />
            <StatCard
              icon={<CreditCard className="w-6 h-6" />}
              label="Total Payouts"
              value={stats.total_payouts_count}
              color="purple"
            />
          </div>
        )}

        {/* Recent Payouts */}
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
          <h2 className="text-xl font-bold text-gray-900 dark:text-white mb-6">
            Recent Payouts
          </h2>

          {payouts.length === 0 ? (
            <div className="text-center py-12">
              <DollarSign className="w-16 h-16 mx-auto mb-4 text-gray-300" />
              <p className="text-gray-600 dark:text-gray-400">No payouts yet</p>
            </div>
          ) : (
            <div className="space-y-3">
              {payouts.map(payout => (
                <PayoutCard key={payout.id} payout={payout} currency={account.currency} />
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

// Stat Card Component
const StatCard = ({ icon, label, value, color }) => {
  const colors = {
    green: 'bg-green-100 dark:bg-green-900/20 text-green-600 dark:text-green-400',
    yellow: 'bg-yellow-100 dark:bg-yellow-900/20 text-yellow-600 dark:text-yellow-400',
    blue: 'bg-blue-100 dark:bg-blue-900/20 text-blue-600 dark:text-blue-400',
    purple: 'bg-purple-100 dark:bg-purple-900/20 text-purple-600 dark:text-purple-400'
  };

  return (
    <div className="bg-white dark:bg-gray-800 rounded-lg p-6 border dark:border-gray-700">
      <div className="flex items-center gap-3 mb-3">
        <div className={`p-3 rounded-lg ${colors[color]}`}>
          {icon}
        </div>
        <div className="flex-1">
          <p className="text-sm text-gray-600 dark:text-gray-400">{label}</p>
          <p className="text-2xl font-bold text-gray-900 dark:text-white">{value}</p>
        </div>
      </div>
    </div>
  );
};

// Payout Card Component
const PayoutCard = ({ payout, currency }) => {
  const statusColors = {
    'paid': 'bg-green-100 dark:bg-green-900/20 text-green-800 dark:text-green-400',
    'pending': 'bg-yellow-100 dark:bg-yellow-900/20 text-yellow-800 dark:text-yellow-400',
    'failed': 'bg-red-100 dark:bg-red-900/20 text-red-800 dark:text-red-400'
  };

  return (
    <div className="flex items-center justify-between p-4 border rounded-lg hover:bg-gray-50 dark:hover:bg-gray-700/50">
      <div className="flex-1">
        <p className="font-semibold text-gray-900 dark:text-white">
          ${(payout.amount / 100).toFixed(2)} {currency.toUpperCase()}
        </p>
        <p className="text-sm text-gray-500 dark:text-gray-400">
          {payout.arrival_date 
            ? `Arrives ${new Date(payout.arrival_date * 1000).toLocaleDateString()}`
            : 'Processing'
          }
        </p>
      </div>
      <span className={`px-3 py-1 rounded-full text-xs font-medium ${statusColors[payout.status]}`}>
        {payout.status}
      </span>
    </div>
  );
};

export default PayoutsDashboard;
