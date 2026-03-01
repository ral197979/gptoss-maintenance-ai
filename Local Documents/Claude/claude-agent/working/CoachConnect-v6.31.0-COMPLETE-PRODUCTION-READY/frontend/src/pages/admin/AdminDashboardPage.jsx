/**
 * AdminDashboardPage - CoachConnect v5.8.0
 * Comprehensive admin overview with real-time metrics
 */

import React, { useState, useEffect } from 'react';
import { useTranslation } from 'react-i18next';
import { 
  IoPeopleOutline, 
  IoListOutline, 
  IoCashOutline, 
  IoStatsChartOutline,
  IoTicketOutline,
  IoMegaphoneOutline,
  IoMailOutline,
  IoStarOutline,
  IoTrendingUp,
  IoTrendingDown,
  IoWarningOutline,
  IoCheckmarkCircleOutline,
  IoTimeOutline,
  IoGlobeOutline
} from 'react-icons/io5';
import { Link } from 'react-router-dom';
import api from '../../services/api';
import { formatCurrency, formatNumber } from '../../i18n';

const AdminDashboardPage = () => {
  const { t } = useTranslation();
  const [loading, setLoading] = useState(true);
  const [stats, setStats] = useState({
    users: {
      total: 0,
      active: 0,
      coaches: 0,
      clients: 0,
      newToday: 0,
      growth: 0
    },
    listings: {
      total: 0,
      active: 0,
      pending: 0,
      growth: 0
    },
    transactions: {
      total: 0,
      volume: 0,
      pending: 0,
      growth: 0
    },
    referrals: {
      total: 0,
      active: 0,
      earned: 0,
      growth: 0
    },
    promoCodes: {
      total: 0,
      active: 0,
      used: 0,
      revenue: 0
    },
    campaigns: {
      total: 0,
      sent: 0,
      opened: 0,
      clicked: 0
    },
    reviews: {
      pending: 0,
      approved: 0,
      rejected: 0,
      avgRating: 0
    },
    languages: {
      en: 0,
      es: 0,
      other: 0
    }
  });

  const [recentActivity, setRecentActivity] = useState([]);
  const [alerts, setAlerts] = useState([]);

  useEffect(() => {
    loadDashboardData();
  }, []);

  const loadDashboardData = async () => {
    setLoading(true);
    try {
      // Load all dashboard metrics
      const [
        usersRes,
        listingsRes,
        transactionsRes,
        referralsRes,
        promoCodesRes,
        campaignsRes,
        reviewsRes,
        languagesRes,
        activityRes,
        alertsRes
      ] = await Promise.all([
        api.get('/admin/stats/users').catch(() => ({ data: {} })),
        api.get('/admin/stats/listings').catch(() => ({ data: {} })),
        api.get('/admin/stats/transactions').catch(() => ({ data: {} })),
        api.get('/admin/stats/referrals').catch(() => ({ data: {} })),
        api.get('/admin/stats/promo-codes').catch(() => ({ data: {} })),
        api.get('/admin/stats/campaigns').catch(() => ({ data: {} })),
        api.get('/admin/stats/reviews').catch(() => ({ data: {} })),
        api.get('/admin/stats/languages').catch(() => ({ data: {} })),
        api.get('/admin/activity/recent').catch(() => ({ data: { activity: [] } })),
        api.get('/admin/alerts').catch(() => ({ data: { alerts: [] } }))
      ]);

      setStats({
        users: usersRes.data || {},
        listings: listingsRes.data || {},
        transactions: transactionsRes.data || {},
        referrals: referralsRes.data || {},
        promoCodes: promoCodesRes.data || {},
        campaigns: campaignsRes.data || {},
        reviews: reviewsRes.data || {},
        languages: languagesRes.data || {}
      });

      setRecentActivity(activityRes.data.activity || []);
      setAlerts(alertsRes.data.alerts || []);
    } catch (error) {
      console.error('Error loading dashboard data:', error);
    } finally {
      setLoading(false);
    }
  };

  const StatCard = ({ title, value, subtitle, icon: Icon, trend, color = 'blue', link }) => (
    <div className={`bg-white dark:bg-gray-800 rounded-lg shadow p-6 border-l-4 border-${color}-500`}>
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-sm font-medium text-gray-600 dark:text-gray-400">{title}</h3>
        <Icon className={`w-8 h-8 text-${color}-500`} />
      </div>
      <div className="mb-2">
        <p className="text-3xl font-bold text-gray-900 dark:text-white">{value}</p>
      </div>
      <div className="flex items-center justify-between">
        <p className="text-sm text-gray-600 dark:text-gray-400">{subtitle}</p>
        {trend !== undefined && (
          <div className={`flex items-center gap-1 ${trend >= 0 ? 'text-green-600' : 'text-red-600'}`}>
            {trend >= 0 ? <IoTrendingUp className="w-4 h-4" /> : <IoTrendingDown className="w-4 h-4" />}
            <span className="text-sm font-medium">{Math.abs(trend)}%</span>
          </div>
        )}
      </div>
      {link && (
        <Link to={link} className={`mt-4 block text-sm text-${color}-600 hover:text-${color}-700 font-medium`}>
          View Details →
        </Link>
      )}
    </div>
  );

  if (loading) {
    return (
      <div className="min-h-screen bg-gray-50 dark:bg-gray-900 flex items-center justify-center">
        <div className="text-center">
          <div className="animate-spin w-12 h-12 border-4 border-indigo-600 border-t-transparent rounded-full mx-auto mb-4"></div>
          <p className="text-gray-600 dark:text-gray-400">{t('common.loading')}...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-50 dark:bg-gray-900 py-8">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Header */}
        <div className="mb-8">
          <h1 className="text-3xl font-bold text-gray-900 dark:text-white mb-2">
            {t('admin.dashboard')}
          </h1>
          <p className="text-gray-600 dark:text-gray-400">
            {t('pages:dashboard.overview')} - CoachConnect Platform
          </p>
        </div>

        {/* Alerts */}
        {alerts.length > 0 && (
          <div className="mb-6 space-y-3">
            {alerts.map((alert, index) => (
              <div
                key={index}
                className={`flex items-start gap-3 p-4 rounded-lg ${
                  alert.type === 'error' ? 'bg-red-50 dark:bg-red-900/20 border border-red-200 dark:border-red-800' :
                  alert.type === 'warning' ? 'bg-yellow-50 dark:bg-yellow-900/20 border border-yellow-200 dark:border-yellow-800' :
                  'bg-blue-50 dark:bg-blue-900/20 border border-blue-200 dark:border-blue-800'
                }`}
              >
                <IoWarningOutline className={`w-5 h-5 flex-shrink-0 ${
                  alert.type === 'error' ? 'text-red-600' :
                  alert.type === 'warning' ? 'text-yellow-600' :
                  'text-blue-600'
                }`} />
                <div className="flex-1">
                  <p className="font-medium text-gray-900 dark:text-white">{alert.title}</p>
                  <p className="text-sm text-gray-600 dark:text-gray-400">{alert.message}</p>
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Key Metrics Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
          <StatCard
            title="Total Users"
            value={formatNumber(stats.users.total || 0)}
            subtitle={`${stats.users.newToday || 0} new today`}
            icon={IoPeopleOutline}
            trend={stats.users.growth}
            color="blue"
            link="/admin/users"
          />
          
          <StatCard
            title="Active Listings"
            value={formatNumber(stats.listings.active || 0)}
            subtitle={`${stats.listings.pending || 0} pending approval`}
            icon={IoListOutline}
            trend={stats.listings.growth}
            color="green"
            link="/admin/listings"
          />
          
          <StatCard
            title="Revenue (30d)"
            value={formatCurrency((stats.transactions.volume || 0) / 100, 'USD')}
            subtitle={`${stats.transactions.total || 0} transactions`}
            icon={IoCashOutline}
            trend={stats.transactions.growth}
            color="purple"
            link="/admin/transactions"
          />
          
          <StatCard
            title="Avg Rating"
            value={`${(stats.reviews.avgRating || 0).toFixed(1)}`}
            subtitle={`${stats.reviews.pending || 0} pending reviews`}
            icon={IoStarOutline}
            color="yellow"
            link="/admin/reviews"
          />
        </div>

        {/* Marketing Metrics */}
        <div className="mb-8">
          <h2 className="text-xl font-bold text-gray-900 dark:text-white mb-4">Marketing Performance</h2>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
            <StatCard
              title="Active Referrals"
              value={formatNumber(stats.referrals.active || 0)}
              subtitle={`${formatCurrency((stats.referrals.earned || 0) / 100, 'USD')} earned`}
              icon={IoPeopleOutline}
              trend={stats.referrals.growth}
              color="indigo"
              link="/admin/referrals"
            />
            
            <StatCard
              title="Promo Codes"
              value={formatNumber(stats.promoCodes.active || 0)}
              subtitle={`${stats.promoCodes.used || 0} redemptions`}
              icon={IoTicketOutline}
              color="pink"
              link="/admin/promo-codes"
            />
            
            <StatCard
              title="Push Campaigns"
              value={formatNumber(stats.campaigns.sent || 0)}
              subtitle={`${((stats.campaigns.opened || 0) / (stats.campaigns.sent || 1) * 100).toFixed(1)}% open rate`}
              icon={IoMegaphoneOutline}
              color="red"
              link="/admin/push-campaigns"
            />
          </div>
        </div>

        {/* Language Distribution */}
        <div className="mb-8">
          <h2 className="text-xl font-bold text-gray-900 dark:text-white mb-4">Language Distribution</h2>
          <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
            <div className="space-y-4">
              <div>
                <div className="flex items-center justify-between mb-2">
                  <div className="flex items-center gap-2">
                    <span className="text-2xl">🇺🇸</span>
                    <span className="font-medium text-gray-900 dark:text-white">English</span>
                  </div>
                  <span className="text-sm text-gray-600 dark:text-gray-400">
                    {formatNumber(stats.languages.en || 0)} users ({((stats.languages.en || 0) / (stats.users.total || 1) * 100).toFixed(1)}%)
                  </span>
                </div>
                <div className="w-full bg-gray-200 dark:bg-gray-700 rounded-full h-2">
                  <div 
                    className="bg-blue-600 h-2 rounded-full transition-all"
                    style={{ width: `${((stats.languages.en || 0) / (stats.users.total || 1) * 100)}%` }}
                  />
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between mb-2">
                  <div className="flex items-center gap-2">
                    <span className="text-2xl">🇪🇸</span>
                    <span className="font-medium text-gray-900 dark:text-white">Español</span>
                  </div>
                  <span className="text-sm text-gray-600 dark:text-gray-400">
                    {formatNumber(stats.languages.es || 0)} users ({((stats.languages.es || 0) / (stats.users.total || 1) * 100).toFixed(1)}%)
                  </span>
                </div>
                <div className="w-full bg-gray-200 dark:bg-gray-700 rounded-full h-2">
                  <div 
                    className="bg-green-600 h-2 rounded-full transition-all"
                    style={{ width: `${((stats.languages.es || 0) / (stats.users.total || 1) * 100)}%` }}
                  />
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Recent Activity & Quick Actions */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Recent Activity */}
          <div className="bg-white dark:bg-gray-800 rounded-lg shadow">
            <div className="p-6 border-b border-gray-200 dark:border-gray-700">
              <h2 className="text-xl font-bold text-gray-900 dark:text-white">Recent Activity</h2>
            </div>
            <div className="divide-y divide-gray-200 dark:divide-gray-700">
              {recentActivity.length === 0 ? (
                <div className="p-6 text-center text-gray-600 dark:text-gray-400">
                  No recent activity
                </div>
              ) : (
                recentActivity.slice(0, 5).map((activity, index) => (
                  <div key={index} className="p-4 hover:bg-gray-50 dark:hover:bg-gray-700/50">
                    <div className="flex items-start gap-3">
                      <div className="w-2 h-2 rounded-full bg-indigo-600 mt-2"></div>
                      <div className="flex-1">
                        <p className="text-sm font-medium text-gray-900 dark:text-white">{activity.title}</p>
                        <p className="text-xs text-gray-600 dark:text-gray-400">{activity.description}</p>
                        <p className="text-xs text-gray-500 dark:text-gray-500 mt-1 flex items-center gap-1">
                          <IoTimeOutline className="w-3 h-3" />
                          {activity.time}
                        </p>
                      </div>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>

          {/* Quick Actions */}
          <div className="bg-white dark:bg-gray-800 rounded-lg shadow">
            <div className="p-6 border-b border-gray-200 dark:border-gray-700">
              <h2 className="text-xl font-bold text-gray-900 dark:text-white">Quick Actions</h2>
            </div>
            <div className="p-6 grid grid-cols-2 gap-4">
              <Link
                to="/admin/users"
                className="flex flex-col items-center gap-2 p-4 bg-blue-50 dark:bg-blue-900/20 rounded-lg hover:bg-blue-100 dark:hover:bg-blue-900/30 transition-colors"
              >
                <IoPeopleOutline className="w-8 h-8 text-blue-600" />
                <span className="text-sm font-medium text-gray-900 dark:text-white">Manage Users</span>
              </Link>

              <Link
                to="/admin/listings"
                className="flex flex-col items-center gap-2 p-4 bg-green-50 dark:bg-green-900/20 rounded-lg hover:bg-green-100 dark:hover:bg-green-900/30 transition-colors"
              >
                <IoListOutline className="w-8 h-8 text-green-600" />
                <span className="text-sm font-medium text-gray-900 dark:text-white">Review Listings</span>
              </Link>

              <Link
                to="/admin/promo-codes"
                className="flex flex-col items-center gap-2 p-4 bg-purple-50 dark:bg-purple-900/20 rounded-lg hover:bg-purple-100 dark:hover:bg-purple-900/30 transition-colors"
              >
                <IoTicketOutline className="w-8 h-8 text-purple-600" />
                <span className="text-sm font-medium text-gray-900 dark:text-white">Create Promo</span>
              </Link>

              <Link
                to="/admin/push-campaigns"
                className="flex flex-col items-center gap-2 p-4 bg-red-50 dark:bg-red-900/20 rounded-lg hover:bg-red-100 dark:hover:bg-red-900/30 transition-colors"
              >
                <IoMegaphoneOutline className="w-8 h-8 text-red-600" />
                <span className="text-sm font-medium text-gray-900 dark:text-white">New Campaign</span>
              </Link>

              <Link
                to="/admin/reviews"
                className="flex flex-col items-center gap-2 p-4 bg-yellow-50 dark:bg-yellow-900/20 rounded-lg hover:bg-yellow-100 dark:hover:bg-yellow-900/30 transition-colors"
              >
                <IoStarOutline className="w-8 h-8 text-yellow-600" />
                <span className="text-sm font-medium text-gray-900 dark:text-white">Moderate Reviews</span>
              </Link>

              <Link
                to="/admin/analytics"
                className="flex flex-col items-center gap-2 p-4 bg-indigo-50 dark:bg-indigo-900/20 rounded-lg hover:bg-indigo-100 dark:hover:bg-indigo-900/30 transition-colors"
              >
                <IoStatsChartOutline className="w-8 h-8 text-indigo-600" />
                <span className="text-sm font-medium text-gray-900 dark:text-white">View Analytics</span>
              </Link>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default AdminDashboardPage;
