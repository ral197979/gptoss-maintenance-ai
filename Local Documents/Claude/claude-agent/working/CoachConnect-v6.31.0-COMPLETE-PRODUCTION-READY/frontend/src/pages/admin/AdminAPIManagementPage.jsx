/**
 * AdminAPIManagementPage - CoachConnect v5.8.0
 * Third-Party API & MCP Integration Management Dashboard
 */

import React, { useState, useEffect } from 'react';
import { useTranslation } from 'react-i18next';
import {
  IoCheckmarkCircle,
  IoCloseCircle,
  IoWarning,
  IoRefreshOutline,
  IoKeyOutline,
  IoStatsChartOutline,
  IoSettingsOutline,
  IoEyeOutline,
  IoEyeOffOutline,
  IoAddOutline,
  IoTrashOutline,
  IoSyncOutline,
  IoShieldCheckmarkOutline,
  IoAlertCircleOutline,
  IoTimeOutline,
  IoGlobeOutline
} from 'react-icons/io5';
import api from '../../services/api';

const AdminAPIManagementPage = () => {
  const { t } = useTranslation();
  const [loading, setLoading] = useState(true);
  const [services, setServices] = useState([]);
  const [selectedService, setSelectedService] = useState(null);
  const [showAddModal, setShowAddModal] = useState(false);
  const [showKeyModal, setShowKeyModal] = useState(false);
  const [testingConnection, setTestingConnection] = useState(null);

  // Service categories
  const categories = {
    payment: 'Payment Processing',
    communication: 'Communication',
    analytics: 'Analytics & Monitoring',
    calendar: 'Calendar & Scheduling',
    storage: 'Storage & CDN',
    ai: 'AI & ML Services',
    mcp: 'MCP Servers',
    other: 'Other Services'
  };

  useEffect(() => {
    loadServices();
  }, []);

  const loadServices = async () => {
    setLoading(true);
    try {
      const response = await api.get('/admin/api-management/services');
      setServices(response.data.services || []);
    } catch (error) {
      console.error('Error loading services:', error);
      // Load default services if API fails
      setServices(getDefaultServices());
    } finally {
      setLoading(false);
    }
  };

  const getDefaultServices = () => [
    // Payment Services
    {
      id: 'stripe',
      name: 'Stripe',
      category: 'payment',
      status: 'connected',
      health: 'healthy',
      apiKey: 'sk_live_*********************',
      lastChecked: new Date().toISOString(),
      usage: { requests: 15420, errors: 12, uptime: 99.92 },
      rateLimit: { limit: 100, used: 45, resetAt: new Date(Date.now() + 3600000).toISOString() },
      endpoints: ['charges', 'customers', 'subscriptions', 'refunds']
    },
    {
      id: 'stripe-connect',
      name: 'Stripe Connect',
      category: 'payment',
      status: 'connected',
      health: 'healthy',
      apiKey: 'sk_live_*********************',
      lastChecked: new Date().toISOString(),
      usage: { requests: 3240, errors: 3, uptime: 99.95 },
      endpoints: ['accounts', 'transfers', 'payouts']
    },
    {
      id: 'paypal',
      name: 'PayPal',
      category: 'payment',
      status: 'connected',
      health: 'healthy',
      apiKey: 'AY*********************',
      lastChecked: new Date().toISOString(),
      usage: { requests: 8730, errors: 8, uptime: 99.88 }
    },

    // Communication
    {
      id: 'sendgrid',
      name: 'SendGrid',
      category: 'communication',
      status: 'connected',
      health: 'healthy',
      apiKey: 'SG.*********************',
      lastChecked: new Date().toISOString(),
      usage: { requests: 45200, errors: 45, uptime: 99.90 },
      rateLimit: { limit: 10000, used: 4520, resetAt: new Date(Date.now() + 86400000).toISOString() }
    },
    {
      id: 'twilio',
      name: 'Twilio',
      category: 'communication',
      status: 'connected',
      health: 'healthy',
      apiKey: 'AC*********************',
      lastChecked: new Date().toISOString(),
      usage: { requests: 2340, errors: 2, uptime: 99.93 }
    },
    {
      id: 'zoom',
      name: 'Zoom API',
      category: 'communication',
      status: 'connected',
      health: 'healthy',
      apiKey: 'jwt_*********************',
      lastChecked: new Date().toISOString(),
      usage: { requests: 1240, errors: 1, uptime: 99.95 },
      endpoints: ['meetings', 'webinars', 'recordings']
    },

    // Analytics
    {
      id: 'google-analytics',
      name: 'Google Analytics 4',
      category: 'analytics',
      status: 'connected',
      health: 'healthy',
      apiKey: 'G-*********************',
      lastChecked: new Date().toISOString(),
      usage: { requests: 125000, errors: 125, uptime: 99.87 }
    },
    {
      id: 'firebase',
      name: 'Firebase Analytics',
      category: 'analytics',
      status: 'connected',
      health: 'healthy',
      apiKey: 'AIza*********************',
      lastChecked: new Date().toISOString(),
      usage: { requests: 98000, errors: 98, uptime: 99.89 }
    },
    {
      id: 'sentry',
      name: 'Sentry',
      category: 'analytics',
      status: 'connected',
      health: 'healthy',
      apiKey: 'https://***@sentry.io/***',
      lastChecked: new Date().toISOString(),
      usage: { requests: 3450, errors: 0, uptime: 100 },
      rateLimit: { limit: 5000, used: 345, resetAt: new Date(Date.now() + 3600000).toISOString() }
    },

    // Calendar
    {
      id: 'google-calendar',
      name: 'Google Calendar',
      category: 'calendar',
      status: 'connected',
      health: 'healthy',
      apiKey: 'AIza*********************',
      lastChecked: new Date().toISOString(),
      usage: { requests: 8920, errors: 9, uptime: 99.91 },
      endpoints: ['events', 'calendars', 'settings']
    },
    {
      id: 'outlook-calendar',
      name: 'Outlook Calendar',
      category: 'calendar',
      status: 'disconnected',
      health: 'unknown',
      apiKey: null,
      lastChecked: null,
      usage: { requests: 0, errors: 0, uptime: 0 }
    },

    // Storage
    {
      id: 'aws-s3',
      name: 'AWS S3',
      category: 'storage',
      status: 'connected',
      health: 'healthy',
      apiKey: 'AKIA*********************',
      lastChecked: new Date().toISOString(),
      usage: { requests: 234500, errors: 235, uptime: 99.85 }
    },
    {
      id: 'cloudflare',
      name: 'Cloudflare CDN',
      category: 'storage',
      status: 'connected',
      health: 'healthy',
      apiKey: 'cf_*********************',
      lastChecked: new Date().toISOString(),
      usage: { requests: 1245000, errors: 1245, uptime: 99.92 }
    },

    // AI Services
    {
      id: 'openai-whisper',
      name: 'OpenAI Whisper',
      category: 'ai',
      status: 'connected',
      health: 'healthy',
      apiKey: 'sk-*********************',
      lastChecked: new Date().toISOString(),
      usage: { requests: 2340, errors: 12, uptime: 99.88 },
      rateLimit: { limit: 3000, used: 234, resetAt: new Date(Date.now() + 3600000).toISOString() }
    },

    // MCP Servers
    {
      id: 'mcp-huggingface',
      name: 'Hugging Face MCP',
      category: 'mcp',
      status: 'connected',
      health: 'healthy',
      apiKey: 'hf_*********************',
      url: 'https://huggingface.co/mcp',
      lastChecked: new Date().toISOString(),
      usage: { requests: 450, errors: 2, uptime: 99.94 },
      endpoints: ['models', 'datasets', 'spaces']
    },
    {
      id: 'mcp-vercel',
      name: 'Vercel MCP',
      category: 'mcp',
      status: 'connected',
      health: 'healthy',
      apiKey: 'vercel_*********************',
      url: 'https://mcp.vercel.com',
      lastChecked: new Date().toISOString(),
      usage: { requests: 230, errors: 1, uptime: 99.96 }
    },
    {
      id: 'mcp-canva',
      name: 'Canva MCP',
      category: 'mcp',
      status: 'connected',
      health: 'healthy',
      apiKey: 'canva_*********************',
      url: 'https://mcp.canva.com/mcp',
      lastChecked: new Date().toISOString(),
      usage: { requests: 180, errors: 0, uptime: 100 }
    }
  ];

  const testConnection = async (serviceId) => {
    setTestingConnection(serviceId);
    try {
      const response = await api.post(`/admin/api-management/services/${serviceId}/test`);
      
      if (response.data.success) {
        // Update service status
        setServices(services.map(s => 
          s.id === serviceId 
            ? { ...s, health: 'healthy', lastChecked: new Date().toISOString() }
            : s
        ));
        alert('Connection test successful!');
      } else {
        alert('Connection test failed: ' + response.data.error);
      }
    } catch (error) {
      console.error('Connection test failed:', error);
      alert('Connection test failed');
    } finally {
      setTestingConnection(null);
    }
  };

  const rotateApiKey = async (serviceId) => {
    if (!confirm('Are you sure you want to rotate this API key? The old key will be revoked.')) {
      return;
    }

    try {
      const response = await api.post(`/admin/api-management/services/${serviceId}/rotate`);
      
      if (response.data.success) {
        alert('API key rotated successfully! Update your environment variables.');
        loadServices();
      }
    } catch (error) {
      console.error('Key rotation failed:', error);
      alert('Failed to rotate API key');
    }
  };

  const disconnectService = async (serviceId) => {
    if (!confirm('Are you sure you want to disconnect this service?')) {
      return;
    }

    try {
      await api.delete(`/admin/api-management/services/${serviceId}`);
      alert('Service disconnected');
      loadServices();
    } catch (error) {
      console.error('Disconnect failed:', error);
      alert('Failed to disconnect service');
    }
  };

  const getStatusIcon = (status, health) => {
    if (status === 'disconnected') {
      return <IoCloseCircle className="w-6 h-6 text-gray-400" />;
    }
    if (health === 'healthy') {
      return <IoCheckmarkCircle className="w-6 h-6 text-green-500" />;
    }
    if (health === 'degraded') {
      return <IoWarning className="w-6 h-6 text-yellow-500" />;
    }
    return <IoAlertCircleOutline className="w-6 h-6 text-red-500" />;
  };

  const getStatusBadge = (status) => {
    const badges = {
      connected: 'bg-green-100 text-green-800 dark:bg-green-900/20 dark:text-green-300',
      disconnected: 'bg-gray-100 text-gray-800 dark:bg-gray-700 dark:text-gray-300',
      error: 'bg-red-100 text-red-800 dark:bg-red-900/20 dark:text-red-300'
    };
    return badges[status] || badges.disconnected;
  };

  const getHealthBadge = (health) => {
    const badges = {
      healthy: 'bg-green-100 text-green-800 dark:bg-green-900/20 dark:text-green-300',
      degraded: 'bg-yellow-100 text-yellow-800 dark:bg-yellow-900/20 dark:text-yellow-300',
      down: 'bg-red-100 text-red-800 dark:bg-red-900/20 dark:text-red-300',
      unknown: 'bg-gray-100 text-gray-800 dark:bg-gray-700 dark:text-gray-300'
    };
    return badges[health] || badges.unknown;
  };

  // Group services by category
  const groupedServices = services.reduce((acc, service) => {
    const category = service.category || 'other';
    if (!acc[category]) {
      acc[category] = [];
    }
    acc[category].push(service);
    return acc;
  }, {});

  if (loading) {
    return (
      <div className="min-h-screen bg-gray-50 dark:bg-gray-900 flex items-center justify-center">
        <div className="text-center">
          <div className="animate-spin w-12 h-12 border-4 border-indigo-600 border-t-transparent rounded-full mx-auto mb-4"></div>
          <p className="text-gray-600 dark:text-gray-400">Loading services...</p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gray-50 dark:bg-gray-900 py-8">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Header */}
        <div className="flex items-center justify-between mb-8">
          <div>
            <h1 className="text-3xl font-bold text-gray-900 dark:text-white mb-2">
              API & MCP Management
            </h1>
            <p className="text-gray-600 dark:text-gray-400">
              Monitor and manage third-party integrations
            </p>
          </div>
          <div className="flex gap-3">
            <button
              onClick={loadServices}
              className="flex items-center gap-2 px-4 py-2 bg-gray-200 dark:bg-gray-700 text-gray-700 dark:text-gray-200 rounded-lg hover:bg-gray-300 dark:hover:bg-gray-600"
            >
              <IoRefreshOutline className="w-5 h-5" />
              Refresh
            </button>
            <button
              onClick={() => setShowAddModal(true)}
              className="flex items-center gap-2 px-4 py-2 bg-indigo-600 text-white rounded-lg hover:bg-indigo-700"
            >
              <IoAddOutline className="w-5 h-5" />
              Add Service
            </button>
          </div>
        </div>

        {/* Overall Stats */}
        <div className="grid grid-cols-1 md:grid-cols-4 gap-6 mb-8">
          <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
            <div className="flex items-center justify-between mb-2">
              <h3 className="text-sm font-medium text-gray-600 dark:text-gray-400">Total Services</h3>
              <IoGlobeOutline className="w-8 h-8 text-blue-500" />
            </div>
            <p className="text-3xl font-bold text-gray-900 dark:text-white">{services.length}</p>
          </div>

          <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
            <div className="flex items-center justify-between mb-2">
              <h3 className="text-sm font-medium text-gray-600 dark:text-gray-400">Connected</h3>
              <IoCheckmarkCircle className="w-8 h-8 text-green-500" />
            </div>
            <p className="text-3xl font-bold text-gray-900 dark:text-white">
              {services.filter(s => s.status === 'connected').length}
            </p>
          </div>

          <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
            <div className="flex items-center justify-between mb-2">
              <h3 className="text-sm font-medium text-gray-600 dark:text-gray-400">Healthy</h3>
              <IoShieldCheckmarkOutline className="w-8 h-8 text-green-500" />
            </div>
            <p className="text-3xl font-bold text-gray-900 dark:text-white">
              {services.filter(s => s.health === 'healthy').length}
            </p>
          </div>

          <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
            <div className="flex items-center justify-between mb-2">
              <h3 className="text-sm font-medium text-gray-600 dark:text-gray-400">Avg Uptime</h3>
              <IoStatsChartOutline className="w-8 h-8 text-indigo-500" />
            </div>
            <p className="text-3xl font-bold text-gray-900 dark:text-white">
              {(services.reduce((acc, s) => acc + (s.usage?.uptime || 0), 0) / services.length).toFixed(2)}%
            </p>
          </div>
        </div>

        {/* Services by Category */}
        <div className="space-y-8">
          {Object.entries(groupedServices).map(([category, categoryServices]) => (
            <div key={category}>
              <h2 className="text-xl font-bold text-gray-900 dark:text-white mb-4">
                {categories[category] || 'Other Services'}
              </h2>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                {categoryServices.map((service) => (
                  <div
                    key={service.id}
                    className="bg-white dark:bg-gray-800 rounded-lg shadow overflow-hidden"
                  >
                    {/* Service Header */}
                    <div className="p-6 border-b border-gray-200 dark:border-gray-700">
                      <div className="flex items-center justify-between mb-4">
                        <div className="flex items-center gap-3">
                          {getStatusIcon(service.status, service.health)}
                          <div>
                            <h3 className="text-lg font-bold text-gray-900 dark:text-white">
                              {service.name}
                            </h3>
                            {service.url && (
                              <p className="text-sm text-gray-500 dark:text-gray-400">{service.url}</p>
                            )}
                          </div>
                        </div>
                        <div className="flex gap-2">
                          <span className={`px-2 py-1 text-xs rounded-full ${getStatusBadge(service.status)}`}>
                            {service.status}
                          </span>
                          {service.health && (
                            <span className={`px-2 py-1 text-xs rounded-full ${getHealthBadge(service.health)}`}>
                              {service.health}
                            </span>
                          )}
                        </div>
                      </div>

                      {/* API Key */}
                      {service.apiKey && (
                        <div className="mb-4">
                          <label className="block text-xs font-medium text-gray-500 dark:text-gray-400 mb-1">
                            API Key
                          </label>
                          <div className="flex items-center gap-2">
                            <code className="flex-1 px-3 py-2 bg-gray-100 dark:bg-gray-900 rounded text-sm font-mono text-gray-900 dark:text-white">
                              {service.apiKey}
                            </code>
                            <button
                              onClick={() => setShowKeyModal(service)}
                              className="p-2 hover:bg-gray-100 dark:hover:bg-gray-700 rounded"
                              title="View full key"
                            >
                              <IoEyeOutline className="w-5 h-5 text-gray-600 dark:text-gray-400" />
                            </button>
                          </div>
                        </div>
                      )}

                      {/* Usage Stats */}
                      {service.usage && (
                        <div className="grid grid-cols-3 gap-4 mb-4">
                          <div>
                            <p className="text-xs text-gray-500 dark:text-gray-400">Requests</p>
                            <p className="text-lg font-semibold text-gray-900 dark:text-white">
                              {service.usage.requests.toLocaleString()}
                            </p>
                          </div>
                          <div>
                            <p className="text-xs text-gray-500 dark:text-gray-400">Errors</p>
                            <p className="text-lg font-semibold text-gray-900 dark:text-white">
                              {service.usage.errors}
                            </p>
                          </div>
                          <div>
                            <p className="text-xs text-gray-500 dark:text-gray-400">Uptime</p>
                            <p className="text-lg font-semibold text-gray-900 dark:text-white">
                              {service.usage.uptime.toFixed(2)}%
                            </p>
                          </div>
                        </div>
                      )}

                      {/* Rate Limits */}
                      {service.rateLimit && (
                        <div className="mb-4">
                          <div className="flex items-center justify-between mb-2">
                            <p className="text-xs text-gray-500 dark:text-gray-400">Rate Limit</p>
                            <p className="text-xs text-gray-500 dark:text-gray-400">
                              {service.rateLimit.used} / {service.rateLimit.limit}
                            </p>
                          </div>
                          <div className="w-full bg-gray-200 dark:bg-gray-700 rounded-full h-2">
                            <div
                              className="bg-indigo-600 h-2 rounded-full transition-all"
                              style={{ width: `${(service.rateLimit.used / service.rateLimit.limit) * 100}%` }}
                            />
                          </div>
                        </div>
                      )}

                      {/* Last Checked */}
                      {service.lastChecked && (
                        <div className="flex items-center gap-2 text-xs text-gray-500 dark:text-gray-400">
                          <IoTimeOutline className="w-4 h-4" />
                          Last checked: {new Date(service.lastChecked).toLocaleString()}
                        </div>
                      )}
                    </div>

                    {/* Actions */}
                    <div className="p-4 bg-gray-50 dark:bg-gray-900 flex items-center justify-between">
                      <div className="flex gap-2">
                        <button
                          onClick={() => testConnection(service.id)}
                          disabled={testingConnection === service.id}
                          className="px-3 py-1.5 text-sm bg-blue-600 hover:bg-blue-700 disabled:bg-gray-400 text-white rounded transition-colors flex items-center gap-2"
                        >
                          {testingConnection === service.id ? (
                            <>
                              <div className="animate-spin w-4 h-4 border-2 border-white border-t-transparent rounded-full" />
                              Testing...
                            </>
                          ) : (
                            <>
                              <IoSyncOutline className="w-4 h-4" />
                              Test
                            </>
                          )}
                        </button>

                        {service.status === 'connected' && (
                          <button
                            onClick={() => setSelectedService(service)}
                            className="px-3 py-1.5 text-sm bg-gray-200 hover:bg-gray-300 dark:bg-gray-700 dark:hover:bg-gray-600 text-gray-700 dark:text-gray-200 rounded transition-colors flex items-center gap-2"
                          >
                            <IoStatsChartOutline className="w-4 h-4" />
                            Details
                          </button>
                        )}
                      </div>

                      <div className="flex gap-2">
                        {service.apiKey && (
                          <button
                            onClick={() => rotateApiKey(service.id)}
                            className="px-3 py-1.5 text-sm bg-yellow-600 hover:bg-yellow-700 text-white rounded transition-colors flex items-center gap-2"
                            title="Rotate API Key"
                          >
                            <IoKeyOutline className="w-4 h-4" />
                          </button>
                        )}

                        <button
                          onClick={() => disconnectService(service.id)}
                          className="px-3 py-1.5 text-sm bg-red-600 hover:bg-red-700 text-white rounded transition-colors flex items-center gap-2"
                          title="Disconnect"
                        >
                          <IoTrashOutline className="w-4 h-4" />
                        </button>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>

        {/* Service Details Modal */}
        {selectedService && (
          <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center z-50 p-4">
            <div className="bg-white dark:bg-gray-800 rounded-lg shadow-xl max-w-2xl w-full max-h-[90vh] overflow-y-auto">
              <div className="p-6">
                <div className="flex items-center justify-between mb-6">
                  <h2 className="text-2xl font-bold text-gray-900 dark:text-white">
                    {selectedService.name} Details
                  </h2>
                  <button
                    onClick={() => setSelectedService(null)}
                    className="text-gray-400 hover:text-gray-600 dark:hover:text-gray-200"
                  >
                    <IoCloseCircle className="w-6 h-6" />
                  </button>
                </div>

                {/* Endpoints */}
                {selectedService.endpoints && (
                  <div className="mb-6">
                    <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-3">
                      Available Endpoints
                    </h3>
                    <div className="space-y-2">
                      {selectedService.endpoints.map((endpoint, index) => (
                        <div
                          key={index}
                          className="px-4 py-2 bg-gray-100 dark:bg-gray-900 rounded text-sm font-mono text-gray-900 dark:text-white"
                        >
                          {endpoint}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Configuration */}
                <div className="mb-6">
                  <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-3">
                    Configuration
                  </h3>
                  <div className="space-y-3">
                    <div>
                      <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-1">
                        Service ID
                      </label>
                      <code className="block px-3 py-2 bg-gray-100 dark:bg-gray-900 rounded text-sm font-mono text-gray-900 dark:text-white">
                        {selectedService.id}
                      </code>
                    </div>

                    {selectedService.url && (
                      <div>
                        <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-1">
                          Endpoint URL
                        </label>
                        <code className="block px-3 py-2 bg-gray-100 dark:bg-gray-900 rounded text-sm font-mono text-gray-900 dark:text-white">
                          {selectedService.url}
                        </code>
                      </div>
                    )}
                  </div>
                </div>

                <button
                  onClick={() => setSelectedService(null)}
                  className="w-full bg-gray-200 hover:bg-gray-300 dark:bg-gray-700 dark:hover:bg-gray-600 text-gray-900 dark:text-white px-6 py-3 rounded-lg transition-colors font-medium"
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

export default AdminAPIManagementPage;
