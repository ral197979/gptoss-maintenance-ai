/**
 * CalendarSettingsPage - Calendar Integration Settings
 * CoachConnect v6.0.0
 */

import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Calendar, Check, X, RefreshCw, Settings, Link as LinkIcon } from 'lucide-react';
import calendarAPI from '../services/calendarAPI';
import { useAuth } from '../contexts/AuthContext';

const CalendarSettingsPage = () => {
  const { user } = useAuth();
  const navigate = useNavigate();
  
  const [connections, setConnections] = useState([]);
  const [syncStatus, setSyncStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [connecting, setConnecting] = useState(null);

  useEffect(() => {
    if (!user) {
      navigate('/login');
      return;
    }
    loadConnections();
    loadSyncStatus();
  }, [user]);

  const loadConnections = async () => {
    setLoading(true);
    try {
      const data = await calendarAPI.listConnections();
      setConnections(data.connections);
    } catch (err) {
      console.error('Error loading connections:', err);
    } finally {
      setLoading(false);
    }
  };

  const loadSyncStatus = async () => {
    try {
      const data = await calendarAPI.getSyncStatus();
      setSyncStatus(data);
    } catch (err) {
      console.error('Error loading sync status:', err);
    }
  };

  const handleConnectGoogle = async () => {
    setConnecting('google');
    try {
      const { authorization_url } = await calendarAPI.connectGoogle();
      window.location.href = authorization_url;
    } catch (err) {
      console.error('Error connecting Google Calendar:', err);
      alert('Failed to connect Google Calendar');
      setConnecting(null);
    }
  };

  const handleConnectOutlook = async () => {
    setConnecting('outlook');
    try {
      const { authorization_url } = await calendarAPI.connectOutlook();
      window.location.href = authorization_url;
    } catch (err) {
      console.error('Error connecting Outlook Calendar:', err);
      alert('Failed to connect Outlook Calendar');
      setConnecting(null);
    }
  };

  const handleDisconnect = async (connectionId) => {
    if (!confirm('Disconnect this calendar?')) return;
    
    try {
      await calendarAPI.disconnectCalendar(connectionId);
      loadConnections();
      loadSyncStatus();
    } catch (err) {
      console.error('Error disconnecting calendar:', err);
      alert('Failed to disconnect calendar');
    }
  };

  const handleToggleSync = async (connectionId, currentlyEnabled) => {
    try {
      await calendarAPI.updateConnection(connectionId, {
        sync_enabled: !currentlyEnabled
      });
      loadConnections();
    } catch (err) {
      console.error('Error toggling sync:', err);
      alert('Failed to update sync settings');
    }
  };

  if (loading) {
    return (
      <div className="container-custom py-8">
        <div className="animate-pulse space-y-4">
          <div className="h-32 bg-gray-200 rounded-lg"></div>
          <div className="h-64 bg-gray-200 rounded-lg"></div>
        </div>
      </div>
    );
  }

  const googleConnected = connections.some(c => c.provider === 'google');
  const outlookConnected = connections.some(c => c.provider === 'outlook');

  return (
    <div className="bg-gray-50 dark:bg-gray-900 min-h-screen">
      {/* Header */}
      <div className="bg-white dark:bg-gray-800 border-b dark:border-gray-700">
        <div className="container-custom py-6">
          <div className="flex items-center gap-3 mb-4">
            <Calendar className="w-8 h-8 text-blue-500" />
            <h1 className="text-3xl font-bold text-gray-900 dark:text-white">
              Calendar Integration
            </h1>
          </div>
          <p className="text-gray-600 dark:text-gray-400">
            Connect your calendar to automatically sync coaching sessions
          </p>
        </div>
      </div>

      <div className="container-custom py-8 space-y-6">
        {/* Sync Status */}
        {syncStatus && syncStatus.connected && (
          <div className="bg-green-50 dark:bg-green-900/20 border border-green-200 dark:border-green-800 rounded-lg p-4">
            <div className="flex items-center gap-3">
              <Check className="w-6 h-6 text-green-600 dark:text-green-400" />
              <div>
                <p className="font-semibold text-green-900 dark:text-green-100">
                  Calendar Syncing Active
                </p>
                <p className="text-sm text-green-700 dark:text-green-300">
                  Your bookings will automatically appear in your calendar
                </p>
              </div>
            </div>
          </div>
        )}

        {/* Connect Providers */}
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
          <h2 className="text-xl font-bold text-gray-900 dark:text-white mb-6">
            Connect Calendar
          </h2>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Google Calendar */}
            <CalendarProviderCard
              name="Google Calendar"
              icon="🔵"
              connected={googleConnected}
              loading={connecting === 'google'}
              onConnect={handleConnectGoogle}
              onDisconnect={() => {
                const conn = connections.find(c => c.provider === 'google');
                if (conn) handleDisconnect(conn.id);
              }}
            />

            {/* Outlook Calendar */}
            <CalendarProviderCard
              name="Outlook Calendar"
              icon="🔷"
              connected={outlookConnected}
              loading={connecting === 'outlook'}
              onConnect={handleConnectOutlook}
              onDisconnect={() => {
                const conn = connections.find(c => c.provider === 'outlook');
                if (conn) handleDisconnect(conn.id);
              }}
            />
          </div>
        </div>

        {/* Connected Calendars */}
        {connections.length > 0 && (
          <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
            <h2 className="text-xl font-bold text-gray-900 dark:text-white mb-6">
              Connected Calendars
            </h2>

            <div className="space-y-4">
              {connections.map(connection => (
                <ConnectionCard
                  key={connection.id}
                  connection={connection}
                  onToggleSync={handleToggleSync}
                  onDisconnect={handleDisconnect}
                />
              ))}
            </div>
          </div>
        )}

        {/* How It Works */}
        <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
          <h2 className="text-xl font-bold text-gray-900 dark:text-white mb-6">
            How Calendar Sync Works
          </h2>

          <div className="space-y-4 text-gray-700 dark:text-gray-300">
            <div className="flex items-start gap-3">
              <div className="w-6 h-6 bg-blue-100 dark:bg-blue-900/20 rounded-full flex items-center justify-center flex-shrink-0 mt-0.5">
                <span className="text-blue-600 dark:text-blue-400 text-sm">1</span>
              </div>
              <div>
                <p className="font-medium">Automatic Syncing</p>
                <p className="text-sm">When you book or receive a coaching session, it's automatically added to your calendar</p>
              </div>
            </div>

            <div className="flex items-start gap-3">
              <div className="w-6 h-6 bg-blue-100 dark:bg-blue-900/20 rounded-full flex items-center justify-center flex-shrink-0 mt-0.5">
                <span className="text-blue-600 dark:text-blue-400 text-sm">2</span>
              </div>
              <div>
                <p className="font-medium">Real-time Updates</p>
                <p className="text-sm">Changes to bookings are reflected in your calendar immediately</p>
              </div>
            </div>

            <div className="flex items-start gap-3">
              <div className="w-6 h-6 bg-blue-100 dark:bg-blue-900/20 rounded-full flex items-center justify-center flex-shrink-0 mt-0.5">
                <span className="text-blue-600 dark:text-blue-400 text-sm">3</span>
              </div>
              <div>
                <p className="font-medium">Video Links Included</p>
                <p className="text-sm">Online sessions include video conference links directly in the calendar event</p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

// Calendar Provider Card Component
const CalendarProviderCard = ({ name, icon, connected, loading, onConnect, onDisconnect }) => (
  <div className={`border rounded-lg p-6 ${connected ? 'border-green-500 bg-green-50 dark:bg-green-900/10' : 'border-gray-300 dark:border-gray-600'}`}>
    <div className="flex items-center justify-between mb-4">
      <div className="flex items-center gap-3">
        <span className="text-3xl">{icon}</span>
        <div>
          <h3 className="font-semibold text-gray-900 dark:text-white">{name}</h3>
          {connected && (
            <span className="text-xs text-green-600 dark:text-green-400 flex items-center gap-1">
              <Check className="w-3 h-3" />
              Connected
            </span>
          )}
        </div>
      </div>
    </div>

    {connected ? (
      <button
        onClick={onDisconnect}
        className="w-full px-4 py-2 border border-red-300 text-red-600 rounded-lg hover:bg-red-50 dark:hover:bg-red-900/20"
      >
        Disconnect
      </button>
    ) : (
      <button
        onClick={onConnect}
        disabled={loading}
        className="w-full px-4 py-2 bg-blue-500 text-white rounded-lg hover:bg-blue-600 disabled:opacity-50 flex items-center justify-center gap-2"
      >
        {loading ? (
          <>
            <RefreshCw className="w-4 h-4 animate-spin" />
            Connecting...
          </>
        ) : (
          <>
            <LinkIcon className="w-4 h-4" />
            Connect
          </>
        )}
      </button>
    )}
  </div>
);

// Connection Card Component
const ConnectionCard = ({ connection, onToggleSync, onDisconnect }) => (
  <div className="border border-gray-200 dark:border-gray-700 rounded-lg p-4">
    <div className="flex items-start justify-between">
      <div className="flex-1">
        <div className="flex items-center gap-2 mb-2">
          <h4 className="font-semibold text-gray-900 dark:text-white capitalize">
            {connection.provider} Calendar
          </h4>
          {connection.token_valid ? (
            <span className="px-2 py-1 bg-green-100 dark:bg-green-900/20 text-green-800 dark:text-green-400 text-xs rounded">
              Active
            </span>
          ) : (
            <span className="px-2 py-1 bg-yellow-100 dark:bg-yellow-900/20 text-yellow-800 dark:text-yellow-400 text-xs rounded">
              Needs Reauth
            </span>
          )}
        </div>
        
        <p className="text-sm text-gray-600 dark:text-gray-400 mb-1">
          {connection.provider_account_name}
        </p>
        <p className="text-sm text-gray-600 dark:text-gray-400">
          Calendar: {connection.calendar_name}
        </p>
        
        {connection.last_sync_at && (
          <p className="text-xs text-gray-500 dark:text-gray-500 mt-2">
            Last synced: {new Date(connection.last_sync_at).toLocaleString()}
          </p>
        )}
      </div>

      <div className="flex gap-2">
        <button
          onClick={() => onToggleSync(connection.id, connection.sync_enabled)}
          className={`p-2 rounded-lg ${connection.sync_enabled ? 'bg-green-100 dark:bg-green-900/20 text-green-600 dark:text-green-400' : 'bg-gray-100 dark:bg-gray-700 text-gray-600 dark:text-gray-400'}`}
          title={connection.sync_enabled ? 'Disable sync' : 'Enable sync'}
        >
          {connection.sync_enabled ? <Check className="w-5 h-5" /> : <X className="w-5 h-5" />}
        </button>
        
        <button
          onClick={() => onDisconnect(connection.id)}
          className="p-2 hover:bg-red-50 dark:hover:bg-red-900/20 rounded-lg transition-colors"
          title="Disconnect"
        >
          <X className="w-5 h-5 text-red-500" />
        </button>
      </div>
    </div>
  </div>
);

export default CalendarSettingsPage;
