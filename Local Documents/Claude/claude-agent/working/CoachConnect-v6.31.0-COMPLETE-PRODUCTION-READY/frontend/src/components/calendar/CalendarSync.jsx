/**
 * CalendarSync Component - CoachConnect v5.6.0
 * Enable/disable Google Calendar sync, select calendar, view sync status
 */

import React, { useState, useEffect } from 'react';
import { IoCalendarOutline, IoCheckmarkCircle, IoCloseCircle, IoRefreshOutline } from 'react-icons/io5';
import { googleCalendar } from '../../utils/googleCalendar';
import api from '../../services/api';

const CalendarSync = () => {
  const [isLoading, setIsLoading] = useState(true);
  const [isSignedIn, setIsSignedIn] = useState(false);
  const [calendars, setCalendars] = useState([]);
  const [selectedCalendarId, setSelectedCalendarId] = useState('primary');
  const [syncEnabled, setSyncEnabled] = useState(false);
  const [lastSync, setLastSync] = useState(null);
  const [isSyncing, setIsSyncing] = useState(false);

  useEffect(() => {
    initializeCalendar();
  }, []);

  const initializeCalendar = async () => {
    try {
      await googleCalendar.init();
      setIsSignedIn(googleCalendar.isSignedIn);
      
      if (googleCalendar.isSignedIn) {
        await loadCalendars();
        await loadSyncSettings();
      }
    } catch (error) {
      console.error('Error initializing calendar:', error);
    } finally {
      setIsLoading(false);
    }
  };

  const loadCalendars = async () => {
    try {
      const calendarList = await googleCalendar.getCalendarList();
      setCalendars(calendarList);
    } catch (error) {
      console.error('Error loading calendars:', error);
    }
  };

  const loadSyncSettings = async () => {
    try {
      const response = await api.get('/users/calendar-settings');
      if (response.data) {
        setSyncEnabled(response.data.sync_enabled || false);
        setSelectedCalendarId(response.data.calendar_id || 'primary');
        setLastSync(response.data.last_sync);
      }
    } catch (error) {
      console.error('Error loading sync settings:', error);
    }
  };

  const handleSignIn = async () => {
    setIsLoading(true);
    try {
      const success = await googleCalendar.signIn();
      if (success) {
        setIsSignedIn(true);
        await loadCalendars();
      }
    } catch (error) {
      console.error('Error signing in:', error);
      alert('Failed to sign in to Google Calendar');
    } finally {
      setIsLoading(false);
    }
  };

  const handleSignOut = async () => {
    try {
      await googleCalendar.signOut();
      setIsSignedIn(false);
      setSyncEnabled(false);
      setCalendars([]);
    } catch (error) {
      console.error('Error signing out:', error);
    }
  };

  const handleToggleSync = async () => {
    try {
      const newSyncEnabled = !syncEnabled;
      
      // Save to backend
      await api.post('/users/calendar-settings', {
        sync_enabled: newSyncEnabled,
        calendar_id: selectedCalendarId
      });

      setSyncEnabled(newSyncEnabled);

      if (newSyncEnabled) {
        // Trigger initial sync
        await handleManualSync();
      }
    } catch (error) {
      console.error('Error toggling sync:', error);
      alert('Failed to update sync settings');
    }
  };

  const handleCalendarChange = async (e) => {
    const newCalendarId = e.target.value;
    setSelectedCalendarId(newCalendarId);

    if (syncEnabled) {
      try {
        await api.post('/users/calendar-settings', {
          sync_enabled: true,
          calendar_id: newCalendarId
        });
      } catch (error) {
        console.error('Error updating calendar:', error);
      }
    }
  };

  const handleManualSync = async () => {
    setIsSyncing(true);
    try {
      // Get upcoming bookings
      const response = await api.get('/bookings/upcoming');
      const bookings = response.data.bookings || [];

      // Sync to Google Calendar
      const results = await googleCalendar.batchSyncBookings(bookings, selectedCalendarId);

      // Update booking records with Google event IDs
      for (const { booking, event } of results.synced) {
        await api.put(`/bookings/${booking.id}`, {
          google_event_id: event.id
        });
      }

      // Update last sync time
      await api.post('/users/calendar-settings', {
        sync_enabled: syncEnabled,
        calendar_id: selectedCalendarId,
        last_sync: new Date().toISOString()
      });

      setLastSync(new Date().toISOString());
      alert(`Synced ${results.synced.length} bookings. ${results.failed.length} failed.`);
    } catch (error) {
      console.error('Error syncing:', error);
      alert('Sync failed. Please try again.');
    } finally {
      setIsSyncing(false);
    }
  };

  if (isLoading) {
    return (
      <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
        <div className="flex items-center justify-center">
          <IoRefreshOutline className="w-6 h-6 animate-spin text-gray-400" />
          <span className="ml-2 text-gray-600 dark:text-gray-400">Loading calendar...</span>
        </div>
      </div>
    );
  }

  if (!isSignedIn) {
    return (
      <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
        <div className="flex items-start gap-4">
          <div className="flex-shrink-0">
            <IoCalendarOutline className="w-8 h-8 text-indigo-600" />
          </div>
          <div className="flex-1">
            <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-2">
              Google Calendar Sync
            </h3>
            <p className="text-gray-600 dark:text-gray-400 mb-4">
              Connect your Google Calendar to automatically sync coaching sessions.
            </p>
            <button
              onClick={handleSignIn}
              className="bg-indigo-600 hover:bg-indigo-700 text-white px-6 py-2 rounded-lg transition-colors"
            >
              Connect Google Calendar
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="bg-white dark:bg-gray-800 rounded-lg shadow p-6">
      <div className="flex items-start justify-between mb-6">
        <div className="flex items-start gap-4">
          <div className="flex-shrink-0">
            <IoCheckmarkCircle className="w-8 h-8 text-green-600" />
          </div>
          <div>
            <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-1">
              Google Calendar Connected
            </h3>
            <p className="text-sm text-gray-600 dark:text-gray-400">
              Your calendar is connected and ready to sync
            </p>
          </div>
        </div>
        <button
          onClick={handleSignOut}
          className="text-sm text-gray-600 dark:text-gray-400 hover:text-gray-900 dark:hover:text-white"
        >
          Disconnect
        </button>
      </div>

      {/* Enable Sync Toggle */}
      <div className="flex items-center justify-between py-4 border-t border-gray-200 dark:border-gray-700">
        <div>
          <p className="font-medium text-gray-900 dark:text-white">Auto-sync bookings</p>
          <p className="text-sm text-gray-600 dark:text-gray-400">
            Automatically sync coaching sessions to Google Calendar
          </p>
        </div>
        <button
          onClick={handleToggleSync}
          className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${
            syncEnabled ? 'bg-indigo-600' : 'bg-gray-300 dark:bg-gray-600'
          }`}
        >
          <span
            className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
              syncEnabled ? 'translate-x-6' : 'translate-x-1'
            }`}
          />
        </button>
      </div>

      {/* Calendar Selection */}
      {syncEnabled && calendars.length > 0 && (
        <div className="py-4 border-t border-gray-200 dark:border-gray-700">
          <label className="block text-sm font-medium text-gray-900 dark:text-white mb-2">
            Select Calendar
          </label>
          <select
            value={selectedCalendarId}
            onChange={handleCalendarChange}
            className="w-full px-3 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent dark:bg-gray-700 dark:text-white"
          >
            {calendars.map((calendar) => (
              <option key={calendar.id} value={calendar.id}>
                {calendar.summary} {calendar.primary ? '(Primary)' : ''}
              </option>
            ))}
          </select>
        </div>
      )}

      {/* Sync Status */}
      {syncEnabled && (
        <div className="py-4 border-t border-gray-200 dark:border-gray-700">
          <div className="flex items-center justify-between mb-2">
            <p className="text-sm font-medium text-gray-900 dark:text-white">Sync Status</p>
            <button
              onClick={handleManualSync}
              disabled={isSyncing}
              className="flex items-center gap-2 text-sm text-indigo-600 hover:text-indigo-700 disabled:opacity-50"
            >
              <IoRefreshOutline className={`w-4 h-4 ${isSyncing ? 'animate-spin' : ''}`} />
              {isSyncing ? 'Syncing...' : 'Sync Now'}
            </button>
          </div>
          {lastSync && (
            <p className="text-sm text-gray-600 dark:text-gray-400">
              Last synced: {new Date(lastSync).toLocaleString()}
            </p>
          )}
        </div>
      )}

      {/* Help Text */}
      <div className="mt-4 p-4 bg-blue-50 dark:bg-blue-900/20 rounded-lg">
        <p className="text-sm text-blue-800 dark:text-blue-200">
          <strong>How it works:</strong> When enabled, your coaching sessions will automatically
          appear in your selected Google Calendar. Updates and cancellations are synced too.
        </p>
      </div>
    </div>
  );
};

export default CalendarSync;
