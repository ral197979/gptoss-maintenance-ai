/**
 * NetworkStatus Context - CoachConnect v5.5.0
 * Monitors online/offline status and provides network info
 */

import React, { createContext, useContext, useState, useEffect } from 'react';
import { syncManager } from '../utils/offlineSync';

const NetworkStatusContext = createContext(null);

export const useNetworkStatus = () => {
  const context = useContext(NetworkStatusContext);
  if (!context) {
    throw new Error('useNetworkStatus must be used within NetworkStatusProvider');
  }
  return context;
};

export const NetworkStatusProvider = ({ children }) => {
  const [isOnline, setIsOnline] = useState(navigator.onLine);
  const [connectionType, setConnectionType] = useState('unknown');
  const [effectiveType, setEffectiveType] = useState('4g');
  const [syncStatus, setSyncStatus] = useState({ pending: 0, syncing: false });

  // Monitor online/offline status
  useEffect(() => {
    const handleOnline = () => {
      // Network back online
      setIsOnline(true);
      // Trigger sync when coming back online
      syncManager.sync();
    };

    const handleOffline = () => {
      // Network offline
      setIsOnline(false);
    };

    window.addEventListener('online', handleOnline);
    window.addEventListener('offline', handleOffline);

    return () => {
      window.removeEventListener('online', handleOnline);
      window.removeEventListener('offline', handleOffline);
    };
  }, []);

  // Monitor connection quality (if supported)
  useEffect(() => {
    if ('connection' in navigator) {
      const connection = navigator.connection || navigator.mozConnection || navigator.webkitConnection;
      
      if (connection) {
        const updateConnectionInfo = () => {
          setConnectionType(connection.type || 'unknown');
          setEffectiveType(connection.effectiveType || '4g');
        };

        updateConnectionInfo();
        connection.addEventListener('change', updateConnectionInfo);

        return () => {
          connection.removeEventListener('change', updateConnectionInfo);
        };
      }
    }
  }, []);

  // Monitor sync status
  useEffect(() => {
    const updateSyncStatus = async () => {
      const status = await syncManager.getSyncStatus();
      setSyncStatus(status);
    };

    updateSyncStatus();
    const interval = setInterval(updateSyncStatus, 5000);

    // Listen to sync events
    const syncListener = (event, data) => {
      if (event === 'sync_completed') {
        updateSyncStatus();
      }
    };

    syncManager.addListener(syncListener);

    return () => {
      clearInterval(interval);
      syncManager.removeListener(syncListener);
    };
  }, []);

  // Start sync manager
  useEffect(() => {
    syncManager.start();
    
    return () => {
      syncManager.stop();
    };
  }, []);

  const value = {
    isOnline,
    isOffline: !isOnline,
    connectionType,
    effectiveType,
    syncStatus,
    isSyncing: syncStatus.syncing,
    hasPendingSync: syncStatus.pending > 0,
    isSlowConnection: effectiveType === '2g' || effectiveType === 'slow-2g'
  };

  return (
    <NetworkStatusContext.Provider value={value}>
      {children}
    </NetworkStatusContext.Provider>
  );
};

export default NetworkStatusContext;
