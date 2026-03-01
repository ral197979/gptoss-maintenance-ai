/**
 * OfflineIndicator Component - CoachConnect v5.5.0
 * Shows offline status and pending sync count
 */

import React from 'react';
import { IoWifiOutline, IoRefreshOutline, IoCheckmarkCircleOutline } from 'react-icons/io5';
import { useNetworkStatus } from '../../contexts/NetworkStatusContext';

const OfflineIndicator = () => {
  const { isOffline, isSyncing, hasPendingSync, syncStatus } = useNetworkStatus();

  // Don't show anything if online and no pending syncs
  if (!isOffline && !hasPendingSync) {
    return null;
  }

  return (
    <div className="fixed top-16 left-0 right-0 z-40">
      {isOffline && (
        <div className="bg-yellow-500 text-white px-4 py-2 text-center text-sm font-medium flex items-center justify-center gap-2">
          <IoWifiOutline className="w-4 h-4" />
          <span>You're offline. Changes will sync when you're back online.</span>
        </div>
      )}
      
      {!isOffline && hasPendingSync && (
        <div className="bg-blue-500 text-white px-4 py-2 text-center text-sm font-medium flex items-center justify-center gap-2">
          {isSyncing ? (
            <>
              <IoRefreshOutline className="w-4 h-4 animate-spin" />
              <span>Syncing {syncStatus.pending} items...</span>
            </>
          ) : (
            <>
              <IoCheckmarkCircleOutline className="w-4 h-4" />
              <span>{syncStatus.pending} items pending sync</span>
            </>
          )}
        </div>
      )}
    </div>
  );
};

export default OfflineIndicator;
