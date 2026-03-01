/**
 * Push Notification Permission Component
 * Handles requesting push notification permissions from users
 */

import React, { useState, useEffect } from 'react';
import pushNotificationService from '../../services/push/pushNotificationService';
import './PushPermission.css';

const PushNotificationPermission = () => {
  const [permissionStatus, setPermissionStatus] = useState('default');
  const [isInitializing, setIsInitializing] = useState(false);
  const [error, setError] = useState(null);
  const [isSupported, setIsSupported] = useState(true);

  useEffect(() => {
    checkSupport();
    checkPermissionStatus();
  }, []);

  const checkSupport = () => {
    const supported = pushNotificationService.isSupported();
    setIsSupported(supported);
  };

  const checkPermissionStatus = async () => {
    try {
      const status = await pushNotificationService.getPermissionStatus();
      setPermissionStatus(status);
    } catch (err) {
      console.error('Error checking permission:', err);
    }
  };

  const requestPermission = async () => {
    setIsInitializing(true);
    setError(null);

    try {
      await pushNotificationService.initialize();
      await checkPermissionStatus();
      
      // Success - permission granted and tokens registered
    } catch (err) {
      console.error('Permission request failed:', err);
      setError(err.message || 'Failed to enable notifications');
    } finally {
      setIsInitializing(false);
    }
  };

  if (!isSupported) {
    return (
      <div className="push-permission-banner warning">
        <span className="icon">⚠️</span>
        <div className="content">
          <strong>Push notifications not supported</strong>
          <p>Your browser doesn't support push notifications.</p>
        </div>
      </div>
    );
  }

  if (permissionStatus === 'granted') {
    return (
      <div className="push-permission-banner success">
        <span className="icon">✅</span>
        <div className="content">
          <strong>Notifications enabled</strong>
          <p>You'll receive updates about your bookings and messages.</p>
        </div>
      </div>
    );
  }

  if (permissionStatus === 'denied') {
    return (
      <div className="push-permission-banner error">
        <span className="icon">🔕</span>
        <div className="content">
          <strong>Notifications blocked</strong>
          <p>Enable notifications in your browser settings to receive updates.</p>
        </div>
      </div>
    );
  }

  return (
    <div className="push-permission-banner">
      <span className="icon">🔔</span>
      <div className="content">
        <strong>Enable notifications?</strong>
        <p>Get instant updates about your bookings, messages, and more.</p>
      </div>
      <button 
        className="enable-button"
        onClick={requestPermission}
        disabled={isInitializing}
      >
        {isInitializing ? 'Enabling...' : 'Enable Notifications'}
      </button>
      
      {error && (
        <div className="error-message">
          {error}
        </div>
      )}
    </div>
  );
};

export default PushNotificationPermission;
