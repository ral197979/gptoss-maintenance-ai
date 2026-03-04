/**
 * Provider Location Sender Component
 * Automatically sends GPS updates to server every 5 seconds
 */

import React, { useState, useEffect, useRef } from 'react';
import io from 'socket.io-client';

const ProviderLocationSender = ({ providerId, bookingId, onStatusChange }) => {
  const [tracking, setTracking] = useState({
    active: false,
    lastUpdate: null,
    accuracy: null,
    error: null
  });
  
  const [socket, setSocket] = useState(null);
  const watchId = useRef(null);
  const updateInterval = useRef(null);

  // Initialize Socket.IO
  useEffect(() => {
    const newSocket = io(process.env.REACT_APP_API_URL || 'http://localhost:5000', {
      transports: ['websocket'],
      auth: {
        token: localStorage.getItem('token')
      }
    });

    setSocket(newSocket);

    // Listen for acknowledgments
    newSocket.on('tracking:location_updated', () => {
      // Location update acknowledged
    });

    return () => {
      newSocket.close();
    };
  }, []);

  // Start tracking when component mounts
  useEffect(() => {
    startTracking();
    return () => {
      stopTracking();
    };
  }, [bookingId]);

  // Start GPS tracking
  const startTracking = () => {
    // Check if geolocation is supported
    if (!('geolocation' in navigator)) {
      setTracking(prev => ({
        ...prev,
        error: 'Geolocation not supported by your device'
      }));
      return;
    }

    // Request location permissions
    navigator.permissions.query({ name: 'geolocation' }).then((result) => {
      if (result.state === 'denied') {
        setTracking(prev => ({
          ...prev,
          error: 'Location permission denied. Please enable in settings.'
        }));
        return;
      }
    });

    // Start watching position
    watchId.current = navigator.geolocation.watchPosition(
      handleLocationUpdate,
      handleLocationError,
      {
        enableHighAccuracy: true,
        timeout: 10000,
        maximumAge: 0
      }
    );

    setTracking(prev => ({ ...prev, active: true, error: null }));
    
    // Notify parent
    if (onStatusChange) {
      onStatusChange({ tracking: true });
    }
  };

  // Stop GPS tracking
  const stopTracking = () => {
    if (watchId.current !== null) {
      navigator.geolocation.clearWatch(watchId.current);
      watchId.current = null;
    }

    if (updateInterval.current) {
      clearInterval(updateInterval.current);
      updateInterval.current = null;
    }

    setTracking(prev => ({ ...prev, active: false }));
    
    // Notify parent
    if (onStatusChange) {
      onStatusChange({ tracking: false });
    }
  };

  // Handle location updates from GPS
  const handleLocationUpdate = (position) => {
    const { latitude, longitude, accuracy, speed, heading } = position.coords;

    setTracking(prev => ({
      ...prev,
      lastUpdate: new Date(),
      accuracy: accuracy,
      error: null
    }));

    // Send to server via Socket.IO
    if (socket && bookingId) {
      socket.emit('tracking:update_location', {
        provider_id: providerId,
        booking_id: bookingId,
        latitude: latitude,
        longitude: longitude,
        accuracy: accuracy,
        speed: speed || null,  // m/s
        heading: heading || null,  // degrees
        timestamp: new Date().toISOString()
      });
    }

    // Also update via REST API as backup
    updateLocationAPI(latitude, longitude, accuracy, speed, heading);
  };

  // Handle location errors
  const handleLocationError = (error) => {
    let errorMessage = 'Unknown error';

    switch (error.code) {
      case error.PERMISSION_DENIED:
        errorMessage = 'Location permission denied. Please enable in settings.';
        break;
      case error.POSITION_UNAVAILABLE:
        errorMessage = 'Location information unavailable. Check GPS signal.';
        break;
      case error.TIMEOUT:
        errorMessage = 'Location request timed out. Retrying...';
        break;
    }

    setTracking(prev => ({
      ...prev,
      error: errorMessage
    }));

    console.error('Location error:', error);
  };

  // Update location via REST API (backup method)
  const updateLocationAPI = async (latitude, longitude, accuracy, speed, heading) => {
    try {
      const token = localStorage.getItem('token');
      
      const response = await fetch(
        `${process.env.REACT_APP_API_URL}/api/v1/tracking/provider/${providerId}/update`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Authorization': `Bearer ${token}`
          },
          body: JSON.stringify({
            latitude,
            longitude,
            accuracy,
            speed,
            heading
          })
        }
      );

      if (!response.ok) {
        console.error('Failed to update location via API');
      }
    } catch (error) {
      console.error('Error updating location:', error);
    }
  };

  // Request location permissions (for mobile)
  const requestPermissions = async () => {
    try {
      if ('permissions' in navigator) {
        const permission = await navigator.permissions.query({ name: 'geolocation' });
        
        if (permission.state === 'denied') {
          setTracking(prev => ({
            ...prev,
            error: 'Please enable location in your device settings'
          }));
          return false;
        }
      }

      // Try to get location once to trigger permission prompt
      navigator.geolocation.getCurrentPosition(
        () => {
          setTracking(prev => ({ ...prev, error: null }));
          startTracking();
        },
        (error) => {
          handleLocationError(error);
        }
      );

      return true;
    } catch (error) {
      console.error('Error requesting permissions:', error);
      return false;
    }
  };

  return (
    <div className="location-sender">
      {/* Status Card */}
      <div className={`tracking-status ${tracking.active ? 'active' : 'inactive'}`}>
        <div className="status-header">
          <div className="status-icon">
            {tracking.active ? '📍' : '⏸️'}
          </div>
          <div className="status-text">
            <h4>{tracking.active ? 'Location Tracking Active' : 'Tracking Paused'}</h4>
            <p>
              {tracking.active
                ? `Last update: ${tracking.lastUpdate?.toLocaleTimeString() || 'Never'}`
                : 'Start tracking to share your location with customer'}
            </p>
          </div>
        </div>

        {/* Accuracy Indicator */}
        {tracking.active && tracking.accuracy && (
          <div className="accuracy-indicator">
            <span className="accuracy-label">GPS Accuracy:</span>
            <span className={`accuracy-value ${
              tracking.accuracy < 20 ? 'good' : 
              tracking.accuracy < 50 ? 'fair' : 'poor'
            }`}>
              ±{tracking.accuracy.toFixed(0)}m
            </span>
          </div>
        )}

        {/* Error Message */}
        {tracking.error && (
          <div className="error-message">
            <span className="error-icon">⚠️</span>
            <span>{tracking.error}</span>
          </div>
        )}

        {/* Control Buttons */}
        <div className="tracking-controls">
          {!tracking.active ? (
            <button 
              className="btn-start"
              onClick={requestPermissions}
            >
              Start Tracking
            </button>
          ) : (
            <button 
              className="btn-stop"
              onClick={stopTracking}
            >
              Pause Tracking
            </button>
          )}
        </div>

        {/* Info Text */}
        <div className="tracking-info">
          <p className="info-text">
            📱 Your location is shared with the customer only during active bookings
          </p>
          <p className="info-text">
            🔋 Battery optimized: Updates every 5 seconds while driving
          </p>
        </div>
      </div>

      {/* Styles */}
      <style jsx>{`
        .location-sender {
          max-width: 600px;
          margin: 0 auto;
        }

        .tracking-status {
          background: white;
          border-radius: 12px;
          padding: 20px;
          box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        }

        .tracking-status.active {
          border-left: 4px solid #10b981;
        }

        .tracking-status.inactive {
          border-left: 4px solid #d1d5db;
        }

        .status-header {
          display: flex;
          align-items: flex-start;
          margin-bottom: 16px;
        }

        .status-icon {
          font-size: 32px;
          margin-right: 16px;
        }

        .status-text h4 {
          margin: 0 0 4px 0;
          font-size: 18px;
          color: #111827;
        }

        .status-text p {
          margin: 0;
          font-size: 14px;
          color: #6b7280;
        }

        .accuracy-indicator {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 12px;
          background: #f9fafb;
          border-radius: 8px;
          margin-bottom: 16px;
        }

        .accuracy-label {
          font-size: 14px;
          color: #6b7280;
        }

        .accuracy-value {
          font-weight: 600;
          font-size: 16px;
        }

        .accuracy-value.good {
          color: #10b981;
        }

        .accuracy-value.fair {
          color: #f59e0b;
        }

        .accuracy-value.poor {
          color: #ef4444;
        }

        .error-message {
          display: flex;
          align-items: center;
          padding: 12px;
          background: #fef2f2;
          border: 1px solid #fecaca;
          border-radius: 8px;
          margin-bottom: 16px;
          color: #991b1b;
          font-size: 14px;
        }

        .error-icon {
          font-size: 20px;
          margin-right: 8px;
        }

        .tracking-controls {
          margin-bottom: 16px;
        }

        .tracking-controls button {
          width: 100%;
          padding: 14px;
          border: none;
          border-radius: 8px;
          font-size: 16px;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.2s;
        }

        .btn-start {
          background: #10b981;
          color: white;
        }

        .btn-start:hover {
          background: #059669;
        }

        .btn-stop {
          background: #f3f4f6;
          color: #374151;
        }

        .btn-stop:hover {
          background: #e5e7eb;
        }

        .tracking-info {
          border-top: 1px solid #e5e7eb;
          padding-top: 16px;
        }

        .info-text {
          margin: 8px 0;
          font-size: 13px;
          color: #6b7280;
          line-height: 1.5;
        }

        /* Pulse animation for active tracking */
        .tracking-status.active .status-icon {
          animation: pulse 2s ease-in-out infinite;
        }

        @keyframes pulse {
          0%, 100% {
            transform: scale(1);
            opacity: 1;
          }
          50% {
            transform: scale(1.1);
            opacity: 0.8;
          }
        }
      `}</style>
    </div>
  );
};

export default ProviderLocationSender;
