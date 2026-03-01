/**
 * Push Notification Service
 * Handles device token registration and push notification setup
 */

import { Capacitor } from '@capacitor/core';
import { PushNotifications } from '@capacitor/push-notifications';
import api from '../api';

class PushNotificationService {
  constructor() {
    this.deviceToken = null;
    this.platform = this.getPlatform();
  }

  /**
   * Get current platform
   */
  getPlatform() {
    if (Capacitor.isNativePlatform()) {
      return Capacitor.getPlatform(); // 'ios' or 'android'
    }
    return 'web';
  }

  /**
   * Initialize push notifications
   */
  async initialize() {
    try {
      // Initialize push notifications based on platform
      if (this.platform === 'web') {
        return await this.initializeWebPush();
      } else {
        return await this.initializeNativePush();
      }
    } catch (error) {
      throw error;
    }
  }

  /**
   * Initialize native push (iOS/Android)
   */
  async initializeNativePush() {
    // Request permission
    const permissionStatus = await PushNotifications.requestPermissions();
    
    if (permissionStatus.receive !== 'granted') {
      throw new Error('Push notification permission denied');
    }

    // Register with APNs/FCM
    await PushNotifications.register();

    // Listen for registration
    PushNotifications.addListener('registration', async (token) => {
      this.deviceToken = token.value;
      
      // Send token to backend
      await this.registerToken(token.value, this.platform);
    });

    // Listen for registration errors
    PushNotifications.addListener('registrationError', () => {
      // Registration error handled silently
    });

    // Listen for push notifications
    PushNotifications.addListener('pushNotificationReceived', (notification) => {
      this.onNotificationReceived(notification);
    });

    // Listen for notification tap
    PushNotifications.addListener('pushNotificationActionPerformed', (notification) => {
      this.onNotificationTapped(notification);
    });
  }

  /**
   * Initialize web push (using service worker)
   */
  async initializeWebPush() {
    if (!('serviceWorker' in navigator)) {
      throw new Error('Service workers not supported');
    }

    if (!('PushManager' in window)) {
      throw new Error('Push notifications not supported');
    }

    // Request permission
    const permission = await Notification.requestPermission();
    
    if (permission !== 'granted') {
      throw new Error('Notification permission denied');
    }

    // Register service worker
    const registration = await navigator.serviceWorker.register('/firebase-messaging-sw.js');

    // Get VAPID public key from environment
    const vapidPublicKey = process.env.REACT_APP_VAPID_PUBLIC_KEY;
    
    if (!vapidPublicKey) {
      return;
    }

    // Subscribe to push
    const subscription = await registration.pushManager.subscribe({
      userVisibleOnly: true,
      applicationServerKey: this.urlBase64ToUint8Array(vapidPublicKey)
    });

    // Send subscription to backend
    const token = JSON.stringify(subscription);
    this.deviceToken = token;
    await this.registerToken(token, 'web');

    return subscription;
  }

  /**
   * Register device token with backend
   */
  async registerToken(token, platform, deviceInfo = {}) {
    try {
      const response = await api.post('/push/register', {
        token,
        platform,
        device_info: {
          ...deviceInfo,
          user_agent: navigator.userAgent,
          screen_size: `${window.screen.width}x${window.screen.height}`,
          timezone: Intl.DateTimeFormat().resolvedOptions().timeZone
        }
      });

      return response.data;
    } catch (error) {
      throw error;
    }
  }

  /**
   * Handle incoming notification (foreground)
   */
  onNotificationReceived(notification) {
    // Show notification UI or update badge
    
    // Dispatch custom event for app to handle
    window.dispatchEvent(new CustomEvent('pushNotificationReceived', {
      detail: notification
    }));
  }

  /**
   * Handle notification tap
   */
  onNotificationTapped(notification) {
    // Navigate to relevant screen or handle action
    window.dispatchEvent(new CustomEvent('pushNotificationTapped', {
      detail: notification
    }));
  }

  /**
   * Unregister push notifications
   */
  async unregister() {
    if (this.platform === 'web') {
      const registration = await navigator.serviceWorker.ready;
      const subscription = await registration.pushManager.getSubscription();
      
      if (subscription) {
        await subscription.unsubscribe();
      }
    } else {
      // Native unregister
      await PushNotifications.removeAllListeners();
    }

    this.deviceToken = null;
  }

  /**
   * Check if push notifications are supported
   */
  isSupported() {
    if (this.platform === 'web') {
      return 'serviceWorker' in navigator && 'PushManager' in window;
    }
    return true; // Native always supported
  }

  /**
   * Check current permission status
   */
  async getPermissionStatus() {
    if (this.platform === 'web') {
      return Notification.permission;
    } else {
      const status = await PushNotifications.checkPermissions();
      return status.receive;
    }
  }

  /**
   * Convert VAPID key from base64 to Uint8Array
   */
  urlBase64ToUint8Array(base64String) {
    const padding = '='.repeat((4 - base64String.length % 4) % 4);
    const base64 = (base64String + padding)
      .replace(/\-/g, '+')
      .replace(/_/g, '/');

    const rawData = window.atob(base64);
    const outputArray = new Uint8Array(rawData.length);

    for (let i = 0; i < rawData.length; ++i) {
      outputArray[i] = rawData.charCodeAt(i);
    }
    return outputArray;
  }
}

// Export singleton instance
const pushNotificationService = new PushNotificationService();
export default pushNotificationService;
