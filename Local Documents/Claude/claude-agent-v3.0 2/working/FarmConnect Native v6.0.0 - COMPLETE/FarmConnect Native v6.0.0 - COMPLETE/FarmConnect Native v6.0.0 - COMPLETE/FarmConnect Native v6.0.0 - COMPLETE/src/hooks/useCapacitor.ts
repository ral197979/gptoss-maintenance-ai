import { useEffect, useState } from 'react';
import { 
  App as CapacitorApp, 
  URLOpenListenerEvent 
} from '@capacitor/app';
import { 
  Camera, 
  CameraResultType, 
  CameraSource 
} from '@capacitor/camera';
import { 
  Geolocation, 
  Position 
} from '@capacitor/geolocation';
import { 
  Haptics, 
  ImpactStyle 
} from '@capacitor/haptics';
import { 
  PushNotifications, 
  Token, 
  PushNotificationSchema 
} from '@capacitor/push-notifications';
import { 
  StatusBar, 
  Style 
} from '@capacitor/status-bar';
import { 
  Keyboard 
} from '@capacitor/keyboard';
import { 
  Network, 
  ConnectionStatus 
} from '@capacitor/network';
import { 
  Device, 
  DeviceInfo 
} from '@capacitor/device';
import { 
  Share 
} from '@capacitor/share';
import { 
  Browser 
} from '@capacitor/browser';
import { 
  Toast 
} from '@capacitor/toast';
import { 
  Preferences 
} from '@capacitor/preferences';

// Platform Detection Hook
export const usePlatform = () => {
  const [platform, setPlatform] = useState<'ios' | 'android' | 'web'>('web');
  
  useEffect(() => {
    const checkPlatform = async () => {
      const info = await Device.getInfo();
      setPlatform(info.platform as 'ios' | 'android' | 'web');
    };
    checkPlatform();
  }, []);
  
  return platform;
};

// Device Info Hook
export const useDeviceInfo = () => {
  const [deviceInfo, setDeviceInfo] = useState<DeviceInfo | null>(null);
  
  useEffect(() => {
    const getInfo = async () => {
      const info = await Device.getInfo();
      setDeviceInfo(info);
    };
    getInfo();
  }, []);
  
  return deviceInfo;
};

// Network Status Hook
export const useNetworkStatus = () => {
  const [status, setStatus] = useState<ConnectionStatus | null>(null);
  
  useEffect(() => {
    const checkStatus = async () => {
      const currentStatus = await Network.getStatus();
      setStatus(currentStatus);
    };
    
    checkStatus();
    
    const listener = Network.addListener('networkStatusChange', (newStatus) => {
      setStatus(newStatus);
    });
    
    return () => {
      listener.remove();
    };
  }, []);
  
  return status;
};

// Camera Hook
export const useCamera = () => {
  const takePicture = async (source: CameraSource = CameraSource.Prompt) => {
    try {
      const image = await Camera.getPhoto({
        quality: 90,
        allowEditing: true,
        resultType: CameraResultType.Uri,
        source: source
      });
      
      return image;
    } catch (error) {
      console.error('Error taking picture:', error);
      throw error;
    }
  };
  
  return { takePicture };
};

// Geolocation Hook
export const useGeolocation = () => {
  const [position, setPosition] = useState<Position | null>(null);
  const [error, setError] = useState<string | null>(null);
  
  const getCurrentPosition = async () => {
    try {
      const coordinates = await Geolocation.getCurrentPosition();
      setPosition(coordinates);
      setError(null);
      return coordinates;
    } catch (err) {
      setError('Unable to get location');
      console.error('Error getting location:', err);
      throw err;
    }
  };
  
  const watchPosition = () => {
    const watchId = Geolocation.watchPosition({}, (position, err) => {
      if (err) {
        setError('Error watching position');
        console.error(err);
        return;
      }
      if (position) {
        setPosition(position);
        setError(null);
      }
    });
    
    return watchId;
  };
  
  return { position, error, getCurrentPosition, watchPosition };
};

// Haptics Hook
export const useHaptics = () => {
  const impact = async (style: ImpactStyle = ImpactStyle.Medium) => {
    try {
      await Haptics.impact({ style });
    } catch (error) {
      console.error('Haptics not available:', error);
    }
  };
  
  const vibrate = async () => {
    try {
      await Haptics.vibrate();
    } catch (error) {
      console.error('Haptics not available:', error);
    }
  };
  
  const selectionStart = async () => {
    try {
      await Haptics.selectionStart();
    } catch (error) {
      console.error('Haptics not available:', error);
    }
  };
  
  const selectionChanged = async () => {
    try {
      await Haptics.selectionChanged();
    } catch (error) {
      console.error('Haptics not available:', error);
    }
  };
  
  const selectionEnd = async () => {
    try {
      await Haptics.selectionEnd();
    } catch (error) {
      console.error('Haptics not available:', error);
    }
  };
  
  return { impact, vibrate, selectionStart, selectionChanged, selectionEnd };
};

// Push Notifications Hook
export const usePushNotifications = () => {
  const [token, setToken] = useState<string | null>(null);
  
  useEffect(() => {
    const initPushNotifications = async () => {
      // Request permission
      let permStatus = await PushNotifications.checkPermissions();
      
      if (permStatus.receive === 'prompt') {
        permStatus = await PushNotifications.requestPermissions();
      }
      
      if (permStatus.receive !== 'granted') {
        console.warn('Push notification permission not granted');
        return;
      }
      
      // Register for push notifications
      await PushNotifications.register();
      
      // Listen for registration
      PushNotifications.addListener('registration', (token: Token) => {
        setToken(token.value);
        // Token registered successfully (value not logged for security)
      });
      
      // Listen for registration errors
      PushNotifications.addListener('registrationError', (error: any) => {
        console.error('Error on registration: ' + JSON.stringify(error));
      });
      
      // Listen for push notifications
      PushNotifications.addListener(
        'pushNotificationReceived',
        (notification: PushNotificationSchema) => {
          console.log('Push notification received: ', notification);
        }
      );
      
      // Listen for notification actions
      PushNotifications.addListener(
        'pushNotificationActionPerformed',
        (notification: any) => {
          console.log('Push notification action performed', notification);
        }
      );
    };
    
    initPushNotifications();
    
    return () => {
      PushNotifications.removeAllListeners();
    };
  }, []);
  
  return { token };
};

// Status Bar Hook
export const useStatusBar = () => {
  const setStyle = async (style: Style) => {
    try {
      await StatusBar.setStyle({ style });
    } catch (error) {
      console.error('Status bar not available:', error);
    }
  };
  
  const setBackgroundColor = async (color: string) => {
    try {
      await StatusBar.setBackgroundColor({ color });
    } catch (error) {
      console.error('Status bar not available:', error);
    }
  };
  
  const hide = async () => {
    try {
      await StatusBar.hide();
    } catch (error) {
      console.error('Status bar not available:', error);
    }
  };
  
  const show = async () => {
    try {
      await StatusBar.show();
    } catch (error) {
      console.error('Status bar not available:', error);
    }
  };
  
  return { setStyle, setBackgroundColor, hide, show };
};

// Deep Linking Hook
export const useDeepLinks = (callback: (url: string) => void) => {
  useEffect(() => {
    const listener = CapacitorApp.addListener('appUrlOpen', (event: URLOpenListenerEvent) => {
      callback(event.url);
    });
    
    return () => {
      listener.remove();
    };
  }, [callback]);
};

// App State Hook
export const useAppState = () => {
  const [isActive, setIsActive] = useState(true);
  
  useEffect(() => {
    const stateListener = CapacitorApp.addListener('appStateChange', ({ isActive }) => {
      setIsActive(isActive);
    });
    
    return () => {
      stateListener.remove();
    };
  }, []);
  
  return { isActive };
};

// Share Hook
export const useShare = () => {
  const share = async (options: {
    title?: string;
    text?: string;
    url?: string;
    dialogTitle?: string;
  }) => {
    try {
      await Share.share(options);
    } catch (error) {
      console.error('Error sharing:', error);
      throw error;
    }
  };
  
  return { share };
};

// Browser Hook
export const useBrowser = () => {
  const open = async (url: string) => {
    try {
      await Browser.open({ url });
    } catch (error) {
      console.error('Error opening browser:', error);
      throw error;
    }
  };
  
  const close = async () => {
    try {
      await Browser.close();
    } catch (error) {
      console.error('Error closing browser:', error);
    }
  };
  
  return { open, close };
};

// Toast Hook
export const useToast = () => {
  const show = async (text: string, duration: 'short' | 'long' = 'short') => {
    try {
      await Toast.show({
        text,
        duration: duration
      });
    } catch (error) {
      console.error('Error showing toast:', error);
    }
  };
  
  return { show };
};

// Preferences (Storage) Hook
export const usePreferences = () => {
  const set = async (key: string, value: string) => {
    try {
      await Preferences.set({ key, value });
    } catch (error) {
      console.error('Error setting preference:', error);
    }
  };
  
  const get = async (key: string): Promise<string | null> => {
    try {
      const { value } = await Preferences.get({ key });
      return value;
    } catch (error) {
      console.error('Error getting preference:', error);
      return null;
    }
  };
  
  const remove = async (key: string) => {
    try {
      await Preferences.remove({ key });
    } catch (error) {
      console.error('Error removing preference:', error);
    }
  };
  
  const clear = async () => {
    try {
      await Preferences.clear();
    } catch (error) {
      console.error('Error clearing preferences:', error);
    }
  };
  
  return { set, get, remove, clear };
};

// Keyboard Hook
export const useKeyboard = () => {
  const [isOpen, setIsOpen] = useState(false);
  
  useEffect(() => {
    const showListener = Keyboard.addListener('keyboardWillShow', () => {
      setIsOpen(true);
    });
    
    const hideListener = Keyboard.addListener('keyboardWillHide', () => {
      setIsOpen(false);
    });
    
    return () => {
      showListener.remove();
      hideListener.remove();
    };
  }, []);
  
  const hide = async () => {
    try {
      await Keyboard.hide();
    } catch (error) {
      console.error('Error hiding keyboard:', error);
    }
  };
  
  return { isOpen, hide };
};

// Export all hooks
export {
  CapacitorApp,
  Camera,
  Geolocation,
  Haptics,
  PushNotifications,
  StatusBar,
  Keyboard,
  Network,
  Device,
  Share,
  Browser,
  Toast,
  Preferences
};
