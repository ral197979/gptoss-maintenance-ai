import { Capacitor } from '@capacitor/core';
import { Preferences } from '@capacitor/preferences';

/**
 * Unified storage:
 * - Native (Capacitor): Preferences (avoids browser eviction issues)
 * - Web: localStorage
 */
const isNative = () => Capacitor.isNativePlatform();

export const storage = {
  async get(key) {
    if (isNative()) {
      const { value } = await Preferences.get({ key });
      return value ?? null;
    }
    return window.localStorage.getItem(key);
  },
  async set(key, value) {
    if (isNative()) {
      await Preferences.set({ key, value: value ?? '' });
      return;
    }
    window.localStorage.setItem(key, value);
  },
  async remove(key) {
    if (isNative()) {
      await Preferences.remove({ key });
      return;
    }
    window.localStorage.removeItem(key);
  }
};
