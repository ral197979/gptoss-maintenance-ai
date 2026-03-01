/**
 * BiometricAuth Utility - CoachConnect v5.3.0+
 * Face ID / Touch ID / Fingerprint authentication (Capacitor native),
 * with graceful no-op fallback on web.
 */
import { Capacitor } from '@capacitor/core';
import { NativeBiometric } from '@capgo/capacitor-native-biometric';

class BiometricAuth {
  constructor() {
    this.isAvailable = false;
    this.biometryType = null;
    this.ready = this.init();
  }

  async init() {
    if (!Capacitor.isNativePlatform()) return;
    try {
      const result = await NativeBiometric.isAvailable();
      this.isAvailable = !!result?.isAvailable;
      this.biometryType = result?.biometryType || null;
    } catch (e) {
      this.isAvailable = false;
      this.biometryType = null;
    }
  }

  async checkAvailability() {
    await this.ready;
    return this.isAvailable;
  }

  async authenticate(reason = 'Authenticate to continue') {
    await this.ready;
    if (!this.isAvailable || !Capacitor.isNativePlatform()) return false;
    try {
      await NativeBiometric.verifyIdentity({
        reason,
        title: 'CoachConnect',
        subtitle: '',
        description: reason
      });
      return true;
    } catch (e) {
      return false;
    }
  }
}

export const biometricAuth = new BiometricAuth();
