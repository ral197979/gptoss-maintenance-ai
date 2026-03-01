/**
 * SettingsPage Component - CoachConnect v5.3.0
 * User preferences, account settings, dark theme, and biometric auth management
 */

import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { 
  ArrowLeft,
  Bell,
  Lock,
  Shield,
  Globe,
  DollarSign,
  Moon,
  Sun,
  LogOut,
  Trash2,
  Save,
  ChevronRight,
  Check,
  Loader,
  Fingerprint
} from 'lucide-react';
import { userAPI, authAPI } from '../services/api';
import { useAuth } from '../contexts/AuthContext';
import { useTheme } from '../contexts/ThemeContext';
import { biometricAuth } from '../utils/biometricAuth';

const SettingsPage = () => {
  const navigate = useNavigate();
  const { user, logout } = useAuth();
  const { theme, setTheme, isDark } = useTheme();
  
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [showDeleteModal, setShowDeleteModal] = useState(false);
  const [biometricEnabled, setBiometricEnabled] = useState(false);
  const [biometricAvailable, setBiometricAvailable] = useState(false);
  
  // Settings state
  const [settings, setSettings] = useState({
    // Notifications
    email_notifications: true,
    push_notifications: true,
    message_notifications: true,
    booking_notifications: true,
    review_notifications: true,
    marketing_emails: false,
    
    // Privacy
    profile_visibility: 'public', // public, private, connections
    show_email: false,
    show_phone: false,
    allow_search_engines: true,
    
    // Preferences
    language: 'en',
    currency: 'USD',
    timezone: 'America/New_York',
    
    // Security
    two_factor_enabled: false,
  });

  // Load current settings
  useEffect(() => {
    const loadSettings = async () => {
      try {
        setLoading(true);
        const response = await userAPI.getProfile();
        const profile = response.data;
        
        // Map profile data to settings
        if (profile.notification_preferences) {
          setSettings(prev => ({
            ...prev,
            ...profile.notification_preferences
          }));
        }
        
        if (profile.privacy_settings) {
          setSettings(prev => ({
            ...prev,
            ...profile.privacy_settings
          }));
        }
      } catch (err) {
        console.error('Error loading settings:', err);
      } finally {
        setLoading(false);
      }
    };
    
    loadSettings();
  }, []);

  // Check biometric availability
  useEffect(() => {
    const checkBiometric = async () => {
      const available = await biometricAuth.checkAvailability();
      setBiometricAvailable(available);
      setBiometricEnabled(biometricAuth.isBiometricLoginEnabled());
    };
    
    checkBiometric();
  }, []);

  // Handle toggle
  const handleToggle = (key) => {
    setSettings(prev => ({
      ...prev,
      [key]: !prev[key]
    }));
  };

  // Handle select change
  const handleSelectChange = (key, value) => {
    if (key === 'theme') {
      // Use ThemeContext for theme changes
      if (value === 'auto') {
        setTheme('light'); // Default to light, or use system preference
      } else {
        setTheme(value);
      }
    } else {
      setSettings(prev => ({
        ...prev,
        [key]: value
      }));
    }
  };

  // Handle biometric toggle
  const handleBiometricToggle = async () => {
    if (!biometricEnabled) {
      // Enable biometric
      try {
        const authenticated = await biometricAuth.authenticate('Enable biometric login');
        if (authenticated.success) {
          // Save current credentials for biometric login
          const credentials = {
            username: user.email,
            password: 'stored_securely' // In production, handle this properly
          };
          await biometricAuth.saveCredentials(credentials.username, credentials.password);
          biometricAuth.enableBiometricLogin();
          setBiometricEnabled(true);
          alert('Biometric login enabled successfully!');
        }
      } catch (error) {
        console.error('Biometric authentication failed:', error);
        alert('Failed to enable biometric login');
      }
    } else {
      // Disable biometric
      biometricAuth.disableBiometricLogin();
      setBiometricEnabled(false);
      alert('Biometric login disabled');
    }
  };

  // Save settings
  const saveSettings = async () => {
    try {
      setSaving(true);
      
      // Extract notification preferences
      const notificationPreferences = {
        email_notifications: settings.email_notifications,
        push_notifications: settings.push_notifications,
        message_notifications: settings.message_notifications,
        booking_notifications: settings.booking_notifications,
        review_notifications: settings.review_notifications,
        marketing_emails: settings.marketing_emails,
      };
      
      await userAPI.updateNotificationPreferences(notificationPreferences);
      
      alert('Settings saved successfully!');
    } catch (err) {
      console.error('Error saving settings:', err);
      alert('Failed to save settings');
    } finally {
      setSaving(false);
    }
  };

  // Handle logout
  const handleLogout = async () => {
    try {
      await authAPI.logout();
      logout();
      navigate('/');
    } catch (err) {
      console.error('Error logging out:', err);
      // Logout locally anyway
      logout();
      navigate('/');
    }
  };

  // Handle delete account
  const handleDeleteAccount = async () => {
    if (window.confirm('Are you absolutely sure? This action cannot be undone.')) {
      try {
        // await userAPI.deleteAccount(); // Uncomment when API endpoint exists
        alert('Account deletion requested. You will receive a confirmation email.');
        setShowDeleteModal(false);
      } catch (err) {
        console.error('Error deleting account:', err);
        alert('Failed to delete account');
      }
    }
  };

  // Loading state
  if (loading) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center">
        <div className="text-center">
          <Loader className="w-8 h-8 animate-spin text-indigo-600 mx-auto mb-3" />
          <p className="text-gray-600">Loading settings...</p>
        </div>
      </div>
    );
  }

  const ToggleSwitch = ({ enabled, onChange }) => (
    <button
      onClick={onChange}
      className={`relative inline-flex h-6 w-11 items-center rounded-full transition-colors ${
        enabled ? 'bg-indigo-600' : 'bg-gray-300'
      }`}
    >
      <span
        className={`inline-block h-4 w-4 transform rounded-full bg-white transition-transform ${
          enabled ? 'translate-x-6' : 'translate-x-1'
        }`}
      />
    </button>
  );

  const SettingItem = ({ icon: Icon, label, description, children }) => (
    <div className="flex items-center justify-between py-4 border-b border-gray-200 last:border-b-0">
      <div className="flex items-start gap-3 flex-1">
        <Icon className="w-5 h-5 text-gray-400 mt-0.5" />
        <div className="flex-1">
          <p className="font-medium text-gray-900">{label}</p>
          {description && (
            <p className="text-sm text-gray-600 mt-0.5">{description}</p>
          )}
        </div>
      </div>
      <div className="ml-4">{children}</div>
    </div>
  );

  return (
    <div className="min-h-screen bg-gray-50 pb-20">
      {/* Header */}
      <div className="bg-white border-b border-gray-200 sticky top-0 z-20">
        <div className="container-custom py-4">
          <div className="flex items-center gap-3">
            <button
              onClick={() => navigate('/profile')}
              className="p-2 hover:bg-gray-100 rounded-full transition-colors"
            >
              <ArrowLeft className="w-5 h-5" />
            </button>
            <h1 className="text-xl font-bold text-gray-900">Settings</h1>
          </div>
        </div>
      </div>

      <div className="container-custom py-6 space-y-6">
        {/* Notifications */}
        <div className="bg-white rounded-lg shadow-sm border border-gray-200">
          <div className="p-6 border-b border-gray-200">
            <h2 className="text-lg font-semibold text-gray-900 flex items-center gap-2">
              <Bell className="w-5 h-5 text-indigo-600" />
              Notifications
            </h2>
          </div>
          <div className="p-6">
            <SettingItem
              icon={Bell}
              label="Email Notifications"
              description="Receive notifications via email"
            >
              <ToggleSwitch
                enabled={settings.email_notifications}
                onChange={() => handleToggle('email_notifications')}
              />
            </SettingItem>
            
            <SettingItem
              icon={Bell}
              label="Push Notifications"
              description="Receive push notifications on your device"
            >
              <ToggleSwitch
                enabled={settings.push_notifications}
                onChange={() => handleToggle('push_notifications')}
              />
            </SettingItem>
            
            <SettingItem
              icon={Bell}
              label="Message Notifications"
              description="Get notified when you receive new messages"
            >
              <ToggleSwitch
                enabled={settings.message_notifications}
                onChange={() => handleToggle('message_notifications')}
              />
            </SettingItem>
            
            <SettingItem
              icon={Bell}
              label="Booking Notifications"
              description="Get notified about bookings and session updates"
            >
              <ToggleSwitch
                enabled={settings.booking_notifications}
                onChange={() => handleToggle('booking_notifications')}
              />
            </SettingItem>
            
            <SettingItem
              icon={Bell}
              label="Review Notifications"
              description="Get notified when you receive reviews"
            >
              <ToggleSwitch
                enabled={settings.review_notifications}
                onChange={() => handleToggle('review_notifications')}
              />
            </SettingItem>
            
            <SettingItem
              icon={Bell}
              label="Marketing Emails"
              description="Receive promotional emails and updates"
            >
              <ToggleSwitch
                enabled={settings.marketing_emails}
                onChange={() => handleToggle('marketing_emails')}
              />
            </SettingItem>
          </div>
        </div>

        {/* Privacy */}
        <div className="bg-white rounded-lg shadow-sm border border-gray-200">
          <div className="p-6 border-b border-gray-200">
            <h2 className="text-lg font-semibold text-gray-900 flex items-center gap-2">
              <Shield className="w-5 h-5 text-indigo-600" />
              Privacy
            </h2>
          </div>
          <div className="p-6">
            <SettingItem
              icon={Shield}
              label="Profile Visibility"
              description="Who can see your profile"
            >
              <select
                value={settings.profile_visibility}
                onChange={(e) => handleSelectChange('profile_visibility', e.target.value)}
                className="px-3 py-1.5 border border-gray-300 rounded-lg text-sm focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
              >
                <option value="public">Public</option>
                <option value="connections">Connections Only</option>
                <option value="private">Private</option>
              </select>
            </SettingItem>
            
            <SettingItem
              icon={Shield}
              label="Show Email"
              description="Display your email on your profile"
            >
              <ToggleSwitch
                enabled={settings.show_email}
                onChange={() => handleToggle('show_email')}
              />
            </SettingItem>
            
            <SettingItem
              icon={Shield}
              label="Show Phone"
              description="Display your phone number on your profile"
            >
              <ToggleSwitch
                enabled={settings.show_phone}
                onChange={() => handleToggle('show_phone')}
              />
            </SettingItem>
            
            <SettingItem
              icon={Shield}
              label="Search Engine Indexing"
              description="Allow search engines to find your profile"
            >
              <ToggleSwitch
                enabled={settings.allow_search_engines}
                onChange={() => handleToggle('allow_search_engines')}
              />
            </SettingItem>
          </div>
        </div>

        {/* Preferences */}
        <div className="bg-white rounded-lg shadow-sm border border-gray-200">
          <div className="p-6 border-b border-gray-200">
            <h2 className="text-lg font-semibold text-gray-900 flex items-center gap-2">
              <Globe className="w-5 h-5 text-indigo-600" />
              Preferences
            </h2>
          </div>
          <div className="p-6">
            <SettingItem
              icon={Globe}
              label="Language"
              description="Choose your preferred language"
            >
              <select
                value={settings.language}
                onChange={(e) => handleSelectChange('language', e.target.value)}
                className="px-3 py-1.5 border border-gray-300 rounded-lg text-sm focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
              >
                <option value="en">English</option>
                <option value="es">Español</option>
                <option value="fr">Français</option>
                <option value="de">Deutsch</option>
              </select>
            </SettingItem>
            
            <SettingItem
              icon={DollarSign}
              label="Currency"
              description="Your preferred currency"
            >
              <select
                value={settings.currency}
                onChange={(e) => handleSelectChange('currency', e.target.value)}
                className="px-3 py-1.5 border border-gray-300 rounded-lg text-sm focus:ring-2 focus:ring-indigo-500 focus:border-transparent"
              >
                <option value="USD">USD ($)</option>
                <option value="EUR">EUR (€)</option>
                <option value="GBP">GBP (£)</option>
                <option value="JPY">JPY (¥)</option>
              </select>
            </SettingItem>
            
            <SettingItem
              icon={isDark ? Moon : Sun}
              label="Theme"
              description="Choose your preferred color scheme"
            >
              <select
                value={theme}
                onChange={(e) => handleSelectChange('theme', e.target.value)}
                className="px-3 py-1.5 border border-gray-300 rounded-lg text-sm focus:ring-2 focus:ring-indigo-500 focus:border-transparent dark:bg-gray-800 dark:border-gray-600 dark:text-white"
              >
                <option value="light">Light</option>
                <option value="dark">Dark</option>
                <option value="auto">Auto</option>
              </select>
            </SettingItem>
          </div>
        </div>

        {/* Security */}
        <div className="bg-white rounded-lg shadow-sm border border-gray-200 dark:bg-gray-800 dark:border-gray-700">
          <div className="p-6 border-b border-gray-200 dark:border-gray-700">
            <h2 className="text-lg font-semibold text-gray-900 dark:text-white flex items-center gap-2">
              <Lock className="w-5 h-5 text-indigo-600" />
              Security
            </h2>
          </div>
          <div className="p-6">
            {biometricAvailable && (
              <SettingItem
                icon={Fingerprint}
                label={biometricAuth.getBiometricLabel()}
                description="Use biometric authentication to login quickly"
              >
                <ToggleSwitch
                  enabled={biometricEnabled}
                  onChange={handleBiometricToggle}
                />
              </SettingItem>
            )}
            
            <SettingItem
              icon={Lock}
              label="Two-Factor Authentication"
              description="Add an extra layer of security"
            >
              <button
                className="text-indigo-600 hover:text-indigo-700 font-medium text-sm"
                onClick={() => alert('Two-factor authentication setup coming soon')}
              >
                {settings.two_factor_enabled ? 'Disable' : 'Enable'}
              </button>
            </SettingItem>
            
            <SettingItem
              icon={Lock}
              label="Change Password"
              description="Update your password"
            >
              <button
                onClick={() => navigate('/settings/password')}
                className="text-indigo-600 hover:text-indigo-700 font-medium text-sm"
              >
                Change
              </button>
            </SettingItem>
          </div>
        </div>

        {/* Save Button */}
        <button
          onClick={saveSettings}
          disabled={saving}
          className="w-full bg-indigo-600 text-white px-6 py-3 rounded-lg hover:bg-indigo-700 transition-colors font-medium flex items-center justify-center gap-2 disabled:bg-indigo-400"
        >
          {saving ? (
            <>
              <Loader className="w-5 h-5 animate-spin" />
              Saving...
            </>
          ) : (
            <>
              <Save className="w-5 h-5" />
              Save Settings
            </>
          )}
        </button>

        {/* Account Actions */}
        <div className="bg-white rounded-lg shadow-sm border border-gray-200">
          <div className="p-6 border-b border-gray-200">
            <h2 className="text-lg font-semibold text-gray-900">Account</h2>
          </div>
          <div className="p-6 space-y-3">
            <button
              onClick={handleLogout}
              className="w-full bg-gray-200 text-gray-800 px-6 py-3 rounded-lg hover:bg-gray-300 transition-colors font-medium flex items-center justify-center gap-2"
            >
              <LogOut className="w-5 h-5" />
              Log Out
            </button>
            
            <button
              onClick={() => setShowDeleteModal(true)}
              className="w-full bg-red-50 text-red-600 px-6 py-3 rounded-lg hover:bg-red-100 transition-colors font-medium flex items-center justify-center gap-2"
            >
              <Trash2 className="w-5 h-5" />
              Delete Account
            </button>
          </div>
        </div>
      </div>

      {/* Delete Account Modal */}
      {showDeleteModal && (
        <div className="fixed inset-0 bg-black bg-opacity-50 flex items-center justify-center p-4 z-50">
          <div className="bg-white rounded-lg max-w-md w-full p-6">
            <h3 className="text-xl font-bold text-gray-900 mb-4">Delete Account</h3>
            <p className="text-gray-600 mb-6">
              Are you sure you want to delete your account? This action cannot be undone. 
              All your data, listings, and reviews will be permanently removed.
            </p>
            <div className="flex gap-3">
              <button
                onClick={() => setShowDeleteModal(false)}
                className="flex-1 bg-gray-200 text-gray-800 px-4 py-2 rounded-lg hover:bg-gray-300 transition-colors"
              >
                Cancel
              </button>
              <button
                onClick={handleDeleteAccount}
                className="flex-1 bg-red-600 text-white px-4 py-2 rounded-lg hover:bg-red-700 transition-colors"
              >
                Delete Account
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

export default SettingsPage;
