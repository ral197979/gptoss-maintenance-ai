/**
 * i18n Configuration - CoachConnect v5.8.0
 * Setup for internationalization with react-i18next
 */

import i18n from 'i18next';
import { initReactI18next } from 'react-i18next';
import LanguageDetector from 'i18next-browser-languagedetector';

// Import translations
import enCommon from './locales/en/common.json';
import enPages from './locales/en/pages.json';
import enAuth from './locales/en/auth.json';

import esCommon from './locales/es/common.json';
import esPages from './locales/es/pages.json';
import esAuth from './locales/es/auth.json';

// Configure resources
const resources = {
  en: {
    common: enCommon,
    pages: enPages,
    auth: enAuth
  },
  es: {
    common: esCommon,
    pages: esPages,
    auth: esAuth
  }
};

// Initialize i18n
i18n
  .use(LanguageDetector) // Detects user language
  .use(initReactI18next) // Passes i18n down to react-i18next
  .init({
    resources,
    
    // Default language
    fallbackLng: 'en',
    
    // Default namespace
    defaultNS: 'common',
    
    // Namespaces
    ns: ['common', 'pages', 'auth'],
    
    // Language detection options
    detection: {
      // Order of detection
      order: ['localStorage', 'navigator', 'htmlTag'],
      
      // Cache user language
      caches: ['localStorage'],
      
      // LocalStorage key
      lookupLocalStorage: 'coachconnect_language'
    },
    
    // Interpolation options
    interpolation: {
      escapeValue: false // React already escapes by default
    },
    
    // React options
    react: {
      useSuspense: true
    },
    
    // Debug mode (disable in production)
    debug: process.env.NODE_ENV === 'development'
  });

// Export configured i18n instance
export default i18n;

// Export supported languages
export const supportedLanguages = [
  {
    code: 'en',
    name: 'English',
    nativeName: 'English',
  },
  {
    code: 'es',
    name: 'Spanish',
    nativeName: 'Español',
  }
];

// Helper to get current language
export const getCurrentLanguage = () => {
  return i18n.language || 'en';
};

// Helper to change language
export const changeLanguage = async (languageCode) => {
  try {
    await i18n.changeLanguage(languageCode);
    
    // Update HTML lang attribute
    document.documentElement.lang = languageCode;
    
    // Update HTML dir attribute for RTL languages
    const isRTL = ['ar', 'he', 'fa', 'ur'].includes(languageCode);
    document.documentElement.dir = isRTL ? 'rtl' : 'ltr';
    
    return true;
  } catch (error) {
    // Language change failed silently
    return false;
  }
};

// Helper to get language info
export const getLanguageInfo = (code) => {
  return supportedLanguages.find(lang => lang.code === code) || supportedLanguages[0];
};

// Helper to format date in current language
export const formatDate = (date, options = {}) => {
  const locale = getCurrentLanguage();
  const defaultOptions = {
    year: 'numeric',
    month: 'long',
    day: 'numeric',
    ...options
  };
  
  return new Intl.DateTimeFormat(locale, defaultOptions).format(new Date(date));
};

// Helper to format currency in current language
export const formatCurrency = (amount, currency = 'USD') => {
  const locale = getCurrentLanguage();
  
  return new Intl.NumberFormat(locale, {
    style: 'currency',
    currency: currency
  }).format(amount);
};

// Helper to format number in current language
export const formatNumber = (number, options = {}) => {
  const locale = getCurrentLanguage();
  
  return new Intl.NumberFormat(locale, options).format(number);
};

// Helper to format relative time
export const formatRelativeTime = (date) => {
  const locale = getCurrentLanguage();
  const rtf = new Intl.RelativeTimeFormat(locale, { numeric: 'auto' });
  
  const now = new Date();
  const past = new Date(date);
  const diffInSeconds = Math.floor((past - now) / 1000);
  
  const units = [
    { unit: 'year', seconds: 31536000 },
    { unit: 'month', seconds: 2592000 },
    { unit: 'week', seconds: 604800 },
    { unit: 'day', seconds: 86400 },
    { unit: 'hour', seconds: 3600 },
    { unit: 'minute', seconds: 60 },
    { unit: 'second', seconds: 1 }
  ];
  
  for (const { unit, seconds } of units) {
    if (Math.abs(diffInSeconds) >= seconds) {
      const value = Math.floor(diffInSeconds / seconds);
      return rtf.format(value, unit);
    }
  }
  
  return rtf.format(0, 'second');
};
