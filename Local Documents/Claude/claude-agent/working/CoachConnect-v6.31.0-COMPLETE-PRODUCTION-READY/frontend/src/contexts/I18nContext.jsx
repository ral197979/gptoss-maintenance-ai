import React, { createContext, useContext, useState, useEffect } from 'react';
import api from '../services/api';

const I18nContext = createContext();

export const useI18n = () => {
  const context = useContext(I18nContext);
  if (!context) {
    throw new Error('useI18n must be used within I18nProvider');
  }
  return context;
};

export const I18nProvider = ({ children }) => {
  const [currentLanguage, setCurrentLanguage] = useState('en');
  const [languages, setLanguages] = useState([]);
  const [translations, setTranslations] = useState({});
  const [isRTL, setIsRTL] = useState(false);
  const [loading, setLoading] = useState(true);

  // Load available languages
  useEffect(() => {
    const fetchLanguages = async () => {
      try {
        const response = await api.get('/language/languages');
        if (response.data.success) {
          setLanguages(response.data.languages);
        }
      } catch (error) {
        console.error('Error fetching languages:', error);
      }
    };

    fetchLanguages();
  }, []);

  // Load translations for current language
  useEffect(() => {
    const fetchTranslations = async () => {
      setLoading(true);
      try {
        const response = await api.get('/language/translations', {
          params: { language: currentLanguage }
        });
        
        if (response.data.success) {
          setTranslations(response.data.translations);
          
          // Check if language is RTL
          const lang = languages.find(l => l.code === currentLanguage);
          setIsRTL(lang?.is_rtl || false);
          
          // Update document direction
          document.documentElement.dir = lang?.is_rtl ? 'rtl' : 'ltr';
          document.documentElement.lang = currentLanguage;
        }
      } catch (error) {
        console.error('Error fetching translations:', error);
      } finally {
        setLoading(false);
      }
    };

    if (currentLanguage) {
      fetchTranslations();
    }
  }, [currentLanguage, languages]);

  // Load user's language preference on mount
  useEffect(() => {
    const loadUserPreference = async () => {
      try {
        const token = localStorage.getItem('token');
        if (token) {
          const response = await api.get('/language/user-preference');
          if (response.data.success) {
            setCurrentLanguage(response.data.language_code);
          }
        } else {
          // Use browser language or default
          const browserLang = navigator.language.split('-')[0];
          setCurrentLanguage(browserLang || 'en');
        }
      } catch (error) {
        console.error('Error loading language preference:', error);
        setCurrentLanguage('en');
      }
    };

    loadUserPreference();
  }, []);

  const t = (key, defaultValue = key) => {
    return translations[key] || defaultValue;
  };

  const changeLanguage = async (languageCode) => {
    setCurrentLanguage(languageCode);
    
    // Save preference if user is logged in
    try {
      const token = localStorage.getItem('token');
      if (token) {
        await api.post('/language/user-preference', {
          language_code: languageCode
        });
      } else {
        // Store in localStorage for non-authenticated users
        localStorage.setItem('preferredLanguage', languageCode);
      }
    } catch (error) {
      console.error('Error saving language preference:', error);
    }
  };

  const getCurrentLanguageInfo = () => {
    return languages.find(l => l.code === currentLanguage) || {
      code: 'en',
      name: 'English',
      native_name: 'English',
      is_rtl: false
    };
  };

  const value = {
    currentLanguage,
    languages,
    translations,
    isRTL,
    loading,
    t,
    changeLanguage,
    getCurrentLanguageInfo
  };

  return (
    <I18nContext.Provider value={value}>
      {children}
    </I18nContext.Provider>
  );
};
