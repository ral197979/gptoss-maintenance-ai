/**
 * LanguageSelector Component - CoachConnect v5.8.0
 * Dropdown to switch between supported languages
 */

import React, { useState, useRef, useEffect } from 'react';
import { useTranslation } from 'react-i18next';
import { IoGlobeOutline, IoCheckmark, IoChevronDown } from 'react-icons/io5';
import { supportedLanguages, changeLanguage, getCurrentLanguage } from '../../i18n';

const LanguageSelector = ({ className = '' }) => {
  const { t } = useTranslation();
  const [isOpen, setIsOpen] = useState(false);
  const [currentLang, setCurrentLang] = useState(getCurrentLanguage());
  const dropdownRef = useRef(null);

  // Close dropdown when clicking outside
  useEffect(() => {
    const handleClickOutside = (event) => {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target)) {
        setIsOpen(false);
      }
    };

    if (isOpen) {
      document.addEventListener('mousedown', handleClickOutside);
    }

    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
    };
  }, [isOpen]);

  const handleLanguageChange = async (languageCode) => {
    const success = await changeLanguage(languageCode);
    
    if (success) {
      setCurrentLang(languageCode);
      setIsOpen(false);
      
      // Optionally reload page to ensure all components update
      // window.location.reload();
    }
  };

  const currentLanguage = supportedLanguages.find(lang => lang.code === currentLang) || supportedLanguages[0];

  return (
    <div className={`relative ${className}`} ref={dropdownRef}>
      {/* Trigger Button */}
      <button
        onClick={() => setIsOpen(!isOpen)}
        className="flex items-center gap-2 px-3 py-2 rounded-lg hover:bg-gray-100 dark:hover:bg-gray-700 transition-colors"
        aria-label="Select Language"
      >
        <IoGlobeOutline className="w-5 h-5 text-gray-600 dark:text-gray-400" />
        <span className="text-2xl">{currentLanguage.flag}</span>
        <span className="hidden sm:inline text-sm font-medium text-gray-700 dark:text-gray-300">
          {currentLanguage.nativeName}
        </span>
        <IoChevronDown 
          className={`w-4 h-4 text-gray-600 dark:text-gray-400 transition-transform ${
            isOpen ? 'transform rotate-180' : ''
          }`}
        />
      </button>

      {/* Dropdown Menu */}
      {isOpen && (
        <div className="absolute right-0 mt-2 w-56 bg-white dark:bg-gray-800 rounded-lg shadow-lg border border-gray-200 dark:border-gray-700 py-2 z-50">
          <div className="px-4 py-2 border-b border-gray-200 dark:border-gray-700">
            <p className="text-xs font-semibold text-gray-500 dark:text-gray-400 uppercase tracking-wide">
              {t('common.language')}
            </p>
          </div>

          <div className="py-1">
            {supportedLanguages.map((language) => (
              <button
                key={language.code}
                onClick={() => handleLanguageChange(language.code)}
                className={`w-full px-4 py-2 flex items-center justify-between hover:bg-gray-100 dark:hover:bg-gray-700 transition-colors ${
                  currentLang === language.code ? 'bg-indigo-50 dark:bg-indigo-900/20' : ''
                }`}
              >
                <div className="flex items-center gap-3">
                  <span className="text-2xl">{language.flag}</span>
                  <div className="text-left">
                    <p className="text-sm font-medium text-gray-900 dark:text-white">
                      {language.nativeName}
                    </p>
                    <p className="text-xs text-gray-500 dark:text-gray-400">
                      {language.name}
                    </p>
                  </div>
                </div>

                {currentLang === language.code && (
                  <IoCheckmark className="w-5 h-5 text-indigo-600 dark:text-indigo-400" />
                )}
              </button>
            ))}
          </div>

          {/* Coming Soon Languages (Optional) */}
          <div className="px-4 py-2 border-t border-gray-200 dark:border-gray-700">
            <p className="text-xs text-gray-500 dark:text-gray-400">
              More languages coming soon: 🇫🇷 🇩🇪 🇮🇹 🇵🇹 🇨🇳 🇯🇵
            </p>
          </div>
        </div>
      )}
    </div>
  );
};

export default LanguageSelector;
