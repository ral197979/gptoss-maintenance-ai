/**
 * Example Component - How to Use Translations
 * CoachConnect v5.8.0
 * 
 * This file demonstrates best practices for using i18n in CoachConnect
 */

import React from 'react';
import { useTranslation } from 'react-i18next';
import { formatDate, formatCurrency, formatRelativeTime } from '../../i18n';

const ExampleTranslatedComponent = () => {
  // Hook to access translation function
  const { t } = useTranslation();
  
  // Can also specify namespace
  const { t: tPages } = useTranslation('pages');
  const { t: tAuth } = useTranslation('auth');

  // Example data
  const userName = 'Maria';
  const sessionDate = '2026-02-15';
  const price = 7500; // cents
  const referralCount = 5;

  return (
    <div className="p-6 space-y-4">
      {/* Basic Translation */}
      <h1 className="text-2xl font-bold">
        {t('common.welcome')}
      </h1>

      {/* Translation with Interpolation */}
      <p>
        {tPages('dashboard.welcome', { name: userName })}
      </p>

      {/* Namespaced Translation */}
      <button className="px-4 py-2 bg-indigo-600 text-white rounded-lg">
        {t('buttons.save')}
      </button>

      {/* Array of Translations */}
      <div className="flex gap-2">
        <button>{t('buttons.edit')}</button>
        <button>{t('buttons.delete')}</button>
        <button>{t('buttons.cancel')}</button>
      </div>

      {/* Conditional Translation */}
      <p className="text-sm">
        {referralCount > 0 
          ? t('pages:referral.activeReferrals')
          : t('pagination.noResults')
        }
      </p>

      {/* Date Formatting */}
      <p>
        {t('common.date')}: {formatDate(sessionDate)}
      </p>

      {/* Currency Formatting */}
      <p>
        {t('common.price')}: {formatCurrency(price / 100, 'USD')}
      </p>

      {/* Relative Time */}
      <p>
        {formatRelativeTime(sessionDate)}
      </p>

      {/* Status with Translation */}
      <span className="px-2 py-1 bg-green-100 text-green-800 rounded">
        {t('status.active')}
      </span>

      {/* Form Labels */}
      <div>
        <label className="block text-sm font-medium mb-1">
          {tAuth('login.email')}
        </label>
        <input 
          type="email"
          placeholder={tAuth('login.email')}
          className="w-full px-3 py-2 border rounded-lg"
        />
      </div>

      {/* Validation Messages */}
      <p className="text-sm text-red-600">
        {t('validation.required')}
      </p>

      {/* Pluralization (if needed) */}
      <p>
        {t('time.hours', { count: 2 })} {/* Will show "hours" in English, "horas" in Spanish */}
      </p>

      {/* Navigation Links */}
      <nav className="flex gap-4">
        <a href="/">{t('nav.home')}</a>
        <a href="/listings">{t('nav.listings')}</a>
        <a href="/dashboard">{t('nav.dashboard')}</a>
      </nav>
    </div>
  );
};

export default ExampleTranslatedComponent;

/**
 * BEST PRACTICES:
 * 
 * 1. Always use t() function, never hardcode strings
 * 2. Use namespaces to organize translations logically
 * 3. Use interpolation for dynamic values
 * 4. Keep translation keys descriptive
 * 5. Use formatDate, formatCurrency for proper localization
 * 6. Test all languages before deploying
 * 
 * COMMON PATTERNS:
 * 
 * {t('common.welcome')} - Basic translation
 * {t('pages:home.title')} - Namespaced translation
 * {t('validation.minLength', { count: 8 })} - With interpolation
 * {formatDate(date)} - Date formatting
 * {formatCurrency(amount, 'USD')} - Currency formatting
 * 
 * UPDATING EXISTING COMPONENTS:
 * 
 * Before: <h1>Welcome</h1>
 * After:  <h1>{t('common.welcome')}</h1>
 * 
 * Before: <button>Save</button>
 * After:  <button>{t('buttons.save')}</button>
 * 
 * Before: <p>Hello, {name}!</p>
 * After:  <p>{t('common.hello')}, {name}!</p>
 */
