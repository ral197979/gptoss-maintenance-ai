/**
 * Analytics Context - CoachConnect v5.2.0+
 * Unified analytics interface supporting GA4, Firebase Analytics, and Sentry.
 */
import React, { createContext, useContext, useEffect, useMemo } from 'react';
import { useLocation } from 'react-router-dom';
import { useAuth } from './AuthContext';

import ReactGA from 'react-ga4';
import { initializeApp } from 'firebase/app';
import { getAnalytics, logEvent, setUserId, setUserProperties } from 'firebase/analytics';
import * as Sentry from '@sentry/react';
import { BrowserTracing } from '@sentry/tracing';

const AnalyticsContext = createContext(null);

const safeJsonParse = (s) => {
  try { return JSON.parse(s); } catch { return null; }
};

const initializeAnalytics = () => {
  // GA4
  const gaId = process.env.REACT_APP_GA4_MEASUREMENT_ID || process.env.REACT_APP_GA_ID;
  if (gaId) {
    try { ReactGA.initialize(gaId); } catch (e) {}
  }

  // Firebase Analytics
  const fbJson = process.env.REACT_APP_FIREBASE_CONFIG_JSON || process.env.REACT_APP_FIREBASE_CONFIG;
  if (fbJson) {
    const cfg = safeJsonParse(fbJson);
    if (cfg) {
      try {
        const app = initializeApp(cfg);
        window.__cc_firebase_analytics__ = getAnalytics(app);
      } catch (e) {}
    }
  }

  // Sentry
  const dsn = process.env.REACT_APP_SENTRY_DSN;
  if (dsn) {
    try {
      Sentry.init({
        dsn,
        integrations: [new BrowserTracing()],
        tracesSampleRate: Number(process.env.REACT_APP_SENTRY_TRACES_SAMPLE_RATE || 0.1),
        environment: process.env.NODE_ENV,
        release: process.env.REACT_APP_RELEASE || 'coachconnect-mobile@6.31.0'
      });
    } catch (e) {}
  }
};

const trackPageView = (path) => {
  try { ReactGA.send({ hitType: 'pageview', page: path }); } catch (e) {}
  try {
    const a = window.__cc_firebase_analytics__;
    if (a) logEvent(a, 'page_view', { page_path: path });
  } catch (e) {}
  try { Sentry.addBreadcrumb({ category: 'navigation', message: path, level: 'info' }); } catch (e) {}
};

const trackEvent = (eventName, params = {}) => {
  try { ReactGA.event(eventName, params); } catch (e) {}
  try {
    const a = window.__cc_firebase_analytics__;
    if (a) logEvent(a, eventName, params);
  } catch (e) {}
  try { Sentry.addBreadcrumb({ category: 'event', message: eventName, data: params, level: 'info' }); } catch (e) {}
};

const trackPerformance = (metric, value) => {
  trackEvent('performance', { metric, value });
};

const trackError = (error, context = {}) => {
  try { Sentry.captureException(error, { extra: context }); } catch (e) {}
  trackEvent('error', { message: error.message, ...context });
};

const setUser = (user) => {
  if (!user) return;
  try {
    const a = window.__cc_firebase_analytics__;
    if (a) {
      setUserId(a, String(user.id));
      setUserProperties(a, { role: user.role, email: user.email });
    }
  } catch (e) {}
  try { Sentry.setUser({ id: String(user.id), email: user.email, username: user.name, role: user.role }); } catch (e) {}
};

export const AnalyticsProvider = ({ children }) => {
  const location = useLocation();
  const { user } = useAuth();

  useEffect(() => { initializeAnalytics(); }, []);

  useEffect(() => {
    trackPageView(location.pathname + location.search);
  }, [location.pathname, location.search]);

  useEffect(() => {
    if (user) setUser(user);
  }, [user]);

  const value = useMemo(() => ({
    trackEvent,
    trackPageView,
    trackPerformance,
    trackError,
    setUser
  }), []);

  return (
    <AnalyticsContext.Provider value={value}>
      {children}
    </AnalyticsContext.Provider>
  );
};

export const useAnalytics = () => useContext(AnalyticsContext);
