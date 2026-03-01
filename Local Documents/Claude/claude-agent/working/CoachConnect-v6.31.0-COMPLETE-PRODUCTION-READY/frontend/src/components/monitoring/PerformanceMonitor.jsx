/**
 * PerformanceMonitor Component - CoachConnect v6.31.0
 * Monitors and reports app performance metrics using modern Performance API
 */

import { useEffect } from 'react';
import { useAnalytics } from '../../contexts/AnalyticsContext';

const PerformanceMonitor = () => {
  const { trackPerformance, trackError } = useAnalytics();

  useEffect(() => {
    // Track initial page load metrics using modern PerformanceNavigationTiming API
    const reportNavTiming = () => {
      const entries = performance.getEntriesByType('navigation');
      if (entries.length > 0) {
        const nav = entries[0];
        trackPerformance('dns_lookup', nav.domainLookupEnd - nav.domainLookupStart);
        trackPerformance('tcp_connection', nav.connectEnd - nav.connectStart);
        trackPerformance('server_response', nav.responseEnd - nav.requestStart);
        trackPerformance('dom_content_loaded', nav.domContentLoadedEventEnd - nav.startTime);
        trackPerformance('page_load', nav.loadEventEnd - nav.startTime);
        trackPerformance('time_to_first_byte', nav.responseStart - nav.startTime);
      }
    };

    if (document.readyState === 'complete') {
      setTimeout(reportNavTiming, 0);
    } else {
      window.addEventListener('load', () => setTimeout(reportNavTiming, 0));
    }

    // Track Web Vitals if available
    if ('PerformanceObserver' in window) {
      const observers = [];

      try {
        const lcpObserver = new PerformanceObserver((list) => {
          const entries = list.getEntries();
          const lastEntry = entries[entries.length - 1];
          trackPerformance('largest_contentful_paint', lastEntry.renderTime || lastEntry.loadTime);
        });
        lcpObserver.observe({ entryTypes: ['largest-contentful-paint'] });
        observers.push(lcpObserver);
      } catch (_) {}

      try {
        const fidObserver = new PerformanceObserver((list) => {
          list.getEntries().forEach((entry) => {
            trackPerformance('first_input_delay', entry.processingStart - entry.startTime);
          });
        });
        fidObserver.observe({ entryTypes: ['first-input'] });
        observers.push(fidObserver);
      } catch (_) {}

      try {
        let clsScore = 0;
        const clsObserver = new PerformanceObserver((list) => {
          list.getEntries().forEach((entry) => {
            if (!entry.hadRecentInput) {
              clsScore += entry.value;
            }
          });
        });
        clsObserver.observe({ entryTypes: ['layout-shift'] });
        observers.push(clsObserver);

        const reportCls = () => trackPerformance('cumulative_layout_shift', clsScore);
        window.addEventListener('beforeunload', reportCls);
      } catch (_) {}

      try {
        const longTaskObserver = new PerformanceObserver((list) => {
          list.getEntries().forEach((entry) => {
            if (entry.duration > 50) {
              trackPerformance('long_task', entry.duration);
            }
          });
        });
        longTaskObserver.observe({ entryTypes: ['longtask'] });
        observers.push(longTaskObserver);
      } catch (_) {}

      // Cleanup observers on unmount
      return () => observers.forEach((o) => o.disconnect());
    }

    // Track unhandled errors
    const errorHandler = (event) => {
      trackError(new Error(event.message), {
        filename: event.filename,
        lineno: event.lineno,
        colno: event.colno
      });
    };

    const rejectionHandler = (event) => {
      trackError(new Error('Unhandled Promise Rejection'), {
        reason: event.reason
      });
    };

    window.addEventListener('error', errorHandler);
    window.addEventListener('unhandledrejection', rejectionHandler);

    return () => {
      window.removeEventListener('error', errorHandler);
      window.removeEventListener('unhandledrejection', rejectionHandler);
    };
  }, [trackPerformance, trackError]);

  return null;
};

export default PerformanceMonitor;
