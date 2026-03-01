/**
 * PerformanceMonitor Component - CoachConnect v5.2.0
 * Monitors and reports app performance metrics
 */

import { useEffect } from 'react';
import { useAnalytics } from '../contexts/AnalyticsContext';

const PerformanceMonitor = () => {
  const { trackPerformance, trackError } = useAnalytics();

  useEffect(() => {
    // Track initial page load metrics
    if (window.performance && window.performance.timing) {
      const timing = window.performance.timing;
      
      // Wait for page to fully load
      window.addEventListener('load', () => {
        setTimeout(() => {
          // DNS lookup time
          const dnsTime = timing.domainLookupEnd - timing.domainLookupStart;
          trackPerformance('dns_lookup', dnsTime);

          // TCP connection time
          const tcpTime = timing.connectEnd - timing.connectStart;
          trackPerformance('tcp_connection', tcpTime);

          // Server response time
          const responseTime = timing.responseEnd - timing.requestStart;
          trackPerformance('server_response', responseTime);

          // DOM content loaded
          const domContentLoaded = timing.domContentLoadedEventEnd - timing.navigationStart;
          trackPerformance('dom_content_loaded', domContentLoaded);

          // Full page load time
          const pageLoadTime = timing.loadEventEnd - timing.navigationStart;
          trackPerformance('page_load', pageLoadTime);

          // Time to first byte
          const ttfb = timing.responseStart - timing.navigationStart;
          trackPerformance('time_to_first_byte', ttfb);
        }, 0);
      });
    }

    // Track Web Vitals if available
    if ('PerformanceObserver' in window) {
      try {
        // Largest Contentful Paint (LCP)
        const lcpObserver = new PerformanceObserver((list) => {
          const entries = list.getEntries();
          const lastEntry = entries[entries.length - 1];
          trackPerformance('largest_contentful_paint', lastEntry.renderTime || lastEntry.loadTime);
        });
        lcpObserver.observe({ entryTypes: ['largest-contentful-paint'] });

        // First Input Delay (FID)
        const fidObserver = new PerformanceObserver((list) => {
          const entries = list.getEntries();
          entries.forEach((entry) => {
            trackPerformance('first_input_delay', entry.processingStart - entry.startTime);
          });
        });
        fidObserver.observe({ entryTypes: ['first-input'] });

        // Cumulative Layout Shift (CLS)
        let clsScore = 0;
        const clsObserver = new PerformanceObserver((list) => {
          const entries = list.getEntries();
          entries.forEach((entry) => {
            if (!entry.hadRecentInput) {
              clsScore += entry.value;
            }
          });
        });
        clsObserver.observe({ entryTypes: ['layout-shift'] });

        // Report CLS on page unload
        window.addEventListener('beforeunload', () => {
          trackPerformance('cumulative_layout_shift', clsScore);
        });
      } catch (error) {
        // PerformanceObserver not supported or error
        if (process.env.NODE_ENV === 'development') {
          console.warn('Performance monitoring error:', error);
        }
      }
    }

    // Track long tasks
    if ('PerformanceObserver' in window) {
      try {
        const longTaskObserver = new PerformanceObserver((list) => {
          const entries = list.getEntries();
          entries.forEach((entry) => {
            if (entry.duration > 50) {
              trackPerformance('long_task', entry.duration);
            }
          });
        });
        longTaskObserver.observe({ entryTypes: ['longtask'] });
      } catch (error) {
        // Long tasks not supported
      }
    }

    // Track memory usage (if available)
    if (performance.memory) {
      const reportMemory = () => {
        const { usedJSHeapSize, totalJSHeapSize, jsHeapSizeLimit } = performance.memory;
        trackPerformance('js_heap_used', usedJSHeapSize);
        trackPerformance('js_heap_total', totalJSHeapSize);
        trackPerformance('js_heap_limit', jsHeapSizeLimit);
      };

      // Report memory every 30 seconds
      const memoryInterval = setInterval(reportMemory, 30000);
      
      return () => clearInterval(memoryInterval);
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

  return null; // This component doesn't render anything
};

export default PerformanceMonitor;
