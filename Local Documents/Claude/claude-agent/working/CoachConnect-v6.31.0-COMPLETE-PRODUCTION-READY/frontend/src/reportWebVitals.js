import { onCLS, onFID, onLCP, onINP, onTTFB } from 'web-vitals';
import ReactGA from 'react-ga4';
import * as Sentry from '@sentry/react';

const sendToAnalytics = (metric) => {
  // GA4
  try {
    ReactGA.event('web_vital', {
      category: 'Web Vitals',
      action: metric.name,
      value: Math.round(metric.value),
      label: metric.id,
      nonInteraction: true
    });
  } catch (e) {}

  // Sentry (breadcrumb)
  try {
    Sentry.addBreadcrumb({
      category: 'performance',
      message: `${metric.name}: ${metric.value}`,
      data: metric,
      level: 'info'
    });
  } catch (e) {}
};

export default function reportWebVitals(onPerfEntry = sendToAnalytics) {
  try {
    onCLS(onPerfEntry);
    onFID(onPerfEntry);
    onLCP(onPerfEntry);
    onINP(onPerfEntry);
    onTTFB(onPerfEntry);
  } catch (e) {}
}
