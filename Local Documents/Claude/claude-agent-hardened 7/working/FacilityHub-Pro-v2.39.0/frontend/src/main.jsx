import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App.jsx';
import './index.css';

// ── Frontend Error Telemetry ──────────────────────────────────────────────────
// Expose a hook for ErrorBoundary to forward errors to an external tracker.
// In production, replace this stub with your Sentry/Datadog/LogRocket init.
//
// Example Sentry setup:
//   import * as Sentry from '@sentry/react';
//   Sentry.init({ dsn: import.meta.env.VITE_SENTRY_DSN });
//   window.__FH_REPORT_ERROR = (error, info) => Sentry.captureException(error, { extra: info });
//
window.__FH_REPORT_ERROR = (error, info) => {
  // Default: post to your own backend error log endpoint if available
  const payload = {
    message:    error?.message || String(error),
    stack:      error?.stack,
    component:  info?.componentStack,
    url:        window.location.href,
    ts:         new Date().toISOString(),
    ua:         navigator.userAgent,
  };
  if (import.meta.env.DEV) {
    console.error('[FH Error Report]', payload);
  } else {
    // POST to backend error logging endpoint (non-blocking)
    fetch('/api/frontend-errors', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      keepalive: true,
    }).catch(() => {});
  }
};

// Catch unhandled promise rejections
window.addEventListener('unhandledrejection', (e) => {
  window.__FH_REPORT_ERROR?.(e.reason, { componentStack: 'unhandledrejection' });
});


// ── PWA Service Worker Registration ──────────────────────────
if ('serviceWorker' in navigator && import.meta.env.PROD) {
  window.addEventListener('load', () => {
    navigator.serviceWorker.register('/sw.js', { scope: '/' })
      .then(reg => {
        // Check for updates every 60 minutes
        setInterval(() => reg.update(), 60 * 60 * 1000);
        // Notify user when update is available
        reg.addEventListener('updatefound', () => {
          const newWorker = reg.installing;
          newWorker?.addEventListener('statechange', () => {
            if (newWorker.state === 'installed' && navigator.serviceWorker.controller) {
              // Dispatch event for UI to show "Update available" banner
              window.dispatchEvent(new CustomEvent('fhp:sw-update-available'));
            }
          });
        });
      })
      .catch(err => console.warn('[FHP] SW registration failed:', err));
  });
}

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
