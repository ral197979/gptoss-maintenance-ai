import React from 'react';
import ReactDOM from 'react-dom/client';
import './i18n'; // Initialize i18n BEFORE App component (v5.8.0 requirement)
import './App.css';
import App from './App';
import * as serviceWorkerRegistration from './utils/serviceWorkerRegistration';
import reportWebVitals from './reportWebVitals';

const root = ReactDOM.createRoot(document.getElementById('root'));
root.render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);

// Register service worker for PWA support
serviceWorkerRegistration.register({
  onSuccess: () => {},
  onUpdate: () => {}
});


reportWebVitals();
