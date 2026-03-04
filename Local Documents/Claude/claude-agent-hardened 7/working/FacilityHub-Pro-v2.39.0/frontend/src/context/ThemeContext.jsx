/**
 * Theme context — dark / light mode
 *
 * Persists preference to:
 *   1. Server-side user_preferences (if logged in)
 *   2. localStorage fallback (for pre-login / offline)
 *
 * Applies the Tailwind 'dark' class to <html> element.
 *
 * Usage:
 *   const { isDark, toggle } = useTheme();
 */
import { createContext, useCallback, useContext, useEffect, useState } from 'react';
import api from '../api/client';

const ThemeCtx = createContext({ isDark: false, toggle: () => {} });
export const useTheme = () => useContext(ThemeCtx);

const STORAGE_KEY = 'fhp_theme';

export function ThemeProvider({ children }) {
  const [isDark, setIsDark] = useState(() => {
    // Initialise from localStorage immediately (avoids flash)
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored) return stored === 'dark';
    return window.matchMedia('(prefers-color-scheme: dark)').matches;
  });

  // Sync HTML class whenever isDark changes
  useEffect(() => {
    document.documentElement.classList.toggle('dark', isDark);
    localStorage.setItem(STORAGE_KEY, isDark ? 'dark' : 'light');
  }, [isDark]);

  // On mount: load server-persisted preference (overrides localStorage)
  useEffect(() => {
    api.get('/preferences')
      .then(({ data }) => {
        if (data?.theme) {
          const serverDark = data.theme === 'dark';
          setIsDark(serverDark);
        }
      })
      .catch(() => {}); // Not logged in or prefs API unavailable — ignore
  }, []);

  const toggle = useCallback(() => {
    setIsDark(prev => {
      const next = !prev;
      // Persist to server async — don't await
      api.put('/preferences', { theme: next ? 'dark' : 'light' }).catch(() => {});
      return next;
    });
  }, []);

  return (
    <ThemeCtx.Provider value={{ isDark, toggle }}>
      {children}
    </ThemeCtx.Provider>
  );
}
