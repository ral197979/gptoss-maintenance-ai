/**
 * Auth store — Zustand
 *
 * SEC-01 FIX: Refresh token is no longer stored in localStorage.
 * The HttpOnly cookie is managed by the browser and sent automatically.
 * Only the access token lives in memory (via api/client.js).
 *
 * Session bootstrap: on page load, authApi.me() triggers the Axios interceptor
 * which calls /auth/refresh (cookie sent automatically) if no access token is present.
 */
import { create } from 'zustand';
import { authApi, setAccessToken, clearAccessToken } from '../api/client';

export const useAuthStore = create((set, get) => ({
  user:            null,
  isAuthenticated: false,
  isLoading:       true,

  // Called on app boot — restore session via cookie-backed refresh
  init: async () => {
    try {
      const { data } = await authApi.me();
      set({ user: data, isAuthenticated: true, isLoading: false });
    } catch {
      clearAccessToken();
      set({ user: null, isAuthenticated: false, isLoading: false });
    }
  },

  login: async (email, password) => {
    const { data } = await authApi.login(email, password);
    // Server sets HttpOnly cookie for refresh token; we only store the access token in memory
    setAccessToken(data.accessToken);
    set({ user: data.user, isAuthenticated: true });
    return data;
  },

  // Used after MFA verification — tokens already obtained
  loginWithTokens: (accessToken, _refreshToken, user) => {
    // SEC-01: refresh token is in the cookie; ignore the second param
    setAccessToken(accessToken);
    set({ user, isAuthenticated: true });
  },

  logout: async () => {
    try {
      // Server clears the HttpOnly cookie; no body needed
      await authApi.logout();
    } catch { /* swallow — clear local state regardless */ }
    clearAccessToken();
    set({ user: null, isAuthenticated: false });
  },

  // Permission check (mirrors backend ROLE_PERMISSIONS)
  can: (module) => {
    const user = get().user;
    if (!user) return false;
    const perms = ROLE_PERMISSIONS[user.role] || [];
    return perms.includes('all') || perms.includes(module);
  },
}));

const ROLE_PERMISSIONS = {
  admin:               ['all'],
  facility_manager:    ['all'],
  operations_manager:  ['dashboard','assets','workorders','requests','pmschedules','scheduler',
                        'inventory','vendors','compliance','keys','warranty','procurement',
                        'leases','capitalplan','analytics','reports','settings',
                        'iot','calendar','notifications'],
  technician:          ['dashboard','assets','workorders','requests','pmschedules','scheduler',
                        'inventory','iot','keys','calendar','notifications'],
  viewer:              ['dashboard','assets','workorders','reports','analytics',
                        'calendar','notifications'],
};
