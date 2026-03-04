/**
 * Unit tests: frontend/src/context/authStore.js
 *
 * API calls are mocked with vi.mock so no real network is needed.
 */
import { describe, it, expect, vi, beforeEach } from 'vitest';

// Mock the api/client module
vi.mock('../../api/client', () => ({
  authApi: {
    login:  vi.fn(),
    logout: vi.fn(),
    me:     vi.fn(),
  },
  setTokens:      vi.fn(),
  clearTokens:    vi.fn(),
  getAccessToken: vi.fn(),
}));

import { authApi, setTokens, clearTokens } from '../../api/client';

// Reset Zustand store between tests
let useAuthStore;
beforeEach(async () => {
  vi.clearAllMocks();
  window.localStorage.clear();
  // Reimport fresh store instance
  vi.resetModules();
  const mod = await import('../../context/authStore');
  useAuthStore = mod.useAuthStore;
  // Reset to initial state
  useAuthStore.setState({ user: null, isAuthenticated: false, isLoading: true });
});

// ══════════════════════════════════════════════════════════════
// Initial state
// ══════════════════════════════════════════════════════════════
describe('initial state', () => {
  it('starts unauthenticated with isLoading=true', () => {
    const state = useAuthStore.getState();
    expect(state.user).toBeNull();
    expect(state.isAuthenticated).toBe(false);
    expect(state.isLoading).toBe(true);
  });
});

// ══════════════════════════════════════════════════════════════
// login()
// ══════════════════════════════════════════════════════════════
describe('login()', () => {
  const mockUser = { id: 'u1', name: 'Alice', email: 'alice@test.com', role: 'admin' };

  it('sets user and isAuthenticated on success', async () => {
    authApi.login.mockResolvedValueOnce({
      data: { user: mockUser, accessToken: 'at', refreshToken: 'rt' },
    });
    const { login } = useAuthStore.getState();
    const user = await login('alice@test.com', 'password');
    const state = useAuthStore.getState();
    expect(state.isAuthenticated).toBe(true);
    expect(state.user).toMatchObject({ id: 'u1', role: 'admin' });
    expect(user).toMatchObject(mockUser);
  });

  it('calls setTokens with access and refresh tokens', async () => {
    authApi.login.mockResolvedValueOnce({
      data: { user: mockUser, accessToken: 'at-123', refreshToken: 'rt-456' },
    });
    const { login } = useAuthStore.getState();
    await login('alice@test.com', 'password');
    expect(setTokens).toHaveBeenCalledWith('at-123', 'rt-456');
  });

  it('throws when API returns error', async () => {
    authApi.login.mockRejectedValueOnce(new Error('Invalid credentials'));
    const { login } = useAuthStore.getState();
    await expect(login('bad@test.com', 'wrong')).rejects.toThrow('Invalid credentials');
    expect(useAuthStore.getState().isAuthenticated).toBe(false);
  });
});

// ══════════════════════════════════════════════════════════════
// logout()
// ══════════════════════════════════════════════════════════════
describe('logout()', () => {
  it('clears user and sets isAuthenticated to false', async () => {
    // Pre-set authenticated state
    useAuthStore.setState({
      user: { id: 'u1', role: 'admin' },
      isAuthenticated: true,
    });
    authApi.logout.mockResolvedValueOnce({});
    const { logout } = useAuthStore.getState();
    await logout();
    const state = useAuthStore.getState();
    expect(state.user).toBeNull();
    expect(state.isAuthenticated).toBe(false);
  });

  it('calls clearTokens', async () => {
    authApi.logout.mockResolvedValueOnce({});
    const { logout } = useAuthStore.getState();
    await logout();
    expect(clearTokens).toHaveBeenCalled();
  });

  it('still clears state even if API call throws', async () => {
    useAuthStore.setState({ user: { id: 'u1' }, isAuthenticated: true });
    authApi.logout.mockRejectedValueOnce(new Error('Network error'));
    const { logout } = useAuthStore.getState();
    await logout(); // should not throw
    expect(useAuthStore.getState().isAuthenticated).toBe(false);
  });
});

// ══════════════════════════════════════════════════════════════
// can() — permission checks
// ══════════════════════════════════════════════════════════════
describe('can()', () => {
  const setRole = (role) => useAuthStore.setState({
    user: { id: 'u1', role },
    isAuthenticated: true,
  });

  it('returns false when not logged in', () => {
    useAuthStore.setState({ user: null });
    expect(useAuthStore.getState().can('assets')).toBe(false);
  });

  it('admin can access any module', () => {
    setRole('admin');
    const { can } = useAuthStore.getState();
    const modules = ['assets','workorders','inventory','compliance','analytics','settings','keys'];
    modules.forEach(m => expect(can(m)).toBe(true));
  });

  it('facility_manager can access any module', () => {
    setRole('facility_manager');
    const { can } = useAuthStore.getState();
    expect(can('assets')).toBe(true);
    expect(can('settings')).toBe(true);
    expect(can('procurement')).toBe(true);
  });

  it('viewer cannot access inventory', () => {
    setRole('viewer');
    expect(useAuthStore.getState().can('inventory')).toBe(false);
  });

  it('viewer cannot access compliance', () => {
    setRole('viewer');
    expect(useAuthStore.getState().can('compliance')).toBe(false);
  });

  it('viewer cannot access settings', () => {
    setRole('viewer');
    expect(useAuthStore.getState().can('settings')).toBe(false);
  });

  it('viewer can access dashboard', () => {
    setRole('viewer');
    expect(useAuthStore.getState().can('dashboard')).toBe(true);
  });

  it('viewer can access analytics', () => {
    setRole('viewer');
    expect(useAuthStore.getState().can('analytics')).toBe(true);
  });

  it('technician can access assets', () => {
    setRole('technician');
    expect(useAuthStore.getState().can('assets')).toBe(true);
  });

  it('technician cannot access procurement', () => {
    setRole('technician');
    expect(useAuthStore.getState().can('procurement')).toBe(false);
  });

  it('technician cannot access leases', () => {
    setRole('technician');
    expect(useAuthStore.getState().can('leases')).toBe(false);
  });

  it('operations_manager can access compliance', () => {
    setRole('operations_manager');
    expect(useAuthStore.getState().can('compliance')).toBe(true);
  });

  it('operations_manager can access procurement', () => {
    setRole('operations_manager');
    expect(useAuthStore.getState().can('procurement')).toBe(true);
  });
});

// ══════════════════════════════════════════════════════════════
// init()
// ══════════════════════════════════════════════════════════════
describe('init()', () => {
  it('sets isLoading=false and stays unauthenticated when no stored token', async () => {
    window.localStorage.clear(); // no fh_refresh_token
    const { init } = useAuthStore.getState();
    await init();
    const state = useAuthStore.getState();
    expect(state.isLoading).toBe(false);
    expect(state.isAuthenticated).toBe(false);
    expect(authApi.me).not.toHaveBeenCalled();
  });

  it('restores session from stored token on success', async () => {
    window.localStorage.setItem('fh_refresh_token', 'some-refresh-token');
    const user = { id: 'u1', name: 'Bob', email: 'bob@test.com', role: 'technician' };
    authApi.me.mockResolvedValueOnce({ data: user });
    const { init } = useAuthStore.getState();
    await init();
    const state = useAuthStore.getState();
    expect(state.isLoading).toBe(false);
    expect(state.isAuthenticated).toBe(true);
    expect(state.user).toMatchObject(user);
  });

  it('clears state when me() call fails (expired token)', async () => {
    window.localStorage.setItem('fh_refresh_token', 'expired-token');
    authApi.me.mockRejectedValueOnce(new Error('401 Unauthorized'));
    const { init } = useAuthStore.getState();
    await init();
    const state = useAuthStore.getState();
    expect(state.isLoading).toBe(false);
    expect(state.isAuthenticated).toBe(false);
    expect(clearTokens).toHaveBeenCalled();
  });
});
