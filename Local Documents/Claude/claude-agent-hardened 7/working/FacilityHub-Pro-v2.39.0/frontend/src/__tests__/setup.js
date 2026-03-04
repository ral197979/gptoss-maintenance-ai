import '@testing-library/jest-dom';
import { vi } from 'vitest';

vi.mock('react-router-dom', async () => {
  const actual = await vi.importActual('react-router-dom');
  return {
    ...actual,
    useNavigate: () => vi.fn(),
    useLocation: () => ({ pathname: '/', search: '', hash: '' }),
  };
});

vi.mock('recharts', () => ({
  ResponsiveContainer: ({ children }) => children,
  AreaChart: () => null, BarChart: () => null,
  Area: () => null, Bar: () => null,
  XAxis: () => null, YAxis: () => null,
  CartesianGrid: () => null, Tooltip: () => null,
}));

const localStorageMock = (() => {
  let store = {};
  return {
    getItem: (k) => store[k] ?? null,
    setItem: (k, v) => { store[k] = String(v); },
    removeItem: (k) => { delete store[k]; },
    clear: () => { store = {}; },
  };
})();
Object.defineProperty(window, 'localStorage', { value: localStorageMock });

const origError = console.error;
beforeEach(() => {
  console.error = (...a) => {
    if (typeof a[0] === 'string' && /Warning:|act\(|React does not recognize/.test(a[0])) return;
    origError(...a);
  };
});
afterEach(() => {
  console.error = origError;
  vi.clearAllMocks();
  localStorageMock.clear();
});
