import axios, { AxiosError } from 'axios';

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:4000/api';

// SECURITY: withCredentials enables httpOnly cookie-based auth
// Tokens are no longer stored in localStorage (prevents XSS exfiltration)
const apiClient = axios.create({
  baseURL: API_URL,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
  withCredentials: true,
});

// Response interceptor for error handling
apiClient.interceptors.response.use(
  (response) => response,
  async (error: AxiosError) => {
    const originalRequest = error.config as AxiosError['config'] & { _retry?: boolean };

    // If 401 and not already retried, try to refresh token via httpOnly cookie
    if (error.response?.status === 401 && !originalRequest._retry) {
      originalRequest._retry = true;

      try {
        // Refresh token is sent automatically via httpOnly cookie
        await axios.post(`${API_URL}/auth/refresh`, {}, { withCredentials: true });
        // Retry the original request — new access token cookie is set by server
        return apiClient(originalRequest);
      } catch (refreshError) {
        if (typeof window !== 'undefined') {
          window.location.href = '/login';
        }
        return Promise.reject(refreshError);
      }
    }

    return Promise.reject(error);
  }
);

// API methods
export const api = {
  // Auth
  auth: {
    register: (data: Record<string, string>) => apiClient.post('/auth/register', data),
    login: (data: { email: string; password: string }) => apiClient.post('/auth/login', data),
    logout: () => apiClient.post('/auth/logout'),
    getProfile: () => apiClient.get('/auth/profile'),
    updateProfile: (data: Record<string, string>) => apiClient.put('/auth/profile', data),
  },

  // Products
  products: {
    getAll: (params?: Record<string, string | number>) => apiClient.get('/products', { params }),
    getOne: (id: string) => apiClient.get(`/products/${id}`),
    create: (data: Record<string, unknown>) => apiClient.post('/products', data),
    update: (id: string, data: Record<string, unknown>) => apiClient.put(`/products/${id}`, data),
    delete: (id: string) => apiClient.delete(`/products/${id}`),
    addReview: (id: string, data: { rating: number; comment: string }) => apiClient.post(`/products/${id}/reviews`, data),
  },

  // Orders
  orders: {
    getAll: (params?: Record<string, string | number>) => apiClient.get('/orders', { params }),
    getOne: (id: string) => apiClient.get(`/orders/${id}`),
    create: (data: Record<string, unknown>) => apiClient.post('/orders', data),
    updateStatus: (id: string, status: string) => apiClient.patch(`/orders/${id}/status`, { status }),
    cancel: (id: string) => apiClient.post(`/orders/${id}/cancel`),
  },

  // Currency
  currency: {
    getAll: () => apiClient.get('/currency'),
    convert: (data: { amount: number; from: string; to: string }) => apiClient.post('/currency/convert', data),
  },

  // Harvests
  harvests: {
    getAll: (params?: Record<string, string | number>) => apiClient.get('/harvests', { params }),
    getOne: (id: string) => apiClient.get(`/harvests/${id}`),
    create: (data: Record<string, unknown>) => apiClient.post('/harvests', data),
    getForecast: (id: string) => apiClient.get(`/harvests/${id}/forecast`),
    getAggregationOpportunities: () => apiClient.get('/harvests/aggregation-opportunities'),
    joinAggregation: (id: string) => apiClient.post(`/harvests/${id}/join-aggregation`),
  },

  // Fintech
  fintech: {
    getCreditProfile: () => apiClient.get('/fintech/credit/profile'),
    updateCreditScore: () => apiClient.post('/fintech/credit/update'),

    // Loans
    applyForLoan: (data: Record<string, unknown>) => apiClient.post('/fintech/loans/apply', data),
    getLoans: () => apiClient.get('/fintech/loans'),
    getLoan: (id: string) => apiClient.get(`/fintech/loans/${id}`),
    makeLoanPayment: (id: string, data: { amount: number }) => apiClient.post(`/fintech/loans/${id}/payment`, data),

    // Insurance
    getInsuranceQuote: (data: Record<string, unknown>) => apiClient.post('/fintech/insurance/quote', data),
    purchaseInsurance: (data: Record<string, unknown>) => apiClient.post('/fintech/insurance/purchase', data),
    getPolicies: () => apiClient.get('/fintech/insurance/policies'),
    getPolicy: (id: string) => apiClient.get(`/fintech/insurance/policies/${id}`),
    fileClaim: (id: string, data: Record<string, unknown>) => apiClient.post(`/fintech/insurance/policies/${id}/claim`, data),
    getClaims: () => apiClient.get('/fintech/insurance/claims'),
  },
};

export default apiClient;
