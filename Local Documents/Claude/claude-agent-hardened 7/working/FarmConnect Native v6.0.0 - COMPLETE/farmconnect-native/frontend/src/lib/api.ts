import axios, { AxiosError } from 'axios';

const API_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:4000/api';

// Create axios instance with default config
const apiClient = axios.create({
  baseURL: API_URL,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
});

// Request interceptor to add auth token
apiClient.interceptors.request.use(
  (config) => {
    const token = localStorage.getItem('accessToken');
    if (token) {
      config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
  },
  (error) => Promise.reject(error)
);

// Response interceptor for error handling
apiClient.interceptors.response.use(
  (response) => response,
  async (error: AxiosError) => {
    const originalRequest = error.config as any;

    // If 401 and not already retried, try to refresh token
    if (error.response?.status === 401 && !originalRequest._retry) {
      originalRequest._retry = true;

      try {
        const refreshToken = localStorage.getItem('refreshToken');
        if (refreshToken) {
          const response = await axios.post(`${API_URL}/auth/refresh`, {
            refreshToken,
          });

          const { accessToken } = response.data.data;
          localStorage.setItem('accessToken', accessToken);

          originalRequest.headers.Authorization = `Bearer ${accessToken}`;
          return apiClient(originalRequest);
        }
      } catch (refreshError) {
        // Refresh failed, clear tokens and redirect to login
        localStorage.removeItem('accessToken');
        localStorage.removeItem('refreshToken');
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
    register: (data: any) => apiClient.post('/auth/register', data),
    login: (data: any) => apiClient.post('/auth/login', data),
    logout: () => apiClient.post('/auth/logout'),
    getProfile: () => apiClient.get('/auth/profile'),
    updateProfile: (data: any) => apiClient.put('/auth/profile', data),
  },

  // Products
  products: {
    getAll: (params?: any) => apiClient.get('/products', { params }),
    getOne: (id: string) => apiClient.get(`/products/${id}`),
    create: (data: any) => apiClient.post('/products', data),
    update: (id: string, data: any) => apiClient.put(`/products/${id}`, data),
    delete: (id: string) => apiClient.delete(`/products/${id}`),
    addReview: (id: string, data: any) => apiClient.post(`/products/${id}/reviews`, data),
  },

  // Orders
  orders: {
    getAll: (params?: any) => apiClient.get('/orders', { params }),
    getOne: (id: string) => apiClient.get(`/orders/${id}`),
    create: (data: any) => apiClient.post('/orders', data),
    updateStatus: (id: string, status: string) => apiClient.patch(`/orders/${id}/status`, { status }),
    cancel: (id: string) => apiClient.post(`/orders/${id}/cancel`),
  },

  // Currency
  currency: {
    getAll: () => apiClient.get('/currency'),
    convert: (data: any) => apiClient.post('/currency/convert', data),
  },

  // Harvests
  harvests: {
    getAll: (params?: any) => apiClient.get('/harvests', { params }),
    getOne: (id: string) => apiClient.get(`/harvests/${id}`),
    create: (data: any) => apiClient.post('/harvests', data),
    getForecast: (id: string) => apiClient.get(`/harvests/${id}/forecast`),
    getAggregationOpportunities: () => apiClient.get('/harvests/aggregation-opportunities'),
    joinAggregation: (id: string) => apiClient.post(`/harvests/${id}/join-aggregation`),
  },

  // Fintech
  fintech: {
    getCreditProfile: () => apiClient.get('/fintech/credit/profile'),
    updateCreditScore: () => apiClient.post('/fintech/credit/update'),
    
    // Loans
    applyForLoan: (data: any) => apiClient.post('/fintech/loans/apply', data),
    getLoans: () => apiClient.get('/fintech/loans'),
    getLoan: (id: string) => apiClient.get(`/fintech/loans/${id}`),
    makeLoanPayment: (id: string, data: any) => apiClient.post(`/fintech/loans/${id}/payment`, data),
    
    // Insurance
    getInsuranceQuote: (data: any) => apiClient.post('/fintech/insurance/quote', data),
    purchaseInsurance: (data: any) => apiClient.post('/fintech/insurance/purchase', data),
    getPolicies: () => apiClient.get('/fintech/insurance/policies'),
    getPolicy: (id: string) => apiClient.get(`/fintech/insurance/policies/${id}`),
    fileClaim: (id: string, data: any) => apiClient.post(`/fintech/insurance/policies/${id}/claim`, data),
    getClaims: () => apiClient.get('/fintech/insurance/claims'),
  },
};

export default apiClient;
