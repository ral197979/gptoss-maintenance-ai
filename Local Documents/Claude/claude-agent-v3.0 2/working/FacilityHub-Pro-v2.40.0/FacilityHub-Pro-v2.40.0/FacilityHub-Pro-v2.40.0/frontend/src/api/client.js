/**
 * API client — Axios instance with auth interceptors.
 *
 * SEC-01 FIX: Refresh token is NO LONGER stored in localStorage.
 * It is now delivered and sent via an HttpOnly; Secure; SameSite=Strict cookie
 * managed entirely by the browser. The access token remains an in-memory variable
 * (never persisted to storage) to reduce XSS exposure surface.
 *
 * Session bootstrap on page reload:
 *   - Access token is gone (in-memory only).
 *   - Browser automatically sends the HttpOnly cookie on the /auth/refresh call.
 *   - If the cookie is still valid, a new access token is obtained transparently.
 */
import axios from 'axios';

const BASE_URL = import.meta.env.VITE_API_URL || '/api';

// ── In-memory access token (never written to any persistent storage) ──────────
let accessToken = null;

export const setAccessToken  = (token) => { accessToken = token; };
export const clearAccessToken = ()     => { accessToken = null; };
export const getAccessToken  = ()      => accessToken;

// Legacy helpers retained for call-site compatibility.
// The `refresh` param is ignored — the cookie is managed by the browser.
export const setTokens = (access, _refresh) => { accessToken = access; };
export const clearTokens = () => { accessToken = null; };

// ── Axios instance ─────────────────────────────────────────────────────────────
const api = axios.create({
  baseURL:         BASE_URL,
  timeout:         15000,
  withCredentials: true,   // Required: sends HttpOnly cookie on every request
  headers: { 'Content-Type': 'application/json' },
});

// Attach access token to every outgoing request
api.interceptors.request.use((config) => {
  if (accessToken) config.headers.Authorization = `Bearer ${accessToken}`;
  return config;
});

// Token refresh queue — prevents thundering herd on 401
let isRefreshing = false;
let failedQueue  = [];
const processQueue = (err, token = null) => {
  failedQueue.forEach(p => err ? p.reject(err) : p.resolve(token));
  failedQueue = [];
};

api.interceptors.response.use(
  res => res,
  async err => {
    const orig = err.config;

    if (err.response?.status === 401 && !orig._retry) {
      // If already refreshing, queue this request
      if (isRefreshing) {
        return new Promise((res, rej) => failedQueue.push({ resolve: res, reject: rej }))
          .then(token => {
            orig.headers.Authorization = `Bearer ${token}`;
            return api(orig);
          });
      }

      orig._retry   = true;
      isRefreshing  = true;

      try {
        // SEC-01: No refreshToken body param — cookie is sent automatically
        const { data } = await axios.post(
          `${BASE_URL}/auth/refresh`,
          {},
          { withCredentials: true }
        );
        setAccessToken(data.accessToken);
        processQueue(null, data.accessToken);
        orig.headers.Authorization = `Bearer ${data.accessToken}`;
        return api(orig);
      } catch (e) {
        processQueue(e, null);
        clearAccessToken();
        window.dispatchEvent(new Event('fh:session-expired'));
        return Promise.reject(e);
      } finally {
        isRefreshing = false;
      }
    }

    // Rate limit — surface user-friendly message
    if (err.response?.status === 429) {
      const retryAfter = err.response.headers['retry-after'];
      const wait = retryAfter ? ` Please wait ${retryAfter} seconds.` : ' Please wait a moment.';
      err.response.data = { error: `Too many requests.${wait}` };
    }

    // Normalize express-validator error arrays into a single error string
    // so existing onError handlers that read e.response.data.error work automatically
    if (Array.isArray(err.response?.data?.errors)) {
      const msgs = err.response.data.errors.map(v => v.msg).filter(Boolean);
      if (msgs.length) err.response.data.error = msgs.join('; ');
    }

    // LOW-SEC FIX: Sanitize error strings before they reach UI components.
    // Truncate to prevent excessively long messages; strip any accidental HTML.
    if (typeof err.response?.data?.error === 'string') {
      err.response.data.error = err.response.data.error.replace(/<[^>]*>/g, '').slice(0, 300);
    }

    return Promise.reject(err);
  }
);

// ── Auth API ────────────────────────────────────────────────────────────────────
export const authApi = {
  login:   (email, password) => api.post('/auth/login', { email, password }),
  // SEC-01: logout no longer sends refreshToken in body — cookie is cleared server-side
  logout:  ()                => api.post('/auth/logout', {}),
  me:      ()                => api.get('/auth/me'),
};

export const dashboardApi = {
  stats: () => api.get('/dashboard/stats'),
};

export const buildingsApi = {
  list: () => api.get('/buildings'),
};

export const assetsApi = {
  list:   (params)     => api.get('/assets', { params }),
  get:    (id)         => api.get(`/assets/${id}`),
  create: (data)       => api.post('/assets', data),
  update: (id, data)   => api.patch(`/assets/${id}`, data),
  delete: (id)         => api.delete(`/assets/${id}`),
};

export const workOrdersApi = {
  list:            (params)           => api.get('/workorders', { params }),
  get:             (id)               => api.get(`/workorders/${id}`),
  create:          (data)             => api.post('/workorders', data),
  update:          (id, data)         => api.patch(`/workorders/${id}`, data),
  delete:          (id)               => api.delete(`/workorders/${id}`),
  toggleChecklist: (id, itemId, done) => api.patch(`/workorders/${id}/checklist/${itemId}`, { done }),
};

export const inventoryApi = {
  list:   (params)   => api.get('/inventory', { params }),
  get:    (id)       => api.get(`/inventory/${id}`),
  create: (data)     => api.post('/inventory', data),
  update: (id, data) => api.patch(`/inventory/${id}`, data),
  delete: (id)       => api.delete(`/inventory/${id}`),
};

export const vendorsApi = {
  list:   (params)   => api.get('/vendors', { params }),
  get:    (id)       => api.get(`/vendors/${id}`),
  create: (data)     => api.post('/vendors', data),
  update: (id, data) => api.patch(`/vendors/${id}`, data),
  delete: (id)       => api.delete(`/vendors/${id}`),
};

export const requestsApi = {
  list:    (params)   => api.get('/requests', { params }),
  get:     (id)       => api.get(`/requests/${id}`),
  create:  (data)     => api.post('/requests', data),
  update:  (id, data) => api.patch(`/requests/${id}`, data),
  delete:  (id)       => api.delete(`/requests/${id}`),
  convert: (id)       => api.post(`/requests/${id}/convert`),
};

export const complianceApi = {
  list:   (params)   => api.get('/compliance', { params }),
  get:    (id)       => api.get(`/compliance/${id}`),
  create: (data)     => api.post('/compliance', data),
  update: (id, data) => api.patch(`/compliance/${id}`, data),
  delete: (id)       => api.delete(`/compliance/${id}`),
};

export const pmSchedulesApi = {
  list:    (params)   => api.get('/pmschedules', { params }),
  get:     (id)       => api.get(`/pmschedules/${id}`),
  create:  (data)     => api.post('/pmschedules', data),
  update:  (id, data) => api.patch(`/pmschedules/${id}`, data),
  delete:  (id)       => api.delete(`/pmschedules/${id}`),
  trigger: (id)       => api.post(`/pmschedules/${id}/trigger`),
};

export const inventoryItemsApi = inventoryApi; // alias

export const procurementApi = {
  list:    (params)   => api.get('/procurement', { params }),
  get:     (id)       => api.get(`/procurement/${id}`),
  create:  (data)     => api.post('/procurement', data),
  update:  (id, data) => api.patch(`/procurement/${id}`, data),
  delete:  (id)       => api.delete(`/procurement/${id}`),
  submit:  (id)       => api.post(`/procurement/${id}/submit`),
  approve: (id)       => api.post(`/procurement/${id}/approve`),
};

export const warrantiesApi = {
  list:   (params)   => api.get('/warranties', { params }),
  get:    (id)       => api.get(`/warranties/${id}`),
  create: (data)     => api.post('/warranties', data),
  update: (id, data) => api.patch(`/warranties/${id}`, data),
  delete: (id)       => api.delete(`/warranties/${id}`),
};

export const iotApi = {
  list:     (params)    => api.get('/iot', { params }),
  summary:  ()          => api.get('/iot/summary'),
  readings: (id, hours) => api.get(`/iot/${id}/readings`, { params: { hours } }),
  update:   (id, data)  => api.patch(`/iot/${id}`, data),
  ingest:   (data)      => api.post('/iot/ingest', data),
};

export const leasesApi = {
  list:   (params)   => api.get('/leases', { params }),
  get:    (id)       => api.get(`/leases/${id}`),
  create: (data)     => api.post('/leases', data),
  update: (id, data) => api.patch(`/leases/${id}`, data),
  delete: (id)       => api.delete(`/leases/${id}`),
};

export const capitalApi = {
  list:   (params)   => api.get('/capital', { params }),
  get:    (id)       => api.get(`/capital/${id}`),
  create: (data)     => api.post('/capital', data),
  update: (id, data) => api.patch(`/capital/${id}`, data),
  delete: (id)       => api.delete(`/capital/${id}`),
};

export const keysApi = {
  list:     (params)         => api.get('/keys', { params }),
  get:      (id)             => api.get(`/keys/${id}`),
  create:   (data)           => api.post('/keys', data),
  update:   (id, data)       => api.patch(`/keys/${id}`, data),
  delete:   (id)             => api.delete(`/keys/${id}`),
  checkout: (id, data)       => api.post(`/keys/${id}/checkout`, data),
  return:   (id)             => api.post(`/keys/${id}/return`),
};

export const analyticsApi = {
  kpis:                   (period = '12') => api.get('/analytics/summary',          { params: { period } }),
  woTrend:                (period = '12') => api.get('/analytics/wo-trend',         { params: { period } }),
  woPriority:             ()              => api.get('/analytics/wo-backlog'),
  woByBuilding:           ()              => api.get('/analytics/wo-by-building'),
  healthDistribution:     ()              => api.get('/analytics/asset-health'),
  costByCategory:         (period = '12') => api.get('/analytics/cost-by-category', { params: { period } }),
  costTrend:              (period = '12') => api.get('/analytics/cost-trend',       { params: { period } }),
  pmComplianceByBuilding: ()              => api.get('/analytics/pm-compliance'),
};

export const usersApi = {
  list:   (params)   => api.get('/users', { params }),
  create: (data)     => api.post('/users', data),
  update: (id, data) => api.patch(`/users/${id}`, data),
  delete: (id)       => api.delete(`/users/${id}`),
};

export const sessionApi = {
  list:      ()   => api.get('/auth/sessions'),
  revoke:    (id) => api.delete(`/auth/sessions/${id}`),
  // SEC-01: no refreshToken in body — cookie handled by browser
  revokeAll: ()   => api.delete('/auth/sessions'),
};

export const auditApi = {
  list: (params) => api.get('/audit', { params }),
};

export const notificationsApi = {
  list:     ()   => api.get('/notifications'),
  markRead: (id) => api.patch(`/notifications/${id}/read`),
  readAll:  ()   => api.patch('/notifications/read-all'),
};

export const preferencesApi = {
  get:    ()     => api.get('/preferences'),
  update: (data) => api.put('/preferences', data),
};

export const calendarApi = {
  events:  (params)     => api.get('/calendar/events', { params }),
  summary: ()           => api.get('/calendar/summary'),
  create:  (data)       => api.post('/calendar/events', data),
  update:  (id, data)   => api.patch(`/calendar/events/${id}`, data),
  delete:  (id)         => api.delete(`/calendar/events/${id}`),
};

export const searchApi = {
  global: (q) => api.get('/search', { params: { q } }),
};

export const changePasswordApi = {
  change: (currentPassword, newPassword) =>
    api.post('/auth/change-password', { currentPassword, newPassword }),
};

export const apiKeysApi = {
  list:   ()         => api.get('/auth/api-keys'),
  create: (data)     => api.post('/auth/api-keys', data),
  revoke: (id)       => api.delete(`/auth/api-keys/${id}`),
  rename: (id, name) => api.patch(`/auth/api-keys/${id}`, { name }),
};

export const importApi = {
  uploadCSV: (type, file, onProgress) => {
    const form = new FormData();
    form.append('file', file);
    return api.post(`/import/${type}`, form, {
      headers: { 'Content-Type': 'multipart/form-data' },
      onUploadProgress: onProgress,
    });
  },
  downloadTemplate: (type) =>
    api.get(`/import/template/${type}`, { responseType: 'blob' }),
};

export const mfaApi = {
  status:           ()                 => api.get('/auth/mfa/status'),
  setup:            ()                 => api.post('/auth/mfa/setup'),
  verify:           (token)            => api.post('/auth/mfa/verify', { token }),
  disable:          (t, pw)            => api.post('/auth/mfa/disable', { token: t, password: pw }),
  validate:         (mfa_token, token) => api.post('/auth/mfa/validate', { mfa_token, token }),
  regenerateBackup: (token)            => api.post('/auth/mfa/backup/regenerate', { token }),
};

export const reportsApi = {
  workOrder:   (id)        => api.get(`/reports/workorder/${id}`,  { responseType: 'blob' }),
  assets:      (params)    => api.get('/reports/assets',            { params, responseType: 'blob' }),
  maintenance: (days = 30) => api.get('/reports/maintenance',       { params: { days }, responseType: 'blob' }),
  compliance:  ()          => api.get('/reports/compliance',        { responseType: 'blob' }),
};

export const downloadBlob = (blob, filename) => {
  const url = URL.createObjectURL(blob);
  Object.assign(document.createElement('a'), { href: url, download: filename }).click();
  URL.revokeObjectURL(url);
};

export default api;

// ── serviceX Feature Port APIs (v2.40.0) ─────────────────────

export const safetyApi = {
  list:               (params)     => api.get('/safety', { params }),
  kpis:               ()           => api.get('/safety/kpis'),
  get:                (id)         => api.get(`/safety/${id}`),
  create:             (data)       => api.post('/safety', data),
  update:             (id, data)   => api.patch(`/safety/${id}`, data),
  delete:             (id)         => api.delete(`/safety/${id}`),
  addCorrectiveAction:(id, data)   => api.post(`/safety/${id}/corrective-actions`, data),
  updateCA:           (caId, data) => api.patch(`/safety/ca/${caId}`, data),
};

export const trainingApi = {
  requirements:       (params)     => api.get('/training/requirements', { params }),
  addRequirement:     (data)       => api.post('/training/requirements', data),
  deleteRequirement:  (id)         => api.delete(`/training/requirements/${id}`),
  certifications:     (params)     => api.get('/training/certifications', { params }),
  addCert:            (data)       => api.post('/training/certifications', data),
  updateCert:         (id, data)   => api.patch(`/training/certifications/${id}`, data),
  deleteCert:         (id)         => api.delete(`/training/certifications/${id}`),
  records:            (params)     => api.get('/training/records', { params }),
  addRecord:          (data)       => api.post('/training/records', data),
  updateRecord:       (id, data)   => api.patch(`/training/records/${id}`, data),
  deleteRecord:       (id)         => api.delete(`/training/records/${id}`),
  matrix:             ()           => api.get('/training/matrix'),
  expiring:           (days)       => api.get('/training/expiring', { params: { days } }),
};

export const timeLaborApi = {
  list:    (params)     => api.get('/timelabor', { params }),
  summary: ()           => api.get('/timelabor/summary'),
  create:  (data)       => api.post('/timelabor', data),
  update:  (id, data)   => api.patch(`/timelabor/${id}`, data),
  delete:  (id)         => api.delete(`/timelabor/${id}`),
};

export const changeOrdersApi = {
  list:   (params)     => api.get('/changeorders', { params }),
  get:    (id)         => api.get(`/changeorders/${id}`),
  create: (data)       => api.post('/changeorders', data),
  update: (id, data)   => api.patch(`/changeorders/${id}`, data),
  delete: (id)         => api.delete(`/changeorders/${id}`),
};

export const fieldReportsApi = {
  list:              (params)           => api.get('/fieldreports', { params }),
  get:               (id)               => api.get(`/fieldreports/${id}`),
  create:            (data)             => api.post('/fieldreports', data),
  update:            (id, data)         => api.patch(`/fieldreports/${id}`, data),
  updateChecklistItem: (rId, iId, data) => api.patch(`/fieldreports/${rId}/checklist-items/${iId}`, data),
  delete:            (id)               => api.delete(`/fieldreports/${id}`),
};

export const punchListApi = {
  list:       (params)         => api.get('/punchlist', { params }),
  get:        (id)             => api.get(`/punchlist/${id}`),
  create:     (data)           => api.post('/punchlist', data),
  update:     (id, data)       => api.patch(`/punchlist/${id}`, data),
  updateItem: (plId, iId, data)=> api.patch(`/punchlist/${plId}/items/${iId}`, data),
  delete:     (id)             => api.delete(`/punchlist/${id}`),
};

export const quotesApi = {
  list:   (params)     => api.get('/quotes', { params }),
  get:    (id)         => api.get(`/quotes/${id}`),
  create: (data)       => api.post('/quotes', data),
  update: (id, data)   => api.patch(`/quotes/${id}`, data),
  delete: (id)         => api.delete(`/quotes/${id}`),
};

export const integrationsApi = {
  list:            ()           => api.get('/integrations'),
  save:            (id, data)   => api.put(`/integrations/${id}`, data),
  sync:            (id)         => api.post(`/integrations/${id}/sync`),
  webhooks:        ()           => api.get('/integrations/webhooks'),
  addWebhook:      (data)       => api.post('/integrations/webhooks', data),
  deleteWebhook:   (id)         => api.delete(`/integrations/webhooks/${id}`),
};

export const clientPortalApi = {
  tokens:       ()           => api.get('/portal/tokens'),
  createToken:  (data)       => api.post('/portal/tokens', data),
  updateToken:  (id, data)   => api.patch(`/portal/tokens/${id}`, data),
  deleteToken:  (id)         => api.delete(`/portal/tokens/${id}`),
  publicView:   (token)      => api.get('/portal/view', { params: { token } }),
};

export const progressApi = {
  list:   (params)     => api.get('/progress', { params }),
  create: (data)       => api.post('/progress', data),
  update: (id, data)   => api.patch(`/progress/${id}`, data),
  delete: (id)         => api.delete(`/progress/${id}`),
};

export const vendorVisitsApi = {
  list:             (params)       => api.get('/vendorvisits', { params }),
  stats:            ()             => api.get('/vendorvisits/stats'),
  get:              (id)           => api.get(`/vendorvisits/${id}`),
  create:           (data)         => api.post('/vendorvisits', data),
  update:           (id, data)     => api.patch(`/vendorvisits/${id}`, data),
  delete:           (id)           => api.delete(`/vendorvisits/${id}`),
  // Timeline
  addNote:          (id, data)     => api.post(`/vendorvisits/${id}/timeline`, data),
  // Checklist
  updateChecklist:  (id, iid, data) => api.patch(`/vendorvisits/${id}/checklist/${iid}`, data),
  // SOW
  createSow:        (id, data)     => api.post(`/vendorvisits/${id}/sow`, data),
  approveSow:       (id, sowId)    => api.patch(`/vendorvisits/${id}/sow/${sowId}/approve`),
  // AI
  generateSow:      (data)         => api.post('/vendorvisits/ai/generate-sow', data),
};

export const sowRfqApi = {
  list:          (params)       => api.get('/sowrfq', { params }),
  stats:         ()             => api.get('/sowrfq/stats'),
  get:           (id)           => api.get(`/sowrfq/${id}`),
  create:        (data)         => api.post('/sowrfq', data),
  update:        (id, data)     => api.patch(`/sowrfq/${id}`, data),
  delete:        (id)           => api.delete(`/sowrfq/${id}`),
  // Sections
  saveSections:  (id, sections) => api.patch(`/sowrfq/${id}/sections`, { sections }),
  // RFQ workflow
  inviteVendors: (id, vendors)  => api.post(`/sowrfq/${id}/invitations`, { vendors }),
  updateInvitation: (id, invId, data) => api.patch(`/sowrfq/${id}/invitations/${invId}`, data),
  submitResponse:(id, data)     => api.post(`/sowrfq/${id}/responses`, data),
  compare:       (id)           => api.get(`/sowrfq/${id}/compare`),
  award:         (id, data)     => api.post(`/sowrfq/${id}/award`, data),
  addNote:       (id, data)     => api.post(`/sowrfq/${id}/timeline`, data),
  // AI generation
  generateSow:   (data)         => api.post('/sowrfq/ai/generate', data),
};
