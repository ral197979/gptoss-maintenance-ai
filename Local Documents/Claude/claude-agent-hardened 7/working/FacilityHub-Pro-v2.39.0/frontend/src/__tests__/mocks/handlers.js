/**
 * FacilityHub Pro — MSW (Mock Service Worker) API Handlers
 *
 * Provides realistic mock responses for all API endpoints.
 * Used in frontend Vitest tests to intercept HTTP calls made by the
 * real axios client, allowing tests to run without a live backend.
 *
 * Usage in a test file:
 *   import { setupServer } from 'msw/node';
 *   import { handlers } from '../../__tests__/mocks/handlers';
 *   const server = setupServer(...handlers);
 *   beforeAll(() => server.listen({ onUnhandledRequest: 'warn' }));
 *   afterEach(() => server.resetHandlers());
 *   afterAll(() => server.close());
 */
import { http, HttpResponse } from 'msw';

const API = '/api';

// ── Fixtures ─────────────────────────────────────────────────
export const fixtures = {
  user: (role = 'admin') => ({
    id:        `user-${role}-id`,
    name:      `Test ${role.replace('_', ' ')}`,
    email:     `${role}@facilityhub.test`,
    role,
    is_active: true,
    last_login: new Date().toISOString(),
    created_at: '2024-01-01T00:00:00Z',
  }),

  tokens: () => ({
    accessToken:  'mock-access-token-header.payload.signature',
    refreshToken: 'mock-refresh-token-header.payload.signature',
  }),

  asset: (overrides = {}) => ({
    id:         'asset-uuid-1',
    asset_tag:  'HVAC-001',
    name:       'Rooftop HVAC Unit',
    category:   'HVAC',
    status:     'operational',
    health_score: 92,
    building_id: 'bldg-1',
    building_name: 'HQ Tower',
    next_maintenance: null,
    created_at: '2024-01-15T10:00:00Z',
    ...overrides,
  }),

  workOrder: (overrides = {}) => ({
    id:           'wo-uuid-1',
    wo_number:    'WO-2026-00001',
    title:        'Fix HVAC Unit',
    status:       'open',
    priority:     'high',
    type:         'corrective',
    building_id:  'bldg-1',
    building_name: 'HQ Tower',
    asset_tag:    'HVAC-001',
    asset_name:   'Rooftop HVAC Unit',
    assigned_to_name: null,
    labor_cost:   0,
    parts_cost:   0,
    created_at:   '2026-01-01T09:00:00Z',
    ...overrides,
  }),

  calendarEvent: (overrides = {}) => ({
    id:          'ev-event-uuid-1',
    source_id:   'event-uuid-1',
    source_type: 'event',
    title:       'Monthly Safety Meeting',
    start:       '2026-02-15',
    end:         null,
    allDay:      true,
    color:       '#6B7280',
    meta: { description: 'All-hands safety review', location: 'Conference Room A', building: 'HQ Tower' },
    url:         null,
    ...overrides,
  }),

  building: (overrides = {}) => ({
    id:   'bldg-1',
    name: 'HQ Tower',
    address: '123 Main St',
    city: 'Manchester',
    ...overrides,
  }),
};

// ── Paginated response helper ─────────────────────────────────
const paged = (data, page = 1, limit = 25) => ({
  data,
  total: data.length,
  page:  parseInt(page),
  limit: parseInt(limit),
});

// ── Auth handlers ─────────────────────────────────────────────
export const authHandlers = [
  http.post(`${API}/auth/login`, async ({ request }) => {
    const { email, password } = await request.json();
    if (!email || !password || password.length < 6) {
      return HttpResponse.json({ errors: [{ msg: 'Invalid credentials' }] }, { status: 400 });
    }
    if (password === 'wrong-password') {
      return HttpResponse.json({ error: 'Invalid email or password' }, { status: 401 });
    }
    const role = email.split('@')[0]; // admin@... → 'admin'
    return HttpResponse.json({
      ...fixtures.tokens(),
      user: fixtures.user(role in { admin:1, facility_manager:1, operations_manager:1, technician:1, viewer:1 } ? role : 'admin'),
    });
  }),

  http.post(`${API}/auth/logout`, () =>
    HttpResponse.json({ message: 'Logged out successfully' })
  ),

  http.post(`${API}/auth/refresh`, async ({ request }) => {
    const { refreshToken } = await request.json();
    if (!refreshToken || refreshToken === 'expired-token') {
      return HttpResponse.json({ error: 'Invalid refresh token' }, { status: 401 });
    }
    return HttpResponse.json(fixtures.tokens());
  }),

  http.get(`${API}/auth/me`, ({ request }) => {
    const auth = request.headers.get('Authorization');
    if (!auth) return HttpResponse.json({ error: 'No token provided' }, { status: 401 });
    return HttpResponse.json(fixtures.user('admin'));
  }),
];

// ── Asset handlers ────────────────────────────────────────────
export const assetHandlers = [
  http.get(`${API}/assets`, ({ request }) => {
    const url    = new URL(request.url);
    const page   = url.searchParams.get('page') || 1;
    const limit  = Math.min(100, url.searchParams.get('limit') || 25);
    const search = url.searchParams.get('search') || '';
    const assets = [
      fixtures.asset(),
      fixtures.asset({ id: 'asset-uuid-2', asset_tag: 'PUMP-001', name: 'Cooling Pump', category: 'HVAC' }),
      fixtures.asset({ id: 'asset-uuid-3', asset_tag: 'ELEC-001', name: 'Main Panel', category: 'Electrical' }),
    ].filter(a => !search || a.name.toLowerCase().includes(search.toLowerCase()) || a.asset_tag.toLowerCase().includes(search.toLowerCase()));
    return HttpResponse.json(paged(assets, page, limit));
  }),

  http.get(`${API}/assets/:id`, ({ params }) => {
    if (params.id === 'nonexistent') {
      return HttpResponse.json({ error: 'Asset not found' }, { status: 404 });
    }
    return HttpResponse.json(fixtures.asset({ id: params.id }));
  }),

  http.post(`${API}/assets`, async ({ request }) => {
    const body = await request.json();
    if (!body.asset_tag || !body.name || !body.category) {
      return HttpResponse.json({ errors: [{ msg: 'Required fields missing' }] }, { status: 400 });
    }
    return HttpResponse.json(fixtures.asset({ ...body, id: 'new-asset-uuid' }), { status: 201 });
  }),

  http.patch(`${API}/assets/:id`, async ({ params, request }) => {
    if (params.id === 'nonexistent') {
      return HttpResponse.json({ error: 'Asset not found' }, { status: 404 });
    }
    const body = await request.json();
    if (body.status && !['operational','maintenance','offline','decommissioned'].includes(body.status)) {
      return HttpResponse.json({ errors: [{ msg: 'Invalid status' }] }, { status: 400 });
    }
    return HttpResponse.json(fixtures.asset({ id: params.id, ...body }));
  }),

  http.delete(`${API}/assets/:id`, ({ params }) => {
    if (params.id === 'nonexistent') {
      return HttpResponse.json({ error: 'Asset not found' }, { status: 404 });
    }
    return HttpResponse.json({ message: 'Deleted successfully', id: params.id });
  }),
];

// ── Work Order handlers ───────────────────────────────────────
export const workOrderHandlers = [
  http.get(`${API}/workorders`, ({ request }) => {
    const url   = new URL(request.url);
    const page  = url.searchParams.get('page') || 1;
    const limit = Math.min(100, url.searchParams.get('limit') || 25);
    const wos   = [
      fixtures.workOrder(),
      fixtures.workOrder({ id: 'wo-uuid-2', wo_number: 'WO-2026-00002', priority: 'medium', status: 'in_progress' }),
    ];
    return HttpResponse.json(paged(wos, page, limit));
  }),

  http.get(`${API}/workorders/:id`, ({ params }) => {
    if (params.id === 'nonexistent') {
      return HttpResponse.json({ error: 'Work order not found' }, { status: 404 });
    }
    return HttpResponse.json(fixtures.workOrder({ id: params.id }));
  }),

  http.post(`${API}/workorders`, async ({ request }) => {
    const body = await request.json();
    if (!body.title) {
      return HttpResponse.json({ errors: [{ msg: 'Title required' }] }, { status: 400 });
    }
    return HttpResponse.json(fixtures.workOrder({ ...body, id: 'new-wo-uuid', wo_number: 'WO-2026-99999' }), { status: 201 });
  }),

  http.patch(`${API}/workorders/:id`, async ({ params, request }) => {
    if (params.id === 'nonexistent') {
      return HttpResponse.json({ error: 'Work order not found' }, { status: 404 });
    }
    const body = await request.json();
    return HttpResponse.json(fixtures.workOrder({ id: params.id, ...body }));
  }),

  http.delete(`${API}/workorders/:id`, ({ params }) => {
    return HttpResponse.json({ message: 'Deleted', id: params.id });
  }),
];

// ── Calendar handlers ─────────────────────────────────────────
export const calendarHandlers = [
  http.get(`${API}/calendar/events`, ({ request }) => {
    const url   = new URL(request.url);
    const type  = url.searchParams.get('type');
    const start = url.searchParams.get('start') || '2026-02-01';
    const end   = url.searchParams.get('end')   || '2026-03-14';
    const allEvents = [
      fixtures.calendarEvent(),
      {
        id: 'wo-wo-uuid-1', source_id: 'wo-uuid-1', source_type: 'work_order',
        title: 'WO-2026-00001: Fix HVAC Unit', start: '2026-02-10',
        allDay: true, color: '#3B82F6',
        meta: { status: 'open', priority: 'high', building: 'HQ Tower' }, url: '/workorders?highlight=wo-uuid-1',
      },
      {
        id: 'pm-pm-uuid-1', source_id: 'pm-uuid-1', source_type: 'pm_schedule',
        title: 'PM: Monthly HVAC Filter', start: '2026-02-20',
        allDay: true, color: '#10B981',
        meta: { asset: 'HVAC-001 — Rooftop HVAC', building: 'HQ Tower', frequency: '30d' }, url: '/pmschedules?highlight=pm-uuid-1',
      },
    ].filter(ev => !type || ev.source_type === type)
     .filter(ev => ev.start >= start && ev.start <= end);

    return HttpResponse.json({
      events: allEvents,
      range: { start, end },
      count: allEvents.length,
      colors: {
        work_order: '#3B82F6', pm_schedule: '#10B981',
        compliance: '#F59E0B', lease: '#8B5CF6',
        capital: '#EF4444',   event: '#6B7280',
      },
    });
  }),

  http.get(`${API}/calendar/summary`, () =>
    HttpResponse.json({
      wo_due_7d: 3, pm_due_30d: 7, compliance_30d: 2, lease_exp_30d: 1,
    })
  ),

  http.post(`${API}/calendar/events`, async ({ request }) => {
    const body = await request.json();
    if (!body.title || !body.start_date) {
      return HttpResponse.json({ errors: [{ msg: 'title and start_date required' }] }, { status: 400 });
    }
    return HttpResponse.json(fixtures.calendarEvent({ ...body, source_id: 'new-ev-uuid' }), { status: 201 });
  }),

  http.patch(`${API}/calendar/events/:id`, async ({ params, request }) => {
    if (params.id === 'nonexistent') {
      return HttpResponse.json({ error: 'Event not found' }, { status: 404 });
    }
    const body = await request.json();
    return HttpResponse.json({ id: params.id, ...body });
  }),

  http.delete(`${API}/calendar/events/:id`, ({ params }) => {
    if (params.id === 'nonexistent') {
      return HttpResponse.json({ error: 'Event not found' }, { status: 404 });
    }
    return HttpResponse.json({ message: 'Event deleted', id: params.id });
  }),
];

// ── Building / misc handlers ──────────────────────────────────
export const buildingHandlers = [
  http.get(`${API}/buildings`, () =>
    HttpResponse.json([
      fixtures.building(),
      fixtures.building({ id: 'bldg-2', name: 'South Campus', address: '456 Oak Ave' }),
    ])
  ),
];

export const dashboardHandlers = [
  http.get(`${API}/dashboard/stats`, () =>
    HttpResponse.json({
      open_workorders: 12, assets_total: 245, pm_compliance: 87.5,
      overdue_pm: 3, inventory_alerts: 5, active_vendors: 18,
    })
  ),
];

// ── All handlers combined ─────────────────────────────────────
export const handlers = [
  ...authHandlers,
  ...assetHandlers,
  ...workOrderHandlers,
  ...calendarHandlers,
  ...buildingHandlers,
  ...dashboardHandlers,
];
