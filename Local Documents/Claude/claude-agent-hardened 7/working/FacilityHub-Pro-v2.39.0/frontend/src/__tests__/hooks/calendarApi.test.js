/**
 * Integration tests: calendarApi (frontend/src/api/client.js)
 *
 * Uses MSW to intercept real axios calls.
 * No mocking of the axios client itself — tests the real network layer.
 */
import { describe, it, expect, beforeEach } from 'vitest';
import axios from 'axios';
import { calendarApi, setTokens } from '../../api/client';

// Set a mock access token so axios includes Authorization header
beforeEach(() => {
  setTokens('mock-access-token', 'mock-refresh-token');
});

describe('calendarApi (via MSW)', () => {
  describe('events()', () => {
    it('returns an events array and metadata', async () => {
      const { data } = await calendarApi.events({ start: '2026-02-01', end: '2026-03-14' });
      expect(data).toHaveProperty('events');
      expect(Array.isArray(data.events)).toBe(true);
      expect(data).toHaveProperty('colors');
      expect(data).toHaveProperty('count');
    });

    it('returns events with required fields', async () => {
      const { data } = await calendarApi.events({ start: '2026-02-01', end: '2026-03-14' });
      if (data.events.length > 0) {
        const ev = data.events[0];
        expect(ev).toHaveProperty('id');
        expect(ev).toHaveProperty('source_type');
        expect(ev).toHaveProperty('title');
        expect(ev).toHaveProperty('start');
        expect(ev).toHaveProperty('color');
      }
    });

    it('filters by type when provided', async () => {
      const { data } = await calendarApi.events({
        start: '2026-02-01', end: '2026-03-14', type: 'work_order',
      });
      expect(data.events.every(ev => ev.source_type === 'work_order')).toBe(true);
    });

    it('returns empty array for type with no matches', async () => {
      const { data } = await calendarApi.events({
        start: '2026-02-01', end: '2026-03-14', type: 'capital',
      });
      expect(Array.isArray(data.events)).toBe(true);
    });
  });

  describe('summary()', () => {
    it('returns all four summary KPIs', async () => {
      const { data } = await calendarApi.summary();
      expect(data).toHaveProperty('wo_due_7d');
      expect(data).toHaveProperty('pm_due_30d');
      expect(data).toHaveProperty('compliance_30d');
      expect(data).toHaveProperty('lease_exp_30d');
    });

    it('returns numeric values', async () => {
      const { data } = await calendarApi.summary();
      expect(typeof data.wo_due_7d).toBe('number');
      expect(typeof data.pm_due_30d).toBe('number');
    });
  });

  describe('create()', () => {
    it('creates an event and returns it with source_type=event', async () => {
      const { data, status } = await calendarApi.create({
        title:      'Team Meeting',
        start_date: '2026-03-01',
        all_day:    true,
      });
      expect(status).toBe(201);
      expect(data.title).toBe('Team Meeting');
      expect(data.source_type).toBe('event');
    });

    it('throws on missing required fields', async () => {
      await expect(
        calendarApi.create({ description: 'No title or date' })
      ).rejects.toThrow();
    });
  });

  describe('update()', () => {
    it('updates an event and returns updated data', async () => {
      const { data } = await calendarApi.update('event-uuid-1', { title: 'Updated Title' });
      expect(data.title).toBe('Updated Title');
    });

    it('throws 404 for nonexistent event', async () => {
      await expect(
        calendarApi.update('nonexistent', { title: 'x' })
      ).rejects.toMatchObject({ response: { status: 404 } });
    });
  });

  describe('delete()', () => {
    it('deletes an event and returns confirmation', async () => {
      const { data } = await calendarApi.delete('event-uuid-1');
      expect(data.message).toContain('deleted');
    });

    it('throws 404 for nonexistent event', async () => {
      await expect(
        calendarApi.delete('nonexistent')
      ).rejects.toMatchObject({ response: { status: 404 } });
    });
  });
});

// ── Auth API sanity tests via MSW ─────────────────────────────
import { authApi } from '../../api/client';

describe('authApi (via MSW)', () => {
  it('login returns tokens and user', async () => {
    const { data } = await authApi.login('admin@facilityhub.test', 'password123');
    expect(data).toHaveProperty('accessToken');
    expect(data).toHaveProperty('refreshToken');
    expect(data.user.role).toBe('admin');
    expect(data.user).not.toHaveProperty('password_hash');
  });

  it('login rejects wrong password', async () => {
    await expect(
      authApi.login('admin@facilityhub.test', 'wrong-password')
    ).rejects.toMatchObject({ response: { status: 401 } });
  });

  it('login rejects short password (< 6 chars)', async () => {
    await expect(
      authApi.login('admin@facilityhub.test', 'abc')
    ).rejects.toMatchObject({ response: { status: 400 } });
  });
});
