/**
 * Shared MSW server instance for Vitest integration tests.
 *
 * Import this in tests that make real API calls via the axios client.
 *
 * Usage:
 *   import { server } from '../mocks/server';
 *   // server.listen/close/resetHandlers are called in setup.js
 */
import { setupServer } from 'msw/node';
import { handlers } from './handlers';

export const server = setupServer(...handlers);
