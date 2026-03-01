/**
 * CoachConnect Service Worker - v6.11.0
 * Progressive Web App service worker for offline support
 */

const CACHE_VERSION = 'coachconnect-v6.11.0';
const STATIC_CACHE = `${CACHE_VERSION}-static`;
const DYNAMIC_CACHE = `${CACHE_VERSION}-dynamic`;
const API_CACHE = `${CACHE_VERSION}-api`;

// Files to cache immediately
const STATIC_ASSETS = [
    '/',
    '/static/css/main.css',
    '/static/js/main.js',
    '/static/icons/icon-192x192.png',
    '/offline.html'
];

// Install - cache static assets
self.addEventListener('install', (event) => {
    console.log('[SW] Installing...', CACHE_VERSION);
    event.waitUntil(
        caches.open(STATIC_CACHE)
            .then(cache => cache.addAll(STATIC_ASSETS))
            .then(() => self.skipWaiting())
    );
});

// Activate - clean old caches
self.addEventListener('activate', (event) => {
    console.log('[SW] Activating...', CACHE_VERSION);
    event.waitUntil(
        caches.keys().then(keys =>
            Promise.all(
                keys.filter(key => key.startsWith('coachconnect-') && 
                    key !== STATIC_CACHE && key !== DYNAMIC_CACHE && key !== API_CACHE)
                    .map(key => caches.delete(key))
            )
        ).then(() => self.clients.claim())
    );
});

// Fetch - serve from cache when offline
self.addEventListener('fetch', (event) => {
    const url = new URL(event.request.url);
    
    // API: Network first
    if (url.pathname.startsWith('/api/')) {
        event.respondWith(
            fetch(event.request)
                .then(res => {
                    if (res.ok) {
                        const cache = caches.open(API_CACHE);
                        cache.then(c => c.put(event.request, res.clone()));
                    }
                    return res;
                })
                .catch(() => caches.match(event.request))
        );
        return;
    }
    
    // Static: Cache first
    event.respondWith(
        caches.match(event.request)
            .then(res => res || fetch(event.request))
    );
});

// Background Sync
self.addEventListener('sync', (event) => {
    if (event.tag === 'sync-queue') {
        event.waitUntil(syncOfflineQueue());
    }
});

async function syncOfflineQueue() {
    // Sync logic here
    console.log('[SW] Syncing offline queue');
}

// Push Notifications
self.addEventListener('push', (event) => {
    const data = event.data ? event.data.json() : {};
    event.waitUntil(
        self.registration.showNotification(data.title || 'CoachConnect', {
            body: data.body,
            icon: '/static/icons/icon-192x192.png',
            badge: '/static/icons/badge-72x72.png'
        })
    );
});

// Notification Click
self.addEventListener('notificationclick', (event) => {
    event.notification.close();
    event.waitUntil(clients.openWindow(event.notification.data?.url || '/'));
});
