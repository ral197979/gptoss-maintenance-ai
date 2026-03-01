/**
 * Offline Sync Manager - CoachConnect v5.5.0
 * Handles background synchronization of offline data
 */

import { db, STORES } from './indexedDB';

class OfflineSyncManager {
  constructor() {
    this.syncing = false;
    this.syncInterval = null;
    this.listeners = [];
  }

  // Start automatic sync
  start(intervalMs = 30000) {
    if (this.syncInterval) {
      clearInterval(this.syncInterval);
    }

    // Sync immediately
    this.sync();

    // Then sync periodically
    this.syncInterval = setInterval(() => {
      this.sync();
    }, intervalMs);
  }

  // Stop automatic sync
  stop() {
    if (this.syncInterval) {
      clearInterval(this.syncInterval);
      this.syncInterval = null;
    }
  }

  // Main sync function
  async sync() {
    if (this.syncing) {
      // Sync already in progress
      return;
    }

    if (!navigator.onLine) {
      // Offline - skipping sync
      return;
    }

    try {
      this.syncing = true;
      this.notifyListeners('sync_started');

      const pendingItems = await db.getPendingSyncItems();
      // Syncing pending items

      let successCount = 0;
      let errorCount = 0;

      for (const item of pendingItems) {
        try {
          await this.syncItem(item);
          await db.markSynced(item.id);
          successCount++;
        } catch (error) {
          console.error(`Failed to sync item ${item.id}:`, error);
          await db.incrementRetry(item.id);
          errorCount++;

          // Remove from queue if too many retries
          if (item.retries >= 5) {
            console.warn(`Removing item ${item.id} after 5 failed retries`);
            await db.delete(STORES.SYNC_QUEUE, item.id);
          }
        }
      }

      // Sync complete notification sent via listeners
      this.notifyListeners('sync_completed', { successCount, errorCount });

    } catch (error) {
      console.error('Sync failed:', error);
      this.notifyListeners('sync_error', error);
    } finally {
      this.syncing = false;
    }
  }

  // Sync individual item
  async syncItem(item) {
    const { type, action, data } = item;

    // Import API services dynamically to avoid circular dependencies
    const api = await import('../services/api');

    switch (type) {
      case 'message':
        return this.syncMessage(action, data, api);
      
      case 'transaction':
        return this.syncTransaction(action, data, api);
      
      case 'listing':
        return this.syncListing(action, data, api);
      
      case 'profile':
        return this.syncProfile(action, data, api);
      
      default:
        throw new Error(`Unknown sync type: ${type}`);
    }
  }

  // Sync message
  async syncMessage(action, data, api) {
    switch (action) {
      case 'create':
        const response = await api.default.post(`/messages/${data.conversation_id}`, {
          content: data.content
        });
        // Update local message with server ID
        await db.delete(STORES.MESSAGES, data.id);
        await db.put(STORES.MESSAGES, response.data);
        return response;
      
      case 'delete':
        return api.default.delete(`/messages/${data.id}`);
      
      default:
        throw new Error(`Unknown message action: ${action}`);
    }
  }

  // Sync transaction
  async syncTransaction(action, data, api) {
    switch (action) {
      case 'create':
        return api.default.post('/transactions', data);
      
      case 'update':
        return api.default.put(`/transactions/${data.id}`, data);
      
      default:
        throw new Error(`Unknown transaction action: ${action}`);
    }
  }

  // Sync listing
  async syncListing(action, data, api) {
    switch (action) {
      case 'create':
        return api.default.post('/listings', data);
      
      case 'update':
        return api.default.put(`/listings/${data.id}`, data);
      
      case 'delete':
        return api.default.delete(`/listings/${data.id}`);
      
      default:
        throw new Error(`Unknown listing action: ${action}`);
    }
  }

  // Sync profile
  async syncProfile(action, data, api) {
    if (action === 'update') {
      return api.default.put('/users/profile', data);
    }
    return Promise.resolve();
  }

  // Cache data from API
  async cacheData(type, data) {
    const storeName = this.getStoreName(type);
    
    if (Array.isArray(data)) {
      return db.bulkPut(storeName, data);
    } else {
      return db.put(storeName, data);
    }
  }

  // Get cached data
  async getCachedData(type, id = null) {
    const storeName = this.getStoreName(type);
    
    if (id) {
      return db.get(storeName, id);
    } else {
      return db.getAll(storeName);
    }
  }

  // Get store name from type
  getStoreName(type) {
    switch (type) {
      case 'listing':
      case 'listings':
        return STORES.LISTINGS;
      
      case 'message':
      case 'messages':
        return STORES.MESSAGES;
      
      case 'conversation':
      case 'conversations':
        return STORES.CONVERSATIONS;
      
      case 'transaction':
      case 'transactions':
        return STORES.TRANSACTIONS;
      
      case 'user':
      case 'users':
        return STORES.USERS;
      
      case 'notification':
      case 'notifications':
        return STORES.NOTIFICATIONS;
      
      default:
        throw new Error(`Unknown type: ${type}`);
    }
  }

  // Queue action for sync
  async queueAction(type, action, data) {
    // Add temporary ID if creating
    if (action === 'create' && !data.id) {
      data.id = `temp_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`;
      data._isTemporary = true;
    }

    // Add to sync queue
    await db.addToSyncQueue(type, action, data);

    // Cache locally
    const storeName = this.getStoreName(type);
    await db.put(storeName, data);

    // Try immediate sync if online
    if (navigator.onLine) {
      setTimeout(() => this.sync(), 1000);
    }

    return data;
  }

  // Event listeners
  addListener(callback) {
    this.listeners.push(callback);
  }

  removeListener(callback) {
    this.listeners = this.listeners.filter(l => l !== callback);
  }

  notifyListeners(event, data) {
    this.listeners.forEach(callback => {
      try {
        callback(event, data);
      } catch (error) {
        console.error('Listener error:', error);
      }
    });
  }

  // Clear all offline data
  async clearCache() {
    await db.clear(STORES.LISTINGS);
    await db.clear(STORES.MESSAGES);
    await db.clear(STORES.CONVERSATIONS);
    await db.clear(STORES.TRANSACTIONS);
    await db.clear(STORES.USERS);
    await db.clear(STORES.NOTIFICATIONS);
    await db.clear(STORES.SYNC_QUEUE);
    // All offline data cleared
  }

  // Get sync status
  async getSyncStatus() {
    const pendingItems = await db.getPendingSyncItems();
    
    return {
      pending: pendingItems.length,
      syncing: this.syncing,
      online: navigator.onLine
    };
  }
}

// Export singleton instance
export const syncManager = new OfflineSyncManager();
export default OfflineSyncManager;
