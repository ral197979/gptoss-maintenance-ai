/**
 * IndexedDB Manager - CoachConnect v5.5.0
 * Offline data storage and synchronization
 */

const DB_NAME = 'CoachConnectDB';
const DB_VERSION = 1;

// Store names
const STORES = {
  LISTINGS: 'listings',
  MESSAGES: 'messages',
  CONVERSATIONS: 'conversations',
  TRANSACTIONS: 'transactions',
  USERS: 'users',
  SYNC_QUEUE: 'sync_queue',
  NOTIFICATIONS: 'notifications'
};

class IndexedDBManager {
  constructor() {
    this.db = null;
    this.isOpen = false;
  }

  // Initialize database
  async init() {
    return new Promise((resolve, reject) => {
      const request = indexedDB.open(DB_NAME, DB_VERSION);

      request.onerror = () => {
        console.error('Failed to open IndexedDB:', request.error);
        reject(request.error);
      };

      request.onsuccess = () => {
        this.db = request.result;
        this.isOpen = true;
        // IndexedDB initialized successfully
        resolve(this.db);
      };

      request.onupgradeneeded = (event) => {
        const db = event.target.result;

        // Create listings store
        if (!db.objectStoreNames.contains(STORES.LISTINGS)) {
          const listingStore = db.createObjectStore(STORES.LISTINGS, { keyPath: 'id' });
          listingStore.createIndex('user_id', 'user_id', { unique: false });
          listingStore.createIndex('category', 'category', { unique: false });
          listingStore.createIndex('updated_at', 'updated_at', { unique: false });
        }

        // Create messages store
        if (!db.objectStoreNames.contains(STORES.MESSAGES)) {
          const messageStore = db.createObjectStore(STORES.MESSAGES, { keyPath: 'id' });
          messageStore.createIndex('conversation_id', 'conversation_id', { unique: false });
          messageStore.createIndex('sender_id', 'sender_id', { unique: false });
          messageStore.createIndex('created_at', 'created_at', { unique: false });
        }

        // Create conversations store
        if (!db.objectStoreNames.contains(STORES.CONVERSATIONS)) {
          const conversationStore = db.createObjectStore(STORES.CONVERSATIONS, { keyPath: 'id' });
          conversationStore.createIndex('updated_at', 'updated_at', { unique: false });
        }

        // Create transactions store
        if (!db.objectStoreNames.contains(STORES.TRANSACTIONS)) {
          const transactionStore = db.createObjectStore(STORES.TRANSACTIONS, { keyPath: 'id' });
          transactionStore.createIndex('user_id', 'user_id', { unique: false });
          transactionStore.createIndex('status', 'status', { unique: false });
          transactionStore.createIndex('created_at', 'created_at', { unique: false });
        }

        // Create users store
        if (!db.objectStoreNames.contains(STORES.USERS)) {
          const userStore = db.createObjectStore(STORES.USERS, { keyPath: 'id' });
          userStore.createIndex('email', 'email', { unique: true });
        }

        // Create sync queue store
        if (!db.objectStoreNames.contains(STORES.SYNC_QUEUE)) {
          const syncStore = db.createObjectStore(STORES.SYNC_QUEUE, { 
            keyPath: 'id', 
            autoIncrement: true 
          });
          syncStore.createIndex('type', 'type', { unique: false });
          syncStore.createIndex('timestamp', 'timestamp', { unique: false });
          syncStore.createIndex('synced', 'synced', { unique: false });
        }

        // Create notifications store
        if (!db.objectStoreNames.contains(STORES.NOTIFICATIONS)) {
          const notificationStore = db.createObjectStore(STORES.NOTIFICATIONS, { keyPath: 'id' });
          notificationStore.createIndex('read', 'read', { unique: false });
          notificationStore.createIndex('created_at', 'created_at', { unique: false });
        }

        // Database schema created
      };
    });
  }

  // Generic CRUD operations
  async add(storeName, data) {
    if (!this.isOpen) await this.init();
    
    return new Promise((resolve, reject) => {
      const transaction = this.db.transaction([storeName], 'readwrite');
      const store = transaction.objectStore(storeName);
      const request = store.add(data);

      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  }

  async put(storeName, data) {
    if (!this.isOpen) await this.init();
    
    return new Promise((resolve, reject) => {
      const transaction = this.db.transaction([storeName], 'readwrite');
      const store = transaction.objectStore(storeName);
      const request = store.put(data);

      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  }

  async get(storeName, key) {
    if (!this.isOpen) await this.init();
    
    return new Promise((resolve, reject) => {
      const transaction = this.db.transaction([storeName], 'readonly');
      const store = transaction.objectStore(storeName);
      const request = store.get(key);

      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  }

  async getAll(storeName) {
    if (!this.isOpen) await this.init();
    
    return new Promise((resolve, reject) => {
      const transaction = this.db.transaction([storeName], 'readonly');
      const store = transaction.objectStore(storeName);
      const request = store.getAll();

      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  }

  async delete(storeName, key) {
    if (!this.isOpen) await this.init();
    
    return new Promise((resolve, reject) => {
      const transaction = this.db.transaction([storeName], 'readwrite');
      const store = transaction.objectStore(storeName);
      const request = store.delete(key);

      request.onsuccess = () => resolve();
      request.onerror = () => reject(request.error);
    });
  }

  async clear(storeName) {
    if (!this.isOpen) await this.init();
    
    return new Promise((resolve, reject) => {
      const transaction = this.db.transaction([storeName], 'readwrite');
      const store = transaction.objectStore(storeName);
      const request = store.clear();

      request.onsuccess = () => resolve();
      request.onerror = () => reject(request.error);
    });
  }

  // Query by index
  async getByIndex(storeName, indexName, value) {
    if (!this.isOpen) await this.init();
    
    return new Promise((resolve, reject) => {
      const transaction = this.db.transaction([storeName], 'readonly');
      const store = transaction.objectStore(storeName);
      const index = store.index(indexName);
      const request = index.getAll(value);

      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  }

  // Sync queue operations
  async addToSyncQueue(type, action, data) {
    const queueItem = {
      type,
      action,
      data,
      timestamp: Date.now(),
      synced: false,
      retries: 0
    };

    return this.add(STORES.SYNC_QUEUE, queueItem);
  }

  async getPendingSyncItems() {
    if (!this.isOpen) await this.init();
    
    return new Promise((resolve, reject) => {
      const transaction = this.db.transaction([STORES.SYNC_QUEUE], 'readonly');
      const store = transaction.objectStore(STORES.SYNC_QUEUE);
      const index = store.index('synced');
      const request = index.getAll(false);

      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  }

  async markSynced(queueId) {
    const item = await this.get(STORES.SYNC_QUEUE, queueId);
    if (item) {
      item.synced = true;
      item.syncedAt = Date.now();
      await this.put(STORES.SYNC_QUEUE, item);
    }
  }

  async incrementRetry(queueId) {
    const item = await this.get(STORES.SYNC_QUEUE, queueId);
    if (item) {
      item.retries += 1;
      item.lastRetry = Date.now();
      await this.put(STORES.SYNC_QUEUE, item);
    }
  }

  // Batch operations
  async bulkPut(storeName, dataArray) {
    if (!this.isOpen) await this.init();
    
    return new Promise((resolve, reject) => {
      const transaction = this.db.transaction([storeName], 'readwrite');
      const store = transaction.objectStore(storeName);
      
      let completed = 0;
      const errors = [];

      dataArray.forEach((data, index) => {
        const request = store.put(data);
        
        request.onsuccess = () => {
          completed++;
          if (completed === dataArray.length) {
            resolve({ success: completed, errors });
          }
        };
        
        request.onerror = () => {
          errors.push({ index, error: request.error });
          completed++;
          if (completed === dataArray.length) {
            resolve({ success: completed - errors.length, errors });
          }
        };
      });
    });
  }

  // Close database
  close() {
    if (this.db) {
      this.db.close();
      this.isOpen = false;
    }
  }
}

// Export singleton instance
export const db = new IndexedDBManager();
export { STORES };
export default IndexedDBManager;
