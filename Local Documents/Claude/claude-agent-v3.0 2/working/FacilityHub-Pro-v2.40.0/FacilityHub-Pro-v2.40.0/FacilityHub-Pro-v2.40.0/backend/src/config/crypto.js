/**
 * Application-layer encryption for sensitive fields stored in the database.
 *
 * Algorithm : AES-256-GCM (authenticated encryption — detects tampering)
 * Key source : MFA_ENCRYPTION_KEY env var — 64 hex chars (32 bytes)
 *
 * Generate a key:
 *   node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"
 *
 * Format stored in DB:  <iv_hex>:<authTag_hex>:<ciphertext_hex>
 */
const crypto = require('crypto');
const logger = require('./logger');

const ALGORITHM = 'aes-256-gcm';
const IV_BYTES   = 12; // 96-bit IV recommended for GCM
const _TAG_BYTES = 16;

// Resolve and validate the encryption key once at startup.
// If missing in production, startup is intentionally aborted.
const resolveKey = () => {
  const hex = process.env.MFA_ENCRYPTION_KEY;
  if (!hex) {
    if (process.env.NODE_ENV === 'production') {
      logger.error('FATAL: MFA_ENCRYPTION_KEY is not set. Cannot start in production without it.');
      // eslint-disable-next-line no-process-exit
      process.exit(1);
    }
    // Dev/test: generate a random key per process start so tests don't need the env var.
    // This means dev MFA secrets are NOT recoverable across restarts — acceptable for dev.
    // NEVER rely on this in production.
    logger.warn('MFA_ENCRYPTION_KEY not set — using random ephemeral key. MFA secrets will not survive restart. Set this env var for persistent MFA.');
    return crypto.randomBytes(32);
  }
  if (hex.length !== 64 || !/^[0-9a-fA-F]+$/.test(hex)) {
    logger.error('FATAL: MFA_ENCRYPTION_KEY must be exactly 64 hex characters (32 bytes).');
    // eslint-disable-next-line no-process-exit
    process.exit(1);
  }
  return Buffer.from(hex, 'hex');
};

const KEY = resolveKey();

/**
 * Encrypt a plaintext string.
 * @param {string} plaintext
 * @returns {string}  "<iv>:<authTag>:<ciphertext>" — all hex-encoded
 */
const encrypt = (plaintext) => {
  const iv     = crypto.randomBytes(IV_BYTES);
  const cipher = crypto.createCipheriv(ALGORITHM, KEY, iv);
  const ct     = Buffer.concat([cipher.update(plaintext, 'utf8'), cipher.final()]);
  const tag    = cipher.getAuthTag();
  return `${iv.toString('hex')}:${tag.toString('hex')}:${ct.toString('hex')}`;
};

/**
 * Decrypt an encrypted string produced by encrypt().
 * @param {string} stored  "<iv>:<authTag>:<ciphertext>"
 * @returns {string}  original plaintext
 */
const decrypt = (stored) => {
  const parts = stored.split(':');
  if (parts.length !== 3) throw new Error('Invalid encrypted value format');
  const [ivHex, tagHex, ctHex] = parts;
  const iv      = Buffer.from(ivHex, 'hex');
  const tag     = Buffer.from(tagHex, 'hex');
  const ct      = Buffer.from(ctHex, 'hex');
  const decipher = crypto.createDecipheriv(ALGORITHM, KEY, iv);
  decipher.setAuthTag(tag);
  return Buffer.concat([decipher.update(ct), decipher.final()]).toString('utf8');
};

/**
 * Returns true if the value looks like an encrypted blob (iv:tag:ct).
 * Used during migration to skip already-encrypted rows.
 */
const isEncrypted = (value) =>
  typeof value === 'string' && value.split(':').length === 3 &&
  value.split(':').every(p => /^[0-9a-fA-F]+$/.test(p));

module.exports = { encrypt, decrypt, isEncrypted };
