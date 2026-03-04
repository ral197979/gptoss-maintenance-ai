/**
 * FacilityHub Pro — Structured Logger (Winston + Daily Rotate File)
 *
 * Log rotation configuration:
 *   - Rotates daily (configurable via LOG_ROTATE_FREQUENCY)
 *   - Retains 14 days of logs (configurable via LOG_RETAIN_DAYS)
 *   - Compresses rotated files with gzip
 *   - Caps per-file size at 20 MB (configurable via LOG_MAX_FILE_SIZE)
 *   - Test mode: fully silent, no file I/O
 *
 * Environment variables:
 *   LOG_LEVEL            = 'info' (default)
 *   LOG_DIR              = './logs' (default)
 *   LOG_MAX_FILE_SIZE    = '20m' (default)
 *   LOG_RETAIN_DAYS      = '14d' (default, rolling window of days)
 *   LOG_ROTATE_FREQUENCY = 'YYYY-MM-DD' (daily, default)
 */

const winston         = require('winston');
const DailyRotateFile = require('winston-daily-rotate-file');
const path            = require('path');

const isTest = process.env.NODE_ENV === 'test';
const isProd = process.env.NODE_ENV === 'production';

const LOG_DIR              = process.env.LOG_DIR              || path.join(process.cwd(), 'logs');
const LOG_MAX_FILE_SIZE    = process.env.LOG_MAX_FILE_SIZE    || '20m';
const LOG_RETAIN_DAYS      = process.env.LOG_RETAIN_DAYS      || '14d';
const LOG_ROTATE_FREQUENCY = process.env.LOG_ROTATE_FREQUENCY || 'YYYY-MM-DD';
const LOG_LEVEL            = process.env.LOG_LEVEL            || 'info';

// ── Formats ────────────────────────────────────────────────────
const baseFormat = winston.format.combine(
  winston.format.timestamp({ format: 'YYYY-MM-DDTHH:mm:ss.SSSZ' }),
  winston.format.errors({ stack: true })
);

const jsonFormat = winston.format.combine(baseFormat, winston.format.json());

const prettyFormat = winston.format.combine(
  baseFormat,
  winston.format.colorize({ all: false, message: true }),
  winston.format.printf(({ timestamp, level, message, ...meta }) => {
    const metaStr = Object.keys(meta).length
      ? ' ' + JSON.stringify(meta, null, 0)
      : '';
    return `${timestamp} [${level.toUpperCase().padEnd(5)}] ${message}${metaStr}`;
  })
);

// ── Transports ─────────────────────────────────────────────────
const transports = [];

if (!isTest) {
  transports.push(
    new winston.transports.Console({
      format: isProd ? jsonFormat : prettyFormat,
    })
  );
}

if (!isTest) {
  const rotateBase = {
    datePattern:   LOG_ROTATE_FREQUENCY,
    dirname:       LOG_DIR,
    zippedArchive: true,
    maxSize:       LOG_MAX_FILE_SIZE,
    maxFiles:      LOG_RETAIN_DAYS,
    createSymlink: true,
    auditFile:     path.join(LOG_DIR, '.rotation-audit.json'),
    format:        jsonFormat,
  };

  const combinedTransport = new DailyRotateFile({
    ...rotateBase,
    filename:    'facilityhub-%DATE%.log',
    symlinkName: 'facilityhub-current.log',
  });

  const errorTransport = new DailyRotateFile({
    ...rotateBase,
    level:       'error',
    filename:    'facilityhub-error-%DATE%.log',
    symlinkName: 'facilityhub-error-current.log',
  });

  [combinedTransport, errorTransport].forEach(t => {
    t.on('rotate',  (old, nw)  => logger.info('Log rotated',           { old, new: nw }));
    t.on('archive', (zip)      => logger.info('Log archived',           { zip }));
    t.on('delete',  (del)      => logger.info('Old log deleted',        { del }));
    t.on('error',   (err)      => process.stderr.write(`[logger] rotate error: ${err.message}\n`));
  });

  transports.push(combinedTransport, errorTransport);
}

// ── Logger instance ────────────────────────────────────────────
const logger = winston.createLogger({
  level:       isTest ? 'silent' : LOG_LEVEL,
  exitOnError: false,
  transports,
});

module.exports = logger;
