#!/usr/bin/env bash
##############################################################
# FacilityHub Pro — Pre-deploy Database Backup
# Usage: ./scripts/backup-db.sh
# Env:   DATABASE_URL or individual DB_* vars
#        BACKUP_DIR (default: /var/backups/facilityhub)
#        BACKUP_RETAIN_DAYS (default: 30)
#        BACKUP_ENCRYPTION_KEY — GPG passphrase for AES-256 encryption
#
# HIGH-SEC FIX:
#   - Uses .pgpass file instead of PGPASSWORD (visible in /proc)
#   - Encrypts backups with GPG symmetric AES-256 when key is set
##############################################################
set -euo pipefail

BACKUP_DIR="${BACKUP_DIR:-/var/backups/facilityhub}"
RETAIN_DAYS="${BACKUP_RETAIN_DAYS:-30}"
TIMESTAMP=$(date +%Y%m%d-%H%M%S)

# Determine file extension based on encryption
if [ -n "${BACKUP_ENCRYPTION_KEY:-}" ]; then
  FILENAME="facilityhub-db-backup-${TIMESTAMP}.sql.gz.gpg"
else
  FILENAME="facilityhub-db-backup-${TIMESTAMP}.sql.gz"
fi

mkdir -p "$BACKUP_DIR"

echo "[backup] Starting database backup → ${BACKUP_DIR}/${FILENAME}"

# HIGH-SEC FIX: Use .pgpass file instead of PGPASSWORD env var.
# PGPASSWORD is visible via /proc/<pid>/environ on Linux.
setup_pgpass() {
  local pgpass_file
  pgpass_file=$(mktemp)
  chmod 600 "$pgpass_file"
  echo "${DB_HOST:-localhost}:${DB_PORT:-5432}:${DB_NAME:-facilityhub}:${DB_USER:-facilityhub}:${DB_PASSWORD}" > "$pgpass_file"
  export PGPASSFILE="$pgpass_file"
  # Clean up .pgpass on exit
  trap 'rm -f "$pgpass_file"' EXIT
}

do_dump() {
  if [ -n "${DATABASE_URL:-}" ]; then
    pg_dump "$DATABASE_URL"
  else
    setup_pgpass
    pg_dump \
      -h "${DB_HOST:-localhost}" \
      -p "${DB_PORT:-5432}" \
      -U "${DB_USER:-facilityhub}" \
      -d "${DB_NAME:-facilityhub}"
  fi
}

# HIGH-SEC FIX: Encrypt backup with GPG AES-256 symmetric encryption
if [ -n "${BACKUP_ENCRYPTION_KEY:-}" ]; then
  do_dump | gzip | gpg --batch --yes --passphrase-fd 3 \
    --symmetric --cipher-algo AES256 \
    --output "${BACKUP_DIR}/${FILENAME}" \
    3<<< "$BACKUP_ENCRYPTION_KEY"
  echo "[backup] Backup encrypted with AES-256"
else
  echo "[backup] WARNING: BACKUP_ENCRYPTION_KEY not set — backup is NOT encrypted"
  do_dump | gzip > "${BACKUP_DIR}/${FILENAME}"
fi

SIZE=$(du -sh "${BACKUP_DIR}/${FILENAME}" | cut -f1)
echo "[backup] Backup complete — ${FILENAME} (${SIZE})"

# Prune old backups
echo "[backup] Pruning backups older than ${RETAIN_DAYS} days..."
find "$BACKUP_DIR" -name "facilityhub-db-backup-*" \
  -mtime "+${RETAIN_DAYS}" -delete -print | sed 's/^/[backup] Deleted: /'

echo "[backup] Done."
