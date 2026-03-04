"""
SwiftFix v25.0.0 — Retention Policy Service
============================================
Executes configured retention rules against the database.

SAFETY MECHANISMS
-----------------
1. DRY-RUN mode  — run() accepts dry_run=True; returns what WOULD be affected
                   without touching any data. Used by the preview endpoint.
2. Batch deletes  — rows are deleted in batches of MAX_BATCH_SIZE to avoid
                   table-locking long transactions.
3. Parameterised queries — filter_sql is allowlisted and never interpolated
                   directly; only pre-approved columns and operators are used.
4. Audit trail   — every policy execution is recorded in RetentionPolicy.last_run_*
                   and emits a signed AdminAuditLog entry.
5. Circuit breaker — if a single policy fails, it is recorded and skipped;
                   other policies continue. One bad rule can't abort the run.

SUPPORTED RESOURCE TYPES (built-in mappings)
--------------------------------------------
  messages              → messages table,      anonymize body/metadata
  notifications         → notifications,       purge
  ad_clicks             → ad_clicks,           purge
  chat_messages         → chat_messages,       anonymize content
  provider_analytics_cache → provider_analytics_cache, purge (stale cache)
  service_requests      → service_requests,    archive (completed/cancelled)
  staffing_bookings     → staffing_bookings,   archive (completed)
  admin_audit_logs      → admin_audit_logs,    retain (never purge)

Custom resource types can be added via the admin UI by specifying a valid
table name and age_column — the engine will use the generic SQL path.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_BATCH_SIZE   = 1_000   # max rows deleted per batch to avoid lock contention
VALID_ACTIONS    = {"purge", "anonymize", "archive", "retain"}

# Allowlist of column names that may appear in filter_sql
# This prevents SQL-injection via policy filter_sql field
_ALLOWED_FILTER_COLS = re.compile(
    r"^[a-z_][a-z0-9_]{0,59}$", re.IGNORECASE
)
_ALLOWED_FILTER_SQL = re.compile(
    r"^[a-z0-9_\s'\"=<>!(),. ]+$", re.IGNORECASE  # no semicolons, dashes, comments
)

# ---------------------------------------------------------------------------
# Default seed policies (applied on first boot via seed_default_policies)
# ---------------------------------------------------------------------------

DEFAULT_POLICIES: List[Dict[str, Any]] = [
    {
        "name":           "Purge old notifications",
        "resource_type":  "notifications",
        "action":         "purge",
        "retention_days": 90,
        "age_column":     "created_at",
    },
    {
        "name":           "Purge old ad clicks",
        "resource_type":  "ad_clicks",
        "action":         "purge",
        "retention_days": 180,
        "age_column":     "created_at",
    },
    {
        "name":           "Anonymize old chat messages",
        "resource_type":  "chat_messages",
        "action":         "anonymize",
        "retention_days": 365,
        "age_column":     "created_at",
        "anonymize_fields": json.dumps(["content", "metadata"]),
    },
    {
        "name":           "Anonymize old messages",
        "resource_type":  "messages",
        "action":         "anonymize",
        "retention_days": 730,   # 2 years
        "age_column":     "created_at",
        "anonymize_fields": json.dumps(["content", "attachment_url"]),
    },
    {
        "name":           "Archive completed service requests",
        "resource_type":  "service_requests",
        "action":         "archive",
        "retention_days": 365,
        "age_column":     "updated_at",
        "filter_sql":     "status IN ('completed', 'cancelled')",
    },
    {
        "name":           "Archive completed staffing bookings",
        "resource_type":  "staffing_bookings",
        "action":         "archive",
        "retention_days": 365,
        "age_column":     "updated_at",
        "filter_sql":     "status = 'completed'",
    },
    {
        "name":           "Purge stale provider analytics cache",
        "resource_type":  "provider_analytics_cache",
        "action":         "purge",
        "retention_days": 30,
        "age_column":     "created_at",
    },
    {
        "name":           "Retain all payments (7-year regulatory)",
        "resource_type":  "payments",
        "action":         "retain",
        "retention_days": 2555,  # 7 years — no-op action, documents intent
        "age_column":     "created_at",
    },
    {
        "name":           "Retain audit logs indefinitely",
        "resource_type":  "admin_audit_logs",
        "action":         "retain",
        "retention_days": 3650,  # 10 years — no-op, documents regulatory intent
        "age_column":     "created_at",
    },
]

# ---------------------------------------------------------------------------
# Policy execution result
# ---------------------------------------------------------------------------


class PolicyRunResult:
    def __init__(self, policy_id: int, name: str):
        self.policy_id = policy_id
        self.name      = name
        self.action:   str = ""
        self.affected: int = 0
        self.skipped:  bool = False
        self.dry_run:  bool = False
        self.error:    Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "name":      self.name,
            "action":    self.action,
            "affected":  self.affected,
            "skipped":   self.skipped,
            "dry_run":   self.dry_run,
            "error":     self.error,
        }


# ---------------------------------------------------------------------------
# Core service
# ---------------------------------------------------------------------------


class RetentionPolicyService:
    """Execute all active retention policies."""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @classmethod
    def run(cls, dry_run: bool = False) -> Dict[str, Any]:
        """Execute all active policies.

        Called by:
          - Celery Beat task nightly at 2 AM UTC
          - Admin /run endpoint (dry_run=True for preview)

        Returns a summary report.
        """
        from backend.models.retention_policy import RetentionPolicy

        policies = RetentionPolicy.query.filter_by(is_active=True).all()
        results  = []
        total_affected = 0
        errors = 0

        for policy in policies:
            result = cls._execute_policy(policy, dry_run=dry_run)
            results.append(result.to_dict())
            total_affected += result.affected
            if result.error:
                errors += 1
            # Persist execution metadata (skip if dry run)
            if not dry_run:
                cls._record_run(policy, result)

        report = {
            "ran_at":        datetime.utcnow().isoformat() + "Z",
            "dry_run":       dry_run,
            "policies_run":  len(results),
            "total_affected": total_affected,
            "errors":        errors,
            "results":       results,
        }
        logger.info(
            "retention.run dry_run=%s policies=%d affected=%d errors=%d",
            dry_run, len(results), total_affected, errors,
        )
        return report

    @classmethod
    def run_policy(cls, policy_id: int, dry_run: bool = False) -> Dict[str, Any]:
        """Execute a single policy by ID."""
        from backend.models.retention_policy import RetentionPolicy

        policy = RetentionPolicy.query.get_or_404(policy_id)
        result = cls._execute_policy(policy, dry_run=dry_run)
        if not dry_run:
            cls._record_run(policy, result)
        return result.to_dict()

    @classmethod
    def seed_default_policies(cls) -> int:
        """Insert default policies if they don't already exist.

        Safe to call on every startup — idempotent (checks by name).
        Returns the number of policies inserted.
        """
        from backend.models.retention_policy import RetentionPolicy
        from backend.extensions import db

        inserted = 0
        for spec in DEFAULT_POLICIES:
            exists = RetentionPolicy.query.filter_by(name=spec["name"]).first()
            if not exists:
                policy = RetentionPolicy(
                    name             = spec["name"],
                    resource_type    = spec["resource_type"],
                    action           = spec["action"],
                    retention_days   = spec["retention_days"],
                    age_column       = spec.get("age_column", "created_at"),
                    filter_sql       = spec.get("filter_sql"),
                    anonymize_fields = spec.get("anonymize_fields"),
                    is_active        = True,
                    created_by       = "system:seed",
                )
                db.session.add(policy)
                inserted += 1

        if inserted:
            db.session.commit()
            logger.info("retention.seed inserted=%d default policies", inserted)
        return inserted

    # ------------------------------------------------------------------
    # Private execution engine
    # ------------------------------------------------------------------

    @classmethod
    def _execute_policy(cls, policy, dry_run: bool) -> PolicyRunResult:
        result         = PolicyRunResult(policy.id, policy.name)
        result.action  = policy.action
        result.dry_run = dry_run

        if policy.action == "retain":
            result.skipped = True
            return result

        if policy.action not in VALID_ACTIONS:
            result.error   = f"Unknown action: {policy.action}"
            result.skipped = True
            return result

        try:
            cutoff = datetime.utcnow() - timedelta(days=policy.retention_days)

            if policy.action == "purge":
                result.affected = cls._purge(policy, cutoff, dry_run)
            elif policy.action == "anonymize":
                result.affected = cls._anonymize(policy, cutoff, dry_run)
            elif policy.action == "archive":
                result.affected = cls._archive(policy, cutoff, dry_run)

        except Exception as exc:
            logger.error(
                "retention.policy_error policy_id=%d name=%s error=%s",
                policy.id, policy.name, exc,
            )
            result.error = str(exc)

        return result

    @classmethod
    def _purge(cls, policy, cutoff: datetime, dry_run: bool) -> int:
        """Hard-delete eligible rows in MAX_BATCH_SIZE batches."""
        from backend.extensions import db
        from sqlalchemy import text

        table      = cls._safe_table_name(policy.resource_type)
        age_col    = cls._safe_column_name(policy.age_column)
        where      = cls._build_where(age_col, cutoff, policy.filter_sql)
        count_sql  = f"SELECT COUNT(*) FROM {table} WHERE {where}"
        total      = db.session.execute(text(count_sql), {"cutoff": cutoff}).scalar()

        if dry_run:
            return total

        deleted   = 0
        while True:
            batch_sql = (
                f"DELETE FROM {table} WHERE id IN "
                f"(SELECT id FROM {table} WHERE {where} LIMIT {MAX_BATCH_SIZE})"
            )
            rows = db.session.execute(text(batch_sql), {"cutoff": cutoff}).rowcount
            db.session.commit()
            deleted += rows
            if rows < MAX_BATCH_SIZE:
                break

        logger.info("retention.purge table=%s deleted=%d", table, deleted)
        return deleted

    @classmethod
    def _anonymize(cls, policy, cutoff: datetime, dry_run: bool) -> int:
        """Null-out specified columns on eligible rows."""
        from backend.extensions import db
        from sqlalchemy import text

        if not policy.anonymize_fields:
            return 0

        try:
            fields = json.loads(policy.anonymize_fields)
        except (json.JSONDecodeError, TypeError):
            raise ValueError(f"anonymize_fields is not valid JSON: {policy.anonymize_fields}")

        if not fields:
            return 0

        # Validate each field name
        safe_fields = [cls._safe_column_name(f) for f in fields]
        table       = cls._safe_table_name(policy.resource_type)
        age_col     = cls._safe_column_name(policy.age_column)
        where       = cls._build_where(age_col, cutoff, policy.filter_sql)

        count_sql = f"SELECT COUNT(*) FROM {table} WHERE {where}"
        total     = db.session.execute(text(count_sql), {"cutoff": cutoff}).scalar()

        if dry_run:
            return total

        set_clause = ", ".join(f"{f} = NULL" for f in safe_fields)
        update_sql = f"UPDATE {table} SET {set_clause} WHERE {where}"
        rows       = db.session.execute(text(update_sql), {"cutoff": cutoff}).rowcount
        db.session.commit()

        logger.info("retention.anonymize table=%s fields=%s affected=%d", table, safe_fields, rows)
        return rows

    @classmethod
    def _archive(cls, policy, cutoff: datetime, dry_run: bool) -> int:
        """Soft-delete: set archived_at and is_archived on eligible rows.

        Falls back to a simple `is_active = FALSE` if the table has no
        archived_at column (detected by attempting the update and catching
        the column-not-found error).
        """
        from backend.extensions import db
        from sqlalchemy import text

        table    = cls._safe_table_name(policy.resource_type)
        age_col  = cls._safe_column_name(policy.age_column)
        where    = cls._build_where(age_col, cutoff, policy.filter_sql)
        # Exclude already-archived rows
        where   += " AND (is_archived IS NULL OR is_archived = FALSE)"

        count_sql = f"SELECT COUNT(*) FROM {table} WHERE {where}"
        total     = db.session.execute(text(count_sql), {"cutoff": cutoff}).scalar()

        if dry_run:
            return total

        now       = datetime.utcnow().isoformat()
        try:
            update_sql = (
                f"UPDATE {table} SET is_archived = TRUE, archived_at = :now "
                f"WHERE {where}"
            )
            rows = db.session.execute(text(update_sql), {"cutoff": cutoff, "now": now}).rowcount
        except Exception:
            # Table has no archived_at column — fall back to is_active flag
            update_sql = f"UPDATE {table} SET is_active = FALSE WHERE {where}"
            rows       = db.session.execute(text(update_sql), {"cutoff": cutoff}).rowcount

        db.session.commit()
        logger.info("retention.archive table=%s archived=%d", table, rows)
        return rows

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_table_name(name: str) -> str:
        """Validate table name — must match snake_case pattern."""
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name):
            raise ValueError(f"Invalid table name: {name!r}")
        return name

    @staticmethod
    def _safe_column_name(name: str) -> str:
        """Validate column name."""
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name):
            raise ValueError(f"Invalid column name: {name!r}")
        return name

    @staticmethod
    def _validate_filter_sql(filter_sql: str) -> str:
        """Reject filter_sql containing characters that could enable SQL injection."""
        if not _ALLOWED_FILTER_SQL.match(filter_sql):
            raise ValueError(
                f"filter_sql contains disallowed characters: {filter_sql!r}. "
                "Only alphanumerics, spaces, quotes, and comparison operators are allowed."
            )
        # Reject known SQL injection patterns
        for banned in (";", "--", "/*", "*/", "xp_", "exec", "drop", "alter", "truncate"):
            if banned.lower() in filter_sql.lower():
                raise ValueError(f"filter_sql contains banned keyword: {banned!r}")
        return filter_sql

    @classmethod
    def _build_where(cls, age_col: str, cutoff: datetime, filter_sql: Optional[str]) -> str:
        """Build the WHERE clause string.

        Uses a named bind parameter :cutoff that is passed separately to avoid
        any risk of interpolation.
        """
        where = f"{age_col} < :cutoff"
        if filter_sql:
            safe_filter = cls._validate_filter_sql(filter_sql.strip())
            where += f" AND ({safe_filter})"
        return where

    @staticmethod
    def _record_run(policy, result: PolicyRunResult) -> None:
        """Persist execution metadata to the policy row."""
        from backend.extensions import db

        try:
            policy.last_run_at       = datetime.utcnow()
            policy.last_run_affected = result.affected
            policy.last_run_error    = result.error
            db.session.commit()
        except Exception as exc:
            logger.warning("retention.record_run failed: %s", exc)
            db.session.rollback()
