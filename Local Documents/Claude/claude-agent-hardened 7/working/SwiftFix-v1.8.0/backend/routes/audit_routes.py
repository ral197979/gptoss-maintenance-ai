"""
SwiftFix v25.0.0 — Audit Chain Admin Routes
============================================
Read-only endpoints for inspecting and exporting the tamper-evident audit log.
All endpoints require the ADMIN_AUDIT_READ or ADMIN_AUDIT_EXPORT permission.

Endpoints
---------
  GET  /api/v1/admin/audit/verify          — verify recent chain integrity
  GET  /api/v1/admin/audit/verify/range    — verify a specific date range
  GET  /api/v1/admin/audit/export          — signed JSON export (downloadable)
  POST /api/v1/admin/audit/backfill        — one-time backfill of unsigned rows
       (super_admin only)
"""
from __future__ import annotations

import json
from datetime import datetime

from flask import Blueprint, Response, jsonify, request

from backend.middleware.auth import require_auth
from backend.middleware.rbac import Permission, require_permission

audit_chain_bp = Blueprint("audit_chain", __name__, url_prefix="/api/v1/admin/audit")


def _parse_dt(param: str, default: datetime) -> datetime:
    """Parse an ISO-8601 datetime query param, return default on failure."""
    raw = request.args.get(param)
    if not raw:
        return default
    try:
        return datetime.fromisoformat(raw.rstrip("Z"))
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@audit_chain_bp.route("/verify", methods=["GET"])
@require_auth
@require_permission(Permission.ADMIN_AUDIT_READ)
def verify_recent():
    """Verify chain integrity for the last N hours (default 24).

    Query params:
      hours (int, default 24) — look-back window
    """
    try:
        hours = int(request.args.get("hours", 24))
    except (TypeError, ValueError):
        return jsonify({"error": "hours must be an integer"}), 400
    hours = max(1, min(hours, 8760))  # clamp to 1h – 1yr

    from backend.services.audit_chain import AuditChainService
    result = AuditChainService.verify_recent(hours=hours)

    status = 200 if result["valid"] else 409  # 409 Conflict = tamper detected
    return jsonify({"success": True, "verification": result}), status


@audit_chain_bp.route("/verify/range", methods=["GET"])
@require_auth
@require_permission(Permission.ADMIN_AUDIT_READ)
def verify_range():
    """Verify chain integrity for a specific date range.

    Query params:
      start (ISO-8601 datetime, required)
      end   (ISO-8601 datetime, required)
    """
    from datetime import timedelta
    now   = datetime.utcnow()
    start = _parse_dt("start", now - timedelta(days=7))
    end   = _parse_dt("end",   now)

    if start >= end:
        return jsonify({"success": False, "error": "start must be before end"}), 400

    from backend.services.audit_chain import AuditChainService
    result = AuditChainService.verify_range(start=start, end=end)

    status = 200 if result["valid"] else 409
    return jsonify({"success": True, "verification": result}), status


@audit_chain_bp.route("/export", methods=["GET"])
@require_auth
@require_permission(Permission.ADMIN_AUDIT_EXPORT)
def export_signed():
    """Export a cryptographically signed audit log bundle for a date range.

    Query params:
      start          (ISO-8601 datetime, default: 30 days ago)
      end            (ISO-8601 datetime, default: now)
      include_detail (bool, default: true) — set to false to redact payloads
      format         (json|download, default: json) — download triggers attachment

    Returns a JSON bundle containing:
      - All audit entries in range
      - chain_root, chain_tip (HMAC anchors)
      - export_sig (HMAC over the entire entries array — verifiable offline)
      - verification result
    """
    from datetime import timedelta
    now   = datetime.utcnow()
    start = _parse_dt("start", now - timedelta(days=30))
    end   = _parse_dt("end",   now)

    include_detail = request.args.get("include_detail", "true").lower() != "false"
    fmt            = request.args.get("format", "json")

    if start >= end:
        return jsonify({"success": False, "error": "start must be before end"}), 400

    # Limit export window to 1 year to prevent accidental massive exports
    max_days = 366
    if (end - start).days > max_days:
        return jsonify({
            "success": False,
            "error": f"Export window cannot exceed {max_days} days. Use multiple requests.",
        }), 400

    from backend.services.audit_chain import AuditChainService
    bundle = AuditChainService.export_signed(
        start=start,
        end=end,
        include_detail=include_detail,
    )

    payload = json.dumps(bundle, indent=2, default=str)

    if fmt == "download":
        filename = f"swiftfix-audit-{start.date()}-to-{end.date()}.json"
        return Response(
            payload,
            mimetype="application/json",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    return Response(payload, mimetype="application/json", status=200)


@audit_chain_bp.route("/backfill", methods=["POST"])
@require_auth
@require_permission(Permission.ADMIN_CONFIG_WRITE)  # super_admin / admin only
def backfill_signatures():
    """Sign all existing unsigned audit entries.

    One-time operation to be run after deploying v25.0.0.
    Should be called during a maintenance window.

    Body params (JSON):
      batch_size (int, default: 500)
    """
    body       = request.get_json(silent=True) or {}
    try:
        batch_size = int(body.get("batch_size", 500))
    except (TypeError, ValueError):
        return jsonify({"error": "batch_size must be an integer"}), 400
    batch_size = max(50, min(batch_size, 5000))

    from backend.services.audit_chain import AuditChainService
    result = AuditChainService.backfill_signatures(batch_size=batch_size)

    return jsonify({"success": True, "backfill": result}), 200
