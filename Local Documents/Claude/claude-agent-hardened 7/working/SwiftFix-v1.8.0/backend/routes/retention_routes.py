"""
SwiftFix v25.0.0 — Retention Policy Admin Routes
=================================================
CRUD + execution endpoints for managing data retention policies.
All endpoints require admin-level permissions.

Endpoints
---------
  GET    /api/v1/admin/retention/policies          — list all policies
  POST   /api/v1/admin/retention/policies          — create a policy
  GET    /api/v1/admin/retention/policies/<id>     — get one policy
  PATCH  /api/v1/admin/retention/policies/<id>     — update a policy
  DELETE /api/v1/admin/retention/policies/<id>     — delete a policy

  POST   /api/v1/admin/retention/run               — run all active policies
  POST   /api/v1/admin/retention/run/<id>          — run a single policy
  POST   /api/v1/admin/retention/preview           — dry-run (no writes)
  POST   /api/v1/admin/retention/seed              — insert default policies
"""
from __future__ import annotations

import json
from datetime import datetime

from flask import Blueprint, g, jsonify, request

from backend.middleware.auth import require_auth
from backend.middleware.rbac import Permission, require_permission

retention_bp = Blueprint("retention", __name__, url_prefix="/api/v1/admin/retention")

_VALID_ACTIONS = {"purge", "anonymize", "archive", "retain"}


# ---------------------------------------------------------------------------
# CRUD
# ---------------------------------------------------------------------------

@retention_bp.route("/policies", methods=["GET"])
@require_auth
@require_permission(Permission.ADMIN_PANEL_ACCESS)
def list_policies():
    from backend.models.retention_policy import RetentionPolicy

    policies = RetentionPolicy.query.order_by(RetentionPolicy.resource_type).all()
    return jsonify({"success": True, "policies": [p.to_dict() for p in policies]}), 200


@retention_bp.route("/policies", methods=["POST"])
@require_auth
@require_permission(Permission.ADMIN_CONFIG_WRITE)
def create_policy():
    from backend.models.retention_policy import RetentionPolicy
    from backend.extensions import db

    body = request.get_json(silent=True) or {}
    errors = _validate_policy_body(body)
    if errors:
        return jsonify({"success": False, "errors": errors}), 400

    policy = RetentionPolicy(
        name             = body["name"].strip(),
        resource_type    = body["resource_type"].strip(),
        action           = body.get("action", "purge"),
        retention_days   = int(body["retention_days"]),
        age_column       = body.get("age_column", "created_at"),
        filter_sql       = body.get("filter_sql"),
        anonymize_fields = json.dumps(body["anonymize_fields"]) if body.get("anonymize_fields") else None,
        is_active        = body.get("is_active", True),
        created_by       = getattr(g, "user_email", "unknown"),
    )
    db.session.add(policy)
    db.session.commit()
    return jsonify({"success": True, "policy": policy.to_dict()}), 201


@retention_bp.route("/policies/<int:policy_id>", methods=["GET"])
@require_auth
@require_permission(Permission.ADMIN_PANEL_ACCESS)
def get_policy(policy_id: int):
    from backend.models.retention_policy import RetentionPolicy

    policy = RetentionPolicy.query.get_or_404(policy_id)
    return jsonify({"success": True, "policy": policy.to_dict()}), 200


@retention_bp.route("/policies/<int:policy_id>", methods=["PATCH"])
@require_auth
@require_permission(Permission.ADMIN_CONFIG_WRITE)
def update_policy(policy_id: int):
    from backend.models.retention_policy import RetentionPolicy
    from backend.extensions import db

    policy = RetentionPolicy.query.get_or_404(policy_id)
    body   = request.get_json(silent=True) or {}

    # Only update provided fields
    if "name"             in body: policy.name             = body["name"].strip()
    if "resource_type"    in body: policy.resource_type    = body["resource_type"].strip()
    if "action"           in body:
        if body["action"] not in _VALID_ACTIONS:
            return jsonify({"success": False, "error": f"Invalid action: {body['action']}"}), 400
        policy.action = body["action"]
    if "retention_days"   in body:
        try:
            days = int(body["retention_days"])
        except (TypeError, ValueError):
            return jsonify({"success": False, "error": "retention_days must be an integer"}), 400
        if days < 1:
            return jsonify({"success": False, "error": "retention_days must be >= 1"}), 400
        policy.retention_days = days
    if "age_column"       in body: policy.age_column       = body["age_column"]
    if "filter_sql"       in body: policy.filter_sql       = body.get("filter_sql")
    if "anonymize_fields" in body:
        policy.anonymize_fields = json.dumps(body["anonymize_fields"]) if body["anonymize_fields"] else None
    if "is_active"        in body: policy.is_active        = bool(body["is_active"])

    policy.updated_at = datetime.utcnow()
    db.session.commit()
    return jsonify({"success": True, "policy": policy.to_dict()}), 200


@retention_bp.route("/policies/<int:policy_id>", methods=["DELETE"])
@require_auth
@require_permission(Permission.ADMIN_CONFIG_WRITE)
def delete_policy(policy_id: int):
    from backend.models.retention_policy import RetentionPolicy
    from backend.extensions import db

    policy = RetentionPolicy.query.get_or_404(policy_id)
    # System-seeded policies can only be deactivated, not deleted
    if policy.created_by == "system:seed":
        return jsonify({
            "success": False,
            "error": "System policies cannot be deleted. Set is_active=false to disable.",
        }), 403

    try:
        db.session.delete(policy)
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({"error": "Failed to delete policy"}), 500
    return jsonify({"success": True, "deleted_id": policy_id}), 200


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

@retention_bp.route("/run", methods=["POST"])
@require_auth
@require_permission(Permission.ADMIN_CONFIG_WRITE)
def run_all():
    """Execute all active retention policies. Returns a full report."""
    from backend.services.retention import RetentionPolicyService

    report = RetentionPolicyService.run(dry_run=False)
    return jsonify({"success": True, "report": report}), 200


@retention_bp.route("/run/<int:policy_id>", methods=["POST"])
@require_auth
@require_permission(Permission.ADMIN_CONFIG_WRITE)
def run_one(policy_id: int):
    """Execute a single retention policy by ID."""
    from backend.services.retention import RetentionPolicyService

    result = RetentionPolicyService.run_policy(policy_id=policy_id, dry_run=False)
    return jsonify({"success": True, "result": result}), 200


@retention_bp.route("/preview", methods=["POST"])
@require_auth
@require_permission(Permission.ADMIN_PANEL_ACCESS)
def preview():
    """Dry-run all active policies. Returns how many rows WOULD be affected — no data changes."""
    from backend.services.retention import RetentionPolicyService

    report = RetentionPolicyService.run(dry_run=True)
    return jsonify({"success": True, "preview": report}), 200


@retention_bp.route("/seed", methods=["POST"])
@require_auth
@require_permission(Permission.ADMIN_CONFIG_WRITE)
def seed():
    """Insert default retention policies (idempotent — skips existing)."""
    from backend.services.retention import RetentionPolicyService

    inserted = RetentionPolicyService.seed_default_policies()
    return jsonify({"success": True, "inserted": inserted}), 200


# ---------------------------------------------------------------------------
# Validation helper
# ---------------------------------------------------------------------------

def _validate_policy_body(body: dict) -> list[str]:
    errors = []
    if not body.get("name", "").strip():
        errors.append("name is required")
    if not body.get("resource_type", "").strip():
        errors.append("resource_type is required")
    action = body.get("action", "purge")
    if action not in _VALID_ACTIONS:
        errors.append(f"action must be one of: {', '.join(sorted(_VALID_ACTIONS))}")
    try:
        days = int(body.get("retention_days", 0))
        if days < 1:
            errors.append("retention_days must be >= 1")
    except (TypeError, ValueError):
        errors.append("retention_days must be an integer")
    if action == "anonymize" and not body.get("anonymize_fields"):
        errors.append("anonymize_fields is required when action is 'anonymize'")
    return errors
