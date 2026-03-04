"""
SwiftFix 2FA Routes v25.9.1
============================
TOTP two-factor authentication endpoints.

Endpoints (all under /api/v1/auth/2fa):
  POST /setup           — generate QR code + secret for enrollment
  POST /confirm         — confirm first code, activate 2FA, return recovery codes
  POST /verify          — verify TOTP/recovery code during login challenge
  POST /disable         — disable 2FA (requires valid code)
  POST /regenerate-codes — issue fresh recovery codes (requires valid code)
  GET  /status          — return 2FA status for current user

Login challenge flow:
  1. POST /auth/login    → if user.totp_enabled: return {requires_2fa: true, challenge_token: <jwt>}
  2. POST /auth/2fa/verify → {code, challenge_token} → issue full access_token
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta

from flask import Blueprint, g, jsonify, request

from backend.middleware.auth import require_auth
from backend.models.user import User
from backend.utils.jwt_utils import create_access_token, create_refresh_token

logger = logging.getLogger(__name__)

two_factor_bp = Blueprint("two_factor", __name__, url_prefix="/api/v1/auth/2fa")

# Short-lived challenge token validity (seconds) — user must complete 2FA within this window
CHALLENGE_EXPIRY_SECS = int(os.getenv("TOTP_CHALLENGE_EXPIRY_SECS", "300"))  # 5 minutes


# ── Internal helpers ──────────────────────────────────────────────────────────

def _get_manager():
    from backend.enterprise.security.security_manager import TwoFactorManager
    return TwoFactorManager()


def _current_user() -> User:
    uid = getattr(g, "user_id", None) or getattr(g, "current_user_id", None)
    if not uid:
        return None
    return User.query.get(int(uid))


def _issue_challenge_token(user_id: int) -> str:
    """Issue a short-lived JWT that proves password was verified but 2FA pending."""
    from backend.utils.jwt_utils import create_access_token
    return create_access_token(
        user_id, f"2fa_challenge:{user_id}",
        additional_claims={
            "purpose": "2fa_challenge",
            "exp_override": int((datetime.utcnow() + timedelta(seconds=CHALLENGE_EXPIRY_SECS)).timestamp()),
        }
    )


def _decode_challenge_token(token: str) -> dict:
    """Decode and validate a 2FA challenge token. Returns payload or raises."""
    from backend.utils.jwt_utils import decode_token
    payload = decode_token(token)
    if not payload or payload.get("purpose") != "2fa_challenge":
        raise ValueError("Invalid or expired 2FA challenge token")
    return payload


# ── GET /status ───────────────────────────────────────────────────────────────

@two_factor_bp.route("/status", methods=["GET"])
@require_auth
def status():
    """Return current 2FA status for the authenticated user."""
    user = _current_user()
    if not user:
        return jsonify({"error": "User not found"}), 404

    recovery_count = 0
    if user.totp_recovery_codes:
        import json
        try:
            recovery_count = len(json.loads(user.totp_recovery_codes))
        except Exception as e:
            logger.warning('Could not parse recovery codes for user %s: %s', user.id, e)

    return jsonify({
        "totp_enabled":     bool(user.totp_enabled),
        "enrolled_at":      user.totp_enrolled_at.isoformat() if user.totp_enrolled_at else None,
        "recovery_codes_remaining": recovery_count,
    }), 200


# ── POST /setup ───────────────────────────────────────────────────────────────

@two_factor_bp.route("/setup", methods=["POST"])
@require_auth
def setup():
    """
    Generate a new TOTP secret and QR code for the authenticated user.

    Does NOT activate 2FA — call /confirm after scanning the QR code.

    Response:
        {
            "secret":           "BASE32SECRET",
            "provisioning_uri": "otpauth://...",
            "qr_code_svg":      "<svg>...</svg>"
        }
    """
    user = _current_user()
    if not user:
        return jsonify({"error": "User not found"}), 404

    if user.totp_enabled:
        return jsonify({
            "error": "2FA is already enabled. Disable it first before re-enrolling.",
        }), 409

    try:
        mgr    = _get_manager()
        result = mgr.generate_secret(user.email)
        return jsonify(result), 200
    except ImportError as exc:
        return jsonify({
            "error":  "2FA not available on this server",
            "detail": "2FA service unavailable",
        }), 503
    except Exception as exc:
        logger.error("2FA setup error for user %s: %s", user.id, exc)
        return jsonify({"error": "2FA setup failed"}), 500


# ── POST /confirm ─────────────────────────────────────────────────────────────

@two_factor_bp.route("/confirm", methods=["POST"])
@require_auth
def confirm():
    """
    Confirm TOTP enrollment by verifying the first code from the authenticator app.

    Body:
        { "secret": "BASE32SECRET", "code": "123456" }

    Response on success:
        {
            "success": true,
            "message": "2FA enabled",
            "recovery_codes": ["ABCD-EF01-2345", ...]   ← show once, store safely
        }
    """
    user = _current_user()
    if not user:
        return jsonify({"error": "User not found"}), 404

    data   = request.get_json() or {}
    secret = data.get("secret", "").strip()
    code   = data.get("code", "").strip()

    if not secret or not code:
        return jsonify({"error": "secret and code are required"}), 400

    try:
        mgr    = _get_manager()
        result = mgr.confirm_enrollment(user, secret, code)
        return jsonify({
            "success":        True,
            "message":        "Two-factor authentication enabled",
            "recovery_codes": result["recovery_codes"],
        }), 200
    except ValueError:
        return jsonify({"error": "Invalid 2FA confirmation data"}), 422
    except Exception as exc:
        logger.error("2FA confirm error for user %s: %s", user.id, exc)
        return jsonify({"error": "2FA confirmation failed"}), 500


# ── POST /verify ──────────────────────────────────────────────────────────────

@two_factor_bp.route("/verify", methods=["POST"])
def verify():
    """
    Verify a TOTP code after password login (completes the login challenge).

    This endpoint does NOT require require_auth — the user is mid-login
    with only a short-lived challenge token.

    Body:
        {
            "challenge_token": "<token from login response>",
            "code":            "123456"   (TOTP code OR recovery code)
        }

    Response on success:
        {
            "success":       true,
            "access_token":  "...",
            "refresh_token": "..."
        }
    """
    data  = request.get_json() or {}
    token = data.get("challenge_token", "").strip()
    code  = data.get("code", "").strip()

    if not token or not code:
        return jsonify({"error": "challenge_token and code are required"}), 400

    try:
        payload = _decode_challenge_token(token)
        user_id = payload.get("sub") or payload.get("user_id")
        user    = User.query.get(int(user_id))
        if not user:
            return jsonify({"error": "User not found"}), 404

        mgr = _get_manager()
        if not mgr.verify_code(user, code):
            return jsonify({"error": "Invalid or expired code"}), 422

        # 2FA passed — issue full tokens
        actor        = "admin" if getattr(user, "is_admin", False) else "user"
        access_token = create_access_token(
            user.id, user.email, additional_claims={"actor": actor}
        )
        refresh_token = create_refresh_token(user.id, user.email)

        user.record_login(request.remote_addr)

        return jsonify({
            "success":       True,
            "access_token":  access_token,
            "refresh_token": refresh_token,
            "user":          user.to_dict(),
        }), 200

    except ValueError:
        return jsonify({"error": "Invalid 2FA code"}), 401
    except Exception as exc:
        logger.error("2FA verify error: %s", exc)
        return jsonify({"error": "Verification failed"}), 500


# ── POST /disable ─────────────────────────────────────────────────────────────

@two_factor_bp.route("/disable", methods=["POST"])
@require_auth
def disable():
    """
    Disable 2FA for the authenticated user.

    Requires a valid TOTP code to prevent accidental/malicious disable.

    Body:
        { "code": "123456" }
    """
    user = _current_user()
    if not user:
        return jsonify({"error": "User not found"}), 404

    if not user.totp_enabled:
        return jsonify({"error": "2FA is not currently enabled"}), 409

    data = request.get_json() or {}
    code = data.get("code", "").strip()
    if not code:
        return jsonify({"error": "code is required"}), 400

    try:
        _get_manager().disable(user, code)
        return jsonify({"success": True, "message": "2FA disabled"}), 200
    except ValueError:
        return jsonify({"error": "Invalid 2FA disable request"}), 422
    except Exception as exc:
        logger.error("2FA disable error for user %s: %s", user.id, exc)
        return jsonify({"error": "Disable failed"}), 500


# ── POST /regenerate-codes ────────────────────────────────────────────────────

@two_factor_bp.route("/regenerate-codes", methods=["POST"])
@require_auth
def regenerate_codes():
    """
    Regenerate recovery codes (invalidates all existing codes).

    Requires a valid TOTP code.

    Body:
        { "code": "123456" }

    Response:
        { "recovery_codes": ["ABCD-EF01-2345", ...] }
    """
    user = _current_user()
    if not user:
        return jsonify({"error": "User not found"}), 404

    if not user.totp_enabled:
        return jsonify({"error": "2FA is not enabled"}), 409

    data = request.get_json() or {}
    code = data.get("code", "").strip()
    if not code:
        return jsonify({"error": "code is required"}), 400

    try:
        codes = _get_manager().regenerate_recovery_codes(user, code)
        return jsonify({
            "success":        True,
            "recovery_codes": codes,
            "message":        f"{len(codes)} new recovery codes generated. Store them safely.",
        }), 200
    except ValueError:
        return jsonify({"error": "Invalid 2FA regeneration request"}), 422
    except Exception as exc:
        logger.error("2FA regenerate error for user %s: %s", user.id, exc)
        return jsonify({"error": "Regeneration failed"}), 500
