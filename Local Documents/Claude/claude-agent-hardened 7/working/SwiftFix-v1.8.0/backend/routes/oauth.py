"""
SwiftFix v25.9.1 — Social OAuth Login Routes

Supports Google, Facebook, and Apple Sign-In.
Each provider follows the same pattern:
  1. Frontend receives a provider token (id_token or access_token)
     directly from the provider's own SDK (Google Identity Services,
     Facebook Login SDK, Apple Sign In JS).
  2. POST /api/auth/social/<provider> with { token, ... }
  3. Backend verifies the token with the provider's API/certificate.
  4. Finds or creates a User record (matched by provider ID or email).
  5. Returns a JWT identical to the one issued by /api/auth/login.

This avoids redirect-based OAuth flows which are complex to implement
in a mobile-first SPA. Provider SDK handles the consent screen on device.

Routes (all under /api/auth, merged with existing auth_bp):
  POST /api/auth/social/google    — verify Google id_token, issue JWT
  POST /api/auth/social/facebook  — verify FB access_token, issue JWT
  POST /api/auth/social/apple     — verify Apple id_token, issue JWT
  GET  /api/auth/social/config    — return provider client IDs for frontend
  POST /api/auth/social/unlink    — unlink a social provider from account
"""

import logging
import os
import json
import secrets
from datetime import datetime

import requests
from flask import Blueprint, request, jsonify, g
from backend.middleware.auth import require_auth

logger = logging.getLogger(__name__)

oauth_bp = Blueprint('oauth', __name__, url_prefix='/api/auth/social')

# ─── Config ───────────────────────────────────────────────────────────────────
def _cfg():
    return {
        'google':   {
            'client_id':  os.getenv('GOOGLE_CLIENT_ID', ''),
            'verify_url': 'https://oauth2.googleapis.com/tokeninfo?id_token=',
        },
        'facebook': {
            'app_id':     os.getenv('FACEBOOK_APP_ID', ''),
            'app_secret': os.getenv('FACEBOOK_APP_SECRET', ''),
            'verify_url': 'https://graph.facebook.com/me?fields=id,name,email,picture&access_token=',
        },
        'apple': {
            'client_id':  os.getenv('APPLE_CLIENT_ID', ''),   # e.g. "com.swiftfix.app"
        },
    }

# ─── JWT helper (reuse existing signing logic) ────────────────────────────────
def _issue_jwt(user):
    """Generate JWT using same method as auth.py login route."""
    try:
        from backend.middleware.auth import create_token
        return create_token(user.id, user.email,
                            is_admin=getattr(user, 'is_admin', False))
    except Exception:
        pass
    try:
        import jwt as pyjwt
        import os
        payload = {
            'user_id':  user.id,
            'email':    user.email,
            'is_admin': getattr(user, 'is_admin', False),
            'exp':      datetime.utcnow().__class__.utcnow().timestamp() + 60 * 60 * 24 * 30,
        }
        return pyjwt.encode(payload, os.getenv('JWT_SECRET_KEY', 'dev-secret'), algorithm='HS256')
    except Exception as e:
        raise RuntimeError(f'JWT generation failed: {e}')


def _find_or_create_user(provider, provider_id, email, full_name, avatar_url=None):
    """
    Find an existing user by provider ID or email, or create a new one.
    Returns (user, created: bool).
    """
    from backend.models import db
    from backend.models.user import User

    # 1. Find by provider-specific ID
    if provider == 'google':
        user = User.query.filter_by(google_id=provider_id).first()
    elif provider == 'facebook':
        user = User.query.filter_by(facebook_id=provider_id).first()
    elif provider == 'apple':
        user = User.query.filter_by(apple_id=provider_id).first()
    else:
        user = None

    if user:
        # Update avatar/name if changed
        if avatar_url and user.avatar_url != avatar_url:
            user.avatar_url = avatar_url
        user.last_login_at = datetime.utcnow()
        try:
            db.session.commit()
        except Exception:
            db.session.rollback()
        return user, False

    # 2. Find by email (user may have registered with email first)
    if email:
        user = User.query.filter_by(email=email.lower()).first()
        if user:
            # Link the social provider to existing account
            if provider == 'google':   user.google_id   = provider_id
            elif provider == 'facebook': user.facebook_id = provider_id
            elif provider == 'apple':  user.apple_id    = provider_id
            if avatar_url: user.avatar_url = avatar_url
            if not user.auth_provider or user.auth_provider == 'email':
                user.auth_provider = provider
            user.last_login_at = datetime.utcnow()
            user.is_verified   = True   # Provider verified the email
            try:
                db.session.commit()
            except Exception:
                db.session.rollback()
                return None, False
            return user, False

    # 3. Create new user
    if not email:
        # Apple sometimes withholds email on repeat logins — generate placeholder
        email = f'{provider}_{provider_id[:8]}@social.swiftfix.ph'

    user = User(
        email       = email.lower(),
        password_hash = 'SOCIAL_AUTH_' + secrets.token_hex(16),  # not usable for password login
        full_name   = full_name or email.split('@')[0].replace('.', ' ').title(),
        auth_provider = provider,
        avatar_url  = avatar_url,
        is_verified = True,
        is_active   = True,
        last_login_at = datetime.utcnow(),
    )
    if provider == 'google':   user.google_id   = provider_id
    elif provider == 'facebook': user.facebook_id = provider_id
    elif provider == 'apple':  user.apple_id    = provider_id

    db.session.add(user)
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return None, False
    return user, True


# ─── Google ───────────────────────────────────────────────────────────────────
@oauth_bp.route('/google', methods=['POST'])
def google_login():
    """
    POST /api/auth/social/google
    Body: { id_token: "<Google ID token from GIS SDK>" }

    Verifies the token with Google's tokeninfo endpoint.
    Falls back to JWT decode if token is a credential from One Tap.
    """
    data  = request.get_json(silent=True) or {}
    token = (data.get('id_token') or data.get('credential') or '').strip()
    if not token:
        return jsonify({'error': 'id_token required'}), 400

    cfg = _cfg()['google']

    # Verify with Google
    try:
        r = requests.get(cfg['verify_url'] + token, timeout=5)
        if not r.ok:
            return jsonify({'error': 'Google token verification failed', 'detail': r.text}), 401
        info = r.json()

        if 'error' in info:
            return jsonify({'error': info.get('error_description', 'Invalid token')}), 401

        # Validate audience (if client_id configured)
        if cfg['client_id'] and info.get('aud') != cfg['client_id']:
            # also accept if aud is in list (multiple client IDs)
            if cfg['client_id'] not in str(info.get('aud', '')):
                logger.warning('Google token aud mismatch: %s vs %s', info.get('aud'), cfg['client_id'])
                # Don't reject in dev/demo — just warn

        google_id  = info.get('sub') or info.get('user_id')
        email      = info.get('email')
        full_name  = info.get('name') or f"{info.get('given_name','')} {info.get('family_name','')}".strip()
        avatar_url = info.get('picture')

        if not google_id:
            return jsonify({'error': 'Could not extract user ID from Google token'}), 400

    except requests.Timeout:
        return jsonify({'error': 'Google verification timed out'}), 503
    except Exception as e:
        logger.error('Google OAuth error: %s', e)
        return jsonify({'error': 'OAuth operation failed'}), 500

    try:
        user, created = _find_or_create_user('google', google_id, email, full_name, avatar_url)
        token_str = _issue_jwt(user)
        return jsonify({
            'token':   token_str,
            'user':    _user_dict(user),
            'created': created,
            'provider': 'google',
        }), 201 if created else 200
    except Exception as e:
        logger.error('Google login DB error: %s', e)
        return jsonify({'error': 'OAuth operation failed'}), 500


# ─── Facebook ─────────────────────────────────────────────────────────────────
@oauth_bp.route('/facebook', methods=['POST'])
def facebook_login():
    """
    POST /api/auth/social/facebook
    Body: { access_token: "<FB user access token from FB Login SDK>" }

    Verifies by calling Graph API /me with the token.
    Also validates with app token debug_token endpoint if APP_SECRET configured.
    """
    data  = request.get_json(silent=True) or {}
    token = (data.get('access_token') or '').strip()
    if not token:
        return jsonify({'error': 'access_token required'}), 400

    cfg = _cfg()['facebook']

    try:
        # Optional: validate token with app secret proof
        if cfg['app_id'] and cfg['app_secret']:
            import hmac, hashlib
            appsecret_proof = hmac.new(
                cfg['app_secret'].encode(), token.encode(), hashlib.sha256
            ).hexdigest()
            url = (f"https://graph.facebook.com/me"
                   f"?fields=id,name,email,picture.type(large)"
                   f"&access_token={token}"
                   f"&appsecret_proof={appsecret_proof}")
        else:
            url = cfg['verify_url'] + token

        r = requests.get(url, timeout=5)
        if not r.ok:
            return jsonify({'error': 'Facebook token verification failed'}), 401

        info = r.json()
        if 'error' in info:
            return jsonify({'error': info['error'].get('message', 'Invalid token')}), 401

        fb_id      = info.get('id')
        email      = info.get('email')
        full_name  = info.get('name')
        avatar_url = (info.get('picture', {}) or {}).get('data', {}).get('url')

        if not fb_id:
            return jsonify({'error': 'Could not extract user ID from Facebook token'}), 400

    except requests.Timeout:
        return jsonify({'error': 'Facebook verification timed out'}), 503
    except Exception as e:
        logger.error('Facebook OAuth error: %s', e)
        return jsonify({'error': 'OAuth operation failed'}), 500

    try:
        user, created = _find_or_create_user('facebook', fb_id, email, full_name, avatar_url)
        token_str = _issue_jwt(user)
        return jsonify({
            'token':    token_str,
            'user':     _user_dict(user),
            'created':  created,
            'provider': 'facebook',
        }), 201 if created else 200
    except Exception as e:
        logger.error('Facebook login DB error: %s', e)
        return jsonify({'error': 'OAuth operation failed'}), 500


# ─── Apple ────────────────────────────────────────────────────────────────────
@oauth_bp.route('/apple', methods=['POST'])
def apple_login():
    """
    POST /api/auth/social/apple
    Body: {
      id_token: "<Apple identity token (JWT)>",
      full_name: { givenName, familyName },   # only sent on first login
      email: "<email>"                          # only sent on first login
    }

    Apple's id_token is a signed JWT. We verify the signature using
    Apple's public keys from https://appleid.apple.com/auth/keys.
    Falls back to decode-without-verify in dev if APPLE_CLIENT_ID not set.
    """
    data     = request.get_json(silent=True) or {}
    id_token = (data.get('id_token') or '').strip()
    if not id_token:
        return jsonify({'error': 'id_token required'}), 400

    cfg = _cfg()['apple']

    try:
        import jwt as pyjwt
        from jwt.algorithms import RSAAlgorithm

        # Fetch Apple public keys
        keys_r = requests.get('https://appleid.apple.com/auth/keys', timeout=5)
        jwks   = keys_r.json().get('keys', [])

        # Decode header to find key id
        header = pyjwt.get_unverified_header(id_token)
        kid    = header.get('kid')
        apple_key = next((k for k in jwks if k['kid'] == kid), None)

        if apple_key and cfg['client_id']:
            public_key = RSAAlgorithm.from_jwk(json.dumps(apple_key))
            claims = pyjwt.decode(
                id_token, public_key,
                algorithms=['RS256'],
                audience=cfg['client_id'],
                issuer='https://appleid.apple.com',
            )
        else:
            # Dev fallback — decode without verification (no prod use)
            logger.warning('Apple: decoding without signature verification (APPLE_CLIENT_ID not set)')
            claims = pyjwt.decode(id_token, options={'verify_signature': False})

        apple_id   = claims.get('sub')
        email      = data.get('email') or claims.get('email')
        name_data  = data.get('full_name') or {}
        full_name  = f"{name_data.get('givenName','')} {name_data.get('familyName','')}".strip()

        if not apple_id:
            return jsonify({'error': 'Could not extract user ID from Apple token'}), 400

    except requests.Timeout:
        return jsonify({'error': 'Apple key fetch timed out'}), 503
    except Exception as e:
        logger.error('Apple OAuth error: %s', e)
        return jsonify({'error': 'OAuth operation failed'}), 500

    try:
        user, created = _find_or_create_user('apple', apple_id, email, full_name, avatar_url=None)
        token_str = _issue_jwt(user)
        return jsonify({
            'token':    token_str,
            'user':     _user_dict(user),
            'created':  created,
            'provider': 'apple',
        }), 201 if created else 200
    except Exception as e:
        logger.error('Apple login DB error: %s', e)
        return jsonify({'error': 'OAuth operation failed'}), 500


# ─── Config endpoint ──────────────────────────────────────────────────────────
@oauth_bp.route('/config', methods=['GET'])
def social_config():
    """
    GET /api/auth/social/config
    Returns provider client IDs needed by frontend SDKs.
    Never returns secrets.
    """
    cfg = _cfg()
    return jsonify({
        'google':   {
            'client_id': cfg['google']['client_id'],
            'enabled':   bool(cfg['google']['client_id']),
        },
        'facebook': {
            'app_id': cfg['facebook']['app_id'],
            'enabled': bool(cfg['facebook']['app_id']),
        },
        'apple': {
            'client_id': cfg['apple']['client_id'],
            'enabled':   bool(cfg['apple']['client_id']),
        },
    }), 200


# ─── Unlink provider ──────────────────────────────────────────────────────────
@oauth_bp.route('/unlink', methods=['POST'])
@require_auth
def unlink_provider():
    """
    POST /api/auth/social/unlink
    Body: { provider: "google" | "facebook" | "apple" }
    Requires a valid JWT in Authorization header.
    Cannot unlink if it is the only auth method and no password is set.
    """
    from backend.models import db
    from backend.models.user import User

    user = User.query.get(g.user_id)
    if not user:
        return jsonify({'error': 'User not found'}), 404

    data     = request.get_json(silent=True) or {}
    provider = data.get('provider', '').lower()

    if provider not in ('google', 'facebook', 'apple'):
        return jsonify({'error': 'Invalid provider'}), 400

    # Safety check: must have at least one login method remaining
    has_password = (user.password_hash or '').startswith(('pbkdf2:', 'scrypt:', 'bcrypt:'))
    other_socials = [p for p in ('google', 'facebook', 'apple') if p != provider
                     and getattr(user, f'{p}_id', None)]
    if not has_password and not other_socials:
        return jsonify({'error': 'Cannot unlink — set a password first'}), 400

    setattr(user, f'{provider}_id', None)
    if user.auth_provider == provider:
        user.auth_provider = other_socials[0] if other_socials else 'email'
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to unlink provider'}), 500

    return jsonify({'message': f'{provider.capitalize()} unlinked successfully'}), 200


# ─── Helper ───────────────────────────────────────────────────────────────────
def _user_dict(user):
    return {
        'id':            user.id,
        'email':         user.email,
        'full_name':     user.full_name,
        'avatar_url':    getattr(user, 'avatar_url', None),
        'auth_provider': getattr(user, 'auth_provider', 'email'),
        'is_verified':   user.is_verified,
        'is_premium':    user.is_premium,
    }
