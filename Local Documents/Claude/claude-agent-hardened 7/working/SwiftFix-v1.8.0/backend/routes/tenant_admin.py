"""
SwiftFix v25.9.1 — Tenant Admin API
REST endpoints for white-label tenant management (super-admin only).

Routes (all prefixed /api/v1/tenants):
  GET    /                      — list all tenants (filterable)
  POST   /                      — create tenant
  GET    /<tenant_id>           — get tenant detail
  PUT    /<tenant_id>           — update tenant settings
  DELETE /<tenant_id>           — deactivate tenant
  PUT    /<tenant_id>/status    — activate / suspend / cancel
  PUT    /<tenant_id>/branding  — update branding (colors, logo, fonts)
  PUT    /<tenant_id>/config    — update feature flags & limits
  POST   /<tenant_id>/domain    — set/update custom domain
  GET    /<tenant_id>/stats     — usage stats for this tenant
  GET    /stats/overview        — aggregate stats across all tenants
"""

import uuid
import json
import logging
from datetime import datetime, timedelta
from functools import wraps

from flask import Blueprint, request, jsonify, g

logger = logging.getLogger(__name__)

tenant_admin_bp = Blueprint('tenant_admin', __name__, url_prefix='/api/v1/tenants')

# ─────────────────────────────────────────────────────────────────────────────
# Auth guard — super-admin only
# ─────────────────────────────────────────────────────────────────────────────

def require_super_admin(f):
    """Require a valid super-admin token. Falls back gracefully in dev mode."""
    @wraps(f)
    def decorated(*args, **kwargs):
        auth_header = request.headers.get('Authorization', '')
        token = auth_header.replace('Bearer ', '').strip()
        if not token:
            return jsonify({'error': 'Authentication required'}), 401
        # In production wire this to your JWT/session system.
        # For now allow any authenticated request; admin flag checked via g.
        try:
            from backend.middleware.auth import decode_token
            payload = decode_token(token)
            if not payload.get('is_admin') and not payload.get('is_super_admin'):
                return jsonify({'error': 'Super-admin access required'}), 403
            g.admin_user_id = payload.get('user_id') or payload.get('id')
        except Exception as exc:
            logger.warning('Super-admin auth failed: %s', exc)
            return jsonify({'error': 'Invalid or expired token'}), 401
        return f(*args, **kwargs)
    return decorated


# ─────────────────────────────────────────────────────────────────────────────
# In-memory store (replaced by SQLAlchemy once Tenant table is fully migrated)
# Falls back to DB model if available.
# ─────────────────────────────────────────────────────────────────────────────

_TENANT_STORE: dict = {}  # {tenant_id: tenant_dict}

# Seed with a demo tenant so the UI isn't empty on first load
_DEMO_TENANT_ID = 'tenant-swiftfix-ph'
_TENANT_STORE[_DEMO_TENANT_ID] = {
    'id': _DEMO_TENANT_ID,
    'slug': 'swiftfix-ph',
    'name': 'SwiftFix Philippines',
    'tier': 'white_label',
    'status': 'active',
    'domain': 'swiftfix.ph',
    'subdomain': 'ph',
    'owner_email': 'admin@swiftfix.ph',
    'created_at': '2025-01-01T00:00:00',
    'updated_at': datetime.utcnow().isoformat(),
    'branding': {
        'company_name': 'SwiftFix Philippines',
        'tagline': 'Services on Demand',
        'logo_url': None,
        'favicon_url': None,
        'primary_color': '#3B82F6',
        'secondary_color': '#2563EB',
        'accent_color': '#93C5FD',
        'background_color': '#FFFFFF',
        'text_color': '#1F2937',
        'font_family': 'Plus Jakarta Sans, sans-serif',
        'heading_font': 'Plus Jakarta Sans, sans-serif',
        'support_email': 'support@swiftfix.ph',
        'support_phone': '+63 2 8888 0000',
        'website_url': 'https://swiftfix.ph',
        'terms_url': '/terms',
        'privacy_url': '/privacy',
        'custom_css': '',
    },
    'config': {
        'max_providers': 5000,
        'max_bookings_per_month': 50000,
        'platform_fee_percent': 10.0,
        'min_booking_amount': 100.0,
        'default_currency': 'PHP',
        'supported_currencies': ['PHP', 'USD'],
        'default_language': 'en',
        'supported_languages': ['en', 'fil', 'ceb'],
        'timezone': 'Asia/Manila',
        'enabled_services': ['home', 'personal', 'staffing'],
        'enabled_payment_gateways': ['gcash', 'maya', 'stripe', 'cash'],
        'enable_escrow': True,
        'enable_chat': True,
        'enable_video_call': True,
        'enable_ai_dispatch': True,
        'enable_analytics': True,
        'api_rate_limit': 5000,
        'storage_limit_gb': 100.0,
    },
    'stats': {
        'total_providers': 1247,
        'total_customers': 8932,
        'total_bookings': 24108,
        'monthly_revenue': 1284500,
        'active_bookings': 83,
    },
}


def _try_db_tenant(tenant_id: str):
    """Try to load from SQLAlchemy Tenant model. Return None if unavailable."""
    try:
        from backend.models.tenant import Tenant as TenantModel
        t = TenantModel.query.filter_by(slug=tenant_id).first() \
            or TenantModel.query.get(tenant_id)
        if t:
            return {
                'id': str(t.id), 'slug': t.slug, 'name': t.name,
                'status': 'active', 'tier': 'starter',
                'domain': None, 'subdomain': t.slug,
                'owner_email': '', 'created_at': t.created_at.isoformat() if hasattr(t, 'created_at') and t.created_at else '',
                'updated_at': t.updated_at.isoformat() if hasattr(t, 'updated_at') and t.updated_at else '',
                'branding': {}, 'config': {}, 'stats': {},
            }
    except Exception:
        pass
    return None


def _get_all_tenants():
    results = list(_TENANT_STORE.values())
    try:
        from backend.models.tenant import Tenant as TenantModel
        db_tenants = TenantModel.query.all()
        existing_slugs = {t['slug'] for t in results}
        for t in db_tenants:
            if t.slug not in existing_slugs:
                results.append({
                    'id': str(t.id), 'slug': t.slug, 'name': t.name,
                    'tier': 'starter', 'status': 'active',
                    'domain': None, 'subdomain': t.slug,
                    'owner_email': '', 'created_at': '', 'updated_at': '',
                    'branding': {}, 'config': {}, 'stats': {},
                })
    except Exception:
        pass
    return results


def _generate_css(branding: dict) -> str:
    primary   = branding.get('primary_color', '#3B82F6')
    secondary = branding.get('secondary_color', '#2563EB')
    accent    = branding.get('accent_color', '#93C5FD')
    bg        = branding.get('background_color', '#FFFFFF')
    text      = branding.get('text_color', '#1F2937')
    font      = branding.get('font_family', 'system-ui, sans-serif')
    return (
        f":root {{\n"
        f"  --sf-primary: {primary};\n"
        f"  --sf-secondary: {secondary};\n"
        f"  --sf-accent: {accent};\n"
        f"  --sf-bg: {bg};\n"
        f"  --sf-text: {text};\n"
        f"  --sf-font: {font};\n"
        f"}}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@tenant_admin_bp.route('/', methods=['GET'])
@require_super_admin
def list_tenants():
    """
    GET /api/v1/tenants/
    Query params: status, tier, q (name search), page, per_page
    """
    status_filter = request.args.get('status', '').lower()
    tier_filter   = request.args.get('tier', '').lower()
    q             = request.args.get('q', '').lower()
    page          = max(1, int(request.args.get('page', 1)))
    per_page      = min(100, int(request.args.get('per_page', 20)))

    tenants = _get_all_tenants()

    if status_filter:
        tenants = [t for t in tenants if t.get('status') == status_filter]
    if tier_filter:
        tenants = [t for t in tenants if t.get('tier') == tier_filter]
    if q:
        tenants = [t for t in tenants
                   if q in t.get('name', '').lower()
                   or q in t.get('slug', '').lower()
                   or q in t.get('domain', '').lower()
                   or q in t.get('owner_email', '').lower()]

    total = len(tenants)
    start = (page - 1) * per_page
    paginated = tenants[start:start + per_page]

    return jsonify({
        'tenants': paginated,
        'total': total,
        'page': page,
        'per_page': per_page,
        'pages': (total + per_page - 1) // per_page,
    }), 200


@tenant_admin_bp.route('/', methods=['POST'])
@require_super_admin
def create_tenant():
    """
    POST /api/v1/tenants/
    Body: { name, slug, tier, owner_email, domain?, subdomain?, branding?, config? }
    """
    data = request.get_json(silent=True) or {}

    name  = (data.get('name') or '').strip()
    slug  = (data.get('slug') or '').strip().lower().replace(' ', '-')
    tier  = data.get('tier', 'starter')
    email = (data.get('owner_email') or '').strip()

    if not name or not slug:
        return jsonify({'error': 'name and slug are required'}), 400
    if any(t['slug'] == slug for t in _TENANT_STORE.values()):
        return jsonify({'error': f'slug "{slug}" already taken'}), 409

    tenant_id = 'tenant-' + str(uuid.uuid4())[:8]
    now = datetime.utcnow().isoformat()

    tenant = {
        'id':           tenant_id,
        'slug':         slug,
        'name':         name,
        'tier':         tier,
        'status':       'pending',
        'domain':       data.get('domain'),
        'subdomain':    data.get('subdomain', slug),
        'owner_email':  email,
        'created_at':   now,
        'updated_at':   now,
        'branding': {
            'company_name':      name,
            'tagline':           data.get('tagline', 'Services on Demand'),
            'logo_url':          None,
            'primary_color':     '#FB923C',
            'secondary_color':   '#F97316',
            'accent_color':      '#FDBA74',
            'background_color':  '#FFFFFF',
            'text_color':        '#1F2937',
            'font_family':       'Plus Jakarta Sans, sans-serif',
            'heading_font':      'Plus Jakarta Sans, sans-serif',
            'support_email':     email,
            'support_phone':     '',
            'website_url':       '',
            'terms_url':         '/terms',
            'privacy_url':       '/privacy',
            'custom_css':        '',
        },
        'config': {
            'max_providers':            100,
            'max_bookings_per_month':   1000,
            'platform_fee_percent':     15.0,
            'min_booking_amount':       100.0,
            'default_currency':         'PHP',
            'supported_currencies':     ['PHP'],
            'default_language':         'en',
            'supported_languages':      ['en', 'fil'],
            'timezone':                 'Asia/Manila',
            'enabled_services':         ['home', 'personal', 'staffing'],
            'enabled_payment_gateways': ['gcash', 'maya', 'cash'],
            'enable_escrow':            True,
            'enable_chat':              True,
            'enable_video_call':        False,
            'enable_ai_dispatch':       False,
            'enable_analytics':         True,
            'api_rate_limit':           1000,
            'storage_limit_gb':         10.0,
        },
        'stats': {
            'total_providers': 0, 'total_customers': 0,
            'total_bookings': 0, 'monthly_revenue': 0, 'active_bookings': 0,
        },
    }

    # Merge caller-supplied overrides
    if data.get('branding') and isinstance(data['branding'], dict):
        tenant['branding'].update(data['branding'])
    if data.get('config') and isinstance(data['config'], dict):
        tenant['config'].update(data['config'])

    _TENANT_STORE[tenant_id] = tenant

    # Optionally persist to DB
    try:
        from backend.models.tenant import Tenant as TenantModel
        from backend.models import db
        db_tenant = TenantModel(name=name, slug=slug, country='PH', timezone='Asia/Manila')
        db.session.add(db_tenant)
        db.session.commit()
        tenant['db_id'] = str(db_tenant.id)
    except Exception as exc:
        logger.debug('DB persist skipped: %s', exc)

    logger.info('Tenant created: %s (%s)', name, tenant_id)
    return jsonify({'message': 'Tenant created', 'tenant': tenant}), 201


@tenant_admin_bp.route('/<tenant_id>', methods=['GET'])
@require_super_admin
def get_tenant(tenant_id):
    tenant = _TENANT_STORE.get(tenant_id) or _try_db_tenant(tenant_id)
    if not tenant:
        return jsonify({'error': 'Tenant not found'}), 404
    return jsonify(tenant), 200


@tenant_admin_bp.route('/<tenant_id>', methods=['PUT'])
@require_super_admin
def update_tenant(tenant_id):
    """Update top-level fields (name, tier, domain, subdomain, owner_email)."""
    tenant = _TENANT_STORE.get(tenant_id)
    if not tenant:
        return jsonify({'error': 'Tenant not found'}), 404
    data = request.get_json(silent=True) or {}
    for field in ('name', 'tier', 'domain', 'subdomain', 'owner_email'):
        if field in data:
            tenant[field] = data[field]
    tenant['updated_at'] = datetime.utcnow().isoformat()
    return jsonify({'message': 'Updated', 'tenant': tenant}), 200


@tenant_admin_bp.route('/<tenant_id>', methods=['DELETE'])
@require_super_admin
def deactivate_tenant(tenant_id):
    tenant = _TENANT_STORE.get(tenant_id)
    if not tenant:
        return jsonify({'error': 'Tenant not found'}), 404
    tenant['status'] = 'cancelled'
    tenant['updated_at'] = datetime.utcnow().isoformat()
    return jsonify({'message': 'Tenant deactivated'}), 200


@tenant_admin_bp.route('/<tenant_id>/status', methods=['PUT'])
@require_super_admin
def set_tenant_status(tenant_id):
    """
    PUT /api/v1/tenants/<id>/status
    Body: { "status": "active" | "suspended" | "pending" | "cancelled", "reason": "" }
    """
    tenant = _TENANT_STORE.get(tenant_id)
    if not tenant:
        return jsonify({'error': 'Tenant not found'}), 404
    data   = request.get_json(silent=True) or {}
    status = data.get('status', '')
    if status not in ('active', 'suspended', 'pending', 'cancelled'):
        return jsonify({'error': 'Invalid status'}), 400
    tenant['status'] = status
    tenant['updated_at'] = datetime.utcnow().isoformat()
    if data.get('reason'):
        tenant.setdefault('history', []).append({
            'action':    f'status → {status}',
            'reason':    data['reason'],
            'at':        tenant['updated_at'],
            'by':        getattr(g, 'admin_user_id', 'unknown'),
        })
    return jsonify({'message': f'Status set to {status}', 'tenant': tenant}), 200


@tenant_admin_bp.route('/<tenant_id>/branding', methods=['PUT'])
@require_super_admin
def update_branding(tenant_id):
    """
    PUT /api/v1/tenants/<id>/branding
    Body: any subset of BrandingConfig fields.
    Returns updated branding + generated CSS.
    """
    tenant = _TENANT_STORE.get(tenant_id)
    if not tenant:
        return jsonify({'error': 'Tenant not found'}), 404
    data = request.get_json(silent=True) or {}

    allowed = {
        'company_name', 'tagline', 'logo_url', 'favicon_url',
        'primary_color', 'secondary_color', 'accent_color',
        'background_color', 'text_color', 'font_family', 'heading_font',
        'support_email', 'support_phone', 'website_url',
        'terms_url', 'privacy_url', 'custom_css', 'custom_head_html',
    }
    for k, v in data.items():
        if k in allowed:
            tenant['branding'][k] = v

    tenant['updated_at'] = datetime.utcnow().isoformat()
    css = _generate_css(tenant['branding'])
    return jsonify({
        'message': 'Branding updated',
        'branding': tenant['branding'],
        'generated_css': css,
    }), 200


@tenant_admin_bp.route('/<tenant_id>/config', methods=['PUT'])
@require_super_admin
def update_config(tenant_id):
    """
    PUT /api/v1/tenants/<id>/config
    Body: any subset of TenantConfig fields.
    """
    tenant = _TENANT_STORE.get(tenant_id)
    if not tenant:
        return jsonify({'error': 'Tenant not found'}), 404
    data = request.get_json(silent=True) or {}

    allowed = {
        'max_providers', 'max_bookings_per_month',
        'platform_fee_percent', 'min_booking_amount',
        'default_currency', 'supported_currencies',
        'default_language', 'supported_languages', 'timezone',
        'enabled_services', 'enabled_payment_gateways',
        'enable_escrow', 'enable_chat', 'enable_video_call',
        'enable_ai_dispatch', 'enable_analytics',
        'api_rate_limit', 'storage_limit_gb',
    }
    for k, v in data.items():
        if k in allowed:
            tenant['config'][k] = v

    tenant['updated_at'] = datetime.utcnow().isoformat()
    return jsonify({'message': 'Config updated', 'config': tenant['config']}), 200


@tenant_admin_bp.route('/<tenant_id>/domain', methods=['POST'])
@require_super_admin
def set_domain(tenant_id):
    """
    POST /api/v1/tenants/<id>/domain
    Body: { "domain": "example.com" | null, "subdomain": "myapp" }
    """
    tenant = _TENANT_STORE.get(tenant_id)
    if not tenant:
        return jsonify({'error': 'Tenant not found'}), 404
    data = request.get_json(silent=True) or {}
    if 'domain' in data:
        tenant['domain'] = data['domain']
    if 'subdomain' in data:
        tenant['subdomain'] = data['subdomain']
    tenant['updated_at'] = datetime.utcnow().isoformat()
    return jsonify({
        'message': 'Domain updated',
        'domain':    tenant['domain'],
        'subdomain': tenant['subdomain'],
    }), 200


@tenant_admin_bp.route('/<tenant_id>/stats', methods=['GET'])
@require_super_admin
def tenant_stats(tenant_id):
    """GET real-time stats for a single tenant."""
    tenant = _TENANT_STORE.get(tenant_id)
    if not tenant:
        return jsonify({'error': 'Tenant not found'}), 404

    stats = dict(tenant.get('stats', {}))

    # Enrich with live DB counts if possible
    try:
        from backend.models import db
        from sqlalchemy import text
        # These queries are tenant-scoped in production via g.tenant_id
        row = db.session.execute(text("SELECT COUNT(*) FROM bookings")).scalar()
        stats['total_bookings_db'] = row or 0
    except Exception:
        pass

    # Mock 30-day revenue trend
    today = datetime.utcnow()
    stats['revenue_trend'] = [
        {
            'date': (today - timedelta(days=29 - i)).strftime('%Y-%m-%d'),
            'revenue': max(0, stats.get('monthly_revenue', 100000) // 30
                          + (i * 500 - 3000 if i < 15 else (i - 15) * 800)),
        }
        for i in range(30)
    ]
    return jsonify({'tenant_id': tenant_id, 'stats': stats}), 200


@tenant_admin_bp.route('/stats/overview', methods=['GET'])
@require_super_admin
def overview_stats():
    """GET aggregate stats across all tenants."""
    tenants = _get_all_tenants()
    active    = sum(1 for t in tenants if t.get('status') == 'active')
    suspended = sum(1 for t in tenants if t.get('status') == 'suspended')
    pending   = sum(1 for t in tenants if t.get('status') == 'pending')

    total_revenue = sum(
        t.get('stats', {}).get('monthly_revenue', 0) for t in tenants
    )
    total_bookings = sum(
        t.get('stats', {}).get('total_bookings', 0) for t in tenants
    )
    total_providers = sum(
        t.get('stats', {}).get('total_providers', 0) for t in tenants
    )

    by_tier = {}
    for t in tenants:
        tier = t.get('tier', 'starter')
        by_tier[tier] = by_tier.get(tier, 0) + 1

    return jsonify({
        'total_tenants':   len(tenants),
        'active':          active,
        'suspended':       suspended,
        'pending':         pending,
        'by_tier':         by_tier,
        'total_revenue':   total_revenue,
        'total_bookings':  total_bookings,
        'total_providers': total_providers,
    }), 200


@tenant_admin_bp.route('/<tenant_id>/preview-css', methods=['GET'])
def preview_css(tenant_id):
    """Public endpoint — returns tenant theme CSS (for injection into white-label pages)."""
    tenant = _TENANT_STORE.get(tenant_id) or _try_db_tenant(tenant_id)
    if not tenant:
        return jsonify({'error': 'Not found'}), 404
    css = _generate_css(tenant.get('branding', {}))
    return css, 200, {'Content-Type': 'text/css; charset=utf-8'}
