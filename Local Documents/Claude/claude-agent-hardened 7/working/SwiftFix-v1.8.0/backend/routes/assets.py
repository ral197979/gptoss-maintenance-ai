"""
Asset Management Routes — v25.7.0
Customer assets, service records, documents, provider equipment.
"""
from datetime import datetime
import json
from flask import Blueprint, request, jsonify, g
from backend.models import db
from backend.models.asset import (
    CustomerAsset,
    AssetServiceRecord,
    AssetDocument,
    ProviderEquipment
)
from backend.middleware.auth import require_auth
from backend.utils.validation import (
    validate_request,
    CustomerAssetSchema,
    AssetServiceRecordSchema,
    AssetDocumentSchema,
    ProviderEquipmentSchema,
    AssetSuggestSchema
)
from backend.utils.errors import NotFoundError, ForbiddenError, ValidationError
from backend.utils.admin_audit import audit_action

assets_bp = Blueprint('assets', __name__)


# ── Service-type → asset-category mapping ────────────────────────────────────
SERVICE_TO_CATEGORY = {
    'hvac': 'hvac',
    'plumbing': 'plumbing',
    'electrical': 'electrical',
    'appliance-repair': 'appliance',
    'car-maintenance': 'vehicle',
    'car-wash': 'vehicle',
    'roofing': 'structure',
    'painting': 'structure',
    'flooring': 'structure',
    'carpentry': 'structure',
    'glass-repair': 'structure',
    'tiling': 'structure',
    'ceiling-work': 'structure',
    'solar-installation': 'electrical',
    'home-automation': 'electrical',
    'cctv-installation': 'electrical',
    'pool-maintenance': 'structure',
    'welding': 'structure',
    'hardscaping': 'structure',
    'garage-renovation': 'structure',
}


# ═══════════════════════════════════════════════════════════════════════════════
# CUSTOMER ASSET ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

def _check_asset_feature():
    """Return a 503 response tuple if ENABLE_ASSET_MANAGEMENT is false, else None."""
    import os
    if os.environ.get("ENABLE_ASSET_MANAGEMENT", "true").lower() == "false":
        from flask import jsonify as _j
        return _j({"error": "Asset management is currently disabled"}), 503
    return None


@assets_bp.route('/', methods=['GET'])
@require_auth
def list_assets():
    """List current user's assets with optional category filter."""
    guard = _check_asset_feature()
    if guard: return guard
    category = request.args.get('category')
    status_filter = request.args.get('status', 'active')

    query = CustomerAsset.query.filter_by(user_id=g.user_id)

    if category:
        query = query.filter_by(category=category)
    if status_filter and status_filter != 'all':
        query = query.filter_by(status=status_filter)

    query = query.order_by(CustomerAsset.updated_at.desc())
    assets = query.all()

    return jsonify({
        'success': True,
        'assets': [a.to_dict() for a in assets],
        'count': len(assets)
    }), 200


@assets_bp.route('/', methods=['POST'])
@require_auth
@validate_request(CustomerAssetSchema)
@audit_action("create_asset", resource_type="asset")
def create_asset():
    """Register a new customer asset."""
    guard = _check_asset_feature()
    if guard: return guard
    data = g.validated_data

    asset = CustomerAsset(
        user_id=g.user_id,
        name=data['name'],
        category=data['category'],
        brand=data.get('brand'),
        model_number=data.get('model_number'),
        serial_number=data.get('serial_number'),
        location_in_home=data.get('location_in_home'),
        purchase_date=data.get('purchase_date'),
        warranty_expiry=data.get('warranty_expiry'),
        commissioned_at=data.get('commissioned_at'),
        photo_url=data.get('photo_url'),
        notes=data.get('notes'),
        status=data.get('status', 'active'),
    )

    try:
        asset.save()
        return jsonify({
            'success': True,
            'message': 'Asset registered successfully',
            'asset': asset.to_dict()
        }), 201
    except Exception as e:
        db.session.rollback()
        raise ValidationError('Failed to create asset')


@assets_bp.route('/<int:asset_id>', methods=['GET'])
@require_auth
def get_asset(asset_id):
    """Get asset detail with summary stats."""
    asset = CustomerAsset.query.get(asset_id)
    if not asset:
        raise NotFoundError('Asset not found')
    if asset.user_id != g.user_id:
        raise ForbiddenError('Access denied')

    # Compute summary stats
    total_records = asset.service_records.count()
    last_record = asset.service_records.order_by(AssetServiceRecord.record_date.desc()).first()
    next_due_record = (
        asset.service_records
        .filter(AssetServiceRecord.next_service_due.isnot(None))
        .order_by(AssetServiceRecord.next_service_due.asc())
        .first()
    )

    result = asset.to_dict()
    result['stats'] = {
        'total_services': total_records,
        'last_service_date': last_record.record_date.isoformat() if last_record else None,
        'last_service_type': last_record.record_type if last_record else None,
        'next_due': next_due_record.next_service_due.isoformat() if next_due_record and next_due_record.next_service_due else None,
    }

    return jsonify({
        'success': True,
        'asset': result
    }), 200


@assets_bp.route('/<int:asset_id>', methods=['PUT'])
@require_auth
@validate_request(CustomerAssetSchema)
@audit_action("update_asset", resource_type="asset")
def update_asset(asset_id):
    """Update an asset."""
    asset = CustomerAsset.query.get(asset_id)
    if not asset:
        raise NotFoundError('Asset not found')
    if asset.user_id != g.user_id:
        raise ForbiddenError('Access denied')

    data = g.validated_data

    try:
        for key, value in data.items():
            if hasattr(asset, key):
                setattr(asset, key, value)
        db.session.commit()
        return jsonify({
            'success': True,
            'message': 'Asset updated successfully',
            'asset': asset.to_dict()
        }), 200
    except Exception as e:
        db.session.rollback()
        raise ValidationError('Update failed')


@assets_bp.route('/<int:asset_id>', methods=['DELETE'])
@require_auth
@audit_action("decommission_asset", resource_type="asset")
def decommission_asset(asset_id):
    """Soft decommission an asset."""
    asset = CustomerAsset.query.get(asset_id)
    if not asset:
        raise NotFoundError('Asset not found')
    if asset.user_id != g.user_id:
        raise ForbiddenError('Access denied')

    asset.status = 'decommissioned'
    asset.decommissioned_at = datetime.utcnow()
    db.session.commit()

    return jsonify({
        'success': True,
        'message': 'Asset decommissioned',
        'asset': asset.to_dict()
    }), 200


# ═══════════════════════════════════════════════════════════════════════════════
# ASSET PASSPORT / SERVICE RECORDS
# ═══════════════════════════════════════════════════════════════════════════════

@assets_bp.route('/<int:asset_id>/passport', methods=['GET'])
@require_auth
def get_passport(asset_id):
    """Full service history timeline for an asset (the 'service passport')."""
    asset = CustomerAsset.query.get(asset_id)
    if not asset:
        raise NotFoundError('Asset not found')
    if asset.user_id != g.user_id:
        raise ForbiddenError('Access denied')

    records = (
        asset.service_records
        .order_by(AssetServiceRecord.record_date.desc())
        .all()
    )
    documents = asset.documents.all()

    return jsonify({
        'success': True,
        'asset': asset.to_dict(),
        'records': [r.to_dict() for r in records],
        'documents': [d.to_dict() for d in documents],
    }), 200


@assets_bp.route('/<int:asset_id>/records', methods=['GET'])
@require_auth
def list_records(asset_id):
    """List service records for an asset with optional filters."""
    asset = CustomerAsset.query.get(asset_id)
    if not asset:
        raise NotFoundError('Asset not found')
    if asset.user_id != g.user_id:
        raise ForbiddenError('Access denied')

    query = AssetServiceRecord.query.filter_by(asset_id=asset_id)

    record_type = request.args.get('type')
    if record_type:
        query = query.filter_by(record_type=record_type)

    from_date = request.args.get('from')
    to_date = request.args.get('to')
    if from_date:
        query = query.filter(AssetServiceRecord.record_date >= from_date)
    if to_date:
        query = query.filter(AssetServiceRecord.record_date <= to_date)

    records = query.order_by(AssetServiceRecord.record_date.desc()).all()

    return jsonify({
        'success': True,
        'records': [r.to_dict() for r in records],
        'count': len(records)
    }), 200


@assets_bp.route('/<int:asset_id>/records', methods=['POST'])
@require_auth
@validate_request(AssetServiceRecordSchema)
@audit_action('create_service_record', resource_type='asset_service_record')
def create_record(asset_id):
    """Add a manual service record to an asset."""
    asset = CustomerAsset.query.get(asset_id)
    if not asset:
        raise NotFoundError('Asset not found')
    if asset.user_id != g.user_id:
        raise ForbiddenError('Access denied')

    data = g.validated_data

    record = AssetServiceRecord(
        asset_id=asset_id,
        record_type=data['record_type'],
        title=data['title'],
        description=data.get('description'),
        findings=data.get('findings'),
        performed_by_name=data.get('performed_by_name'),
        record_date=data.get('record_date') or datetime.utcnow(),
        next_service_due=data.get('next_service_due'),
        compliance_standard=data.get('compliance_standard'),
        compliance_notes=data.get('compliance_notes'),
    )

    # Handle JSON fields
    if data.get('parts_used'):
        record.parts_list = data['parts_used']
    if data.get('attachments'):
        record.attachments = json.dumps(data['attachments'])

    try:
        record.save()
        return jsonify({
            'success': True,
            'message': 'Service record added',
            'record': record.to_dict()
        }), 201
    except Exception as e:
        db.session.rollback()
        raise ValidationError('Failed to create record')


# ═══════════════════════════════════════════════════════════════════════════════
# ASSET DOCUMENTS
# ═══════════════════════════════════════════════════════════════════════════════

@assets_bp.route('/<int:asset_id>/documents', methods=['GET'])
@require_auth
def list_documents(asset_id):
    """List documents for an asset."""
    asset = CustomerAsset.query.get(asset_id)
    if not asset:
        raise NotFoundError('Asset not found')
    if asset.user_id != g.user_id:
        raise ForbiddenError('Access denied')

    documents = asset.documents.all()

    return jsonify({
        'success': True,
        'documents': [d.to_dict() for d in documents],
        'count': len(documents)
    }), 200


@assets_bp.route('/<int:asset_id>/documents', methods=['POST'])
@require_auth
@validate_request(AssetDocumentSchema)
def upload_document(asset_id):
    """Upload document metadata to an asset."""
    asset = CustomerAsset.query.get(asset_id)
    if not asset:
        raise NotFoundError('Asset not found')
    if asset.user_id != g.user_id:
        raise ForbiddenError('Access denied')

    data = g.validated_data

    doc = AssetDocument(
        asset_id=asset_id,
        doc_type=data['doc_type'],
        title=data['title'],
        file_url=data['file_url'],
    )

    try:
        doc.save()
        return jsonify({
            'success': True,
            'message': 'Document uploaded',
            'document': doc.to_dict()
        }), 201
    except Exception as e:
        db.session.rollback()
        raise ValidationError('Failed to upload document')


# ═══════════════════════════════════════════════════════════════════════════════
# COMPLIANCE / AUDIT TRAIL
# ═══════════════════════════════════════════════════════════════════════════════

@assets_bp.route('/<int:asset_id>/compliance', methods=['GET'])
@require_auth
def get_compliance(asset_id):
    """Get compliance/audit trail records for an asset."""
    asset = CustomerAsset.query.get(asset_id)
    if not asset:
        raise NotFoundError('Asset not found')
    if asset.user_id != g.user_id:
        raise ForbiddenError('Access denied')

    records = (
        AssetServiceRecord.query
        .filter_by(asset_id=asset_id)
        .filter(AssetServiceRecord.compliance_standard.isnot(None))
        .order_by(AssetServiceRecord.record_date.desc())
        .all()
    )

    return jsonify({
        'success': True,
        'compliance_records': [r.to_dict() for r in records],
        'count': len(records)
    }), 200


# ═══════════════════════════════════════════════════════════════════════════════
# AUTO-DETECTION / SUGGESTION
# ═══════════════════════════════════════════════════════════════════════════════

@assets_bp.route('/suggest', methods=['POST'])
@require_auth
@validate_request(AssetSuggestSchema)
def suggest_asset():
    """Given a service_type, suggest asset category and return user's matching assets."""
    data = g.validated_data
    service_type = data['service_type']

    suggested_category = SERVICE_TO_CATEGORY.get(service_type, 'other')

    # Find user's assets in suggested category
    matching_assets = (
        CustomerAsset.query
        .filter_by(user_id=g.user_id, status='active')
        .filter_by(category=suggested_category)
        .order_by(CustomerAsset.name)
        .all()
    )

    # Also get all active assets in case the user wants to pick a different one
    all_assets = (
        CustomerAsset.query
        .filter_by(user_id=g.user_id, status='active')
        .order_by(CustomerAsset.name)
        .all()
    )

    return jsonify({
        'success': True,
        'suggested_category': suggested_category,
        'matching_assets': [a.to_dict() for a in matching_assets],
        'all_assets': [a.to_dict() for a in all_assets],
    }), 200


# ═══════════════════════════════════════════════════════════════════════════════
# PROVIDER EQUIPMENT ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@assets_bp.route('/provider/equipment', methods=['GET'])
@require_auth
def list_provider_equipment():
    """List provider's equipment."""
    from backend.models.provider import Provider
    provider = Provider.query.filter_by(user_id=g.user_id).first()
    if not provider:
        raise ForbiddenError('Not a registered provider')

    status_filter = request.args.get('status')
    query = ProviderEquipment.query.filter_by(provider_id=provider.id)
    if status_filter:
        query = query.filter_by(status=status_filter)

    equipment = query.order_by(ProviderEquipment.updated_at.desc()).all()

    return jsonify({
        'success': True,
        'equipment': [e.to_dict() for e in equipment],
        'count': len(equipment)
    }), 200


@assets_bp.route('/provider/equipment', methods=['POST'])
@require_auth
@validate_request(ProviderEquipmentSchema)
def create_provider_equipment():
    """Register a new piece of provider equipment."""
    from backend.models.provider import Provider
    provider = Provider.query.filter_by(user_id=g.user_id).first()
    if not provider:
        raise ForbiddenError('Not a registered provider')

    data = g.validated_data

    equipment = ProviderEquipment(
        provider_id=provider.id,
        name=data['name'],
        brand=data.get('brand'),
        model_number=data.get('model_number'),
        serial_number=data.get('serial_number'),
        category=data.get('category'),
        status=data.get('status', 'active'),
        purchase_date=data.get('purchase_date'),
        last_calibration=data.get('last_calibration'),
        next_calibration_due=data.get('next_calibration_due'),
        notes=data.get('notes'),
        photo_url=data.get('photo_url'),
    )

    try:
        equipment.save()
        return jsonify({
            'success': True,
            'message': 'Equipment registered',
            'equipment': equipment.to_dict()
        }), 201
    except Exception as e:
        db.session.rollback()
        raise ValidationError('Failed to register equipment')


@assets_bp.route('/provider/equipment/<int:equip_id>', methods=['PUT'])
@require_auth
@validate_request(ProviderEquipmentSchema)
def update_provider_equipment(equip_id):
    """Update provider equipment."""
    from backend.models.provider import Provider
    provider = Provider.query.filter_by(user_id=g.user_id).first()
    if not provider:
        raise ForbiddenError('Not a registered provider')

    equipment = ProviderEquipment.query.get(equip_id)
    if not equipment:
        raise NotFoundError('Equipment not found')
    if equipment.provider_id != provider.id:
        raise ForbiddenError('Access denied')

    data = g.validated_data

    try:
        for key, value in data.items():
            if hasattr(equipment, key):
                setattr(equipment, key, value)
        db.session.commit()
        return jsonify({
            'success': True,
            'message': 'Equipment updated',
            'equipment': equipment.to_dict()
        }), 200
    except Exception as e:
        db.session.rollback()
        raise ValidationError('Update failed')


@assets_bp.route('/provider/equipment/<int:equip_id>', methods=['DELETE'])
@require_auth
def retire_provider_equipment(equip_id):
    """Retire (soft-delete) a piece of provider equipment."""
    from backend.models.provider import Provider
    provider = Provider.query.filter_by(user_id=g.user_id).first()
    if not provider:
        raise ForbiddenError('Not a registered provider')

    equipment = ProviderEquipment.query.get(equip_id)
    if not equipment:
        raise NotFoundError('Equipment not found')
    if equipment.provider_id != provider.id:
        raise ForbiddenError('Access denied')

    equipment.status = 'retired'
    db.session.commit()

    return jsonify({
        'success': True,
        'message': 'Equipment retired',
        'equipment': equipment.to_dict()
    }), 200
