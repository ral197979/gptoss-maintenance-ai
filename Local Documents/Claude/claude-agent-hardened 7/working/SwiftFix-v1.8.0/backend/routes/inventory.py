"""
SwiftFix Inventory Management Routes
Premium feature: Parts, Equipment & Inventory API
"""
from flask import Blueprint, request, jsonify
from backend.middleware.auth import require_auth
from extensions import db
from models.inventory import (
    InventoryItem, InventoryCategory, InventoryTransaction,
    Supplier, PurchaseOrder, PurchaseOrderLine,
    StocktakeSession, StocktakeLine
)
from datetime import datetime, date
import uuid

inventory_bp = Blueprint('inventory', __name__, url_prefix='/api/inventory')


def gen_sku():
    return 'SKU-' + str(uuid.uuid4())[:8].upper()


def gen_po_number():
    ts = datetime.utcnow().strftime('%Y%m%d%H%M')
    return f'PO-{ts}-{str(uuid.uuid4())[:4].upper()}'


def gen_st_number():
    ts = datetime.utcnow().strftime('%Y%m%d')
    return f'ST-{ts}-{str(uuid.uuid4())[:4].upper()}'


# ─── DASHBOARD ──────────────────────────────────────────────────────────────

@inventory_bp.route('/dashboard', methods=['GET'])
@require_auth
def get_dashboard():
    total_items = InventoryItem.query.filter_by(is_active=True).count()
    out_of_stock = InventoryItem.query.filter_by(is_active=True).filter(
        InventoryItem.quantity_on_hand == 0).count()
    low_stock_items = InventoryItem.query.filter_by(is_active=True).filter(
        InventoryItem.quantity_on_hand > 0,
        InventoryItem.quantity_on_hand <= InventoryItem.reorder_point
    ).all()
    total_value = db.session.query(
        db.func.sum(InventoryItem.quantity_on_hand * InventoryItem.unit_cost)
    ).filter_by(is_active=True).scalar() or 0

    pending_pos = PurchaseOrder.query.filter(
        PurchaseOrder.status.in_(['draft', 'submitted', 'approved', 'sent', 'partial'])
    ).count()

    recent_transactions = InventoryTransaction.query.order_by(
        InventoryTransaction.created_at.desc()).limit(10).all()

    return jsonify({
        'summary': {
            'total_items': total_items,
            'out_of_stock': out_of_stock,
            'low_stock': len(low_stock_items),
            'total_value': round(total_value, 2),
            'pending_purchase_orders': pending_pos,
            'total_suppliers': Supplier.query.filter_by(is_active=True).count(),
            'total_categories': InventoryCategory.query.count()
        },
        'low_stock_items': [i.to_dict() for i in low_stock_items[:10]],
        'recent_transactions': [t.to_dict() for t in recent_transactions]
    })


# ─── CATEGORIES ─────────────────────────────────────────────────────────────

@inventory_bp.route('/categories', methods=['GET'])
def list_categories():
    categories = InventoryCategory.query.all()
    return jsonify([c.to_dict() for c in categories])


@inventory_bp.route('/categories', methods=['POST'])
@require_auth
def create_category():
    data = request.get_json() or {}
    if not data.get('name'):
        return jsonify({'error': 'name is required'}), 400
    cat = InventoryCategory(
        name=data['name'],
        description=data.get('description'),
        parent_id=data.get('parent_id'),
        icon=data.get('icon', 'inventory_2'),
        color=data.get('color', '#3B82F6')
    )
    try:
        db.session.add(cat)
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to create category'}), 500
    return jsonify(cat.to_dict()), 201


@inventory_bp.route('/categories/<cat_id>', methods=['PUT'])
@require_auth
def update_category(cat_id):
    cat = InventoryCategory.query.get_or_404(cat_id)
    data = request.get_json() or {}
    for field in ['name', 'description', 'icon', 'color']:
        if field in data:
            setattr(cat, field, data[field])
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to update category'}), 500
    return jsonify(cat.to_dict())


@inventory_bp.route('/categories/<cat_id>', methods=['DELETE'])
@require_auth
def delete_category(cat_id):
    cat = InventoryCategory.query.get_or_404(cat_id)
    try:
        db.session.delete(cat)
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to delete category'}), 500
    return jsonify({'success': True})


# ─── SUPPLIERS ──────────────────────────────────────────────────────────────

@inventory_bp.route('/suppliers', methods=['GET'])
def list_suppliers():
    suppliers = Supplier.query.filter_by(is_active=True).all()
    return jsonify([s.to_dict() for s in suppliers])


@inventory_bp.route('/suppliers', methods=['POST'])
@require_auth
def create_supplier():
    data = request.get_json() or {}
    if not data.get('name'):
        return jsonify({'error': 'name is required'}), 400
    supplier = Supplier(
        name=data['name'],
        contact_person=data.get('contact_person'),
        email=data.get('email'),
        phone=data.get('phone'),
        address=data.get('address'),
        website=data.get('website'),
        payment_terms=data.get('payment_terms'),
        lead_time_days=data.get('lead_time_days', 7),
        notes=data.get('notes')
    )
    try:
        db.session.add(supplier)
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to create supplier'}), 500
    return jsonify(supplier.to_dict()), 201


@inventory_bp.route('/suppliers/<supplier_id>', methods=['GET'])
def get_supplier(supplier_id):
    supplier = Supplier.query.get_or_404(supplier_id)
    return jsonify(supplier.to_dict())


@inventory_bp.route('/suppliers/<supplier_id>', methods=['PUT'])
@require_auth
def update_supplier(supplier_id):
    supplier = Supplier.query.get_or_404(supplier_id)
    data = request.get_json() or {}
    fields = ['name', 'contact_person', 'email', 'phone', 'address',
              'website', 'payment_terms', 'lead_time_days', 'rating', 'notes']
    for field in fields:
        if field in data:
            setattr(supplier, field, data[field])
    supplier.updated_at = datetime.utcnow()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to update supplier'}), 500
    return jsonify(supplier.to_dict())


@inventory_bp.route('/suppliers/<supplier_id>', methods=['DELETE'])
@require_auth
def deactivate_supplier(supplier_id):
    supplier = Supplier.query.get_or_404(supplier_id)
    supplier.is_active = False
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to deactivate supplier'}), 500
    return jsonify({'success': True})


# ─── INVENTORY ITEMS ────────────────────────────────────────────────────────

@inventory_bp.route('/items', methods=['GET'])
def list_items():
    q = InventoryItem.query.filter_by(is_active=True)

    # filters
    category_id = request.args.get('category_id')
    item_type = request.args.get('item_type')
    stock_status = request.args.get('stock_status')
    search = (request.args.get('search') or '')[:200] or None  # SEC: cap search length
    try:
        page = int(request.args.get('page', 1))
        per_page = min(int(request.args.get('per_page', 50)), 100)  # SEC: cap page size
    except (TypeError, ValueError):
        return jsonify({'error': 'page and per_page must be integers'}), 400

    if category_id:
        q = q.filter_by(category_id=category_id)
    if item_type:
        q = q.filter_by(item_type=item_type)
    if search:
        q = q.filter(
            db.or_(
                InventoryItem.name.ilike(f'%{search}%'),
                InventoryItem.sku.ilike(f'%{search}%'),
                InventoryItem.barcode.ilike(f'%{search}%')
            )
        )

    total = q.count()
    items = q.order_by(InventoryItem.name).offset((page - 1) * per_page).limit(per_page).all()

    result = [i.to_dict() for i in items]

    # filter by stock_status after fetching (computed property)
    if stock_status:
        result = [i for i in result if i['stock_status'] == stock_status]

    return jsonify({
        'items': result,
        'total': total,
        'page': page,
        'per_page': per_page,
        'pages': (total + per_page - 1) // per_page
    })


@inventory_bp.route('/items', methods=['POST'])
@require_auth
def create_item():
    data = request.get_json() or {}
    if not data.get('name'):
        return jsonify({'error': 'name is required'}), 400
    item = InventoryItem(
        sku=data.get('sku') or gen_sku(),
        name=data['name'],
        description=data.get('description'),
        category_id=data.get('category_id'),
        preferred_supplier_id=data.get('preferred_supplier_id'),
        unit=data.get('unit', 'pcs'),
        quantity_on_hand=data.get('quantity_on_hand', 0),
        reorder_point=data.get('reorder_point', 5),
        reorder_quantity=data.get('reorder_quantity', 20),
        max_stock_level=data.get('max_stock_level', 100),
        unit_cost=data.get('unit_cost', 0),
        unit_price=data.get('unit_price', 0),
        currency=data.get('currency', 'PHP'),
        warehouse_location=data.get('warehouse_location'),
        item_type=data.get('item_type', 'part'),
        is_serialized=data.get('is_serialized', False),
        is_perishable=data.get('is_perishable', False),
        barcode=data.get('barcode'),
        image_url=data.get('image_url'),
        notes=data.get('notes')
    )
    db.session.add(item)
    # Record initial stock transaction if quantity > 0
    if item.quantity_on_hand > 0:
        txn = InventoryTransaction(
            item_id=item.id,
            transaction_type='receive',
            quantity=item.quantity_on_hand,
            quantity_before=0,
            quantity_after=item.quantity_on_hand,
            unit_cost=item.unit_cost,
            reference_type='manual',
            notes='Initial stock entry'
        )
        db.session.add(txn)
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to create item'}), 500
    return jsonify(item.to_dict()), 201


@inventory_bp.route('/items/<item_id>', methods=['GET'])
def get_item(item_id):
    item = InventoryItem.query.get_or_404(item_id)
    data = item.to_dict()
    data['recent_transactions'] = [
        t.to_dict() for t in item.transactions.order_by(
            InventoryTransaction.created_at.desc()).limit(20).all()
    ]
    return jsonify(data)


@inventory_bp.route('/items/<item_id>', methods=['PUT'])
@require_auth
def update_item(item_id):
    item = InventoryItem.query.get_or_404(item_id)
    data = request.get_json() or {}
    fields = ['name', 'description', 'category_id', 'preferred_supplier_id',
              'unit', 'reorder_point', 'reorder_quantity', 'max_stock_level',
              'unit_cost', 'unit_price', 'warehouse_location', 'item_type',
              'is_serialized', 'is_perishable', 'barcode', 'image_url', 'notes']
    for field in fields:
        if field in data:
            setattr(item, field, data[field])
    item.updated_at = datetime.utcnow()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to update item'}), 500
    return jsonify(item.to_dict())


@inventory_bp.route('/items/<item_id>', methods=['DELETE'])
@require_auth
def delete_item(item_id):
    item = InventoryItem.query.get_or_404(item_id)
    item.is_active = False
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to delete item'}), 500
    return jsonify({'success': True})


# ─── INVENTORY TRANSACTIONS ─────────────────────────────────────────────────

@inventory_bp.route('/transactions', methods=['GET'])
def list_transactions():
    q = InventoryTransaction.query
    item_id = request.args.get('item_id')
    txn_type = request.args.get('transaction_type')
    try:
        page = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 50))
    except (TypeError, ValueError):
        return jsonify({'error': 'page and per_page must be integers'}), 400

    if item_id:
        q = q.filter_by(item_id=item_id)
    if txn_type:
        q = q.filter_by(transaction_type=txn_type)

    total = q.count()
    txns = q.order_by(InventoryTransaction.created_at.desc()).offset(
        (page - 1) * per_page).limit(per_page).all()

    return jsonify({
        'transactions': [t.to_dict() for t in txns],
        'total': total,
        'page': page,
        'pages': (total + per_page - 1) // per_page
    })


@inventory_bp.route('/items/<item_id>/adjust', methods=['POST'])
@require_auth
def adjust_stock(item_id):
    """General stock adjustment endpoint"""
    item = InventoryItem.query.get_or_404(item_id)
    data = request.get_json() or {}

    txn_type = data.get('transaction_type', 'adjustment')
    try:
        quantity = float(data['quantity'])  # positive = add, negative = remove
    except (TypeError, ValueError):
        return jsonify({'error': 'quantity must be a number'}), 400
    q_before = item.quantity_on_hand
    q_after = q_before + quantity

    if q_after < 0:
        return jsonify({'error': 'Insufficient stock'}), 400

    item.quantity_on_hand = q_after
    item.updated_at = datetime.utcnow()

    txn = InventoryTransaction(
        item_id=item.id,
        transaction_type=txn_type,
        quantity=quantity,
        quantity_before=q_before,
        quantity_after=q_after,
        unit_cost=data.get('unit_cost', item.unit_cost),
        reference_type=data.get('reference_type', 'manual'),
        reference_id=data.get('reference_id'),
        reference_number=data.get('reference_number'),
        performed_by=data.get('performed_by'),
        notes=data.get('notes')
    )
    db.session.add(txn)
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to adjust stock'}), 500

    return jsonify({
        'item': item.to_dict(),
        'transaction': txn.to_dict()
    })


# ─── PURCHASE ORDERS ────────────────────────────────────────────────────────

@inventory_bp.route('/purchase-orders', methods=['GET'])
def list_purchase_orders():
    q = PurchaseOrder.query
    status = request.args.get('status')
    if status:
        q = q.filter_by(status=status)
    orders = q.order_by(PurchaseOrder.created_at.desc()).all()
    return jsonify([o.to_dict() for o in orders])


@inventory_bp.route('/purchase-orders', methods=['POST'])
@require_auth
def create_purchase_order():
    data = request.get_json() or {}
    po = PurchaseOrder(
        po_number=gen_po_number(),
        supplier_id=data['supplier_id'],
        status='draft',
        expected_date=datetime.fromisoformat(data['expected_date']).date() if data.get('expected_date') else None,
        tax_amount=data.get('tax_amount', 0),
        shipping_cost=data.get('shipping_cost', 0),
        currency=data.get('currency', 'PHP'),
        payment_terms=data.get('payment_terms'),
        notes=data.get('notes'),
        shipping_address=data.get('shipping_address'),
        created_by=data.get('created_by')
    )
    db.session.add(po)
    db.session.flush()

    for line_data in data.get('lines', []):
        line = PurchaseOrderLine(
            purchase_order_id=po.id,
            item_id=line_data['item_id'],
            quantity_ordered=line_data['quantity_ordered'],
            unit_cost=line_data['unit_cost'],
            line_total=round(line_data['quantity_ordered'] * line_data['unit_cost'], 2),
            notes=line_data.get('notes')
        )
        db.session.add(line)

    db.session.flush()
    po.recalculate_totals()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to create purchase order'}), 500
    return jsonify(po.to_dict()), 201


@inventory_bp.route('/purchase-orders/<po_id>', methods=['GET'])
def get_purchase_order(po_id):
    po = PurchaseOrder.query.get_or_404(po_id)
    return jsonify(po.to_dict())


@inventory_bp.route('/purchase-orders/<po_id>/status', methods=['PUT'])
@require_auth
def update_po_status(po_id):
    po = PurchaseOrder.query.get_or_404(po_id)
    data = request.get_json() or {}
    if 'status' not in data:
        return jsonify({'error': 'status is required'}), 400
    po.status = data['status']
    if data['status'] == 'approved':
        po.approved_by = data.get('approved_by')
        po.approved_at = datetime.utcnow()
    po.updated_at = datetime.utcnow()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to update purchase order status'}), 500
    return jsonify(po.to_dict())


@inventory_bp.route('/purchase-orders/<po_id>/receive', methods=['POST'])
@require_auth
def receive_purchase_order(po_id):
    """Mark items as received and update inventory"""
    po = PurchaseOrder.query.get_or_404(po_id)
    data = request.get_json() or {}
    receipts = data.get('receipts', [])  # [{line_id, quantity_received}]

    fully_received = True
    for receipt in receipts:
        line = PurchaseOrderLine.query.get(receipt['line_id'])
        if not line or line.purchase_order_id != po.id:
            continue
        try:
            qty = float(receipt['quantity_received'])
        except (TypeError, ValueError):
            continue  # skip malformed receipt entries
        line.quantity_received += qty

        # Update inventory
        item = line.item
        q_before = item.quantity_on_hand
        item.quantity_on_hand += qty
        item.updated_at = datetime.utcnow()

        txn = InventoryTransaction(
            item_id=item.id,
            transaction_type='receive',
            quantity=qty,
            quantity_before=q_before,
            quantity_after=item.quantity_on_hand,
            unit_cost=line.unit_cost,
            reference_type='purchase_order',
            reference_id=po.id,
            reference_number=po.po_number,
            notes=f'Received from PO {po.po_number}'
        )
        db.session.add(txn)

        if line.quantity_received < line.quantity_ordered:
            fully_received = False

    po.status = 'received' if fully_received else 'partial'
    po.received_date = datetime.utcnow()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to receive purchase order'}), 500
    return jsonify(po.to_dict())


# ─── STOCKTAKE ───────────────────────────────────────────────────────────────

@inventory_bp.route('/stocktakes', methods=['GET'])
def list_stocktakes():
    sessions = StocktakeSession.query.order_by(StocktakeSession.created_at.desc()).all()
    return jsonify([s.to_dict() for s in sessions])


@inventory_bp.route('/stocktakes', methods=['POST'])
@require_auth
def create_stocktake():
    data = request.get_json() or {}
    session = StocktakeSession(
        session_number=gen_st_number(),
        name=data.get('name', f'Stocktake {datetime.utcnow().strftime("%b %d %Y")}'),
        status='open',
        scope=data.get('scope', 'full'),
        category_id=data.get('category_id'),
        started_by=data.get('started_by'),
        notes=data.get('notes')
    )
    db.session.add(session)
    db.session.flush()

    # Build lines based on scope
    q = InventoryItem.query.filter_by(is_active=True)
    if data.get('scope') == 'category' and data.get('category_id'):
        q = q.filter_by(category_id=data['category_id'])
    items = q.all()

    for item in items:
        line = StocktakeLine(
            session_id=session.id,
            item_id=item.id,
            expected_quantity=item.quantity_on_hand
        )
        db.session.add(line)

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to create stocktake'}), 500
    return jsonify(session.to_dict()), 201


@inventory_bp.route('/stocktakes/<session_id>', methods=['GET'])
def get_stocktake(session_id):
    session = StocktakeSession.query.get_or_404(session_id)
    data = session.to_dict()
    data['lines'] = [l.to_dict() for l in session.lines]
    return jsonify(data)


@inventory_bp.route('/stocktakes/<session_id>/count', methods=['PUT'])
@require_auth
def update_count(session_id):
    """Update counted quantities"""
    session = StocktakeSession.query.get_or_404(session_id)
    data = request.get_json() or {}
    counts = data.get('counts', [])  # [{line_id, counted_quantity}]

    for count in counts:
        line = StocktakeLine.query.get(count['line_id'])
        if line and line.session_id == session_id:
            line.counted_quantity = count['counted_quantity']
            line.notes = count.get('notes')

    session.status = 'in_progress'
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to update count'}), 500
    return jsonify(session.to_dict())


@inventory_bp.route('/stocktakes/<session_id>/finalize', methods=['POST'])
@require_auth
def finalize_stocktake(session_id):
    """Apply variances to inventory"""
    session = StocktakeSession.query.get_or_404(session_id)
    data = request.get_json() or {}
    adjustments_made = 0

    for line in session.lines:
        if line.counted_quantity is not None and line.variance != 0:
            item = line.item
            q_before = item.quantity_on_hand
            item.quantity_on_hand = line.counted_quantity
            item.updated_at = datetime.utcnow()

            txn = InventoryTransaction(
                item_id=item.id,
                transaction_type='count',
                quantity=line.variance,
                quantity_before=q_before,
                quantity_after=line.counted_quantity,
                unit_cost=item.unit_cost,
                reference_type='stocktake',
                reference_id=session.id,
                reference_number=session.session_number,
                notes=f'Stocktake adjustment: {session.session_number}'
            )
            db.session.add(txn)
            adjustments_made += 1

    session.status = 'completed'
    session.completed_at = datetime.utcnow()
    session.completed_by = data.get('completed_by')
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to finalize stocktake'}), 500

    return jsonify({
        'session': session.to_dict(),
        'adjustments_made': adjustments_made
    })


# ─── REPORTS ─────────────────────────────────────────────────────────────────

@inventory_bp.route('/reports/low-stock', methods=['GET'])
@require_auth
def report_low_stock():
    items = InventoryItem.query.filter_by(is_active=True).filter(
        InventoryItem.quantity_on_hand <= InventoryItem.reorder_point
    ).order_by(InventoryItem.quantity_on_hand).all()
    return jsonify([i.to_dict() for i in items])


@inventory_bp.route('/reports/valuation', methods=['GET'])
@require_auth
def report_valuation():
    items = InventoryItem.query.filter_by(is_active=True).all()
    total_value = sum(i.total_value for i in items)
    by_category = {}
    for item in items:
        cat = item.category.name if item.category else 'Uncategorized'
        if cat not in by_category:
            by_category[cat] = {'count': 0, 'value': 0}
        by_category[cat]['count'] += 1
        by_category[cat]['value'] += item.total_value

    return jsonify({
        'total_value': round(total_value, 2),
        'currency': 'PHP',
        'item_count': len(items),
        'by_category': by_category,
        'top_value_items': sorted(
            [i.to_dict() for i in items],
            key=lambda x: x['total_value'], reverse=True
        )[:20]
    })
