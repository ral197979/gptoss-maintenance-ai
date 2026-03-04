"""
SwiftFix Fleet Management Routes
Premium feature: Vehicles, drivers, maintenance, fuel logs, trips & analytics
"""
from flask import Blueprint, request, jsonify
from backend.middleware.auth import require_auth
from backend.models import db
from backend.models.fleet import (
    Vehicle, FleetDriver, MaintenanceRecord,
    FuelLog, TripLog, VehicleInspection
)
from datetime import datetime, date, timedelta
import uuid

fleet_bp = Blueprint('fleet', __name__, url_prefix='/api/fleet')


# ─── DASHBOARD ───────────────────────────────────────────────────────────────

@fleet_bp.route('/dashboard', methods=['GET'])
@require_auth
def get_dashboard():
    total_vehicles = Vehicle.query.filter_by(is_active=True).count()
    available = Vehicle.query.filter_by(is_active=True, status='available').count()
    in_use = Vehicle.query.filter_by(is_active=True, status='in_use').count()
    maintenance_now = Vehicle.query.filter_by(is_active=True, status='maintenance').count()

    total_drivers = FleetDriver.query.filter_by(is_active=True).count()
    drivers_available = FleetDriver.query.filter_by(is_active=True, status='available').count()
    drivers_on_trip = FleetDriver.query.filter_by(is_active=True, status='on_trip').count()

    # Compliance alerts (expiring within 30 days)
    in_30 = date.today() + timedelta(days=30)
    expiring_orcr = Vehicle.query.filter(
        Vehicle.is_active == True,
        Vehicle.or_cr_expiry <= in_30,
        Vehicle.or_cr_expiry >= date.today()
    ).count()
    expiring_insurance = Vehicle.query.filter(
        Vehicle.is_active == True,
        Vehicle.insurance_expiry <= in_30,
        Vehicle.insurance_expiry >= date.today()
    ).count()
    expiring_licenses = FleetDriver.query.filter(
        FleetDriver.is_active == True,
        FleetDriver.license_expiry <= in_30,
        FleetDriver.license_expiry >= date.today()
    ).count()

    # Upcoming maintenance (next 14 days)
    in_14 = date.today() + timedelta(days=14)
    upcoming_maintenance = MaintenanceRecord.query.filter(
        MaintenanceRecord.status == 'scheduled',
        MaintenanceRecord.scheduled_date <= in_14
    ).count()

    # Overdue maintenance
    overdue_maintenance = MaintenanceRecord.query.filter(
        MaintenanceRecord.status.in_(['scheduled', 'overdue']),
        MaintenanceRecord.scheduled_date < date.today()
    ).count()

    # Fuel cost this month
    start_of_month = date.today().replace(day=1)
    fuel_this_month = db.session.query(
        db.func.sum(FuelLog.total_cost)
    ).filter(FuelLog.fill_date >= start_of_month).scalar() or 0

    # Total km this month
    km_this_month = db.session.query(
        db.func.sum(TripLog.odometer_end - TripLog.odometer_start)
    ).filter(
        TripLog.status == 'completed',
        TripLog.end_time >= datetime.combine(start_of_month, datetime.min.time()),
        TripLog.odometer_end != None,
        TripLog.odometer_start != None
    ).scalar() or 0

    # Recent trips
    recent_trips = TripLog.query.order_by(TripLog.created_at.desc()).limit(8).all()

    # Vehicles needing attention
    attention_vehicles = Vehicle.query.filter(
        Vehicle.is_active == True,
        db.or_(
            Vehicle.status == 'maintenance',
            Vehicle.status == 'out_of_service'
        )
    ).all()

    return jsonify({
        'summary': {
            'total_vehicles': total_vehicles,
            'vehicles_available': available,
            'vehicles_in_use': in_use,
            'vehicles_in_maintenance': maintenance_now,
            'total_drivers': total_drivers,
            'drivers_available': drivers_available,
            'drivers_on_trip': drivers_on_trip,
            'upcoming_maintenance': upcoming_maintenance,
            'overdue_maintenance': overdue_maintenance,
            'expiring_orcr': expiring_orcr,
            'expiring_insurance': expiring_insurance,
            'expiring_licenses': expiring_licenses,
            'fuel_cost_this_month': round(fuel_this_month, 2),
            'km_this_month': round(km_this_month, 2)
        },
        'recent_trips': [t.to_dict() for t in recent_trips],
        'attention_vehicles': [v.to_dict() for v in attention_vehicles]
    })


# ─── VEHICLES ────────────────────────────────────────────────────────────────

@fleet_bp.route('/vehicles', methods=['GET'])
def list_vehicles():
    q = Vehicle.query.filter_by(is_active=True)
    status = request.args.get('status')
    vtype = request.args.get('vehicle_type')
    if status:
        q = q.filter_by(status=status)
    if vtype:
        q = q.filter_by(vehicle_type=vtype)
    vehicles = q.order_by(Vehicle.plate_number).all()
    return jsonify([v.to_dict() for v in vehicles])


@fleet_bp.route('/vehicles', methods=['POST'])
@require_auth
def create_vehicle():
    data = request.get_json() or {}
    if not data.get('plate_number'):
        return jsonify({'error': 'plate_number is required'}), 400
    v = Vehicle(
        plate_number=data['plate_number'].upper().strip(),
        name=data.get('name'),
        make=data.get('make'),
        model=data.get('model'),
        year=data.get('year'),
        color=data.get('color'),
        vehicle_type=data.get('vehicle_type', 'van'),
        status=data.get('status', 'available'),
        odometer_km=data.get('odometer_km', 0),
        fuel_type=data.get('fuel_type', 'diesel'),
        fuel_tank_capacity_l=data.get('fuel_tank_capacity_l', 50),
        owner_type=data.get('owner_type', 'company'),
        acquisition_date=datetime.fromisoformat(data['acquisition_date']).date() if data.get('acquisition_date') else None,
        acquisition_cost=data.get('acquisition_cost', 0),
        or_cr_number=data.get('or_cr_number'),
        or_cr_expiry=datetime.fromisoformat(data['or_cr_expiry']).date() if data.get('or_cr_expiry') else None,
        insurance_provider=data.get('insurance_provider'),
        insurance_policy=data.get('insurance_policy'),
        insurance_expiry=datetime.fromisoformat(data['insurance_expiry']).date() if data.get('insurance_expiry') else None,
        lto_registration_expiry=datetime.fromisoformat(data['lto_registration_expiry']).date() if data.get('lto_registration_expiry') else None,
        assigned_driver_id=data.get('assigned_driver_id'),
        image_url=data.get('image_url'),
        notes=data.get('notes')
    )
    try:
        db.session.add(v)
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to create vehicle'}), 500
    return jsonify(v.to_dict()), 201


@fleet_bp.route('/vehicles/<vehicle_id>', methods=['GET'])
def get_vehicle(vehicle_id):
    v = Vehicle.query.get_or_404(vehicle_id)
    data = v.to_dict()
    data['recent_maintenance'] = [m.to_dict() for m in v.maintenance_records.order_by(
        MaintenanceRecord.created_at.desc()).limit(5).all()]
    data['recent_fuel'] = [f.to_dict() for f in v.fuel_logs.order_by(
        FuelLog.fill_date.desc()).limit(5).all()]
    data['recent_trips'] = [t.to_dict() for t in v.trips.order_by(
        TripLog.created_at.desc()).limit(5).all()]
    return jsonify(data)


@fleet_bp.route('/vehicles/<vehicle_id>', methods=['PUT'])
@require_auth
def update_vehicle(vehicle_id):
    v = Vehicle.query.get_or_404(vehicle_id)
    data = request.get_json() or {}
    str_fields = ['name', 'make', 'model', 'color', 'vehicle_type', 'status',
                  'fuel_type', 'owner_type', 'or_cr_number', 'insurance_provider',
                  'insurance_policy', 'image_url', 'notes', 'assigned_driver_id']
    num_fields = ['year', 'odometer_km', 'fuel_tank_capacity_l', 'acquisition_cost']
    date_fields = ['acquisition_date', 'or_cr_expiry', 'insurance_expiry', 'lto_registration_expiry']
    for f in str_fields:
        if f in data:
            setattr(v, f, data[f])
    for f in num_fields:
        if f in data:
            setattr(v, f, data[f])
    for f in date_fields:
        if f in data and data[f]:
            setattr(v, f, datetime.fromisoformat(data[f]).date())
    if 'odometer_km' in data:
        v.last_odometer_update = datetime.utcnow()
    v.updated_at = datetime.utcnow()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to update vehicle'}), 500
    return jsonify(v.to_dict())


@fleet_bp.route('/vehicles/<vehicle_id>', methods=['DELETE'])
@require_auth
def deactivate_vehicle(vehicle_id):
    v = Vehicle.query.get_or_404(vehicle_id)
    v.is_active = False
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to deactivate vehicle'}), 500
    return jsonify({'success': True})


@fleet_bp.route('/vehicles/<vehicle_id>/status', methods=['PUT'])
@require_auth
def update_vehicle_status(vehicle_id):
    v = Vehicle.query.get_or_404(vehicle_id)
    data = request.get_json() or {}
    if 'status' not in data:
        return jsonify({'error': 'status is required'}), 400
    v.status = data['status']
    if 'odometer_km' in data:
        v.odometer_km = data['odometer_km']
        v.last_odometer_update = datetime.utcnow()
    v.updated_at = datetime.utcnow()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to update vehicle status'}), 500
    return jsonify(v.to_dict())


# ─── DRIVERS ─────────────────────────────────────────────────────────────────

@fleet_bp.route('/drivers', methods=['GET'])
def list_drivers():
    q = FleetDriver.query.filter_by(is_active=True)
    status = request.args.get('status')
    if status:
        q = q.filter_by(status=status)
    drivers = q.order_by(FleetDriver.last_name).all()
    return jsonify([d.to_dict() for d in drivers])


@fleet_bp.route('/drivers', methods=['POST'])
@require_auth
def create_driver():
    data = request.get_json() or {}
    if not data.get('first_name') or not data.get('last_name'):
        return jsonify({'error': 'first_name and last_name are required'}), 400
    d = FleetDriver(
        first_name=data['first_name'],
        last_name=data['last_name'],
        phone=data.get('phone'),
        email=data.get('email'),
        address=data.get('address'),
        license_number=data.get('license_number'),
        license_type=data.get('license_type', 'Professional'),
        license_expiry=datetime.fromisoformat(data['license_expiry']).date() if data.get('license_expiry') else None,
        license_restrictions=data.get('license_restrictions'),
        status=data.get('status', 'available'),
        employment_type=data.get('employment_type', 'full_time'),
        hire_date=datetime.fromisoformat(data['hire_date']).date() if data.get('hire_date') else None,
        department=data.get('department'),
        notes=data.get('notes')
    )
    try:
        db.session.add(d)
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to create driver'}), 500
    return jsonify(d.to_dict()), 201


@fleet_bp.route('/drivers/<driver_id>', methods=['GET'])
def get_driver(driver_id):
    d = FleetDriver.query.get_or_404(driver_id)
    data = d.to_dict()
    data['recent_trips'] = [t.to_dict() for t in d.trips.order_by(TripLog.created_at.desc()).limit(10).all()]
    data['recent_fuel'] = [f.to_dict() for f in d.fuel_logs.order_by(FuelLog.fill_date.desc()).limit(10).all()]
    return jsonify(data)


@fleet_bp.route('/drivers/<driver_id>', methods=['PUT'])
@require_auth
def update_driver(driver_id):
    d = FleetDriver.query.get_or_404(driver_id)
    data = request.get_json() or {}
    str_fields = ['first_name', 'last_name', 'phone', 'email', 'address',
                  'license_number', 'license_type', 'license_restrictions',
                  'status', 'employment_type', 'department', 'image_url', 'notes']
    for f in str_fields:
        if f in data:
            setattr(d, f, data[f])
    if 'license_expiry' in data and data['license_expiry']:
        d.license_expiry = datetime.fromisoformat(data['license_expiry']).date()
    if 'hire_date' in data and data['hire_date']:
        d.hire_date = datetime.fromisoformat(data['hire_date']).date()
    d.updated_at = datetime.utcnow()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to update driver'}), 500
    return jsonify(d.to_dict())


@fleet_bp.route('/drivers/<driver_id>', methods=['DELETE'])
@require_auth
def deactivate_driver(driver_id):
    d = FleetDriver.query.get_or_404(driver_id)
    d.is_active = False
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to deactivate driver'}), 500
    return jsonify({'success': True})


# ─── MAINTENANCE ─────────────────────────────────────────────────────────────

@fleet_bp.route('/maintenance', methods=['GET'])
def list_maintenance():
    q = MaintenanceRecord.query
    vehicle_id = request.args.get('vehicle_id')
    status = request.args.get('status')
    mtype = request.args.get('maintenance_type')
    if vehicle_id:
        q = q.filter_by(vehicle_id=vehicle_id)
    if status:
        q = q.filter_by(status=status)
    if mtype:
        q = q.filter_by(maintenance_type=mtype)
    records = q.order_by(
        MaintenanceRecord.scheduled_date.asc().nullslast()
    ).all()
    return jsonify([r.to_dict() for r in records])


@fleet_bp.route('/maintenance', methods=['POST'])
@require_auth
def create_maintenance():
    data = request.get_json() or {}
    for field in ('vehicle_id', 'maintenance_type', 'title'):
        if not data.get(field):
            return jsonify({'error': f'{field} is required'}), 400
    m = MaintenanceRecord(
        vehicle_id=data['vehicle_id'],
        maintenance_type=data['maintenance_type'],
        title=data['title'],
        description=data.get('description'),
        status=data.get('status', 'scheduled'),
        scheduled_date=datetime.fromisoformat(data['scheduled_date']).date() if data.get('scheduled_date') else None,
        scheduled_km=data.get('scheduled_km'),
        next_service_date=datetime.fromisoformat(data['next_service_date']).date() if data.get('next_service_date') else None,
        next_service_km=data.get('next_service_km'),
        labor_cost=data.get('labor_cost', 0),
        parts_cost=data.get('parts_cost', 0),
        total_cost=data.get('total_cost', 0) or (data.get('labor_cost', 0) + data.get('parts_cost', 0)),
        service_provider=data.get('service_provider'),
        service_provider_address=data.get('service_provider_address'),
        invoice_number=data.get('invoice_number'),
        notes=data.get('notes')
    )
    db.session.add(m)

    # Set vehicle to maintenance status if scheduled for today
    if m.scheduled_date and m.scheduled_date <= date.today():
        v = Vehicle.query.get(m.vehicle_id)
        if v:
            v.status = 'maintenance'

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to create maintenance record'}), 500
    return jsonify(m.to_dict()), 201


@fleet_bp.route('/maintenance/<record_id>', methods=['PUT'])
@require_auth
def update_maintenance(record_id):
    m = MaintenanceRecord.query.get_or_404(record_id)
    data = request.get_json() or {}
    fields = ['title', 'description', 'status', 'service_provider',
              'service_provider_address', 'invoice_number', 'notes',
              'labor_cost', 'parts_cost', 'total_cost', 'odometer_at_service',
              'scheduled_km', 'next_service_km']
    for f in fields:
        if f in data:
            setattr(m, f, data[f])
    for df in ['scheduled_date', 'completed_date', 'next_service_date']:
        if df in data and data[df]:
            setattr(m, df, datetime.fromisoformat(data[df]).date())

    # If completed, update vehicle odometer and return to available
    if data.get('status') == 'completed' and m.vehicle:
        v = m.vehicle
        if m.odometer_at_service and m.odometer_at_service > v.odometer_km:
            v.odometer_km = m.odometer_at_service
        if v.status == 'maintenance':
            v.status = 'available'

    m.updated_at = datetime.utcnow()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to update maintenance record'}), 500
    return jsonify(m.to_dict())


@fleet_bp.route('/maintenance/<record_id>', methods=['DELETE'])
@require_auth
def delete_maintenance(record_id):
    m = MaintenanceRecord.query.get_or_404(record_id)
    try:
        db.session.delete(m)
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to delete maintenance record'}), 500
    return jsonify({'success': True})


# ─── FUEL LOGS ───────────────────────────────────────────────────────────────

@fleet_bp.route('/fuel', methods=['GET'])
def list_fuel_logs():
    q = FuelLog.query
    vehicle_id = request.args.get('vehicle_id')
    driver_id = request.args.get('driver_id')
    try:
        page = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 50))
    except (TypeError, ValueError):
        return jsonify({'error': 'page and per_page must be integers'}), 400
    if vehicle_id:
        q = q.filter_by(vehicle_id=vehicle_id)
    if driver_id:
        q = q.filter_by(driver_id=driver_id)
    total = q.count()
    logs = q.order_by(FuelLog.fill_date.desc()).offset((page - 1) * per_page).limit(per_page).all()
    return jsonify({
        'logs': [l.to_dict() for l in logs],
        'total': total,
        'page': page,
        'pages': (total + per_page - 1) // per_page
    })


@fleet_bp.route('/fuel', methods=['POST'])
@require_auth
def create_fuel_log():
    data = request.get_json() or {}
    for field in ('vehicle_id', 'odometer_km', 'liters', 'price_per_liter'):
        if field not in data:
            return jsonify({'error': f'{field} is required'}), 400
    vehicle_id = data['vehicle_id']

    # Find last fuel log for this vehicle to compute km since last fill
    last_log = FuelLog.query.filter_by(vehicle_id=vehicle_id).order_by(
        FuelLog.odometer_km.desc()).first()
    odometer_now = data['odometer_km']
    km_since = None
    consumption = None
    if last_log and last_log.is_full_tank:
        km_since = round(odometer_now - last_log.odometer_km, 2)
        if km_since > 0 and last_log.liters > 0:
            consumption = round(km_since / last_log.liters, 2)

    try:
        liters = float(data['liters'])
        ppl = float(data['price_per_liter'])
    except (TypeError, ValueError):
        return jsonify({'error': 'liters and price_per_liter must be numbers'}), 400
    log = FuelLog(
        vehicle_id=vehicle_id,
        driver_id=data.get('driver_id'),
        fill_date=datetime.fromisoformat(data['fill_date']) if data.get('fill_date') else datetime.utcnow(),
        odometer_km=odometer_now,
        liters=liters,
        price_per_liter=ppl,
        total_cost=round(liters * ppl, 2),
        currency=data.get('currency', 'PHP'),
        is_full_tank=data.get('is_full_tank', True),
        fuel_type=data.get('fuel_type', 'diesel'),
        station=data.get('station'),
        station_address=data.get('station_address'),
        receipt_number=data.get('receipt_number'),
        km_since_last_fill=km_since,
        consumption_kmpl=consumption,
        notes=data.get('notes')
    )
    db.session.add(log)

    # Update vehicle odometer and avg consumption
    v = Vehicle.query.get(vehicle_id)
    if v and odometer_now > v.odometer_km:
        v.odometer_km = odometer_now
        v.last_odometer_update = datetime.utcnow()
        if consumption:
            # Rolling average (simple weighted)
            if v.avg_fuel_consumption == 0:
                v.avg_fuel_consumption = consumption
            else:
                v.avg_fuel_consumption = round((v.avg_fuel_consumption * 0.7 + consumption * 0.3), 2)

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to create fuel log'}), 500
    return jsonify(log.to_dict()), 201


@fleet_bp.route('/fuel/<log_id>', methods=['DELETE'])
@require_auth
def delete_fuel_log(log_id):
    log = FuelLog.query.get_or_404(log_id)
    try:
        db.session.delete(log)
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to delete fuel log'}), 500
    return jsonify({'success': True})


# ─── TRIP LOGS ───────────────────────────────────────────────────────────────

@fleet_bp.route('/trips', methods=['GET'])
def list_trips():
    q = TripLog.query
    vehicle_id = request.args.get('vehicle_id')
    driver_id = request.args.get('driver_id')
    status = request.args.get('status')
    try:
        page = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 50))
    except (TypeError, ValueError):
        return jsonify({'error': 'page and per_page must be integers'}), 400
    if vehicle_id:
        q = q.filter_by(vehicle_id=vehicle_id)
    if driver_id:
        q = q.filter_by(driver_id=driver_id)
    if status:
        q = q.filter_by(status=status)
    total = q.count()
    trips = q.order_by(TripLog.created_at.desc()).offset((page - 1) * per_page).limit(per_page).all()
    return jsonify({
        'trips': [t.to_dict() for t in trips],
        'total': total,
        'page': page,
        'pages': (total + per_page - 1) // per_page
    })


@fleet_bp.route('/trips', methods=['POST'])
@require_auth
def create_trip():
    data = request.get_json() or {}
    if not data.get('vehicle_id'):
        return jsonify({'error': 'vehicle_id is required'}), 400
    trip = TripLog(
        vehicle_id=data['vehicle_id'],
        driver_id=data.get('driver_id'),
        service_request_id=data.get('service_request_id'),
        job_reference=data.get('job_reference'),
        purpose=data.get('purpose'),
        trip_type=data.get('trip_type', 'service'),
        origin=data.get('origin'),
        destination=data.get('destination'),
        start_time=datetime.fromisoformat(data['start_time']) if data.get('start_time') else None,
        odometer_start=data.get('odometer_start'),
        status=data.get('status', 'planned'),
        passengers=data.get('passengers', 1),
        cargo_description=data.get('cargo_description'),
        notes=data.get('notes')
    )
    db.session.add(trip)

    # Update vehicle and driver status if starting trip
    if trip.status == 'in_progress':
        v = Vehicle.query.get(trip.vehicle_id)
        if v:
            v.status = 'in_use'
        if trip.driver_id:
            d = FleetDriver.query.get(trip.driver_id)
            if d:
                d.status = 'on_trip'

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to create trip'}), 500
    return jsonify(trip.to_dict()), 201


@fleet_bp.route('/trips/<trip_id>', methods=['PUT'])
@require_auth
def update_trip(trip_id):
    trip = TripLog.query.get_or_404(trip_id)
    data = request.get_json() or {}
    str_fields = ['purpose', 'trip_type', 'origin', 'destination', 'status',
                  'cargo_description', 'notes', 'job_reference']
    for f in str_fields:
        if f in data:
            setattr(trip, f, data[f])
    for tf in ['start_time', 'end_time']:
        if tf in data and data[tf]:
            setattr(trip, tf, datetime.fromisoformat(data[tf]))
    for nf in ['odometer_start', 'odometer_end', 'passengers']:
        if nf in data:
            setattr(trip, nf, data[nf])

    # Handle completion
    if data.get('status') == 'completed':
        trip.end_time = trip.end_time or datetime.utcnow()
        v = Vehicle.query.get(trip.vehicle_id)
        if v:
            v.status = 'available'
            if trip.odometer_end and trip.odometer_end > v.odometer_km:
                v.odometer_km = trip.odometer_end
                v.last_odometer_update = datetime.utcnow()
        if trip.driver_id:
            d = FleetDriver.query.get(trip.driver_id)
            if d:
                d.status = 'available'
                d.total_trips += 1
                if trip.distance_km:
                    d.total_km = round(d.total_km + trip.distance_km, 2)

    trip.updated_at = datetime.utcnow()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to update trip'}), 500
    return jsonify(trip.to_dict())


@fleet_bp.route('/trips/<trip_id>/start', methods=['POST'])
@require_auth
def start_trip(trip_id):
    trip = TripLog.query.get_or_404(trip_id)
    data = request.get_json() or {}
    trip.status = 'in_progress'
    trip.start_time = datetime.utcnow()
    if data.get('odometer_start'):
        trip.odometer_start = data['odometer_start']
    v = Vehicle.query.get(trip.vehicle_id)
    if v:
        v.status = 'in_use'
    if trip.driver_id:
        d = FleetDriver.query.get(trip.driver_id)
        if d:
            d.status = 'on_trip'
    trip.updated_at = datetime.utcnow()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to start trip'}), 500
    return jsonify(trip.to_dict())


@fleet_bp.route('/trips/<trip_id>/complete', methods=['POST'])
@require_auth
def complete_trip(trip_id):
    trip = TripLog.query.get_or_404(trip_id)
    data = request.get_json() or {}
    trip.status = 'completed'
    trip.end_time = datetime.utcnow()
    if data.get('odometer_end'):
        trip.odometer_end = data['odometer_end']
    v = Vehicle.query.get(trip.vehicle_id)
    if v:
        v.status = 'available'
        if trip.odometer_end and trip.odometer_end > v.odometer_km:
            v.odometer_km = trip.odometer_end
    if trip.driver_id:
        d = FleetDriver.query.get(trip.driver_id)
        if d:
            d.status = 'available'
            d.total_trips += 1
            if trip.distance_km:
                d.total_km = round(d.total_km + trip.distance_km, 2)
    trip.updated_at = datetime.utcnow()
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to complete trip'}), 500
    return jsonify(trip.to_dict())


# ─── INSPECTIONS ─────────────────────────────────────────────────────────────

@fleet_bp.route('/inspections', methods=['GET'])
def list_inspections():
    q = VehicleInspection.query
    vehicle_id = request.args.get('vehicle_id')
    itype = request.args.get('inspection_type')
    if vehicle_id:
        q = q.filter_by(vehicle_id=vehicle_id)
    if itype:
        q = q.filter_by(inspection_type=itype)
    inspections = q.order_by(VehicleInspection.inspected_at.desc()).limit(100).all()
    return jsonify([i.to_dict() for i in inspections])


@fleet_bp.route('/inspections', methods=['POST'])
@require_auth
def create_inspection():
    data = request.get_json() or {}
    checklist_fields = ['engine_oil', 'coolant', 'brake_fluid', 'tires_front',
                        'tires_rear', 'spare_tire', 'lights_head', 'lights_tail',
                        'lights_signal', 'wipers', 'horn', 'brakes', 'steering',
                        'seat_belts', 'fire_extinguisher', 'first_aid_kit']
    kwargs = {f: data.get(f, 'ok') for f in checklist_fields}

    # Compute overall status
    values = list(kwargs.values())
    if 'critical' in values:
        overall = 'fail'
    elif 'needs_attention' in values:
        overall = 'conditional'
    else:
        overall = 'pass'

    if not data.get('vehicle_id'):
        return jsonify({'error': 'vehicle_id is required'}), 400
    insp = VehicleInspection(
        vehicle_id=data['vehicle_id'],
        driver_id=data.get('driver_id'),
        trip_log_id=data.get('trip_log_id'),
        inspection_type=data.get('inspection_type', 'pre_trip'),
        odometer_km=data.get('odometer_km'),
        overall_status=overall,
        issues_noted=data.get('issues_noted'),
        inspector_signature=data.get('inspector_signature'),
        **kwargs
    )
    try:
        db.session.add(insp)
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to create inspection'}), 500
    return jsonify(insp.to_dict()), 201


# ─── REPORTS ─────────────────────────────────────────────────────────────────

@fleet_bp.route('/reports/compliance', methods=['GET'])
@require_auth
def compliance_report():
    """All compliance dates for all vehicles"""
    vehicles = Vehicle.query.filter_by(is_active=True).all()
    result = []
    for v in vehicles:
        issues = []
        today = date.today()
        in_30 = today + timedelta(days=30)
        in_90 = today + timedelta(days=90)

        for label, expiry in [
            ('OR/CR', v.or_cr_expiry),
            ('Insurance', v.insurance_expiry),
            ('LTO Registration', v.lto_registration_expiry)
        ]:
            if not expiry:
                issues.append({'type': label, 'expiry': None, 'severity': 'unknown'})
            elif expiry < today:
                issues.append({'type': label, 'expiry': expiry.isoformat(), 'severity': 'expired'})
            elif expiry <= in_30:
                issues.append({'type': label, 'expiry': expiry.isoformat(), 'severity': 'critical'})
            elif expiry <= in_90:
                issues.append({'type': label, 'expiry': expiry.isoformat(), 'severity': 'warning'})

        result.append({
            'vehicle_id': v.id,
            'plate_number': v.plate_number,
            'name': v.name,
            'issues': issues
        })

    # Expiring driver licenses
    drivers = FleetDriver.query.filter_by(is_active=True).all()
    driver_issues = []
    for d in drivers:
        if not d.license_expiry:
            driver_issues.append({'driver_id': d.id, 'name': d.full_name, 'expiry': None, 'severity': 'unknown'})
        elif d.license_expiry < date.today():
            driver_issues.append({'driver_id': d.id, 'name': d.full_name, 'expiry': d.license_expiry.isoformat(), 'severity': 'expired'})
        elif d.days_until_license_expiry <= 30:
            driver_issues.append({'driver_id': d.id, 'name': d.full_name, 'expiry': d.license_expiry.isoformat(), 'severity': 'critical'})

    return jsonify({'vehicles': result, 'driver_licenses': driver_issues})


@fleet_bp.route('/reports/fuel-analysis', methods=['GET'])
@require_auth
def fuel_analysis():
    """Fuel cost and consumption analytics"""
    vehicle_id = request.args.get('vehicle_id')
    q = FuelLog.query
    if vehicle_id:
        q = q.filter_by(vehicle_id=vehicle_id)

    logs = q.order_by(FuelLog.fill_date.desc()).limit(200).all()
    total_cost = sum(l.total_cost for l in logs)
    total_liters = sum(l.liters for l in logs)
    total_km = sum((l.km_since_last_fill or 0) for l in logs)
    avg_ppl = round(total_cost / total_liters, 2) if total_liters else 0
    avg_kmpl = round(total_km / total_liters, 2) if total_liters else 0

    # By vehicle summary
    by_vehicle = {}
    for l in logs:
        vid = l.vehicle_id
        if vid not in by_vehicle:
            by_vehicle[vid] = {
                'plate': l.vehicle_plate, 'name': l.vehicle_name,
                'total_cost': 0, 'total_liters': 0, 'fill_count': 0
            }
        by_vehicle[vid]['total_cost'] += l.total_cost
        by_vehicle[vid]['total_liters'] += l.liters
        by_vehicle[vid]['fill_count'] += 1

    return jsonify({
        'summary': {
            'total_cost': round(total_cost, 2),
            'total_liters': round(total_liters, 2),
            'total_km_logged': round(total_km, 2),
            'avg_price_per_liter': avg_ppl,
            'avg_km_per_liter': avg_kmpl,
            'fill_count': len(logs)
        },
        'by_vehicle': list(by_vehicle.values()),
        'recent_logs': [l.to_dict() for l in logs[:20]]
    })


@fleet_bp.route('/reports/utilization', methods=['GET'])
@require_auth
def utilization_report():
    """Trip-based utilization analytics"""
    trips = TripLog.query.filter_by(status='completed').all()
    total_trips = len(trips)
    total_km = sum((t.distance_km or 0) for t in trips)
    total_minutes = sum((t.duration_minutes or 0) for t in trips)

    by_vehicle = {}
    by_type = {}
    for t in trips:
        vid = t.vehicle_id
        if vid not in by_vehicle:
            by_vehicle[vid] = {'plate': t.vehicle_plate, 'name': t.vehicle_name, 'trips': 0, 'km': 0}
        by_vehicle[vid]['trips'] += 1
        by_vehicle[vid]['km'] += (t.distance_km or 0)

        tt = t.trip_type or 'other'
        if tt not in by_type:
            by_type[tt] = 0
        by_type[tt] += 1

    return jsonify({
        'summary': {
            'total_trips': total_trips,
            'total_km': round(total_km, 2),
            'total_hours': round(total_minutes / 60, 1),
            'avg_trip_km': round(total_km / total_trips, 2) if total_trips else 0
        },
        'by_vehicle': sorted(by_vehicle.values(), key=lambda x: x['km'], reverse=True),
        'by_trip_type': by_type
    })
