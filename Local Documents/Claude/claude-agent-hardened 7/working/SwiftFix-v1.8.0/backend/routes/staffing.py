"""
SwiftFix V5.0 - Temporary Staffing Routes
API endpoints for temporary staffing services
Integrated from V4.2 into complete V4.0 base
"""

from flask import Blueprint, request, jsonify
from flask import g
from backend.middleware.auth import require_auth
from backend.models.staffing_models import StaffingWorker, StaffingBooking, StaffingReview, StaffingCategory
from backend.models import db
from datetime import datetime, date, time
from sqlalchemy import and_, or_

bp = Blueprint('staffing', __name__)

# ============ STAFFING CATEGORIES ============

@bp.route('/categories', methods=['GET'])
def get_staffing_categories():
    """Get all staffing categories"""
    categories = StaffingCategory.query.filter_by(is_active=True).order_by(StaffingCategory.display_order).all()
    
    return jsonify({
        'total': len(categories),
        'categories': [cat.to_dict() for cat in categories]
    }), 200


@bp.route('/categories/init', methods=['POST'])
@require_auth
def initialize_categories():
    """Initialize / upsert all staffing categories (admin only)"""
    default_categories = [
        # ── Food & Hospitality ─────────────────────────────────────────────
        {
            'name': 'Restaurant',
            'description': 'Restaurant and food service staff',
            'icon': '🍽️',
            'positions': ['Server', 'Bartender', 'Cook', 'Sous Chef', 'Host/Hostess',
                          'Busser', 'Food Runner', 'Dishwasher', 'Barista', 'Cashier'],
            'rate_ranges': {'hourly': '80-250', 'daily': '640-2000'},
            'shift_types': ['morning', 'afternoon', 'evening', 'overnight', 'split'],
            'typical_certifications': ['Food Handler Certificate', 'TESDA NCII Food & Beverage'],
            'display_order': 1,
        },
        {
            'name': 'Hotel & Hospitality',
            'description': 'Hotel and hospitality personnel',
            'icon': '🏨',
            'positions': ['Front Desk Agent', 'Concierge', 'Housekeeping', 'Bellhop',
                          'Valet', 'Room Service', 'Night Auditor', 'Laundry Attendant',
                          'Banquet Server', 'Pool Attendant'],
            'rate_ranges': {'hourly': '80-220', 'daily': '640-1760'},
            'shift_types': ['morning', 'afternoon', 'evening', 'overnight', 'full-day'],
            'typical_certifications': ['TESDA NCII Housekeeping', 'First Aid', 'NCII Front Office Services'],
            'display_order': 2,
        },
        {
            'name': 'Catering',
            'description': 'Catering and banquet service staff',
            'icon': '🥘',
            'positions': ['Catering Server', 'Banquet Captain', 'Food Prep', 'Buffet Attendant',
                          'Bartender', 'Dishwasher', 'Catering Coordinator'],
            'rate_ranges': {'hourly': '80-200', 'daily': '640-1600'},
            'shift_types': ['morning', 'afternoon', 'evening', 'full-day'],
            'typical_certifications': ['Food Handler Certificate', 'TESDA NCII'],
            'display_order': 3,
        },
        # ── Events & Entertainment ─────────────────────────────────────────
        {
            'name': 'Event Staffing',
            'description': 'Event setup, coordination, and support',
            'icon': '🎉',
            'positions': ['Event Coordinator', 'Registration Staff', 'Setup & Teardown Crew',
                          'Ushers', 'Security', 'AV Technician', 'Emcee / Host',
                          'Photographer', 'Videographer', 'Social Media Coverage'],
            'rate_ranges': {'hourly': '100-400', 'daily': '800-3200'},
            'shift_types': ['morning', 'afternoon', 'evening', 'full-day'],
            'typical_certifications': ['Security License (for security roles)', 'First Aid'],
            'display_order': 4,
        },
        {
            'name': 'Promotions & Marketing',
            'description': 'Brand activations, product demos, and field marketing',
            'icon': '📣',
            'positions': ['Brand Ambassador', 'Promoter', 'Product Demo Staff',
                          'Flyer Distributor', 'Sampling Staff', 'Mascot Performer',
                          'Trade Show Staff', 'Market Researcher'],
            'rate_ranges': {'hourly': '80-200', 'daily': '640-1600'},
            'shift_types': ['morning', 'afternoon', 'full-day'],
            'typical_certifications': [],
            'display_order': 5,
        },
        # ── Retail & Commerce ──────────────────────────────────────────────
        {
            'name': 'Retail',
            'description': 'Retail, sales, and store support',
            'icon': '🛍️',
            'positions': ['Sales Associate', 'Cashier', 'Stock Clerk', 'Visual Merchandiser',
                          'Customer Service Rep', 'Loss Prevention', 'Store Supervisor',
                          'Online Order Packer', 'Inventory Counter'],
            'rate_ranges': {'hourly': '70-180', 'daily': '560-1440'},
            'shift_types': ['morning', 'afternoon', 'evening', 'full-day'],
            'typical_certifications': [],
            'display_order': 6,
        },
        # ── Office & Admin ─────────────────────────────────────────────────
        {
            'name': 'Office & Admin',
            'description': 'Office support and administrative roles',
            'icon': '💼',
            'positions': ['Receptionist', 'Administrative Assistant', 'Data Entry Clerk',
                          'Customer Service', 'File Clerk', 'Encoding Staff',
                          'Executive Assistant', 'Office Manager', 'Payroll Assistant'],
            'rate_ranges': {'hourly': '80-220', 'daily': '640-1760'},
            'shift_types': ['morning', 'afternoon', 'full-day'],
            'typical_certifications': ['Computer Literacy Cert', 'TESDA NCII Office Administration'],
            'display_order': 7,
        },
        # ── Healthcare & Care ──────────────────────────────────────────────
        {
            'name': 'Healthcare Support',
            'description': 'Medical facility support and allied health roles',
            'icon': '🏥',
            'positions': ['Nursing Aide', 'Medical Transcriptionist', 'Hospital Ward Helper',
                          'Dental Assistant', 'Medical Records Clerk', 'Lab Aide',
                          'Patient Transporter', 'Pharmacy Assistant'],
            'rate_ranges': {'hourly': '100-280', 'daily': '800-2240'},
            'shift_types': ['morning', 'afternoon', 'evening', 'overnight', 'full-day'],
            'typical_certifications': ['BLS / CPR', 'First Aid', 'TESDA NCII Health Care Services'],
            'display_order': 8,
        },
        {
            'name': 'Elderly Care',
            'description': 'Senior care, companionship, and home health',
            'icon': '👵',
            'positions': ['Caregiver', 'Companion', 'Personal Care Assistant',
                          'Home Health Aide', 'Dementia Care Aide', 'Night Watch Caregiver'],
            'rate_ranges': {'hourly': '80-220', 'daily': '640-1760'},
            'shift_types': ['morning', 'afternoon', 'evening', 'overnight', 'full-day'],
            'typical_certifications': ['TESDA NCII Care Worker', 'BLS / CPR', 'First Aid'],
            'display_order': 9,
        },
        {
            'name': 'Childcare',
            'description': 'Childcare, babysitting, and early education support',
            'icon': '👶',
            'positions': ['Nanny', 'Babysitter', 'Au Pair', 'After-School Care Provider',
                          'Tutor (Grade School)', 'Nursery Aide', 'Special Needs Companion'],
            'rate_ranges': {'hourly': '70-200', 'daily': '560-1600'},
            'shift_types': ['morning', 'afternoon', 'evening', 'full-day'],
            'typical_certifications': ['Child Development Associate', 'First Aid', 'BLS'],
            'display_order': 10,
        },
        # ── Logistics & Industrial ─────────────────────────────────────────
        {
            'name': 'Warehouse & Logistics',
            'description': 'Warehouse, inventory, and delivery support',
            'icon': '📦',
            'positions': ['Picker & Packer', 'Forklift Operator', 'Inventory Checker',
                          'Sorter', 'Loading Crew', 'Delivery Rider', 'Delivery Driver',
                          'Dispatch Coordinator', 'Quality Control Inspector'],
            'rate_ranges': {'hourly': '70-200', 'daily': '560-1600'},
            'shift_types': ['morning', 'afternoon', 'evening', 'overnight', 'full-day'],
            'typical_certifications': ['Forklift TESDA NC', "Driver's License (for drivers)"],
            'display_order': 11,
        },
        {
            'name': 'Construction Support',
            'description': 'General labor and construction site support',
            'icon': '🏗️',
            'positions': ['General Laborer', 'Masonry Helper', 'Painter Helper',
                          'Scaffolding Crew', 'Site Cleaner', 'Material Handler',
                          'Safety Watch', 'Traffic Controller'],
            'rate_ranges': {'hourly': '70-180', 'daily': '560-1440'},
            'shift_types': ['morning', 'full-day'],
            'typical_certifications': ['COSH (Construction Safety)', 'TESDA NC Construction'],
            'display_order': 12,
        },
        # ── Security ──────────────────────────────────────────────────────
        {
            'name': 'Security',
            'description': 'Guarding, crowd control, and loss prevention',
            'icon': '🛡️',
            'positions': ['Security Guard', 'Crowd Controller', 'Loss Prevention Officer',
                          'CCTV Monitor', 'Access Control Staff', 'Event Security',
                          'Parking Attendant'],
            'rate_ranges': {'hourly': '80-200', 'daily': '640-1600'},
            'shift_types': ['morning', 'afternoon', 'evening', 'overnight', 'full-day'],
            'typical_certifications': ['PNP-Accredited Security License', 'First Aid', 'SOSIA'],
            'display_order': 13,
        },
        # ── Driving & Transport ────────────────────────────────────────────
        {
            'name': 'Drivers & Transport',
            'description': 'Personal drivers, shuttles, and logistics drivers',
            'icon': '🚗',
            'positions': ["Personal Driver", "Company Driver", "Shuttle Driver",
                          "Truck Driver", "Courier Rider", "Airport Transfer Driver",
                          "School Bus Driver"],
            'rate_ranges': {'hourly': '100-250', 'daily': '800-2000'},
            'shift_types': ['morning', 'afternoon', 'evening', 'full-day'],
            'typical_certifications': ["Professional Driver's License (PDL)", 'Defensive Driving Cert'],
            'display_order': 14,
        },
        # ── Tech & AV ─────────────────────────────────────────────────────
        {
            'name': 'IT & AV Support',
            'description': 'Tech support, AV setup, and live streaming',
            'icon': '💻',
            'positions': ['AV Technician', 'Lighting Operator', 'Sound Engineer',
                          'Live Stream Operator', 'IT Help Desk', 'Network Setup Crew',
                          'Video Editor (On-Site)', 'Teleprompter Operator'],
            'rate_ranges': {'hourly': '150-500', 'daily': '1200-4000'},
            'shift_types': ['morning', 'afternoon', 'evening', 'full-day'],
            'typical_certifications': ['CompTIA A+', 'Cisco CCNA (for IT roles)'],
            'display_order': 15,
        },
        # ── Film & Media ───────────────────────────────────────────────────
        {
            'name': 'Film & Media Production',
            'description': 'Production crew, extras, and on-set support',
            'icon': '🎬',
            'positions': ['Extra / Background Actor', 'Production Assistant',
                          'Camera Crew', 'Grip / Gaffer', 'Makeup Artist (Set)',
                          'Wardrobe Assistant', 'Script Continuity', 'BTS Photographer'],
            'rate_ranges': {'hourly': '100-350', 'daily': '800-2800'},
            'shift_types': ['morning', 'afternoon', 'full-day'],
            'typical_certifications': [],
            'display_order': 16,
        },
    ]

    created = 0
    updated = 0
    for cat_data in default_categories:
        existing = StaffingCategory.query.filter_by(name=cat_data['name']).first()
        if not existing:
            category = StaffingCategory(**cat_data)
            db.session.add(category)
            created += 1
        else:
            # Upsert new fields on existing rows
            for field in ('positions', 'rate_ranges', 'shift_types', 'typical_certifications',
                          'description', 'icon', 'display_order'):
                if field in cat_data:
                    setattr(existing, field, cat_data[field])
            updated += 1

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to initialize categories'}), 500

    return jsonify({
        'message': f'{created} categories created, {updated} updated',
        'total_categories': len(default_categories)
    }), 201


# ============ WORKERS ============

@bp.route('/workers', methods=['GET'])
def get_workers():
    """Search for temporary workers"""
    # Query parameters
    category = request.args.get('category')
    position = request.args.get('position')
    city = (request.args.get('city') or '')[:200] or None  # SEC: cap search length
    min_rating = request.args.get('min_rating', type=float)
    max_rate = request.args.get('max_rate', type=float)
    available_now = request.args.get('available_now', 'false').lower() == 'true'
    
    # Build query
    query = StaffingWorker.query.filter_by(is_active=True, is_verified=True)
    
    if category:
        query = query.filter(StaffingWorker.category == category)
    
    if position:
        query = query.filter(StaffingWorker.position == position)
    
    if city:
        query = query.filter(StaffingWorker.city.ilike(f'%{city}%'))
    
    if min_rating:
        query = query.filter(StaffingWorker.rating >= min_rating)
    
    if max_rate:
        query = query.filter(StaffingWorker.hourly_rate <= max_rate)
    
    if available_now:
        query = query.filter(StaffingWorker.immediate_availability == True)
    
    # Order by rating
    workers = query.order_by(StaffingWorker.rating.desc()).all()
    
    return jsonify({
        'total': len(workers),
        'workers': [worker.to_dict() for worker in workers]
    }), 200


@bp.route('/workers/<worker_id>', methods=['GET'])
def get_worker(worker_id):
    """Get worker details"""
    worker = StaffingWorker.query.get(worker_id)
    
    if not worker:
        return jsonify({'error': 'Worker not found'}), 404
    
    return jsonify(worker.to_dict()), 200


@bp.route('/workers', methods=['POST'])
@require_auth
def create_worker_profile():
    """Create worker profile"""
    user_id = g.user_id
    data = request.get_json() or {}
    
    # Check if profile already exists
    existing = StaffingWorker.query.filter_by(user_id=user_id).first()
    if existing:
        return jsonify({'error': 'Worker profile already exists'}), 409
    
    # Validate numeric fields
    try:
        hourly_rate = float(data['hourly_rate'])
    except (TypeError, ValueError, KeyError):
        return jsonify({'error': 'hourly_rate is required and must be a number'}), 400
    try:
        daily_rate = float(data['daily_rate']) if data.get('daily_rate') is not None else None
    except (TypeError, ValueError):
        return jsonify({'error': 'daily_rate must be a number'}), 400
    try:
        years_experience = int(data.get('years_experience', 0))
    except (TypeError, ValueError):
        return jsonify({'error': 'years_experience must be an integer'}), 400

    # Validate required fields
    for field in ('full_name', 'phone', 'email', 'category', 'position'):
        if not data.get(field):
            return jsonify({'error': f'{field} is required'}), 400

    # Create worker profile
    worker = StaffingWorker(
        user_id=user_id,
        full_name=data['full_name'],
        phone=data['phone'],
        email=data['email'],
        category=data['category'],
        position=data['position'],
        hourly_rate=hourly_rate,
        daily_rate=daily_rate,
        rate_type=data.get('rate_type', 'hourly'),
        city=data.get('city'),
        state=data.get('state'),
        years_experience=years_experience,
        skills=data.get('skills', []),
        certifications=data.get('certifications', []),
        languages=data.get('languages', ['Filipino', 'English']),
        available_days=data.get('available_days', []),
        available_shifts=data.get('available_shifts', []),
        immediate_availability=data.get('immediate_availability', False)
    )
    
    db.session.add(worker)
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to create worker profile'}), 500

    return jsonify({
        'message': 'Worker profile created successfully',
        'worker': worker.to_dict()
    }), 201


@bp.route('/workers/<worker_id>', methods=['PUT'])
@require_auth
def update_worker_profile(worker_id):
    """Update worker profile"""
    user_id = g.user_id
    worker = StaffingWorker.query.get(worker_id)
    
    if not worker:
        return jsonify({'error': 'Worker not found'}), 404
    
    if worker.user_id != user_id:
        return jsonify({'error': 'Unauthorized'}), 403
    
    data = request.get_json() or {}
    
    # Update fields
    for field in ['full_name', 'phone', 'category', 'position', 'hourly_rate', 
                  'city', 'state', 'years_experience', 'skills', 'certifications',
                  'languages', 'available_days', 'available_shifts', 'immediate_availability']:
        if field in data:
            setattr(worker, field, data[field])

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to update worker profile'}), 500

    return jsonify({
        'message': 'Worker profile updated',
        'worker': worker.to_dict()
    }), 200


# ============ BOOKINGS ============

@bp.route('/bookings', methods=['POST'])
@require_auth
def create_booking():
    """Create a staffing booking"""
    employer_id = g.user_id
    data = request.get_json() or {}
    
    # Validate required fields
    for field in ('worker_id', 'shift_date', 'shift_start_time', 'shift_end_time', 'work_location'):
        if not data.get(field):
            return jsonify({'error': f'{field} is required'}), 400

    # Validate worker exists
    worker = StaffingWorker.query.get(data['worker_id'])
    if not worker:
        return jsonify({'error': 'Worker not found'}), 404

    # Parse dates and times
    try:
        shift_date = datetime.strptime(data['shift_date'], '%Y-%m-%d').date()
        shift_start = datetime.strptime(data['shift_start_time'], '%H:%M').time()
        shift_end = datetime.strptime(data['shift_end_time'], '%H:%M').time()
    except ValueError:
        return jsonify({'error': 'Invalid date/time format. Use YYYY-MM-DD and HH:MM'}), 400

    # Calculate duration and total — support hourly and daily rates
    start_datetime = datetime.combine(shift_date, shift_start)
    end_datetime = datetime.combine(shift_date, shift_end)
    duration_hours = (end_datetime - start_datetime).total_seconds() / 3600

    rate_type = data.get('rate_type', worker.rate_type or 'hourly')
    if rate_type == 'daily' and worker.daily_rate:
        # Daily rate: prorate if < 8 hrs, cap at 1 day
        days = max(duration_hours / 8.0, 1.0) if duration_hours > 8 else duration_hours / 8.0
        total_amount = days * worker.daily_rate
        booking_daily_rate = worker.daily_rate
        booking_hourly_rate = worker.hourly_rate
    else:
        rate_type = 'hourly'
        total_amount = duration_hours * worker.hourly_rate
        booking_hourly_rate = worker.hourly_rate
        booking_daily_rate = worker.daily_rate

    commission = total_amount * 0.15  # 15% commission
    
    # Create booking
    booking = StaffingBooking(
        employer_id=employer_id,
        worker_id=data['worker_id'],
        position=worker.position,
        category=worker.category,
        shift_date=shift_date,
        shift_start_time=shift_start,
        shift_end_time=shift_end,
        shift_type=data.get('shift_type'),
        duration_hours=duration_hours,
        work_location=data['work_location'],
        work_address=data.get('work_address'),
        hourly_rate=booking_hourly_rate,
        daily_rate=booking_daily_rate,
        rate_type=rate_type,
        total_amount=total_amount,
        commission_amount=commission,
        special_instructions=data.get('special_instructions'),
        dress_code=data.get('dress_code'),
        required_skills=data.get('required_skills', [])
    )
    
    db.session.add(booking)
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to create booking'}), 500

    return jsonify({
        'message': 'Booking created successfully',
        'booking': booking.to_dict()
    }), 201


@bp.route('/bookings', methods=['GET'])
@require_auth
def get_bookings():
    """Get user's bookings"""
    user_id = g.user_id
    
    # Check if user is employer or worker
    worker = StaffingWorker.query.filter_by(user_id=user_id).first()
    
    if worker:
        # Get bookings where user is the worker
        bookings = StaffingBooking.query.filter_by(worker_id=worker.id).all()
    else:
        # Get bookings where user is the employer
        bookings = StaffingBooking.query.filter_by(employer_id=user_id).all()
    
    return jsonify({
        'total': len(bookings),
        'bookings': [booking.to_dict() for booking in bookings]
    }), 200


@bp.route('/bookings/<booking_id>', methods=['GET'])
@require_auth
def get_booking(booking_id):
    """Get booking details"""
    booking = StaffingBooking.query.get(booking_id)
    
    if not booking:
        return jsonify({'error': 'Booking not found'}), 404
    
    return jsonify(booking.to_dict()), 200


@bp.route('/bookings/<booking_id>/status', methods=['PUT'])
@require_auth
def update_booking_status(booking_id):
    """Update booking status"""
    user_id = g.user_id
    booking = StaffingBooking.query.get(booking_id)
    
    if not booking:
        return jsonify({'error': 'Booking not found'}), 404
    
    data = request.get_json() or {}
    new_status = data.get('status')
    
    if new_status not in ['confirmed', 'in_progress', 'completed', 'cancelled', 'no_show']:
        return jsonify({'error': 'Invalid status'}), 400
    
    booking.status = new_status
    
    if new_status == 'confirmed':
        booking.confirmed_at = datetime.utcnow()
    elif new_status == 'completed':
        booking.completed_at = datetime.utcnow()
        # Update worker stats
        worker = StaffingWorker.query.get(booking.worker_id)
        if worker:
            worker.total_shifts_completed += 1
    
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to update booking status'}), 500

    return jsonify({
        'message': 'Booking status updated',
        'booking': booking.to_dict()
    }), 200


# ============ REVIEWS ============

@bp.route('/reviews', methods=['POST'])
@require_auth
def create_review():
    """Create a review for a worker"""
    employer_id = g.user_id
    data = request.get_json() or {}
    
    # Validate required fields
    if not data.get('booking_id'):
        return jsonify({'error': 'booking_id is required'}), 400
    if 'overall_rating' not in data:
        return jsonify({'error': 'overall_rating is required'}), 400

    # Check if booking exists and is completed
    booking = StaffingBooking.query.get(data['booking_id'])
    if not booking:
        return jsonify({'error': 'Booking not found'}), 404
    
    if booking.status != 'completed':
        return jsonify({'error': 'Can only review completed bookings'}), 400
    
    # Check if review already exists
    existing = StaffingReview.query.filter_by(booking_id=data['booking_id']).first()
    if existing:
        return jsonify({'error': 'Review already exists for this booking'}), 409
    
    # Create review
    review = StaffingReview(
        booking_id=data['booking_id'],
        worker_id=booking.worker_id,
        employer_id=employer_id,
        overall_rating=data['overall_rating'],
        punctuality_rating=data.get('punctuality_rating'),
        professionalism_rating=data.get('professionalism_rating'),
        skill_rating=data.get('skill_rating'),
        communication_rating=data.get('communication_rating'),
        comment=data.get('comment'),
        would_hire_again=data.get('would_hire_again', True)
    )
    
    db.session.add(review)
    
    # Update worker rating
    worker = StaffingWorker.query.get(booking.worker_id)
    if worker:
        all_reviews = StaffingReview.query.filter_by(worker_id=worker.id).all()
        if all_reviews:
            avg_rating = sum(r.overall_rating for r in all_reviews) / len(all_reviews)
            worker.rating = round(avg_rating, 2)
            worker.total_reviews = len(all_reviews)
    
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to submit review'}), 500

    return jsonify({
        'message': 'Review submitted successfully',
        'review': review.to_dict()
    }), 201


@bp.route('/reviews/worker/<worker_id>', methods=['GET'])
def get_worker_reviews(worker_id):
    """Get reviews for a worker"""
    reviews = StaffingReview.query.filter_by(worker_id=worker_id).order_by(StaffingReview.created_at.desc()).all()
    
    return jsonify({
        'total': len(reviews),
        'reviews': [review.to_dict() for review in reviews]
    }), 200


# ============ STATISTICS ============

@bp.route('/stats', methods=['GET'])
@require_auth
def get_staffing_stats():
    """Get platform statistics"""
    total_workers = StaffingWorker.query.filter_by(is_active=True).count()
    verified_workers = StaffingWorker.query.filter_by(is_active=True, is_verified=True).count()
    total_bookings = StaffingBooking.query.count()
    completed_bookings = StaffingBooking.query.filter_by(status='completed').count()
    
    return jsonify({
        'total_workers': total_workers,
        'verified_workers': verified_workers,
        'total_bookings': total_bookings,
        'completed_bookings': completed_bookings
    }), 200


# ── A2: Static staffing catalog — no DB required ───────────────────────────

# Mirrors the categories seeded in initialize_categories.
# This endpoint is always available even before /categories/init is called.
_STAFFING_CATALOG = [
    {'id':'restaurant',    'name':'Restaurant',           'icon':'🍽️',  'positions':['Server','Bartender','Cook','Sous Chef','Host/Hostess','Busser','Food Runner','Dishwasher','Barista','Cashier'],           'rate_ranges':{'hourly':'80-250','daily':'640-2000'},  'shift_types':['morning','afternoon','evening','overnight','split'],   'typical_certifications':['Food Handler Certificate','TESDA NCII Food & Beverage']},
    {'id':'hotel',         'name':'Hotel & Hospitality',  'icon':'🏨',  'positions':['Front Desk Agent','Concierge','Housekeeping','Bellhop','Valet','Room Service','Night Auditor','Laundry Attendant','Banquet Server','Pool Attendant'], 'rate_ranges':{'hourly':'80-220','daily':'640-1760'}, 'shift_types':['morning','afternoon','evening','overnight','full-day'],'typical_certifications':['TESDA NCII Housekeeping','First Aid','NCII Front Office Services']},
    {'id':'catering',      'name':'Catering',             'icon':'🥘',  'positions':['Catering Server','Banquet Captain','Food Prep','Buffet Attendant','Bartender','Dishwasher','Catering Coordinator'],          'rate_ranges':{'hourly':'80-200','daily':'640-1600'}, 'shift_types':['morning','afternoon','evening','full-day'],            'typical_certifications':['Food Handler Certificate','TESDA NCII']},
    {'id':'events',        'name':'Event Staffing',       'icon':'🎉',  'positions':['Event Coordinator','Registration Staff','Setup & Teardown Crew','Ushers','Security','AV Technician','Emcee / Host','Photographer','Videographer','Social Media Coverage'], 'rate_ranges':{'hourly':'100-400','daily':'800-3200'}, 'shift_types':['morning','afternoon','evening','full-day'], 'typical_certifications':['Security License','First Aid']},
    {'id':'promotions',    'name':'Promotions & Marketing','icon':'📣', 'positions':['Brand Ambassador','Promoter','Product Demo Staff','Flyer Distributor','Sampling Staff','Mascot Performer','Trade Show Staff','Market Researcher'], 'rate_ranges':{'hourly':'80-200','daily':'640-1600'}, 'shift_types':['morning','afternoon','full-day'],              'typical_certifications':[]},
    {'id':'retail',        'name':'Retail',               'icon':'🛍️', 'positions':['Sales Associate','Cashier','Stock Clerk','Visual Merchandiser','Customer Service Rep','Loss Prevention','Store Supervisor','Online Order Packer','Inventory Counter'], 'rate_ranges':{'hourly':'70-180','daily':'560-1440'}, 'shift_types':['morning','afternoon','evening','full-day'],           'typical_certifications':[]},
    {'id':'office',        'name':'Office & Admin',       'icon':'💼',  'positions':['Receptionist','Administrative Assistant','Data Entry Clerk','Customer Service','File Clerk','Encoding Staff','Executive Assistant','Office Manager','Payroll Assistant'], 'rate_ranges':{'hourly':'80-220','daily':'640-1760'}, 'shift_types':['morning','afternoon','full-day'],              'typical_certifications':['Computer Literacy Cert','TESDA NCII Office Administration']},
    {'id':'healthcare',    'name':'Healthcare Support',   'icon':'🏥',  'positions':['Nursing Aide','Medical Transcriptionist','Hospital Ward Helper','Dental Assistant','Medical Records Clerk','Lab Aide','Patient Transporter','Pharmacy Assistant'], 'rate_ranges':{'hourly':'100-280','daily':'800-2240'}, 'shift_types':['morning','afternoon','evening','overnight','full-day'],'typical_certifications':['BLS / CPR','First Aid','TESDA NCII Health Care Services']},
    {'id':'elderly-care',  'name':'Elderly Care',         'icon':'👵',  'positions':['Caregiver','Companion','Personal Care Assistant','Home Health Aide','Dementia Care Aide','Night Watch Caregiver'], 'rate_ranges':{'hourly':'80-220','daily':'640-1760'},  'shift_types':['morning','afternoon','evening','overnight','full-day'],'typical_certifications':['TESDA NCII Care Worker','BLS / CPR','First Aid']},
    {'id':'childcare',     'name':'Childcare',            'icon':'👶',  'positions':['Nanny','Babysitter','Au Pair','After-School Care Provider','Tutor (Grade School)','Nursery Aide','Special Needs Companion'], 'rate_ranges':{'hourly':'70-200','daily':'560-1600'}, 'shift_types':['morning','afternoon','evening','full-day'],            'typical_certifications':['Child Development Associate','First Aid','BLS']},
    {'id':'warehouse',     'name':'Warehouse & Logistics','icon':'📦',  'positions':['Picker & Packer','Forklift Operator','Inventory Checker','Sorter','Loading Crew','Delivery Rider','Delivery Driver','Dispatch Coordinator','Quality Control Inspector'], 'rate_ranges':{'hourly':'70-200','daily':'560-1600'}, 'shift_types':['morning','afternoon','evening','overnight','full-day'],'typical_certifications':['Forklift TESDA NC',"Driver's License (for drivers)"]},
    {'id':'construction',  'name':'Construction Support', 'icon':'🏗️', 'positions':['General Laborer','Masonry Helper','Painter Helper','Scaffolding Crew','Site Cleaner','Material Handler','Safety Watch','Traffic Controller'], 'rate_ranges':{'hourly':'70-180','daily':'560-1440'}, 'shift_types':['morning','full-day'],                                  'typical_certifications':['COSH (Construction Safety)','TESDA NC Construction']},
    {'id':'security',      'name':'Security',             'icon':'🛡️', 'positions':['Security Guard','Crowd Controller','Loss Prevention Officer','CCTV Monitor','Access Control Staff','Event Security','Parking Attendant'], 'rate_ranges':{'hourly':'80-200','daily':'640-1600'}, 'shift_types':['morning','afternoon','evening','overnight','full-day'],'typical_certifications':['PNP-Accredited Security License','First Aid','SOSIA']},
    {'id':'drivers',       'name':'Drivers & Transport',  'icon':'🚗',  'positions':['Personal Driver','Company Driver','Shuttle Driver','Truck Driver','Courier Rider','Airport Transfer Driver','School Bus Driver'], 'rate_ranges':{'hourly':'100-250','daily':'800-2000'}, 'shift_types':['morning','afternoon','evening','full-day'],            'typical_certifications':["Professional Driver's License (PDL)",'Defensive Driving Cert']},
    {'id':'it-av',         'name':'IT & AV Support',      'icon':'💻',  'positions':['AV Technician','Lighting Operator','Sound Engineer','Live Stream Operator','IT Help Desk','Network Setup Crew','Video Editor (On-Site)','Teleprompter Operator'], 'rate_ranges':{'hourly':'150-500','daily':'1200-4000'},'shift_types':['morning','afternoon','evening','full-day'],            'typical_certifications':['CompTIA A+','Cisco CCNA (for IT roles)']},
    {'id':'film',          'name':'Film & Media Production','icon':'🎬','positions':['Extra / Background Actor','Production Assistant','Camera Crew','Grip / Gaffer','Makeup Artist (Set)','Wardrobe Assistant','Script Continuity','BTS Photographer'], 'rate_ranges':{'hourly':'100-350','daily':'800-2800'}, 'shift_types':['morning','afternoon','full-day'],                     'typical_certifications':[]},
]


@bp.route('/catalog', methods=['GET'])
def get_staffing_catalog():
    """
    Static staffing service catalog — 16 categories, positions, rates, shifts.
    No database required. Always available.
    Query params:
      q         — keyword search on name / position
      id        — get a single category by its id slug
    """
    q = (request.args.get('q') or '').strip().lower()
    cat_id = (request.args.get('id') or '').strip().lower()

    results = _STAFFING_CATALOG

    if cat_id:
        results = [c for c in results if c['id'] == cat_id]
    elif q:
        results = [
            c for c in results
            if q in c['name'].lower()
            or any(q in p.lower() for p in c['positions'])
        ]

    return jsonify({
        'success': True,
        'count': len(results),
        'currency': 'PHP',
        'rate_unit': 'PHP per hour / per 8-hr day',
        'catalog': results,
    }), 200


# ─────────────────────────────────────────────────────────────────────────────
# v1 Staffing Blueprint — mobile booking flow (registered at /api/v1/staffing)
# Supports: headcount > 1, multi-day shifts, auto-assign, skill filters
# ─────────────────────────────────────────────────────────────────────────────

import uuid as _uuid
import json as _json
from flask import Blueprint

staffing_v1_bp = Blueprint('staffing_v1', __name__, url_prefix='/api/v1/staffing')

# Role → hourly rate lookup (PHP). Falls back to 75/hr if unknown.
_ROLE_RATES = {
    'event-staff': 94, 'restaurant-staff': 81, 'hotel-staff': 88,
    'office-support': 100, 'childcare': 113, 'elderly-care': 119,
    'retail-staff': 75, 'healthcare-support': 150, 'security': 106, 'driver': 125,
}


class StaffingBookingV1(db.Model):
    """
    Multi-staff, multi-day staffing booking (v1 mobile flow).
    Complements the legacy StaffingBooking model.
    """
    __tablename__ = 'staffing_bookings_v1'

    id                   = db.Column(db.String(36), primary_key=True, default=lambda: str(_uuid.uuid4()))
    employer_id          = db.Column(db.Integer, nullable=False, index=True)
    service_type         = db.Column(db.String(64), nullable=False)
    headcount            = db.Column(db.Integer, nullable=False, default=1)
    duration_hours       = db.Column(db.Float, nullable=False, default=8)
    dress_code           = db.Column(db.String(64), nullable=True)
    required_skills      = db.Column(db.Text, nullable=True)   # JSON array
    notes                = db.Column(db.Text, nullable=True)
    location             = db.Column(db.Text, nullable=True)
    venue                = db.Column(db.Text, nullable=True)
    is_multi_day         = db.Column(db.Boolean, default=False)
    shifts_json          = db.Column(db.Text, nullable=True)   # JSON [{date, start_time}]
    auto_assign          = db.Column(db.Boolean, default=True)
    assigned_provider_ids = db.Column(db.Text, nullable=True)  # JSON array of provider IDs
    payment_method       = db.Column(db.String(32), default='gcash')
    hourly_rate          = db.Column(db.Float, nullable=True)
    total_amount         = db.Column(db.Float, nullable=True)
    commission_amount    = db.Column(db.Float, nullable=True)
    status               = db.Column(db.String(32), default='pending', index=True)
    # pending → confirmed → in_progress → completed | cancelled
    created_at           = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at           = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def to_dict(self):
        return {
            'id':              self.id,
            'employer_id':     self.employer_id,
            'service_type':    self.service_type,
            'headcount':       self.headcount,
            'duration_hours':  self.duration_hours,
            'dress_code':      self.dress_code,
            'required_skills': _json.loads(self.required_skills or '[]'),
            'notes':           self.notes,
            'location':        self.location,
            'venue':           self.venue,
            'is_multi_day':    self.is_multi_day,
            'shifts':          _json.loads(self.shifts_json or '[]'),
            'auto_assign':     self.auto_assign,
            'payment_method':  self.payment_method,
            'hourly_rate':     self.hourly_rate,
            'total_amount':    self.total_amount,
            'commission_amount': self.commission_amount,
            'status':          self.status,
            'created_at':      self.created_at.isoformat() if self.created_at else None,
        }


@staffing_v1_bp.route('/bookings', methods=['POST'])
@require_auth
def v1_create_booking():
    """
    Create a multi-staff staffing booking from the mobile booking flow.

    Body (JSON):
      service_type          str   required  Role ID (e.g. 'event-staff')
      headcount             int   required  Number of staff (1–50)
      duration_hours        float required  Shift length in hours
      dress_code            str   optional  smart_casual | formal | uniform | all_black | branded | none
      required_skills       list  optional  ['Bartending', 'Food Service', ...]
      notes                 str   optional  Special instructions
      location              str   required  Work address
      venue                 str   optional  Venue / establishment name
      is_multi_day          bool  optional  True for multiple shifts
      shifts                list  required  [{date: 'YYYY-MM-DD', start_time: 'HH:MM'}, ...]
      auto_assign           bool  optional  true = SwiftFix picks best staff
      selected_provider_ids list  optional  Provider IDs if auto_assign=false
      payment_method        str   optional  gcash | maya | card | cod
      total_amount          float optional  Client-calculated total (for reference)

    Returns: { booking_id, booking, message }
    """
    data = request.get_json(silent=True) or {}
    employer_id = g.user_id

    # ── Validation ──────────────────────────────────────────────────────────
    service_type = (data.get('service_type') or '').strip()
    if not service_type:
        return jsonify({'error': 'service_type is required'}), 400

    try:
        headcount = int(data.get('headcount', 1))
    except (TypeError, ValueError):
        return jsonify({'error': 'headcount must be a number'}), 400
    if not (1 <= headcount <= 50):
        return jsonify({'error': 'headcount must be between 1 and 50'}), 400

    try:
        duration_hours = float(data.get('duration_hours', 8))
    except (TypeError, ValueError):
        return jsonify({'error': 'duration_hours must be a number'}), 400
    if not (0.5 <= duration_hours <= 24):
        return jsonify({'error': 'duration_hours must be between 0.5 and 24'}), 400

    shifts = data.get('shifts', [])
    if not shifts:
        return jsonify({'error': 'At least one shift is required'}), 400
    if len(shifts) > 90:
        return jsonify({'error': 'Maximum 90 shifts per booking'}), 400

    location = (data.get('location') or '').strip()
    if not location:
        return jsonify({'error': 'location is required'}), 400

    # ── Pricing ─────────────────────────────────────────────────────────────
    hourly_rate = _ROLE_RATES.get(service_type, 75)   # PHP per hour per person
    num_days    = len(shifts)
    subtotal    = hourly_rate * duration_hours * headcount * num_days
    commission  = subtotal * 0.10   # 10% platform fee
    total       = subtotal + commission

    # ── Create record ────────────────────────────────────────────────────────
    booking = StaffingBookingV1(
        employer_id=employer_id,
        service_type=service_type,
        headcount=headcount,
        duration_hours=duration_hours,
        dress_code=data.get('dress_code', 'smart_casual'),
        required_skills=_json.dumps(data.get('required_skills', [])),
        notes=data.get('notes', ''),
        location=location,
        venue=data.get('venue', ''),
        is_multi_day=bool(data.get('is_multi_day', False)),
        shifts_json=_json.dumps(shifts),
        auto_assign=bool(data.get('auto_assign', True)),
        assigned_provider_ids=_json.dumps(data.get('selected_provider_ids', [])),
        payment_method=data.get('payment_method', 'gcash'),
        hourly_rate=hourly_rate,
        total_amount=round(total, 2),
        commission_amount=round(commission, 2),
        status='pending',
    )
    db.session.add(booking)

    # ── Auto-assign: find top-rated available providers for this role ────────
    if booking.auto_assign:
        try:
            from backend.models.provider import Provider
            candidates = Provider.query.filter(
                Provider.is_active == True,
                Provider.is_available == True,
                Provider.is_verified == True,
            ).order_by(
                Provider.rating.desc(),
                Provider.total_reviews.desc(),
            ).limit(headcount * 3).all()

            # Greedily assign up to headcount providers
            assigned = []
            for p in candidates:
                if len(assigned) >= headcount:
                    break
                # Check service_types field contains this role
                if p.service_types and service_type.replace('-', ' ').lower() in str(p.service_types).lower():
                    assigned.append(p.id)

            # Fallback: take any verified providers if not enough matched
            if len(assigned) < headcount:
                for p in candidates:
                    if len(assigned) >= headcount:
                        break
                    if p.id not in assigned:
                        assigned.append(p.id)

            booking.assigned_provider_ids = _json.dumps(assigned)
            if assigned:
                booking.status = 'confirmed'
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning('Auto-assign failed: %s', exc)

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to create booking'}), 500

    # ── Send notifications ───────────────────────────────────────────────────
    try:
        from backend.utils.notifications import send_notification
        send_notification(
            user_id=str(employer_id),
            title='✅ Staffing Booking Confirmed!',
            message=f'{headcount} {service_type.replace("-", " ").title()} booked for {num_days} day(s). Ref: {booking.id[:8].upper()}',
            type='staffing_booking_confirmed',
        )
    except Exception:
        pass

    return jsonify({
        'message':    'Staffing booking created successfully',
        'booking_id': booking.id,
        'reference':  booking.id[:12].upper(),
        'booking':    booking.to_dict(),
        'pricing': {
            'hourly_rate':      hourly_rate,
            'subtotal':         round(subtotal, 2),
            'commission':       round(commission, 2),
            'total':            round(total, 2),
            'currency':         'PHP',
        },
    }), 201


@staffing_v1_bp.route('/bookings', methods=['GET'])
@require_auth
def v1_get_my_bookings():
    """Get all staffing bookings for the authenticated employer."""
    employer_id = g.user_id
    bookings = StaffingBookingV1.query.filter_by(employer_id=employer_id)\
        .order_by(StaffingBookingV1.created_at.desc()).all()
    return jsonify({'bookings': [b.to_dict() for b in bookings], 'total': len(bookings)}), 200


@staffing_v1_bp.route('/bookings/<booking_id>', methods=['GET'])
@require_auth
def v1_get_booking(booking_id):
    """Get a specific staffing booking."""
    booking = StaffingBookingV1.query.get(booking_id)
    if not booking:
        return jsonify({'error': 'Booking not found'}), 404
    if booking.employer_id != g.user_id and not getattr(g, 'is_admin', False):
        return jsonify({'error': 'Not authorized'}), 403
    return jsonify(booking.to_dict()), 200


@staffing_v1_bp.route('/bookings/<booking_id>/cancel', methods=['POST'])
@require_auth
def v1_cancel_booking(booking_id):
    """Cancel a staffing booking (within allowed window)."""
    booking = StaffingBookingV1.query.get(booking_id)
    if not booking:
        return jsonify({'error': 'Booking not found'}), 404
    if booking.employer_id != g.user_id and not getattr(g, 'is_admin', False):
        return jsonify({'error': 'Not authorized'}), 403
    if booking.status in ('completed', 'cancelled'):
        return jsonify({'error': f'Cannot cancel a booking in {booking.status} status'}), 400

    data = request.get_json(silent=True) or {}
    booking.status = 'cancelled'
    booking.notes  = (booking.notes or '') + f'\n[Cancelled: {data.get("reason", "no reason given")}]'
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()
        return jsonify({'error': 'Failed to cancel booking'}), 500
    return jsonify({'message': 'Booking cancelled', 'booking': booking.to_dict()}), 200


@staffing_v1_bp.route('/roles', methods=['GET'])
def v1_get_roles():
    """Return available staffing roles with rates."""
    roles = [
        {'id': 'event-staff',        'name': 'Event Staff',        'icon': '🎉', 'rate_php_per_hr': 94},
        {'id': 'restaurant-staff',   'name': 'Restaurant Staff',   'icon': '🍽️', 'rate_php_per_hr': 81},
        {'id': 'hotel-staff',        'name': 'Hotel Staff',        'icon': '🏨', 'rate_php_per_hr': 88},
        {'id': 'office-support',     'name': 'Office Support',     'icon': '💼', 'rate_php_per_hr': 100},
        {'id': 'childcare',          'name': 'Childcare',          'icon': '👶', 'rate_php_per_hr': 113},
        {'id': 'elderly-care',       'name': 'Elderly Care',       'icon': '👵', 'rate_php_per_hr': 119},
        {'id': 'retail-staff',       'name': 'Retail Staff',       'icon': '🛍️', 'rate_php_per_hr': 75},
        {'id': 'healthcare-support', 'name': 'Healthcare Support', 'icon': '🏥', 'rate_php_per_hr': 150},
        {'id': 'security',           'name': 'Security Guard',     'icon': '🛡️', 'rate_php_per_hr': 106},
        {'id': 'driver',             'name': 'Driver / Shuttle',   'icon': '🚗', 'rate_php_per_hr': 125},
    ]
    return jsonify({'roles': roles, 'currency': 'PHP', 'rate_unit': 'per person per hour'}), 200
