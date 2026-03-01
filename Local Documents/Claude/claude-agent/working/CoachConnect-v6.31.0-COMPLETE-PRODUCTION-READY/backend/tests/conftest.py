"""
Test configuration and fixtures
"""
import pytest
import os
from datetime import datetime, timedelta
from app import create_app, db
from app.models.marketplace_models import User
from app.models.tenant import Tenant
from app.models.coach_models import CoachProfile, CoachingBooking
from flask_jwt_extended import create_access_token, create_refresh_token
from werkzeug.security import generate_password_hash


@pytest.fixture(scope='session')
def app():
    """Create application for testing"""
    os.environ['FLASK_ENV'] = 'testing'
    os.environ['DATABASE_URL'] = 'sqlite:///:memory:'
    os.environ['TESTING'] = 'true'
    
    app = create_app('testing')
    app.config.update({
        'TESTING': True,
        'SQLALCHEMY_DATABASE_URI': 'sqlite:///:memory:',
        'WTF_CSRF_ENABLED': False,
        'JWT_SECRET_KEY': 'test-secret-key',
        'SECRET_KEY': 'test-secret-key',
        'SERVER_NAME': 'localhost:5000'
    })
    
    with app.app_context():
        db.create_all()
        yield app
        db.session.remove()
        db.drop_all()


@pytest.fixture(scope='function')
def client(app):
    """Test client"""
    return app.test_client()


@pytest.fixture(scope='function')
def db_session(app):
    """Database session for tests"""
    with app.app_context():
        db.session.begin_nested()
        yield db.session
        db.session.rollback()


@pytest.fixture(scope='function')
def tenant(db_session):
    """Create test tenant"""
    tenant = Tenant(
        name='Test Coaching Company',
        subdomain='test',
        is_active=True
    )
    db_session.add(tenant)
    db_session.commit()
    return tenant


@pytest.fixture(scope='function')
def user(db_session, tenant):
    """Create test user"""
    user = User(
        email='test@example.com',
        username='testuser',
        password_hash=generate_password_hash('TestPass123!'),
        role='client',
        tenant_id=tenant.id,
        is_active=True,
        email_verified=True
    )
    db_session.add(user)
    db_session.commit()
    return user


@pytest.fixture(scope='function')
def coach(db_session, tenant):
    """Create test coach"""
    coach_user = User(
        email='coach@example.com',
        username='testcoach',
        password_hash=generate_password_hash('CoachPass123!'),
        role='coach',
        tenant_id=tenant.id,
        is_active=True,
        email_verified=True
    )
    db_session.add(coach_user)
    db_session.commit()
    
    coach_profile = CoachProfile(
        user_id=coach_user.id,
        tenant_id=tenant.id,
        years_experience=5,
        hourly_rate=100.00
    )
    db_session.add(coach_profile)
    db_session.commit()
    
    return coach_user


@pytest.fixture(scope='function')
def admin(db_session, tenant):
    """Create test admin"""
    admin = User(
        email='admin@example.com',
        username='admin',
        password_hash=generate_password_hash('AdminPass123!'),
        role='admin',
        tenant_id=tenant.id,
        is_active=True,
        email_verified=True
    )
    db_session.add(admin)
    db_session.commit()
    return admin


@pytest.fixture(scope='function')
def auth_token(app, user):
    """Generate auth token for user"""
    with app.app_context():
        token = create_access_token(identity=user.id)
        return token


@pytest.fixture(scope='function')
def refresh_token(app, user):
    """Generate refresh token for user"""
    with app.app_context():
        token = create_refresh_token(identity=user.id)
        return token


@pytest.fixture(scope='function')
def coach_token(app, coach):
    """Generate auth token for coach"""
    with app.app_context():
        token = create_access_token(identity=coach.id)
        return token


@pytest.fixture(scope='function')
def admin_token(app, admin):
    """Generate auth token for admin"""
    with app.app_context():
        token = create_access_token(identity=admin.id)
        return token


@pytest.fixture(scope='function')
def auth_headers(auth_token):
    """Headers with auth token"""
    return {
        'Authorization': f'Bearer {auth_token}',
        'Content-Type': 'application/json'
    }


@pytest.fixture(scope='function')
def coach_headers(coach_token):
    """Headers with coach token"""
    return {
        'Authorization': f'Bearer {coach_token}',
        'Content-Type': 'application/json'
    }


@pytest.fixture(scope='function')
def admin_headers(admin_token):
    """Headers with admin token"""
    return {
        'Authorization': f'Bearer {admin_token}',
        'Content-Type': 'application/json'
    }


@pytest.fixture(scope='function')
def booking(db_session, user, coach, tenant):
    """Create test booking"""
    booking = CoachingBooking(
        client_id=user.id,
        coach_id=coach.id,
        tenant_id=tenant.id,
        session_date=datetime.utcnow() + timedelta(days=1),
        duration_minutes=60,
        price=100.00,
        status='confirmed'
    )
    db_session.add(booking)
    db_session.commit()
    return booking


@pytest.fixture(scope='function')
def second_tenant(db_session):
    """Create second tenant for isolation testing"""
    tenant = Tenant(
        name='Second Coaching Company',
        subdomain='second',
        is_active=True
    )
    db_session.add(tenant)
    db_session.commit()
    return tenant


@pytest.fixture(scope='function')
def second_tenant_user(db_session, second_tenant):
    """Create user in second tenant"""
    user = User(
        email='other@example.com',
        username='otheruser',
        password_hash=generate_password_hash('OtherPass123!'),
        role='client',
        tenant_id=second_tenant.id,
        is_active=True,
        email_verified=True
    )
    db_session.add(user)
    db_session.commit()
    return user
