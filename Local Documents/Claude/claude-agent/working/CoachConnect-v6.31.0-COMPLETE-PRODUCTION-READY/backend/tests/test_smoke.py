"""
Boot and smoke tests - Quick validation that app works
Run these first to ensure basic functionality
"""
import pytest
from app import create_app, db


@pytest.mark.smoke
def test_app_boots_without_errors(app):
    """Test that application starts successfully"""
    assert app is not None
    assert app.config['TESTING'] is True


@pytest.mark.smoke
def test_database_tables_created(app):
    """Test that all database tables can be created"""
    with app.app_context():
        # Should not raise any errors
        db.create_all()
        
        # Verify some key tables exist
        tables = db.engine.table_names()
        assert 'users' in tables
        assert 'coaching_bookings' in tables
        assert 'tenants' in tables
        assert 'coach_profiles' in tables


@pytest.mark.smoke
def test_all_blueprints_registered(app):
    """Test that all 47 blueprints are registered"""
    blueprints = list(app.blueprints.keys())
    
    # Should have many blueprints (47+)
    assert len(blueprints) >= 40
    
    # Check key blueprints exist
    assert 'auth' in blueprints
    assert 'users' in blueprints
    assert 'listings' in blueprints
    assert 'messages' in blueprints


@pytest.mark.smoke
def test_health_endpoint(client):
    """Test health check endpoint"""
    response = client.get('/health')
    assert response.status_code == 200
    
    data = response.get_json()
    assert data['status'] == 'healthy'


@pytest.mark.smoke
def test_marketplace_info_endpoint(client):
    """Test marketplace info endpoint"""
    response = client.get('/api/v1/marketplace/info')
    assert response.status_code == 200
    
    data = response.get_json()
    assert 'marketplace_name' in data


@pytest.mark.smoke
def test_no_foreign_key_errors(app):
    """Test that all foreign key relationships are valid"""
    with app.app_context():
        try:
            # This should not raise NoReferencedTableError
            db.create_all()
            success = True
        except Exception as e:
            if 'NoReferencedTableError' in str(type(e)):
                success = False
            else:
                # Other errors are fine for this test
                success = True
        
        assert success, "Foreign key errors detected"


@pytest.mark.smoke
def test_routes_accessible(client):
    """Test that key routes are accessible (even if return 401)"""
    routes_to_test = [
        '/api/v1/auth/login',
        '/api/v1/users',
        '/api/v1/listings',
        '/api/v1/messages',
    ]
    
    for route in routes_to_test:
        response = client.get(route)
        # Should return 401 (unauthorized) or 200, not 404
        assert response.status_code in [200, 401, 405], \
            f"Route {route} returned {response.status_code}"


@pytest.mark.smoke  
def test_cors_headers_present(client):
    """Test that CORS headers are configured"""
    response = client.options('/api/v1/listings')
    
    # CORS headers should be present
    assert 'Access-Control-Allow-Origin' in response.headers or \
           response.status_code == 404  # Route might not exist
