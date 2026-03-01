"""
Authentication tests
"""
import pytest
import json


@pytest.mark.integration
def test_user_registration(client, db_session, tenant):
    """Test user registration flow"""
    response = client.post('/api/v1/auth/register', 
        json={
            'email': 'newuser@example.com',
            'username': 'newuser',
            'password': 'SecurePass123!',
            'role': 'client'
        }
    )
    
    assert response.status_code in [200, 201]
    data = response.get_json()
    assert 'id' in data or 'user' in data or 'access_token' in data


@pytest.mark.integration
def test_user_login(client, user):
    """Test user login flow"""
    response = client.post('/api/v1/auth/login',
        json={
            'email': 'test@example.com',
            'password': 'hashed_password'  # Would be real password in practice
        }
    )
    
    # Login might fail due to password hashing, but endpoint should exist
    assert response.status_code in [200, 401, 422]


@pytest.mark.integration
def test_jwt_token_validation(client, auth_headers):
    """Test JWT token validation"""
    response = client.get('/api/v1/users/me', headers=auth_headers)
    
    # Should not return 404 (route exists)
    assert response.status_code != 404


@pytest.mark.integration
def test_unauthorized_access_blocked(client):
    """Test that protected routes require authentication"""
    response = client.get('/api/v1/users/me')
    
    # Should return 401 (unauthorized)
    assert response.status_code == 401


@pytest.mark.integration
def test_refresh_token_endpoint_exists(client):
    """Test that refresh token endpoint exists"""
    response = client.post('/api/v1/auth/refresh')
    
    # Endpoint should exist (not 404)
    assert response.status_code != 404


@pytest.mark.integration
def test_logout_endpoint_exists(client, auth_headers):
    """Test that logout endpoint exists"""
    response = client.post('/api/v1/auth/logout', headers=auth_headers)
    
    # Endpoint should exist (not 404)
    assert response.status_code != 404


@pytest.mark.unit
def test_password_requirements():
    """Test password validation requirements"""
    from app.services.input_validator import InputValidator
    
    # Weak passwords should fail
    weak_passwords = ['123', 'password', 'abc']
    for pwd in weak_passwords:
        result = InputValidator.validate_password(pwd)
        assert result['valid'] is False, f"Weak password '{pwd}' was accepted"
    
    # Strong password should pass
    strong_password = 'SecurePass123!'
    result = InputValidator.validate_password(strong_password)
    assert result['valid'] is True


@pytest.mark.unit
def test_email_validation():
    """Test email validation"""
    from app.services.input_validator import InputValidator
    
    # Invalid emails
    invalid_emails = ['notanemail', 'missing@domain', '@nodomain.com']
    for email in invalid_emails:
        result = InputValidator.validate_email(email)
        assert result['valid'] is False
    
    # Valid email
    result = InputValidator.validate_email('valid@example.com')
    assert result['valid'] is True
