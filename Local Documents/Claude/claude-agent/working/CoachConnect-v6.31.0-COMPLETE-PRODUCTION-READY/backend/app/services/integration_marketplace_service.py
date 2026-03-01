"""
Integration Marketplace Service - v6.13.0
Core service for managing integrations, OAuth, and marketplace
"""

import logging
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from cryptography.fernet import Fernet
import os

logger = logging.getLogger(__name__)


class IntegrationMarketplaceService:
    """Service for integration marketplace operations"""
    
    # Encryption key for credentials (should be in environment variable)
    ENCRYPTION_KEY = os.getenv('INTEGRATION_ENCRYPTION_KEY', Fernet.generate_key())
    cipher = Fernet(ENCRYPTION_KEY)
    
    @classmethod
    def get_marketplace_catalog(cls, category: str = None) -> List[Dict]:
        """Get available integrations"""
        from app.models.integration_models import IntegrationProvider
        
        query = IntegrationProvider.query.filter_by(is_active=True)
        
        if category:
            query = query.filter_by(category=category)
        
        providers = query.order_by(IntegrationProvider.display_name).all()
        return [p.to_dict() for p in providers]
    
    @classmethod
    def get_provider_details(cls, provider_id: int) -> Optional[Dict]:
        """Get integration provider details"""
        from app.models.integration_models import IntegrationProvider
        
        provider = IntegrationProvider.query.get(provider_id)
        return provider.to_dict() if provider else None
    
    @classmethod
    def get_user_integrations(cls, user_id: int) -> List[Dict]:
        """Get user's connected integrations"""
        from app.models.integration_models import UserIntegration
        
        integrations = UserIntegration.query.filter_by(user_id=user_id).all()
        return [i.to_dict() for i in integrations]
    
    @classmethod
    def initiate_oauth_connection(
        cls,
        user_id: int,
        provider_id: int,
        redirect_uri: str
    ) -> Dict:
        """Initiate OAuth 2.0 authorization flow"""
        from app.models.integration_models import IntegrationProvider
        
        provider = IntegrationProvider.query.get(provider_id)
        if not provider or provider.auth_type != 'oauth2':
            raise ValueError("Invalid provider or auth type")
        
        # Generate state for CSRF protection
        import secrets
        state = secrets.token_urlsafe(32)
        
        # Store state temporarily (in production, use Redis/cache)
        # For now, store in session or return to client
        
        # Build authorization URL
        auth_url = f"{provider.oauth_authorize_url}?"
        auth_url += f"client_id={os.getenv(f'{provider.name.upper()}_CLIENT_ID')}"
        auth_url += f"&redirect_uri={redirect_uri}"
        auth_url += f"&scope={' '.join(provider.oauth_scopes)}"
        auth_url += f"&state={state}"
        auth_url += "&response_type=code"
        
        return {
            'authorization_url': auth_url,
            'state': state,
            'provider_id': provider_id
        }
    
    @classmethod
    def complete_oauth_connection(
        cls,
        user_id: int,
        provider_id: int,
        auth_code: str,
        redirect_uri: str
    ) -> 'UserIntegration':
        """Complete OAuth flow and store credentials"""
        from app.models.integration_models import (
            IntegrationProvider, UserIntegration, IntegrationCredential
        )
        from app import db
        
        provider = IntegrationProvider.query.get(provider_id)
        if not provider:
            raise ValueError("Invalid provider")
        
        # Exchange authorization code for tokens
        token_data = cls._exchange_oauth_code(provider, auth_code, redirect_uri)
        
        # Get user info from provider
        user_info = cls._get_oauth_user_info(provider, token_data['access_token'])
        
        # Create user integration
        integration = UserIntegration(
            user_id=user_id,
            provider_id=provider_id,
            external_account_id=user_info.get('id'),
            external_account_email=user_info.get('email'),
            status='connected'
        )
        
        db.session.add(integration)
        db.session.flush()  # Get integration ID
        
        # Store encrypted credentials
        credentials = IntegrationCredential(
            integration_id=integration.id,
            access_token=cls._encrypt(token_data['access_token']),
            refresh_token=cls._encrypt(token_data.get('refresh_token', '')),
            token_type=token_data.get('token_type', 'Bearer'),
            expires_at=datetime.utcnow() + timedelta(seconds=token_data.get('expires_in', 3600)),
            scope=token_data.get('scope', '')
        )
        
        db.session.add(credentials)
        db.session.commit()
        
        logger.info(f"Connected {provider.name} for user {user_id}")
        return integration
    
    @classmethod
    def _exchange_oauth_code(cls, provider: 'IntegrationProvider', code: str, redirect_uri: str) -> Dict:
        """Exchange authorization code for access token"""
        response = requests.post(
            provider.oauth_token_url,
            data={
                'grant_type': 'authorization_code',
                'code': code,
                'redirect_uri': redirect_uri,
                'client_id': os.getenv(f'{provider.name.upper()}_CLIENT_ID'),
                'client_secret': os.getenv(f'{provider.name.upper()}_CLIENT_SECRET')
            },
            headers={'Accept': 'application/json'}
        )
        
        response.raise_for_status()
        return response.json()
    
    @classmethod
    def _get_oauth_user_info(cls, provider: 'IntegrationProvider', access_token: str) -> Dict:
        """Get user information from OAuth provider"""
        # Provider-specific user info endpoints
        user_info_endpoints = {
            'google_calendar': 'https://www.googleapis.com/oauth2/v2/userinfo',
            'microsoft_outlook': 'https://graph.microsoft.com/v1.0/me',
            'salesforce': 'https://login.salesforce.com/services/oauth2/userinfo',
            'hubspot': 'https://api.hubapi.com/oauth/v1/access-tokens/',
            'slack': 'https://slack.com/api/users.identity',
            'fitbit': 'https://api.fitbit.com/1/user/-/profile.json'
        }
        
        endpoint = user_info_endpoints.get(provider.name)
        if not endpoint:
            return {'id': 'unknown', 'email': 'unknown@example.com'}
        
        response = requests.get(
            endpoint,
            headers={'Authorization': f'Bearer {access_token}'}
        )
        
        response.raise_for_status()
        return response.json()
    
    @classmethod
    def refresh_access_token(cls, integration_id: int) -> bool:
        """Refresh expired access token"""
        from app.models.integration_models import UserIntegration, IntegrationCredential
        from app import db
        
        integration = UserIntegration.query.get(integration_id)
        if not integration:
            return False
        
        credentials = integration.credentials[0] if integration.credentials else None
        if not credentials or not credentials.refresh_token:
            return False
        
        provider = integration.provider
        
        try:
            response = requests.post(
                provider.oauth_token_url,
                data={
                    'grant_type': 'refresh_token',
                    'refresh_token': cls._decrypt(credentials.refresh_token),
                    'client_id': os.getenv(f'{provider.name.upper()}_CLIENT_ID'),
                    'client_secret': os.getenv(f'{provider.name.upper()}_CLIENT_SECRET')
                }
            )
            
            response.raise_for_status()
            token_data = response.json()
            
            # Update credentials
            credentials.access_token = cls._encrypt(token_data['access_token'])
            if 'refresh_token' in token_data:
                credentials.refresh_token = cls._encrypt(token_data['refresh_token'])
            credentials.expires_at = datetime.utcnow() + timedelta(seconds=token_data.get('expires_in', 3600))
            
            db.session.commit()
            
            logger.info(f"Refreshed token for integration {integration_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to refresh token: {str(e)}")
            integration.status = 'error'
            integration.last_error = str(e)
            db.session.commit()
            return False
    
    @classmethod
    def disconnect_integration(cls, integration_id: int) -> bool:
        """Disconnect integration"""
        from app.models.integration_models import UserIntegration
        from app import db
        
        integration = UserIntegration.query.get(integration_id)
        if not integration:
            return False
        
        integration.status = 'disconnected'
        integration.disconnected_at = datetime.utcnow()
        integration.sync_enabled = False
        
        db.session.commit()
        
        logger.info(f"Disconnected integration {integration_id}")
        return True
    
    @classmethod
    def _encrypt(cls, value: str) -> str:
        """Encrypt sensitive data"""
        if not value:
            return ''
        return cls.cipher.encrypt(value.encode()).decode()
    
    @classmethod
    def _decrypt(cls, encrypted_value: str) -> str:
        """Decrypt sensitive data"""
        if not encrypted_value:
            return ''
        return cls.cipher.decrypt(encrypted_value.encode()).decode()
    
    @classmethod
    def get_integration_statistics(cls, user_id: int) -> Dict:
        """Get user's integration statistics"""
        from app.models.integration_models import UserIntegration, IntegrationSync
        
        integrations = UserIntegration.query.filter_by(user_id=user_id).all()
        
        total = len(integrations)
        connected = sum(1 for i in integrations if i.status == 'connected')
        error = sum(1 for i in integrations if i.status == 'error')
        
        # Sync statistics
        total_syncs = sum(i.total_syncs for i in integrations)
        successful_syncs = sum(i.successful_syncs for i in integrations)
        
        # Categories
        categories = {}
        for integration in integrations:
            cat = integration.provider.category
            categories[cat] = categories.get(cat, 0) + 1
        
        return {
            'total_integrations': total,
            'connected': connected,
            'error': error,
            'disconnected': total - connected - error,
            'total_syncs': total_syncs,
            'successful_syncs': successful_syncs,
            'success_rate': round((successful_syncs / total_syncs * 100), 1) if total_syncs > 0 else 0,
            'by_category': categories
        }
