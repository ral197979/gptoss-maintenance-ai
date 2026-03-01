"""
Currency Service - Handles currency conversion and exchange rate updates
Supports multiple exchange rate providers
"""
import requests
from decimal import Decimal
from datetime import datetime, timedelta
from flask import current_app
from app import db
from app.models.currency import Currency, ExchangeRate, UserCurrencyPreference
from app.utils.cache import cache


class CurrencyService:
    """Service for currency operations"""
    
    # Major currencies supported
    SUPPORTED_CURRENCIES = {
        'USD': {'name': 'US Dollar', 'symbol': '$', 'decimal_places': 2},
        'EUR': {'name': 'Euro', 'symbol': '€', 'decimal_places': 2},
        'GBP': {'name': 'British Pound', 'symbol': '£', 'decimal_places': 2},
        'JPY': {'name': 'Japanese Yen', 'symbol': '¥', 'decimal_places': 0},
        'CNY': {'name': 'Chinese Yuan', 'symbol': '¥', 'decimal_places': 2},
        'AUD': {'name': 'Australian Dollar', 'symbol': 'A$', 'decimal_places': 2},
        'CAD': {'name': 'Canadian Dollar', 'symbol': 'C$', 'decimal_places': 2},
        'CHF': {'name': 'Swiss Franc', 'symbol': 'CHF', 'decimal_places': 2},
        'INR': {'name': 'Indian Rupee', 'symbol': '₹', 'decimal_places': 2},
        'BRL': {'name': 'Brazilian Real', 'symbol': 'R$', 'decimal_places': 2},
        'MXN': {'name': 'Mexican Peso', 'symbol': 'MX$', 'decimal_places': 2},
        'ZAR': {'name': 'South African Rand', 'symbol': 'R', 'decimal_places': 2},
        'SGD': {'name': 'Singapore Dollar', 'symbol': 'S$', 'decimal_places': 2},
        'HKD': {'name': 'Hong Kong Dollar', 'symbol': 'HK$', 'decimal_places': 2},
        'NZD': {'name': 'New Zealand Dollar', 'symbol': 'NZ$', 'decimal_places': 2},
        'SEK': {'name': 'Swedish Krona', 'symbol': 'kr', 'decimal_places': 2},
        'NOK': {'name': 'Norwegian Krone', 'symbol': 'kr', 'decimal_places': 2},
        'DKK': {'name': 'Danish Krone', 'symbol': 'kr', 'decimal_places': 2},
        'KRW': {'name': 'South Korean Won', 'symbol': '₩', 'decimal_places': 0},
        'RUB': {'name': 'Russian Ruble', 'symbol': '₽', 'decimal_places': 2},
    }
    
    @staticmethod
    def initialize_currencies():
        """Initialize currencies in database"""
        for code, info in CurrencyService.SUPPORTED_CURRENCIES.items():
            currency = Currency.query.filter_by(code=code).first()
            if not currency:
                currency = Currency(
                    code=code,
                    name=info['name'],
                    symbol=info['symbol'],
                    decimal_places=info['decimal_places'],
                    is_active=True
                )
                db.session.add(currency)
        db.session.commit()
    
    @staticmethod
    @cache.memoize(timeout=3600)  # Cache for 1 hour
    def get_exchange_rate(from_currency_code, to_currency_code):
        """Get exchange rate between two currencies"""
        if from_currency_code == to_currency_code:
            return Decimal('1.0')
        
        # Try to get from database first
        from_currency = Currency.query.filter_by(code=from_currency_code, is_active=True).first()
        to_currency = Currency.query.filter_by(code=to_currency_code, is_active=True).first()
        
        if not from_currency or not to_currency:
            raise ValueError(f"Currency not found: {from_currency_code} or {to_currency_code}")
        
        exchange_rate = ExchangeRate.query.filter_by(
            from_currency_id=from_currency.id,
            to_currency_id=to_currency.id
        ).first()
        
        # If rate exists and is recent (less than 24 hours old), use it
        if exchange_rate and (datetime.utcnow() - exchange_rate.updated_at) < timedelta(hours=24):
            return exchange_rate.rate
        
        # Otherwise, fetch from API
        rate = CurrencyService._fetch_exchange_rate_from_api(from_currency_code, to_currency_code)
        
        # Update database
        if exchange_rate:
            exchange_rate.rate = rate
            exchange_rate.updated_at = datetime.utcnow()
        else:
            exchange_rate = ExchangeRate(
                from_currency_id=from_currency.id,
                to_currency_id=to_currency.id,
                rate=rate,
                source='exchangerate-api'
            )
            db.session.add(exchange_rate)
        
        db.session.commit()
        return rate
    
    @staticmethod
    def _fetch_exchange_rate_from_api(from_currency, to_currency):
        """Fetch exchange rate from external API"""
        try:
            # Using exchangerate-api.com (free tier: 1500 requests/month)
            api_key = current_app.config.get('EXCHANGE_RATE_API_KEY', 'demo')
            url = f"https://v6.exchangerate-api.com/v6/{api_key}/pair/{from_currency}/{to_currency}"
            
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            data = response.json()
            
            if data.get('result') == 'success':
                return Decimal(str(data['conversion_rate']))
            else:
                raise Exception(f"API error: {data.get('error-type', 'Unknown error')}")
        
        except Exception as e:
            current_app.logger.error(f"Error fetching exchange rate: {str(e)}")
            # Fallback to approximate rates if API fails
            return CurrencyService._get_fallback_rate(from_currency, to_currency)
    
    @staticmethod
    def _get_fallback_rate(from_currency, to_currency):
        """Fallback exchange rates (approximate, updated monthly)"""
        # Base rates relative to USD (as of October 2025)
        usd_rates = {
            'USD': 1.0, 'EUR': 0.92, 'GBP': 0.79, 'JPY': 149.5, 'CNY': 7.24,
            'AUD': 1.53, 'CAD': 1.36, 'CHF': 0.87, 'INR': 83.2, 'BRL': 4.98,
            'MXN': 17.1, 'ZAR': 18.2, 'SGD': 1.34, 'HKD': 7.82, 'NZD': 1.67,
            'SEK': 10.5, 'NOK': 10.8, 'DKK': 6.86, 'KRW': 1320, 'RUB': 92.5
        }
        
        from_rate = Decimal(str(usd_rates.get(from_currency, 1.0)))
        to_rate = Decimal(str(usd_rates.get(to_currency, 1.0)))
        
        return to_rate / from_rate
    
    @staticmethod
    def convert(amount, from_currency_code, to_currency_code):
        """Convert amount from one currency to another"""
        if not amount:
            return Decimal('0')
        
        amount = Decimal(str(amount))
        rate = CurrencyService.get_exchange_rate(from_currency_code, to_currency_code)
        converted = amount * rate
        
        # Round to appropriate decimal places
        to_currency = Currency.query.filter_by(code=to_currency_code).first()
        decimal_places = to_currency.decimal_places if to_currency else 2
        
        return round(converted, decimal_places)
    
    @staticmethod
    def format_amount(amount, currency_code):
        """Format amount with currency symbol"""
        currency = Currency.query.filter_by(code=currency_code).first()
        if not currency:
            return f"{amount} {currency_code}"
        
        amount = round(float(amount), currency.decimal_places)
        
        # Format with thousand separators
        if currency.decimal_places == 0:
            formatted = f"{int(amount):,}"
        else:
            formatted = f"{amount:,.{currency.decimal_places}f}"
        
        return f"{currency.symbol}{formatted}"
    
    @staticmethod
    def get_user_currency(user_id):
        """Get user's preferred currency"""
        preference = UserCurrencyPreference.query.filter_by(user_id=user_id).first()
        if preference:
            return preference.currency.code
        return 'USD'  # Default currency
    
    @staticmethod
    def set_user_currency(user_id, currency_code):
        """Set user's preferred currency"""
        currency = Currency.query.filter_by(code=currency_code, is_active=True).first()
        if not currency:
            raise ValueError(f"Invalid currency code: {currency_code}")
        
        preference = UserCurrencyPreference.query.filter_by(user_id=user_id).first()
        if preference:
            preference.currency_id = currency.id
            preference.updated_at = datetime.utcnow()
        else:
            preference = UserCurrencyPreference(
                user_id=user_id,
                currency_id=currency.id
            )
            db.session.add(preference)
        
        db.session.commit()
        return preference
    
    @staticmethod
    def get_all_active_currencies():
        """Get all active currencies"""
        return Currency.query.filter_by(is_active=True).order_by(Currency.code).all()
    
    @staticmethod
    def update_all_exchange_rates():
        """Background task to update all exchange rates"""
        currencies = Currency.query.filter_by(is_active=True).all()
        base_currency = 'USD'
        
        for currency in currencies:
            if currency.code != base_currency:
                try:
                    CurrencyService.get_exchange_rate(base_currency, currency.code)
                    CurrencyService.get_exchange_rate(currency.code, base_currency)
                except Exception as e:
                    current_app.logger.error(f"Error updating rate for {currency.code}: {str(e)}")
        
        current_app.logger.info("Exchange rates updated successfully")
