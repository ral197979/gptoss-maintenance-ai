"""
Localization & Regional Settings - v6.30.0
Currency, payments, cultural customization, and regional preferences
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class RegionalSettings(db.Model):
    """Regional/country-specific settings"""
    __tablename__ = 'regional_settings'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Region Info
    country_code = db.Column(db.String(2), unique=True, nullable=False, index=True)
    # ISO 3166-1 alpha-2: US, GB, DE, FR, ES, CN, JP, IN, BR, etc.
    
    country_name = db.Column(db.String(100), nullable=False)
    region = db.Column(db.String(100))
    # "North America", "Europe", "Asia", "Latin America", etc.
    
    # Primary Language
    default_language_code = db.Column(db.String(10), nullable=False)
    supported_languages = db.Column(db.JSON, default=[])
    # ["en", "es", "fr"]
    
    # Currency
    currency_code = db.Column(db.String(3), nullable=False)
    # ISO 4217: USD, EUR, GBP, JPY, CNY, INR, BRL, etc.
    
    currency_symbol = db.Column(db.String(10))
    # $, €, £, ¥, ₹, R$, etc.
    
    currency_format = db.Column(db.String(50))
    # "$1,234.56", "1.234,56 €", "¥1,234", "₹1,23,456"
    
    # Date/Time Formats
    date_format = db.Column(db.String(50), default='MM/DD/YYYY')
    # MM/DD/YYYY, DD/MM/YYYY, YYYY/MM/DD
    
    time_format = db.Column(db.String(50), default='12h')
    # 12h, 24h
    
    first_day_of_week = db.Column(db.Integer, default=0)
    # 0=Sunday, 1=Monday
    
    # Number Formats
    decimal_separator = db.Column(db.String(1), default='.')
    thousands_separator = db.Column(db.String(1), default=',')
    
    # Phone Format
    phone_format = db.Column(db.String(50))
    # "+1 (XXX) XXX-XXXX", "+44 XXXX XXXXXX", etc.
    
    country_calling_code = db.Column(db.String(10))
    # "+1", "+44", "+49", etc.
    
    # Name Format
    name_order = db.Column(db.String(50), default='first_last')
    # first_last, last_first
    
    honorifics = db.Column(db.JSON, default=[])
    # ["Mr.", "Mrs.", "Ms.", "Dr."] or ["先生", "女士"] for Chinese
    
    # Payment Methods
    supported_payment_methods = db.Column(db.JSON, default=[])
    # ["credit_card", "debit_card", "bank_transfer", "alipay", "wechat_pay"]
    
    popular_payment_methods = db.Column(db.JSON, default=[])
    # Ordered by popularity in this region
    
    # Tax Information
    has_vat = db.Column(db.Boolean, default=False)
    vat_rate = db.Column(db.Float)
    tax_id_required = db.Column(db.Boolean, default=False)
    tax_id_label = db.Column(db.String(100))
    # "VAT Number", "Tax ID", "GST Number", etc.
    
    # Holidays
    major_holidays = db.Column(db.JSON, default=[])
    # [
    #   {"name": "Christmas", "date": "12-25", "skip_notifications": true},
    #   {"name": "Chinese New Year", "date": "variable", "duration_days": 7}
    # ]
    
    # Time Zone
    default_timezone = db.Column(db.String(100))
    # "America/New_York", "Europe/London", "Asia/Tokyo", etc.
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    market_priority = db.Column(db.String(50), default='standard')
    # priority, standard, emerging
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'country': {
                'code': self.country_code,
                'name': self.country_name,
                'region': self.region
            },
            'language': {
                'default': self.default_language_code,
                'supported': self.supported_languages
            },
            'currency': {
                'code': self.currency_code,
                'symbol': self.currency_symbol,
                'format': self.currency_format
            },
            'formats': {
                'date': self.date_format,
                'time': self.time_format,
                'first_day_of_week': self.first_day_of_week,
                'decimal': self.decimal_separator,
                'thousands': self.thousands_separator
            },
            'phone': {
                'format': self.phone_format,
                'calling_code': self.country_calling_code
            },
            'name': {
                'order': self.name_order,
                'honorifics': self.honorifics
            },
            'payments': {
                'supported': self.supported_payment_methods,
                'popular': self.popular_payment_methods
            },
            'tax': {
                'has_vat': self.has_vat,
                'vat_rate': self.vat_rate,
                'tax_id_required': self.tax_id_required,
                'tax_id_label': self.tax_id_label
            },
            'holidays': self.major_holidays,
            'timezone': self.default_timezone,
            'is_active': self.is_active,
            'priority': self.market_priority
        }


class UserRegionalPreference(db.Model):
    """User regional/localization preferences"""
    __tablename__ = 'user_regional_preferences'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, unique=True)
    
    # Location
    country_code = db.Column(db.String(2))
    region = db.Column(db.String(100))
    city = db.Column(db.String(100))
    timezone = db.Column(db.String(100))
    
    # Currency Preference
    preferred_currency = db.Column(db.String(3))
    # User's preferred display currency
    
    billing_currency = db.Column(db.String(3))
    # Actual currency they pay in (may differ from display)
    
    # Format Preferences
    date_format = db.Column(db.String(50))
    time_format = db.Column(db.String(50))
    number_format = db.Column(db.String(50))
    
    # Cultural Preferences
    name_format = db.Column(db.String(50))
    show_holidays = db.Column(db.Boolean, default=True)
    respect_business_hours = db.Column(db.Boolean, default=True)
    
    # Detected vs Override
    auto_detect_location = db.Column(db.Boolean, default=True)
    detected_country = db.Column(db.String(2))
    override_country = db.Column(db.String(2))
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='regional_preference')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'location': {
                'country': self.country_code,
                'region': self.region,
                'city': self.city,
                'timezone': self.timezone
            },
            'currency': {
                'preferred': self.preferred_currency,
                'billing': self.billing_currency
            },
            'formats': {
                'date': self.date_format,
                'time': self.time_format,
                'number': self.number_format
            },
            'cultural': {
                'name_format': self.name_format,
                'show_holidays': self.show_holidays,
                'respect_business_hours': self.respect_business_hours
            },
            'detection': {
                'auto_detect': self.auto_detect_location,
                'detected': self.detected_country,
                'override': self.override_country
            }
        }


class CurrencyExchangeRate(db.Model):
    """Real-time currency exchange rates"""
    __tablename__ = 'currency_exchange_rates'
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Currency Pair
    from_currency = db.Column(db.String(3), nullable=False, index=True)
    to_currency = db.Column(db.String(3), nullable=False, index=True)
    
    # Rate
    exchange_rate = db.Column(db.Float, nullable=False)
    # How many units of to_currency equals 1 unit of from_currency
    
    # Source
    source = db.Column(db.String(50), default='openexchangerates')
    # openexchangerates, xe, ecb, etc.
    
    # Validity
    effective_at = db.Column(db.DateTime, nullable=False)
    expires_at = db.Column(db.DateTime)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Index for fast lookup
    __table_args__ = (
        db.Index('idx_currency_pair', 'from_currency', 'to_currency', 'is_active'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'from': self.from_currency,
            'to': self.to_currency,
            'rate': self.exchange_rate,
            'source': self.source,
            'effective_at': self.effective_at.isoformat() if self.effective_at else None,
            'expires_at': self.expires_at.isoformat() if self.expires_at else None
        }


class LocalizedContent(db.Model):
    """Region-specific content and resources"""
    __tablename__ = 'localized_content'
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Content Info
    content_key = db.Column(db.String(500), nullable=False)
    # "landing_page.hero_title", "email.template.welcome", etc.
    
    content_type = db.Column(db.String(100), nullable=False)
    # landing_page, email_template, help_article, legal_doc
    
    # Localization
    language_code = db.Column(db.String(10), nullable=False)
    country_code = db.Column(db.String(2))
    # Optional: for country-specific variations (en-US vs en-GB)
    
    # Content
    title = db.Column(db.String(500))
    content = db.Column(db.Text)
    extra_data = db.Column('metadata', db.JSON, default={})
    # Additional fields like images, links, etc.
    
    # SEO
    meta_title = db.Column(db.String(255))
    meta_description = db.Column(db.Text)
    meta_keywords = db.Column(db.String(500))
    canonical_url = db.Column(db.String(500))
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_published = db.Column(db.Boolean, default=False)
    published_at = db.Column(db.DateTime)
    
    # Version
    version = db.Column(db.Integer, default=1)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('content_key', 'language_code', 'country_code', 
                          name='uq_content_locale'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'key': self.content_key,
            'type': self.content_type,
            'locale': {
                'language': self.language_code,
                'country': self.country_code
            },
            'content': {
                'title': self.title,
                'body': self.content,
                'metadata': self.extra_data
            },
            'seo': {
                'title': self.meta_title,
                'description': self.meta_description,
                'keywords': self.meta_keywords,
                'canonical': self.canonical_url
            },
            'status': {
                'active': self.is_active,
                'published': self.is_published,
                'published_at': self.published_at.isoformat() if self.published_at else None
            },
            'version': self.version
        }


class PaymentMethodLocalization(db.Model):
    """Region-specific payment method configurations"""
    __tablename__ = 'payment_method_localizations'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Payment Method
    method_id = db.Column(db.String(100), nullable=False)
    # alipay, wechat_pay, ideal, sepa, upi, boleto, oxxo, etc.
    
    method_name = db.Column(db.String(255), nullable=False)
    provider = db.Column(db.String(100))
    # stripe, paypal, adyen, razorpay, etc.
    
    # Regional Availability
    country_codes = db.Column(db.JSON, default=[])
    # ["CN", "HK", "TW"] for Alipay
    
    currencies = db.Column(db.JSON, default=[])
    # ["CNY", "HKD", "USD"] for Alipay
    
    # Display Info
    display_name = db.Column(db.JSON, default={})
    # {"en": "Alipay", "zh": "支付宝"}
    
    description = db.Column(db.JSON, default={})
    # {"en": "Pay with Alipay", "zh": "使用支付宝支付"}
    
    icon_url = db.Column(db.String(500))
    
    # Popularity
    popularity_score = db.Column(db.Integer, default=0)
    # Higher = more popular in region
    
    # Capabilities
    supports_recurring = db.Column(db.Boolean, default=False)
    supports_refunds = db.Column(db.Boolean, default=True)
    processing_time = db.Column(db.String(100))
    # "instant", "1-3 days", "3-5 days"
    
    # Fees
    has_fees = db.Column(db.Boolean, default=True)
    fee_structure = db.Column(db.JSON, default={})
    # {"percentage": 2.9, "fixed": 0.30, "currency": "USD"}
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_recommended = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'method_id': self.method_id,
            'name': self.method_name,
            'provider': self.provider,
            'availability': {
                'countries': self.country_codes,
                'currencies': self.currencies
            },
            'display': {
                'name': self.display_name,
                'description': self.description,
                'icon': self.icon_url
            },
            'popularity': self.popularity_score,
            'capabilities': {
                'recurring': self.supports_recurring,
                'refunds': self.supports_refunds,
                'processing_time': self.processing_time
            },
            'fees': {
                'has_fees': self.has_fees,
                'structure': self.fee_structure
            },
            'is_active': self.is_active,
            'is_recommended': self.is_recommended
        }


class LocalizationAnalytics(db.Model):
    """Regional usage and revenue analytics"""
    __tablename__ = 'localization_analytics'
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Date & Region
    analytics_date = db.Column(db.Date, nullable=False, index=True)
    country_code = db.Column(db.String(2), nullable=False, index=True)
    
    # Users
    total_users = db.Column(db.Integer, default=0)
    new_users = db.Column(db.Integer, default=0)
    active_users = db.Column(db.Integer, default=0)
    
    # Coaches
    total_coaches = db.Column(db.Integer, default=0)
    active_coaches = db.Column(db.Integer, default=0)
    
    # Revenue (in local currency)
    revenue_generated = db.Column(db.Float, default=0)
    local_currency = db.Column(db.String(3))
    
    # Revenue (in USD for comparison)
    revenue_usd = db.Column(db.Float, default=0)
    
    # Sessions
    sessions_booked = db.Column(db.Integer, default=0)
    average_session_price_local = db.Column(db.Float)
    average_session_price_usd = db.Column(db.Float)
    
    # Payment Methods
    payment_method_usage = db.Column(db.JSON, default={})
    # {"credit_card": 60, "alipay": 30, "wechat_pay": 10}
    
    # Localization Quality
    translation_usage = db.Column(db.Integer, default=0)
    translation_edits = db.Column(db.Integer, default=0)
    average_translation_satisfaction = db.Column(db.Float)
    
    # Engagement
    average_session_duration = db.Column(db.Integer)
    bounce_rate = db.Column(db.Float)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('analytics_date', 'country_code', name='uq_date_country'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'date': self.analytics_date.isoformat() if self.analytics_date else None,
            'country': self.country_code,
            'users': {
                'total': self.total_users,
                'new': self.new_users,
                'active': self.active_users
            },
            'coaches': {
                'total': self.total_coaches,
                'active': self.active_coaches
            },
            'revenue': {
                'local': {
                    'amount': self.revenue_generated,
                    'currency': self.local_currency
                },
                'usd': self.revenue_usd
            },
            'sessions': {
                'booked': self.sessions_booked,
                'avg_price_local': self.average_session_price_local,
                'avg_price_usd': self.average_session_price_usd
            },
            'payment_methods': self.payment_method_usage,
            'localization': {
                'translations': self.translation_usage,
                'edits': self.translation_edits,
                'satisfaction': self.average_translation_satisfaction
            },
            'engagement': {
                'session_duration': self.average_session_duration,
                'bounce_rate': self.bounce_rate
            }
        }
