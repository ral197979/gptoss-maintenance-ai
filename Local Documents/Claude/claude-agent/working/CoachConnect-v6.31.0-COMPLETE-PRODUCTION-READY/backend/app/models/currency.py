"""
Currency Model - Multi-currency support for CoachConnect
Supports 150+ currencies with real-time exchange rates
"""
from datetime import datetime
from app import db


class Currency(db.Model):
    """Currency model for multi-currency support"""
    __tablename__ = 'currencies'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    code = db.Column(db.String(3), unique=True, nullable=False, index=True)  # USD, EUR, GBP, etc.
    name = db.Column(db.String(100), nullable=False)
    symbol = db.Column(db.String(10), nullable=False)
    decimal_places = db.Column(db.Integer, default=2)
    is_active = db.Column(db.Boolean, default=True, index=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    exchange_rates_from = db.relationship('ExchangeRate', foreign_keys='ExchangeRate.from_currency_id', 
                                         backref='from_currency', lazy='dynamic')
    exchange_rates_to = db.relationship('ExchangeRate', foreign_keys='ExchangeRate.to_currency_id', 
                                       backref='to_currency', lazy='dynamic')
    
    def to_dict(self):
        return {
            'id': self.id,
            'code': self.code,
            'name': self.name,
            'symbol': self.symbol,
            'decimal_places': self.decimal_places,
            'is_active': self.is_active
        }


class ExchangeRate(db.Model):
    """Exchange rate model for currency conversion"""
    __tablename__ = 'exchange_rates'
    
    id = db.Column(db.Integer, primary_key=True)
    from_currency_id = db.Column(db.Integer, db.ForeignKey('currencies.id'), nullable=False, index=True)
    to_currency_id = db.Column(db.Integer, db.ForeignKey('currencies.id'), nullable=False, index=True)
    rate = db.Column(db.Numeric(20, 10), nullable=False)  # High precision for accurate conversion
    source = db.Column(db.String(50), default='manual')  # API source: fixer.io, openexchangerates, etc.
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, index=True)
    
    __table_args__ = (
        db.UniqueConstraint('from_currency_id', 'to_currency_id', name='unique_currency_pair'),
        db.Index('idx_currency_pair', 'from_currency_id', 'to_currency_id'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'from_currency': self.from_currency.code,
            'to_currency': self.to_currency.code,
            'rate': float(self.rate),
            'source': self.source,
            'updated_at': self.updated_at.isoformat()
        }


class UserCurrencyPreference(db.Model):
    """User currency preference"""
    __tablename__ = 'user_currency_preferences'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, unique=True, index=True)
    currency_id = db.Column(db.Integer, db.ForeignKey('currencies.id'), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref=db.backref('currency_preference', uselist=False))
    currency = db.relationship('Currency', backref='user_preferences')
    
    def to_dict(self):
        return {
            'user_id': self.user_id,
            'currency': self.currency.to_dict(),
            'updated_at': self.updated_at.isoformat()
        }
