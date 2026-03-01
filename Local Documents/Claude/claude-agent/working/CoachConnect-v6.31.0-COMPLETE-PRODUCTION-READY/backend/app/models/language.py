"""
Language Model - Multi-language support for CoachConnect
Supports 50+ languages with RTL support
"""
from datetime import datetime
from app import db


class Language(db.Model):
    """Language model for i18n support"""
    __tablename__ = 'languages'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    code = db.Column(db.String(10), unique=True, nullable=False, index=True)  # en, es, fr, zh, etc.
    name = db.Column(db.String(100), nullable=False)  # English, Spanish, French
    native_name = db.Column(db.String(100), nullable=False)  # English, Español, Français
    is_rtl = db.Column(db.Boolean, default=False)  # Right-to-left languages (Arabic, Hebrew)
    is_active = db.Column(db.Boolean, default=True, index=True)
    sort_order = db.Column(db.Integer, default=0)  # For UI ordering
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    translations = db.relationship('Translation', backref='language', lazy='dynamic')
    
    def to_dict(self):
        return {
            'id': self.id,
            'code': self.code,
            'name': self.name,
            'native_name': self.native_name,
            'is_rtl': self.is_rtl,
            'is_active': self.is_active
        }


class Translation(db.Model):
    """Translation model for storing UI translations"""
    __tablename__ = 'translations'
    
    id = db.Column(db.Integer, primary_key=True)
    language_id = db.Column(db.Integer, db.ForeignKey('languages.id'), nullable=False, index=True)
    key = db.Column(db.String(255), nullable=False, index=True)  # Translation key
    value = db.Column(db.Text, nullable=False)  # Translated text
    context = db.Column(db.String(100))  # Optional context (page, component, etc.)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    __table_args__ = (
        db.UniqueConstraint('language_id', 'key', name='unique_language_key'),
        db.Index('idx_language_key', 'language_id', 'key'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'key': self.key,
            'value': self.value,
            'context': self.context,
            'language': self.language.code
        }


class UserLanguagePreference(db.Model):
    """User language preference"""
    __tablename__ = 'user_language_preferences'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, unique=True, index=True)
    language_id = db.Column(db.Integer, db.ForeignKey('languages.id'), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref=db.backref('language_preference', uselist=False))
    language = db.relationship('Language', backref='user_preferences')
    
    def to_dict(self):
        return {
            'user_id': self.user_id,
            'language': self.language.to_dict(),
            'updated_at': self.updated_at.isoformat()
        }
