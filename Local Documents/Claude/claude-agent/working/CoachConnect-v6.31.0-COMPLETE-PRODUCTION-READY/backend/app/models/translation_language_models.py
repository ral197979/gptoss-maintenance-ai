"""
Translation & Language Management - v6.30.0
Multi-language support, auto-translation, and language preferences
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class Language(db.Model):
    """Supported languages configuration"""
    __tablename__ = 'languages'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Language Info
    code = db.Column(db.String(10), unique=True, nullable=False, index=True)
    # ISO 639-1 codes: en, es, zh, hi, ar, pt, fr, de, ja, etc.
    
    name = db.Column(db.String(100), nullable=False)
    # English, Español, 中文, हिन्दी, العربية, Português, etc.
    
    native_name = db.Column(db.String(100), nullable=False)
    # English, Español, 中文 (Zhōngwén), हिन्दी (Hindī), etc.
    
    # Regional Variants
    region_code = db.Column(db.String(10))
    # en-US, en-GB, es-ES, es-MX, pt-BR, pt-PT, zh-CN, zh-TW
    
    # Language Properties
    direction = db.Column(db.String(10), default='ltr')
    # ltr (left-to-right), rtl (right-to-left for Arabic, Hebrew)
    
    # Translation Status
    translation_coverage = db.Column(db.Float, default=0)
    # Percentage of platform translated (0-100)
    
    ui_translated = db.Column(db.Boolean, default=False)
    emails_translated = db.Column(db.Boolean, default=False)
    templates_translated = db.Column(db.Boolean, default=False)
    help_docs_translated = db.Column(db.Boolean, default=False)
    
    # Quality
    professionally_reviewed = db.Column(db.Boolean, default=False)
    last_review_date = db.Column(db.Date)
    
    # Popularity
    total_users = db.Column(db.Integer, default=0)
    total_coaches = db.Column(db.Integer, default=0)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    is_beta = db.Column(db.Boolean, default=False)
    
    # SEO
    has_landing_page = db.Column(db.Boolean, default=False)
    landing_page_url = db.Column(db.String(500))
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'code': self.code,
            'name': self.name,
            'native_name': self.native_name,
            'region': self.region_code,
            'direction': self.direction,
            'coverage': {
                'percentage': self.translation_coverage,
                'ui': self.ui_translated,
                'emails': self.emails_translated,
                'templates': self.templates_translated,
                'help_docs': self.help_docs_translated
            },
            'quality': {
                'professionally_reviewed': self.professionally_reviewed,
                'last_review': self.last_review_date.isoformat() if self.last_review_date else None
            },
            'usage': {
                'users': self.total_users,
                'coaches': self.total_coaches
            },
            'is_active': self.is_active,
            'is_beta': self.is_beta,
            'seo': {
                'has_landing_page': self.has_landing_page,
                'url': self.landing_page_url
            }
        }


class UserLanguagePreference(db.Model):
    """User language preferences"""
    __tablename__ = 'user_language_preferences'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, unique=True)
    
    # Primary Language
    primary_language_code = db.Column(db.String(10), nullable=False, default='en')
    
    # Secondary Languages (for multilingual users)
    secondary_languages = db.Column(db.JSON, default=[])
    # ["es", "fr", "de"]
    
    # Auto-Translation Preferences
    auto_translate_messages = db.Column(db.Boolean, default=True)
    auto_translate_content = db.Column(db.Boolean, default=True)
    auto_translate_emails = db.Column(db.Boolean, default=True)
    
    # Translation Quality Preference
    translation_quality = db.Column(db.String(50), default='balanced')
    # fast, balanced, high_quality
    
    # Show Original Option
    show_original_text = db.Column(db.Boolean, default=True)
    # Show "View original" link for translated content
    
    # Detected Language
    browser_language = db.Column(db.String(10))
    detected_location_language = db.Column(db.String(10))
    
    # Override Settings
    force_language = db.Column(db.Boolean, default=False)
    # Ignore browser/location detection
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    user = db.relationship('User', backref='language_preference')
    
    def to_dict(self):
        return {
            'id': self.id,
            'user_id': self.user_id,
            'primary_language': self.primary_language_code,
            'secondary_languages': self.secondary_languages,
            'auto_translate': {
                'messages': self.auto_translate_messages,
                'content': self.auto_translate_content,
                'emails': self.auto_translate_emails
            },
            'translation_quality': self.translation_quality,
            'show_original': self.show_original_text,
            'detected': {
                'browser': self.browser_language,
                'location': self.detected_location_language
            },
            'force_language': self.force_language
        }


class Translation(db.Model):
    """Translation entries for platform content"""
    __tablename__ = 'translations'
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Translation Key
    key = db.Column(db.String(500), nullable=False, index=True)
    # "app.dashboard.welcome", "email.template.welcome_subject", etc.
    
    # Source Language
    source_language = db.Column(db.String(10), default='en')
    source_text = db.Column(db.Text, nullable=False)
    
    # Target Language
    target_language = db.Column(db.String(10), nullable=False, index=True)
    translated_text = db.Column(db.Text, nullable=False)
    
    # Context
    context = db.Column(db.String(255))
    # "button", "email_subject", "notification", "form_label"
    
    category = db.Column(db.String(100))
    # "ui", "email", "template", "help_doc", "marketing"
    
    # Translation Method
    translation_method = db.Column(db.String(50), default='ai')
    # ai, professional, community, manual
    
    # Quality
    is_verified = db.Column(db.Boolean, default=False)
    verified_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    verified_at = db.Column(db.DateTime)
    
    professionally_reviewed = db.Column(db.Boolean, default=False)
    reviewer_notes = db.Column(db.Text)
    
    # Usage
    usage_count = db.Column(db.Integer, default=0)
    last_used_at = db.Column(db.DateTime)
    
    # Version Control
    version = db.Column(db.Integer, default=1)
    previous_translation = db.Column(db.Text)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    requires_review = db.Column(db.Boolean, default=False)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    verified_by = db.relationship('User', backref='verified_translations')
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('key', 'target_language', name='uq_key_language'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'key': self.key,
            'source': {
                'language': self.source_language,
                'text': self.source_text
            },
            'target': {
                'language': self.target_language,
                'text': self.translated_text
            },
            'context': self.context,
            'category': self.category,
            'translation_method': self.translation_method,
            'quality': {
                'verified': self.is_verified,
                'verified_by': self.verified_by_id,
                'verified_at': self.verified_at.isoformat() if self.verified_at else None,
                'professionally_reviewed': self.professionally_reviewed,
                'notes': self.reviewer_notes
            },
            'usage': {
                'count': self.usage_count,
                'last_used': self.last_used_at.isoformat() if self.last_used_at else None
            },
            'version': self.version,
            'is_active': self.is_active,
            'requires_review': self.requires_review
        }


class ContentTranslation(db.Model):
    """User-generated content translations"""
    __tablename__ = 'content_translations'
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Content Reference
    content_type = db.Column(db.String(100), nullable=False)
    # message, post, comment, note, description, bio, title
    
    content_id = db.Column(db.Integer, nullable=False)
    # ID of the original content
    
    # Source
    source_language = db.Column(db.String(10), nullable=False)
    source_text = db.Column(db.Text, nullable=False)
    
    # Target
    target_language = db.Column(db.String(10), nullable=False)
    translated_text = db.Column(db.Text, nullable=False)
    
    # Translation Info
    translation_engine = db.Column(db.String(50), default='deepl')
    # deepl, google, azure, openai
    
    translation_quality_score = db.Column(db.Float)
    # 0-100 confidence score from translation engine
    
    # User Feedback
    is_edited = db.Column(db.Boolean, default=False)
    edited_text = db.Column(db.Text)
    edited_by_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    edited_at = db.Column(db.DateTime)
    
    # Quality Flags
    requires_human_review = db.Column(db.Boolean, default=False)
    review_reason = db.Column(db.String(255))
    # low_confidence, sensitive_content, complex_terminology
    
    # Usage
    view_count = db.Column(db.Integer, default=0)
    helpful_count = db.Column(db.Integer, default=0)
    not_helpful_count = db.Column(db.Integer, default=0)
    
    # Cache
    cache_until = db.Column(db.DateTime)
    # Cache translation for performance
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    edited_by = db.relationship('User', backref='content_translation_edits')
    
    # Index for fast lookup
    __table_args__ = (
        db.Index('idx_content_lookup', 'content_type', 'content_id', 'target_language'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'content': {
                'type': self.content_type,
                'id': self.content_id
            },
            'source': {
                'language': self.source_language,
                'text': self.source_text
            },
            'target': {
                'language': self.target_language,
                'text': self.edited_text if self.is_edited else self.translated_text
            },
            'translation': {
                'engine': self.translation_engine,
                'quality_score': self.translation_quality_score
            },
            'editing': {
                'is_edited': self.is_edited,
                'edited_by': self.edited_by_id,
                'edited_at': self.edited_at.isoformat() if self.edited_at else None
            },
            'quality': {
                'requires_review': self.requires_human_review,
                'reason': self.review_reason
            },
            'feedback': {
                'views': self.view_count,
                'helpful': self.helpful_count,
                'not_helpful': self.not_helpful_count
            }
        }


class TranslationMemory(db.Model):
    """Translation memory for improved quality"""
    __tablename__ = 'translation_memory'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Segment
    source_language = db.Column(db.String(10), nullable=False)
    target_language = db.Column(db.String(10), nullable=False)
    source_segment = db.Column(db.Text, nullable=False)
    target_segment = db.Column(db.Text, nullable=False)
    
    # Context
    domain = db.Column(db.String(100))
    # coaching, fitness, music, business, general
    
    terminology = db.Column(db.JSON, default=[])
    # [{"term": "session", "translation": "sesión"}, ...]
    
    # Quality
    confidence_score = db.Column(db.Float)
    human_verified = db.Column(db.Boolean, default=False)
    
    # Usage
    usage_count = db.Column(db.Integer, default=1)
    last_used_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Source
    created_by = db.Column(db.String(50))
    # ai, professional_translator, coach_edit, client_edit
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'source': {
                'language': self.source_language,
                'segment': self.source_segment
            },
            'target': {
                'language': self.target_language,
                'segment': self.target_segment
            },
            'context': {
                'domain': self.domain,
                'terminology': self.terminology
            },
            'quality': {
                'confidence': self.confidence_score,
                'human_verified': self.human_verified
            },
            'usage': {
                'count': self.usage_count,
                'last_used': self.last_used_at.isoformat() if self.last_used_at else None
            },
            'created_by': self.created_by
        }


class LanguageAnalytics(db.Model):
    """Language usage analytics"""
    __tablename__ = 'language_analytics'
    
    id = db.Column(db.Integer, primary_key=True)
    
    # Date
    analytics_date = db.Column(db.Date, nullable=False, index=True)
    language_code = db.Column(db.String(10), nullable=False, index=True)
    
    # Users
    total_users = db.Column(db.Integer, default=0)
    new_users = db.Column(db.Integer, default=0)
    active_users = db.Column(db.Integer, default=0)
    
    # Coaches
    total_coaches = db.Column(db.Integer, default=0)
    active_coaches = db.Column(db.Integer, default=0)
    
    # Content
    messages_sent = db.Column(db.Integer, default=0)
    posts_created = db.Column(db.Integer, default=0)
    sessions_booked = db.Column(db.Integer, default=0)
    
    # Translations
    translations_requested = db.Column(db.Integer, default=0)
    translations_edited = db.Column(db.Integer, default=0)
    translation_edit_rate = db.Column(db.Float)
    
    average_translation_quality = db.Column(db.Float)
    
    # Revenue
    revenue_generated = db.Column(db.Float, default=0)
    currency_code = db.Column(db.String(3))
    
    # Engagement
    average_session_duration = db.Column(db.Integer)
    pages_per_session = db.Column(db.Float)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Unique constraint
    __table_args__ = (
        db.UniqueConstraint('analytics_date', 'language_code', name='uq_date_language'),
        {'extend_existing': True},
    )
    
    def to_dict(self):
        return {
            'id': self.id,
            'date': self.analytics_date.isoformat() if self.analytics_date else None,
            'language': self.language_code,
            'users': {
                'total': self.total_users,
                'new': self.new_users,
                'active': self.active_users
            },
            'coaches': {
                'total': self.total_coaches,
                'active': self.active_coaches
            },
            'content': {
                'messages': self.messages_sent,
                'posts': self.posts_created,
                'sessions': self.sessions_booked
            },
            'translations': {
                'requested': self.translations_requested,
                'edited': self.translations_edited,
                'edit_rate': self.translation_edit_rate,
                'avg_quality': self.average_translation_quality
            },
            'revenue': {
                'amount': self.revenue_generated,
                'currency': self.currency_code
            },
            'engagement': {
                'session_duration': self.average_session_duration,
                'pages_per_session': self.pages_per_session
            }
        }
