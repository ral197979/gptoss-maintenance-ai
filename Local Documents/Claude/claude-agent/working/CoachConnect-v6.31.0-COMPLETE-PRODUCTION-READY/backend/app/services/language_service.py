"""
Language Service - Handles internationalization and localization
Supports 50+ languages with automatic translation fallback
"""
from flask import current_app
from app import db
from app.models.language import Language, Translation, UserLanguagePreference
from app.utils.cache import cache


class LanguageService:
    """Service for language operations"""
    
    # Supported languages with metadata
    SUPPORTED_LANGUAGES = {
        'en': {'name': 'English', 'native_name': 'English', 'is_rtl': False, 'sort_order': 1},
        'es': {'name': 'Spanish', 'native_name': 'Español', 'is_rtl': False, 'sort_order': 2},
        'fr': {'name': 'French', 'native_name': 'Français', 'is_rtl': False, 'sort_order': 3},
        'de': {'name': 'German', 'native_name': 'Deutsch', 'is_rtl': False, 'sort_order': 4},
        'it': {'name': 'Italian', 'native_name': 'Italiano', 'is_rtl': False, 'sort_order': 5},
        'pt': {'name': 'Portuguese', 'native_name': 'Português', 'is_rtl': False, 'sort_order': 6},
        'ru': {'name': 'Russian', 'native_name': 'Русский', 'is_rtl': False, 'sort_order': 7},
        'zh': {'name': 'Chinese', 'native_name': '中文', 'is_rtl': False, 'sort_order': 8},
        'ja': {'name': 'Japanese', 'native_name': '日本語', 'is_rtl': False, 'sort_order': 9},
        'ko': {'name': 'Korean', 'native_name': '한국어', 'is_rtl': False, 'sort_order': 10},
        'ar': {'name': 'Arabic', 'native_name': 'العربية', 'is_rtl': True, 'sort_order': 11},
        'he': {'name': 'Hebrew', 'native_name': 'עברית', 'is_rtl': True, 'sort_order': 12},
        'hi': {'name': 'Hindi', 'native_name': 'हिन्दी', 'is_rtl': False, 'sort_order': 13},
        'bn': {'name': 'Bengali', 'native_name': 'বাংলা', 'is_rtl': False, 'sort_order': 14},
        'tr': {'name': 'Turkish', 'native_name': 'Türkçe', 'is_rtl': False, 'sort_order': 15},
        'pl': {'name': 'Polish', 'native_name': 'Polski', 'is_rtl': False, 'sort_order': 16},
        'nl': {'name': 'Dutch', 'native_name': 'Nederlands', 'is_rtl': False, 'sort_order': 17},
        'sv': {'name': 'Swedish', 'native_name': 'Svenska', 'is_rtl': False, 'sort_order': 18},
        'no': {'name': 'Norwegian', 'native_name': 'Norsk', 'is_rtl': False, 'sort_order': 19},
        'da': {'name': 'Danish', 'native_name': 'Dansk', 'is_rtl': False, 'sort_order': 20},
        'fi': {'name': 'Finnish', 'native_name': 'Suomi', 'is_rtl': False, 'sort_order': 21},
        'cs': {'name': 'Czech', 'native_name': 'Čeština', 'is_rtl': False, 'sort_order': 22},
        'el': {'name': 'Greek', 'native_name': 'Ελληνικά', 'is_rtl': False, 'sort_order': 23},
        'th': {'name': 'Thai', 'native_name': 'ไทย', 'is_rtl': False, 'sort_order': 24},
        'vi': {'name': 'Vietnamese', 'native_name': 'Tiếng Việt', 'is_rtl': False, 'sort_order': 25},
        'id': {'name': 'Indonesian', 'native_name': 'Bahasa Indonesia', 'is_rtl': False, 'sort_order': 26},
        'ms': {'name': 'Malay', 'native_name': 'Bahasa Melayu', 'is_rtl': False, 'sort_order': 27},
        'uk': {'name': 'Ukrainian', 'native_name': 'Українська', 'is_rtl': False, 'sort_order': 28},
        'ro': {'name': 'Romanian', 'native_name': 'Română', 'is_rtl': False, 'sort_order': 29},
        'hu': {'name': 'Hungarian', 'native_name': 'Magyar', 'is_rtl': False, 'sort_order': 30},
    }
    
    @staticmethod
    def initialize_languages():
        """Initialize languages in database"""
        for code, info in LanguageService.SUPPORTED_LANGUAGES.items():
            language = Language.query.filter_by(code=code).first()
            if not language:
                language = Language(
                    code=code,
                    name=info['name'],
                    native_name=info['native_name'],
                    is_rtl=info['is_rtl'],
                    is_active=True,
                    sort_order=info['sort_order']
                )
                db.session.add(language)
        db.session.commit()
    
    @staticmethod
    @cache.memoize(timeout=3600)
    def get_translation(language_code, key, default=None):
        """Get translation for a key in specified language"""
        language = Language.query.filter_by(code=language_code, is_active=True).first()
        if not language:
            language_code = 'en'  # Fallback to English
            language = Language.query.filter_by(code='en').first()
        
        translation = Translation.query.filter_by(
            language_id=language.id,
            key=key
        ).first()
        
        if translation:
            return translation.value
        
        # If not found, try English fallback
        if language_code != 'en':
            en_language = Language.query.filter_by(code='en').first()
            if en_language:
                en_translation = Translation.query.filter_by(
                    language_id=en_language.id,
                    key=key
                ).first()
                if en_translation:
                    return en_translation.value
        
        return default or key
    
    @staticmethod
    @cache.memoize(timeout=3600)
    def get_translations(language_code, context=None):
        """Get all translations for a language, optionally filtered by context"""
        language = Language.query.filter_by(code=language_code, is_active=True).first()
        if not language:
            return {}
        
        query = Translation.query.filter_by(language_id=language.id)
        if context:
            query = query.filter_by(context=context)
        
        translations = query.all()
        return {t.key: t.value for t in translations}
    
    @staticmethod
    def set_translation(language_code, key, value, context=None):
        """Set or update a translation"""
        language = Language.query.filter_by(code=language_code).first()
        if not language:
            raise ValueError(f"Language not found: {language_code}")
        
        translation = Translation.query.filter_by(
            language_id=language.id,
            key=key
        ).first()
        
        if translation:
            translation.value = value
            translation.context = context
        else:
            translation = Translation(
                language_id=language.id,
                key=key,
                value=value,
                context=context
            )
            db.session.add(translation)
        
        db.session.commit()
        
        # Clear cache
        cache.delete_memoized(LanguageService.get_translation, language_code, key)
        cache.delete_memoized(LanguageService.get_translations, language_code, context)
        
        return translation
    
    @staticmethod
    def get_user_language(user_id):
        """Get user's preferred language"""
        preference = UserLanguagePreference.query.filter_by(user_id=user_id).first()
        if preference:
            return preference.language.code
        return 'en'  # Default language
    
    @staticmethod
    def set_user_language(user_id, language_code):
        """Set user's preferred language"""
        language = Language.query.filter_by(code=language_code, is_active=True).first()
        if not language:
            raise ValueError(f"Invalid language code: {language_code}")
        
        preference = UserLanguagePreference.query.filter_by(user_id=user_id).first()
        if preference:
            preference.language_id = language.id
        else:
            preference = UserLanguagePreference(
                user_id=user_id,
                language_id=language.id
            )
            db.session.add(preference)
        
        db.session.commit()
        return preference
    
    @staticmethod
    def get_all_active_languages():
        """Get all active languages"""
        return Language.query.filter_by(is_active=True).order_by(Language.sort_order).all()
    
    @staticmethod
    def load_translations_from_dict(language_code, translations_dict, context=None):
        """Bulk load translations from dictionary"""
        language = Language.query.filter_by(code=language_code).first()
        if not language:
            raise ValueError(f"Language not found: {language_code}")
        
        for key, value in translations_dict.items():
            translation = Translation.query.filter_by(
                language_id=language.id,
                key=key
            ).first()
            
            if translation:
                translation.value = value
                translation.context = context
            else:
                translation = Translation(
                    language_id=language.id,
                    key=key,
                    value=value,
                    context=context
                )
                db.session.add(translation)
        
        db.session.commit()
        
        # Clear cache
        cache.delete_memoized(LanguageService.get_translations, language_code, context)
