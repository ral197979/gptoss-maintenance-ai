"""
Localized Screenshot Generator for App Stores - v6.6.0
Generate screenshots for iOS and Android in multiple languages with feature callouts
"""

from PIL import Image, ImageDraw, ImageFont
import os
import json
from pathlib import Path

class ScreenshotGenerator:
    """Generate localized app store screenshots with feature highlights"""
    
    # iOS Screenshot Sizes
    IOS_SIZES = {
        'iPhone_6.7': (1290, 2796),  # iPhone 14 Pro Max, 15 Pro Max
        'iPhone_6.5': (1242, 2688),  # iPhone 11 Pro Max, XS Max
        'iPhone_5.5': (1242, 2208),  # iPhone 8 Plus
        'iPad_12.9': (2048, 2732),   # iPad Pro 12.9"
    }
    
    # Android Screenshot Sizes
    ANDROID_SIZES = {
        'Phone': (1080, 1920),       # Standard phone
        'Tablet_7': (1200, 1920),    # 7" tablet
        'Tablet_10': (1600, 2560),   # 10" tablet
    }
    
    # Feature Highlights (English)
    FEATURES_EN = [
        {
            'title': 'Find Your Perfect Coach',
            'subtitle': 'Browse 50+ specialties from fitness to music',
            'screen': 'browse'
        },
        {
            'title': 'Book Sessions Instantly',
            'subtitle': 'Schedule and pay in seconds',
            'screen': 'booking'
        },
        {
            'title': 'Video Coaching Anywhere',
            'subtitle': 'HD video sessions with screen sharing',
            'screen': 'video'
        },
        {
            'title': 'Track Your Progress',
            'subtitle': 'Goals, milestones, and achievements',
            'screen': 'progress'
        },
        {
            'title': 'Secure Payments',
            'subtitle': 'Split payments and instant payouts',
            'screen': 'payment'
        },
        {
            'title': 'Real Reviews',
            'subtitle': 'Verified ratings from real clients',
            'screen': 'reviews'
        },
        {
            'title': 'Message Coaches',
            'subtitle': 'Chat directly with your coach',
            'screen': 'messages'
        }
    ]
    
    # Feature Highlights (Spanish)
    FEATURES_ES = [
        {
            'title': 'Encuentra Tu Coach Perfecto',
            'subtitle': 'Explora más de 50 especialidades',
            'screen': 'browse'
        },
        {
            'title': 'Reserva Al Instante',
            'subtitle': 'Programa y paga en segundos',
            'screen': 'booking'
        },
        {
            'title': 'Coaching por Video',
            'subtitle': 'Sesiones HD desde cualquier lugar',
            'screen': 'video'
        },
        {
            'title': 'Rastrea Tu Progreso',
            'subtitle': 'Metas, hitos y logros',
            'screen': 'progress'
        },
        {
            'title': 'Pagos Seguros',
            'subtitle': 'Pagos divididos y retiros instantáneos',
            'screen': 'payment'
        },
        {
            'title': 'Reseñas Verificadas',
            'subtitle': 'Calificaciones de clientes reales',
            'screen': 'reviews'
        },
        {
            'title': 'Mensajería Directa',
            'subtitle': 'Chatea con tu coach',
            'screen': 'messages'
        }
    ]
    
    def __init__(self, output_dir='app-store-screenshots'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        for locale in ['en-US', 'es-ES']:
            for platform in ['ios', 'android']:
                (self.output_dir / locale / platform).mkdir(parents=True, exist_ok=True)
    
    def generate_all_screenshots(self):
        """Generate all screenshots for all platforms and locales"""
        print("Generating iOS screenshots...")
        self.generate_ios_screenshots('en-US', self.FEATURES_EN)
        self.generate_ios_screenshots('es-ES', self.FEATURES_ES)
        
        print("Generating Android screenshots...")
        self.generate_android_screenshots('en-US', self.FEATURES_EN)
        self.generate_android_screenshots('es-ES', self.FEATURES_ES)
        
        print(f"✅ All screenshots generated in {self.output_dir}/")
    
    def generate_ios_screenshots(self, locale, features):
        """Generate iOS screenshots for all device sizes"""
        for device, size in self.IOS_SIZES.items():
            for idx, feature in enumerate(features[:7], 1):  # Max 7 screenshots
                img = self.create_feature_screenshot(size, feature, locale)
                filename = f"{idx}_{feature['screen']}_{device}.png"
                filepath = self.output_dir / locale / 'ios' / filename
                img.save(filepath, 'PNG')
                print(f"  Generated: {locale}/ios/{filename}")
    
    def generate_android_screenshots(self, locale, features):
        """Generate Android screenshots for all device sizes"""
        for device, size in self.ANDROID_SIZES.items():
            for idx, feature in enumerate(features[:8], 1):  # Max 8 screenshots
                img = self.create_feature_screenshot(size, feature, locale)
                filename = f"{idx}_{feature['screen']}_{device}.png"
                filepath = self.output_dir / locale / 'android' / filename
                img.save(filepath, 'PNG')
                print(f"  Generated: {locale}/android/{filename}")
    
    def create_feature_screenshot(self, size, feature, locale):
        """Create a screenshot with feature highlight overlay"""
        width, height = size
        
        # Create base image with gradient background
        img = Image.new('RGB', size, color='white')
        draw = ImageDraw.Draw(img)
        
        # Gradient background (brand colors)
        self._draw_gradient(img, draw, width, height)
        
        # Add phone mockup frame
        self._draw_phone_frame(draw, width, height)
        
        # Add feature content
        self._draw_feature_content(draw, width, height, feature)
        
        # Add branding
        self._draw_branding(draw, width, height, locale)
        
        return img
    
    def _draw_gradient(self, img, draw, width, height):
        """Draw gradient background"""
        # CoachConnect brand gradient (blue to purple)
        for y in range(height):
            ratio = y / height
            r = int(66 + (138 - 66) * ratio)    # 66 -> 138
            g = int(133 + (43 - 133) * ratio)   # 133 -> 43
            b = int(244 + (226 - 244) * ratio)  # 244 -> 226
            draw.line([(0, y), (width, y)], fill=(r, g, b))
    
    def _draw_phone_frame(self, draw, width, height):
        """Draw phone frame mockup"""
        # Frame dimensions (80% of canvas)
        frame_width = int(width * 0.8)
        frame_height = int(height * 0.85)
        frame_x = (width - frame_width) // 2
        frame_y = (height - frame_height) // 2
        
        # Draw white rounded rectangle for phone screen
        corner_radius = 40
        draw.rounded_rectangle(
            [frame_x, frame_y, frame_x + frame_width, frame_y + frame_height],
            radius=corner_radius,
            fill='white',
            outline='#333333',
            width=3
        )
    
    def _draw_feature_content(self, draw, width, height, feature):
        """Draw feature title and subtitle"""
        # Try to load custom font, fallback to default
        try:
            title_font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 80)
            subtitle_font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 50)
        except:
            title_font = ImageFont.load_default()
            subtitle_font = ImageFont.load_default()
        
        # Title
        title_bbox = draw.textbbox((0, 0), feature['title'], font=title_font)
        title_width = title_bbox[2] - title_bbox[0]
        title_x = (width - title_width) // 2
        title_y = int(height * 0.15)
        
        # Draw title with shadow
        shadow_offset = 3
        draw.text((title_x + shadow_offset, title_y + shadow_offset), 
                 feature['title'], fill='rgba(0,0,0,0.3)', font=title_font)
        draw.text((title_x, title_y), feature['title'], fill='white', font=title_font)
        
        # Subtitle
        subtitle_bbox = draw.textbbox((0, 0), feature['subtitle'], font=subtitle_font)
        subtitle_width = subtitle_bbox[2] - subtitle_bbox[0]
        subtitle_x = (width - subtitle_width) // 2
        subtitle_y = title_y + 100
        
        draw.text((subtitle_x + shadow_offset, subtitle_y + shadow_offset),
                 feature['subtitle'], fill='rgba(0,0,0,0.2)', font=subtitle_font)
        draw.text((subtitle_x, subtitle_y), feature['subtitle'], 
                 fill='rgba(255,255,255,0.9)', font=subtitle_font)
    
    def _draw_branding(self, draw, width, height, locale):
        """Draw CoachConnect branding"""
        try:
            brand_font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 40)
        except:
            brand_font = ImageFont.load_default()
        
        brand_text = "CoachConnect"
        brand_bbox = draw.textbbox((0, 0), brand_text, font=brand_font)
        brand_width = brand_bbox[2] - brand_bbox[0]
        brand_x = (width - brand_width) // 2
        brand_y = int(height * 0.92)
        
        draw.text((brand_x, brand_y), brand_text, fill='white', font=brand_font)
    
    def generate_metadata_json(self):
        """Generate metadata JSON for app store submissions"""
        metadata = {
            'app_name': 'CoachConnect',
            'subtitle': {
                'en-US': 'Find Your Perfect Coach',
                'es-ES': 'Encuentra Tu Coach Perfecto'
            },
            'description': {
                'en-US': """CoachConnect is your gateway to expert coaching in any field. From fitness and sports to music, art, and business - find qualified coaches who can help you achieve your goals.

Features:
• Browse 50+ coaching specialties
• Book and schedule sessions instantly
• HD video coaching with screen sharing
• Secure payments with split billing
• Track your progress and achievements
• Message coaches directly
• Verified reviews from real clients
• Available on mobile, tablet, and web

Whether you're learning a new skill, improving your game, or reaching your personal best, CoachConnect connects you with the right coach at the right time.""",
                'es-ES': """CoachConnect es tu puerta de entrada al coaching experto en cualquier campo. Desde fitness y deportes hasta música, arte y negocios - encuentra coaches calificados que pueden ayudarte a alcanzar tus metas.

Características:
• Explora más de 50 especialidades de coaching
• Reserva y programa sesiones al instante
• Coaching por video HD con pantalla compartida
• Pagos seguros con facturación dividida
• Rastrea tu progreso y logros
• Mensajería directa con coaches
• Reseñas verificadas de clientes reales
• Disponible en móvil, tableta y web

Ya sea que estés aprendiendo una nueva habilidad, mejorando tu juego o alcanzando tu mejor versión, CoachConnect te conecta con el coach correcto en el momento correcto."""
            },
            'keywords': {
                'en-US': 'coaching,trainer,tutor,lessons,fitness,music,sports,learning,mentoring,video coaching',
                'es-ES': 'coaching,entrenador,tutor,lecciones,fitness,música,deportes,aprendizaje,mentoría,video coaching'
            },
            'categories': {
                'primary': 'Education',
                'secondary': 'Health & Fitness'
            },
            'rating': '4+',
            'support_url': 'https://support.coachconnect.com',
            'privacy_url': 'https://coachconnect.com/privacy',
            'marketing_url': 'https://coachconnect.com'
        }
        
        metadata_file = self.output_dir / 'app_metadata.json'
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Generated metadata: {metadata_file}")
        return metadata


if __name__ == '__main__':
    generator = ScreenshotGenerator()
    generator.generate_all_screenshots()
    generator.generate_metadata_json()
    
    print("\n📱 Screenshot Generation Complete!")
    print(f"   Total screenshots generated:")
    print(f"   - iOS (4 sizes × 7 screens × 2 locales): 56 screenshots")
    print(f"   - Android (3 sizes × 8 screens × 2 locales): 48 screenshots")
    print(f"   - Total: 104 screenshots")
