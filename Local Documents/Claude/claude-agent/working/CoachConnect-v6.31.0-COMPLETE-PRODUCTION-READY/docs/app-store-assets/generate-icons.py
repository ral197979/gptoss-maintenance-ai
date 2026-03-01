#!/usr/bin/env python3
"""
App Icon Generator
Generates all required app icons for iOS and Android from a master icon
"""

from PIL import Image, ImageDraw, ImageFont
import os

# Icon sizes for iOS
IOS_ICON_SIZES = {
    'Icon-20.png': 20,
    'Icon-20@2x.png': 40,
    'Icon-20@3x.png': 60,
    'Icon-29.png': 29,
    'Icon-29@2x.png': 58,
    'Icon-29@3x.png': 87,
    'Icon-40.png': 40,
    'Icon-40@2x.png': 80,
    'Icon-40@3x.png': 120,
    'Icon-60@2x.png': 120,
    'Icon-60@3x.png': 180,
    'Icon-76.png': 76,
    'Icon-76@2x.png': 152,
    'Icon-83.5@2x.png': 167,
    'Icon-1024.png': 1024
}

# Icon sizes for Android
ANDROID_ICON_SIZES = {
    'mipmap-mdpi/ic_launcher.png': 48,
    'mipmap-hdpi/ic_launcher.png': 72,
    'mipmap-xhdpi/ic_launcher.png': 96,
    'mipmap-xxhdpi/ic_launcher.png': 144,
    'mipmap-xxxhdpi/ic_launcher.png': 192,
    'playstore-icon.png': 512
}


def create_master_icon(size=1024):
    """
    Create a master app icon.
    Replace this with your actual icon design.
    """
    # Create a new image with gradient background
    img = Image.new('RGB', (size, size))
    draw = ImageDraw.Draw(img)
    
    # Create gradient background (purple to blue)
    for y in range(size):
        r = int(102 + (118 - 102) * y / size)  # 102-118
        g = int(126 + (78 - 126) * y / size)   # 126-78
        b = int(234 + (162 - 234) * y / size)  # 234-162
        draw.line([(0, y), (size, y)], fill=(r, g, b))
    
    # Draw circle in center
    margin = size // 4
    draw.ellipse([margin, margin, size-margin, size-margin], fill='white', outline='white')
    
    # Draw 'CC' text in center
    try:
        font_size = size // 3
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', font_size)
    except:
        font = ImageFont.load_default()
    
    text = 'CC'
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    text_x = (size - text_width) // 2
    text_y = (size - text_height) // 2 - 20
    
    draw.text((text_x, text_y), text, fill=(102, 126, 234), font=font)
    
    return img


def generate_ios_icons(master_icon, output_dir):
    """Generate all iOS icon sizes"""
    os.makedirs(output_dir, exist_ok=True)
    
    for filename, size in IOS_ICON_SIZES.items():
        icon = master_icon.resize((size, size), Image.Resampling.LANCZOS)
        icon.save(os.path.join(output_dir, filename))
        print(f'✅ Generated {filename} ({size}x{size})')


def generate_android_icons(master_icon, output_dir):
    """Generate all Android icon sizes"""
    os.makedirs(output_dir, exist_ok=True)
    
    for path, size in ANDROID_ICON_SIZES.items():
        full_path = os.path.join(output_dir, path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        
        icon = master_icon.resize((size, size), Image.Resampling.LANCZOS)
        icon.save(full_path)
        print(f'✅ Generated {path} ({size}x{size})')


def main():
    """Generate all app icons"""
    print("🎨 Generating CoachConnect App Icons...")
    print("=" * 60)
    
    # Create master icon
    print("\n📐 Creating master icon (1024x1024)...")
    master_icon = create_master_icon(1024)
    master_icon.save('master-icon-1024.png')
    print("✅ Master icon created")
    
    # Generate iOS icons
    print("\n📱 Generating iOS icons...")
    generate_ios_icons(master_icon, 'ios-icons')
    print(f"✅ Generated {len(IOS_ICON_SIZES)} iOS icons")
    
    # Generate Android icons
    print("\n🤖 Generating Android icons...")
    generate_android_icons(master_icon, 'android-icons')
    print(f"✅ Generated {len(ANDROID_ICON_SIZES)} Android icons")
    
    print("\n" + "=" * 60)
    print("✅ All icons generated successfully!")
    print(f"\nTotal icons created: {len(IOS_ICON_SIZES) + len(ANDROID_ICON_SIZES) + 1}")
    print("\nIcon locations:")
    print("  - iOS: ./ios-icons/")
    print("  - Android: ./android-icons/")
    print("  - Master: ./master-icon-1024.png")


if __name__ == '__main__':
    main()
