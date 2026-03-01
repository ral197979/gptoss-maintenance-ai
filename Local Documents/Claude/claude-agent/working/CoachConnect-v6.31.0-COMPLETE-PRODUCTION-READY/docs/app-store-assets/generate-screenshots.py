#!/usr/bin/env python3
"""
App Screenshot Generator
Generates mock screenshots for app store submissions
"""

from PIL import Image, ImageDraw, ImageFont
import os

# Screenshot sizes
SCREENSHOTS = {
    'iphone-6.5': (1242, 2688),   # iPhone 13 Pro Max, 12 Pro Max, 11 Pro Max
    'iphone-5.5': (1242, 2208),   # iPhone 8 Plus, 7 Plus, 6s Plus
    'ipad-12.9': (2048, 2732),    # iPad Pro 12.9"
    'android-phone': (1080, 1920), # Standard Android phone
    'android-tablet': (1600, 2560) # Android tablet
}


def create_screenshot(size, title, subtitle, screen_num):
    """Create a mock screenshot"""
    img = Image.new('RGB', size, color='white')
    draw = ImageDraw.Draw(img)
    
    # Draw background gradient
    for y in range(size[1]):
        progress = y / size[1]
        r = int(240 + (200 - 240) * progress)
        g = int(240 + (210 - 240) * progress)
        b = int(255 + (240 - 255) * progress)
        draw.line([(0, y), (size[0], y)], fill=(r, g, b))
    
    # Draw status bar
    status_height = 80
    draw.rectangle([0, 0, size[0], status_height], fill=(102, 126, 234))
    
    # Draw title
    try:
        title_font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', size[0]//20)
        subtitle_font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', size[0]//30)
    except:
        title_font = ImageFont.load_default()
        subtitle_font = ImageFont.load_default()
    
    # Title in center
    title_bbox = draw.textbbox((0, 0), title, font=title_font)
    title_width = title_bbox[2] - title_bbox[0]
    title_x = (size[0] - title_width) // 2
    title_y = size[1] // 3
    draw.text((title_x, title_y), title, fill=(102, 126, 234), font=title_font)
    
    # Subtitle below
    subtitle_bbox = draw.textbbox((0, 0), subtitle, font=subtitle_font)
    subtitle_width = subtitle_bbox[2] - subtitle_bbox[0]
    subtitle_x = (size[0] - subtitle_width) // 2
    subtitle_y = title_y + 100
    draw.text((subtitle_x, subtitle_y), subtitle, fill=(80, 80, 80), font=subtitle_font)
    
    # Draw some UI elements (mock)
    card_margin = size[0] // 10
    card_y = subtitle_y + 200
    card_width = size[0] - 2 * card_margin
    card_height = 150
    
    for i in range(3):
        y_pos = card_y + i * (card_height + 20)
        draw.rounded_rectangle(
            [card_margin, y_pos, card_margin + card_width, y_pos + card_height],
            radius=20,
            fill='white',
            outline=(200, 200, 200),
            width=2
        )
    
    return img


def generate_screenshots():
    """Generate all screenshots"""
    screens = [
        ("Find Your Coach", "Browse thousands of verified coaches"),
        ("Book Sessions", "Easy booking and scheduling"),
        ("Video Calls", "HD video coaching sessions"),
        ("Track Progress", "Monitor your goals and achievements"),
        ("Secure Payments", "Safe and encrypted transactions")
    ]
    
    os.makedirs('screenshots', exist_ok=True)
    count = 0
    
    for device, size in SCREENSHOTS.items():
        device_dir = os.path.join('screenshots', device)
        os.makedirs(device_dir, exist_ok=True)
        
        for i, (title, subtitle) in enumerate(screens, 1):
            filename = f'screenshot-{i}.png'
            filepath = os.path.join(device_dir, filename)
            
            screenshot = create_screenshot(size, title, subtitle, i)
            screenshot.save(filepath)
            
            print(f'✅ Generated {device}/{filename} ({size[0]}x{size[1]})')
            count += 1
    
    return count


def main():
    """Generate all screenshots"""
    print("📸 Generating App Store Screenshots...")
    print("=" * 60)
    
    total = generate_screenshots()
    
    print("\n" + "=" * 60)
    print(f"✅ Generated {total} screenshots successfully!")
    print("\nScreenshot locations:")
    print("  - iPhone 6.5\": ./screenshots/iphone-6.5/")
    print("  - iPhone 5.5\": ./screenshots/iphone-5.5/")
    print("  - iPad 12.9\": ./screenshots/ipad-12.9/")
    print("  - Android Phone: ./screenshots/android-phone/")
    print("  - Android Tablet: ./screenshots/android-tablet/")


if __name__ == '__main__':
    main()
