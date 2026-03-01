"""
App Store Preview Video Generator - v6.6.0
Generate preview videos for iOS and Android app stores with localization
"""

import json
from pathlib import Path
import subprocess
import os

class PreviewVideoGenerator:
    """Generate app preview videos with voiceover and captions"""
    
    # Video Specifications
    IOS_SPECS = {
        'resolution': '1080x1920',  # Portrait
        'duration': (15, 30),       # 15-30 seconds
        'format': 'mp4',
        'codec': 'h264',
        'fps': 30,
        'bitrate': '8M',
        'sizes': ['6.5"', '5.5"']   # Device sizes
    }
    
    ANDROID_SPECS = {
        'resolution': '1080x1920',  # Portrait
        'duration': (15, 30),       # Up to 30 seconds
        'format': 'mp4',
        'codec': 'h264',
        'fps': 30,
        'bitrate': '8M'
    }
    
    # Video Script (English)
    SCRIPT_EN = {
        'title': 'CoachConnect - Find Your Perfect Coach',
        'scenes': [
            {
                'duration': 3,
                'screen': 'splash',
                'text': 'CoachConnect',
                'voiceover': 'Welcome to CoachConnect',
                'caption': 'Find your perfect coach'
            },
            {
                'duration': 4,
                'screen': 'browse',
                'text': 'Browse 50+ Specialties',
                'voiceover': 'Browse coaches in over 50 specialties',
                'caption': 'Fitness • Music • Sports • Art • Business'
            },
            {
                'duration': 4,
                'screen': 'profile',
                'text': 'Verified Coaches',
                'voiceover': 'All coaches are verified with real reviews',
                'caption': 'Read reviews • Check credentials • View portfolios'
            },
            {
                'duration': 3,
                'screen': 'booking',
                'text': 'Book Instantly',
                'voiceover': 'Book sessions in seconds',
                'caption': 'Flexible scheduling • Secure payments'
            },
            {
                'duration': 4,
                'screen': 'video',
                'text': 'HD Video Sessions',
                'voiceover': 'Connect face-to-face from anywhere',
                'caption': 'Crystal clear HD • Screen sharing • Recording'
            },
            {
                'duration': 4,
                'screen': 'progress',
                'text': 'Track Your Growth',
                'voiceover': 'Watch your progress as you learn and improve',
                'caption': 'Goals • Milestones • Achievements'
            },
            {
                'duration': 3,
                'screen': 'cta',
                'text': 'Start Your Journey',
                'voiceover': 'Download CoachConnect today',
                'caption': 'Available now on iOS and Android'
            }
        ]
    }
    
    # Video Script (Spanish)
    SCRIPT_ES = {
        'title': 'CoachConnect - Encuentra Tu Coach Perfecto',
        'scenes': [
            {
                'duration': 3,
                'screen': 'splash',
                'text': 'CoachConnect',
                'voiceover': 'Bienvenido a CoachConnect',
                'caption': 'Encuentra tu coach perfecto'
            },
            {
                'duration': 4,
                'screen': 'browse',
                'text': 'Más de 50 Especialidades',
                'voiceover': 'Explora coaches en más de 50 especialidades',
                'caption': 'Fitness • Música • Deportes • Arte • Negocios'
            },
            {
                'duration': 4,
                'screen': 'profile',
                'text': 'Coaches Verificados',
                'voiceover': 'Todos los coaches son verificados con reseñas reales',
                'caption': 'Lee reseñas • Verifica credenciales • Ve portafolios'
            },
            {
                'duration': 3,
                'screen': 'booking',
                'text': 'Reserva Al Instante',
                'voiceover': 'Reserva sesiones en segundos',
                'caption': 'Horarios flexibles • Pagos seguros'
            },
            {
                'duration': 4,
                'screen': 'video',
                'text': 'Sesiones por Video HD',
                'voiceover': 'Conéctate cara a cara desde cualquier lugar',
                'caption': 'HD cristalino • Pantalla compartida • Grabación'
            },
            {
                'duration': 4,
                'screen': 'progress',
                'text': 'Rastrea Tu Crecimiento',
                'voiceover': 'Observa tu progreso mientras aprendes y mejoras',
                'caption': 'Metas • Hitos • Logros'
            },
            {
                'duration': 3,
                'screen': 'cta',
                'text': 'Comienza Tu Viaje',
                'voiceover': 'Descarga CoachConnect hoy',
                'caption': 'Disponible ahora en iOS y Android'
            }
        ]
    }
    
    def __init__(self, output_dir='preview-videos'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
    
    def generate_video_specs(self):
        """Generate detailed video specifications document"""
        specs = {
            'ios': {
                'platform': 'Apple App Store',
                'specifications': self.IOS_SPECS,
                'requirements': {
                    'file_size': '500 MB max',
                    'duration': '15-30 seconds recommended',
                    'orientation': 'Portrait (9:16)',
                    'format': 'H.264 or HEVC',
                    'audio': 'Required (music or voiceover)',
                    'thumbnail': 'Extracted from video or custom',
                    'localization': 'Separate video per locale'
                },
                'best_practices': [
                    'Start with eye-catching moment in first 3 seconds',
                    'Show actual app interface and interactions',
                    'Use on-screen text for key features',
                    'Add subtitles for accessibility',
                    'Include clear call-to-action at end',
                    'Test on actual device before submission'
                ]
            },
            'android': {
                'platform': 'Google Play Store',
                'specifications': self.ANDROID_SPECS,
                'requirements': {
                    'file_size': '100 MB max',
                    'duration': 'Up to 30 seconds',
                    'orientation': 'Portrait or Landscape',
                    'format': 'MP4 or MOV',
                    'audio': 'Optional but recommended',
                    'thumbnail': 'Required (1024x500 JPG/PNG)',
                    'localization': 'YouTube URL per locale'
                },
                'best_practices': [
                    'Upload to YouTube as unlisted',
                    'Show key features in first 10 seconds',
                    'Use engaging music or voiceover',
                    'Keep file size under 30 MB for best streaming',
                    'Test playback on various devices',
                    'Add YouTube video cards for engagement'
                ]
            }
        }
        
        specs_file = self.output_dir / 'video_specifications.json'
        with open(specs_file, 'w', encoding='utf-8') as f:
            json.dump(specs, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Generated video specs: {specs_file}")
        return specs
    
    def generate_video_scripts(self):
        """Generate video scripts for production"""
        scripts = {
            'en-US': self.SCRIPT_EN,
            'es-ES': self.SCRIPT_ES
        }
        
        for locale, script in scripts.items():
            script_file = self.output_dir / f'video_script_{locale}.json'
            with open(script_file, 'w', encoding='utf-8') as f:
                json.dump(script, f, indent=2, ensure_ascii=False)
            
            # Also create readable text version
            txt_file = self.output_dir / f'video_script_{locale}.txt'
            with open(txt_file, 'w', encoding='utf-8') as f:
                f.write(f"COACHCONNECT PREVIEW VIDEO - {locale.upper()}\n")
                f.write("=" * 60 + "\n\n")
                f.write(f"Title: {script['title']}\n")
                f.write(f"Total Duration: {sum(s['duration'] for s in script['scenes'])} seconds\n\n")
                
                for idx, scene in enumerate(script['scenes'], 1):
                    f.write(f"Scene {idx} ({scene['duration']}s) - {scene['screen'].upper()}\n")
                    f.write(f"  On-Screen Text: {scene['text']}\n")
                    f.write(f"  Voiceover: {scene['voiceover']}\n")
                    f.write(f"  Caption: {scene['caption']}\n\n")
            
            print(f"✅ Generated script: {script_file}")
    
    def create_ffmpeg_commands(self):
        """Generate FFmpeg commands for video creation"""
        commands_file = self.output_dir / 'ffmpeg_commands.sh'
        
        with open(commands_file, 'w') as f:
            f.write("#!/bin/bash\n")
            f.write("# FFmpeg commands for generating CoachConnect preview videos\n\n")
            
            for locale in ['en-US', 'es-ES']:
                f.write(f"\n# {locale.upper()} Preview Video\n")
                f.write(f"# Note: Replace 'screen_*.mp4' with actual screen recordings\n\n")
                
                # iOS video
                f.write(f"# iOS Preview Video - {locale}\n")
                f.write(f"ffmpeg -i screen_captures_{locale}/splash.mp4 \\\n")
                f.write(f"       -i screen_captures_{locale}/browse.mp4 \\\n")
                f.write(f"       -i screen_captures_{locale}/profile.mp4 \\\n")
                f.write(f"       -i screen_captures_{locale}/booking.mp4 \\\n")
                f.write(f"       -i screen_captures_{locale}/video.mp4 \\\n")
                f.write(f"       -i screen_captures_{locale}/progress.mp4 \\\n")
                f.write(f"       -i screen_captures_{locale}/cta.mp4 \\\n")
                f.write(f"       -i audio/voiceover_{locale}.mp3 \\\n")
                f.write(f"       -filter_complex \"\n")
                f.write(f"         [0:v]trim=duration=3,setpts=PTS-STARTPTS[v0];\n")
                f.write(f"         [1:v]trim=duration=4,setpts=PTS-STARTPTS[v1];\n")
                f.write(f"         [2:v]trim=duration=4,setpts=PTS-STARTPTS[v2];\n")
                f.write(f"         [3:v]trim=duration=3,setpts=PTS-STARTPTS[v3];\n")
                f.write(f"         [4:v]trim=duration=4,setpts=PTS-STARTPTS[v4];\n")
                f.write(f"         [5:v]trim=duration=4,setpts=PTS-STARTPTS[v5];\n")
                f.write(f"         [6:v]trim=duration=3,setpts=PTS-STARTPTS[v6];\n")
                f.write(f"         [v0][v1][v2][v3][v4][v5][v6]concat=n=7:v=1:a=0[vout]\n")
                f.write(f"       \" \\\n")
                f.write(f"       -map '[vout]' -map 7:a \\\n")
                f.write(f"       -c:v libx264 -profile:v high -level:v 4.2 \\\n")
                f.write(f"       -pix_fmt yuv420p -crf 18 -preset slow \\\n")
                f.write(f"       -c:a aac -b:a 192k -ar 48000 \\\n")
                f.write(f"       -s 1080x1920 -r 30 \\\n")
                f.write(f"       -movflags +faststart \\\n")
                f.write(f"       preview_video_ios_{locale.replace('-', '_')}.mp4\n\n")
                
                # Android video
                f.write(f"# Android Preview Video - {locale}\n")
                f.write(f"# (Same process, optimized for Android)\n")
                f.write(f"# Upload to YouTube as unlisted and use URL in Play Console\n\n")
        
        os.chmod(commands_file, 0o755)
        print(f"✅ Generated FFmpeg commands: {commands_file}")
    
    def create_production_guide(self):
        """Create comprehensive video production guide"""
        guide_file = self.output_dir / 'VIDEO_PRODUCTION_GUIDE.md'
        
        with open(guide_file, 'w') as f:
            f.write("""# CoachConnect Preview Video Production Guide

## Overview
This guide explains how to create professional preview videos for the CoachConnect mobile app.

## Required Tools
- Screen recording software (QuickTime, OBS, Reflector)
- Video editing software (Final Cut Pro, Adobe Premiere, or DaVinci Resolve)
- FFmpeg (for command-line processing)
- Audio recording equipment or voiceover service

## Production Steps

### 1. Screen Recording (15-20 minutes per locale)
Record actual app interactions on a real device:

**Setup:**
- Use iPhone 14 Pro Max or equivalent for iOS
- Use Google Pixel or Samsung Galaxy for Android
- Clean device (no notifications, full battery icon)
- Prepare demo account with sample data
- Use consistent timing for all interactions

**Scenes to Record:**
1. **Splash Screen** (3s) - App opens with logo
2. **Browse Coaches** (4s) - Scroll through coach categories
3. **Coach Profile** (4s) - View a coach's profile, reviews, credentials
4. **Booking** (3s) - Select date/time, confirm booking
5. **Video Session** (4s) - Show video call interface, screen sharing
6. **Progress Tracking** (4s) - Display goals, achievements, stats
7. **Call-to-Action** (3s) - Final screen with download prompt

### 2. Voiceover Recording (10 minutes per locale)
Record narration based on scripts in `video_script_*.txt`

**Tips:**
- Use quiet room with no echo
- Speak clearly and enthusiastically
- Match timing to video duration
- Record 2-3 takes and select best
- Export as 48kHz WAV or high-quality MP3

### 3. Video Editing (30-45 minutes per locale)

**Editing Checklist:**
- [ ] Import all screen recordings
- [ ] Trim each clip to exact duration
- [ ] Add transitions (0.3s fade recommended)
- [ ] Sync voiceover audio
- [ ] Add on-screen text overlays
- [ ] Add animated captions/subtitles
- [ ] Include background music (if desired)
- [ ] Color correct for consistency
- [ ] Export at correct specifications

### 4. Text Overlays & Captions

**On-Screen Text:**
- Font: SF Pro (iOS) or Roboto (Android)
- Size: 48-72pt for main text
- Position: Center or lower third
- Animation: Fade in/out (0.3s)
- Color: White with subtle shadow

**Captions:**
- Required for accessibility
- Position: Bottom of screen
- Font: Sans-serif, bold
- Color: White with black background box
- Timing: Sync exactly with voiceover

### 5. Export Settings

**iOS App Store Preview:**
```
Resolution: 1080x1920 (Portrait)
Frame Rate: 30 fps
Codec: H.264 (High Profile, Level 4.2)
Bitrate: 8-12 Mbps
Audio: AAC, 192 kbps, 48kHz
Format: .mp4
Max Size: 500 MB
```

**Android/YouTube:**
```
Resolution: 1080x1920 (Portrait)
Frame Rate: 30 fps
Codec: H.264
Bitrate: 8 Mbps
Audio: AAC, 192 kbps
Format: .mp4
Max Size: 100 MB (for direct upload)
```

### 6. Quality Checklist

Before submission:
- [ ] Video plays smoothly on target device
- [ ] Audio is clear with no background noise
- [ ] Text is readable on all device sizes
- [ ] Transitions are smooth
- [ ] Colors look correct (not oversaturated)
- [ ] File size is within limits
- [ ] Duration is 15-30 seconds
- [ ] Orientation is portrait (9:16)
- [ ] Captions are accurate and timed
- [ ] Call-to-action is clear

### 7. Localization

For Spanish (es-ES) version:
- Use Spanish voiceover from script
- Translate all on-screen text
- Ensure text fits within frames
- Test with native speaker
- Verify subtitle timing

## Submission

**iOS App Store:**
1. Upload video in App Store Connect
2. Add video for each device size (6.5", 5.5")
3. Set video preview thumbnail
4. Test on actual devices
5. Submit for review

**Google Play Store:**
1. Upload video to YouTube as unlisted
2. Copy YouTube video URL
3. Paste URL in Play Console
4. Add video thumbnail (1024x500)
5. Verify playback quality
6. Publish listing

## Resources
- FFmpeg commands: `ffmpeg_commands.sh`
- Video scripts: `video_script_*.txt`
- Specifications: `video_specifications.json`

## Estimated Timeline
- Screen recording: 20 minutes
- Voiceover recording: 15 minutes
- Video editing: 45 minutes
- Quality review: 10 minutes
- Export & upload: 15 minutes
**Total per language: ~2 hours**

## Need Help?
For professional video production services, contact:
- support@coachconnect.com
- Video production team: video@coachconnect.com
""")
        
        print(f"✅ Generated production guide: {guide_file}")
    
    def generate_all_assets(self):
        """Generate all video-related assets"""
        print("Generating preview video assets...")
        self.generate_video_specs()
        self.generate_video_scripts()
        self.create_ffmpeg_commands()
        self.create_production_guide()
        
        # Create directory structure
        for locale in ['en-US', 'es-ES']:
            (self.output_dir / f'screen_captures_{locale}').mkdir(exist_ok=True)
        (self.output_dir / 'audio').mkdir(exist_ok=True)
        (self.output_dir / 'output').mkdir(exist_ok=True)
        
        print(f"\n🎬 Preview Video Assets Generated!")
        print(f"   Location: {self.output_dir}/")
        print(f"   - Video specifications and requirements")
        print(f"   - Detailed production scripts (EN & ES)")
        print(f"   - FFmpeg automation commands")
        print(f"   - Comprehensive production guide")
        print(f"   - Directory structure for assets")


if __name__ == '__main__':
    generator = PreviewVideoGenerator()
    generator.generate_all_assets()
