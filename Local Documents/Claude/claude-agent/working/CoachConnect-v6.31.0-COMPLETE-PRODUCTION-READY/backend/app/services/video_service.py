"""
Video Service - Video Processing with FFmpeg
CoachConnect v6.0.0

Handles video processing, transcoding, and thumbnail generation
"""

import os
import subprocess
import json
from datetime import datetime
from werkzeug.utils import secure_filename


class VideoService:
    """Video Processing Service using FFmpeg"""
    
    UPLOAD_FOLDER = os.getenv('VIDEO_UPLOAD_FOLDER', '/var/coachconnect/videos')
    THUMBNAIL_FOLDER = os.getenv('THUMBNAIL_FOLDER', '/var/coachconnect/thumbnails')
    MAX_FILE_SIZE = 2 * 1024 * 1024 * 1024  # 2GB
    ALLOWED_FORMATS = {'mp4', 'webm', 'mov', 'avi', 'mkv'}
    
    @classmethod
    def validate_video_file(cls, filename):
        """Validate video file"""
        if not filename:
            return False, "No file provided"
        
        ext = filename.rsplit('.', 1)[1].lower() if '.' in filename else ''
        if ext not in cls.ALLOWED_FORMATS:
            return False, f"Invalid format. Allowed: {', '.join(cls.ALLOWED_FORMATS)}"
        
        return True, "Valid"
    
    @classmethod
    def get_video_metadata(cls, file_path):
        """Extract video metadata using ffprobe"""
        try:
            cmd = [
                'ffprobe',
                '-v', 'quiet',
                '-print_format', 'json',
                '-show_format',
                '-show_streams',
                file_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            
            if result.returncode != 0:
                raise Exception("FFprobe failed")
            
            data = json.loads(result.stdout)
            
            # Extract video stream info
            video_stream = next((s for s in data.get('streams', []) if s['codec_type'] == 'video'), None)
            
            if not video_stream:
                raise Exception("No video stream found")
            
            metadata = {
                'duration': float(data['format'].get('duration', 0)),
                'size': int(data['format'].get('size', 0)),
                'format': data['format'].get('format_name', '').split(',')[0],
                'bitrate': int(data['format'].get('bit_rate', 0)),
                'width': video_stream.get('width', 0),
                'height': video_stream.get('height', 0),
                'codec': video_stream.get('codec_name', ''),
                'fps': eval(video_stream.get('r_frame_rate', '0/1'))
            }
            
            metadata['resolution'] = f"{metadata['width']}x{metadata['height']}"
            
            return metadata
            
        except subprocess.TimeoutExpired:
            raise Exception("Video metadata extraction timed out")
        except Exception as e:
            raise Exception(f"Failed to extract metadata: {str(e)}")
    
    @classmethod
    def generate_thumbnail(cls, video_path, output_path, timestamp=1):
        """Generate video thumbnail at specified timestamp"""
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            cmd = [
                'ffmpeg',
                '-i', video_path,
                '-ss', str(timestamp),
                '-vframes', '1',
                '-vf', 'scale=320:-1',
                '-y',
                output_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, timeout=30)
            
            if result.returncode != 0:
                raise Exception("Thumbnail generation failed")
            
            return output_path
            
        except subprocess.TimeoutExpired:
            raise Exception("Thumbnail generation timed out")
        except Exception as e:
            raise Exception(f"Failed to generate thumbnail: {str(e)}")
    
    @classmethod
    def transcode_video(cls, input_path, output_path, quality='medium'):
        """Transcode video to web-optimized format"""
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # Quality presets
            quality_settings = {
                'low': {'crf': '28', 'preset': 'fast'},
                'medium': {'crf': '23', 'preset': 'medium'},
                'high': {'crf': '18', 'preset': 'slow'}
            }
            
            settings = quality_settings.get(quality, quality_settings['medium'])
            
            cmd = [
                'ffmpeg',
                '-i', input_path,
                '-c:v', 'libx264',
                '-crf', settings['crf'],
                '-preset', settings['preset'],
                '-c:a', 'aac',
                '-b:a', '128k',
                '-movflags', '+faststart',
                '-y',
                output_path
            ]
            
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True
            )
            
            # Wait for completion (could add progress tracking here)
            stdout, stderr = process.communicate(timeout=3600)  # 1 hour max
            
            if process.returncode != 0:
                raise Exception(f"Transcoding failed: {stderr}")
            
            return output_path
            
        except subprocess.TimeoutExpired:
            process.kill()
            raise Exception("Transcoding timed out")
        except Exception as e:
            raise Exception(f"Failed to transcode: {str(e)}")
    
    @classmethod
    def extract_audio(cls, video_path, output_path):
        """Extract audio track from video"""
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            cmd = [
                'ffmpeg',
                '-i', video_path,
                '-vn',  # No video
                '-acodec', 'libmp3lame',
                '-ab', '192k',
                '-ar', '44100',
                '-y',
                output_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, timeout=600)
            
            if result.returncode != 0:
                raise Exception("Audio extraction failed")
            
            return output_path
            
        except subprocess.TimeoutExpired:
            raise Exception("Audio extraction timed out")
        except Exception as e:
            raise Exception(f"Failed to extract audio: {str(e)}")
    
    @classmethod
    def get_safe_filename(cls, filename):
        """Get safe filename for storage"""
        name = secure_filename(filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        name_parts = name.rsplit('.', 1)
        if len(name_parts) == 2:
            return f"{name_parts[0]}_{timestamp}.{name_parts[1]}"
        return f"{name}_{timestamp}"
    
    @classmethod
    def delete_video_files(cls, video_path, thumbnail_path=None):
        """Delete video and associated files"""
        try:
            if os.path.exists(video_path):
                os.remove(video_path)
            
            if thumbnail_path and os.path.exists(thumbnail_path):
                os.remove(thumbnail_path)
            
            return True
        except Exception as e:
            raise Exception(f"Failed to delete files: {str(e)}")
