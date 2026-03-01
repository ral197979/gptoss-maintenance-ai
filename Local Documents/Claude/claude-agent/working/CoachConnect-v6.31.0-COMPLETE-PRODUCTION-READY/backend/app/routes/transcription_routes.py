"""
Voice Transcription API Routes - v6.7.0
Session recording transcription and keyword search
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from werkzeug.utils import secure_filename
import os

from app.models.marketplace_models import db, Booking, User
from app.services.voice_transcription_service import VoiceTranscriptionService

transcription_bp = Blueprint('transcription', __name__, url_prefix='/api/v1/transcription')

# Global transcription service
transcription_service = VoiceTranscriptionService()

# Upload configuration
UPLOAD_FOLDER = '/tmp/audio_uploads'
ALLOWED_EXTENSIONS = {'mp3', 'wav', 'ogg', 'm4a', 'webm'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@transcription_bp.route('/upload', methods=['POST'])
@jwt_required()
def upload_audio():
    """
    Upload audio file for transcription
    
    Form Data:
        audio: Audio file
        booking_id: Associated booking ID (optional)
        language: Language code (default: en)
        detect_speakers: Boolean (default: true)
    """
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'coach':
            return jsonify({'error': 'Coach access required'}), 403
        
        # Check file
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        file = request.files['audio']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({
                'error': f'Invalid file type. Allowed: {", ".join(ALLOWED_EXTENSIONS)}'
            }), 400
        
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, f"{current_user_id}_{filename}")
        file.save(filepath)
        
        # Get parameters
        language = request.form.get('language', 'en')
        detect_speakers = request.form.get('detect_speakers', 'true').lower() == 'true'
        booking_id = request.form.get('booking_id', type=int)
        
        # Verify booking if provided
        if booking_id:
            booking = Booking.query.get(booking_id)
            if not booking or booking.coach_id != current_user_id:
                return jsonify({'error': 'Invalid booking'}), 403
        
        # Transcribe
        result = transcription_service.transcribe_audio(
            audio_file_path=filepath,
            language=language,
            detect_speakers=detect_speakers
        )
        
        # Clean up file
        os.remove(filepath)
        
        if 'error' in result:
            return jsonify({'error': result['error']}), 500
        
        # If booking provided, save transcript to session insight
        if booking_id:
            from app.models.session_insight import SessionInsightGenerator
            SessionInsightGenerator.generate_insight(
                booking_id=booking_id,
                transcript=result['transcript']
            )
        
        return jsonify({
            'success': True,
            'data': result
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error transcribing audio: {str(e)}")
        return jsonify({'error': 'Failed to transcribe audio'}), 500


@transcription_bp.route('/search', methods=['POST'])
@jwt_required()
def search_transcript():
    """
    Search transcript for keywords
    
    Body:
        {
            "transcript": "full transcript text",
            "query": "search term",
            "context_words": 10
        }
    """
    try:
        data = request.get_json()
        
        transcript = data.get('transcript')
        query = data.get('query')
        
        if not transcript or not query:
            return jsonify({'error': 'transcript and query required'}), 400
        
        context_words = data.get('context_words', 10)
        
        matches = transcription_service.search_transcript(
            transcript=transcript,
            query=query,
            context_words=context_words
        )
        
        return jsonify({
            'success': True,
            'data': {
                'query': query,
                'matches': matches,
                'match_count': len(matches)
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error searching transcript: {str(e)}")
        return jsonify({'error': 'Failed to search transcript'}), 500


@transcription_bp.route('/summarize', methods=['POST'])
@jwt_required()
def summarize_transcript():
    """
    Generate summary of transcript
    
    Body:
        {
            "transcript": "full transcript text",
            "max_sentences": 5
        }
    """
    try:
        data = request.get_json()
        
        transcript = data.get('transcript')
        if not transcript:
            return jsonify({'error': 'transcript required'}), 400
        
        max_sentences = data.get('max_sentences', 5)
        
        summary = transcription_service.generate_summary(
            transcript=transcript,
            max_sentences=max_sentences
        )
        
        return jsonify({
            'success': True,
            'data': {
                'summary': summary,
                'compression_ratio': round(len(summary) / len(transcript), 2)
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error summarizing transcript: {str(e)}")
        return jsonify({'error': 'Failed to summarize transcript'}), 500


@transcription_bp.route('/format', methods=['POST'])
@jwt_required()
def format_transcript():
    """
    Format transcript for readability
    
    Body:
        {
            "transcript": "raw transcript text",
            "include_timestamps": true,
            "include_speakers": true,
            "add_punctuation": true
        }
    """
    try:
        data = request.get_json()
        
        transcript = data.get('transcript')
        if not transcript:
            return jsonify({'error': 'transcript required'}), 400
        
        # Add punctuation if requested
        if data.get('add_punctuation', True):
            transcript = transcription_service.add_punctuation(transcript)
        
        # Format
        formatted = transcription_service.format_transcript(
            transcript=transcript,
            include_timestamps=data.get('include_timestamps', True),
            include_speakers=data.get('include_speakers', True)
        )
        
        return jsonify({
            'success': True,
            'data': {
                'formatted_transcript': formatted
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error formatting transcript: {str(e)}")
        return jsonify({'error': 'Failed to format transcript'}), 500


@transcription_bp.route('/realtime/start', methods=['POST'])
@jwt_required()
def start_realtime_transcription():
    """
    Start real-time transcription session
    
    Body:
        {
            "booking_id": 123,
            "language": "en",
            "callback_url": "https://..."
        }
    """
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        booking_id = data.get('booking_id')
        if not booking_id:
            return jsonify({'error': 'booking_id required'}), 400
        
        # Verify booking
        booking = Booking.query.get(booking_id)
        if not booking or (booking.coach_id != current_user_id and booking.client_id != current_user_id):
            return jsonify({'error': 'Access denied'}), 403
        
        callback_url = data.get('callback_url')
        
        session = transcription_service.transcribe_realtime(
            audio_stream=None,  # Would be WebSocket stream
            callback_url=callback_url
        )
        
        return jsonify({
            'success': True,
            'data': session
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error starting realtime transcription: {str(e)}")
        return jsonify({'error': 'Failed to start realtime transcription'}), 500
