"""
Biometric Authentication API Routes - v6.11.0
Endpoints for WebAuthn biometric authentication
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity, create_access_token

from app.models.marketplace_models import db, User
from app.services.biometric_media_service import BiometricAuthService, MediaCaptureService

biometric_bp = Blueprint('biometric', __name__, url_prefix='/api/v1/biometric')


# WebAuthn Registration

@biometric_bp.route('/register/challenge', methods=['POST'])
@jwt_required()
def get_registration_challenge():
    """Get WebAuthn challenge for biometric registration"""
    try:
        current_user_id = get_jwt_identity()
        
        challenge = BiometricAuthService.generate_challenge(current_user_id)
        
        return jsonify({'success': True, 'data': challenge}), 200
    except Exception as e:
        current_app.logger.error(f"Error generating challenge: {str(e)}")
        return jsonify({'error': 'Failed to generate challenge'}), 500


@biometric_bp.route('/register/credential', methods=['POST'])
@jwt_required()
def register_biometric_credential():
    """Register biometric credential"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        credential = BiometricAuthService.register_credential(
            user_id=current_user_id,
            device_id=data.get('device_id'),
            credential_id=data.get('credential_id'),
            public_key=data.get('public_key'),
            biometric_type=data.get('biometric_type'),
            aaguid=data.get('aaguid'),
            transports=data.get('transports')
        )
        
        return jsonify({'success': True, 'data': credential.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error registering credential: {str(e)}")
        return jsonify({'error': 'Failed to register credential'}), 500


# WebAuthn Authentication

@biometric_bp.route('/auth/challenge', methods=['POST'])
def get_auth_challenge():
    """Get WebAuthn challenge for authentication"""
    try:
        data = request.get_json()
        user_id = data.get('user_id')
        
        challenge = BiometricAuthService.generate_challenge(user_id)
        
        return jsonify({'success': True, 'data': challenge}), 200
    except Exception as e:
        current_app.logger.error(f"Error generating auth challenge: {str(e)}")
        return jsonify({'error': 'Failed to generate challenge'}), 500


@biometric_bp.route('/auth/verify', methods=['POST'])
def verify_biometric_auth():
    """Verify biometric authentication"""
    try:
        data = request.get_json()
        
        result = BiometricAuthService.verify_credential(
            credential_id=data.get('credential_id'),
            signature=data.get('signature'),
            authenticator_data=data.get('authenticator_data'),
            client_data_json=data.get('client_data_json')
        )
        
        if not result:
            return jsonify({'error': 'Authentication failed'}), 401
        
        # Generate JWT token
        access_token = create_access_token(identity=result['user_id'])
        
        return jsonify({
            'success': True,
            'access_token': access_token,
            'user_id': result['user_id'],
            'biometric_type': result['biometric_type']
        }), 200
    except Exception as e:
        current_app.logger.error(f"Error verifying auth: {str(e)}")
        return jsonify({'error': 'Failed to verify authentication'}), 500


# Credential Management

@biometric_bp.route('/credentials', methods=['GET'])
@jwt_required()
def get_my_credentials():
    """Get user's biometric credentials"""
    try:
        current_user_id = get_jwt_identity()
        
        credentials = BiometricAuthService.get_user_credentials(current_user_id)
        
        return jsonify({'success': True, 'data': credentials}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting credentials: {str(e)}")
        return jsonify({'error': 'Failed to get credentials'}), 500


@biometric_bp.route('/credentials/<credential_id>/revoke', methods=['POST'])
@jwt_required()
def revoke_credential(credential_id):
    """Revoke a biometric credential"""
    try:
        success = BiometricAuthService.revoke_credential(credential_id)
        
        if success:
            return jsonify({'success': True}), 200
        return jsonify({'error': 'Credential not found'}), 404
    except Exception as e:
        current_app.logger.error(f"Error revoking credential: {str(e)}")
        return jsonify({'error': 'Failed to revoke credential'}), 500


@biometric_bp.route('/statistics', methods=['GET'])
@jwt_required()
def get_biometric_statistics():
    """Get biometric usage statistics"""
    try:
        current_user_id = get_jwt_identity()
        
        stats = BiometricAuthService.get_credential_statistics(current_user_id)
        
        return jsonify({'success': True, 'data': stats}), 200
    except Exception as e:
        current_app.logger.error(f"Error getting statistics: {str(e)}")
        return jsonify({'error': 'Failed to get statistics'}), 500


# Camera & Media Capture

@biometric_bp.route('/camera/capture-photo', methods=['POST'])
@jwt_required()
def capture_photo():
    """Capture photo from camera"""
    try:
        current_user_id = get_jwt_identity()
        
        if 'photo' not in request.files:
            return jsonify({'error': 'No photo provided'}), 400
        
        photo = request.files['photo']
        device_id = request.form.get('device_id', type=int)
        purpose = request.form.get('purpose', 'general')
        compress = request.form.get('compress', 'true') == 'true'
        
        media = MediaCaptureService.capture_photo(
            user_id=current_user_id,
            device_id=device_id,
            purpose=purpose,
            photo_data=photo.read(),
            compress=compress
        )
        
        return jsonify({'success': True, 'data': media.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error capturing photo: {str(e)}")
        return jsonify({'error': 'Failed to capture photo'}), 500


@biometric_bp.route('/recording/start', methods=['POST'])
@jwt_required()
def start_recording():
    """Start audio/video recording"""
    try:
        current_user_id = get_jwt_identity()
        data = request.get_json()
        
        recording = MediaCaptureService.start_recording(
            user_id=current_user_id,
            device_id=data.get('device_id'),
            recording_type=data.get('recording_type'),
            purpose=data.get('purpose')
        )
        
        return jsonify({'success': True, 'data': recording}), 200
    except Exception as e:
        current_app.logger.error(f"Error starting recording: {str(e)}")
        return jsonify({'error': 'Failed to start recording'}), 500


@biometric_bp.route('/recording/save', methods=['POST'])
@jwt_required()
def save_recording():
    """Save completed recording"""
    try:
        current_user_id = get_jwt_identity()
        
        if 'recording' not in request.files:
            return jsonify({'error': 'No recording provided'}), 400
        
        recording_file = request.files['recording']
        recording_id = request.form.get('recording_id')
        device_id = request.form.get('device_id', type=int)
        recording_type = request.form.get('recording_type')
        purpose = request.form.get('purpose')
        
        media = MediaCaptureService.save_recording(
            user_id=current_user_id,
            device_id=device_id,
            recording_id=recording_id,
            recording_type=recording_type,
            purpose=purpose,
            recording_data=recording_file.read()
        )
        
        return jsonify({'success': True, 'data': media.to_dict()}), 201
    except Exception as e:
        current_app.logger.error(f"Error saving recording: {str(e)}")
        return jsonify({'error': 'Failed to save recording'}), 500
